"""Partial upper-body identity candidates, independently gated lower-body chains."""
import argparse
from collections import Counter
import copy
import importlib.metadata
import os
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image, ImageDraw

import torso_temporal as temporal
from recovery_probe import atomic_json, digest, read

ARMS = ('full_control', 'upper_motion', 'upper_appearance')
IDS = (1, 2, 5, 0)
SETTINGS = dict(anchor_ids=list(IDS), radius_fraction=.1, radius_min=8, radius_max=40,
                min_anchor_pixels=48, min_common_anchors=2, max_anchor_age=3,
                required_edge_ids=[0, 1], motion_limit=.8, appearance_limit=.55,
                appearance_margin=.08, assignment_margin=.15, max_missed=3,
                appearance_update=False, identity_verified=False)
CODE = ('upper_identity.py', *temporal.CODE)


def unique_anchors(candidates, shape):
    h, w = shape[:2]
    usage = Counter(int(j) for c in candidates for j in set(c['joint_ids']) if j >= 0)
    result = []
    for c in candidates:
        valid = {}
        for j in IDS:
            xy, joint = c['xy_openpose18'][j], c['joint_ids'][j]
            if xy is None or joint < 0 or usage[joint] != 1:
                continue
            p = np.asarray(xy, float)
            if p.shape == (2,) and np.isfinite(p).all() and 0 <= p[0] < w and 0 <= p[1] < h:
                valid[str(j)] = p.tolist()
        result.append(valid)
    return result


def has_upper_edge(candidate, keys):
    keys = set(keys)
    return any({'1', str(j)} <= keys and candidate['audit']['edges'].get(str(edge), {}).get('supported', False)
               for j, edge in ((2, 0), (5, 1)))


def patch_masks(anchors, shape, radius):
    """Disjoint local disks, not body segmentation or missing-joint completion."""
    h, w = shape[:2]
    masks = {key: np.zeros((h, w), np.uint8) for key in anchors}
    if not anchors:
        return masks
    keys = list(anchors)
    xy = np.asarray(list(anchors.values()), float)
    if (xy.shape != (len(keys), 2) or not np.isfinite(xy).all() or radius <= 0
            or not np.isfinite(radius) or (xy < 0).any() or (xy[:, 0] >= w).any() or (xy[:, 1] >= h).any()):
        raise ValueError('Invalid upper patch geometry')
    x0, y0 = np.maximum(0, np.floor(xy.min(axis=0)-radius).astype(int))
    x1, y1 = np.minimum([w, h], np.ceil(xy.max(axis=0)+radius).astype(int)+1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    distances = (xx[None]-xy[:, 0, None, None])**2 + (yy[None]-xy[:, 1, None, None])**2
    nearest = distances.argmin(axis=0)
    for i, key in enumerate(keys):
        selected = (nearest == i) & (distances[i] <= radius*radius)
        masks[key][y0:y1, x0:x1] = selected.astype(np.uint8)*255
    return masks


def merged(masks, shape):
    return np.maximum.reduce(list(masks.values())) if masks else np.zeros(shape[:2], np.uint8)


def appearance_pair(frame, anchors, radius, own, rival):
    masks = patch_masks(anchors, frame.shape, radius)
    query = {j: temporal.descriptor(frame, m) for j, m in masks.items()}
    common = [j for j in anchors if query[j] is not None and own.get(j) is not None and rival.get(j) is not None]
    if len(common) < 2:
        return dict(own=None, rival=None, common=common, per_anchor=[])
    details = [dict(anchor=j, own=temporal.appearance_distance(own[j], query[j]),
                    rival=temporal.appearance_distance(rival[j], query[j])) for j in common]
    return dict(own=float(np.mean([p['own'] for p in details])),
                rival=float(np.mean([p['rival'] for p in details])), common=common, per_anchor=details)


def initialize(frame, seeds):
    initial, _ = temporal.initialize(frame, seeds)
    anchors = [{str(j): s['xy_openpose18'][j] for j in IDS if s['xy_openpose18'][j] is not None} for s in seeds]
    radii = [float(np.clip(.1*s['scale'], 8, 40)) for s in initial]
    masks = [patch_masks(a, frame.shape, r) for a, r in zip(anchors, radii)]
    overlap = (merged(masks[0], frame.shape) > 0) & (merged(masks[1], frame.shape) > 0)
    banks = []
    for row in range(2):
        for mask in masks[row].values():
            mask[overlap] = 0
        bank = {j: temporal.descriptor(frame, m) for j, m in masks[row].items()}
        if sum(v is not None for v in bank.values()) < 2:
            raise ValueError('Insufficient initial upper appearance; no synthetic template')
        banks.append(bank)
        initial[row].update(anchor_memory=copy.deepcopy(anchors[row]),
                            anchor_age={j: 0 for j in anchors[row]}, radius=radii[row],
                            observed_upper=copy.deepcopy(anchors[row]),
                            points=temporal.features(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), merged(masks[row], frame.shape)),
                            lower_body_candidates={}, lower_body_status='seed_not_measurement')
    return initial, banks, masks


def costs(states, candidates, anchors, frame, banks, arm):
    matrix = np.full((2, len(candidates)), np.inf)
    diagnostics = []
    for row, state in enumerate(states):
        values = []
        for col, candidate in enumerate(candidates):
            common = [j for j in anchors[col] if j in state['anchor_memory'] and state['anchor_age'][j] <= 3]
            d = dict(reason='expired_or_missing_upper', motion=None, appearance=None, common=common)
            values.append(d)
            if state['missed'] > 3 or not state['flow_valid'] or len(common) < 2:
                continue
            if not has_upper_edge(candidate, common):
                d['reason'] = 'no_unshared_neck_shoulder_edge'
                continue
            distance = float(np.mean([np.linalg.norm(np.asarray(anchors[col][j])-state['anchor_memory'][j]) for j in common])/state['scale'])
            d.update(reason='motion_gate', motion=distance)
            if distance > .8:
                continue
            if arm == 'upper_appearance':
                appearance = appearance_pair(frame, {j: anchors[col][j] for j in common}, state['radius'], banks[row], banks[1-row])
                d.update(reason='appearance_gate', appearance=appearance)
                if (appearance['own'] is None or not has_upper_edge(candidate, appearance['common'])
                        or appearance['own'] > .55 or appearance['rival']-appearance['own'] < .08):
                    continue
                matrix[row, col] = .5*distance/.8 + .5*appearance['own']/.55
            elif arm == 'upper_motion':
                matrix[row, col] = distance/.8
            else:
                raise ValueError('Unknown upper arm')
            d['reason'] = 'eligible_candidate'
        diagnostics.append(values)
    return matrix, diagnostics


def lower_candidates(candidate):
    if candidate['shared_keypoint']:
        return {}, 'shared_group_lower_withheld'
    result = {}
    for side, ids in (('right', (8, 9, 10)), ('left', (11, 12, 13))):
        if candidate['audit']['legs'][side]['torso_and_chain_supported']:
            coords = [candidate['xy_openpose18'][j] for j in ids]
            if any(p is None for p in coords) or not np.isfinite(coords).all():
                raise ValueError('Supported lower chain has missing/nonfinite coordinates')
            result[side] = dict(joint_ids=list(ids), xy=copy.deepcopy(coords), measurement_eligible=False)
    return result, 'unverified_chain_candidates' if result else 'no_supported_chain'


def advance(previous, frame, old, candidates, banks, arm, dt, cost_function=None):
    states, filters, gray = temporal.predict_states(previous, frame, old, 'flow_kalman', dt)
    for s, before in zip(states, old):
        shift = np.asarray(s['upper']).mean(axis=0)-np.asarray(before['upper']).mean(axis=0)
        s['anchor_memory'] = {j: (np.asarray(p)+shift).tolist() for j, p in before['anchor_memory'].items()}
        # Age counts missed observations; a still-visible anchor is compared before aging.
        s.update(observed_upper={}, lower_body_candidates={}, supported_legs=[], lower_body_status='no_current_identity_candidate')
    anchors = unique_anchors(candidates, frame.shape)
    matrix, diagnostics = (cost_function or costs)(states, candidates, anchors, frame, banks, arm)
    assignment = temporal.match(matrix, .15)
    for row, state in enumerate(states):
        col, kf = assignment[row], filters[row]
        state.update(candidate_index=col, anchor_age={j: n+1 for j, n in state['anchor_age'].items()})
        if col is None:
            state['missed'] += 1
            state['decision'] = 'lost' if state['missed'] > 3 or not state['flow_valid'] else 'abstain'
        else:
            observed = anchors[col]
            common = diagnostics[row][col]['common']
            delta = np.median([np.asarray(observed[j])-state['anchor_memory'][j] for j in common], axis=0)
            # Unseen entries are internal prediction carriers, never observed keypoints.
            u = np.asarray(state['upper'])+delta
            for pos, j in enumerate((1, 2, 5)):
                if str(j) in observed:
                    u[pos] = observed[str(j)]
            kf.correct(u.mean(axis=0).reshape(2, 1))
            memory = {j: (np.asarray(p)+delta).tolist() for j, p in state['anchor_memory'].items()}
            memory.update(copy.deepcopy(observed))
            state['anchor_age'].update({j: 0 for j in observed})
            mask = merged(patch_masks(observed, frame.shape, state['radius']), frame.shape)
            lower, status = lower_candidates(candidates[col])
            state.update(upper=u.tolist(), anchor_memory=memory, observed_upper=copy.deepcopy(observed),
                         points=temporal.features(gray, mask), missed=0, decision='unverified_candidate',
                         lower_body_candidates=lower, lower_body_status=status, supported_legs=list(lower))
        state['kalman'] = dict(mean=kf.statePost.ravel().tolist(), covariance=kf.errorCovPost.tolist())
    return states, diagnostics


def preview(frame, record, obs):
    sheet = Image.new('RGB', (1500, 850), 'white')
    d = ImageDraw.Draw(sheet)
    d.text((8, 8), f"{obs['video']} frame {obs['frame']} | only observed upper points; identity unverified", fill='black')
    for slot, arm in enumerate(ARMS):
        pic = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        p = ImageDraw.Draw(pic)
        for s in record['states'][arm]:
            if s['seed_only'] or s.get('decision') == 'unverified_candidate':
                visible = s.get('observed_upper', {str(j): s['upper'][k] for k, j in enumerate((1, 2, 5))})
                color = '#00ffff' if s['target'] == 'A' else '#ff4040'
                for j, xy in visible.items():
                    x, y = xy
                    p.ellipse((x-4, y-4, x+4, y+4), fill=color)
                    p.text((x+4, y), s['target']+':'+j, fill='white', stroke_width=1, stroke_fill='black')
                for j in ('2', '5'):
                    if '1' in visible and j in visible:
                        p.line([tuple(visible['1']), tuple(visible[j])], fill=color, width=4)
        pic.thumbnail((490, 700))
        sheet.paste(pic, (slot*500+(500-pic.width)//2, 50))
        d.text((slot*500+8, 30), arm, fill='black')
        for j, s in enumerate(record['states'][arm]):
            d.text((slot*500+8, 775+j*24), s['target']+': '+s.get('decision', 'seed'), fill='black')
    return sheet


def start(output, provenance):
    cp = output/'progress.json'
    if cp.exists():
        state = read(cp)
        if state['provenance'] != provenance:
            raise ValueError('Changed provenance; use new output')
        temporal.validate_progress(output, state)
        return state
    if any(p.name != '.running.lock' for p in output.iterdir()):
        raise ValueError('Nonempty output')
    state = dict(provenance=provenance, status='in_progress', completed=[], files={})
    for name in CODE:
        shutil.copyfile(Path(__file__).with_name(name), output/name)
        state['files'][name] = digest(output/name)
    atomic_json(cp, state)
    return state


def replay(args):
    packet, control, output = args.observations.resolve(), args.control.resolve(), args.output.resolve()
    for folder in (packet, control):
        state = read(folder/'progress.json')
        temporal.validate_progress(folder, state)
        if state['status'] != 'complete':
            raise ValueError('Incomplete source packet')
    provenance = dict(source_sha256=digest(packet/'progress.json'), control_sha256=digest(control/'progress.json'),
                      settings=SETTINGS, temporal_settings=temporal.SETTINGS, flow_settings=temporal.FLOW_CONFIG,
                      kalman_settings=temporal.KALMAN_SETTINGS, arms=list(ARMS),
                      code_hashes={n: digest(Path(__file__).with_name(n)) for n in CODE},
                      packages={n: importlib.metadata.version(n) for n in ('numpy', 'scipy', 'opencv-python', 'Pillow')})
    state = start(output, provenance)
    if state['status'] == 'complete':
        print('Upper identity packet verified; no inference or replay.')
        return
    cv2.setNumThreads(1)
    for i in range(len(state['completed']), min(42, len(state['completed'])+args.batch_size)):
        obs = read(packet/f'frame_{i:03d}.json')
        frame = cv2.imread(str(packet/obs['image']))
        names, diagnostics = [], {}
        bank_name = f"banks_{obs['clip']}.json"
        if obs['observation'] == 0:
            full, _ = temporal.initialize(frame, obs['seeds'])
            upper, banks, masks = initialize(frame, obs['seeds'])
            states = dict(full_control=full, upper_motion=copy.deepcopy(upper), upper_appearance=copy.deepcopy(upper))
            atomic_json(output/bank_name, banks)
            names.append(bank_name)
            for row in range(2):
                for j, m in masks[row].items():
                    name = f"seed_{obs['clip']}_{row}_{j}.png"
                    if not cv2.imwrite(str(output/name), m):
                        raise ValueError('Mask write failed')
                    names.append(name)
        else:
            banks = read(output/bank_name)
            last = read(output/f'frame_{i-1:03d}.json')
            previous_obs = read(packet/f'frame_{i-1:03d}.json')
            if last['clip'] != obs['clip'] or previous_obs['frame']+3 != obs['frame']:
                raise ValueError('Broken temporal order')
            previous = cv2.imread(str(packet/previous_obs['image']))
            dt = obs['pts_s']-last['pts_s']
            states = {}
            states['full_control'], diagnostics['full_control'] = temporal.advance(
                previous, frame, last['states']['full_control'], obs['candidates'], 'motion_appearance', 'flow_kalman', dt)
            for arm in ARMS[1:]:
                states[arm], diagnostics[arm] = advance(previous, frame, last['states'][arm], obs['candidates'], banks, arm, dt)
        baseline = read(control/f'frame_{i:03d}.json')
        if states['full_control'] != baseline['states']['motion_appearance']:
            raise ValueError('Control state changed')
        if obs['observation'] and diagnostics['full_control'] != baseline['diagnostics']['motion_appearance']:
            raise ValueError('Control diagnostics changed')
        record = dict(clip=obs['clip'], frame=obs['frame'], observation=obs['observation'], pts_s=obs['pts_s'],
                      states=states, diagnostics=diagnostics, identity_verified=False, accuracy=None, control_exact=True)
        name = f'frame_{i:03d}.jpg'
        preview(frame, record, obs).save(output/name, quality=92)
        names.append(name)
        temporal.save_case(output, state, i, record, names)
        print(f'Upper identity {i+1}/42; control exact', flush=True)
    if len(state['completed']) == 42:
        summary = dict(clips=[], accuracy=None, automatic_deployment=False, new_inferences=0,
                       note='Assisted initialization; unverified candidate counts, not accuracy.')
        for clip, plan in enumerate(temporal.PLAN):
            rows = [read(output/f'frame_{clip*21+k:03d}.json') for k in range(1, 21)]
            arms = {}
            for arm in ARMS:
                arms[arm] = {t: dict(candidate_observations=sum(r['states'][arm][j]['candidate_index'] is not None for r in rows),
                                     supported_leg_chains=sum(len(r['states'][arm][j]['supported_legs']) for r in rows),
                                     final_decision=rows[-1]['states'][arm][j]['decision']) for j, t in enumerate('AB')}
            summary['clips'].append(dict(video=plan['video'], nonseed_observations=20, arms=arms))
        temporal.finish(output, state, summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--observations', type=Path, required=True)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=14)
    args = parser.parse_args()
    if not 1 <= args.batch_size <= 42:
        parser.error('Use 1..42 observations')
    args.output.mkdir(parents=True, exist_ok=True)
    lock = args.output/'.running.lock'
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        os.write(fd, str(os.getpid()).encode('ascii'))
        os.close(fd)
        replay(args)
    finally:
        lock.unlink()
