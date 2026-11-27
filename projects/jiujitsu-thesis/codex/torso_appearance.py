"""Frozen multiregion torso appearance ablation; no identity ground truth."""
import argparse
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

ARMS = ('narrow_control', 'expanded_pooled', 'distinct_parts')
SETTINGS = dict(depth_edges=[.15, .35, .55, .75], width_min=.35, width_max=.9,
                min_axis=20., min_pixels=48, min_fraction=.25, distinct_threshold=.65,
                smoothing=1e-6, rival_weight=1., background_weight=1.,
                background_ring=15, required_parts=2, bins=[12, 4, 4], frozen=True)
CODE = ('torso_appearance.py', *temporal.CODE)


def regions(points, shape):
    """A geometric sampling envelope, not inferred anatomy or segmentation."""
    h, w = shape[:2]
    out = np.zeros((6, h, w), np.uint8)
    if any(points[j] is None for j in (2, 5, 8, 11)):
        return out
    p = np.asarray([points[j] for j in (2, 5, 8, 11)], float)
    if (p.shape != (4, 2) or not np.isfinite(p).all() or (p < 0).any()
            or (p[:, 0] >= w).any() or (p[:, 1] >= h).any()):
        return out
    shoulder, hip = p[:2].mean(axis=0), p[2:].mean(axis=0)
    axis = hip - shoulder
    length = np.linalg.norm(axis)
    if length < SETTINGS['min_axis']:
        return out
    forward = axis / length
    lateral = np.array([-forward[1], forward[0]])
    width = np.clip(max(np.linalg.norm(p[0]-p[1]), .8*np.linalg.norm(p[2]-p[3])),
                    SETTINGS['width_min']*length, SETTINGS['width_max']*length)
    # Evaluate only the envelope's bounding rectangle, with disjoint half-open cells.
    corners = np.array([shoulder + d*axis + s*width*lateral
                        for d in (.15, .75) for s in (-.5, .5)])
    x0, y0 = np.maximum(0, np.floor(corners.min(axis=0)).astype(int))
    x1, y1 = np.minimum([w, h], np.ceil(corners.max(axis=0)).astype(int)+1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    delta = np.stack([xx-shoulder[0], yy-shoulder[1]], axis=-1)
    depth, side = delta @ forward / length, delta @ lateral / width
    for band, (lo, hi) in enumerate(zip(SETTINGS['depth_edges'][:-1], SETTINGS['depth_edges'][1:])):
        for half, (left, right) in enumerate(((-.5, 0), (0, .5))):
            cell = (depth >= lo) & (depth < hi) & (side >= left) & (side < right)
            out[2*band+half, y0:y1, x0:x1] = cell.astype(np.uint8)*255
    return out


def union(parts):
    return parts.max(axis=0)


def color_bins(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.int32)
    return (hsv[:, :, 0]*12//180)*16 + (hsv[:, :, 1]//64)*4 + hsv[:, :, 2]//64


def histogram(bins, mask):
    values = bins[mask > 0]
    if len(values) < SETTINGS['min_pixels']:
        return None
    counts = np.bincount(values, minlength=192).astype(float)
    return counts/counts.sum()


def contrast(own, rival, background):
    if any(x is None for x in (own, rival, background)):
        return None
    a, b, c = [np.asarray(x, float)+SETTINGS['smoothing'] for x in (own, rival, background)]
    return a/(a+SETTINGS['rival_weight']*b+SETTINGS['background_weight']*c)


def describe_parts(bins, parts, lookup):
    descriptions, stats, selected_masks = [], [], []
    for i, mask in enumerate(parts):
        area = int(np.count_nonzero(mask))
        selected = np.zeros_like(mask)
        if lookup is not None:
            selected[(mask > 0) & (np.asarray(lookup)[bins] >= SETTINGS['distinct_threshold'])] = 255
        n = int(np.count_nonzero(selected))
        valid = n >= SETTINGS['min_pixels'] and n >= SETTINGS['min_fraction']*area
        hist = histogram(bins, selected) if valid else None
        if hist is not None:
            descriptions.append(dict(part=i, descriptor=np.sqrt(hist).tolist()))
        stats.append(dict(part=i, area=area, selected=n, valid=hist is not None))
        selected_masks.append(selected)
    return descriptions, stats, np.asarray(selected_masks)


def build_banks(frame, seeds):
    bins = color_bins(frame)
    masks = [regions(s['xy_openpose18'], frame.shape) for s in seeds]
    overlap = (union(masks[0]) > 0) & (union(masks[1]) > 0)
    for parts in masks:
        parts[:, overlap] = 0
    combined = np.maximum(union(masks[0]), union(masks[1]))
    size = 2*SETTINGS['background_ring']+1
    background = cv2.dilate(combined, np.ones((size, size), np.uint8))
    background[(combined > 0) | overlap] = 0
    pooled = [histogram(bins, union(p)) for p in masks]
    back = histogram(bins, background)
    banks, selected = [], []
    for j in range(2):
        lookup = contrast(pooled[j], pooled[1-j], back)
        parts, stats, filtered = describe_parts(bins, masks[j], lookup)
        banks.append(dict(target='AB'[j], pooled=None if pooled[j] is None else np.sqrt(pooled[j]).tolist(),
                          lookup=None if lookup is None else lookup.tolist(), parts=parts, statistics=stats,
                          valid=len(parts) >= SETTINGS['required_parts'], identity_verified=False))
        selected.append(filtered)
    return banks, masks, selected


def part_distance(reference, candidate):
    if min(len(reference), len(candidate)) < SETTINGS['required_parts']:
        return None, []
    from scipy.optimize import linear_sum_assignment
    cost = np.array([[temporal.appearance_distance(a['descriptor'], b['descriptor'])
                      for b in candidate] for a in reference])
    rows, cols = linear_sum_assignment(cost)
    pairs = sorted((dict(seed_part=reference[r]['part'], candidate_part=candidate[c]['part'],
                         distance=float(cost[r, c])) for r, c in zip(rows, cols)),
                   key=lambda p: (p['distance'], p['seed_part'], p['candidate_part']))[:SETTINGS['required_parts']]
    return float(np.mean([p['distance'] for p in pairs])), pairs


def score_candidates(frame, candidates, banks):
    bins = color_bins(frame)
    result = []
    for c in candidates:
        masks = regions(c['xy_openpose18'], frame.shape)
        pooled = histogram(bins, union(masks))
        scores = dict(expanded_pooled=[], distinct_parts=[])
        for bank in banks:
            score = temporal.appearance_distance(bank['pooled'], None if pooled is None else np.sqrt(pooled).tolist())
            scores['expanded_pooled'].append(dict(distance=score, support=score is not None))
            parts, stats, _ = describe_parts(bins, masks, bank['lookup'])
            score, pairs = part_distance(bank['parts'], parts) if bank['valid'] else (None, [])
            scores['distinct_parts'].append(dict(distance=score, support=score is not None,
                                                 pairs=pairs, statistics=stats, bank_valid=bank['valid']))
        result.append(scores)
    return result


def appearance_costs(states, candidates, descs, arm, scores, banks):
    if arm not in ARMS[1:]:
        raise ValueError('Unknown experimental appearance arm')
    cost, diagnostics = temporal.costs_for(states, candidates, descs, 'motion')
    for row in range(2):
        for col in range(len(candidates)):
            d = diagnostics[row][col]
            own, rival = scores[col][arm][row], scores[col][arm][1-row]
            d.update(appearance=own['distance'], rival=rival['distance'], evidence=own,
                     rival_evidence=rival, rival_no_support=False)
            if not np.isfinite(cost[row, col]):
                continue
            cost[row, col] = np.inf
            if arm == 'distinct_parts' and not all(b['valid'] for b in banks):
                d['reason'] = 'insufficient_seed_parts'
                continue
            if own['distance'] is None:
                d['reason'] = 'insufficient_candidate_appearance'
                continue
            # Lack of rival-colored parts is not a calibrated identity probability.
            other = rival['distance']
            if other is None and arm == 'distinct_parts':
                other = 1.
                d['rival_no_support'] = True
            d['reason'] = 'appearance_gate'
            if other is None or own['distance'] > .55 or other-own['distance'] < .08:
                continue
            cost[row, col] = .5*d['motion']/.8 + .5*own['distance']/.55
            d['reason'] = 'eligible_candidate'
    return cost, diagnostics


def draw(frame, states, label):
    sheet = Image.new('RGB', (1200, 760), 'white')
    d = ImageDraw.Draw(sheet)
    d.text((8, 8), label+' | unverified candidates, NOT accuracy', fill='black')
    for slot, arm in enumerate(ARMS):
        pic = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        p = ImageDraw.Draw(pic)
        for s in states[arm]:
            if s['seed_only'] or s.get('decision') == 'unverified_candidate':
                u = s['upper']
                color = '#00bcd4' if s['target'] == 'A' else '#ff4040'
                p.line([tuple(u[1]), tuple(u[0]), tuple(u[2])], fill=color, width=5)
                p.text(tuple(u[0]), s['target'], fill='white', stroke_width=2, stroke_fill='black')
        pic.thumbnail((390, 630))
        sheet.paste(pic, (slot*400+(400-pic.width)//2, 50))
        d.text((slot*400+8, 29), arm, fill='black')
        for j, s in enumerate(states[arm]):
            d.text((slot*400+8, 700+j*18), s['target']+': '+s.get('decision', 'seed'), fill='black')
    return sheet


def seed_sheet(frame, masks, selected, banks):
    sheet = Image.new('RGB', (1000, 680), 'white')
    d = ImageDraw.Draw(sheet)
    for row in range(2):
        for col, parts in enumerate((masks[row], selected[row])):
            visible = np.where((union(parts) > 0)[:, :, None], frame, (frame*.12).astype(np.uint8))
            ys, xs = np.where(union(masks[row]) > 0)
            if len(xs):
                visible = visible[max(0, ys.min()-12):ys.max()+13, max(0, xs.min()-12):xs.max()+13]
            pic = Image.fromarray(cv2.cvtColor(visible, cv2.COLOR_BGR2RGB))
            pic.thumbnail((475, 280))
            sheet.paste(pic, (col*500+(500-pic.width)//2, row*330+35))
            d.text((col*500+8, row*330+8), 'AB'[row]+(' envelope' if col == 0 else ' distinctive-color selection'), fill='black')
        d.text((8, row*330+310), f"valid parts={len(banks[row]['parts'])}/6; not a clothing/skin segmentation", fill='black')
    return sheet


def start(output, provenance):
    cp = output/'progress.json'
    if cp.exists():
        state = read(cp)
        if state['provenance'] != provenance:
            raise ValueError('Changed provenance; use a new output')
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
    output, packet, control = args.output.resolve(), args.observations.resolve(), args.control.resolve()
    for folder in (packet, control):
        p = read(folder/'progress.json')
        temporal.validate_progress(folder, p)
        if p['status'] != 'complete':
            raise ValueError('Completed input packets required')
    provenance = dict(observations_sha256=digest(packet/'progress.json'), control_sha256=digest(control/'progress.json'),
                      settings=SETTINGS, temporal_settings=temporal.SETTINGS, kalman_settings=temporal.KALMAN_SETTINGS,
                      flow_settings=temporal.FLOW_CONFIG, arms=list(ARMS), motion_model='flow_kalman',
                      code_hashes={n: digest(Path(__file__).with_name(n)) for n in CODE},
                      packages={n: importlib.metadata.version(n) for n in ('numpy', 'scipy', 'opencv-python', 'Pillow')})
    state = start(output, provenance)
    if state['status'] == 'complete':
        print('Verified complete appearance packet; no inference/replay.')
        return
    cv2.setNumThreads(1)
    for i in range(len(state['completed']), min(42, len(state['completed'])+args.batch_size)):
        obs = read(packet/f'frame_{i:03d}.json')
        frame = cv2.imread(str(packet/obs['image']))
        names = []
        bank_name = f"banks_{obs['clip']}.json"
        if obs['observation'] == 0:
            initial, _ = temporal.initialize(frame, obs['seeds'])
            banks, masks, selected = build_banks(frame, obs['seeds'])
            atomic_json(output/bank_name, banks)
            preview = f"banks_{obs['clip']}.jpg"
            seed_sheet(frame, masks, selected, banks).save(output/preview, quality=95)
            names.extend([bank_name, preview])
            states = {arm: copy.deepcopy(initial) for arm in ARMS}
            diagnostics, scores = {}, []
        else:
            banks = read(output/bank_name)
            last = read(output/f'frame_{i-1:03d}.json')
            previous_obs = read(packet/f'frame_{i-1:03d}.json')
            if last['clip'] != obs['clip'] or previous_obs['frame']+3 != obs['frame']:
                raise ValueError('Broken temporal order')
            previous = cv2.imread(str(packet/previous_obs['image']))
            scores = score_candidates(frame, obs['candidates'], banks)
            states, diagnostics = {}, {}
            callback = lambda s, c, d, a: appearance_costs(s, c, d, a, scores, banks)
            for arm in ARMS:
                states[arm], diagnostics[arm] = temporal.advance(
                    previous, frame, last['states'][arm], obs['candidates'],
                    'motion_appearance' if arm == 'narrow_control' else arm,
                    'flow_kalman', obs['pts_s']-last['pts_s'],
                    None if arm == 'narrow_control' else callback)
        baseline = read(control/f'frame_{i:03d}.json')
        if states['narrow_control'] != baseline['states']['motion_appearance']:
            raise ValueError('Control does not exactly reproduce previous states')
        if obs['observation'] and diagnostics['narrow_control'] != baseline['diagnostics']['motion_appearance']:
            raise ValueError('Control diagnostics changed')
        name = f'frame_{i:03d}.jpg'
        draw(frame, states, f"{obs['video']} frame {obs['frame']}").save(output/name, quality=92)
        names.append(name)
        record = dict(clip=obs['clip'], frame=obs['frame'], observation=obs['observation'], pts_s=obs['pts_s'],
                      states=states, diagnostics=diagnostics, appearance_scores=scores,
                      control_exact=True, identity_verified=False, accuracy=None)
        temporal.save_case(output, state, i, record, names)
        print(f'Appearance observation {i+1}/42; control exact', flush=True)
    if len(state['completed']) == 42:
        summary = dict(clips=[], accuracy=None, automatic_deployment=False, control_exact_observations=42,
                       note='Counts are candidate assignments, not accuracy; assisted initial pose seeds.')
        for clip, plan in enumerate(temporal.PLAN):
            records = [read(output/f'frame_{clip*21+k:03d}.json') for k in range(1, 21)]
            arms = {arm: {t: dict(candidate_observations=sum(r['states'][arm][j]['candidate_index'] is not None for r in records),
                                  final_decision=records[-1]['states'][arm][j]['decision']) for j, t in enumerate('AB')} for arm in ARMS}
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
