"""Experimental offline, exclusive leg ownership on cached observed heatmap peaks.

This is a bounded custom decoder inspired by spatio-temporal pose graphs, not
an implementation of the PoseTrack paper or a calibrated accuracy estimator.
"""
import argparse
from collections import Counter
import copy
import importlib.util
import os
from itertools import product
from pathlib import Path
import shutil
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from recovery_probe import atomic_json, digest, read
from torso_paf_probe import PAF_IDS, affinity, to_image, to_map
from torso_temporal import validate_progress

SETTINGS = dict(max_peaks_per_type=6, max_options_per_slot=3,
                null_cost=0., unanchored_cost=.35, switch_cost=.4,
                motion_weight=.8, max_joint_step_scale=.65,
                ambiguity_margin=.1, max_bridge_observations=2,
                max_step_seconds=.16, max_bridge_seconds=.4,
                conflict_radius_scale=.025, current_candidates_only=True,
                offline_future_context=True, identity_verified=False,
                measurement_eligible=False)
SLOTS = (('A', 'right'), ('A', 'left'), ('B', 'right'), ('B', 'left'))
LEGS = {'right': ((8, 9, 10), (6, 7, 8)),
        'left': ((11, 12, 13), (9, 10, 11))}
CODE = ('joint_ownership_graph.py', 'torso_paf_probe.py', 'torso_temporal.py',
        'temporal_flow_probe.py', 'recovery_probe.py')


def exclusive(a, b, radius):
    if a is None or b is None:
        return True
    if set(a['peak_ids']) & set(b['peak_ids']):
        return False
    # Opposite-side heatmaps can duplicate the same physical joint.
    return bool(np.all(np.linalg.norm(np.asarray(a['xy'])-b['xy'], axis=1) > radius))


def frame_states(options, radius):
    if len(options) != 4 or radius < 0 or not np.isfinite(radius):
        raise ValueError('Four leg slots and a finite conflict radius required')
    states, costs = [], []
    for state in product(*(range(len(x)+1) for x in options)):
        chosen = [None if n == 0 else options[k][n-1] for k, n in enumerate(state)]
        if not all(exclusive(chosen[i], chosen[j], radius) for i in range(4) for j in range(i)):
            continue
        states.append(state)
        costs.append(sum(0. if c is None else c['unary'] for c in chosen))
    return np.asarray(states, dtype=int), np.asarray(costs, dtype=float)


def step_cost(a, b, scale, dt):
    if scale <= 0 or dt <= 0 or not np.isfinite([scale, dt]).all():
        raise ValueError('Invalid motion scale or time')
    if a is None and b is None:
        return 0.
    if a is None or b is None:
        return SETTINGS['switch_cost']
    if dt > SETTINGS['max_step_seconds']:
        return np.inf
    distance = np.linalg.norm(np.asarray(a['xy'])-b['xy'], axis=1)/scale
    if not np.isfinite(distance).all():
        raise ValueError('Nonfinite candidate')
    if distance.max() > SETTINGS['max_joint_step_scale']:
        return np.inf
    return float(SETTINGS['motion_weight']*distance.mean())


def transitions(before, after, states_a, states_b, scales, dt):
    result = np.zeros((len(states_a), len(states_b)))
    for slot in range(4):
        aa, bb = [None, *before[slot]], [None, *after[slot]]
        cost = np.array([[step_cost(a, b, scales[slot//2], dt) for b in bb] for a in aa])
        result += cost[states_a[:, slot, None], states_b[None, :, slot]]
    return result


def decode(frames, temporal=True):
    """Exact forward/backward DP over the retained, explicitly bounded state sets."""
    if not frames:
        raise ValueError('Empty clip')
    tables = [frame_states(f['options'], f['conflict_radius']) for f in frames]
    states, unary = zip(*tables)
    if not temporal:
        marginal = [x-x.min() for x in unary]
        path = [int(x.argmin()) for x in unary]
        total = float(sum(x.min() for x in unary))
    else:
        links = [transitions(frames[t-1]['options'], frames[t]['options'], states[t-1], states[t],
                             frames[t]['scales'], frames[t]['pts_s']-frames[t-1]['pts_s'])
                 for t in range(1, len(frames))]
        forward, backptr = [unary[0].copy()], []
        for t, link in enumerate(links, 1):
            costs = forward[-1][:, None]+link
            backptr.append(costs.argmin(axis=0))
            forward.append(unary[t]+costs.min(axis=0))
        total = float(forward[-1].min())
        path = [int(forward[-1].argmin())]
        for ptr in reversed(backptr):
            path.append(int(ptr[path[-1]]))
        path.reverse()
        backward = [None]*len(frames)
        backward[-1] = np.zeros(len(states[-1]))
        for t in range(len(frames)-2, -1, -1):
            backward[t] = (links[t]+unary[t+1][None, :]+backward[t+1][None, :]).min(axis=1)
        marginal = [f+b-total for f, b in zip(forward, backward)]
    selected, accepted = [], []
    for t, frame in enumerate(frames):
        row, decisions = states[t][path[t]], []
        selected.append(row.tolist())
        for slot, option_id in enumerate(row):
            alt = marginal[t][states[t][:, slot] != option_id]
            gap = float(alt.min()) if len(alt) else None
            candidate = frame['options'][slot][option_id-1] if option_id else None
            stable = candidate is not None and (gap is None or gap >= SETTINGS['ambiguity_margin']-1e-9)
            decisions.append(dict(option=int(option_id), margin=gap, xy=None,
                                  status='withheld', reason='null' if candidate is None else 'ambiguous_assignment',
                                  stable=stable, direct_anchor=bool(candidate and candidate['direct_anchor']),
                                  identity_verified=False, measurement_eligible=False))
        accepted.append(decisions)
    for t, row in enumerate(accepted):
        for slot, decision in enumerate(row):
            if not decision['stable']:
                continue
            valid = decision['direct_anchor']
            support = [t] if valid else []
            if temporal and not valid:
                ends = []
                for direction in (-1, 1):
                    for distance in range(1, SETTINGS['max_bridge_observations']+2):
                        j = t+direction*distance
                        if not 0 <= j < len(frames) or not accepted[j][slot]['stable']:
                            break
                        if accepted[j][slot]['direct_anchor']:
                            ends.append(j)
                            break
                if len(ends) == 2:
                    left, right = sorted(ends)
                    valid = (right-left-1 <= SETTINGS['max_bridge_observations'] and
                             frames[right]['pts_s']-frames[left]['pts_s'] <= SETTINGS['max_bridge_seconds'])
                    support = [left, right] if valid else []
            if valid:
                candidate = frames[t]['options'][slot][decision['option']-1]
                decision.update(xy=copy.deepcopy(candidate['xy']), status='unverified_candidate',
                                reason='direct_body_link' if decision['direct_anchor'] else 'two_sided_observed_bridge',
                                support_observations=support, peak_ids=candidate['peak_ids'])
            else:
                decision['reason'] = 'no_two_sided_anchor'
    return dict(total_cost=total, selected=selected, decisions=accepted,
                state_counts=[len(x) for x in states], offline=temporal)


def observed_neck(state):
    upper = state.get('observed_upper', {})
    if not (state.get('seed_only') or state.get('decision') == 'unverified_candidate'):
        return None
    if '1' not in upper or not any(j in upper for j in ('2', '5')):
        return None
    return upper['1']


def extract_options(raw, tracks, shape, extractor):
    heatmaps, pafs = raw['heatmaps'], raw['pafs']
    scale, pad = float(raw['scale']), raw['pad']
    offset = raw['crop'][:2] if 'crop' in raw else np.zeros(2)
    typed, count = [], 0
    for j in range(18):
        count += extractor(heatmaps[:, :, j].copy(), typed, count)
    height, width = shape[:2]
    before = [len(x) for x in typed]
    peaks = []
    for group in typed:
        mapped = []
        for x, y, score, index in group:
            xy = to_image([x, y], scale, pad, offset)
            if np.isfinite(xy).all() and 0 <= xy[0] < width and 0 <= xy[1] < height:
                mapped.append(dict(map=[float(x), float(y)], xy=xy.tolist(), score=float(score), id=int(index)))
        peaks.append(sorted(mapped, key=lambda p: (-p['score'], p['id']))[:SETTINGS['max_peaks_per_type']])
    pools = {}
    for side, (joint_ids, edge_ids) in LEGS.items():
        chains = []
        for triple in product(*(peaks[j] for j in joint_ids)):
            thigh = affinity(pafs[:, :, PAF_IDS[edge_ids[1]]], triple[0]['map'], triple[1]['map'])
            if not thigh['supported']:
                continue
            shin = affinity(pafs[:, :, PAF_IDS[edge_ids[2]]], triple[1]['map'], triple[2]['map'])
            if not shin['supported']:
                continue
            owner = []
            for state in tracks:
                neck = observed_neck(state)
                owner.append(affinity(pafs[:, :, PAF_IDS[edge_ids[0]]],
                                      None if neck is None else to_map(neck, scale, pad, offset), triple[0]['map']))
            chains.append(dict(peak_ids=[p['id'] for p in triple], joint_ids=list(joint_ids),
                               xy=[p['xy'] for p in triple], heat_scores=[p['score'] for p in triple],
                               limb_evidence=[thigh, shin], body_links=owner,
                               quality=float(np.mean([np.clip(p['score'], 0., 1.) for p in triple]))))
        pools[side] = chains
    options, diagnostics = [], []
    for row in range(2):
        for side in ('right', 'left'):
            eligible = []
            for chain in pools[side]:
                own, rival = chain['body_links'][row], chain['body_links'][1-row]
                # A supported connection only to the other athlete forbids ownership.
                if rival['supported'] and not own['supported']:
                    continue
                direct = own['supported'] and not rival['supported']
                value = copy.deepcopy(chain)
                value.update(direct_anchor=direct,
                             unary=-(.6+.4*chain['quality']) if direct else SETTINGS['unanchored_cost'])
                eligible.append(value)
            eligible.sort(key=lambda c: (c['unary'], -c['quality'], c['peak_ids']))
            options.append(eligible[:SETTINGS['max_options_per_slot']])
            diagnostics.append(dict(pool=len(pools[side]), eligible=len(eligible),
                                    retained=len(options[-1]), truncated=max(0, len(eligible)-len(options[-1]))))
    return options, dict(raw_peak_counts=before, retained_peak_counts=[len(x) for x in peaks],
                         slots=diagnostics, whole_leg_pool={k: len(v) for k, v in pools.items()})


def draw_comparison(rgb, observation, tracks, frames, spatial, sequence, index):
    canvas = Image.new('RGB', (1440, 880), 'white')
    labels = ['Previous grouped legs', 'Exclusive spatial graph', 'Offline temporal graph']
    for panel in range(3):
        pic = Image.fromarray(rgb.copy())
        draw = ImageDraw.Draw(pic)
        for row, track in enumerate(tracks):
            color = '#00c9de' if row == 0 else '#f44336'
            upper = track.get('observed_upper', {})
            for j in ('2', '5'):
                if '1' in upper and j in upper:
                    draw.line([tuple(upper['1']), tuple(upper[j])], fill=color, width=5)
            for side_index, side in enumerate(('right', 'left')):
                if panel == 0:
                    candidate = track.get('lower_body_candidates', {}).get(side)
                    xy = candidate['xy'] if candidate else None
                else:
                    decision = (spatial if panel == 1 else sequence)['decisions'][index][2*row+side_index]
                    xy = decision['xy']
                if xy is not None:
                    draw.line([tuple(p) for p in xy], fill=color, width=5)
                    for j, (x, y) in zip(('H', 'K', 'A'), xy):
                        draw.ellipse((x-5, y-5, x+5, y+5), fill=color)
                        draw.text((x+6, y), 'AB'[row]+side[0]+j, fill='white', stroke_width=1, stroke_fill='black')
        pic.thumbnail((470, 740))
        canvas.paste(pic, (panel*480+(480-pic.width)//2, 65))
        ImageDraw.Draw(canvas).text((panel*480+8, 35), labels[panel], fill='black')
        if panel:
            n = sum(d['xy'] is not None for d in (spatial if panel == 1 else sequence)['decisions'][index])
            ImageDraw.Draw(canvas).text((panel*480+8, 815), f'{n}/4 unverified leg candidates', fill='black')
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), f"{observation['video']} frame {observation['frame']} | cyan A / red B | NOT verified anatomy or ID", fill='black')
    draw.text((8, 850), 'No line = withheld. Current observed candidates only; no invisible-joint filling. Future context: offline only.', fill='black')
    return canvas


def run(args):
    common = args.root/'data/derived/two_athlete'
    observations, tracking = common/'torso_temporal_observations_v1', common/'learned_identity_selective_v1'
    for folder in (observations, tracking):
        progress = read(folder/'progress.json')
        validate_progress(folder, progress)
        if progress['status'] != 'complete':
            raise ValueError('Completed observations/tracks required')
    vendor_file = common/'vendor/lightweight-openpose/modules/keypoints.py'
    source_progress = read(observations/'progress.json')
    old_progress = read(common/'torso_paf_v1/progress.json')
    expected = old_progress['provenance']['vendor_python_hashes']['modules/keypoints.py']
    if digest(vendor_file) != expected:
        raise ValueError('Author peak extractor changed')
    raw_folder = args.raw_packet or observations
    if args.raw_packet:
        rp = read(raw_folder/'progress.json')
        validate_progress(raw_folder, rp)
        if rp['status'] != 'complete' or rp['provenance']['observations'] != digest(observations/'progress.json'):
            raise ValueError('Raw packet source/completion mismatch')
    provenance = dict(settings=SETTINGS, sources={p.name: digest(p/'progress.json') for p in (observations, tracking)},
                      raw_packet=digest(raw_folder/'progress.json'),
                      extractor_sha256=expected, code={n: digest(Path(__file__).with_name(n)) for n in CODE},
                      numpy=np.__version__, opencv=cv2.__version__,
                      seed_selection=source_progress['provenance']['seed_selection'])
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    progress_file = output/'progress.json'
    if progress_file.exists():
        cp = read(progress_file)
        if cp['provenance'] != provenance:
            raise ValueError('Changed experiment; use new output')
        validate_progress(output, cp, expected=2)
        if cp['status'] == 'complete':
            print('Complete graph experiment verified; no recomputation')
            return
    else:
        if any(p.name != '.running.lock' for p in output.iterdir()):
            raise ValueError('Output must be empty')
        cp = dict(provenance=provenance, status='in_progress', completed=[], files={})
        for n in CODE:
            shutil.copyfile(Path(__file__).with_name(n), output/n)
            cp['files'][n] = digest(output/n)
        atomic_json(progress_file, cp)
    spec = importlib.util.spec_from_file_location('bjj_author_peaks', vendor_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for clip in range(len(cp['completed']), min(2, len(cp['completed'])+args.batch_clips)):
        frames, records, tracks_list = [], [], []
        start = time.perf_counter()
        for i in range(clip*21, (clip+1)*21):
            obs = read(observations/f'frame_{i:03d}.json')
            tracks = read(tracking/f'frame_{i:03d}.json')['states']['selective_recovery']
            bgr = cv2.imread(str(observations/obs['image']))
            with np.load(raw_folder/obs['raw'], allow_pickle=False) as raw:
                options, diagnostic = extract_options(raw, tracks, bgr.shape, module.extract_keypoints)
            frames.append(dict(options=options, diagnostics=diagnostic, pts_s=obs['pts_s'],
                               scales=[s['scale'] for s in tracks],
                               conflict_radius=SETTINGS['conflict_radius_scale']*min(s['scale'] for s in tracks)))
            records.append(obs)
            tracks_list.append(tracks)
        spatial, sequence = decode(frames, False), decode(frames, True)
        names, counts = [], Counter()
        for i, (obs, tracks) in enumerate(zip(records, tracks_list)):
            global_index = clip*21+i
            for arm, result in (('spatial', spatial), ('temporal', sequence)):
                for d in result['decisions'][i]:
                    counts[arm+'_'+d['reason']] += 1
                    counts[arm+'_candidates'] += d['xy'] is not None
            counts['previous_candidates'] += sum(len(s.get('lower_body_candidates', {})) for s in tracks)
            counts['peaks_outside_or_truncated'] += sum(a-b for a, b in zip(frames[i]['diagnostics']['raw_peak_counts'], frames[i]['diagnostics']['retained_peak_counts']))
            counts['option_truncations'] += sum(d['truncated'] for d in frames[i]['diagnostics']['slots'])
            name = f'frame_{global_index:03d}.json'
            atomic_json(output/name, dict(video=obs['video'], frame=obs['frame'], pts_s=obs['pts_s'], graph=frames[i],
                                         spatial=spatial['decisions'][i], temporal=sequence['decisions'][i],
                                         spatial_selected=spatial['selected'][i], temporal_selected=sequence['selected'][i],
                                         identity_verified=False, measurement_eligible=False, accuracy=None))
            names.append(name)
            image_name = f'compare_{global_index:03d}.jpg'
            rgb = cv2.cvtColor(cv2.imread(str(observations/obs['image'])), cv2.COLOR_BGR2RGB)
            draw_comparison(rgb, obs, tracks, frames, spatial, sequence, i).save(output/image_name, quality=95)
            names.append(image_name)
        name = f'clip_{clip}.json'
        atomic_json(output/name, dict(counts=dict(counts), spatial_cost=spatial['total_cost'],
                                     temporal_cost=sequence['total_cost'], state_counts=sequence['state_counts'],
                                     accuracy=None, frames=21, leg_opportunities=84, includes_seed_frame=True))
        names.append(name)
        for n in names:
            cp['files'][n] = digest(output/n)
        cp['completed'].append(clip)
        atomic_json(progress_file, cp)
        print(f'Clip {clip}: {dict(counts)}; computation/render seconds={time.perf_counter()-start:.2f}', flush=True)
    if cp['completed'] == [0, 1]:
        cp['status'] = 'complete'
        atomic_json(progress_file, cp)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('D:/Assign/JIUJITSU'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--raw-packet', type=Path)
    parser.add_argument('--batch-clips', type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    lock = args.output/'.running.lock'
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        os.write(fd, str(os.getpid()).encode('ascii'))
        os.close(fd)
        run(args)
    finally:
        lock.unlink()
