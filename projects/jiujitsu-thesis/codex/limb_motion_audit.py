"""Read-only inference audit; results are development hypotheses, never GT."""
import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from recovery_probe import read, digest, atomic_json
from upper_sequence_experiment import verify_files
from upper_hypothesis_groups import group_candidates, observation
from limb_hypothesis_tracker import SIDES
from limb_hypothesis_experiment import summarize
from environment_pose_probe import read_image


def run(a):
    common = a.root/'data/derived/two_athlete'
    folders = {name: common/name for name in ('limb_hypothesis_v1', 'limb_hypothesis_raft_v1', 'raft_flow_v1',
               'limb_parts_ablation_v1', 'schp_parts_v1', 'schp_parts_sequence_v1')}
    total = 0
    for path in folders.values():
        state = read(path/'checkpoint.json')
        if state['status'] != 'complete': raise ValueError('Incomplete experiment: '+str(path))
        verify_files(path, state['files']); total += len(state['files'])
    planpath = common/'upper_sequence_frames_v1/sequence_plan.json'
    plan = read(planpath)
    verify_files(planpath.parent, plan['files'])
    raw = common/'upper_sequence_rtmo_v1'
    verify_files(raw, read(raw/'checkpoint.json')['files'])
    baseline = common/'upper_sequence_analysis_v1'
    verify_files(baseline, read(baseline/'checkpoint.json')['files'])
    counters = Counter(); counts = {}; gains = []; losses = []
    for clip in plan['clips']:
        name = clip['name']; expected = read(baseline/(name+'.json'))['records']
        variants = {f: read(p/(name+'.json')) for f, p in folders.items() if f.startswith('limb_hypothesis') or f == 'limb_parts_ablation_v1'}
        counts[name] = {}
        for folder, result in variants.items():
            modes = list(result['records'][0]['conditions'])
            for mode in modes:
                actual = summarize(result['records'], mode)
                if actual != result['summary'][mode]: raise ValueError('Summary count mismatch')
                counts[name][mode] = actual
        for i, obs in enumerate(clip['observations']):
            task = obs['task']; path = Path(obs['result']) if obs['reused'] else raw/f'case_{obs["result_index"]:03d}.json'
            if obs['reused'] and digest(path) != obs['result_sha256']: raise ValueError('Changed reused result')
            if digest(Path(task['image'])) != task['image_sha256']: raise ValueError('Changed original frame')
            model = read(path)
            if any(model['task'][k] != task[k] for k in ('video_id', 'frame', 'pts_s', 'width', 'height')): raise ValueError('Mismatched source task')
            people = model['candidates']; groups = group_candidates(people, task['width'], task['height'])['groups']
            old, new = [variants[f]['records'][i] for f in ('limb_hypothesis_v1', 'limb_hypothesis_raft_v1')]
            parts = variants['limb_parts_ablation_v1']['records'][i]
            if old['conditions']['baseline'] != new['conditions']['baseline'] or old['conditions']['baseline'] != expected[i]['conditions']['grouped']:
                raise ValueError('Frozen baseline mismatch')
            if old['conditions']['temporal_chain'] != new['conditions']['temporal_chain']: raise ValueError('Temporal-only condition changed')
            if parts['conditions']['baseline'] != new['conditions']['baseline'] or parts['conditions']['raft_chain'] != new['conditions']['raft_chain']:
                raise ValueError('Parts ablation changed control condition')
            sem = read(folders['schp_parts_sequence_v1']/f'{name}_{i:02d}.json')
            lookup = {(c['source_index'], c['side']): c for c in sem['chains']}
            for e in parts['surface_evaluations']:
                expected_status = lookup[(e['source_index'], e['side'])]['evidence']['status']
                if e['status'] != expected_status or e['accepted'] != (expected_status != 'incompatible_arm_surface'):
                    raise ValueError('Gate differs from frozen exploratory rule')
                counters['surface_filter_decisions_checked'] += 1
                counters['surface_filter_rejections_checked'] += not e['accepted']
            counters['baseline_observations_exactly_reproduced'] += 1
            for record in (old, new, parts):
                if record['source_result_sha256'] != digest(path) or record['pts_s'] != task['pts_s'] or record['frame'] != task['frame']:
                    raise ValueError('Wrong current observation provenance')
                for mode, result in record['conditions'].items():
                    if mode == 'baseline': continue
                    for parent, row in zip(record['conditions']['baseline']['rows'], result['rows']):
                        if row['track_id'] != parent['track_id'] or row['group_index'] != parent['group_index']: raise ValueError('Wrong upper association')
                        before = {p['joint']: p['xy'] for p in parent['lower']}
                        for limb in row['limbs']:
                            if limb['identity_verified'] or limb['measurement_eligible'] or limb['athlete_id'] is not None: raise ValueError('Unverified joint promoted')
                            if not limb['points']: continue
                            source = limb['selected_source_index']
                            if mode == 'raft_parts_chain' and lookup[(source, limb['side'])]['evidence']['status'] == 'incompatible_arm_surface':
                                raise ValueError('Arm-incompatible candidate emitted')
                            if source not in parent['source_indices']: raise ValueError('Cross-group source')
                            src = observation(people[source], task['width'], task['height'])
                            indices = SIDES[limb['side']]
                            ids = [p['joint'] for p in limb['points']]
                            if ids not in (list(indices), list(indices[1:])): raise ValueError('Mixed anatomical side')
                            if limb['partial'] != (ids == list(indices[1:])): raise ValueError('Incorrect partial flag')
                            if limb['partial'] and limb['projected_knee_angle_deg'] is not None: raise ValueError('Invented partial angle')
                            for point in limb['points']:
                                j = point['joint']
                                if not src['valid'][j] or point['xy'] != src['xy'][j].tolist() or point['score'] != float(src['scores'][j]): raise ValueError('Not a current original source point')
                                if point['measurement_eligible']: raise ValueError('Unverified measurement')
                                counters['same_current_source_joint_coordinates_checked'] += 1
                            counters['same_current_source_chains_checked'] += 1
                            if mode == 'raft_chain' and record is new and any(before[p['joint']] is None for p in limb['points']):
                                gains.append(dict(clip=name, frame=task['frame'], group_index=row['group_index'], track_id=row['track_id'], side=limb['side'], source_index=source, not_accuracy=True))
                    if mode == 'raft_chain' and record is new:
                        for parent, row in zip(record['conditions']['baseline']['rows'], result['rows']):
                            before = {p['joint']: p['xy'] for p in parent['lower']}
                            for limb in row['limbs']:
                                if all(before[j] is not None for j in SIDES[limb['side']]) and not limb['points']:
                                    losses.append(dict(clip=name, frame=task['frame'], track_id=row['track_id'], side=limb['side'], status=limb['status'], not_accuracy=True))
    flow = read(folders['raft_flow_v1']/'checkpoint.json')
    review = read(folders['limb_hypothesis_raft_v1']/'review_snapshot.json')
    if flow['contract']['plan_sha256'] != digest(planpath): raise ValueError('Wrong flow inputs')
    for pair in flow['contract']['pairs']:
        cuts = review['clips'][pair['clip']]['cut_before_frames']
        if pair['to_index'] != pair['from_index']+1 or any(pair['previous']['frame'] < c <= pair['current']['frame'] for c in cuts): raise ValueError('Nonadjacent/future/cross-shot flow pair')
        entry = flow['completed'][pair['key']]
        with np.load(folders['raft_flow_v1']/entry['file'], allow_pickle=False) as data:
            for direction in ('forward', 'backward'):
                f = data[direction]
                if f.shape != (360, 640, 2) or f.dtype != np.float32 or not np.isfinite(f).all(): raise ValueError('Invalid dense flow')
        counters['adjacent_same_shot_bidirectional_pairs_checked'] += 1
    for semantic_name in ('schp_parts_v1', 'schp_parts_sequence_v1'):
        semantic = folders[semantic_name]
        state = read(semantic/'checkpoint.json'); sem_counts = Counter()
        for sample in state['contract']['samples']:
            key = f'{sample["clip"]}_{sample["index"]:02d}'; result = read(semantic/(key+'.json'))
            if result['task'] != sample['task'] or result['accuracy'] is not None or result['model_output_is_ground_truth']: raise ValueError('Invalid surface provenance')
            obs = next(c for c in plan['clips'] if c['name'] == sample['clip'])['observations'][sample['index']]
            path = Path(obs['result']) if obs['reused'] else raw/f'case_{obs["result_index"]:03d}.json'
            if result['source_result_sha256'] != digest(path): raise ValueError('Changed semantics source')
            people = read(path)['candidates']
            with np.load(semantic/(key+'.npz'), allow_pickle=False) as data:
                if data['labels'].shape != (360, 640) or data['labels'].min() < 0 or data['labels'].max() > 6: raise ValueError('Wrong segmentation taxonomy')
                for family in ('arm', 'leg'):
                    if data[family].shape != (360, 640) or not np.isfinite(data[family]).all() or data[family].min() < 0 or data[family].max() > 1: raise ValueError('Invalid surface map')
            for chain in result['chains']:
                src = observation(people[chain['source_index']], 640, 360)
                for joint, xy in chain['points'].items():
                    if xy != src['xy'][int(joint)].tolist(): raise ValueError('Surface changed original point')
                e = chain['evidence']
                if e['identity_verified'] or e['visibility_verified'] or e['measurement_eligible']: raise ValueError('Surface promoted as GT')
                sem_counts[e['status']] += 1; counters['surface_chain_hypotheses_checked'] += 1
            counters['surface_frames_checked'] += 1
        if dict(sem_counts) != read(semantic/'summary.json')['counts']: raise ValueError('Surface summary mismatch')
    pilot = folders['schp_parts_v1']; sequence = folders['schp_parts_sequence_v1']
    seq_cp = read(sequence/'checkpoint.json')
    for key, entry in seq_cp['completed'].items():
        if entry.get('reused'):
            for suffix in ('.npz', '.json', '.png'):
                if digest(pilot/(key+suffix)) != digest(sequence/(key+suffix)): raise ValueError('Reused pilot changed')
            counters['exact_pilot_frames_reused'] += 1
    model_folder = common/'models/schp_pascal_part'; provenance = read(model_folder/'provenance.json')
    verify_files(model_folder, provenance['files'])
    if digest(common/'models/raft_small_ct_v2/raft_small_C_T_V2-01064c6d.pth') != flow['contract']['model_sha256']:
        raise ValueError('Changed RAFT official weight')
    a.output.mkdir(parents=True, exist_ok=True)
    atomic_json(a.output/'audit.json', dict(status='passed', counters=dict(counters), experiment_files_hash_checked=total,
                 counts=counts, gained_candidates=gains, withheld_baseline_full_candidates=losses,
                 accuracy=None, new_model_forwards=0, training_steps=0, note='Provenance/consistency audit, not correctness or clinical validation.'))
    print(dict(counters), 'hash-checked', total, 'RAFT gains', len(gains), 'withheld', len(losses))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'output'): p.add_argument('--'+name, type=Path, required=True)
    run(p.parse_args())
