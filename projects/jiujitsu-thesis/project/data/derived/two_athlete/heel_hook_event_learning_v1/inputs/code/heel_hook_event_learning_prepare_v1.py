"""Same-timeline five-arm input package; all current event targets unknown."""
import argparse
from pathlib import Path
import re
import shutil
import numpy as np
from upper_duplicate_v1 import upper, suppress
from heel_hook_event_learning_v1 import EVENTS, targets, counts, blockers
from heel_setup_geometry_probe_v1 import read, sha, write


def pose_vector(window, rows, cache, associations):
    sequence = np.zeros((16, 2, 17, 3), np.float32)
    mask = np.zeros((16, 2, 17), bool)
    generations = set()
    for time, index in enumerate(window['native_indices']):
        ref = rows[index]['pose_reference']
        if ref is None or associations[ref]['status'] != 'geometry_only_unverified':
            continue
        association = associations[ref]
        people = suppress(cache[ref]['people'])['candidates']
        order = association['detection_order']
        if len(people) != 2 or sorted(order) != [0, 1] or not association['rows']:
            raise ValueError('Invalid cached association')
        generation = association['rows'][0]['actor_track'].split(':')[0]
        if not re.fullmatch(r'g\d+', generation):
            raise ValueError('Invalid local generation')
        generations.add(generation)
        for slot, candidate in enumerate(order):
            person = people[candidate]
            xy, valid = upper(person)
            values = np.column_stack((xy[:, 0] / 640, xy[:, 1] / 360,
                                      np.clip(np.asarray(person['scores']), 0, 1)))
            sequence[time, slot] = np.where(valid[:, None], values, 0)
            mask[time, slot] = valid
    reset = len(generations) > 1
    if reset:
        sequence.fill(0)
        mask.fill(False)
    observed = mask.sum(0)
    mean = sequence.sum(0) / np.maximum(observed[:, :, None], 1)
    vector = np.concatenate((mean.reshape(-1), (observed / 16).reshape(-1), [bool(mask.any())])).astype(np.float32)
    return vector, dict(pose_usable=bool(mask.any()), generation_reset=reset,
                        observed_joint_instances=int(mask.sum()), identity_verified=False)


def prepare(root, output):
    if output.exists():
        raise ValueError('Use a new output directory')
    base = root / 'data/derived/two_athlete'
    tiles = base / 'heel_hook_rgb_tiles_v1'
    regions = base / 'heel_hook_regions_v1'
    receipt = read(tiles / 'features/analysis_receipt.json')
    if sha(tiles / 'features/comparison_inputs.npz') != receipt['comparison_inputs_sha256']:
        raise ValueError('RGB features changed')
    region_receipt = read(regions / 'inputs/input_receipt.json')
    for name, digest in region_receipt['files'].items():
        if sha(regions / 'inputs' / name) != digest:
            raise ValueError('Cached pose/source inputs changed')
    windows = read(tiles / 'inputs_ready/windows.json')
    source = read(tiles / 'inputs_ready/input_plan.json')
    reference = base / 'heel_setup_tonon_review_results_v1/summary.json'
    old_review = read(reference)
    vectors, quality = [], []
    for clip in source['clips']:
        folder = regions / 'inputs' / clip['name']
        rows = read(folder / 'rgb_index.json')
        cache = {p.stem: read(p) for p in (folder / 'pose_cache').glob('*.json')}
        associations = read(folder / 'associations.json')
        for window in (w for w in windows if w['clip'] == clip['name']):
            vector, q = pose_vector(window, rows, cache, associations)
            vectors.append(vector)
            quality.append(dict(key=window['key'], **q))
    pose = np.stack(vectors)
    with np.load(tiles / 'features/comparison_inputs.npz', allow_pickle=False) as rgb:
        arms = dict(rgb_only=rgb['global_rgb'], pose_only=pose,
                    rgb_pose=np.concatenate((rgb['global_rgb'], pose), axis=1),
                    rgb_dense=rgb['global_dense'], rgb_all_views=rgb['retained_seven_views'].reshape(74, -1))
    output.mkdir(parents=True)
    for name, value in arms.items():
        if value.shape[0] != 74 or not np.isfinite(value).all():
            raise ValueError('Input branch contract')
        with (output / (name + '.npy')).open('xb') as file:
            np.save(file, value, allow_pickle=False)
    target = np.zeros((74, 4), np.float32)
    mask = np.zeros((74, 4), bool)
    timeline, records, templates = [], [], []
    for clip in source['clips']:
        positions = [i for i, w in enumerate(windows) if w['clip'] == clip['name']]
        times = [(windows[i]['start_s'] + windows[i]['end_s']) / 2 for i in positions]
        supervision = targets(times, clip['duration_s'], [])
        target[positions] = supervision['values']
        mask[positions] = supervision['mask']
        records.append(dict(clip=clip['name'], source_group=clip['source_group'],
                            connected_groups=[clip['source_group'], 'source:' + clip['source_sha256']],
                            split='development_unassigned', development_used=True,
                            training_permission_verified=False, usage_reference=None,
                            event_reference_approved=False))
        templates.append(dict(clip=clip['name'], source_url=clip['source_url'],
                              source_start_s=clip['source_range'][0], duration_s=clip['duration_s'],
                              event_intervals=[], default_state='unknown',
                              instructions='event start/end and explicit positive/negative/unknown; no landmark coordinates'))
        timeline.extend(dict(index=i, key=windows[i]['key'], clip=clip['name'],
                             center_s=t, start_s=windows[i]['start_s'], end_s=windows[i]['end_s'])
                        for i, t in zip(positions, times))
    for name, value in (('event_targets.npy', target), ('event_mask.npy', mask)):
        with (output / name).open('xb') as file:
            np.save(file, value, allow_pickle=False)
    totals = counts(target, mask)
    readiness = blockers(records, totals)
    summary = dict(arms={k: list(v.shape) for k, v in arms.items()}, windows=74,
                   event_counts=totals, observed_event_targets=int(mask.sum()),
                   unknown_event_targets=int((~mask).sum()), readiness=readiness,
                   pose_usable_windows=sum(q['pose_usable'] for q in quality),
                   local_generation_guarded_windows=sum(q['generation_reset'] for q in quality),
                   legacy_setup_agreed_s=old_review['agreement']['agreed_assessable_s'],
                   legacy_setup_mapped_to_grip_or_tap=False, source_bouts=2,
                   current_time_grid_s=.32, short_tap_sampling_risk=True,
                   target_policy='window center point, unknown outside event-reviewed intervals',
                   real_BJJ_training_steps=0, independent_event_accuracy=None)
    write(output / 'summary.json', summary)
    write(output / 'timeline.json', timeline)
    write(output / 'pose_quality.json', quality)
    write(output / 'data_roles.json', records)
    write(output / 'event_annotation_template.json', dict(events=list(EVENTS), clips=templates,
          proposed_reference_not_submitted=True, independent_ground_truth=False))
    write(output / 'plan.json', dict(rgb_receipt_sha256=sha(tiles / 'features/analysis_receipt.json'),
          pose_receipt_sha256=sha(regions / 'inputs/input_receipt.json'), legacy_review_sha256=sha(reference),
          protected_before=source['protected_before'], hidden_size=32,
          event_channels=list(EVENTS), all_arms_same_GRU_spec=True,
          input_adapters_have_different_parameter_counts=True,
          temporal_scope='offline features; GRU prefix causality is not realtime warning certification',
          event_model_trained=False, clinical_warning=False))
    (output / 'code').mkdir()
    for name in ('heel_hook_event_learning_v1.py', 'heel_hook_event_learning_prepare_v1.py', 'upper_duplicate_v1.py'):
        shutil.copyfile(Path(__file__).with_name(name), output / 'code' / name)
    write(output / 'receipt.json', dict(files={str(p.relative_to(output)): sha(p)
          for p in sorted(output.rglob('*')) if p.is_file()}, new_model_examples=0, real_BJJ_training_steps=0))
    print(dict(windows=74, observed_event_targets=0, unknown_event_targets=296,
               pose_usable_windows=summary['pose_usable_windows'], ready=readiness['ready']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('D:/Assign/JIUJITSU'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.root, args.output)
