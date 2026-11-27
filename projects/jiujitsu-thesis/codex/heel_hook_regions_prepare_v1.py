"""Prepare three fixed-time development clips and automatic spatial hypotheses."""
import argparse
import bisect
from pathlib import Path
import shutil
import cv2
import numpy as np
from heel_setup_geometry_probe_v1 import read, sha, write
from heel_hook_regions_v1 import SETTINGS, temporal_windows, region_plan, resize_gain

CLIPS = (
    ('tonon_finish_pair', 'tonon_reviewed', 'heel_setup_pair_tonon_positive_plan_v1',
     'heel_setup_tonon_match_packet_v3', 'early_sources_v1/aX0xVlO-MjU', 'tonon_aoki_one_2017_bout'),
    ('tonon_guard', 'tonon_guard_candidate', 'heel_setup_pair_tonon_guard_plan_v1',
     'heel_setup_pair_expansion_v1/heel_setup_tonon_guard_packet_v1', 'early_sources_v1/aX0xVlO-MjU', 'tonon_aoki_one_2017_bout'),
    ('polaris_pair', 'polaris_pair_candidate', 'heel_setup_pair_polaris_plan_v1',
     'heel_setup_pair_expansion_v1/heel_setup_polaris_pair_packet_v1',
     'heel_setup_pair_expansion_v1/heel_setup_next_polaris_intake_v1/l1J-6468ffM', 'jones_shields_polaris_bout'))


def prepare(root, output):
    from heel_setup_video_v1 import packet_id
    if output.exists():
        raise ValueError('Preserve old results; use a new output directory')
    base = root / 'data/derived/two_athlete'
    previous = base / 'heel_setup_pair_expansion_v1'
    comparison = previous / 'heel_setup_pair_comparison_v1'
    comparison_receipt = read(comparison / 'receipt.json')
    if sha(comparison / 'samples.json') != comparison_receipt['artifacts']['samples.json']:
        raise ValueError('Association data changed')
    samples = read(comparison / 'samples.json')
    protected = read(base / 'heel_hook_rgb_features_v1/inference_plan.json')['protected_before']
    protected = {**protected, str(base / 'models/r3d18_kinetics400_v1/r3d_18-b3b3357e.pth'):
                 sha(base / 'models/r3d18_kinetics400_v1/r3d_18-b3b3357e.pth')}
    if any(sha(Path(p)) != h for p, h in protected.items()):
        raise ValueError('Old answers or models changed')
    output.mkdir(parents=True)
    summaries = []
    all_windows = []
    for name, oldname, plan_name, packet_name, intake_name, group in CLIPS:
        folder = output / name
        folder.mkdir()
        (folder / 'rgb_frames').mkdir()
        (folder / 'pose_cache').mkdir()
        packet_dir = base / packet_name
        packet = read(packet_dir / 'packet.json')
        raw = dict(packet)
        ident = raw.pop('packet_id')
        if packet_id(raw) != ident or sha(packet_dir / 'context.mp4') != packet['context_sha256']:
            raise ValueError('Context integrity mismatch')
        plan = read(previous / plan_name / 'plan.json')
        inference = previous / f'{oldname}_pair_inference_v1'
        receipt = read(inference / 'inference_receipt.json')
        timing = read(base / intake_name / 'timestamps.json')
        if timing['sha256'] != packet['source_sha256'] or receipt['plan_sha256'] != sha(previous / plan_name / 'plan.json'):
            raise ValueError('Source / pose plan mismatch')
        if ident != plan['packet_id'] or ident != receipt['packet_id']:
            raise ValueError('Pose packet mismatch')
        clip_samples = [r for r in samples if r['clip'] == oldname]
        if not len(clip_samples) == len(plan['tasks']) == len(receipt['cache']):
            raise ValueError('Incomplete associations')
        cache, associations, pose_times, pose_keys = {}, {}, [], []
        for sample, task, ref in zip(clip_samples, plan['tasks'], receipt['cache']):
            path = inference / 'cache' / (task['key'] + '.json')
            if sample['task'] != task or ref['key'] != task['key'] or sha(path) != ref['sha256']:
                raise ValueError('Pose association changed')
            data = read(path)
            if data['task'] != task:
                raise ValueError('Pose cache task differs')
            cache[task['key']] = data
            associations[task['key']] = sample['variant']
            pose_times.append(task['time_s'])
            pose_keys.append(task['key'])
            shutil.copyfile(path, folder / 'pose_cache' / path.name)
        shutil.copyfile(packet_dir / 'context.mp4', folder / 'context.mp4')
        shutil.copyfile(packet_dir / 'packet.json', folder / 'source_packet_snapshot.json')
        rows = []
        cap = cv2.VideoCapture(str(packet_dir / 'context.mp4'))
        try:
            for ordinal, frame in enumerate(range(packet['source_first_frame'], packet['source_last_frame'] + 1)):
                ok, bgr = cap.read()
                if not ok or bgr.shape != (360, 640, 3):
                    raise ValueError('Native frame shape/count mismatch')
                pts = timing['frames'][frame]['pts_s']
                t = pts - packet['source_start_s']
                path = folder / 'rgb_frames' / f'{ordinal:05d}.jpg'
                ok, jpeg = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
                if not ok:
                    raise ValueError('JPEG encoding failed')
                jpeg.tofile(str(path))
                index = bisect.bisect_right(pose_times, t + 1e-8) - 1
                age = t - pose_times[index] if index >= 0 else None
                valid = index >= 0 and -1e-8 <= age <= SETTINGS['pose_max_age_s'] + 1e-8
                rows.append(dict(native_index=ordinal, source_frame_index=frame, source_pts_s=pts,
                                 time_s=t, rgb_file=str(path.relative_to(folder)), rgb_sha256=sha(path),
                                 pose_reference=pose_keys[index] if valid else None,
                                 pose_age_s=max(0., age) if valid else None, event_label=None))
            if cap.read()[0]:
                raise ValueError('Unexpected extra native frames')
        finally:
            cap.release()
        windows = temporal_windows([r['time_s'] for r in rows], packet['duration_s'])
        for window in windows:
            window['clip'] = name
            window['key'] = name + '_' + window['key']
            window['source_group'] = group
            window['regions'] = region_plan(window, rows, cache, associations)
            window['regions']['pair_linear_resize_gain_vs_full'] = resize_gain(window['regions']['pair_bounds'])
            window['regions']['contact_linear_resize_gain_vs_full'] = resize_gain(window['regions']['contact_bounds'])
        write(folder / 'rgb_index.json', rows)
        write(folder / 'associations.json', associations)
        write(folder / 'windows.json', windows)
        summaries.append(dict(name=name, source_group=group, source_url=packet['source_url'],
                              packet_id=ident, source_sha256=packet['source_sha256'],
                              source_range=[packet['source_start_s'], packet['source_end_s']],
                              duration_s=packet['duration_s'], native_frames=len(rows),
                              native_fps_estimate=1 / float(np.median(np.diff([r['time_s'] for r in rows]))),
                              windows=len(windows), permission=packet['permission'],
                              event_ground_truth=None, held_out_test=False, training_eligible=False,
                              two_athlete_candidate_not_independent_certification=True))
        all_windows.extend(windows)
    write(output / 'windows.json', all_windows)
    write(output / 'input_plan.json', dict(settings=SETTINGS, clips=summaries,
          prior_comparison_receipt_sha256=sha(comparison / 'receipt.json'),
          protected_before=protected, selection_before_rgb_outputs=True,
          semantic_labels_used=False, training_steps=0, physical_identity_verified=False,
          arms=['official_center', 'full_scene', 'pair_context', 'wrist_ankle_context'],
          camera_scope='one camera per clip; separate bouts are not multi-view recordings',
          temporal_sampling='past native RGB to fixed 12.5fps targets; fixed 1.28s windows / 0.32s hop',
          domain_scope='three previously development-used clips, two bouts, no new independent test',
          event_accuracy=None, user_frame_labels_requested=0))
    (output / 'code').mkdir()
    for filename in ('heel_hook_regions_v1.py', 'heel_hook_regions_prepare_v1.py', 'upper_duplicate_v1.py'):
        shutil.copyfile(Path(__file__).with_name(filename), output / 'code' / filename)
    write(output / 'input_receipt.json', dict(files={str(p.relative_to(output)): sha(p)
          for p in sorted(output.rglob('*')) if p.is_file()}, training_steps=0,
          semantic_event_detections=0, new_pose_calls=0))
    print(dict(clips=len(summaries), bouts=len(set(c['source_group'] for c in summaries)),
               native_frames=sum(c['native_frames'] for c in summaries), windows=len(all_windows),
               contact_crops=sum(w['regions']['contact_status'] != 'full_scene_fallback' for w in all_windows)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('D:/Assign/JIUJITSU'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.root, args.output)
