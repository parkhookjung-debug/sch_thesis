"""Build standalone RGB-only inputs and priority before encoder outputs."""
import argparse
import functools
from pathlib import Path
import shutil
import cv2
import numpy as np
from heel_hook_rgb_tiles_v1 import SETTINGS, coverage, motion_priority, rgb_schedule
from heel_setup_geometry_probe_v1 import read, sha, write


def prepare(previous, output):
    if output.exists():
        raise ValueError('Use a new output directory')
    if not np.all(coverage() >= 1):
        raise ValueError('Incomplete geometric coverage')
    inputs = previous / 'inputs'
    source = read(inputs / 'input_plan.json')
    windows = [rgb_schedule(w) for w in read(inputs / 'windows.json')]
    old_receipt = read(inputs / 'input_receipt.json')
    for name in ('input_plan.json', 'windows.json'):
        if sha(inputs / name) != old_receipt['files'][name]:
            raise ValueError('Changed source schedule')
    protected = source['protected_before']
    if any(sha(Path(p)) != h for p, h in protected.items()):
        raise ValueError('Prior answers/model changed')
    output.mkdir(parents=True)
    indexes = {}
    selected_rows = {}
    for clip in source['clips']:
        name = clip['name']
        relative = str(Path(name) / 'rgb_index.json')
        if sha(inputs / relative) != old_receipt['files'][relative]:
            raise ValueError('Changed RGB index')
        indexes[name] = read(inputs / relative)
        selected_rows[name] = {}
        (output / name / 'rgb_frames').mkdir(parents=True)
    cv2.setNumThreads(1)

    @functools.lru_cache(maxsize=64)
    def frame(clip, index):
        row = indexes[clip][index]
        path = (inputs / clip / row['rgb_file']).resolve()
        if not path.is_relative_to((inputs / clip).resolve()) or sha(path) != row['rgb_sha256']:
            raise ValueError('Changed RGB frame')
        target = output / clip / 'rgb_frames' / f'{index:05d}.jpg'
        if not target.exists():
            shutil.copyfile(path, target)
        selected_rows[clip][str(index)] = {k: row[k] for k in
            ('native_index', 'source_frame_index', 'source_pts_s', 'time_s', 'rgb_sha256')}
        selected_rows[clip][str(index)]['rgb_file'] = f'rgb_frames/{index:05d}.jpg'
        bgr = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape != (360, 640, 3):
            raise ValueError('RGB frame contract')
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    for window in windows:
        frames = np.stack([frame(window['clip'], i) for i in window['native_indices']])
        window['motion_priority'] = motion_priority(frames)
    for name, rows in selected_rows.items():
        write(output / name / 'rgb_index.json', rows)
    write(output / 'windows.json', windows)
    write(output / 'input_plan.json', dict(settings=SETTINGS, clips=source['clips'],
          protected_before=protected, source_rgb_receipt_sha256=sha(inputs / 'input_receipt.json'),
          priority_frozen_before_encoder_outputs=True, pose_files_present=False,
          independent_test=False, permission='unverified; development inference only',
          unique_rgb_frames=sum(len(r) for r in selected_rows.values()), windows=len(windows),
          opencv=cv2.__version__, numpy=np.__version__, opencv_threads=1,
          selector_input='RGB pixels and native timestamps only; no skeleton/IDs/event answers',
          baseline_full_scene_path=str((previous / 'features/rgb_features.npy').resolve()),
          baseline_full_scene_sha256=sha(previous / 'features/rgb_features.npy'),
          baseline_window_projection_sha256=sha(inputs / 'windows.json'),
          training_steps=0, semantic_event_detections=0))
    (output / 'code').mkdir()
    for name in ('heel_hook_rgb_tiles_v1.py', 'heel_hook_rgb_tiles_prepare_v1.py'):
        shutil.copyfile(Path(__file__).with_name(name), output / 'code' / name)
    write(output / 'input_receipt.json', dict(files={str(p.relative_to(output)): sha(p)
          for p in sorted(output.rglob('*')) if p.is_file()}, new_model_examples=0,
          pose_inputs=0, training_steps=0, semantic_event_detections=0))
    print(dict(windows=len(windows), rgb_frames=sum(len(r) for r in selected_rows.values()),
               ranked_windows=sum(w['motion_priority']['status'] != 'all_tile_fallback' for w in windows), pose_inputs=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--previous', type=Path, default=Path('D:/Assign/JIUJITSU/data/derived/two_athlete/heel_hook_regions_v1'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.previous, args.output)
