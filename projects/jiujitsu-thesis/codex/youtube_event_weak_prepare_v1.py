"""Prepare CC-signaled RGB clips and explicit weak-only event targets."""
import argparse
import bisect
from pathlib import Path
import shutil
import numpy as np
from PIL import Image
from heel_hook_regions_v1 import temporal_windows
from youtube_event_screen_v1 import decode
from youtube_event_weak_v1 import weak_targets, verify_groups
from heel_setup_geometry_probe_v1 import read, sha, write


def prepare(intake, screens, output, labels_path):
    if output.exists():
        raise ValueError('Use a new output; preserve prior experiments')
    labels = read(labels_path)
    groups = verify_groups(labels['clips'])
    output.mkdir(parents=True)
    shutil.copyfile(labels_path, output / 'weak_labels_snapshot.json')
    all_windows, sources = [], []
    for clip in labels['clips']:
        ident, key = clip['video_id'], clip['key']
        source = intake / ident / 'source.mp4'
        receipt = read(intake / ident / 'receipt.json')
        metadata = read(intake / ident / 'metadata.json')
        if sha(source) != receipt['source_sha256'] or sha(intake / ident / 'metadata.json') != receipt['metadata_sha256']:
            raise ValueError('Source metadata/hash changed')
        if 'creative commons' not in (metadata.get('license') or '').lower():
            raise ValueError('No public CC reuse signal')
        timing = read(screens / ident / 'timestamps.json')
        if timing['sha256'] != receipt['source_sha256']:
            raise ValueError('Native source clock differs')
        native_times = [row['source_local_s'] for row in timing['frames']]
        duration = clip['end_s'] - clip['start_s']
        # This regular target clock is a sampling schedule, not a fabricated native PTS.
        count = int(np.ceil(duration / .08))
        local_clock = np.arange(count) * .08
        windows = temporal_windows(local_clock, max(duration, float(local_clock[-1]) + 1e-8))
        center_times = [clip['start_s'] + (w['start_s'] + w['end_s']) / 2 for w in windows]
        values, weights = weak_targets(center_times, clip, labels)
        wanted = sorted(set(max(0, bisect.bisect_right(native_times, clip['start_s'] + t + 1e-8) - 1)
                            for w in windows for t in w['targets_s']))
        pixels = decode(source, wanted)
        folder = output / key
        folder.mkdir()
        (folder / 'rgb_frames').mkdir()
        index = {}
        for frame in wanted:
            name = f'rgb_frames/{frame:05d}.png'
            Image.fromarray(pixels[frame]).save(folder / name)
            index[str(frame)] = dict(native_index=frame, source_pts_s=timing['frames'][frame]['pts_s'],
                                    source_local_s=native_times[frame], file=name, sha256=sha(folder / name))
        for i, window in enumerate(windows):
            window['key'] = key + '_' + window['key']
            window['clip'] = key
            window['video_id'] = ident
            window['role'] = clip['role']
            window['source_group'] = clip['group']
            window['source_center_s'] = center_times[i]
            window['source_start_s'] = clip['start_s'] + window['start_s']
            window['source_end_s'] = clip['start_s'] + window['end_s']
            actual = [max(0, bisect.bisect_right(native_times, clip['start_s'] + t + 1e-8) - 1) for t in window['targets_s']]
            ages = [clip['start_s'] + t - native_times[n] for t, n in zip(window['targets_s'], actual)]
            if max(ages) > .06 or min(ages) < -1e-8 or window['source_end_s'] > clip['end_s'] + 1e-6:
                raise ValueError('Actual RGB sampling interval/age differs')
            window['native_indices'] = actual
            window['native_sample_ages_s'] = ages
            window['weak_targets'] = values[i].tolist()
            window['weak_weights'] = weights[i].tolist()
            window['independent_ground_truth'] = False
        all_windows.extend(windows)
        write(folder / 'rgb_index.json', index)
        sources.append(dict(clip=key, video_id=ident, title=metadata['title'], author=metadata['channel'],
                            source_url=receipt['source_url'], source_sha256=receipt['source_sha256'],
                            license_signal=metadata['license'], copyright_chain_verified=False,
                            source_range=[clip['start_s'], clip['end_s']], role=clip['role'],
                            group=clip['group'], windows=len(windows), portrait_padding_preserved=True))
    write(output / 'windows.json', all_windows)
    base = Path('D:/Assign/JIUJITSU/data/derived/two_athlete')
    protected = read(base / 'heel_hook_event_learning_v1/inputs/plan.json')['protected_before']
    write(output / 'plan.json', dict(sources=sources, connected_groups=groups,
          label_kind=labels['label_origin'], independent_ground_truth=False, supported_events=labels['enabled_events'],
          labels_frozen_before_model_outputs=True, weak_weight=.35, user_youtube_use_requested=True,
          rights_basis='CC signal retained with author/title/URL attribution; not legal certification',
          source_quality_notes=labels['observations'], no_framewise_test_split=True,
          clinical_warning=False, proposed_model_status='weak_training_pilot_not_calibrated',
          cnn_model_sha256=sha(base / 'models/r3d18_kinetics400_v1/r3d_18-b3b3357e.pth'),
          protected_before=protected, settings=dict(sample_fps=12.5, window_s=1.28, hop_s=.32)))
    (output / 'code').mkdir()
    for name in ('youtube_event_weak_prepare_v1.py', 'youtube_event_weak_v1.py', 'youtube_event_screen_v1.py'):
        shutil.copyfile(Path(__file__).with_name(name), output / 'code' / name)
    write(output / 'receipt.json', dict(files={str(p.relative_to(output)): sha(p)
          for p in sorted(output.rglob('*')) if p.is_file()}, new_encoder_examples=0))
    positive = sum(w['weak_targets'][1] == 1 and w['weak_weights'][1] > 0 for w in all_windows)
    negative = sum(w['weak_targets'][1] == 0 and w['weak_weights'][1] > 0 for w in all_windows)
    print(dict(windows=len(all_windows), weak_grip_positive=positive, weak_grip_negative=negative,
               independent_event_GT=0, train_source_groups=1))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--intake', type=Path, required=True)
    parser.add_argument('--screens', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--labels', type=Path, default=Path(__file__).with_name('youtube_event_weak_labels_v1.json'))
    args = parser.parse_args()
    prepare(args.intake, args.screens, args.output, args.labels)
