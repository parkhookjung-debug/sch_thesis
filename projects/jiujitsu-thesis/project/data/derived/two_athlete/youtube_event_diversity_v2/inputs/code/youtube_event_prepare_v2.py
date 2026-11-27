"""Native-clock diversity inputs using bounded selection, no promotion to reviewed GT."""
import argparse
import bisect
from pathlib import Path
import shutil
import numpy as np
from PIL import Image
from heel_hook_regions_v1 import temporal_windows
from youtube_event_decode_v2 import decode
from youtube_event_weak_v1 import weak_targets
from youtube_event_diversity_v2 import training_groups
from heel_setup_geometry_probe_v1 import read, sha, write


def prepare(phase, output, labels_path):
    if output.exists():
        raise ValueError('New preparation folder required')
    labels = read(labels_path)
    groups = training_groups(labels['clips'])
    output.mkdir(parents=True)
    shutil.copyfile(labels_path, output / 'weak_labels_snapshot.json')
    all_windows, sources = [], []
    for clip in labels['clips']:
        ident, key = clip['video_id'], clip['key']
        source = phase / 'intake' / ident / 'source.mp4'
        metadata_path = source.with_name('metadata.json')
        receipt, metadata = read(source.with_name('receipt.json')), read(metadata_path)
        if sha(source) != receipt['source_sha256'] or sha(metadata_path) != receipt['metadata_sha256']:
            raise ValueError('Source or metadata changed')
        if 'creative commons' not in (metadata.get('license') or '').lower():
            raise ValueError('Missing CC publisher signal')
        timing = read(phase / 'screen' / ident / 'timestamps.json')
        if timing['sha256'] != receipt['source_sha256']:
            raise ValueError('Native source clock changed')
        times = [row['source_local_s'] for row in timing['frames']]
        duration = clip['end_s'] - clip['start_s']
        if clip['end_s'] > timing['source_end_s']:
            raise ValueError('Clip beyond actual source clock')
        clock = np.arange(int(np.ceil(duration / .08))) * .08
        windows = temporal_windows(clock, max(duration, float(clock[-1]) + 1e-8))
        centers = [clip['start_s'] + (w['start_s'] + w['end_s']) / 2 for w in windows]
        values, weights = weak_targets(centers, clip, labels)
        wanted = sorted(set(max(0, bisect.bisect_right(times, clip['start_s'] + t + 1e-8) - 1)
                            for w in windows for t in w['targets_s']))
        pixels = decode(source, wanted)
        folder = output / key
        (folder / 'rgb_frames').mkdir(parents=True)
        index = {}
        for frame in wanted:
            name = f'rgb_frames/{frame:05d}.png'
            Image.fromarray(pixels[frame]).save(folder / name)
            index[str(frame)] = dict(native_index=frame, source_pts_s=timing['frames'][frame]['pts_s'],
                                    source_local_s=times[frame], file=name, sha256=sha(folder / name))
        for i, window in enumerate(windows):
            actual = [max(0, bisect.bisect_right(times, clip['start_s'] + t + 1e-8) - 1) for t in window['targets_s']]
            ages = [clip['start_s'] + t - times[n] for t, n in zip(window['targets_s'], actual)]
            if max(ages) > .06 or min(ages) < -1e-8 or clip['start_s'] + window['end_s'] > clip['end_s'] + 1e-6:
                raise ValueError('Actual native interval/age differs')
            window.update(key=key + '_' + window['key'], clip=key, video_id=ident, role=clip['role'],
                          source_group=clip['group'], source_center_s=centers[i],
                          source_start_s=clip['start_s'] + window['start_s'], source_end_s=clip['start_s'] + window['end_s'],
                          native_indices=actual, native_sample_ages_s=ages, rgb_sample_ages_s=ages,
                          rgb_sample_clock='actual source PTS age relative to regular 12.5fps targets',
                          weak_targets=values[i].tolist(), weak_weights=weights[i].tolist(), independent_ground_truth=False)
        all_windows.extend(windows)
        write(folder / 'rgb_index.json', index)
        sources.append(dict(clip=key, video_id=ident, title=metadata['title'], author=metadata['channel'],
                            source_url=receipt['source_url'], source_sha256=receipt['source_sha256'],
                            license_signal=metadata['license'], copyright_chain_verified=False,
                            source_range=[clip['start_s'], clip['end_s']], role=clip['role'],
                            group=clip['group'], windows=len(windows)))
        print(key + ': prepared ' + str(len(windows)) + ' windows', flush=True)
    base = Path('D:/Assign/JIUJITSU/data/derived/two_athlete')
    previous = base / 'youtube_event_weak_v1'
    protected = read(previous / 'inputs_native/plan.json')['protected_before']
    for arm in ('global', 'global_dense', 'shuffled_label_control'):
        path = previous / 'training' / arm / 'weak_step_060.pt'
        protected[str(path)] = sha(path)
    write(output / 'windows.json', all_windows)
    write(output / 'plan.json', dict(sources=sources, source_training_groups=groups,
          label_kind=labels['label_origin'], independent_ground_truth=False,
          supported_events=labels['enabled_events'], labels_frozen_before_model_outputs=True,
          weak_weight=.35, source_quality_notes=labels['observations'], no_framewise_test_split=True,
          clinical_warning=False, cnn_model_sha256=sha(base / 'models/r3d18_kinetics400_v1/r3d_18-b3b3357e.pth'),
          protected_before=protected, settings=dict(sample_fps=12.5, window_s=1.28, hop_s=.32)))
    (output / 'code').mkdir()
    for name in ('youtube_event_prepare_v2.py', 'youtube_event_decode_v2.py', 'youtube_event_weak_v1.py',
                 'youtube_event_diversity_v2.py', 'heel_hook_regions_v1.py'):
        shutil.copyfile(Path(__file__).with_name(name), output / 'code' / name)
    write(output / 'receipt.json', dict(files={str(p.relative_to(output)): sha(p)
          for p in sorted(output.rglob('*')) if p.is_file()}, new_encoder_examples=0,
          independent_ground_truth=False, maximum_sample_age_s=max(a for w in all_windows for a in w['rgb_sample_ages_s'])))
    print(dict(windows=len(all_windows), weak_positive=sum(w['weak_targets'][1] == 1 and w['weak_weights'][1] > 0 for w in all_windows),
               weak_negative=sum(w['weak_targets'][1] == 0 and w['weak_weights'][1] > 0 for w in all_windows)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--labels', type=Path, default=Path(__file__).with_name('youtube_event_weak_labels_v2.json'))
    args = parser.parse_args()
    prepare(args.phase, args.output, args.labels)
