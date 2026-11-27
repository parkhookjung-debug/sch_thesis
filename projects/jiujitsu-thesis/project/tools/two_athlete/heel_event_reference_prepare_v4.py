"""Native-source review clips and blinded offline packet; models remain frozen."""
import argparse
import bisect
from pathlib import Path
import subprocess
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from heel_setup_geometry_probe_v1 import read, sha, write
from youtube_event_decode_v2 import decode
from heel_hook_regions_v1 import temporal_windows

ROOT = Path('D:/Assign/JIUJITSU')
BASE = ROOT / 'data/derived/two_athlete'
SOURCES = {
    'tonon': dict(path=BASE / 'early_sources_v1/aX0xVlO-MjU/source.mp4',
                  url='https://www.youtube.com/watch?v=aX0xVlO-MjU', group='tonon_aoki_one_2017_bout', rights='unverified_development_inference_only'),
    'polaris': dict(path=BASE / 'heel_setup_pair_expansion_v1/heel_setup_next_polaris_intake_v1/l1J-6468ffM/source.mp4',
                    url='https://www.youtube.com/watch?v=l1J-6468ffM', group='jones_shields_polaris_bout', rights='unverified_development_inference_only'),
    'kneebar': dict(path=BASE / 'youtube_event_diversity_v2/intake/ezlxJG2AA4E/source.mp4',
                    url='https://www.youtube.com/watch?v=ezlxJG2AA4E', group='battlebeetle_penco_session', rights='publisher_CC_signal_not_copyright_chain_certification'),
    'cobrinha': dict(path=BASE / 'youtube_event_diversity_v2/intake/7v9tVMKWzz4/source.mp4',
                     url='https://www.youtube.com/watch?v=7v9tVMKWzz4', group='cobrinha_footlock_7v9t', rights='publisher_CC_signal_not_copyright_chain_certification'),
    'dan': dict(path=BASE / 'youtube_event_diversity_v2/intake/RLfzQWYDT78/source.mp4',
                url='https://www.youtube.com/watch?v=RLfzQWYDT78', group='dan_practice_session', rights='publisher_CC_signal_not_copyright_chain_certification'),
}
CLIPS = [('case01', 'tonon', 466., 478.), ('case02', 'tonon', 110., 118.),
         ('case03', 'polaris', 223.089756, 230.03003), ('case04', 'kneebar', 48., 56.),
         ('case05', 'cobrinha', 15., 23.), ('case06', 'dan', 18., 26.)]


def frozen_models():
    candidates = {'coarse_uniform': BASE / 'youtube_event_spatial_v3/coarse_uniform_control',
                  'global_baseline': BASE / 'youtube_event_diversity_v2/training'}
    result = {}
    for name, folder in candidates.items():
        sub = folder / 'all_sources' if name == 'coarse_uniform' else folder / 'all_sources/window_reset'
        summary = read(sub / 'summary.json')
        path = folder / summary['checkpoint']
        if sha(path) != summary['checkpoint_sha256']:
            raise ValueError('Frozen candidate model changed')
        result[name] = dict(path=str(path), sha256=sha(path), parameters=summary['parameters'])
    return result


def screen(output):
    sys.path.insert(0, str(ROOT))
    from bjj_pilot.media import extract_timestamps
    output.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf', 17)
    title = ImageFont.truetype('C:/Windows/Fonts/segoeuib.ttf', 21)
    for key, info in SOURCES.items():
        folder = output / key
        folder.mkdir(exist_ok=True)
        timestamp_path = folder / 'timestamps.json'
        if not timestamp_path.exists():
            timing = extract_timestamps(info['path'], str(ROOT / 'tools/ffmpeg/bin/ffprobe.exe'))
            if timing['status'] != 'ok':
                raise ValueError('Native source PTS unavailable')
            timing.pop('path')
            write(timestamp_path, timing)
        timing = read(timestamp_path)
        if timing['sha256'] != sha(info['path']):
            raise ValueError('Cached native source changed')
        times = [r['source_local_s'] for r in timing['frames']]
        requested = sorted(set(float(t) for _, source, start, end in CLIPS if source == key for t in np.arange(start, end, 2.)))
        indices = sorted(set(max(0, bisect.bisect_right(times, t + 1e-8) - 1) for t in requested))
        if (folder / 'screen_receipt.json').exists():
            continue
        pixels = decode(info['path'], indices)
        canvas = Image.new('RGB', (1280, 760), '#ffffff')
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 10), key + ': developer native screen, NOT event ground truth', font=title, fill='#222222')
        if len(indices) > 12:
            raise ValueError('Screen sheet budget exceeded')
        for i, frame in enumerate(indices):
            x, y = i % 4 * 320, 85 + i // 4 * 215
            draw.text((x + 8, y - 25), f'{times[frame]:.3f}s | frame {frame}', font=font, fill='#555555')
            canvas.paste(Image.fromarray(pixels[frame]).resize((320, 180)), (x, y))
        canvas.save(folder / 'screen.png')
        write(folder / 'screen_receipt.json', dict(timestamp_sha256=sha(timestamp_path),
              frame_indices=indices, screen_sha256=sha(folder / 'screen.png'), independent_ground_truth=False))
        print(key + ': screened raw source', flush=True)
    write(output / 'candidate_lock.json', dict(models=frozen_models(), clips=[list(c) for c in CLIPS],
          clip_rule='fixed source context ranges before review and new predictions; developer selected',
          source_groups_already_development_used=True, independent_test=False,
          threshold=.5, threshold_role='fixed uncalibrated development decision, never operational alerts',
          aggregation='max of window grip scores for clip presence',
          model_training_allowed=False, clinical_warning=False,
          independent_ground_truth=False, code_sha256=sha(Path(__file__))))


def build(phase):
    sys.path.insert(0, str(ROOT))
    from bjj_pilot.media import extract_timestamps
    screening = phase / 'screening'
    lock = read(screening / 'candidate_lock.json')
    if lock['models'] != frozen_models() or lock['clips'] != [list(c) for c in CLIPS]:
        raise ValueError('Frozen candidate plan changed')
    approved = read(phase / 'approved_ranges.json')
    actual_clips = approved['clips']
    if len(actual_clips) != len(CLIPS):
        raise ValueError('Amendment must retain all candidate identities')
    for actual, original in zip(actual_clips, CLIPS):
        if actual[:2] != list(original[:2]) or not original[2] <= actual[2] < actual[3] <= original[3]:
            raise ValueError('Amendment may only shorten screened candidate contexts')
    packet = phase / 'packet'
    inputs = phase / 'inputs'
    if packet.exists() or inputs.exists():
        raise ValueError('Use a new packet folder; preserve existing answers')
    (packet / 'media').mkdir(parents=True)
    inputs.mkdir()
    blind, private, windows = [], [], []
    for ident, source, start, end in actual_clips:
        info = SOURCES[source]
        timing = read(screening / source / 'timestamps.json')
        if timing['sha256'] != sha(info['path']):
            raise ValueError('Source video changed')
        times = [r['source_local_s'] for r in timing['frames']]
        a, b = bisect.bisect_left(times, start - 1e-8), bisect.bisect_left(times, end - 1e-8)
        if not 0 <= a < b <= len(times):
            raise ValueError('Clip beyond native source')
        actual_start = times[a]
        actual_end = times[b] if b < len(times) else timing['source_end_s']
        duration = actual_end - actual_start
        path = packet / 'media' / (ident + '.mp4')
        filters = f'trim=start_frame={a}:end_frame={b},setpts=PTS-STARTPTS,scale=640:360:force_original_aspect_ratio=decrease,pad=640:360:(ow-iw)/2:(oh-ih)/2'
        result = subprocess.run([str(ROOT / 'tools/ffmpeg/bin/ffmpeg.exe'), '-v', 'error', '-threads', '2',
                  '-i', str(info['path']), '-vf', filters, '-an', '-fps_mode', 'passthrough',
                  '-c:v', 'libx264', '-preset', 'fast', '-crf', '20', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
                  '-n', str(path)], capture_output=True, timeout=180)
        if result.returncode:
            raise ValueError('Review clip encoding failed: ' + result.stderr.decode('utf-8', errors='replace')[-600:])
        encoded = extract_timestamps(path, str(ROOT / 'tools/ffmpeg/bin/ffprobe.exe'))
        if encoded['status'] != 'ok' or len(encoded['frames']) != b-a:
            raise ValueError('Encoded review frame count differs')
        local_times = np.array(times[a:b]) - actual_start
        encoded_times = np.array([r['source_local_s'] for r in encoded['frames']])
        if np.max(np.abs(local_times - encoded_times)) > .002:
            raise ValueError('Encoded review clock differs from native relative PTS')
        clip_windows = temporal_windows(local_times, duration)
        wanted = sorted(set(a + n for w in clip_windows for n in w['native_indices']))
        pixels = decode(info['path'], wanted)
        folder = inputs / ident
        (folder / 'rgb_frames').mkdir(parents=True)
        index = {}
        for source_index in wanted:
            local_index = source_index - a
            file = f'rgb_frames/{local_index:05d}.png'
            Image.fromarray(pixels[source_index]).save(folder / file)
            index[str(local_index)] = dict(native_index=local_index, source_frame_index=source_index,
                    source_pts_s=timing['frames'][source_index]['pts_s'], source_local_s=times[source_index],
                    file=file, sha256=sha(folder / file))
        write(folder / 'rgb_index.json', index)
        for window in clip_windows:
            window.update(key=ident + '_' + window['key'], clip=ident, role='development_reference_pending',
                    source_group=info['group'], source_center_s=actual_start + (window['start_s']+window['end_s'])/2,
                    independent_ground_truth=False)
        windows.extend(clip_windows)
        poster = packet / 'media' / (ident + '.png')
        Image.fromarray(pixels[wanted[len(wanted)//2]]).save(poster)
        blind.append(dict(id=ident, duration_s=duration, average_fps=len(local_times)/duration,
                          video='media/' + ident + '.mp4', poster='media/' + ident + '.png'))
        private.append(dict(id=ident, source_url=info['url'], source_group=info['group'],
                source_sha256=timing['sha256'], native_start_index=a, native_end_index_exclusive=b,
                source_range=[actual_start, actual_end], rights=info['rights'], video_sha256=sha(path),
                maximum_encoded_pts_error_s=float(np.max(np.abs(local_times-encoded_times))),
                development_only=True, no_event_reference_yet=True))
        print(ident + ': video/analysis source clock verified', flush=True)
    write(inputs / 'windows.json', windows)
    protected = read(BASE / 'youtube_event_spatial_v3/inputs/plan.json')['protected_before']
    for model in lock['models'].values():
        protected[model['path']] = model['sha256']
    write(inputs / 'plan.json', dict(sources=[dict(clip=c['id']) for c in private],
          cnn_model_sha256=sha(BASE / 'models/r3d18_kinetics400_v1/r3d_18-b3b3357e.pth'),
          protected_before=protected, model_training_allowed=False, independent_ground_truth=False))
    write(inputs / 'receipt.json', dict(files={str(p.relative_to(inputs)): sha(p) for p in sorted(inputs.rglob('*')) if p.is_file()}))
    write(phase / 'private_manifest.json', dict(clips=private, lock=lock, annotation_source=None,
          approved_ranges_sha256=sha(phase / 'approved_ranges.json'),
          builder_code_sha256=sha(Path(__file__)), independent_ground_truth=False, model_training_steps=0))
    identity = sha(phase / 'private_manifest.json')
    write(packet / 'blind_packet.json', dict(schema=4, packet_id=identity, clips=blind,
          orders={'1': ['case03','case05','case01','case06','case02','case04'],
                  '2': ['case04','case02','case06','case01','case05','case03']},
          reference_kind='development_human_clip_reference_pending', temporal_metrics_supported=False))
    print('Six raw clips ready; no source titles, predictions or proposed answers in public packet')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', type=Path, required=True)
    parser.add_argument('--action', choices=('screen', 'build'), required=True)
    args = parser.parse_args()
    screen(args.phase / 'screening') if args.action == 'screen' else build(args.phase)
