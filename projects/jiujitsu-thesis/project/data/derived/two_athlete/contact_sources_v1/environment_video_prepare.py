"""Bounded public-video intake for a frozen development source manifest."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

FRACTIONS = (.10, .25, .40, .55, .70, .85)


def validate_manifest(cfg):
    sources = cfg['sources']
    ids = [r['video_id'] for r in sources]
    if not 1 <= len(ids) <= 3 or len(set(ids)) != len(ids):
        raise ValueError('Expected one to three distinct sources')
    if cfg['fractions'] != list(FRACTIONS) or cfg['selection_before_model_outputs'] is not True:
        raise ValueError('Sampling policy changed')
    for row in sources:
        vid = row['video_id']
        if not re.fullmatch(r'[A-Za-z0-9_-]{11}', vid):
            raise ValueError('Unsafe video ID')
        if row['url'] != 'https://www.youtube.com/watch?v=' + vid:
            raise ValueError('Unexpected source URL')
        if not 0 < row['duration_s'] <= 1200 or not row['leakage_group']:
            raise ValueError('Unbounded or ungrouped source')
    return sources


def run(args):
    sys.path.insert(0, str(args.root / 'tools/two_athlete'))
    sys.path.insert(0, str(args.root))
    from bjj_pilot import media
    from recovery_probe import atomic_json, digest, read
    from video_batch_prepare import sample_indices, verify_receipt
    import cv2
    from PIL import Image, ImageDraw

    sources = validate_manifest(read(args.manifest))
    code = {'environment_video_prepare.py': Path(__file__),
            'video_batch_prepare.py': args.root/'tools/two_athlete/video_batch_prepare.py',
            'recovery_probe.py': args.root/'tools/two_athlete/recovery_probe.py',
            'media_snapshot.py': Path(media.__file__), 'sources_snapshot.json': args.manifest}
    provenance = {'code_hashes': {n: digest(p) for n, p in code.items()},
                  'format': 'avc1 mp4 video-only <=480p', 'max_file_bytes': 60*1024*1024,
                  'max_videos': 3, 'fractions': list(FRACTIONS)}
    cp = args.output/'checkpoint.json'
    if cp.exists():
        state = read(cp)
        if state['provenance'] != provenance:
            raise ValueError('Inputs changed; use a new output')
        for name, expected in provenance['code_hashes'].items():
            if digest(args.output/name) != expected:
                raise ValueError('Changed snapshot')
        for vid, sha in state['receipts'].items():
            folder = args.output/vid
            if digest(folder/'receipt.json') != sha:
                raise ValueError('Changed receipt')
            verify_receipt(folder, read(folder/'receipt.json'))
    else:
        if any(p.name != '.running.lock' for p in args.output.iterdir()):
            raise ValueError('Output must be new')
        state = {'provenance': provenance, 'receipts': {}, 'status': 'in_progress'}
        for name, path in code.items():
            shutil.copyfile(path, args.output/name)
        atomic_json(cp, state)

    for candidate in [r for r in sources if r['video_id'] not in state['receipts']][:args.max_videos]:
        vid = candidate['video_id']
        folder = args.output/vid
        folder.mkdir(exist_ok=True)
        source = folder/'source.mp4'
        if args.reuse_dir and not source.exists():
            prior = args.reuse_dir/vid/'source.mp4'
            if prior.is_file():
                shutil.copyfile(prior, source)
        command = [sys.executable, '-B', '-m', 'yt_dlp', '--ignore-config', '--no-playlist',
                   '--no-progress', '--no-overwrites', '--socket-timeout', '20', '--retries', '1',
                   '--fragment-retries', '1', '--max-filesize', '60M', '--js-runtimes', 'node:D:\\node.exe',
                   '-f', 'bestvideo[ext=mp4][vcodec^=avc1][height<=480]', '--print-json',
                   '-o', str(source), candidate['url']]
        result = subprocess.run(command, capture_output=True, text=True, encoding='utf-8',
                                errors='replace', timeout=240)
        if result.returncode or not source.is_file():
            atomic_json(folder/'failure.json', {'stage': 'public_download', 'error': result.stderr[-2000:],
                        'bypass_attempted': False})
            raise RuntimeError('Public download failed; no login or bypass: ' + vid)
        if source.stat().st_size > 60*1024*1024:
            raise ValueError('Media exceeds file budget')
        metadata = json.loads(next(line for line in reversed(result.stdout.splitlines()) if line.startswith('{')))
        if metadata['id'] != vid or metadata.get('duration', 0) > 1200:
            raise ValueError('Source identity or duration mismatch')
        metadata = {k: metadata.get(k) for k in ('id', 'title', 'channel', 'channel_id', 'duration',
                    'width', 'height', 'fps', 'format_id', 'vcodec', 'license', 'webpage_url', 'upload_date')}
        metadata['usage_permission'] = candidate['permission']
        executable = str(args.root/'tools/ffmpeg/bin/ffprobe.exe')
        probe = media.probe_metadata(source, executable)
        pts = media.extract_timestamps(source, executable)
        if probe['status'] != 'ok' or pts['status'] != 'ok':
            raise ValueError('Source timing unavailable')
        selected = sample_indices(pts['frame_count'])
        (folder/'frames').mkdir(exist_ok=True)
        cap = cv2.VideoCapture(str(source))
        samples, count = [], 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if count in selected:
                    name = f'frames/{count:05d}.png'
                    ok_png, encoded = cv2.imencode('.png', frame)
                    if not ok_png:
                        raise OSError('Frame save failed')
                    encoded.tofile(str(folder/name))
                    samples.append(dict(source_frame_index=count, pts_s=pts['frames'][count]['pts_s'],
                        source_local_s=pts['frames'][count]['source_local_s'], file=name,
                        width=frame.shape[1], height=frame.shape[0], sha256=digest(folder/name)))
                count += 1
        finally:
            cap.release()
        if count != pts['frame_count'] or len(samples) != len(selected):
            raise ValueError('Decoded frame/PTS mismatch')
        sheet = Image.new('RGB', (1440, 680), 'white')
        draw = ImageDraw.Draw(sheet)
        draw.text((10, 8), f'{vid} | FIXED RAW SAMPLES | NO GROUND TRUTH', fill='black')
        for i, row in enumerate(samples):
            x, y = (i % 3)*480, 35+(i//3)*320
            tile = Image.open(folder/row['file']).convert('RGB')
            tile.thumbnail((470, 280))
            sheet.paste(tile, (x+(480-tile.width)//2, y+24))
            draw.text((x+8, y), f"frame {row['source_frame_index']} | {row['pts_s']:.3f}s", fill='black')
        sheet.save(folder/'contact_sheet.jpg', quality=95)
        for name, payload in [('metadata.json', metadata), ('probe.json', probe), ('timestamps.json', pts)]:
            atomic_json(folder/name, payload)
        files = {n: digest(folder/n) for n in ('metadata.json', 'probe.json', 'timestamps.json', 'contact_sheet.jpg')}
        files.update({s['file']: s['sha256'] for s in samples})
        receipt = dict(status='prepared', video_id=vid, url=candidate['url'], source_path=str(source.resolve()),
            source_sha256=digest(source), source_bytes=source.stat().st_size, samples=samples, files=files,
            width=probe['width'], height=probe['height'], frame_count=count, duration_s=pts['source_end_s'],
            average_fps=probe['average_fps'], training_eligible=False, split='development_only',
            leakage_group=candidate['leakage_group'], usage_permission=candidate['permission'],
            identity_verified=False, shot_continuity='unreviewed', risk_label=None)
        atomic_json(folder/'receipt.json', receipt)
        state['receipts'][vid] = digest(folder/'receipt.json')
        atomic_json(cp, state)
        print(f'Prepared {vid}: {count} frames, 6 samples, {source.stat().st_size} bytes', flush=True)
    state['status'] = 'complete' if len(state['receipts']) == len(sources) else 'in_progress'
    atomic_json(cp, state)
    print(state['status'], len(state['receipts']), '/', len(sources), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-videos', type=int, default=1)
    parser.add_argument('--reuse-dir', type=Path)
    args = parser.parse_args()
    if not 1 <= args.max_videos <= 3:
        parser.error('max-videos must be 1..3')
    args.root, args.output, args.manifest = args.root.resolve(), args.output.resolve(), args.manifest.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    lock = args.output/'.running.lock'
    with lock.open('x') as stream:
        stream.write(str(os.getpid()))
    try:
        run(args)
    finally:
        lock.unlink()
