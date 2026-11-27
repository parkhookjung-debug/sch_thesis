"""Bounded public-source intake and raw screening, never generated ground truth."""
import argparse
import bisect
import json
from pathlib import Path
import subprocess
import sys

from heel_setup_geometry_probe_v1 import read, sha, write

ROOT = Path('D:/Assign/JIUJITSU')
SOURCES = {
    '8ViMX5iXaGY': dict(role='development_candidate', expected_channel='Bernardo Faria BJJ Fanatics',
                        known_people=['Brian Glick', 'Bernardo Faria']),
    'N5vRY54EQFg': dict(role='development_candidate', expected_channel='Jason Rau | No-Gi Jiu-Jitsu Coach',
                        known_people=['Jason Rau']),
    'zQ-FNH5a01k': dict(role='development_candidate', expected_channel='Bernardo Faria BJJ Fanatics',
                        known_people=['Jason Rau', 'Bernardo Faria']),
    'aHQozQc-feU': dict(role='reserved_source_candidate', expected_channel='Absolute MMA St Kilda - Melbourne',
                        known_people=['Lachlan Giles']),
    'S46WqRwc9v4': dict(role='development_candidate', expected_channel='Bernardo Faria BJJ Fanatics',
                        known_people=['Lachlan Giles', 'Bernardo Faria']),
}


def run(command, timeout=180):
    p = subprocess.run(command, capture_output=True, timeout=timeout)
    if p.returncode:
        raise RuntimeError(p.stderr.decode('utf-8', errors='replace')[-1200:])
    return p.stdout


def acquire(output):
    for ident, spec in SOURCES.items():
        folder = output / 'intake' / ident
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / 'failure.json').exists():
            continue
        if (folder / 'receipt.json').exists():
            receipt = read(folder / 'receipt.json')
            if sha(folder / 'metadata.json') != receipt['metadata_sha256']:
                raise ValueError('Metadata changed')
            if receipt['downloaded'] and sha(folder / 'source.mp4') != receipt['source_sha256']:
                raise ValueError('Source changed')
            continue
        url = 'https://www.youtube.com/watch?v=' + ident
        base = [sys.executable, '-B', '-m', 'yt_dlp', '--ignore-config', '--no-playlist',
                '--socket-timeout', '20', '--retries', '1', '--fragment-retries', '1',
                '--no-progress', '--js-runtimes', 'node:D:\\node.exe']
        meta = json.loads(run([*base, '--skip-download', '--dump-single-json', url]))
        if meta['id'] != ident or meta['channel'] != spec['expected_channel'] or not 1 < meta['duration'] <= 900:
            raise ValueError('Source provenance/duration gate failed')
        downloaded = spec['role'] == 'development_candidate'
        if downloaded:
            try:
                run([*base, '--no-overwrites', '--max-filesize', '100M',
                     '-f', 'bestvideo[vcodec^=avc1][height<=480][width<=854]/bestvideo[ext=mp4][height<=480][width<=854]',
                     '-o', str(folder / 'source.mp4'), url])
            except RuntimeError as e:
                write(folder / 'failure.json', dict(video_id=ident, url=url, error=str(e),
                      access_bypass=False, retry_this_source=False, training_steps=0))
                print(dict(video_id=ident, acquisition_failed=True), flush=True)
                continue
            if not (folder / 'source.mp4').is_file() or (folder / 'source.mp4').stat().st_size > 100 * 1024**2:
                raise ValueError('Download budget failed')
        metadata = {k: meta.get(k) for k in ('id', 'title', 'channel', 'channel_id', 'duration',
                    'license', 'upload_date', 'webpage_url')}
        write(folder / 'metadata.json', metadata)
        write(folder / 'receipt.json', dict(**spec, video_id=ident, url=url, downloaded=downloaded,
              source_sha256=sha(folder / 'source.mp4') if downloaded else None,
              metadata_sha256=sha(folder / 'metadata.json'), cookies_used=False, access_bypass=False,
              copyright_chain_verified=False, optimizer_approved=False, independent_test=False,
              scope='local candidate preparation; no media republication; rights unresolved',
              reserve_limit='shared known athletes with development; not athlete-independent final test'))
        print(json.dumps(dict(video_id=ident, title=meta['title'], downloaded=downloaded,
                              license_signal=meta.get('license')), ensure_ascii=True), flush=True)


def screen(output):
    import numpy as np
    from PIL import Image, ImageDraw
    sys.path.insert(0, str(ROOT))
    from bjj_pilot.media import extract_timestamps
    from youtube_event_screen_v1 import decode
    for ident, spec in SOURCES.items():
        if ident not in ('zQ-FNH5a01k', 'S46WqRwc9v4'):
            continue
        if not (output / 'intake' / ident / 'receipt.json').exists():
            continue
        folder = output / 'screen' / ident
        folder.mkdir(parents=True, exist_ok=True)
        source = output / 'intake' / ident / 'source.mp4'
        timing = extract_timestamps(source, str(ROOT / 'tools/ffmpeg/bin/ffprobe.exe'))
        if timing['status'] != 'ok':
            raise ValueError('Source clock unavailable')
        write(folder / 'timestamps.json', timing)
        times = [f['source_local_s'] for f in timing['frames']]
        fractions = (.10, .25, .40, .55, .70, .85)
        indices = [max(0, bisect.bisect_right(times, float(times[-1]*f)) - 1) for f in fractions]
        arrays = decode(source, indices)
        canvas = Image.new('RGB', (1280, 680), 'white')
        draw = ImageDraw.Draw(canvas)
        rows = []
        for n, index in enumerate(indices):
            name = f'sample{n+1}.png'
            Image.fromarray(arrays[index]).save(folder / name)
            x, y = n % 2 * 640, n // 2 * 224
            draw.text((x+10, y+3), f'{ident} | sample{n+1} | {times[index]:.3f}s | raw RGB / NOT GT', fill='black')
            canvas.paste(Image.fromarray(arrays[index]).resize((356, 200)), (x+8, y+24))
            rows.append(dict(file=name, image_sha256=sha(folder/name), native_index=index,
                             source_time_s=times[index], fraction=fractions[n]))
        canvas.save(folder / 'contact.png')
        write(folder / 'receipt.json', dict(rows=rows, source_sha256=sha(source),
              selection='fixed .10/.25/.40/.55/.70/.85 duration fractions, before inference',
              model_selection=False, expert_labels=0))
        print(dict(video_id=ident, raw_samples=len(rows)), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--screen', action='store_true')
    a = p.parse_args()
    screen(a.output) if a.screen else acquire(a.output)
