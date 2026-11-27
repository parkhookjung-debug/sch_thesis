"""Additional original-publisher candidates with explicit CC signals, bounded intake."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from heel_setup_geometry_probe_v1 import read, sha, write

CANDIDATES = {
    'NltrDyH8PLQ': 'BattleBeetle',
    'ezlxJG2AA4E': 'BattleBeetle',
    'RLfzQWYDT78': 'DanTheWolfman',
}


def acquire(output):
    output.mkdir(parents=True, exist_ok=True)
    for ident, publisher in CANDIDATES.items():
        folder = output / ident
        folder.mkdir(exist_ok=True)
        receipt_path = folder / 'receipt.json'
        if receipt_path.exists():
            receipt = read(receipt_path)
            if sha(folder / 'source.mp4') != receipt['source_sha256'] or sha(folder / 'metadata.json') != receipt['metadata_sha256']:
                raise ValueError('Completed intake changed')
            continue
        url = 'https://www.youtube.com/watch?v=' + ident
        base = [sys.executable, '-B', '-m', 'yt_dlp', '--ignore-config', '--no-playlist',
                '--no-progress', '--socket-timeout', '20', '--retries', '1',
                '--fragment-retries', '1', '--js-runtimes', 'node:D:\\node.exe']
        result = subprocess.run([*base, '--skip-download', '--dump-single-json', url],
                                capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=120)
        if result.returncode:
            raise ValueError('Public metadata failed: ' + result.stderr[-500:])
        metadata = json.loads(result.stdout)
        if (metadata['id'] != ident or metadata['channel'] != publisher
                or 'creative commons' not in (metadata.get('license') or '').lower()
                or not 1 <= metadata.get('duration', 0) <= 180):
            raise ValueError('Publisher, CC signal or duration gate failed')
        source = folder / 'source.mp4'
        result = subprocess.run([*base, '--no-overwrites', '--max-filesize', '80M',
                '-f', 'bestvideo[vcodec^=avc1][height<=720][width<=1280]/bestvideo[ext=mp4][height<=720][width<=1280]',
                '-o', str(source), '--print-json', url], capture_output=True, text=True,
                encoding='utf-8', errors='replace', timeout=180)
        if result.returncode or not source.exists():
            raise ValueError('Public source intake failed: ' + result.stderr[-500:])
        actual = json.loads(next(line for line in reversed(result.stdout.splitlines()) if line.startswith('{')))
        if actual['id'] != ident or actual['channel'] != publisher or actual.get('license') != metadata.get('license') or source.stat().st_size > 80 * 1024 * 1024:
            raise ValueError('Source provenance changed')
        write(folder / 'metadata.json', {k: actual.get(k) for k in
              ('id', 'title', 'channel', 'channel_id', 'uploader_url', 'upload_date', 'duration',
               'license', 'webpage_url', 'width', 'height', 'fps', 'format_id')})
        write(receipt_path, dict(video_id=ident, source_url=url, source_sha256=sha(source),
              metadata_sha256=sha(folder / 'metadata.json'), bytes=source.stat().st_size,
              source_license_signal=actual['license'], publisher=publisher,
              intended_use='attributed local weak pilot; not source/model republication',
              copyright_chain_independently_verified=False, independent_ground_truth=False,
              cookies_used=False, access_bypass=False, title_is_frame_label=False))
        print(json.dumps({k: actual.get(k) for k in ('id', 'title', 'channel', 'duration', 'license')}, ensure_ascii=True), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    acquire(parser.parse_args().output)
