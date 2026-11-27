"""Bounded CC-signaled YouTube intake; no cookies, login or access bypass."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from heel_setup_geometry_probe_v1 import read, sha, write

VIDEOS = ('OB5Z-2nZnzg', '7v9tVMKWzz4')


def acquire(output):
    output.mkdir(parents=True, exist_ok=True)
    for ident in VIDEOS:
        folder = output / ident
        folder.mkdir(exist_ok=True)
        receipt = folder / 'receipt.json'
        if receipt.exists():
            data = read(receipt)
            if sha(folder / 'source.mp4') != data['source_sha256']:
                raise ValueError('Completed source changed')
            continue
        url = 'https://www.youtube.com/watch?v=' + ident
        base = [sys.executable, '-B', '-m', 'yt_dlp', '--ignore-config', '--no-playlist',
                '--no-progress', '--socket-timeout', '20', '--retries', '1',
                '--fragment-retries', '1', '--js-runtimes', 'node:D:\\node.exe']
        metadata = subprocess.run([*base, '--skip-download', '--dump-single-json', url],
                                  capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=120)
        if metadata.returncode:
            raise ValueError('Public metadata failed: ' + metadata.stderr[-1000:])
        full = json.loads(metadata.stdout)
        license_text = full.get('license') or ''
        if 'creative commons' not in license_text.lower() or full['id'] != ident:
            raise ValueError('No verified CC signal for this training candidate: ' + ident)
        if not 1 <= full.get('duration', 0) <= 120:
            raise ValueError('Candidate duration outside pilot budget')
        source = folder / 'source.mp4'
        download = subprocess.run([*base, '--no-overwrites', '--max-filesize', '60M',
                                   '-f', 'bestvideo[vcodec^=avc1][height<=720][width<=1280]/bestvideo[ext=mp4][height<=720][width<=1280]',
                                   '-o', str(source), '--print-json', url], capture_output=True,
                                  text=True, encoding='utf-8', errors='replace', timeout=180)
        if download.returncode or not source.exists():
            raise ValueError('Public download failed: ' + download.stderr[-1000:])
        actual = json.loads(next(line for line in reversed(download.stdout.splitlines()) if line.startswith('{')))
        if actual.get('license') != license_text or actual['id'] != ident or source.stat().st_size > 60 * 1024 * 1024:
            raise ValueError('Source/license changed during intake')
        write(folder / 'metadata.json', {k: actual.get(k) for k in
              ('id', 'title', 'channel', 'channel_id', 'uploader_url', 'upload_date', 'duration',
               'license', 'webpage_url', 'width', 'height', 'fps', 'format_id')})
        write(receipt, dict(video_id=ident, source_url=url, source_sha256=sha(source),
              bytes=source.stat().st_size, metadata_sha256=sha(folder / 'metadata.json'),
              source_license_signal=license_text, reuse_basis='publisher YouTube Creative Commons signal',
              title_is_frame_label=False, independent_ground_truth=False,
              intended_use='attributed local weak-training pilot; no source/model republication',
              copyright_chain_independently_verified=False, cookies_used=False, access_bypass=False))
        print(json.dumps({k: actual.get(k) for k in ('id', 'title', 'channel', 'duration', 'license')}, ensure_ascii=True), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    acquire(parser.parse_args().output)
