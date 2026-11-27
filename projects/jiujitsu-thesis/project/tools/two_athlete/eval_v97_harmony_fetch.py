"""v97 step 2a (.venv): Harmony4D TEST split, cam01 frames between the first and last v82 keyframe of each of the 25 sequences
(MIT, pinned HF revision, HTTP byte ranges of single members only - no full archive download, no login, no bypass).
Uses the archive index saved in v82 (data/external/harmony4d_v82/<name>/index.json). One ranged request per member
(local header + data); the member's CRC32 is checked. Original JPEG bytes are stored unchanged; inference downsizes them
exactly like v82 (PIL bilinear x0.5). Output: data/external/harmony4d_v97_dense/<group>/<frame>.jpg + receipt.json."""
import binascii
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import struct
import sys
import threading
import time
import urllib.request
import zlib

ROOT = Path('D:/Assign/JIUJITSU')
sys.path.insert(0, str(ROOT/'tools/two_athlete'))
import harmony_external_v82 as H

OUT = ROOT/'data/external/harmony4d_v97_dense'
# HF publishes a fixed-window limit (3000 requests / 300 s); stay well below it (<= 5 requests/s, shared by all threads).
_PACE = threading.Lock(); _LAST = [0.0]; MIN_GAP = 0.2


def pace():
    with _PACE:
        wait = _LAST[0] + MIN_GAP - time.time()
        if wait > 0: time.sleep(wait)
        _LAST[0] = time.time()


def fetch_member(url, etag, row):
    start = row['header_offset']; end = start + 30 + len(row['name'].encode()) + 256 + row['compressed_size']
    req = urllib.request.Request(url, headers={'Range': f'bytes={start}-{end}', 'Accept-Encoding': 'identity', 'If-Match': etag})
    for attempt in range(4):
        pace()
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if r.status != 206: raise ValueError('range not honoured')
                buf = r.read(); break
        except Exception as e:
            if getattr(e, 'code', None) == 429 or attempt == 3: raise   # rate limit: stop, never hammer
    sig, _, _, method, _, _, crc, csize, usize, nlen, xlen = struct.unpack('<IHHHHHIIIHH', buf[:30])
    if sig != 0x04034b50: raise ValueError('bad local header')
    csize = row['compressed_size']; off = 30 + nlen + xlen
    data = buf[off:off + csize]
    if method == 8: data = zlib.decompress(data, -15)
    elif method != 0: raise ValueError('unsupported compression')
    if len(data) != row['size'] or (crc and (binascii.crc32(data) & 0xffffffff) != crc): raise ValueError('size/CRC mismatch ' + row['name'])
    return data


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    OUT.mkdir(parents=True, exist_ok=True)
    receipt = {}
    for name, url in H.ARCHIVES.items():
        rows = {r['name']: r for r in json.loads((H.BASE/name/'index.json').read_text(encoding='utf-8'))}
        etag = json.loads((H.BASE/name/'index_receipt.json').read_text(encoding='utf-8'))['etag']
        top = next(iter(rows)).split('/')[0]
        for pk in sorted(H.PACKETS.glob(f'H{name[:2].upper()}*')):
            man = json.loads((pk/'manifest.json').read_text(encoding='utf-8'))
            seq, cam = man['sequence'], man['camera']; keys = [im['source_frame_index'] for im in man['images']]
            members = [f'{top}/{seq}/exo/{cam}/images/{f:05d}.jpg' for f in range(keys[0], keys[-1] + 1)]
            members = [m for m in members if m in rows]
            d = OUT/pk.name; d.mkdir(exist_ok=True)
            todo = [m for m in members if not (d/Path(m).name).exists()]
            def job(m):
                data = fetch_member(url, etag, rows[m])
                with open(d/Path(m).name, 'xb') as fh: fh.write(data)
                return len(data)
            with ThreadPoolExecutor(8) as ex: got = sum(ex.map(job, todo))
            bad = [m for m in members if (d/Path(m).name).stat().st_size != rows[m]['size']]   # size check vs central directory (CRC checked on fetch)
            receipt[pk.name] = dict(sequence=seq, camera=cam, first=keys[0], last=keys[-1], frames=len(members), new_bytes=got, crc_fail=len(bad))
            print(pk.name, receipt[pk.name], flush=True)
    (OUT/'receipt.json').write_text(json.dumps(dict(revision=H.REV, archives=H.ARCHIVES, groups=receipt, full_download=False), indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
