"""v97 candidate D data (.venv): Harmony4D TRAIN split only (02_grappling, 03_grappling2; MIT, pinned HF revision, HTTP byte
ranges of single members - no full download, no login). The test split (our 250 external-benchmark frames and the Harmony
re-check sequences) and our own videos are never used for training.
index: archive central directory -> data/external/harmony4d_v97_train/<name>/index.json
fetch: per sequence, 5 exo cameras evenly spread, frames evenly spaced that have image + poses2d + bbox (target ~PER_SEQ images
       per sequence) -> image JPEG bytes + publisher 2D pose/box (aria01/aria02) stored as JSON (plain floats).
Output: data/external/harmony4d_v97_train/<name>/{frames/<seq>_<cam>_<frame>.jpg, labels.jsonl}"""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import sys
import threading
import zipfile

ROOT = Path('D:/Assign/JIUJITSU')
sys.path.insert(0, str(ROOT/'tools/two_athlete'))
import harmony_external_v82 as H
from eval_v97_harmony_fetch import fetch_member

REV = H.REV
ARCH = {'grappling': f'https://huggingface.co/datasets/Jyun-Ting/Harmony4D/resolve/{REV}/train/02_grappling.zip',
        'grappling2': f'https://huggingface.co/datasets/Jyun-Ting/Harmony4D/resolve/{REV}/train/03_grappling2.zip'}
OUT = ROOT/'data/external/harmony4d_v97_train'
N_CAMS, PER_SEQ = 5, 120


def index():
    from public_bjj_prepare import RangeFile
    for name, url in ARCH.items():
        d = OUT/name; d.mkdir(parents=True, exist_ok=True)
        if (d/'index.json').exists(): continue
        remote = RangeFile(url, budget=512 * 1024 * 1024)
        with zipfile.ZipFile(remote) as z:
            rows = [dict(name=i.filename, size=i.file_size, compressed_size=i.compress_size, header_offset=i.header_offset) for i in z.infolist()]
        (d/'index.json').write_text(json.dumps(rows), encoding='utf-8')
        (d/'index_receipt.json').write_text(json.dumps(dict(url=url, revision=REV, archive_bytes=remote.size, etag=remote.etag, range_bytes=remote.transferred,
                                                            members=len(rows), full_download=False)), encoding='utf-8')
        print(name, len(rows), 'members', remote.transferred, 'bytes', flush=True)


def plan(name):
    rows = json.loads((OUT/name/'index.json').read_text(encoding='utf-8')); names = {r['name']: r for r in rows}
    seqs = {}
    for r in rows:
        m = re.fullmatch(r'([^/]+)/([^/]+)/exo/(cam\d+)/images/(\d+)\.jpg', r['name'])
        if m: seqs.setdefault((m[1], m[2]), {}).setdefault(m[3], []).append(m[4])
    picks = []
    for (top, seq), cams in sorted(seqs.items()):
        cl = sorted(cams); cl = [cl[int(i * len(cl) / N_CAMS)] for i in range(min(N_CAMS, len(cl)))]
        per_cam = max(1, PER_SEQ // len(cl))
        for cam in cl:
            ok = sorted(f for f in cams[cam] if f'{top}/{seq}/processed_data/poses2d/{cam}/{f}.npy' in names and f'{top}/{seq}/processed_data/bbox/{cam}/{f}.npy' in names)
            for i in range(min(per_cam, len(ok))):
                f = ok[int((i + 0.5) * len(ok) / min(per_cam, len(ok)))]
                picks.append(dict(seq=seq, cam=cam, frame=f, image=f'{top}/{seq}/exo/{cam}/images/{f}.jpg',
                                  pose=f'{top}/{seq}/processed_data/poses2d/{cam}/{f}.npy', box=f'{top}/{seq}/processed_data/bbox/{cam}/{f}.npy'))
    return picks, names


def fetch():
    from harmony_subset import load_publisher_npy
    for name, url in ARCH.items():
        d = OUT/name; (d/'frames').mkdir(parents=True, exist_ok=True)
        etag = json.loads((d/'index_receipt.json').read_text(encoding='utf-8'))['etag']
        picks, names = plan(name); lock = threading.Lock()
        done = set()
        if (d/'labels.jsonl').exists():
            done = {json.loads(l)['file'] for l in (d/'labels.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()}
        fh = (d/'labels.jsonl').open('a', encoding='utf-8')
        def job(p):
            fn = f"{p['seq']}_{p['cam']}_{p['frame']}.jpg"
            if fn in done: return 0
            img = fetch_member(url, etag, names[p['image']]); pose = load_publisher_npy(fetch_member(url, etag, names[p['pose']]))
            box = load_publisher_npy(fetch_member(url, etag, names[p['box']]))
            (d/'frames'/fn).write_bytes(img)
            rec = dict(file=fn, seq=p['seq'], cam=p['cam'], frame=p['frame'],
                       people={k: dict(pose=[[float(v) for v in j[:3]] if len(j) >= 3 else [float(j[0]), float(j[1])] for j in pose[k]], box=[float(v) for v in box[k][:5]]) for k in pose})
            with lock: fh.write(json.dumps(rec) + '\n'); fh.flush()
            return 1
        with ThreadPoolExecutor(8) as ex: n = sum(ex.map(job, picks))
        fh.close(); print(name, 'planned', len(picks), 'new', n, flush=True)


if __name__ == '__main__':
    {'index': index, 'fetch': fetch}[sys.argv[1]]()
