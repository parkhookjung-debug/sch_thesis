"""v118 CrowdPose fetch (detached). Files linked from the official repo https://github.com/Jeff-sjtu/CrowdPose (Google Drive, public
links, no login). The repo states no dataset license -> research-only use, nothing redistributed (LICENSE_NOTE.txt).
Log: data/external/crowdpose_v118/fetch.log (FETCH_DONE / FETCH_FAILED)."""
from pathlib import Path
import subprocess
import time
import zipfile

OUT = Path('D:/Assign/JIUJITSU/data/external/crowdpose_v118'); LOG = OUT/'fetch.log'
U = 'https://drive.usercontent.google.com/download?id={}&export=download&confirm=t'
FILES = {'crowdpose_train.json': '1b3APtKpc43dx_5FxizbS-EWGvd-zl7Lb', 'crowdpose_val.json': '18-IwNa6TOGQPE0RqGNjNY1cJOfNC7MXj',
         'crowdpose_trainval.json': '13xScmTWqO6Y6m_CjiQ-23ptgX9sC-J9I', 'crowdpose_test.json': '1FUzRj-dPbL1OyBwcIX2BgFPEaY5Yrz7S',
         'images.zip': '1VprytECcLtU4tKP32SYi_7oDRbw7yUTL'}


def log(m):
    with LOG.open('a', encoding='utf-8') as f: f.write(time.strftime('%Y-%m-%d %H:%M:%S ') + m + '\n')


def main():
    OUT.mkdir(parents=True, exist_ok=True); log('start')
    for name, fid in FILES.items():
        p = OUT/name
        if (OUT/(name + '.ok')).exists(): continue
        for k in range(6):
            r = subprocess.run(['curl.exe', '-L', '-sS', '--retry', '5', '-C', '-', '-o', str(p), U.format(fid)])
            if r.returncode == 0: break
            log(f'retry {name} rc={r.returncode}'); time.sleep(2 ** (k + 1))
        else: raise RuntimeError('download failed ' + name)
        if p.stat().st_size < 10000 or p.read_bytes()[:15].lower().startswith(b'<!doctype'): raise RuntimeError('got html instead of ' + name)
        log(f'downloaded {name} {p.stat().st_size}')
        if name.endswith('.zip'):
            with zipfile.ZipFile(p) as zf: zf.extractall(OUT)
        (OUT/(name + '.ok')).write_text('ok')
    log('FETCH_DONE')


if __name__ == '__main__':
    try: main()
    except Exception as e: log('FETCH_FAILED ' + repr(e)); raise
