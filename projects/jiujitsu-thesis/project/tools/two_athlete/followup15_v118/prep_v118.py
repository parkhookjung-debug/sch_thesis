"""v118 detached prep (CPU only, no training): wait for the COCO fetch, then build the val and train caches.
Log: data/derived/two_athlete/followup15_v118/prep.log (PREP_DONE / PREP_FAILED)."""
from pathlib import Path
import subprocess
import time

R = Path('D:/Assign/JIUJITSU'); OUT = R/'data/derived/two_athlete/followup15_v118'; LOG = OUT/'prep.log'
FETCH = R/'data/external/coco2017_v118/fetch.log'


def log(m):
    with LOG.open('a', encoding='utf-8') as f: f.write(time.strftime('%Y-%m-%d %H:%M:%S ') + m + '\n')


def main():
    log('waiting for COCO fetch')
    while True:
        t = FETCH.read_text(encoding='utf-8') if FETCH.exists() else ''
        if 'FETCH_FAILED' in t.splitlines()[-1:][0] if t else False: raise RuntimeError('fetch failed')
        if 'FETCH_DONE' in t: break
        time.sleep(60)
    for sp in ('val', 'train'):
        if (OUT/f'cache_{sp}.json').exists(): continue
        log('RUN data ' + sp)
        with LOG.open('a', encoding='utf-8') as f:
            r = subprocess.run([str(R/'.venv/Scripts/python.exe'), str(R/'tools/two_athlete/followup15_v118/data_v118.py'), '--split', sp], cwd=str(R), stdout=f, stderr=subprocess.STDOUT)
        if r.returncode: raise RuntimeError(f'data {sp} exit {r.returncode}')
    log('PREP_DONE')


if __name__ == '__main__':
    try: main()
    except Exception as e: log('PREP_FAILED ' + repr(e)); raise
