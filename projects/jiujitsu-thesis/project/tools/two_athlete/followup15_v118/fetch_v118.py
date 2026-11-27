"""v118 data fetch (detached; plan docs/followup15_plan_v118.md). Official COCO 2017 files from images.cocodataset.org
(annotations CC BY 4.0; images under Flickr terms of use - see data/external/coco2017_v118/LICENSE_NOTE.txt). Resumable (curl -C -),
then unzip. Log: data/external/coco2017_v118/fetch.log (FETCH_DONE / FETCH_FAILED)."""
from pathlib import Path
import subprocess
import time
import zipfile

OUT = Path('D:/Assign/JIUJITSU/data/external/coco2017_v118'); LOG = OUT/'fetch.log'
FILES = ['http://images.cocodataset.org/annotations/annotations_trainval2017.zip',
         'http://images.cocodataset.org/zips/val2017.zip',
         'http://images.cocodataset.org/zips/train2017.zip']


def log(m):
    with LOG.open('a', encoding='utf-8') as f: f.write(time.strftime('%Y-%m-%d %H:%M:%S ') + m + '\n')


def one(url):
        z = OUT/url.rsplit('/', 1)[1]; done = OUT/(z.stem + '.extracted')
        if done.exists(): return
        for k in range(6):
            r = subprocess.run(['curl.exe', '-L', '-sS', '--retry', '5', '-C', '-', '-o', str(z), url])
            if r.returncode == 0: break
            log(f'retry {z.name} rc={r.returncode}'); time.sleep(2 ** (k + 1))
        else: raise RuntimeError('download failed ' + url)
        log(f'downloaded {z.name} {z.stat().st_size}')
        with zipfile.ZipFile(z) as zf: zf.extractall(OUT)
        done.write_text('ok'); log(f'extracted {z.name}')


def main():
    from concurrent.futures import ThreadPoolExecutor
    OUT.mkdir(parents=True, exist_ok=True); log('start (parallel)')
    with ThreadPoolExecutor(len(FILES)) as ex: list(ex.map(one, FILES))
    log('FETCH_DONE')


if __name__ == '__main__':
    try: main()
    except Exception as e: log('FETCH_FAILED ' + repr(e)); raise
