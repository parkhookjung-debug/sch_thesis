"""v118 detached full run (user said "돌려"): fetch resume -> caches -> train -> val -> 38-group inference -> one-time score.
Log: data/derived/two_athlete/followup15_v118/run.log (RUN_DONE / RUN_FAILED). Each step skips work already done."""
from pathlib import Path
import subprocess
import time

R = Path('D:/Assign/JIUJITSU'); T = R/'tools/two_athlete/followup15_v118'; OUT = R/'data/derived/two_athlete/followup15_v118'; LOG = OUT/'run.log'
PY, VP = R/'.venv/Scripts/python.exe', R/'.venv-vitpose/Scripts/python.exe'


def log(m):
    with LOG.open('a', encoding='utf-8') as f: f.write(time.strftime('%Y-%m-%d %H:%M:%S ') + m + '\n')


def run(py, *args):
    log('RUN ' + ' '.join(args))
    with LOG.open('a', encoding='utf-8') as f:
        r = subprocess.run([str(py), *args], cwd=str(R), stdout=f, stderr=subprocess.STDOUT)
    if r.returncode: raise RuntimeError(f'{args} exit {r.returncode}')


def main():
    log('start')
    run(PY, str(T/'fetch_v118.py'))
    for sp in ('val', 'train'):
        if not (OUT/f'cache_{sp}.json').exists(): run(PY, str(T/'data_v118.py'), '--split', sp)
    run(VP, str(T/'train_v118.py'), 'train')
    if not (OUT/'val_main.json').exists(): run(VP, str(T/'train_v118.py'), 'val')
    run(VP, str(T/'train_v118.py'), 'infer')
    if not (OUT/'score.json').exists(): run(PY, str(T/'score_v118.py'))
    log('RUN_DONE')


if __name__ == '__main__':
    try: main()
    except Exception as e: log('RUN_FAILED ' + repr(e)); raise
