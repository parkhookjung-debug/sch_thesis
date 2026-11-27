"""v115 detached pipeline: track_a (holdout, dev) -> name -> pose_a -> score_a. Resumable; PIPELINE_DONE / PIPELINE_FAILED in pipeline.log."""
from pathlib import Path
import subprocess
import time

R = Path('D:/Assign/JIUJITSU'); T = R/'tools/two_athlete/followup12_v115'; F = R/'data/derived/two_athlete/followup12_v115'; LOG = F/'pipeline.log'
PY = {'dam': R/'.venv-dam4sam/Scripts/python.exe', 'mask': R/'.venv-maskpose/Scripts/python.exe', 'base': R/'.venv/Scripts/python.exe'}


def log(m):
    with LOG.open('a', encoding='utf-8') as f: f.write(time.strftime('%Y-%m-%d %H:%M:%S ') + m + '\n')


def run(py, *a):
    log('RUN ' + ' '.join(a))
    with LOG.open('a', encoding='utf-8') as f:
        r = subprocess.run([str(PY[py]), str(T/a[0]), *a[1:]], cwd=str(R), stdout=f, stderr=subprocess.STDOUT)
    if r.returncode: raise RuntimeError(f'{a} exit {r.returncode}')


def main():
    log('start')
    for _ in range(3):
        for s in ('holdout', 'dev'): run('dam', 'track_a.py', s)
        n = len(list((F/'track/raw').glob('*/*/track.json'))); log(f'tracks {n}/35')
        if n >= 35: break
    run('base', 'name.py'); run('mask', 'pose_a.py'); run('base', 'score_a.py'); log('PIPELINE_DONE')


if __name__ == '__main__':
    try: main()
    except Exception as e: log('PIPELINE_FAILED ' + repr(e)); raise
