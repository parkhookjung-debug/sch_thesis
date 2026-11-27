"""v113 detached pipeline: track_c (holdout, dev) -> pose_c -> score_c. Resumable; writes PIPELINE_DONE / PIPELINE_FAILED to pipeline.log."""
from pathlib import Path
import subprocess
import time

R = Path('D:/Assign/JIUJITSU'); T = R/'tools/two_athlete/followup10_v113'; F = R/'data/derived/two_athlete/followup10_v113'; LOG = F/'pipeline.log'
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
        for s in ('holdout', 'dev'): run('dam', 'track_c.py', s)
        n = len(list((F/'track/T1c').glob('*/*/track.json'))); log(f'tracks {n}/35')
        if n >= 35: break
    run('mask', 'pose_c.py'); run('base', 'score_c.py'); log('PIPELINE_DONE')


if __name__ == '__main__':
    try: main()
    except Exception as e: log('PIPELINE_FAILED ' + repr(e)); raise
