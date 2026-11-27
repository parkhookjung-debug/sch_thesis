"""v114 detached pipeline (started automatically by the start-fix tool once all 8 groups are saved, or by hand):
track_v114 (.venv-dam4sam) -> pose_v114 (.venv-maskpose) -> items_v114 (.venv). Log: followup11_v114/pipeline.log (ITEMS_READY / PIPELINE_FAILED)."""
from pathlib import Path
import subprocess
import time

R = Path('D:/Assign/JIUJITSU'); T = R/'tools/two_athlete/followup11_v114'; F = R/'data/derived/two_athlete/followup11_v114'; LOG = F/'pipeline.log'
PY = {'dam': R/'.venv-dam4sam/Scripts/python.exe', 'mask': R/'.venv-maskpose/Scripts/python.exe', 'base': R/'.venv/Scripts/python.exe'}


def log(m):
    F.mkdir(parents=True, exist_ok=True)
    with LOG.open('a', encoding='utf-8') as f: f.write(time.strftime('%Y-%m-%d %H:%M:%S ') + m + '\n')


def run(py, script):
    log('RUN ' + script)
    with LOG.open('a', encoding='utf-8') as f:
        r = subprocess.run([str(PY[py]), str(T/script)], cwd=str(R), stdout=f, stderr=subprocess.STDOUT)
    if r.returncode: raise RuntimeError(f'{script} exit {r.returncode}')


def main():
    log('start')
    for _ in range(2): run('dam', 'track_v114.py')
    run('mask', 'pose_v114.py'); run('base', 'items_v114.py'); log('ITEMS_READY')


if __name__ == '__main__':
    try: main()
    except Exception as e: log('PIPELINE_FAILED ' + repr(e)); raise
