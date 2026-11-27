"""v116 detached pipeline: waits for v115 PIPELINE_DONE/FAILED, then track_n (holdout, dev) -> pose (P1 on T1n1/3/5) -> score_n."""
from pathlib import Path
import shutil
import subprocess
import time

R = Path('D:/Assign/JIUJITSU'); T = R/'tools/two_athlete/followup13_v116'; F = R/'data/derived/two_athlete/followup13_v116'; LOG = F/'pipeline.log'
PY = {'dam': R/'.venv-dam4sam/Scripts/python.exe', 'mask': R/'.venv-maskpose/Scripts/python.exe', 'base': R/'.venv/Scripts/python.exe'}
V115 = R/'data/derived/two_athlete/followup12_v115/pipeline.log'


def log(m):
    with LOG.open('a', encoding='utf-8') as f: f.write(time.strftime('%Y-%m-%d %H:%M:%S ') + m + '\n')


def run(py, script, *a):
    log('RUN ' + str(script) + ' ' + ' '.join(a))
    with LOG.open('a', encoding='utf-8') as f:
        r = subprocess.run([str(PY[py]), str(script), *a], cwd=str(R), stdout=f, stderr=subprocess.STDOUT)
    if r.returncode: raise RuntimeError(f'{script} {a} exit {r.returncode}')


def main():
    log('waiting for v115')
    while not (V115.exists() and any(x in V115.read_text(encoding='utf-8', errors='ignore') for x in ('PIPELINE_DONE', 'PIPELINE_FAILED'))): time.sleep(120)
    log('start')
    for ds in ('dev', 'holdout'):        # prompts for the frozen v111 pose.py (read-only copy of the v113 prompt files)
        (F/'prompts'/ds).mkdir(parents=True, exist_ok=True)
        for p in (R/'data/derived/two_athlete/followup10_v113/prompts'/ds).glob('*.json'): shutil.copy(p, F/'prompts'/ds/p.name)
    for _ in range(3):
        for s in ('holdout', 'dev'): run('dam', T/'track_n.py', s)
        n = sum(len(list((F/'track'/c).glob('*/*/track.json'))) for c in ('T1n1', 'T1n3', 'T1n5')); log(f'tracks {n}/105')
        if n >= 105: break
    run('mask', T/'pose_n.py'); run('base', T/'score_n.py'); log('PIPELINE_DONE')


if __name__ == '__main__':
    try: main()
    except Exception as e: log('PIPELINE_FAILED ' + repr(e)); raise
