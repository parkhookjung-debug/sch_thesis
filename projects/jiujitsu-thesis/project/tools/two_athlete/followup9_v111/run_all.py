"""v111 detached pipeline (plain python; survives the Claude session). Waits for run_track.bat (ALL_TRACK_DONE in track.log),
then pose P1/P2 for T1-T3 on dev+holdout, scoring with leave-one-group-out selection, and - only if the pre-set criterion passes -
the fixed setting on the Harmony4D repeat-check data (track + pose + score). Writes PIPELINE_DONE / PIPELINE_FAILED to pipeline.log."""
import json
from pathlib import Path
import subprocess
import time

R = Path('D:/Assign/JIUJITSU'); T = R/'tools/two_athlete/followup9_v111'; F = R/'data/derived/two_athlete/followup9_v111'
LOG = F/'pipeline.log'
PY = {'dam': R/'.venv-dam4sam/Scripts/python.exe', 'mask': R/'.venv-maskpose/Scripts/python.exe', 'top': R/'.venv-topdown/Scripts/python.exe', 'base': R/'.venv/Scripts/python.exe'}


def log(msg):
    with LOG.open('a', encoding='utf-8') as f: f.write(time.strftime('%Y-%m-%d %H:%M:%S ') + msg + '\n')


def run(py, *args):
    log('RUN ' + ' '.join(map(str, args)))
    with LOG.open('a', encoding='utf-8') as f:
        r = subprocess.run([str(PY[py]), str(T/args[0]), *map(str, args[1:])], cwd=str(R), stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0: raise RuntimeError(f'{args} exit {r.returncode}')


def main():
    log('pipeline start; waiting for tracking')
    while 'ALL_TRACK_DONE' not in (F/'track.log').read_text(encoding='utf-8', errors='ignore'): time.sleep(120)
    for _ in range(3):     # re-run tracking for any group that is still missing (resumable)
        n = len(list((F/'track').glob('T*/dev/*/track.json'))) + len(list((F/'track').glob('T*/holdout/*/track.json'))); log(f'tracking check: {n}/105 track.json')
        if n >= 105: break
        for Tk in ('T2', 'T1', 'T3'):
            for s in ('holdout', 'dev'): run('dam', 'track.py', Tk, s)
    run('mask', 'pose.py', 'P1', 'T1,T2,T3', 'dev,holdout')
    run('top', 'pose.py', 'P2', 'T1,T2,T3', 'dev,holdout')
    run('base', 'score.py')
    res = json.loads((F/'score.json').read_text(encoding='utf-8'))
    log(f"score: pass={res['pass']} final={res['final_setting_all35']}")
    if res['pass']:
        P, Tk = res['final_setting_all35'].split('_')
        run('dam', 'track.py', Tk, 'harmony')
        run('mask' if P == 'P1' else 'top', 'pose.py', P, Tk, 'harmony')
        run('base', 'score.py', 'harmony', res['final_setting_all35'])
    log('PIPELINE_DONE')


if __name__ == '__main__':
    try: main()
    except Exception as e: log('PIPELINE_FAILED ' + repr(e)); raise
