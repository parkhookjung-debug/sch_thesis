"""v111 correction (2026-10-25): distance-from-start table on the SAME frames - every method binned by distance from k* (T1/T2 start)."""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import eval_v101_method as M, score as S
sys.stdout.reconfigure(encoding='utf-8')
by = {ds: S.rows_for(ds, M.load(ds)) for ds in ('dev', 'holdout')}
rows = {n: by['dev'][n] + by['holdout'][n] for n in by['dev']}
pr = {}
for ds in ('dev', 'holdout'):
    for p in (S.F9/'prompts'/ds).glob('*.json'):
        d = json.loads(p.read_text(encoding='utf-8')); pr[d['group']] = d
def b(r):
    d = pr[r['group']]; k = abs(d['keyframes'].index(r['frame']) - d['keyframes'].index(d['kstar'])); return '1' if k == 1 else '2' if k == 2 else '3+'
out = {}
for n in ('B0', 'v106', 'P1_T1', 'P2_T1', 'P2_T3'):
    out[n] = {}
    for bb in ('1', '2', '3+'):
        s = [r for r in rows[n] if b(r) == bb]; out[n][bb] = dict(n=len(s), acc=round(sum(r['outcome'] == 'correct' for r in s) / len(s), 3), swap=round(sum(r['outcome'] == 'opponent_swap' for r in s) / len(s), 3))
(S.F9/'report_dist_kstar.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
for n, o in out.items(): print(n, o)
