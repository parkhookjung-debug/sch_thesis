"""v111 sanity check of the leave-one-group-out result (diagnostic; same rows/selection as score.py)."""
import collections, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import eval_v101_method as M, score as S
sys.stdout.reconfigure(encoding='utf-8')
by = {ds: S.rows_for(ds, M.load(ds)) for ds in ('dev', 'holdout')}
rows = {n: by['dev'][n] + by['holdout'][n] for n in by['dev']}
pg = {n: collections.defaultdict(lambda: [0, 0, 0]) for n in rows}
for n, rs in rows.items():
    for r in rs: v = pg[n][r['group']]; v[0] += r['outcome'] == 'correct'; v[1] += r['outcome'] == 'opponent_swap'; v[2] += 1
sc = json.loads((S.F9/'score.json').read_text(encoding='utf-8')); out = []
for g, s in sorted(sc['cv_picks'].items()):
    n = pg['B0'][g][2]; best = max(S.SET, key=lambda x: pg[x][g][0])
    out.append(dict(group=g, n=n, pick=s, acc_pick=round(pg[s][g][0] / n, 3), acc_B0=round(pg['B0'][g][0] / n, 3), best_for_g=best, acc_best=round(pg[best][g][0] / n, 3),
                    acc_all={x: round(pg[x][g][0] / n, 3) for x in S.SET}))
for o in out: print(o)
tot = sum(o['n'] for o in out); print('CV acc', sum(o['acc_pick'] * o['n'] for o in out) / tot, 'picked==best-for-g', sum(o['pick'] == o['best_for_g'] for o in out))
