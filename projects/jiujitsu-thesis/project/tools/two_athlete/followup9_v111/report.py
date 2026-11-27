"""v111 report tables (.venv, after score.py): per-occlusion (L0/L1/L2) accuracy & swap rate and by keyframe distance from the
setting's start frame (1, 2, 3+ keyframes away), for B0, v106, the 6 settings and the leave-one-group-out CV predictions.
Output followup9_v111/report.json"""
import collections
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import eval_v101_method as M
import score as S

F9 = S.F9


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    sc = json.loads((F9/'score.json').read_text(encoding='utf-8')); picks = sc['cv_picks']
    by = {ds: S.rows_for(ds, M.load(ds)) for ds in ('dev', 'holdout')}
    rows = {n: by['dev'][n] + by['holdout'][n] for n in by['dev']}
    rows['CV'] = [r for g, s in picks.items() for r in rows[s] if r['group'] == g]
    pr = {}
    for ds in ('dev', 'holdout'):
        for p in (F9/'prompts'/ds).glob('*.json'):
            d = json.loads(p.read_text(encoding='utf-8')); pr[d['group']] = d
    def dist(r, setting):
        d = pr[r['group']]; keys = d['keyframes']; start = d['k0'] if setting.endswith('T3') or setting in ('B0', 'v106') else d['kstar']
        k = abs(keys.index(r['frame']) - keys.index(start)); return '1' if k == 1 else '2' if k == 2 else '3+'
    def agg(rs):
        n = len(rs); return dict(n=n, acc=sum(r['outcome'] == 'correct' for r in rs) / n if n else None, swap=sum(r['outcome'] == 'opponent_swap' for r in rs) / n if n else None)
    out = {}
    for name, rs in rows.items():
        o = dict(occ={lv: agg([r for r in rs if r['occlusion'] == lv]) for lv in ('L0', 'L1', 'L2')})
        if name != 'CV':
            o['dist'] = {b: agg([r for r in rs if dist(r, name) == b]) for b in ('1', '2', '3+')}
        else:
            o['dist'] = {b: agg([r for r in rs if dist(r, picks[r['group']]) == b]) for b in ('1', '2', '3+')}
        out[name] = o
    (F9/'report.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    for n, o in out.items(): print(n, o)


if __name__ == '__main__':
    main()
