"""v111 scoring + leave-one-group-out selection (.venv; plan docs/followup9_plan_v111.md).
Settings = {P1,P2} x {T1,T2,T3}; scored keyframes = group keyframes minus k0 and k*; baseline B0 (RTMW + GT-box linking) on the same keys.
Output followup9_v111/score.json  Usage: score.py [harmony <setting>]  (harmony only after the dev criterion passed)"""
import collections
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import eval_v101_method as M

F9 = M.D/'followup9_v111'
SET = [f'{p}_{t}' for p in ('P1', 'P2') for t in ('T1', 'T2', 'T3')]
LOWER = ('left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_ankle', 'right_ankle')


def inst(rec):
    if rec is None or rec['mode'] == 'none':
        return dict(box_xyxy=[0, 0, 1, 1], xy=[], scores=[], lower={n: dict(xy=[0.0, 0.0], score=0.0) for n in LOWER})
    return dict(box_xyxy=rec['box_xyxy'], xy=rec['xy'], scores=rec['scores'], lower=rec['lower'])


def rows_for(ds, data):
    import eval_v97_candidates as C
    ann, rt, cfg, cats, _ = data
    res, rows_by = M.run(ds, 1.0, 0.5, data)
    keys = {}
    for g in cfg['groups']:
        pf = F9/'prompts'/ds/f'{g}.json'
        if pf.exists(): keys[g] = set(json.loads(pf.read_text(encoding='utf-8'))['scored_keyframes'])
    keep = lambda rows: [r for r in rows if r['frame'] in keys.get(r['group'], set())]
    out = {'B0': keep(rows_by['B0']), 'B1': keep(rows_by['B1'])}
    v106 = M.D/'followup7_v106/pose/D'/ds
    b0keys = {(r['group'], r['frame']) for r in out['B0']}
    def load(root, fmt):
        o = {}
        for g in cfg['groups']:
            p = root/f'{g}.json'
            fr = {f['source_frame_index'] for f in ann[g]['frames'] if f['review_status'] == 'complete'}
            got = {int(k): rec for k, rec in json.loads(p.read_text(encoding='utf-8'))['frames'].items()} if p.exists() else {}
            for k in sorted(k for k in fr & keys.get(g, set()) if (g, k) in b0keys):    # same frames as B0; no output -> both missing
                rec = got.get(k, {})
                if True:
                    o[(g, k)] = ([inst(rec.get('A') if fmt == 'v111' or rec.get('A', {}).get('mode') != 'fallback_box' else None),
                                  inst(rec.get('B') if fmt == 'v111' or rec.get('B', {}).get('mode') != 'fallback_box' else None)], {'A': 0, 'B': 1})
        return o
    o = load(v106, 'v106'); out['v106'] = C.score_method(ann, o, cats)[0]
    for s in SET:
        o = load(F9/'pose'/s/ds, 'v111'); out[s] = C.score_method(ann, o, cats)[0]
    # all methods must cover the same (group, frame, athlete, joint) set as B0
    bk = collections.Counter((r['group'], r['frame']) for r in out['B0'])
    for n, rows in out.items():
        mk = collections.Counter((r['group'], r['frame']) for r in rows)
        if mk != bk: print('WARNING coverage', ds, n, len(rows), len(out['B0']), flush=True)
    return out


def stat(rows):
    n = len(rows); c = collections.Counter(r['outcome'] for r in rows)
    return dict(n=n, accuracy=c['correct'] / n, swap=c['opponent_swap'] / n, drift=c['position_drift'] / n, missing=c['missing'] / n,
                n_swap=c['opponent_swap'], L2_swap=(lambda s: sum(r['outcome'] == 'opponent_swap' for r in s) / len(s) if s else None)([r for r in rows if r['occlusion'] == 'L2']))


def boot(rm, rb, N=1000, seed=111):
    def agg(rows):
        by = collections.defaultdict(lambda: [0, 0, 0])
        for r in rows: v = by[r['group']]; v[0] += r['outcome'] == 'correct'; v[1] += r['outcome'] == 'opponent_swap'; v[2] += 1
        return by
    A, B = agg(rm), agg(rb); gs = sorted(set(A) | set(B)); rng = random.Random(seed); da, do = [], []
    for _ in range(N):
        s = [rng.choice(gs) for _ in gs]; a = [sum(A[g][i] for g in s) for i in range(3)]; b = [sum(B[g][i] for g in s) for i in range(3)]
        da.append(a[0] / a[2] - b[0] / b[2]); do.append(a[1] / a[2] - b[1] / b[2])
    da.sort(); do.sort(); q = lambda v: [v[int(.025 * N)], v[int(.975 * N) - 1]]
    sa, sb = stat(rm), stat(rb)
    return dict(acc_diff=sa['accuracy'] - sb['accuracy'], acc_ci=q(da), swap_diff=sa['swap'] - sb['swap'], swap_ci=q(do))


def choose(by, groups):
    sub = lambda n: [r for r in by[n] if r['group'] in groups]
    b = stat(sub('B0')); st = {s: stat(sub(s)) for s in SET}
    ok = [s for s in SET if st[s]['accuracy'] >= b['accuracy']]
    return min(ok, key=lambda s: (st[s]['swap'], -st[s]['accuracy'])) if ok else max(SET, key=lambda s: st[s]['accuracy'])


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    by_ds = {ds: rows_for(ds, M.load(ds)) for ds in ('dev', 'holdout')}
    names = list(by_ds['dev']); allrows = {n: by_ds['dev'][n] + by_ds['holdout'][n] for n in names}
    groups = sorted({r['group'] for r in allrows['B0']})
    picks = {}; cv = []
    for g in groups:
        s = choose(allrows, set(groups) - {g}); picks[g] = s; cv += [r for r in allrows[s] if r['group'] == g]
    final = choose(allrows, set(groups))
    res = dict(per_setting={ds: {n: stat(r) for n, r in by_ds[ds].items()} for ds in by_ds}, pooled={n: stat(r) for n, r in allrows.items()},
               cv_picks=picks, cv_pick_counts=dict(collections.Counter(picks.values())), cv=stat(cv), cv_vs_B0=boot(cv, allrows['B0']),
               final_setting_all35=final, final_vs_B0=boot(allrows[final], allrows['B0']), v106_vs_B0=boot(allrows['v106'], allrows['B0']))
    c = res['cv_vs_B0']; res['pass'] = c['swap_ci'][1] < 0 and c['acc_diff'] >= 0; res['noninferior_0.02'] = c['acc_ci'][0] > -0.02
    (F9/'score.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    for ds in by_ds:
        for n, s in res['per_setting'][ds].items(): print(ds, n, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()})
    for n, s in res['pooled'].items(): print('pooled', n, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()})
    print('CV picks', res['cv_pick_counts'], 'CV', res['cv'], 'vsB0', res['cv_vs_B0'], 'PASS', res['pass'], 'final', final)


def harmony(setting):
    """Repeat-check data (Harmony4D HGR, used before in v101/v106): the ONE setting fixed on the 35 dev groups vs B0, once."""
    sys.stdout.reconfigure(encoding='utf-8')
    global SET
    SET = [setting]
    out = rows_for('harmony', M.load('harmony'))
    res = dict(setting=setting, stats={n: stat(r) for n, r in out.items()}, vs_B0=boot(out[setting], out['B0']), v106_vs_B0=boot(out['v106'], out['B0']))
    c = res['vs_B0']; res['criterion'] = c['swap_ci'][1] < 0 and c['acc_diff'] >= 0; res['noninferior_0.02'] = c['acc_ci'][0] > -0.02
    (F9/'score_harmony.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(res, ensure_ascii=False))


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[1] == 'harmony': harmony(sys.argv[2])
    else: main()
