"""v113 scoring (.venv; plan docs/followup10_plan_v113.md): corrected start (P1_T1c) vs stored v111 start (P1_T1), same frames.
Also: B0, preservation, start-quality before/after (v111d rules), first identity error after a good start, click cost.
Output followup10_v113/score.json"""
import collections
import json
from pathlib import Path
import random
import shutil
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'followup9_v111')); sys.path.insert(0, str(HERE.parent/'followup9_v111d')); sys.path.insert(0, str(HERE.parent))
import eval_v101_method as M
import score as S
import diag as Dg

F9 = M.D/'followup9_v111'; F10 = M.D/'followup10_v113'


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    for ds in ('dev', 'holdout'):      # read-only copy of the stored v111 baseline pose so both load from the same tree
        dst = F10/'pose'/'P1_T1'/ds
        if not dst.exists(): shutil.copytree(F9/'pose'/'P1_T1'/ds, dst)
    S.F9 = F10; S.SET = ['P1_T1', 'P1_T1c']
    data = {ds: M.load(ds) for ds in ('dev', 'holdout')}
    by = {ds: S.rows_for(ds, data[ds]) for ds in data}
    rows = {n: by['dev'][n] + by['holdout'][n] for n in ('B0', 'P1_T1', 'P1_T1c')}
    st = {n: S.stat(r) for n, r in rows.items()}
    key = lambda r: (r['group'], r['frame'], r['athlete'], r['joint'])
    def pres(base, new):
        b = {key(r): r['outcome'] for r in rows[base]}; t = collections.Counter((b[key(r)], r['outcome']) for r in rows[new])
        c = sum(v for (a, _), v in t.items() if a == 'correct')
        return dict(rate=t[('correct', 'correct')] / c, b_correct=c, table={f'{a}->{x}': v for (a, x), v in sorted(t.items())})
    res = dict(stats=st, vs_T1=S.boot(rows['P1_T1c'], rows['P1_T1'], N=1000, seed=113), vs_B0=S.boot(rows['P1_T1c'], rows['B0'], N=1000, seed=113),
               T1_vs_B0=S.boot(rows['P1_T1'], rows['B0'], N=1000, seed=113),
               preservation=dict(T1c_vs_B0=pres('B0', 'P1_T1c'), T1c_vs_T1=pres('P1_T1', 'P1_T1c'), T1_vs_B0=pres('B0', 'P1_T1')))
    c = res['vs_T1']; res['criterion'] = dict(swap_ci_below_0=c['swap_ci'][1] < 0, noninferior_0_02=c['acc_ci'][0] > -0.02)
    res['pass'] = all(res['criterion'].values())
    # start quality before / after, click cost, first error after a good start (v111d rules)
    sq = []; fe = []; cost = []
    for ds in ('dev', 'holdout'):
        ann = data[ds][0]
        for pf in sorted((F10/'prompts'/ds).glob('*.json')):
            d = json.loads(pf.read_text(encoding='utf-8')); g = d['group']; s = d['kstar']
            fr = {f['source_frame_index']: f for f in ann[g]['frames'] if f['review_status'] == 'complete'}
            cap = cv2.VideoCapture(d['source']['path']); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0; cap.release()
            tj = json.loads((F10/'track/T1c'/ds/g/'track.json').read_text(encoding='utf-8'))
            cost.append(dict(group=g, **{a: dict(n_pos=v['n_pos'], n_neg=v['n_neg'], rounds=len([x for x in v['rounds'] if 'round' in x])) for a, v in tj['correction'].items()}))
            img = cv2.imdecode(np.fromfile(Dg.PACK[ds]/g/'frames'/f'{s:05d}.png', np.uint8), cv2.IMREAD_COLOR)
            for T, root in (('T1', F9/'track/T1'), ('T1c', F10/'track/T1c')):
                p = root/ds/g/f'kf_{s:05d}.png'
                lab = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) if p.exists() else None
                if lab is not None and lab.shape != img.shape[:2]: lab = cv2.resize(lab, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
                cls = {}
                for a, o in (('A', 'B'), ('B', 'A')):
                    m = None if lab is None else ((lab & (1 if a == 'A' else 2)) > 0).astype(np.uint8)
                    cls[a] = Dg.classify(m, Dg.pts(fr[s], a), Dg.pts(fr[s], o))[0]
                gq = '양호' if all(cls[a] == '양호' for a in 'AB') else min(cls.values(), key=Dg.ORDER.index)
                sq.append(dict(group=g, T=T, A=cls['A'], B=cls['B'], quality=gq))
                if T == 'T1c' and gq == '양호':
                    keys = sorted([k for k in d['scored_keyframes'] if k in fr], key=lambda k: abs(k - s)); ev = None
                    for k in keys:
                        im = cv2.imdecode(np.fromfile(Dg.PACK[ds]/g/'frames'/f'{k:05d}.png', np.uint8), cv2.IMREAD_COLOR)
                        q = root/ds/g/f'kf_{k:05d}.png'; lk = cv2.imread(str(q), cv2.IMREAD_GRAYSCALE) if q.exists() else None
                        if lk is not None and lk.shape != im.shape[:2]: lk = cv2.resize(lk, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
                        for a, o in (('A', 'B'), ('B', 'A')):
                            mm = None if lk is None else ((lk & (1 if a == 'A' else 2)) > 0).astype(np.uint8)
                            c2 = Dg.classify(mm, Dg.pts(fr[k], a), Dg.pts(fr[k], o))[0]
                            if c2 in ('상대 선택', '두 사람 혼합') and ev is None:
                                ev = dict(kind='사람 통째 교환' if c2 == '상대 선택' else '하지 일부 혼입', frame=k, sec=abs(k - s) / fps)
                        if ev: break
                    fe.append(dict(group=g, event=ev))
    res['start_quality'] = {T: dict(collections.Counter(x['quality'] for x in sq if x['T'] == T)) for T in ('T1', 'T1c')}
    res['start_quality_rows'] = sq; res['first_error_T1c'] = fe; res['click_cost'] = cost
    clicks = [v['n_pos'] + v['n_neg'] for c_ in cost for a, v in c_.items() if a != 'group']
    res['click_summary'] = dict(athletes=len(clicks), athletes_with_clicks=sum(x > 0 for x in clicks), total=sum(clicks), median_if_any=float(np.median([x for x in clicks if x])) if any(clicks) else 0)
    (F10/'score.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=lambda o: o.item()), encoding='utf-8')
    for k in ('stats', 'vs_T1', 'vs_B0', 'T1_vs_B0', 'criterion', 'pass', 'start_quality', 'click_summary'): print(k, res[k])
    print('preservation', {k: round(v['rate'], 3) for k, v in res['preservation'].items()})
    print('first error after good start', len(fe), sum(x['event'] is None for x in fe), collections.Counter(x['event']['kind'] for x in fe if x['event']))


if __name__ == '__main__':
    main()
