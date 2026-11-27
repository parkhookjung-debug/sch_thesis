"""v111d start-quality diagnosis (.venv, CPU; rules docs/followup9_diagnosis_plan_v111d.md fixed first). Reads stored v111 outputs only.
Output: data/derived/two_athlete/followup9_v111d/{diag.json, fig_start_masks.png}"""
import collections
import json
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'followup9_v111')); sys.path.insert(0, str(HERE.parent))
import eval_v101_method as M
import score as S

F9 = S.F9; OUT = M.D/'followup9_v111d'
PACK = {'dev': M.D/'eval_keyframes_v79/packets', 'holdout': M.D/'holdout_v96/packets'}
LOW = ('left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_ankle', 'right_ankle')
ORDER = ['상대 선택', '두 사람 혼합', '자기 일부 누락', '미확정', '양호']
KER = np.ones((11, 11), np.uint8)   # 5-px dilation


def pts(f, aid):
    a = next(x for x in f['athletes'] if x['athlete_id'] == aid)
    return [a['keypoints'][n]['xy'] for n in LOW if a['keypoints'].get(n, {}).get('occlusion') == 'L0' and a['keypoints'][n].get('xy')]


def classify(mask, own, opp):
    if mask is None or len(own) < 2: return '미확정', None
    m = cv2.dilate(mask, KER)
    inside = lambda p: 0 <= int(round(p[1])) < m.shape[0] and 0 <= int(round(p[0])) < m.shape[1] and m[int(round(p[1])), int(round(p[0]))] > 0
    oi = sum(inside(p) for p in own); pi = sum(inside(p) for p in opp)
    of = oi / len(own); pf = pi / len(opp) if opp else 0.0
    c = '상대 선택' if pf >= 0.5 and of < 0.5 else '두 사람 혼합' if pi >= 1 and of >= 0.5 else '자기 일부 누락' if of < 2 / 3 else '양호'
    return c, dict(own_in=oi, n_own=len(own), opp_in=pi, n_opp=len(opp))


def load_mask(ds, T, g, k, shape):
    p = F9/'track'/T/ds/g/f'kf_{k:05d}.png'
    if not p.exists(): return None
    lab = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if lab.shape != shape: lab = cv2.resize(lab, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return lab


def main():
    sys.stdout.reconfigure(encoding='utf-8'); OUT.mkdir(parents=True, exist_ok=True)
    res = dict(starts=[], first_error=[]); fps = {}
    data = {ds: M.load(ds) for ds in ('dev', 'holdout')}
    by = {ds: S.rows_for(ds, data[ds]) for ds in data}
    rows = {n: by['dev'][n] + by['holdout'][n] for n in by['dev']}
    gacc = {n: collections.defaultdict(lambda: [0, 0, 0]) for n in rows}
    for n, rs in rows.items():
        for r in rs: v = gacc[n][r['group']]; v[0] += r['outcome'] == 'correct'; v[1] += r['outcome'] == 'opponent_swap'; v[2] += 1
    for ds in ('dev', 'holdout'):
        ann = data[ds][0]
        for pf in sorted((F9/'prompts'/ds).glob('*.json')):
            d = json.loads(pf.read_text(encoding='utf-8')); g = d['group']
            if g in {f'G{i}' for i in range(81, 200)}: raise SystemExit('G81+ must not be read')
            cap = cv2.VideoCapture(d['source']['path']); fps[g] = cap.get(cv2.CAP_PROP_FPS) or 30.0; cap.release()
            fr = {f['source_frame_index']: f for f in ann[g]['frames'] if f['review_status'] == 'complete'}
            for T in ('T1', 'T2', 'T3'):
                s = d['k0'] if T == 'T3' else d['kstar']
                img = cv2.imdecode(np.fromfile(PACK[ds]/g/'frames'/f'{s:05d}.png', np.uint8), cv2.IMREAD_COLOR)
                lab = load_mask(ds, T, g, s, img.shape[:2]); cls = {}
                for a, o in (('A', 'B'), ('B', 'A')):
                    m = None if lab is None else ((lab & (1 if a == 'A' else 2)) > 0).astype(np.uint8)
                    c, cnt = classify(m, pts(fr[s], a), pts(fr[s], o)); cls[a] = c
                    res['starts'].append(dict(ds=ds, group=g, T=T, athlete=a, start=s, cls=c, counts=cnt))
                gq = '양호' if all(cls[a] == '양호' for a in 'AB') else min((cls[a] for a in 'AB'), key=ORDER.index)
                for P in ('P1', 'P2'):
                    v = gacc[f'{P}_{T}'][g]; b = gacc['B0'][g]
                    res.setdefault('group_quality', []).append(dict(group=g, ds=ds, setting=f'{P}_{T}', quality=gq, acc=v[0] / v[2] if v[2] else None,
                                                                   swap=v[1] / v[2] if v[2] else None, acc_B0=b[0] / b[2] if b[2] else None, n=v[2]))
                if gq == '양호':   # first identity error after a good start
                    keys = sorted([k for k in d['scored_keyframes'] if k in fr], key=lambda k: abs(k - s)); ev = None
                    for k in keys:
                        im = cv2.imdecode(np.fromfile(PACK[ds]/g/'frames'/f'{k:05d}.png', np.uint8), cv2.IMREAD_COLOR)
                        lk = load_mask(ds, T, g, k, im.shape[:2])
                        for a, o in (('A', 'B'), ('B', 'A')):
                            m = None if lk is None else ((lk & (1 if a == 'A' else 2)) > 0).astype(np.uint8)
                            c, _ = classify(m, pts(fr[k], a), pts(fr[k], o))
                            if c in ('상대 선택', '두 사람 혼합') and ev is None:
                                ev = dict(kind='사람 통째 교환' if c == '상대 선택' else '하지 일부 혼입', frame=k, athlete=a, sec=abs(k - s) / fps[g])
                        if ev: break
                    res['first_error'].append(dict(group=g, ds=ds, T=T, start=s, n_keys=len(keys), event=ev,
                                                   span_sec=max(abs(k - s) for k in keys) / fps[g] if keys else 0))
    # transitions B0 -> settings, preservation of B0-correct joints
    key = lambda r: (r['group'], r['frame'], r['athlete'], r['joint'])
    b0 = {key(r): r['outcome'] for r in rows['B0']}; res['transitions'] = {}
    for n in ('P1_T1', 'P1_T3', 'P2_T3'):
        t = collections.Counter((b0[key(r)], r['outcome']) for r in rows[n])
        corr = sum(v for (a, _), v in t.items() if a == 'correct')
        res['transitions'][n] = dict(table={f'{a}->{b}': v for (a, b), v in sorted(t.items())}, b0_correct=corr,
                                     preserved=t[('correct', 'correct')], preservation_rate=t[('correct', 'correct')] / corr)
    # distance from k* (same frames for all methods): keyframes and seconds
    pr = {}
    for ds in ('dev', 'holdout'):
        for p in (F9/'prompts'/ds).glob('*.json'):
            q = json.loads(p.read_text(encoding='utf-8')); pr[q['group']] = q
    def bins(r):
        q = pr[r['group']]; kk = abs(q['keyframes'].index(r['frame']) - q['keyframes'].index(q['kstar'])); sec = abs(r['frame'] - q['kstar']) / fps[r['group']]
        return ('1' if kk == 1 else '2' if kk == 2 else '3+'), ('<=7s' if sec <= 7 else '7-14s' if sec <= 14 else '>14s')
    res['dist_kstar'] = {}
    for n in ('B0', 'v106', 'P1_T1', 'P1_T2', 'P2_T1', 'P2_T2'):
        o = {}
        for i, labels in ((0, ('1', '2', '3+')), (1, ('<=7s', '7-14s', '>14s'))):
            for lb in labels:
                s_ = [r for r in rows[n] if bins(r)[i] == lb]
                o[lb] = dict(n=len(s_), acc=sum(r['outcome'] == 'correct' for r in s_) / len(s_) if s_ else None,
                             swap=sum(r['outcome'] == 'opponent_swap' for r in s_) / len(s_) if s_ else None)
        res['dist_kstar'][n] = o
    res['fps'] = fps
    (OUT/'diag.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=lambda o: o.item()), encoding='utf-8')
    c = collections.Counter(x['cls'] for x in res['starts']); print('start classes', c)
    print('by T', {T: dict(collections.Counter(x['cls'] for x in res['starts'] if x['T'] == T)) for T in ('T1', 'T2', 'T3')})
    gq = collections.Counter((x['quality']) for x in res['group_quality'] if x['setting'].startswith('P1')); print('group quality (per T)', gq)
    for q in ORDER:
        v = [x for x in res['group_quality'] if x['quality'] == q]
        if v:
            tot = sum(x['n'] for x in v); print(q, 'n groupxsetting', len(v), 'acc', round(sum(x['acc'] * x['n'] for x in v) / tot, 3), 'swap', round(sum(x['swap'] * x['n'] for x in v) / tot, 3),
                                         'B0', round(sum(x['acc_B0'] * x['n'] for x in v) / tot, 3))
    fe = res['first_error']; print('good starts', len(fe), 'no error', sum(x['event'] is None for x in fe), collections.Counter(x['event']['kind'] for x in fe if x['event']),
                                   'median sec', float(np.median([x['event']['sec'] for x in fe if x['event']])) if any(x['event'] for x in fe) else None)
    for n, t in res['transitions'].items(): print(n, t)
    for n, o in res['dist_kstar'].items(): print(n, {k: (v['n'], round(v['acc'], 3), round(v['swap'], 3)) for k, v in o.items()})


if __name__ == '__main__':
    main()
