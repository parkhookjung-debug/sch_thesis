"""v116 scoring (.venv; plan docs/followup13_plan_v116.md). Baseline v111 P1_T1 (box only), A/B/C = P1_T1n1/n3/n5 (new),
reference row v113 P1_T1c (round mode), B0. Same 1,223 joints. Output followup13_v116/score.json"""
import collections
import json
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'followup9_v111')); sys.path.insert(0, str(HERE.parent/'followup9_v111d')); sys.path.insert(0, str(HERE.parent))
import eval_v101_method as M
import score as S
import diag as Dg

F9 = M.D/'followup9_v111'; F10 = M.D/'followup10_v113'; F13 = M.D/'followup13_v116'
CONDS = {'A_1click': 'P1_T1n1', 'B_3clicks': 'P1_T1n3', 'C_5clicks': 'P1_T1n5', 'ref_v113_rounds': 'P1_T1c'}
TRK = {'P1_T1': F9/'track/T1', 'P1_T1c': F10/'track/T1c', 'P1_T1n1': F13/'track/T1n1', 'P1_T1n3': F13/'track/T1n3', 'P1_T1n5': F13/'track/T1n5'}


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    for name, src in (('P1_T1', F9/'pose/P1_T1'), ('P1_T1c', F10/'pose/P1_T1c')):
        for ds in ('dev', 'holdout'):
            dst = F13/'pose'/name/ds
            if not dst.exists(): shutil.copytree(src/ds, dst)
    S.F9 = F13; S.SET = ['P1_T1', 'P1_T1c', 'P1_T1n1', 'P1_T1n3', 'P1_T1n5']
    data = {ds: M.load(ds) for ds in ('dev', 'holdout')}
    by = {ds: S.rows_for(ds, data[ds]) for ds in data}
    rows = {n: by['dev'][n] + by['holdout'][n] for n in ['B0'] + S.SET}
    key = lambda r: (r['group'], r['frame'], r['athlete'], r['joint'])
    def pres(base, n):
        b = {key(r): r['outcome'] for r in rows[base]}; t = collections.Counter((b[key(r)], r['outcome']) for r in rows[n]); c = sum(v for (a, _), v in t.items() if a == 'correct')
        return dict(rate=t[('correct', 'correct')] / c, newly_wrong=1 - t[('correct', 'correct')] / c, swap_to_correct=t[('opponent_swap', 'correct')])
    res = dict(stats={n: S.stat(r) for n, r in rows.items()}, cond={})
    for lab, n in CONDS.items():
        c = S.boot(rows[n], rows['P1_T1'], N=1000, seed=116)
        res['cond'][lab] = dict(setting=n, vs_baseline=c, vs_B0=S.boot(rows[n], rows['B0'], N=1000, seed=116),
                                pass_=c['swap_ci'][1] < 0 and c['acc_ci'][0] > -0.02, pres_vs_B0=pres('B0', n), pres_vs_baseline=pres('P1_T1', n))
    # start quality at k*, first identity error after a good start, clicks / failures
    sq = collections.defaultdict(collections.Counter); fe = collections.defaultdict(list); clicks = collections.defaultdict(list); fails = collections.Counter()
    for ds in ('dev', 'holdout'):
        ann = data[ds][0]
        for pf in sorted((F10/'prompts'/ds).glob('*.json')):
            d = json.loads(pf.read_text(encoding='utf-8')); g = d['group']; s = d['kstar']
            fr = {f['source_frame_index']: f for f in ann[g]['frames'] if f['review_status'] == 'complete'}
            cap = cv2.VideoCapture(d['source']['path']); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0; cap.release()
            img = cv2.imdecode(np.fromfile(Dg.PACK[ds]/g/'frames'/f'{s:05d}.png', np.uint8), cv2.IMREAD_COLOR)
            for n, root in TRK.items():
                def mask_at(k, im):
                    p = root/ds/g/f'kf_{k:05d}.png'; l = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) if p.exists() else None
                    if l is not None and l.shape != im.shape[:2]: l = cv2.resize(l, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
                    return l
                lab = mask_at(s, img); cls = {}
                for a, o in (('A', 'B'), ('B', 'A')):
                    m = None if lab is None else ((lab & (1 if a == 'A' else 2)) > 0).astype(np.uint8)
                    cls[a] = Dg.classify(m, Dg.pts(fr[s], a), Dg.pts(fr[s], o))[0]
                q = '양호' if all(v == '양호' for v in cls.values()) else min(cls.values(), key=Dg.ORDER.index); sq[n][q] += 1
                if q == '양호':
                    ev = None
                    for k in sorted([k for k in d['scored_keyframes'] if k in fr], key=lambda k: abs(k - s)):
                        im = cv2.imdecode(np.fromfile(Dg.PACK[ds]/g/'frames'/f'{k:05d}.png', np.uint8), cv2.IMREAD_COLOR); lk = mask_at(k, im)
                        for a, o in (('A', 'B'), ('B', 'A')):
                            mm = None if lk is None else ((lk & (1 if a == 'A' else 2)) > 0).astype(np.uint8)
                            c2 = Dg.classify(mm, Dg.pts(fr[k], a), Dg.pts(fr[k], o))[0]
                            if c2 in ('상대 선택', '두 사람 혼합') and ev is None: ev = dict(kind='사람 통째 교환' if c2 == '상대 선택' else '하지 일부 혼입', sec=abs(k - s) / fps)
                        if ev: break
                    fe[n].append(dict(group=g, event=ev))
                if n.startswith('P1_T1n'):
                    tj = json.loads((root/ds/g/'track.json').read_text(encoding='utf-8')); kk = int(n[-1])
                    for a, c_ in tj['correction'].items(): clicks[n].append(c_['n_clicks'][str(kk)] if str(kk) in c_['n_clicks'] else c_['n_clicks'][kk]); fails[n] += bool(c_['failed'][str(kk)] if str(kk) in c_['failed'] else c_['failed'][kk])
    res['start_quality'] = {n: dict(c) for n, c in sq.items()}
    res['first_error'] = {n: dict(good=len(v), no_error=sum(x['event'] is None for x in v), kinds=dict(collections.Counter(x['event']['kind'] for x in v if x['event'])),
                                  median_sec=float(np.median([x['event']['sec'] for x in v if x['event']])) if any(x['event'] for x in v) else None) for n, v in fe.items()}
    res['clicks'] = {n: dict(total=sum(v), mean=float(np.mean(v)), failed_starts=fails[n], athletes=len(v)) for n, v in clicks.items()}
    # decision table (plan): first match
    passed = [lab for lab, c in res['cond'].items() if c['pass_'] and lab != 'ref_v113_rounds']
    best = min(passed, key=lambda l: int(l[2])) if passed else None
    def ek(n): x = res['first_error'].get(n, {}).get('kinds', {}); return x.get('사람 통째 교환', 0), x.get('하지 일부 혼입', 0)
    ref = CONDS[best] if best else 'P1_T1n5'; sw, part = ek(ref)
    decid = sum(v for k, v in res['start_quality'][ref].items() if k != '미확정'); badfrac = 1 - res['start_quality'][ref].get('양호', 0) / decid if decid else None
    if best and sw <= part: verdict = f'최소 클릭 수({best})를 고정해 새 경기에서 검증'
    elif sw > part: verdict = '고정 신원 참조·기억 갱신 제한'
    elif part > 0: verdict = '관절별 소유권 학습'
    elif badfrac is not None and badfrac >= 0.3: verdict = '분할·프롬프트 방식 보완'
    else: verdict = '해당 없음(추가 판단 필요)'
    res['verdict'] = dict(min_passing=best, ref_setting=ref, person_swaps=sw, partial_mix=part, bad_start_frac=badfrac, next=verdict)
    (F13/'score.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=lambda o: o.item()), encoding='utf-8')
    for n, s_ in res['stats'].items(): print(n, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s_.items()})
    for lab, c in res['cond'].items(): print(lab, 'pass', c['pass_'], {k: [round(x, 3) for x in v] if isinstance(v, list) else round(v, 3) for k, v in c['vs_baseline'].items()}, 'pres', round(c['pres_vs_B0']['rate'], 3))
    for k in ('start_quality', 'first_error', 'clicks', 'verdict'): print(k, res[k])


if __name__ == '__main__':
    main()
