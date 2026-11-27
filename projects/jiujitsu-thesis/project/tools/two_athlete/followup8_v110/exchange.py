"""v110b (plan docs/followup8_plan_v110b.md, fixed before scoring): keep / exchange / SAM-substitute rule. .venv, CPU, stored predictions.
Output: data/derived/two_athlete/followup8_v110/results_v110b.json"""
import copy
import json
import math
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent/'models_v108'))
import eval_v77 as ev
import eval_v78 as e8
import eval_v79 as e9
import score as S8

D = HERE.parent.parent.parent/'data/derived/two_athlete'
B = D/'eval_v98_merged/v99_38g'
OUT = D/'followup8_v110'
PART = {11: 'hip', 12: 'hip', 13: 'knee', 14: 'knee', 15: 'ankle', 16: 'ankle'}
NAME = {11: 'left_hip', 12: 'right_hip', 13: 'left_knee', 14: 'right_knee', 15: 'left_ankle', 16: 'right_ankle'}


def apply(rt, sam, tau, cnt):
    doc = copy.deepcopy(rt); sf = {f['source_frame_index']: f for f in sam['frames']}
    for f, f0 in zip(doc['frames'], rt['frames']):
        if f['source_frame_index'] not in sf: cnt['frame_without_sam'] = cnt.get('frame_without_sam', 0) + 1; continue   # not a complete (scored) frame
        S = sf[f['source_frame_index']]['people']; R = f0['people']
        assert len(S) == len(R) and all(ev.iou(a['box_xyxy'], b['box_xyxy']) > 0.999 for a, b in zip(R, S)), 'box mismatch'
        for k, p in enumerate(f['people']):
            lim = tau * ev.diag(R[k]['box_xyxy'])
            for j, part in PART.items():
                s = S[k]['xy'][j]
                if math.dist(R[k]['xy'][j], s) <= lim: cnt['keep'] += 1; continue
                cand = [(math.dist(R[m]['xy'][jj], s), m, jj) for m in range(len(R)) if m != k for jj, pp in PART.items() if pp == part]
                cand = [c for c in cand if c[0] <= lim]
                if cand:
                    _, m, jj = min(cand); p['xy'][j] = list(R[m]['xy'][jj]); p['scores'][j] = float(R[m]['scores'][jj]); cnt['exchange'] += 1
                else:
                    p['xy'][j] = list(s); cnt['sam'] += 1
                p['lower'][NAME[j]] = dict(xy=list(p['xy'][j]), score=float(p['scores'][j]))
    return doc


def main():
    sys.stdout.reconfigure(encoding='utf-8'); ev.SCORE_MIN = 0.3
    meta = {g: v for g, v in json.loads((B/'group_meta.json').read_text(encoding='utf-8'))['groups'].items() if v['decision'] == 'include'}
    ann = {g: r for g, r in e8.load_slot(B/'annotations', 1).items() if g in meta}
    assert not any(g in {f'G{i}' for i in range(81, 200)} for g in ann)
    rd = lambda p: json.loads(p.read_text(encoding='utf-8'))
    conds = {'det': ('rtmo_rtmw', 'sam3d_det'), 'gt': ('rtmw_gtbox', 'sam3d_gt')}
    res = {}; rowsets = {}
    for c, (rn, sn) in conds.items():
        rt = {g: rd(B/'inference'/rn/f'{g}.json') for g in ann}; sam = {g: rd(D/'models_v109/inference'/sn/f'{g}.json') for g in ann}
        rowsets[f'{c}|base'] = e9.evaluate(ann, rt, meta, 0.05)
        for tau in (0.05, 0.10, 0.15):
            cnt = {'keep': 0, 'exchange': 0, 'sam': 0}
            preds = {g: apply(rt[g], sam[g], tau, cnt) for g in ann}
            rowsets[f'{c}|tau={tau}'] = e9.evaluate(ann, preds, meta, 0.05); res[f'{c}|tau={tau}'] = dict(counts=cnt)
        if c == 'det': rowsets['det|oracle_assignment'] = e9.evaluate(ann, rt, meta, 0.05, mode='oracle_assignment')
    for k, rows in rowsets.items(): res.setdefault(k, {})['summary'] = S8.summ(rows)
    PG = {k: S8.per_group(v) for k, v in rowsets.items()}
    gs = sorted(ann); rng = random.Random(1100); N = 1000
    tests = [k for k in rowsets if 'tau=' in k]; draws = {(k, i): [] for k in tests for i in (0, 2)}
    f = lambda m, smp, i: sum(PG[m][g][i] for g in smp) / sum(PG[m][g][1] for g in smp)
    for _ in range(N):
        smp = [rng.choice(gs) for _ in gs]
        for k in tests:
            b = k.split('|')[0] + '|base'
            for i in (0, 2): draws[(k, i)].append(f(k, smp, i) - f(b, smp, i))
    for k in tests:
        b = k.split('|')[0] + '|base'
        for i, lab in ((0, 'acc_diff'), (2, 'swap_diff')):
            v = sorted(draws[(k, i)]); res[k][lab] = dict(diff=f(k, gs, i) - f(b, gs, i), lo=v[int(.025 * N)], hi=v[int(.975 * N) - 1])
    ok = {c: [k for k in tests if k.startswith(c) and res[k]['swap_diff']['hi'] < 0 and res[k]['acc_diff']['diff'] >= 0] for c in ('det', 'gt')}
    res['pass'] = ok
    res['stage3_candidate'] = min(ok['det'], key=lambda k: res[k]['swap_diff']['diff']) if ok['det'] else None
    (OUT/'results_v110b.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    for k in rowsets:
        s = res[k]['summary']; extra = {kk: vv for kk, vv in res[k].items() if kk != 'summary'}
        print(k, f"acc={s['accuracy']:.3f} swap={s['swap']:.3f}({s['n_swap']}) drift={s['drift']:.3f} miss={s['missing']:.3f} L1/L2 swap={s['occ']['L1']['swap']:.3f}/{s['occ']['L2']['swap']:.3f}", extra)
    print('PASS', ok, 'CANDIDATE', res['stage3_candidate'])


if __name__ == '__main__':
    main()
