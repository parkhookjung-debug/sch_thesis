"""v110 stage 1 (dev exploration; plan docs/followup8_plan_v110.md, fixed before scoring). .venv, CPU, stored predictions only.
RTMW joints whose own SAM 3D Body joint is far (> tau*diag) AND some other box's SAM 3D Body joint of the same part is closer
are flagged; action = replace (use SAM 3D Body xy) or drop (score 0). Output: data/derived/two_athlete/followup8_v110/results.json"""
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


def fuse(rt, sam, tau, action):
    doc = copy.deepcopy(rt); sf = {f['source_frame_index']: f for f in sam['frames']}; n = 0
    names = {11: 'left_hip', 12: 'right_hip', 13: 'left_knee', 14: 'right_knee', 15: 'left_ankle', 16: 'right_ankle'}
    for f in doc['frames']:
        S = sf[f['source_frame_index']]['people']
        assert [p['box_xyxy'] for p in f['people']] == [p['box_xyxy'] for p in S]
        for k, p in enumerate(f['people']):
            diag = ev.diag(p['box_xyxy'])
            for j, part in PART.items():
                r = p['xy'][j]; s = S[k]['xy'][j]; d_own = math.dist(r, s)
                others = [math.dist(r, S[m]['xy'][jj]) for m in range(len(S)) if m != k for jj, pp in PART.items() if pp == part]
                if d_own > tau * diag and others and min(others) < d_own:
                    n += 1
                    if action == 'replace': p['xy'][j] = list(s)
                    else: p['scores'][j] = 0.0
                    if names[j] in p['lower']: p['lower'][names[j]] = dict(xy=list(p['xy'][j]), score=float(p['scores'][j]))
    return doc, n


def main():
    sys.stdout.reconfigure(encoding='utf-8'); ev.SCORE_MIN = 0.3
    meta = {g: v for g, v in json.loads((B/'group_meta.json').read_text(encoding='utf-8'))['groups'].items() if v['decision'] == 'include'}
    ann = {g: r for g, r in e8.load_slot(B/'annotations', 1).items() if g in meta}
    assert not any(g in {f'G{i}' for i in range(81, 200)} for g in ann)
    rd = lambda p: json.loads(p.read_text(encoding='utf-8'))
    rt = {g: rd(B/'inference/rtmo_rtmw'/f'{g}.json') for g in ann}
    sam = {g: rd(D/'models_v109/inference/sam3d_det'/f'{g}.json') for g in ann}
    base = e9.evaluate(ann, rt, meta, 0.05); res = {'rtmw': dict(summary=S8.summ(base))}
    variants = {}
    for action in ('replace', 'drop'):
        for tau in (0.05, 0.10):
            preds, nflag = {}, 0
            for g in ann:
                preds[g], n = fuse(rt[g], sam[g], tau, action); nflag += n
            rows = e9.evaluate(ann, preds, meta, 0.05); assert len(rows) == len(base)
            changed = [(b['outcome'], r['outcome']) for b, r in zip(base, rows) if b['outcome'] != r['outcome']]
            key = f'{action}|tau={tau}'; variants[key] = rows
            res[key] = dict(summary=S8.summ(rows), flagged_joints_all_boxes=nflag,
                            transitions={f'{a}->{b}': sum(1 for x in changed if x == (a, b)) for a, b in sorted(set(changed))})
    PG = {k: S8.per_group(v) for k, v in [('rtmw', base)] + list(variants.items())}
    gs = sorted(ann); rng = random.Random(110); N = 2000; draws = {(k, i): [] for k in variants for i in (0, 2)}
    f = lambda m, smp, i: sum(PG[m][g][i] for g in smp) / sum(PG[m][g][1] for g in smp)
    for _ in range(N):
        smp = [rng.choice(gs) for _ in gs]
        for k in variants:
            for i in (0, 2): draws[(k, i)].append(f(k, smp, i) - f('rtmw', smp, i))
    for k in variants:
        for i, lab in ((0, 'acc_diff'), (2, 'swap_diff')):
            v = sorted(draws[(k, i)]); res[k][lab] = dict(diff=f(k, gs, i) - f('rtmw', gs, i), lo=v[int(.025 * N)], hi=v[int(.975 * N) - 1])
    cands = [k for k in variants if res[k]['swap_diff']['hi'] < 0 and res[k]['acc_diff']['lo'] >= -0.01]
    res['stage2_candidate'] = min(cands, key=lambda k: res[k]['swap_diff']['diff']) if cands else None
    (OUT/'results.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    for k, v in res.items():
        if k == 'stage2_candidate': print('STAGE2', v); continue
        s = v['summary']
        print(k, f"acc={s['accuracy']:.3f} swap={s['swap']:.3f}({s['n_swap']}) drift={s['drift']:.3f} miss={s['missing']:.3f} L2 swap={s['occ']['L2']['swap']:.3f}",
              {kk: vv for kk, vv in v.items() if kk not in ('summary',)})


if __name__ == '__main__':
    main()
