"""v95: combine the confidence score (catches position errors) with the video warning (catches opponent joints) into one
exclusion rule. Same joints as v94 (RTMW, YouTube 25 groups, annotated keyframes after the first; 1,049 joints).
Tracking variants: 'once' (A/B picked once per group, main) and 'reinit' (re-picked at the previous keyframe, v93).
Rules (suspicion; remove the top x% of joints):
  score      : low confidence (score percentile)
  warn       : video warning trained for opponent joints (temporal features, v93/v94)
  max_rank   : max of the two percentile ranks
  mean_rank  : mean of the two percentile ranks
  lr_wrong   : logistic regression on [score_pct + temporal features] trained for 'wrong' (opponent or position error)
All learned parts are leave-one-group-out. Metrics at x = 10/20/30%: remaining accuracy, opponent rate, position-error
rate; paired group bootstrap (1,000) of accuracy and opponent-rate differences vs 'score' at 20%; 2D knee angles
(median error and share using an opponent joint) when angles touching top-x% suspicious joints are withheld.
Development result (no new labels; 91 unlabelled frames unused).
Output: data/derived/two_athlete/eval_v95_combo/results.json"""
import collections
import json
from pathlib import Path
import random
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_v77 as ev
import eval_v79 as e9
import eval_v92_warn as W
import eval_v93_vidwarn as V
import eval_v94_longtrack as LT

OUT = W.D/'eval_v95_combo'
BUDGETS = (10, 20, 30)


def cdf_of(ref):
    s = np.sort(np.asarray(ref, float))
    return lambda v: np.searchsorted(s, np.asarray(v, float), side='right') / len(s)


def logo_models(X, y, gid):
    return {g: W.fit_lr(X[gid != g], y[gid != g]) for g in sorted(set(gid))}


def oof_from(models, X, gid):
    out = np.zeros(len(X))
    for g, m in models.items(): out[gid == g] = W.pred_lr(m, X[gid == g])
    return out


def removal(susp, outc, x):
    o = np.argsort(-susp, kind='mergesort'); rem = outc[o][int(round(len(o) * x / 100)):]
    return dict(accuracy=float((rem == 'correct').mean()), opponent=float((rem == 'opponent_swap').mean()), position=float((rem == 'position_drift').mean()))


def run_variant(rs, ctx, ann, preds, pct):
    y = np.array([r['y'] for r in rs]); yw = np.array([int(r['outcome'] != 'correct') for r in rs]); outc = np.array([r['outcome'] for r in rs])
    gid = np.array([r['group'] for r in rs])
    Xt = W.matrix(rs, V.TFEATS); Xc = W.matrix(rs, ['score_pct'] + V.TFEATS)
    m_warn = logo_models(Xt, y, gid); m_wrong = logo_models(Xc, yw, gid)
    warn = oof_from(m_warn, Xt, gid); lrw = oof_from(m_wrong, Xc, gid); score = np.array([-r['feats']['score_pct'] for r in rs])
    c_w, c_s = cdf_of(warn), cdf_of(score)
    rules = dict(score=score, warn=warn, max_rank=np.maximum(c_w(warn), c_s(score)), mean_rank=(c_w(warn) + c_s(score)) / 2, lr_wrong=lrw)
    res = dict(n=len(rs), auroc_wrong={k: W.auroc(v, yw) for k, v in rules.items()}, auroc_opponent={k: W.auroc(v, y) for k, v in rules.items()},
               removal={k: {x: removal(v, outc, x) for x in BUDGETS} for k, v in rules.items()})
    # paired group bootstrap at 20% vs score
    by = collections.defaultdict(list)
    for i, g in enumerate(gid): by[g].append(i)
    gs = sorted(by); rng = random.Random(95); diffs = {k: dict(acc=[], opp=[]) for k in rules if k != 'score'}
    for _ in range(1000):
        idx = np.array([i for g in (rng.choice(gs) for _ in gs) for i in by[g]])
        base = removal(rules['score'][idx], outc[idx], 20)
        for k in diffs:
            r2 = removal(rules[k][idx], outc[idx], 20); diffs[k]['acc'].append(r2['accuracy'] - base['accuracy']); diffs[k]['opp'].append(r2['opponent'] - base['opponent'])
    ci = lambda v: [float(np.quantile(v, .025)), float(np.quantile(v, .975))]
    res['diff_vs_score_at20'] = {k: dict(accuracy=ci(v['acc']), opponent=ci(v['opp'])) for k, v in diffs.items()}
    # knee angles
    thr = {k: {x: np.quantile(v, 1 - x / 100) for x in BUDGETS} for k, v in rules.items()}
    ang = []
    with e9.with_hips():
        for (g, i), c in ctx.items():
            fr = next(f for f in ann[g]['frames'] if f['source_frame_index'] == i); P = preds[('rtmo_rtmw', g, i)]
            A = {a['athlete_id']: a for a in fr['athletes']}
            boxes = {x: (a['body_box'] if a['identity_visibility'] == 'identifiable' else None) for x, a in A.items()}
            link = ev.match_athletes(boxes, P)
            for aid in 'AB':
                if boxes[aid] is None or link.get(aid) is None: continue
                other = 'B' if aid == 'A' else 'A'; k = link[aid]; s = ev.diag(P[k]['box_xyxy']); sg = ev.diag(boxes[aid])
                opp_gt = [p['xy'] for p in A[other]['keypoints'].values() if p['xy'] is not None] if boxes[other] else []
                for names in W.SIDE.values():
                    gt = [A[aid]['keypoints'][n] for n in names]
                    if any(p['xy'] is None or p['occlusion'] not in ('L0', 'L1', 'L2') for p in gt): continue
                    pp = [P[k]['lower'].get(n) for n in names]
                    if not all(W.ok(p) for p in pp): continue
                    ga, pa = e9.angle(*[p['xy'] for p in gt]), e9.angle(*[p['xy'] for p in pp])
                    if ga is None or pa is None: continue
                    opp_src = any(ev.dist(q['xy'], gp['xy']) / sg > 0.05 and any(ev.dist(q['xy'], o) / sg <= 0.05 for o in opp_gt) for q, gp in zip(pp, gt))
                    tf = [V.tfeat(c, aid, k, n, P[k]['lower'][n]['xy'], s) for n in names]
                    sp = [pct[('rtmo_rtmw', p['score'])] for p in pp]
                    xt = np.array([[fd[f] for f in V.TFEATS] for fd in tf]); xc = np.array([[sp[j]] + [tf[j][f] for f in V.TFEATS] for j in range(3)])
                    w = W.pred_lr(m_warn[g], xt); lw = W.pred_lr(m_wrong[g], xc); sc = -np.array(sp)
                    js = dict(score=sc, warn=w, max_rank=np.maximum(c_w(w), c_s(sc)), mean_rank=(c_w(w) + c_s(sc)) / 2, lr_wrong=lw)
                    ang.append(dict(err=abs(ga - pa), opp=opp_src, **{f'{k2}': float(np.max(v2)) for k2, v2 in js.items()}))
    def summ(sub): return dict(n=len(sub), median=float(np.median([a['err'] for a in sub])) if sub else None, opponent_share=float(np.mean([a['opp'] for a in sub])) if sub else None)
    res['knee'] = dict(all=summ(ang), **{f'{k}@{x}': summ([a for a in ang if a[k] < thr[k][x]]) for k in rules for x in BUDGETS})
    return res


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    meta, ann, preds = W.load()
    with e9.with_hips():
        recs, featcache, pct = W.records(meta, ann, preds)
        ctx_once = LT.contexts_once(ann, preds); ctx_re = V.contexts(ann, preds)
    base = [dict(r, y=int(r['outcome'] == 'opponent_swap')) for r in recs if r['model'] == 'rtmo_rtmw']
    keys = sorted(set(ctx_once) & set(ctx_re)); ctx_once = {k: ctx_once[k] for k in keys}; ctx_re = {k: ctx_re[k] for k in keys}
    out = dict(once=run_variant(LT.evaluate(base, ctx_once, preds, featcache, pct, ann), ctx_once, ann, preds, pct),
               reinit=run_variant(LT.evaluate(base, ctx_re, preds, featcache, pct, ann), ctx_re, ann, preds, pct))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'results.json').write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
    for v, r in out.items():
        print(f'== {v} (n={r["n"]})'); print('AUROC wrong', {k: round(x, 3) for k, x in r['auroc_wrong'].items()}); print('AUROC opp', {k: round(x, 3) for k, x in r['auroc_opponent'].items()})
        for k, d in r['removal'].items(): print(k, {x: (round(z['accuracy'], 3), round(z['opponent'], 3), round(z['position'], 3)) for x, z in d.items()})
        print('diff@20', {k: {m: [round(a, 3) for a in c] for m, c in d.items()} for k, d in r['diff_vs_score_at20'].items()})
        print('knee', {k: (d['n'], round(d['median'], 1), round(d['opponent_share'], 3)) for k, d in r['knee'].items()})


if __name__ == '__main__':
    main()
