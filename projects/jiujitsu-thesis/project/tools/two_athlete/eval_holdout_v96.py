"""v96 hold-out scoring, exactly as fixed in docs/holdout_protocol_v96.md (written BEFORE any hold-out label existed).
- Warning model: logistic regression on the v93/v94 temporal features, trained ONCE on the development set
  (v88 merged labels, RTMW, YouTube 25 groups, long tracking = picked once at each group's first keyframe).
- Combined rule: mean of percentile ranks of (low confidence score) and (warning); percentile reference = development set.
- Exclusion thresholds for 20% / 30%: development-set quantiles of each rule.
- Hold-out: G71-G80 human labels in data/annotations/holdout_v96 (reviewer 1, complete frames), RTMW keyframe outputs and
  dense outputs in data/derived/two_athlete/holdout_v96; long tracking from each group's athlete-pick frame.
Refuses to score if no complete hold-out label exists. Output: holdout_v96/results/results.json + docs/holdout_results_v96.md"""
import collections
import json
from pathlib import Path
import random
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_v77 as ev
import eval_v78 as e8
import eval_v79 as e9
import eval_v92_warn as W
import eval_v93_vidwarn as V
import eval_v94_longtrack as LT
import track_link_v90 as T
import track_leg_v90 as L
import box_fix_v88 as BF

ROOT = HERE.parent.parent
HD = W.D/'holdout_v96'
LABELS = ROOT/'data/annotations/holdout_v96'
OUTD = HD/'results'
BUDGETS = (20, 30)


def dev_side():
    meta, ann, preds = W.load()
    with e9.with_hips():
        recs, featcache, pct = W.records(meta, ann, preds)
        ctx = LT.contexts_once(ann, preds)
    base = [dict(r, y=int(r['outcome'] == 'opponent_swap')) for r in recs if r['model'] == 'rtmo_rtmw']
    rs = LT.evaluate(base, ctx, preds, featcache, pct, ann)
    X = W.matrix(rs, V.TFEATS); y = np.array([r['y'] for r in rs])
    model = W.fit_lr(X, y)
    dev_scores = np.sort([p['lower'][n]['score'] for (m, g, i), P in preds.items() if m == 'rtmo_rtmw' for p in P for n in W.JTYPE if W.ok(p['lower'].get(n))])
    warn = W.pred_lr(model, X); score = np.array([-r['feats']['score_pct'] for r in rs])
    return dict(model=model, dev_scores=dev_scores, warn_ref=np.sort(warn), score_ref=np.sort(score), warn_dev=warn, score_dev=score, n=len(rs))


def cdf(ref, v): return np.searchsorted(ref, np.asarray(v, float), side='right') / len(ref)


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    hold = {g: r for g, r in e8.load_slot(LABELS, 1).items() if sum(f['review_status'] == 'complete' for f in r['frames']) >= 2}
    if not hold: raise SystemExit('No complete hold-out labels yet - nothing scored (by protocol).')
    dev = dev_side()
    meta = {g: dict(condition='holdout_live', activity='live') for g in hold}
    preds = {}
    for g in hold:
        for f in e9.add_hips(json.loads((HD/'inference/rtmo_rtmw'/f'{g}.json').read_text(encoding='utf-8')))['frames']: preds[('rtmo_rtmw', g, f['source_frame_index'])] = f['people']
    W_MODELS = W.MODELS
    W.MODELS = {'rtmo_rtmw': W_MODELS['rtmo_rtmw']}
    old_rtmw, old_dense = L.RTMW, T.DENSE
    L.RTMW, T.DENSE = HD/'dense_rtmw', HD/'dense'
    try:
        with e9.with_hips():
            recs, featcache, pct = W.records(meta, hold, preds)
            ctx = LT.contexts_once(hold, preds)
    finally:
        W.MODELS, L.RTMW, T.DENSE = W_MODELS, old_rtmw, old_dense
    # score percentile against the DEVELOPMENT distribution (protocol)
    for r in recs:
        s = preds[('rtmo_rtmw', r['group'], r['frame'])][r['instance']]['lower'][r['pred_joint']]['score']
        r['feats'] = dict(r['feats'], score_pct=float(cdf(dev['dev_scores'], s)))
    base = [dict(r, y=int(r['outcome'] == 'opponent_swap')) for r in recs]
    rs = LT.evaluate(base, ctx, preds, featcache, pct, hold)
    if not rs: raise SystemExit('No scorable hold-out joints.')
    y = np.array([r['y'] for r in rs]); outc = np.array([r['outcome'] for r in rs]); gid = np.array([r['group'] for r in rs])
    warn = W.pred_lr(dev['model'], W.matrix(rs, V.TFEATS)); score = np.array([-r['feats']['score_pct'] for r in rs])
    mean_rank = (cdf(dev['warn_ref'], warn) + cdf(dev['score_ref'], score)) / 2
    dev_mean = (cdf(dev['warn_ref'], dev['warn_dev']) + cdf(dev['score_ref'], dev['score_dev'])) / 2  # same joint paired (dev reference for thresholds)
    rules = dict(score=score, mean_rank=mean_rank)
    thr = {k: {x: float(np.quantile(ref, 1 - x / 100)) for x in BUDGETS} for k, ref in (('score', dev['score_ref']), ('mean_rank', np.sort(dev_mean)))}
    def keep(k, x): return rules[k] < thr[k][x]
    def stats(sel):
        o = outc[sel]; return dict(n=int(sel.sum()), accuracy=float((o == 'correct').mean()) if sel.sum() else None, opponent=float((o == 'opponent_swap').mean()) if sel.sum() else None)
    by = collections.defaultdict(list)
    for i, g in enumerate(gid): by[g].append(i)
    gs = sorted(by); rng = random.Random(96); boots = collections.defaultdict(list)
    for _ in range(1000):
        idx = np.array([i for g in (rng.choice(gs) for _ in gs) for i in by[g]])
        a1, a2 = W.auroc(warn[idx], y[idx]), W.auroc(score[idx], y[idx])
        if a1 is not None and a2 is not None: boots['auroc_diff'].append(a1 - a2)
        for x in BUDGETS:
            ks, km = keep('score', x)[idx], keep('mean_rank', x)[idx]
            if ks.sum() and km.sum():
                boots[f'opp_diff_{x}'].append((outc[idx][km] == 'opponent_swap').mean() - (outc[idx][ks] == 'opponent_swap').mean())
                boots[f'acc_diff_{x}'].append((outc[idx][km] == 'correct').mean() - (outc[idx][ks] == 'correct').mean())
    ci = lambda v: [float(np.quantile(v, .025)), float(np.quantile(v, .975))] if v else None
    res = dict(groups=len(gs), joints=len(rs), opponent_rate=float(y.mean()), dev_joints=dev['n'],
               auroc=dict(warn=W.auroc(warn, y), score=W.auroc(score, y)), auroc_diff_ci=ci(boots['auroc_diff']),
               all=stats(np.ones(len(rs), bool)),
               removal={f'{k}@{x}': stats(keep(k, x)) for k in rules for x in BUDGETS},
               diff_ci={k: ci(v) for k, v in boots.items() if k != 'auroc_diff'})
    # knee angles using an opponent joint, after exclusion
    ang = []
    with e9.with_hips():
        for (g, i), c in ctx.items():
            fr = next(f for f in hold[g]['frames'] if f['source_frame_index'] == i); P = preds[('rtmo_rtmw', g, i)]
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
                    opp_src = any(ev.dist(q['xy'], gp['xy']) / sg > 0.05 and any(ev.dist(q['xy'], o) / sg <= 0.05 for o in opp_gt) for q, gp in zip(pp, gt))
                    w = W.pred_lr(dev['model'], np.array([[V.tfeat(c, aid, k, n, P[k]['lower'][n]['xy'], s)[f] for f in V.TFEATS] for n in names]))
                    sc = -cdf(dev['dev_scores'], [p['score'] for p in pp])
                    js = dict(score=sc, mean_rank=(cdf(dev['warn_ref'], w) + cdf(dev['score_ref'], sc)) / 2)
                    ang.append(dict(opp=opp_src, **{k2: float(np.max(v2)) for k2, v2 in js.items()}))
    share = lambda sub: dict(n=len(sub), opponent_share=float(np.mean([a['opp'] for a in sub])) if sub else None)
    res['knee'] = dict(all=share(ang), **{f'{k}@{x}': share([a for a in ang if a[k] < thr[k][x]]) for k in rules for x in BUDGETS})
    P1 = res['auroc']['warn'] > res['auroc']['score'] and res['auroc_diff_ci'] and res['auroc_diff_ci'][0] > 0
    res['pass'] = dict(P1=bool(P1),
                       P2={x: ('확실' if res['diff_ci'].get(f'opp_diff_{x}') and res['diff_ci'][f'opp_diff_{x}'][1] < 0 else
                               ('방향만 일치' if res['removal'][f'mean_rank@{x}']['opponent'] < res['removal'][f'score@{x}']['opponent'] else '불일치')) for x in BUDGETS},
                       P3={x: bool(res['removal'][f'mean_rank@{x}']['accuracy'] >= res['removal'][f'score@{x}']['accuracy'] - 0.02) for x in BUDGETS},
                       P4={x: bool(res['knee'][f'mean_rank@{x}']['opponent_share'] is not None and res['knee'][f'score@{x}']['opponent_share'] is not None
                                   and res['knee'][f'mean_rank@{x}']['opponent_share'] <= res['knee'][f'score@{x}']['opponent_share']) for x in BUDGETS})
    OUTD.mkdir(parents=True, exist_ok=True)
    (OUTD/'results.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))


if __name__ == '__main__':
    main()
