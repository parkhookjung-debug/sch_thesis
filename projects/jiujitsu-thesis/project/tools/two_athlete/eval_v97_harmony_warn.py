"""v97 step 2c (.venv): independent check of the v93-v95 rules on Harmony4D (no new labels). Procedure = the frozen hold-out
scorer (eval_holdout_v96: warning model trained ONCE on the development set, score percentiles and exclusion thresholds from
the development distribution, long tracking from the pick keyframe) applied unchanged to the 25 Harmony4D test sequences:
pick = first v82 keyframe, test = keyframes 2-10, GT = publisher SMPL 2D (reference pseudo-GT; hips defined differently ->
knees+ankles reported separately). Only difference to v94 contexts_once: the dense files are found by '*.json' instead of 'G*.json'.
Output: data/derived/two_athlete/nolabel_v97/harmony_warn.json"""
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
import eval_holdout_v96 as HO

V97 = W.D/'nolabel_v97'
HD = V97/'harmony'
BUDGETS = (20, 30)


def contexts_once_all(ann, preds):
    """eval_v94_longtrack.contexts_once with the file glob widened (code otherwise identical)."""
    groups = sorted(p.stem for p in L.RTMW.glob('*.json'))
    tmp = {}
    for g in groups:   # run the frozen function one group at a time through a 'G*'-named view
        sub = {g: ann[g]}
        orig_glob = Path.glob
        def glob(self, pat, _g=g, _orig=orig_glob):
            return iter([self/f'{_g}.json']) if pat == 'G*.json' and self == L.RTMW else _orig(self, pat)
        Path.glob = glob
        try:
            tmp.update(LT.contexts_once(sub, preds))
        finally:
            Path.glob = orig_glob
    return tmp


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    hold = e8.load_slot(W.D/'harmony_external_v82/annotations', 1)
    hold = {g: r for g, r in hold.items() if (HD/'dense'/f'{g}.json').exists()}
    dev = HO.dev_side()
    meta = {g: dict(condition='harmony', activity='live') for g in hold}
    preds = {}
    for g in hold:
        for f in e9.add_hips(json.loads((W.D/'eval_inference_h82/rtmo_rtmw'/f'{g}.json').read_text(encoding='utf-8')))['frames']: preds[('rtmo_rtmw', g, f['source_frame_index'])] = f['people']
    W_MODELS = W.MODELS; W.MODELS = {'rtmo_rtmw': W_MODELS['rtmo_rtmw']}
    old_rtmw, old_dense = L.RTMW, T.DENSE; L.RTMW, T.DENSE = HD/'dense_rtmw', HD/'dense'
    try:
        with e9.with_hips():
            recs, featcache, pct = W.records(meta, hold, preds)
            ctx = contexts_once_all(hold, preds)
    finally:
        W.MODELS, L.RTMW, T.DENSE = W_MODELS, old_rtmw, old_dense
    for r in recs:
        s = preds[('rtmo_rtmw', r['group'], r['frame'])][r['instance']]['lower'][r['pred_joint']]['score']
        r['feats'] = dict(r['feats'], score_pct=float(HO.cdf(dev['dev_scores'], s)))
    base = [dict(r, y=int(r['outcome'] == 'opponent_swap')) for r in recs]
    rs = LT.evaluate(base, ctx, preds, featcache, pct, hold)
    y = np.array([r['y'] for r in rs]); outc = np.array([r['outcome'] for r in rs]); gid = np.array([r['group'] for r in rs])
    jt = np.array([W.JTYPE[r['gt_joint']] for r in rs])
    warn = W.pred_lr(dev['model'], W.matrix(rs, V.TFEATS)); score = np.array([-r['feats']['score_pct'] for r in rs])
    mean_rank = (HO.cdf(dev['warn_ref'], warn) + HO.cdf(dev['score_ref'], score)) / 2
    dev_mean = (HO.cdf(dev['warn_ref'], dev['warn_dev']) + HO.cdf(dev['score_ref'], dev['score_dev'])) / 2
    rules = dict(score=score, warn=warn, mean_rank=mean_rank)
    refs = dict(score=dev['score_ref'], warn=dev['warn_ref'], mean_rank=np.sort(dev_mean))
    thr = {k: {x: float(np.quantile(refs[k], 1 - x / 100)) for x in BUDGETS} for k in rules}
    keep = lambda k, x: rules[k] < thr[k][x]
    def stats(sel):
        o = outc[sel]; n = int(sel.sum())
        return dict(n=n, removed_share=float(1 - n / len(sel)), accuracy=float((o == 'correct').mean()) if n else None, opponent=float((o == 'opponent_swap').mean()) if n else None)
    res = dict(groups=len(set(gid)), joints=len(rs), opponent_rate=float(y.mean()), dev_joints=dev['n'], note='pseudo-GT (Harmony4D SMPL 2D), not human labels')
    for part, m in (('all', np.ones(len(rs), bool)), ('knee_ankle', jt != 'hip')):
        yy = y[m]
        r = dict(n=int(m.sum()), opponent_rate=float(yy.mean()), auroc={k: W.auroc(v[m], yy) for k, v in rules.items()},
                 all=stats(m), removal={f'{k}@{x}': stats(m & keep(k, x)) for k in rules for x in BUDGETS})
        by = collections.defaultdict(list)
        for i in np.nonzero(m)[0]: by[gid[i]].append(i)
        gs = sorted(by); rng = random.Random(97); boots = collections.defaultdict(list)
        for _ in range(1000):
            idx = np.array([i for g in (rng.choice(gs) for _ in gs) for i in by[g]])
            for k in ('warn', 'mean_rank'):
                a1, a2 = W.auroc(rules[k][idx], y[idx]), W.auroc(score[idx], y[idx])
                if a1 is not None and a2 is not None: boots[f'auroc_{k}_minus_score'].append(a1 - a2)
            for x in BUDGETS:
                ks, km = keep('score', x)[idx], keep('mean_rank', x)[idx]
                if ks.sum() and km.sum():
                    boots[f'opp_diff_{x}'].append((outc[idx][km] == 'opponent_swap').mean() - (outc[idx][ks] == 'opponent_swap').mean())
                    boots[f'acc_diff_{x}'].append((outc[idx][km] == 'correct').mean() - (outc[idx][ks] == 'correct').mean())
                kn = keep('mean_rank', x)[idx]
                boots[f'opp_drop_vs_none_{x}'].append((outc[idx][kn] == 'opponent_swap').mean() - (outc[idx] == 'opponent_swap').mean())
        r['ci'] = {k: [float(np.quantile(v, .025)), float(np.quantile(v, .975))] for k, v in boots.items() if v}
        res[part] = r
    (V97/'harmony_warn.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))


if __name__ == '__main__':
    main()
