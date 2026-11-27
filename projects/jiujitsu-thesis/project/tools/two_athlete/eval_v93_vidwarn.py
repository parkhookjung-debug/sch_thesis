"""v93 follow-up: VIDEO-based "this joint may belong to the opponent" warning (development result, no new labels).
Same unit/labels as eval_v92_warn (RTMW joints reported by the v88 protocol; positive = opponent_swap), restricted to
YouTube groups with dense video outputs (track_v90/dense, dense_rtmw) and to annotated keyframes after each group's first
(tracking starts from the previous annotated keyframe with the one-time A/B pick, as in track_link_v90 'reinit').
Temporal features (prediction-only after the one-time pick):
- trk_other_is_k: the person tracker links THIS instance to the other athlete; trk_disagree: tracker links this athlete
  to a different instance (or none)
- leg_own_d / leg_opp_d / leg_ratio: distance to the athlete's / opponent's legs from leg-level reassignment (track_leg_v90)
- prev_own_d / prev_opp_d / prev_ratio: distance to the same joint type of the athlete's / opponent's tracked detection
  in the previous dense frame (dense RTMW)
Compared: score only; v92 single-frame features; temporal only; single-frame + temporal. Logistic regression,
leave-one-group-out (25 groups), group bootstrap 1,000 for AUROC differences.
Output: data/derived/two_athlete/eval_v93_vidwarn/results.json + run log"""
import collections
import json
import math
from pathlib import Path
import random
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_v77 as ev
import eval_v79 as e9
import eval_v92_warn as W
import track_link_v90 as T
import track_leg_v90 as L

OUT = W.D/'eval_v93_vidwarn'
TFEATS = ['trk_other_is_k', 'trk_disagree', 'leg_own_d', 'leg_opp_d', 'leg_ratio', 'prev_own_d', 'prev_opp_d', 'prev_ratio']
CAP = 2.0


def nearest(xy, pts, s):
    d = [ev.dist(xy, p) / s for p in pts if p is not None]
    return min(min(d), CAP) if d else CAP


def contexts(ann, preds):
    """Per (group, keyframe): tracker link, leg-level synthetic instances, previous-frame tracked legs."""
    ctx = {}
    for lp in sorted(L.RTMW.glob('G*.json')):
        g = json.loads(lp.read_text(encoding='utf-8'))['group']
        dd = json.loads((T.DENSE/f'{g}.json').read_text(encoding='utf-8'))
        byl = {f['frame']: f for f in json.loads(lp.read_text(encoding='utf-8'))['frames']}
        fr = {f['source_frame_index']: f for f in ann[g]['frames'] if f['review_status'] == 'complete'}
        pred = {i: preds[('rtmo_rtmw', g, i)] for (m, gg, i) in preds if m == 'rtmo_rtmw' and gg == g}
        byi = {f['frame']: f for f in dd['frames']}; order = sorted(byi); keys = [k for k in dd['annotated'] if k in byi]
        for n, k in enumerate(keys):
            if n == 0: continue
            k0 = keys[n - 1]
            tr = T.run_track(byi, order, k0, k, fr[k0], pred[k0])
            link = T.link_from_tracks(tr, pred[k])
            syn = L.run_window(byi, byl, order, k0, k, fr[k0], pred[k0], pred[k])
            prev = max((x for x in order if x < k), default=None)
            prevlegs = {'A': [], 'B': []}
            if prev is not None and prev > k0:
                trp = T.run_track(byi, order, k0, prev, fr[k0], pred[k0])
                for aid in 'AB':
                    t = trp.get(aid)
                    if not t: continue
                    j = next((i for i, p in enumerate(byi[prev]['people']) if p['box'] == t['box']), None)
                    legs = byl.get(prev, {}).get('legs') or []
                    if j is not None and j < len(legs):
                        prevlegs[aid] = [(nm, v['xy']) for nm, v in legs[j].items() if v['score'] >= ev.SCORE_MIN]
            ctx[(g, k)] = dict(link=link, syn={'A': syn[0], 'B': syn[1]}, prev=prevlegs)
    return ctx


def tfeat(c, aid, k, name, xy, s):
    other = 'B' if aid == 'A' else 'A'; t = W.JTYPE[name]
    f = dict(trk_other_is_k=float(c['link'].get(other) == k), trk_disagree=float(c['link'].get(aid) != k))
    leg = lambda a: [c['syn'][a]['lower'][n]['xy'] for n in W.JT[t] if c['syn'][a]['lower'][n]['score'] > 0]
    f['leg_own_d'], f['leg_opp_d'] = nearest(xy, leg(aid), s), nearest(xy, leg(other), s)
    f['leg_ratio'] = math.log((f['leg_own_d'] + 0.02) / (f['leg_opp_d'] + 0.02))
    pv = lambda a: [p for nm, p in c['prev'][a] if W.JTYPE.get(nm) == t]
    f['prev_own_d'], f['prev_opp_d'] = nearest(xy, pv(aid), s), nearest(xy, pv(other), s)
    f['prev_ratio'] = math.log((f['prev_own_d'] + 0.02) / (f['prev_opp_d'] + 0.02))
    return f


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    meta, ann, preds = W.load()
    with e9.with_hips():
        recs, featcache, pct = W.records(meta, ann, preds)
        ctx = contexts(ann, preds)
    rs = []
    for r in recs:
        if r['model'] != 'rtmo_rtmw' or (r['group'], r['frame']) not in ctx: continue
        P = preds[('rtmo_rtmw', r['group'], r['frame'])]; inst = P[r['instance']]
        xy = inst['lower'][r['pred_joint']]['xy']; s = ev.diag(inst['box_xyxy'])
        r = dict(r, feats=dict(r['feats'], **tfeat(ctx[(r['group'], r['frame'])], r['athlete'], r['instance'], r['pred_joint'], xy, s)))
        r['y'] = int(r['outcome'] == 'opponent_swap'); rs.append(r)
    y = np.array([r['y'] for r in rs]); score = np.array([-r['feats']['score_pct'] for r in rs])
    sets = {'single_frame': W.FEATS, 'temporal': TFEATS, 'temporal_no_link': [f for f in TFEATS if not f.startswith('trk_')], 'single_plus_temporal': W.FEATS + TFEATS}
    oof = {k: W.logo(rs, 'y', feats=v) for k, v in sets.items()}
    res = dict(n=len(rs), positives=int(y.sum()), groups=len({r['group'] for r in rs}), frames=len({(r['group'], r['frame']) for r in rs}),
               auroc=dict(score_only=W.auroc(score, y), **{k: W.auroc(v, y) for k, v in oof.items()}),
               auprc=dict(score_only=W.auprc(score, y), **{k: W.auprc(v, y) for k, v in oof.items()}), base_rate=float(y.mean()),
               diff_ci={f'{k}_minus_score': W.boot_diff(rs, v, score, 'y') for k, v in oof.items()})
    res['diff_ci']['single_plus_temporal_minus_single'] = W.boot_diff(rs, oof['single_plus_temporal'], oof['single_frame'], 'y')
    # single-feature AUROCs (direction as is) and full-fit coefficients for the combined model
    X = W.matrix(rs, W.FEATS + TFEATS); full = W.fit_lr(X, y)
    res['coefficients'] = {f: float(w) for f, w in zip(W.FEATS + TFEATS, full['w'][:-1])}
    res['single_feature_auroc'] = {f: W.auroc(np.array([r['feats'][f] for r in rs]), y) for f in TFEATS}
    # risk-coverage
    outc = np.array([r['outcome'] for r in rs])
    def cov(sc):
        o = np.argsort(-sc, kind='mergesort'); rows = []
        for x in (0, 10, 20, 30):
            rem = outc[o][int(round(len(o) * x / 100)):]
            rows.append(dict(removed_pct=x, accuracy=float((rem == 'correct').mean()), swap_rate=float((rem == 'opponent_swap').mean())))
        return rows
    res['risk_coverage'] = dict(score=cov(score), single_frame=cov(oof['single_frame']), temporal=cov(oof['temporal']), temporal_no_link=cov(oof['temporal_no_link']), combined=cov(oof['single_plus_temporal']))
    # recall at top-20% by swap type and occlusion
    cats = {}
    import csv
    with (W.D/'link_diag_v90/rows.csv').open(encoding='utf-8') as fh:
        for row in csv.DictReader(fh): cats[(row['group'], int(row['frame']), row['athlete'])] = row['category']
    def recall(sc):
        t = np.quantile(sc, 0.8); out = {}
        for name, fn in [('all', lambda r: True), ('label_swap', lambda r: cats.get((r['group'], r['frame'], r['athlete'])) == 'relink_fixable_label_swap'),
                         ('other_instance', lambda r: cats.get((r['group'], r['frame'], r['athlete'])) == 'relink_fixable'),
                         ('mixed', lambda r: cats.get((r['group'], r['frame'], r['athlete'])) == 'mixed'),
                         ('L0', lambda r: r['occlusion'] == 'L0'), ('L1', lambda r: r['occlusion'] == 'L1'), ('L2', lambda r: r['occlusion'] == 'L2')]:
            idx = [i for i, r in enumerate(rs) if r['y'] == 1 and fn(r)]
            out[name] = dict(n=len(idx), recall=float(np.mean(sc[idx] >= t)) if idx else None)
        return out
    res['recall_top20'] = dict(score=recall(score), single_frame=recall(oof['single_frame']), temporal=recall(oof['temporal']), temporal_no_link=recall(oof['temporal_no_link']), combined=recall(oof['single_plus_temporal']))
    # knee angle (RTMW, these keyframes): withhold angles touching top-x% warned joints (combined model, LOGO per group)
    gid = np.array([r['group'] for r in rs]); mods = {g: W.fit_lr(X[gid != g], y[gid != g]) for g in sorted(set(gid))}
    thr = {x: np.quantile(oof['single_plus_temporal'], 1 - x / 100) for x in (10, 20)}; thr_s = {x: np.quantile(score, 1 - x / 100) for x in (10, 20)}
    ang = []
    with e9.with_hips():
        for (g, i), c in ctx.items():
            fr = next(f for f in ann[g]['frames'] if f['source_frame_index'] == i); P = preds[('rtmo_rtmw', g, i)]
            A = {a['athlete_id']: a for a in fr['athletes']}
            boxes = {x: (a['body_box'] if a['identity_visibility'] == 'identifiable' else None) for x, a in A.items()}
            link = ev.match_athletes(boxes, P)
            for aid in 'AB':
                if boxes[aid] is None or link.get(aid) is None: continue
                k = link[aid]; s = ev.diag(P[k]['box_xyxy'])
                for names in W.SIDE.values():
                    gt = [A[aid]['keypoints'][n] for n in names]
                    if any(p['xy'] is None or p['occlusion'] not in ('L0', 'L1', 'L2') for p in gt): continue
                    pp = [P[k]['lower'].get(n) for n in names]
                    if not all(W.ok(p) for p in pp): continue
                    ga, pa = e9.angle(*[p['xy'] for p in gt]), e9.angle(*[p['xy'] for p in pp])
                    if ga is None or pa is None: continue
                    fl = [dict(featcache.get(('rtmo_rtmw', g, i, k, n)) or W.joint_features('rtmo_rtmw', (g, i), k, n, preds, pct),
                               **tfeat(c, aid, k, n, P[k]['lower'][n]['xy'], s)) for n in names]
                    w = W.pred_lr(mods[g], np.array([[fd[f] for f in W.FEATS + TFEATS] for fd in fl])).max()
                    ang.append(dict(err=abs(ga - pa), warn=w, sflag=-min(pct[('rtmo_rtmw', p['score'])] for p in pp)))
    med = lambda v: float(np.median(v)) if v else None
    res['knee_angle'] = dict(all=dict(n=len(ang), median=med([a['err'] for a in ang])),
                             **{f'drop_warn_top{x}': dict(n=sum(a['warn'] < thr[x] for a in ang), median=med([a['err'] for a in ang if a['warn'] < thr[x]])) for x in (10, 20)},
                             **{f'drop_lowscore_top{x}': dict(n=sum(a['sflag'] < thr_s[x] for a in ang), median=med([a['err'] for a in ang if a['sflag'] < thr_s[x]])) for x in (10, 20)})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'results.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))


if __name__ == '__main__':
    main()
