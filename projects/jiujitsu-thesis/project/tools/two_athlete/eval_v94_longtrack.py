"""v94: video-based warning with LONG tracking — A/B picked ONCE at each group's first annotated keyframe, then
person tracking + leg-level slots run continuously through every later annotated keyframe (no re-initialisation).
Compared on the same joints with v93 'reinit' (re-pick at the previous annotated keyframe, 2-6 s windows).
Same unit/labels/features/learning as eval_v93_vidwarn. Adds the share of 2D knee angles that use an opponent joint.
Development result (no new labels, 91 unlabelled frames unused).
Output: data/derived/two_athlete/eval_v94_longtrack/results.json"""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_v77 as ev
import eval_v79 as e9
import eval_v92_warn as W
import eval_v93_vidwarn as V
import track_link_v90 as T
import track_leg_v90 as L

OUT = W.D/'eval_v94_longtrack'


def anchors_scale(tracks, byi, byl, idx):
    anc, diags = {}, []
    for aid in 'AB':
        t = tracks.get(aid)
        if not t: continue
        diags.append(ev.diag(t['box']))
        j = next((i for i, p in enumerate(byi[idx]['people']) if p['box'] == t['box']), None) if idx in byi else None
        legs = byl.get(idx, {}).get('legs')
        anc[aid] = L.hip_centre(L.legs_of(legs[j])) if (j is not None and legs and j < len(legs)) else None
    return anc, (sum(diags) / len(diags) if diags else 300.0)


def tracked_legs(tracks, byi, byl, idx):
    out = {'A': [], 'B': []}
    for aid in 'AB':
        t = tracks.get(aid)
        if not t or idx not in byi: continue
        j = next((i for i, p in enumerate(byi[idx]['people']) if p['box'] == t['box']), None)
        legs = byl.get(idx, {}).get('legs') or []
        if j is not None and j < len(legs): out[aid] = [(nm, v['xy']) for nm, v in legs[j].items() if v['score'] >= ev.SCORE_MIN]
    return out


def contexts_once(ann, preds):
    ctx = {}
    for lp in sorted(L.RTMW.glob('G*.json')):
        g = json.loads(lp.read_text(encoding='utf-8'))['group']
        dd = json.loads((T.DENSE/f'{g}.json').read_text(encoding='utf-8'))
        byl = {f['frame']: f for f in json.loads(lp.read_text(encoding='utf-8'))['frames']}
        fr = {f['source_frame_index']: f for f in ann[g]['frames'] if f['review_status'] == 'complete'}
        pred = {i: preds[('rtmo_rtmw', g, i)] for (m, gg, i) in preds if m == 'rtmo_rtmw' and gg == g}
        byi = {f['frame']: f for f in dd['frames']}; order = sorted(byi); keys = [k for k in dd['annotated'] if k in byi]
        if len(keys) < 2: continue
        k0 = keys[0]; evals = set(keys[1:])
        pair = T.click_pair(fr[k0], pred[k0]); tracks = T.init_tracks(fr[k0], pred[k0], byi[k0]['people']); slots = {}
        for aid in 'AB':
            if pair[aid] is not None:
                l1, l2 = L.legs_of(pred[k0][pair[aid]]['lower']); slots[aid + '1'], slots[aid + '2'] = l1, l2
        prev_idx = k0; first_keyframe_elapsed = {}
        for idx in order:
            if idx <= k0: continue
            prev_legs = tracked_legs(tracks, byi, byl, prev_idx)     # previous dense frame, before stepping
            tracks = T.step(tracks, byi[idx]['people'])
            if idx in evals:
                anc, scale = anchors_scale(tracks, byi, byl, idx)
                cands = [l for p in pred[idx] for l in L.legs_of(p['lower'])]
                pick = L.assign(slots, cands, anc, scale); final = {s: cands[j] for s, j in pick.items()}
                boxes = {aid: (tracks[aid]['box'] if tracks.get(aid) else [0, 0, 1, 1]) for aid in 'AB'}
                syn = [L.to_instance(final, 'A', boxes['A']), L.to_instance(final, 'B', boxes['B'])]
                ctx[(g, idx)] = dict(link=T.link_from_tracks(tracks, pred[idx]), syn={'A': syn[0], 'B': syn[1]}, prev=prev_legs,
                                     seconds_since_pick=(idx - k0) / dd['fps'])
            legs = byl.get(idx, {}).get('legs') or []
            dcands = [l for d in legs for l in L.legs_of(d)]
            anc, scale = anchors_scale(tracks, byi, byl, idx)
            slots = L.update(slots, L.assign(slots, dcands, anc, scale), dcands)
            prev_idx = idx
    return ctx


def evaluate(rs_base, ctx, preds, featcache, pct, ann):
    rs = []
    for r in rs_base:
        if (r['group'], r['frame']) not in ctx: continue
        P = preds[('rtmo_rtmw', r['group'], r['frame'])]; inst = P[r['instance']]
        xy = inst['lower'][r['pred_joint']]['xy']; s = ev.diag(inst['box_xyxy'])
        rs.append(dict(r, feats=dict(r['feats'], **V.tfeat(ctx[(r['group'], r['frame'])], r['athlete'], r['instance'], r['pred_joint'], xy, s))))
    return rs


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    meta, ann, preds = W.load()
    with e9.with_hips():
        recs, featcache, pct = W.records(meta, ann, preds)
        ctx_once = contexts_once(ann, preds); ctx_re = V.contexts(ann, preds)
    base = [dict(r, y=int(r['outcome'] == 'opponent_swap')) for r in recs if r['model'] == 'rtmo_rtmw']
    keys = sorted(set(ctx_once) & set(ctx_re))
    ctx_once = {k: ctx_once[k] for k in keys}; ctx_re = {k: ctx_re[k] for k in keys}
    rs_o = evaluate(base, ctx_once, preds, featcache, pct, ann); rs_r = evaluate(base, ctx_re, preds, featcache, pct, ann)
    assert [(r['group'], r['frame'], r['athlete'], r['gt_joint']) for r in rs_o] == [(r['group'], r['frame'], r['athlete'], r['gt_joint']) for r in rs_r]
    y = np.array([r['y'] for r in rs_o]); score = np.array([-r['feats']['score_pct'] for r in rs_o])
    nolink = [f for f in V.TFEATS if not f.startswith('trk_')]
    oof = {'once_temporal': W.logo(rs_o, 'y', feats=V.TFEATS), 'once_no_link': W.logo(rs_o, 'y', feats=nolink),
           'reinit_temporal': W.logo(rs_r, 'y', feats=V.TFEATS), 'reinit_no_link': W.logo(rs_r, 'y', feats=nolink)}
    res = dict(n=len(rs_o), positives=int(y.sum()), groups=len({r['group'] for r in rs_o}), frames=len(keys), base_rate=float(y.mean()),
               auroc=dict(score_only=W.auroc(score, y), **{k: W.auroc(v, y) for k, v in oof.items()}),
               auprc=dict(score_only=W.auprc(score, y), **{k: W.auprc(v, y) for k, v in oof.items()}),
               diff_ci=dict(once_temporal_minus_score=W.boot_diff(rs_o, oof['once_temporal'], score, 'y'),
                            once_no_link_minus_score=W.boot_diff(rs_o, oof['once_no_link'], score, 'y'),
                            once_minus_reinit=W.boot_diff(rs_o, oof['once_temporal'], oof['reinit_temporal'], 'y')),
               single_feature_auroc_once={f: W.auroc(np.array([r['feats'][f] for r in rs_o]), y) for f in V.TFEATS})
    # by time since the single pick
    secs = np.array([ctx_once[(r['group'], r['frame'])]['seconds_since_pick'] for r in rs_o])
    res['by_elapsed'] = {}
    for lo, hi, name in ((0, 10, '0-10s'), (10, 20, '10-20s'), (20, 1e9, '20s+')):
        sel = (secs >= lo) & (secs < hi)
        if sel.sum() and 0 < y[sel].sum() < sel.sum():
            res['by_elapsed'][name] = dict(n=int(sel.sum()), pos=int(y[sel].sum()), once=W.auroc(oof['once_temporal'][sel], y[sel]),
                                           reinit=W.auroc(oof['reinit_temporal'][sel], y[sel]), score=W.auroc(score[sel], y[sel]))
    outc = np.array([r['outcome'] for r in rs_o])
    def cov(sc):
        o = np.argsort(-sc, kind='mergesort'); rows = []
        for x in (0, 10, 20, 30):
            rem = outc[o][int(round(len(o) * x / 100)):]
            rows.append(dict(removed_pct=x, accuracy=float((rem == 'correct').mean()), swap_rate=float((rem == 'opponent_swap').mean())))
        return rows
    res['risk_coverage'] = dict(score=cov(score), **{k: cov(v) for k, v in oof.items()})
    import csv
    cats = {}
    with (W.D/'link_diag_v90/rows.csv').open(encoding='utf-8') as fh:
        for row in csv.DictReader(fh): cats[(row['group'], int(row['frame']), row['athlete'])] = row['category']
    def recall(sc):
        t = np.quantile(sc, 0.8); out = {}
        for name, fn in [('all', lambda r: True), ('label_swap', lambda r: cats.get((r['group'], r['frame'], r['athlete'])) == 'relink_fixable_label_swap'),
                         ('other_instance', lambda r: cats.get((r['group'], r['frame'], r['athlete'])) == 'relink_fixable'),
                         ('mixed', lambda r: cats.get((r['group'], r['frame'], r['athlete'])) == 'mixed')]:
            idx = [i for i, r in enumerate(rs_o) if r['y'] == 1 and fn(r)]
            out[name] = dict(n=len(idx), recall=float(np.mean(sc[idx] >= t)) if idx else None)
        return out
    res['recall_top20'] = dict(score=recall(score), **{k: recall(v) for k, v in oof.items()})
    # knee angles: median error and share using an opponent joint, after withholding top-x% warned joints (once, temporal)
    X = W.matrix(rs_o, V.TFEATS); gid = np.array([r['group'] for r in rs_o]); mods = {g: W.fit_lr(X[gid != g], y[gid != g]) for g in sorted(set(gid))}
    thr = {x: np.quantile(oof['once_temporal'], 1 - x / 100) for x in (10, 20)}; thr_s = {x: np.quantile(score, 1 - x / 100) for x in (10, 20)}
    ang = []
    with e9.with_hips():
        for (g, i), c in ctx_once.items():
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
                    fl = [V.tfeat(c, aid, k, n, P[k]['lower'][n]['xy'], s) for n in names]
                    w = W.pred_lr(mods[g], np.array([[fd[f] for f in V.TFEATS] for fd in fl])).max()
                    ang.append(dict(err=abs(ga - pa), opp=opp_src, warn=w, sflag=-min(pct[('rtmo_rtmw', p['score'])] for p in pp)))
    def summ(sub): return dict(n=len(sub), median=float(np.median([a['err'] for a in sub])) if sub else None,
                               opponent_share=float(np.mean([a['opp'] for a in sub])) if sub else None)
    res['knee_angle'] = dict(all=summ(ang), **{f'drop_warn_top{x}': summ([a for a in ang if a['warn'] < thr[x]]) for x in (10, 20)},
                             **{f'drop_lowscore_top{x}': summ([a for a in ang if a['sflag'] < thr_s[x]]) for x in (10, 20)})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'results.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))


if __name__ == '__main__':
    main()
