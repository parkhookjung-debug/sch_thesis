"""v92 follow-up 1: "this joint may belong to the opponent" warning model (development result, no new labels).
Data: v88 merged annotations (174 frames, 28 groups) x 7 frozen models, @0.05, hips/knees/ankles.
Unit = a predicted joint the v88 protocol reports for an athlete (auto link, unordered matching within athlete).
Label: positive = opponent_swap; negative = correct or position_drift (missing / undecidable excluded).
Auxiliary label: wrong (opponent_swap or position_drift) vs correct.
Features use ONLY model outputs (no ground truth): score percentile within model, cross-model disagreement,
leg geometry, opponent-region cues, same-model other-instance proximity, joint type. Occlusion level is a GT label and
is used only to break results down. Temporal features are not used (dense video only for RTMW/YouTube groups).
Models: logistic regression (standardised, L2) main; gradient-boosted stumps secondary. numpy only.
Validation: leave-one-group-out (28 groups) pooled over models; leave-one-model-out x leave-one-group-out.
Output: data/derived/two_athlete/eval_v92_warn/results.json + results.md"""
import collections
import csv
import json
import math
from pathlib import Path
import random
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_v77 as ev
import eval_v78 as e8
import eval_v79 as e9
import eval_v87 as E
import box_fix_v88 as BF

D = E.D
OUT = D/'eval_v92_warn'
MODELS = {'rtmo_rtmw': 'eval_inference_v77', 'vitpose_b': 'eval_inference_v80', 'pmpose_s': 'eval_inference_v80', 'rtmo_l': 'eval_inference_v77',
          'bmp_v2': 'eval_inference_v80', 'rtmo_dwpose': 'eval_inference_v77', 'yolo11x_pose': 'eval_inference_v77'}
JT = {'hip': ('left_hip', 'right_hip'), 'knee': ('left_knee', 'right_knee'), 'ankle': ('left_ankle', 'right_ankle')}
JTYPE = {n: t for t, ns in JT.items() for n in ns}
SIDE = {'left': ('left_hip', 'left_knee', 'left_ankle'), 'right': ('right_hip', 'right_knee', 'right_ankle')}
FEATS = ['score_pct', 'xmodel_dist', 'xmodel_agree', 'xmodel_n', 'own_other_dist', 'thigh', 'shank', 'log_thigh_shank', 'lr_len_diff',
         'knee_angle', 'geom_missing', 'inside_other_box', 'iou_other', 'center_ratio', 'n_inst', 'is_hip', 'is_knee']
GROUPS_F = {'score': ['score_pct'], 'cross_model': ['xmodel_dist', 'xmodel_agree', 'xmodel_n'], 'same_model_other': ['own_other_dist', 'n_inst'],
            'geometry': ['thigh', 'shank', 'log_thigh_shank', 'lr_len_diff', 'knee_angle', 'geom_missing'],
            'opponent_region': ['inside_other_box', 'iou_other', 'center_ratio'], 'joint_type': ['is_hip', 'is_knee']}


def ok(p): return p is not None and p.get('score') is not None and p['score'] >= ev.SCORE_MIN


def inside(b, xy): return b[0] <= xy[0] <= b[2] and b[1] <= xy[1] <= b[3]


def centre(b): return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


# ---------------- data ----------------
def load():
    meta = {g: v for g, v in json.loads((D/'segment_selection_v76/group_meta_v82.json').read_text(encoding='utf-8'))['groups'].items() if v['decision'] == 'include'}
    ann = {g: r for g, r in e8.load_slot(BF.MERGED, 1).items() if any(f['review_status'] == 'complete' for f in r['frames'])}
    preds = {}
    for m, root in MODELS.items():
        for g in ann:
            for f in e9.add_hips(json.loads((D/root/m/f'{g}.json').read_text(encoding='utf-8')))['frames']:
                preds[(m, g, f['source_frame_index'])] = f['people']
    return meta, ann, preds


def joint_features(m, key, k, name, preds, pct):
    """Features of joint `name` of instance k of model m in frame key=(g,i); prediction-only."""
    P = preds[(m,) + key]; inst = P[k]; xy = inst['lower'][name]['xy']; s = ev.diag(inst['box_xyxy']); t = JTYPE[name]
    f = dict(score_pct=pct[(m, inst['lower'][name]['score'])], n_inst=len(P), is_hip=float(t == 'hip'), is_knee=float(t == 'knee'))
    # cross-model disagreement
    ds, agree = [], []
    for m2 in MODELS:
        if m2 == m or (m2,) + key not in preds: continue
        Q = preds[(m2,) + key]; cands = [(j, q['lower'][n]['xy']) for j, q in enumerate(Q) for n in JT[t] if ok(q['lower'].get(n))]
        if not cands: continue
        j, d = min(((j, ev.dist(xy, c)) for j, c in cands), key=lambda x: x[1]); ds.append(min(d / s, 2.0))
        mate = max(range(len(Q)), key=lambda q: ev.iou(Q[q]['box_xyxy'], inst['box_xyxy']))
        if ev.iou(Q[mate]['box_xyxy'], inst['box_xyxy']) >= 0.3: agree.append(float(j == mate))
    f['xmodel_dist'] = float(np.median(ds)) if ds else 1.0; f['xmodel_agree'] = float(np.mean(agree)) if agree else 0.5; f['xmodel_n'] = len(ds)
    # same model, other instances
    others = [q for j, q in enumerate(P) if j != k]
    od = [ev.dist(xy, q['lower'][n]['xy']) / s for q in others for n in JT[t] if ok(q['lower'].get(n))]
    f['own_other_dist'] = min(min(od), 2.0) if od else 2.0
    # leg geometry (side of this joint)
    side = 'left' if name.startswith('left') else 'right'
    def leg(sd):
        pts = [inst['lower'][n]['xy'] if ok(inst['lower'].get(n)) else None for n in SIDE[sd]]
        return pts
    L = leg(side); R = leg('right' if side == 'left' else 'left')
    if all(p is not None for p in L):
        th, sh = ev.dist(L[0], L[1]) / s, ev.dist(L[1], L[2]) / s
        ang = e9.angle(*L)
        f.update(thigh=th, shank=sh, log_thigh_shank=math.log((th + 1e-3) / (sh + 1e-3)), knee_angle=ang if ang is not None else 150.0, geom_missing=0.0)
        f['lr_len_diff'] = abs((th + sh) - (ev.dist(R[0], R[1]) + ev.dist(R[1], R[2])) / s) if all(p is not None for p in R) else 0.0
    else:
        f.update(thigh=0.0, shank=0.0, log_thigh_shank=0.0, knee_angle=150.0, lr_len_diff=0.0, geom_missing=1.0)
    # opponent region: the other instance overlapping most with this one
    if others:
        o = max(others, key=lambda q: ev.iou(q['box_xyxy'], inst['box_xyxy']))
        f['iou_other'] = ev.iou(o['box_xyxy'], inst['box_xyxy']); f['inside_other_box'] = float(inside(o['box_xyxy'], xy))
        f['center_ratio'] = math.log((ev.dist(xy, centre(inst['box_xyxy'])) + 1) / (ev.dist(xy, centre(o['box_xyxy'])) + 1))
    else:
        f.update(iou_other=0.0, inside_other_box=0.0, center_ratio=-1.0)
    return f


def records(meta, ann, preds):
    """Protocol records with the predicted point used (auto link via GT boxes as in v88; unordered within athlete)."""
    scores = collections.defaultdict(list)
    for (m, g, i), P in preds.items():
        for p in P:
            for n in JTYPE:
                if ok(p['lower'].get(n)): scores[m].append(p['lower'][n]['score'])
    pct = {}
    for m, v in scores.items():
        v = np.array(sorted(v))
        for x in set(v.tolist()): pct[(m, x)] = float(np.searchsorted(v, x, side='right') / len(v))
    recs, featcache = [], {}
    for m in MODELS:
        for g, rv in ann.items():
            for fr in rv['frames']:
                if fr['review_status'] != 'complete' or fr['shot_or_replay_transition'] is True: continue
                key = (g, fr['source_frame_index']); P = preds[(m,) + key]
                A = {a['athlete_id']: a for a in fr['athletes']}
                boxes = {x: (a['body_box'] if a['identity_visibility'] == 'identifiable' else None) for x, a in A.items()}
                link = ev.match_athletes(boxes, P)
                for aid in 'AB':
                    if boxes[aid] is None: continue
                    other = 'B' if aid == 'A' else 'A'; k = link.get(aid); s = ev.diag(boxes[aid])
                    opp = P[link[other]] if link.get(other) is not None else None
                    for t, names in JT.items():
                        gts = [(n, A[aid]['keypoints'][n]) for n in names]
                        okg = [(n, p['xy']) for n, p in gts if p['occlusion'] in ('L0', 'L1', 'L2') and p['xy'] is not None]
                        if not okg or k is None: continue
                        own_c = ev.candidates(P[k], t); match = ev.unordered(okg, own_c)
                        opp_gt = [p['xy'] for n2, p in ((n2, A[other]['keypoints'][n2]) for n2 in names) if p['xy'] is not None] if boxes[other] else []
                        for n, xy in okg:
                            c = match.get(n)
                            if c is None: continue   # missing: not a predicted joint
                            d = ev.dist(xy, c[1]) / s
                            if d <= 0.05: out = 'correct'
                            elif any(ev.dist(xy, q[1]) / s <= 0.05 for q in ev.candidates(opp, t)) or any(ev.dist(c[1], q) / s <= 0.05 for q in opp_gt): out = 'opponent_swap'
                            else: out = 'position_drift'
                            fk = (m, g, key[1], k, c[0])
                            if fk not in featcache: featcache[fk] = joint_features(m, key, k, c[0], preds, pct)
                            recs.append(dict(model=m, group=g, frame=key[1], athlete=aid, gt_joint=n, pred_joint=c[0], instance=k,
                                             occlusion=A[aid]['keypoints'][n]['occlusion'], activity=meta[g].get('activity'), condition=meta[g]['condition'],
                                             outcome=out, feats=featcache[fk]))
    return recs, featcache, pct


# ---------------- learning (numpy) ----------------
def fit_lr(X, y, lam=1.0, iters=300):
    mu, sd = X.mean(0), X.std(0) + 1e-9; Z = (X - mu) / sd; Z = np.hstack([Z, np.ones((len(Z), 1))]); w = np.zeros(Z.shape[1])
    for _ in range(iters):   # Newton / IRLS with L2 (no penalty on bias)
        p = 1 / (1 + np.exp(-Z @ w)); W = p * (1 - p)
        H = Z.T @ (Z * W[:, None]) + lam * np.diag(np.r_[np.ones(Z.shape[1] - 1), 0]); gvec = Z.T @ (p - y) + lam * np.r_[w[:-1], 0]
        step = np.linalg.solve(H, gvec); w -= step
        if np.abs(step).max() < 1e-7: break
    return dict(mu=mu, sd=sd, w=w)


def pred_lr(mdl, X):
    Z = (X - mdl['mu']) / mdl['sd']; return 1 / (1 + np.exp(-(Z @ mdl['w'][:-1] + mdl['w'][-1])))


def fit_gbm(X, y, rounds=150, lr=0.1, nthr=16):
    base = math.log((y.mean() + 1e-6) / (1 - y.mean() + 1e-6)); F = np.full(len(y), base); stumps = []
    thr = [np.unique(np.quantile(X[:, j], np.linspace(0.05, 0.95, nthr))) for j in range(X.shape[1])]
    for _ in range(rounds):
        r = y - 1 / (1 + np.exp(-F)); best = None
        for j in range(X.shape[1]):
            for t in thr[j]:
                L = X[:, j] <= t; nl = L.sum()
                if nl == 0 or nl == len(y): continue
                vl, vr = r[L].mean(), r[~L].mean(); gain = nl * vl * vl + (len(y) - nl) * vr * vr
                if best is None or gain > best[0]: best = (gain, j, t, vl, vr)
        _, j, t, vl, vr = best; stumps.append((j, t, lr * vl * 4, lr * vr * 4)); F += np.where(X[:, j] <= t, lr * vl * 4, lr * vr * 4)
    return dict(base=base, stumps=stumps)


def pred_gbm(mdl, X):
    F = np.full(len(X), mdl['base'])
    for j, t, a, b in mdl['stumps']: F += np.where(X[:, j] <= t, a, b)
    return 1 / (1 + np.exp(-F))


def auroc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, int); pos, neg = y.sum(), len(y) - y.sum()
    if pos == 0 or neg == 0: return None
    order = np.argsort(s, kind='mergesort'); r = np.empty(len(s)); r[order] = np.arange(1, len(s) + 1)
    for v in np.unique(s):   # average ranks for ties
        idx = s == v
        if idx.sum() > 1: r[idx] = r[idx].mean()
    return float((r[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def auprc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, int); o = np.argsort(-s, kind='mergesort'); y = y[o]
    tp = np.cumsum(y); prec = tp / np.arange(1, len(y) + 1); return float((prec * y).sum() / max(1, y.sum()))


def matrix(rs, feats=FEATS): return np.array([[r['feats'][f] for f in feats] for r in rs], float)


def logo(rs, ykey, feats=FEATS, kind='lr', folds=None):
    """Out-of-fold predictions with group folds (leave-one-group-out unless folds given)."""
    groups = sorted({r['group'] for r in rs}); y = np.array([r[ykey] for r in rs], float); X = matrix(rs, feats); out = np.zeros(len(rs))
    if folds:
        rng = random.Random(92); gs = groups[:]; rng.shuffle(gs); fold_of = {g: i % folds for i, g in enumerate(gs)}; parts = [[g for g in gs if fold_of[g] == f] for f in range(folds)]
    else: parts = [[g] for g in groups]
    gidx = np.array([r['group'] for r in rs])
    for part in parts:
        te = np.isin(gidx, part)
        if te.sum() == 0: continue
        mdl = (fit_lr if kind == 'lr' else fit_gbm)(X[~te], y[~te]); out[te] = (pred_lr if kind == 'lr' else pred_gbm)(mdl, X[te])
    return out


def boot_diff(rs, a, b, ykey, n=1000, seed=92):
    by = collections.defaultdict(list)
    for i, r in enumerate(rs): by[r['group']].append(i)
    gs = sorted(by); rng = random.Random(seed); v = []; y = np.array([r[ykey] for r in rs])
    for _ in range(n):
        idx = [i for g in (rng.choice(gs) for _ in gs) for i in by[g]]
        x1, x2 = auroc(a[idx], y[idx]), auroc(b[idx], y[idx])
        if x1 is not None and x2 is not None: v.append(x1 - x2)
    v.sort(); return [v[int(.025 * len(v))], v[int(.975 * len(v)) - 1]]


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    meta, ann, preds = load()
    with e9.with_hips():
        recs, featcache, pct = records(meta, ann, preds)
    for r in recs: r['y'] = int(r['outcome'] == 'opponent_swap'); r['y_wrong'] = int(r['outcome'] != 'correct')
    rs = recs; res = dict(n=len(rs), positives=sum(r['y'] for r in rs), by_model={m: dict(n=sum(r['model'] == m for r in rs), pos=sum(r['y'] for r in rs if r['model'] == m)) for m in MODELS})
    score_only = np.array([-r['feats']['score_pct'] for r in rs])     # lower confidence -> more suspicious
    y = np.array([r['y'] for r in rs]); yw = np.array([r['y_wrong'] for r in rs])
    oof = logo(rs, 'y'); oof_w = logo(rs, 'y_wrong'); oof_g = logo(rs, 'y', kind='gbm', folds=5)
    # leave-one-model-out x leave-one-group-out
    lomo = np.zeros(len(rs)); mod = np.array([r['model'] for r in rs]); gid = np.array([r['group'] for r in rs]); X = matrix(rs)
    for m in MODELS:
        for g in sorted(set(gid)):
            te = (mod == m) & (gid == g); tr = (mod != m) & (gid != g)
            if te.sum(): lomo[te] = pred_lr(fit_lr(X[tr], y[tr]), X[te])
    def metr(sel, s, lab): return dict(auroc=auroc(s[sel], lab[sel]), auprc=auprc(s[sel], lab[sel]), base_rate=float(lab[sel].mean()))
    allsel = np.ones(len(rs), bool)
    res['pooled'] = dict(score_only=metr(allsel, score_only, y), warn_lr=metr(allsel, oof, y), warn_gbm=metr(allsel, oof_g, y), warn_lomo=metr(allsel, lomo, y),
                         diff_lr_minus_score_ci=boot_diff(rs, oof, score_only, 'y'),
                         wrong_score_only=metr(allsel, score_only, yw), wrong_lr=metr(allsel, oof_w, yw))
    res['per_model'] = {m: dict(score_only=metr(mod == m, score_only, y), warn_lr=metr(mod == m, oof, y), warn_lomo=metr(mod == m, lomo, y)) for m in MODELS}
    rt = mod == 'rtmo_rtmw'; rr = [r for r in rs if r['model'] == 'rtmo_rtmw']
    res['rtmw_diff_ci'] = boot_diff(rr, oof[rt], score_only[rt], 'y')
    # feature importance: standardised coefficients (full fit) and drop-group AUROC
    full = fit_lr(X, y); res['coefficients'] = {f: float(w) for f, w in zip(FEATS, full['w'][:-1])}
    res['drop_group_auroc'] = {}
    for gname, fs in GROUPS_F.items():
        keep = [f for f in FEATS if f not in fs]; res['drop_group_auroc'][gname] = auroc(logo(rs, 'y', feats=keep), y)
    # risk-coverage on RTMW (predicted joints): remove top x% by warning (or by low score)
    def coverage(sc):
        o = np.argsort(-sc[rt], kind='mergesort'); outc = np.array([r['outcome'] for r in rr])[o]; rows = []
        for x in range(0, 55, 5):
            cut = int(round(len(o) * x / 100)); rem = outc[cut:]
            rows.append(dict(removed_pct=x, accuracy=float((rem == 'correct').mean()), swap_rate=float((rem == 'opponent_swap').mean()), kept=int(len(rem))))
        return rows
    res['rtmw_risk_coverage'] = dict(warn=coverage(oof), score=coverage(score_only))
    # knee angle change for RTMW when angles touching top-x% warned joints are withheld
    thr = {x: np.quantile(oof[rt], 1 - x / 100) for x in (10, 20)}; thr_s = {x: np.quantile(score_only[rt], 1 - x / 100) for x in (10, 20)}
    warn_of = {}; warn_s = {}
    # warning for every RTMW joint of the linked instance (not only matched records): use the LOGO model of that group
    models_by_group = {}
    for g in sorted(set(gid)):
        tr = gid != g; models_by_group[g] = fit_lr(X[tr], y[tr])
    ang = []
    with e9.with_hips():
        for g, rv in ann.items():
            for fr in rv['frames']:
                if fr['review_status'] != 'complete' or fr['shot_or_replay_transition'] is True: continue
                key = (g, fr['source_frame_index']); P = preds[('rtmo_rtmw',) + key]; A = {a['athlete_id']: a for a in fr['athletes']}
                boxes = {x: (a['body_box'] if a['identity_visibility'] == 'identifiable' else None) for x, a in A.items()}
                link = ev.match_athletes(boxes, P)
                for aid in 'AB':
                    if boxes[aid] is None or link.get(aid) is None: continue
                    k = link[aid]
                    for sd, names in SIDE.items():
                        gt = [A[aid]['keypoints'][n] for n in names]
                        if any(p['xy'] is None or p['occlusion'] not in ('L0', 'L1', 'L2') for p in gt): continue
                        pp = [P[k]['lower'].get(n) for n in names]
                        if not all(ok(p) for p in pp): continue
                        ga, pa = e9.angle(*[p['xy'] for p in gt]), e9.angle(*[p['xy'] for p in pp])
                        if ga is None or pa is None: continue
                        fl = [featcache.get(('rtmo_rtmw', g, key[1], k, n)) or joint_features('rtmo_rtmw', key, k, n, preds, pct) for n in names]
                        fx = np.array([[fd[f] for f in FEATS] for fd in fl])
                        w = pred_lr(models_by_group[g], fx).max(); sc = -min(pct[('rtmo_rtmw', p['score'])] for p in pp)
                        ang.append(dict(err=abs(ga - pa), warn=w, scoreflag=sc))
    def med(v): return float(np.median(v)) if v else None
    res['rtmw_knee_angle'] = dict(all=dict(n=len(ang), median=med([a['err'] for a in ang])),
                                  **{f'drop_warn_top{x}': dict(n=sum(a['warn'] < thr[x] for a in ang), median=med([a['err'] for a in ang if a['warn'] < thr[x]])) for x in (10, 20)},
                                  **{f'drop_lowscore_top{x}': dict(n=sum(a['scoreflag'] < thr_s[x] for a in ang), median=med([a['err'] for a in ang if a['scoreflag'] < thr_s[x]])) for x in (10, 20)})
    # detection rate (recall of swaps) at RTMW top-20% warnings, by strata
    t20 = thr[20]; cats = {}
    with (D/'link_diag_v90/rows.csv').open(encoding='utf-8') as fh:
        for row in csv.DictReader(fh): cats[(row['group'], int(row['frame']), row['athlete'])] = row['category']
    def recall(sel_fn):
        sub = [(r, o) for r, o in zip(rr, oof[rt]) if r['y'] == 1 and sel_fn(r)]
        return dict(n=len(sub), recall=(sum(o >= t20 for _, o in sub) / len(sub)) if sub else None)
    res['rtmw_recall_top20'] = dict(all=recall(lambda r: True),
                                   **{f'occ_{lv}': recall(lambda r, lv=lv: r['occlusion'] == lv) for lv in ('L0', 'L1', 'L2')},
                                   **{f'activity_{a}': recall(lambda r, a=a: r['activity'] == a) for a in ('demo', 'live')},
                                   **{f'type_{c}': recall(lambda r, c=c: cats.get((r['group'], r['frame'], r['athlete'])) == c) for c in ('relink_fixable_label_swap', 'relink_fixable', 'mixed')})
    res['rtmw_recall_top20_score'] = (lambda: (lambda sub: dict(n=len(sub), recall=sum(s >= thr_s[20] for s in sub) / len(sub)))([s for r, s in zip(rr, score_only[rt]) if r['y'] == 1]))()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'results.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
    print(json.dumps({k: res[k] for k in ('n', 'positives', 'pooled', 'rtmw_diff_ci', 'rtmw_knee_angle', 'rtmw_recall_top20', 'rtmw_recall_top20_score', 'drop_group_auroc', 'coefficients')}, ensure_ascii=False, indent=1, default=float))
    print(json.dumps(res["per_model"], indent=1, default=float)); print(json.dumps(res["rtmw_risk_coverage"], indent=1, default=float))


if __name__ == '__main__':
    main()
