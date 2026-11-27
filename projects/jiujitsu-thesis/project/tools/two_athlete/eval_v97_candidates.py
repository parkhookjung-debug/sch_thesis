"""v97 candidates A-C (+ combinations) vs the RTMW baseline, rules fixed in docs/nolabel_protocol_v97.md (.venv).
Usage: eval_v97_candidates.py dev|harmony
dev     = E1: YouTube 25 groups, annotated keyframes after each group's first (v88 merged human labels); E2 (all 174 frames) for
          frame-only methods (B1).
harmony = Harmony4D test 25 sequences cam01, keyframes 2-10 (publisher SMPL 2D = reference pseudo-GT; knees+ankles primary).
Every method outputs, per evaluated keyframe, a list of instances + an athlete->instance link; all are scored by the v88 rule
(eval_v77.score_frame via track_link_v90.score_link; @0.05, hips/knees/ankles, unordered within athlete).
Output: data/derived/two_athlete/nolabel_v97/candidates_<dataset>.json"""
import collections
import csv
import itertools
import json
import math
from pathlib import Path
import random
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_v77 as ev
import eval_v78 as e8
import eval_v79 as e9
import eval_v91_oks as O
import eval_v92_warn as W
import box_fix_v88 as BF
import track_link_v90 as T
import track_leg_v90 as L

D = T.D
V97 = D/'nolabel_v97'
SMIN = 0.3
COV_MIN, DUP = 0.5, 0.05          # A1/A2 mask coverage, A2 duplicate-leg distance (fraction of mask-box diagonal)
B_RADIUS = 0.10                   # B: other-model joint must lie within 10% of the anchor athlete's box diagonal
MED_HALF = 2                      # C1: 2 dense frames before/after (5 samples)
OE = dict(min_cutoff=1.0, beta=0.007, d_cutoff=1.0)   # C2 One-Euro (Casiez et al. 2012 recommended starting values)
N_BOOT = 1000


# ---------------- data ----------------
def load(dataset):
    if dataset == 'dev':
        meta, ann, preds = W.load()
        cfg = dict(dense=T.DENSE, dense_rtmw=L.RTMW, groups=sorted(p.stem for p in T.DENSE.glob('G*.json')))
    else:
        ann = e8.load_slot(D/'harmony_external_v82/annotations', 1)
        meta = {g: dict(condition='harmony_' + g[1:3].lower()) for g in ann}
        preds = {}
        for m in W.MODELS:
            for g in ann:
                for f in e9.add_hips(json.loads((D/'eval_inference_h82'/m/f'{g}.json').read_text(encoding='utf-8')))['frames']:
                    preds[(m, g, f['source_frame_index'])] = f['people']
        hd = V97/'harmony'
        cfg = dict(dense=hd/'dense', dense_rtmw=hd/'dense_rtmw', groups=sorted(p.stem for p in (hd/'dense').glob('*.json')))
    return meta, ann, preds, cfg


def boxes_of(frame):
    return {a['athlete_id']: (a['body_box'] if a['identity_visibility'] == 'identifiable' else None) for a in frame['athletes']}


# ---------------- once-tracking with leg slots + trajectories ----------------
def run_once(g, fr, pred, cfg):
    """A/B picked once at the first keyframe, then body tracks + leg slots through every dense frame (as eval_v94 contexts_once).
    Returns per evaluated keyframe: link, legs-synthetic instances, keyframe leg picks, slot trajectories."""
    dd = json.loads((cfg['dense']/f'{g}.json').read_text(encoding='utf-8'))
    byl = {f['frame']: f for f in json.loads((cfg['dense_rtmw']/f'{g}.json').read_text(encoding='utf-8'))['frames']}
    byi = {f['frame']: f for f in dd['frames']}; order = sorted(byi); keys = [k for k in dd['annotated'] if k in byi and k in fr]
    k0 = keys[0]; evals = set(keys[1:])
    pair = T.click_pair(fr[k0], pred[k0]); tracks = T.init_tracks(fr[k0], pred[k0], byi[k0]['people']); slots = {}
    for aid in 'AB':
        if pair[aid] is not None:
            l1, l2 = L.legs_of(pred[k0][pair[aid]]['lower']); slots[aid + '1'], slots[aid + '2'] = l1, l2
    traj = []; out = {}
    from eval_v94_longtrack import anchors_scale
    for idx in order:
        if idx <= k0: continue
        tracks = T.step(tracks, byi[idx]['people'])
        if idx in evals:
            anc, scale = anchors_scale(tracks, byi, byl, idx)
            cands = [l for p in pred[idx] for l in L.legs_of(p['lower'])]
            pick = L.assign(slots, cands, anc, scale); final = {s: cands[j] for s, j in pick.items()}
            bx = {aid: (tracks[aid]['box'] if tracks.get(aid) else [0, 0, 1, 1]) for aid in 'AB'}
            out[idx] = dict(link=T.link_from_tracks(tracks, pred[idx]), final=final, boxes=bx, fps=dd['fps'],
                            legs=[L.to_instance(final, 'A', bx['A']), L.to_instance(final, 'B', bx['B'])])
        legs = byl.get(idx, {}).get('legs') or []
        dc = [l for d in legs for l in L.legs_of(d)]
        anc, scale = anchors_scale(tracks, byi, byl, idx)
        slots = L.update(slots, L.assign(slots, dc, anc, scale), dc)
        snap = dict(slots)
        if idx in out: snap.update(out[idx]['final'])          # the keyframe value of a slot = its keyframe pick
        traj.append((idx, snap))
    return out, traj, keys, order, byi, byl


def run_reinit(g, fr, pred, cfg):
    dd = json.loads((cfg['dense']/f'{g}.json').read_text(encoding='utf-8'))
    byl = {f['frame']: f for f in json.loads((cfg['dense_rtmw']/f'{g}.json').read_text(encoding='utf-8'))['frames']}
    byi = {f['frame']: f for f in dd['frames']}; order = sorted(byi); keys = [k for k in dd['annotated'] if k in byi and k in fr]
    out = {}
    for n, k in enumerate(keys):
        if n == 0: continue
        t = T.run_track(byi, order, keys[n - 1], k, fr[keys[n - 1]], pred[keys[n - 1]])
        out[k] = dict(link=T.link_from_tracks(t, pred[k]), legs=L.run_window(byi, byl, order, keys[n - 1], k, fr[keys[n - 1]], pred[keys[n - 1]], pred[k]))
    return out


# ---------------- C: smoothing of slot trajectories ----------------
def smooth_median(traj, k, final):
    pos = [i for i, (idx, _) in enumerate(traj) if idx == k][0]
    win = traj[max(0, pos - MED_HALF): pos + MED_HALF + 1]; new = {}
    for s, leg in final.items():
        legs = []
        for j in range(3):
            if leg[j] is None: legs.append(None); continue
            pts = [w[1][s][j] for w in win if w[1].get(s) and w[1][s][j] is not None]
            legs.append([float(np.median([p[0] for p in pts])), float(np.median([p[1] for p in pts]))])
        new[s] = tuple(legs)
    return new


class OneEuro:
    def __init__(self, min_cutoff, beta, d_cutoff): self.mc, self.b, self.dc, self.x, self.dx = min_cutoff, beta, d_cutoff, None, 0.0
    @staticmethod
    def a(cut, dt): r = 2 * math.pi * cut * dt; return r / (r + 1)
    def __call__(self, x, dt):
        if self.x is None: self.x = x; return x
        dx = (x - self.x) / dt; self.dx = self.dx + self.a(self.dc, dt) * (dx - self.dx)
        cut = self.mc + self.b * abs(self.dx); self.x = self.x + self.a(cut, dt) * (x - self.x); return self.x


def smooth_oneeuro(traj, k, final, fps):
    new = {}
    for s, leg in final.items():
        legs = []
        for j in range(3):
            if leg[j] is None: legs.append(None); continue
            fx, fy = OneEuro(**OE), OneEuro(**OE); last = None; v = None
            for idx, snap in traj:
                if idx > k: break
                p = snap.get(s)[j] if snap.get(s) else None
                if p is None: continue
                dt = (idx - last) / fps if last is not None else 1.0 / fps
                v = [fx(p[0], dt), fy(p[1], dt)]; last = idx
            legs.append(v)
        new[s] = tuple(legs)
    return new


def legs_instances(final, boxes):
    return [L.to_instance(final, 'A', boxes['A']), L.to_instance(final, 'B', boxes['B'])]


# ---------------- A: masks ----------------
def load_mask(root, g, k):
    p = root/g/f'kf_{k:05d}.png'
    return cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) if p.exists() else None


def inside(lab, xy, val):
    x, y = int(round(xy[0])), int(round(xy[1]))
    return 0 <= y < lab.shape[0] and 0 <= x < lab.shape[1] and lab[y, x] == val


def mask_box(lab, val):
    ys, xs = np.nonzero(lab == val)
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)] if len(xs) else None


def mask_link(lab, P):
    cov = {}
    for k, p in enumerate(P):
        pts = [xy for xy, s in zip(p['xy'][:17], p['scores'][:17]) if s >= SMIN]
        for aid, val in (('A', 1), ('B', 2)):
            cov[aid, k] = sum(inside(lab, xy, val) for xy in pts) / len(pts) if pts else 0.0
    best, bv = {'A': None, 'B': None}, -1
    opts = [None] + list(range(len(P)))
    for i, j in itertools.product(opts, opts):
        if i is not None and i == j: continue
        if (i is not None and cov['A', i] < COV_MIN) or (j is not None and cov['B', j] < COV_MIN): continue
        v = (cov['A', i] if i is not None else 0) + (cov['B', j] if j is not None else 0)
        if v > bv: best, bv = {'A': i, 'B': j}, v
    return best


def mask_legs(lab, P):
    legs = [(l, float(np.mean([p['lower'][n]['score'] for n in side])))
            for p in P for l, side in zip(L.legs_of(p['lower']), L.SIDES) if any(x is not None for x in l)]
    out = {}; boxes = {}
    cov = [{aid: sum(inside(lab, x, val) for x in l if x is not None) / sum(x is not None for x in l) for aid, val in (('A', 1), ('B', 2))} for l, _ in legs]
    for aid, val in (('A', 1), ('B', 2)):
        mb = mask_box(lab, val); boxes[aid] = mb or [0, 0, 1, 1]
        if mb is None: continue
        diag = ev.diag(mb); other = 'B' if aid == 'A' else 'A'
        cand = sorted((i for i in range(len(legs)) if cov[i][aid] >= COV_MIN and cov[i][aid] > cov[i][other]), key=lambda i: (-cov[i][aid], -legs[i][1]))
        chosen = []
        for i in cand:
            if len(chosen) == 2: break
            if any((L.leg_dist(legs[i][0], legs[c][0]) or 1e9) / diag <= DUP for c in chosen): continue
            chosen.append(i)
        for n, i in enumerate(chosen): out[f'{aid}{n + 1}'] = legs[i][0]
    return legs_instances(out, boxes)


# ---------------- B: multi-model consensus around anchors ----------------
def wmedian(v, w):
    o = np.argsort(v); v, w = np.asarray(v)[o], np.asarray(w)[o]; c = np.cumsum(w)
    return float(v[np.searchsorted(c, c[-1] / 2)])


def consensus(inst, key, preds):
    if inst is None: return None
    new = dict(inst, lower={n: dict(v) for n, v in inst['lower'].items()}); s = ev.diag(inst['box_xyxy'])
    for n, v in inst['lower'].items():
        if n not in W.JTYPE or v['score'] < SMIN: continue
        xs, ys, ws = [v['xy'][0]], [v['xy'][1]], [min(1.0, max(0.0, v['score']))]
        for m in W.MODELS:
            if m == 'rtmo_rtmw' or (m,) + key not in preds: continue
            c = [(q['lower'][nn]['xy'], q['lower'][nn]['score']) for q in preds[(m,) + key] for nn in W.JT[W.JTYPE[n]] if W.ok(q['lower'].get(nn))]
            if not c: continue
            xy, sc = min(c, key=lambda t: ev.dist(t[0], v['xy']))
            if ev.dist(xy, v['xy']) / s <= B_RADIUS: xs.append(xy[0]); ys.append(xy[1]); ws.append(min(1.0, max(1e-3, sc)))
        new['lower'][n] = dict(xy=[wmedian(xs, ws), wmedian(ys, ws)], score=v['score'])
    return new


def consensus_all(P, link, key, preds):
    """Consensus applied to the linked instances only (the others are left as they are)."""
    Q = list(P)
    for aid, k in link.items():
        if k is not None: Q[k] = consensus(P[k], key, preds)
    return Q


# ---------------- scoring ----------------
def knee(frame, P, link, thr=0.05):
    out = []
    ath = {a['athlete_id']: a for a in frame['athletes']}; bx = boxes_of(frame)
    for aid, a in ath.items():
        if bx[aid] is None: continue
        other = 'B' if aid == 'A' else 'A'; s = ev.diag(bx[aid])
        opp = [p['xy'] for p in ath[other]['keypoints'].values() if p['xy'] is not None] if bx[other] else []
        own = P[link[aid]] if link.get(aid) is not None else None
        for side in ('left', 'right'):
            gt = e9.chain(a['keypoints'], side)
            if any(p['xy'] is None or p['occlusion'] not in e9.OCC_RANK for p in gt): continue
            gang = e9.angle(*[p['xy'] for p in gt])
            if gang is None: continue
            rec = dict(available=False, opp=False, err=None)
            if own is not None:
                best = None
                for ps in (('left', 'right') if a['lr_uncertain'] else (side,)):
                    pj = [own['lower'].get(f'{ps}_{j}') for j in ('hip', 'knee', 'ankle')]
                    if any(q is None or q['score'] < ev.SCORE_MIN for q in pj): continue
                    c = sum(ev.dist(q['xy'], p['xy']) for q, p in zip(pj, gt))
                    if best is None or c < best[0]: best = (c, pj)
                if best:
                    pang = e9.angle(*[q['xy'] for q in best[1]])
                    if pang is not None:
                        rec = dict(available=True, err=abs(pang - gang), opp=any(any(ev.dist(q['xy'], o) / s <= thr for o in opp) and ev.dist(q['xy'], p['xy']) / s > thr for q, p in zip(best[1], gt)))
            out.append(rec)
    return out


def oks_rows(frame, P, link):
    gts = O.gt_instances(frame); r = []
    for aid, gt in gts.items():
        k = link.get(aid)
        r.append(O.oks(gt, P[k], 1.0) if k is not None else 0.0)
    return r


def score_link_thr(frame, P, link, thr):
    orig = ev.match_athletes
    try:
        ev.match_athletes = lambda boxes, p: dict(link)
        rows = ev.score_frame(frame, P, thr)
    finally:
        ev.match_athletes = orig
    return [r for r in rows if r['outcome'] != 'undecidable']


def score_method(ann, outputs, cats):
    """outputs: {(g,k): (P, link)} -> per-joint rows (+ knee, oks)."""
    rows, kn, ok = [], [], []
    with e9.with_hips():
        for (g, k), (P, link) in outputs.items():
            f = next(x for x in ann[g]['frames'] if x['source_frame_index'] == k)
            r10 = score_link_thr(f, P, link, 0.10)
            for r, q in zip(T.score_link(f, P, link), r10):
                rows.append(dict(r, group=g, frame=k, cat=cats.get((g, k, r['athlete']), 'ok'), correct10=q['outcome'] == 'correct'))
            kn += [dict(x, group=g) for x in knee(f, P, link)]
            ok += [dict(oks=v, group=g) for v in oks_rows(f, P, link)]
    return rows, kn, ok


def summary(rows, kn, ok):
    c = collections.Counter(r['outcome'] for r in rows); n = len(rows)
    av = [x for x in kn if x['available']]
    s = dict(n=n, accuracy=c['correct'] / n if n else None, opponent=c['opponent_swap'], opponent_rate=c['opponent_swap'] / n if n else None,
             drift=c['position_drift'], missing=c['missing'],
             acc10=sum(r['correct10'] for r in rows) / n if n else None,
             by_occ={lv: (lambda sub: dict(n=len(sub), accuracy=sum(r['outcome'] == 'correct' for r in sub) / len(sub) if sub else None))([r for r in rows if r['occlusion'] == lv]) for lv in ('L0', 'L1', 'L2')},
             swap_by_cat=dict(collections.Counter(r['cat'] for r in rows if r['outcome'] == 'opponent_swap')),
             knee=dict(n=len(kn), available=len(av), median_err=float(np.median([x['err'] for x in av])) if av else None,
                       opp_share=float(np.mean([x['opp'] for x in av])) if av else None),
             oks=dict(n=len(ok), mean=float(np.mean([x['oks'] for x in ok])) if ok else None, pass50=float(np.mean([x['oks'] >= 0.5 for x in ok])) if ok else None,
                      pass75=float(np.mean([x['oks'] >= 0.75 for x in ok])) if ok else None))
    ka = [r for r in rows if r['joint_type'] in ('knee', 'ankle')]
    s['knee_ankle'] = dict(n=len(ka), accuracy=sum(r['outcome'] == 'correct' for r in ka) / len(ka) if ka else None,
                           opponent=sum(r['outcome'] == 'opponent_swap' for r in ka), opponent_rate=sum(r['outcome'] == 'opponent_swap' for r in ka) / len(ka) if ka else None)
    return s


def paired_boot(rows_m, rows_b, seed=97, ka=False):
    def agg(rows):
        by = collections.defaultdict(lambda: [0, 0, 0])
        for r in rows:
            if ka and r['joint_type'] not in ('knee', 'ankle'): continue
            v = by[r['group']]; v[0] += r['outcome'] == 'correct'; v[1] += r['outcome'] == 'opponent_swap'; v[2] += 1
        return by
    A, B = agg(rows_m), agg(rows_b); gs = sorted(set(A) | set(B)); rng = random.Random(seed); da, do = [], []
    for _ in range(N_BOOT):
        s = [rng.choice(gs) for _ in gs]
        a = [sum(A[g][i] for g in s) for i in range(3)]; b = [sum(B[g][i] for g in s) for i in range(3)]
        if a[2] and b[2]: da.append(a[0] / a[2] - b[0] / b[2]); do.append(a[1] / a[2] - b[1] / b[2])
    q = lambda v: [float(np.quantile(v, .025)), float(np.quantile(v, .975))]
    return dict(acc_diff=q(da), opp_rate_diff=q(do))


# ---------------- main ----------------
def main():
    sys.stdout.reconfigure(encoding='utf-8')
    dataset = sys.argv[1]
    meta, ann, preds, cfg = load(dataset)
    cats = {}
    if dataset == 'dev':
        with (D/'link_diag_v90/rows.csv').open(encoding='utf-8') as fh:
            for r in csv.DictReader(fh): cats[(r['group'], int(r['frame']), r['athlete'])] = r['category']
    M = collections.defaultdict(dict)
    rw = lambda key: preds[('rtmo_rtmw',) + key]
    mask_roots = {'gate': V97/'sam2_gate'/dataset, 'nogate': V97/'sam2_nogate'/dataset, 'box': V97/'sam2_box'/dataset}
    mi_roots = {'gate': V97/'maskinput_gate'/dataset, 'box': V97/'maskinput_box'/dataset}
    with e9.with_hips():
        for g in cfg['groups']:
            fr = {f['source_frame_index']: f for f in ann[g]['frames'] if f['review_status'] == 'complete'}
            pred = {i: preds[('rtmo_rtmw', gg, i)] for (m, gg, i) in preds if m == 'rtmo_rtmw' and gg == g}
            once, traj, keys, order, byi, byl = run_once(g, fr, pred, cfg)
            rein = run_reinit(g, fr, pred, cfg)
            for k in keys[1:]:
                key = (g, k); P = rw(key); f = fr[k]
                base_link = ev.match_athletes(boxes_of(f), P)
                M['base'][key] = (P, base_link)
                M['oracle'][key] = (P, T.oracle_pair(f, P))
                M['trk_reinit'][key] = (P, rein[k]['link'])
                M['legs_reinit'][key] = (rein[k]['legs'], {'A': 0, 'B': 1})
                o = once[k]
                M['trk_once'][key] = (P, o['link'])
                M['legs_once'][key] = (o['legs'], {'A': 0, 'B': 1})
                M['B1_base'][key] = (consensus_all(P, base_link, key, preds), base_link)
                M['B2_legs_once'][key] = ([consensus(x, key, preds) for x in o['legs']], {'A': 0, 'B': 1})
                c1 = legs_instances(smooth_median(traj, k, o['final']), o['boxes']); c2 = legs_instances(smooth_oneeuro(traj, k, o['final'], o['fps']), o['boxes'])
                M['C1_median'][key] = (c1, {'A': 0, 'B': 1}); M['C2_oneeuro'][key] = (c2, {'A': 0, 'B': 1})
                M['B2C1'][key] = ([consensus(x, key, preds) for x in c1], {'A': 0, 'B': 1})
                for tag, root in mask_roots.items():
                    lab = load_mask(root, g, k)
                    if lab is None: continue
                    M[f'A1_{tag}'][key] = (P, mask_link(lab, P))
                    a2 = mask_legs(lab, P)
                    M[f'A2_{tag}'][key] = (a2, {'A': 0, 'B': 1})
                    M[f'A2B_{tag}'][key] = ([consensus(x, key, preds) for x in a2], {'A': 0, 'B': 1})
                for tag, root in mi_roots.items():
                    p = root/f'{g}.json'
                    if p.exists():
                        mi = {fr_['source_frame_index']: fr_['people'] for fr_ in e9.add_hips(json.loads(p.read_text(encoding='utf-8')))['frames']}
                        if k in mi: M[f'A3_{tag}'][key] = (mi[k], {'A': 0, 'B': 1})          # always [A, B]; a missing athlete = all-zero scores
                        if k in mi: M[f'A3B_{tag}'][key] = ([consensus(x, key, preds) for x in mi[k]], {'A': 0, 'B': 1})   # exploratory combination
            print(g, 'done', flush=True)
    res = dict(dataset=dataset, protocol_sha256=(V97/'protocol_sha256.txt').read_text(encoding='utf-8').split()[0], methods={})
    scored = {}
    for name, out in M.items():
        scored[name] = score_method(ann, out, cats)
    keysets = {name: set(out) for name, out in M.items()}
    for name, (rows, kn, ok) in scored.items():
        common = keysets[name] & keysets['base']
        rb = [r for r in scored['base'][0] if (r['group'], r['frame']) in common]
        rm = [r for r in rows if (r['group'], r['frame']) in common]
        res['methods'][name] = dict(frames=len(keysets[name]), summary=summary(rows, kn, ok), vs_base=paired_boot(rm, rb),
                                    vs_base_knee_ankle=paired_boot(rm, rb, ka=True), complete=keysets[name] == keysets['base'])
    if dataset == 'dev':   # E2: frame-only consensus on all 174 frames
        out_b, out_b1 = {}, {}
        for g, review in ann.items():
            for f in review['frames']:
                if f['review_status'] != 'complete': continue
                key = (g, f['source_frame_index']); P = rw(key)
                with e9.with_hips(): link = ev.match_athletes(boxes_of(f), P)
                out_b[key] = (P, link); out_b1[key] = (consensus_all(P, link, key, preds), link)
        cats_all = cats
        sb, s1 = score_method(ann, out_b, cats_all), score_method(ann, out_b1, cats_all)
        res['E2'] = dict(base=summary(*sb), B1=summary(*s1), B1_vs_base=paired_boot(s1[0], sb[0]))
    (V97/f'candidates_{dataset}.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
    for name, v in res['methods'].items():
        s = v['summary']; b = v['vs_base']
        print(f"{name:14s} n={s['n']:5d} acc={s['accuracy']:.3f} opp={s['opponent']:4d} ({s['opponent_rate']:.3f}) dAcc={b['acc_diff'][0]:+.3f}..{b['acc_diff'][1]:+.3f} "
              f"dOpp={b['opp_rate_diff'][0]:+.3f}..{b['opp_rate_diff'][1]:+.3f} KA acc={s['knee_ankle']['accuracy']:.3f} knee_opp={s['knee']['opp_share']}")


if __name__ == '__main__':
    main()
