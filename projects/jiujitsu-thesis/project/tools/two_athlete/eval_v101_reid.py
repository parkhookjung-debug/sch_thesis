"""v101 method R (development): keyframe-wise re-identification without dense tracking.
At the pick keyframe the one-time pick (click_pair) gives A/B instances; their torso colour histograms (v100 definition, from the
keyframe image and the RTMW body keypoints) become fixed templates. At every later keyframe, the RTMW instance pair (i, j), i != j,
minimising  bhatt(T_A, i) + bhatt(T_B, j) + Q * [i, j not in contact]  is linked to (A, B); an athlete whose best distance > TAU
is left unlinked (counted as missing). Q, TAU fixed a priori (Q = 0.5, TAU = 0.6); grid only over the histogram region
(torso vs whole box) on the development data. Variant R+L: the linked instances' legs are used as is (no leg reassignment).
Usage: eval_v101_reid.py grid | apply <dataset> <region>
Output: followup3_v101/reid_grid.json, reid_apply_<dataset>.json"""
import itertools
import json
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_v100_dev_identity as I
import eval_v101_method as M

ROOT = HERE.parent.parent
D = ROOT/'data/derived/two_athlete'
F = M.F
Q, TAU = 0.5, 0.6
PACK = {'dev': D/'eval_keyframes_v79/packets', 'holdout': D/'holdout_v96/packets', 'harmony': D/'eval_keyframes_h82/packets', 'new': D/'holdout_v101/packets'}


def hist_inst(bgr, inst, region):
    det = dict(xy=inst['xy'][:17], kpt_scores=inst['scores'][:17], box=inst['box_xyxy'])
    if region == 'torso': return I.hist(bgr, det)
    H, W = bgr.shape[:2]; x1, y1, x2, y2 = [int(v) for v in inst['box_xyxy']]
    mask = np.zeros((H, W), np.uint8); mask[max(0, y1):max(0, y2), max(0, x1):max(0, x2)] = 255
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV); h = cv2.calcHist([hsv], [0, 1], mask, [16, 4], [0, 180, 0, 256]).ravel()
    return (h / h.sum()).tolist() if h.sum() else None


def contact(ev, a, b):
    if ev.iou(a['box_xyxy'], b['box_xyxy']) > 0: return True
    cx = lambda bb: ((bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2)
    return ev.dist(cx(a['box_xyxy']), cx(b['box_xyxy'])) <= (ev.diag(a['box_xyxy']) + ev.diag(b['box_xyxy'])) / 2


def run(ds, region, data=None):
    import eval_v77 as ev, eval_v79 as e9, track_link_v90 as T, eval_v97_candidates as C
    ann, rt, cfg, cats, _ = data or M.load(ds)
    out_r, out_b = {}, {}
    for g in cfg['groups']:
        fr = {f['source_frame_index']: f for f in ann[g]['frames'] if f['review_status'] == 'complete'}
        pred = rt(g); keys = sorted(k for k in fr if k in pred)
        img = lambda k: cv2.imdecode(np.fromfile(PACK[ds]/g/'frames'/f'{k:05d}.png', np.uint8), cv2.IMREAD_COLOR)
        with e9.with_hips():
            pick = T.click_pair(fr[keys[0]], pred[keys[0]])
        im0 = img(keys[0]); tmpl = {a: (hist_inst(im0, pred[keys[0]][k], region) if k is not None else None) for a, k in pick.items()}
        for k in keys[1:]:
            P = pred[k]; im = img(k); hs = [hist_inst(im, p, region) for p in P]
            best, bc = {'A': None, 'B': None}, float('inf')
            for i, j in itertools.product([None] + list(range(len(P))), repeat=2):
                if i is not None and i == j: continue
                c = 0.0
                for a, x in (('A', i), ('B', j)):
                    if tmpl[a] is None: c += 0 if x is None else 9; continue
                    c += TAU if x is None else I.bhatt(tmpl[a], hs[x])
                if i is not None and j is not None and not contact(ev, P[i], P[j]): c += Q
                if c < bc: best, bc = {'A': i, 'B': j}, c
            out_r[(g, k)] = (P, best)
            with e9.with_hips(): out_b[(g, k)] = (P, ev.match_athletes(C.boxes_of(fr[k]), P))
    res, rows_by = {}, {}
    with e9.with_hips():
        for name, o in (('B0', out_b), ('R', out_r)):
            rows, kn, okk = C.score_method(ann, o, cats); rows_by[name] = rows; res[name] = C.summary(rows, kn, okk)
    res['R']['vs_B0'] = C.paired_boot(rows_by['R'], rows_by['B0'])
    return res, rows_by


def grid():
    sys.stdout.reconfigure(encoding='utf-8'); out = {}
    for region in ('torso', 'box'):
        out[region] = {}
        for ds in ('dev', 'holdout'):
            r, _ = run(ds, region); out[region][ds] = r
            print(region, ds, f"B0 {r['B0']['accuracy']:.3f}  R {r['R']['accuracy']:.3f} opp {r['R']['opponent']} miss {r['R']['missing']} dAcc {r['R']['vs_B0']['acc_diff']}", flush=True)
    best = max(out, key=lambda k: np.mean([out[k][ds]['R']['accuracy'] for ds in ('dev', 'holdout')]))
    (F/'reid_grid.json').write_text(json.dumps(dict(results=out, best=best, Q=Q, TAU=TAU), ensure_ascii=False, indent=1, default=float), encoding='utf-8'); print('best', best)


def apply(ds, region):
    sys.stdout.reconfigure(encoding='utf-8'); r, _ = run(ds, region)
    (F/f'reid_apply_{ds}.json').write_text(json.dumps(dict(region=region, results=r), ensure_ascii=False, indent=1, default=float), encoding='utf-8')
    for n, s in r.items(): print(n, f"acc={s['accuracy']:.3f} KA={s['knee_ankle']['accuracy']:.3f} opp={s['opponent']} miss={s['missing']}", s.get('vs_B0'))


if __name__ == '__main__':
    if sys.argv[1] == 'grid': grid()
    else: apply(sys.argv[2], sys.argv[3])
