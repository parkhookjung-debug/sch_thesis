"""v100 step 4 (DEVELOPMENT ONLY - YouTube 25 groups of the 28-group set; G71-G80 never read here):
label-free identity re-anchoring for the v90 tracker (method ① once-mode).
Idea: appearance re-identification - each dense RTMO detection gets an HSV colour histogram of its torso (shoulder-hip polygon,
fallback upper half of the box). Each athlete keeps an appearance template (initialised at the pick, updated by EMA 0.1 only in
'clean' frames where the two tracked boxes overlap < 0.3). The tracking cost gets + W * Bhattacharyya distance(template, detection).
W is chosen on the development set (grid 0 / 0.5 / 1 / 2) - so the dev numbers are optimistic; validation needs new groups.
Actions (.venv): features | eval
Outputs: data/derived/two_athlete/followup2_v100/appearance/dev/<g>.json, followup2_v100/dev_identity.json"""
import collections
import json
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parent.parent
D = ROOT/'data/derived/two_athlete'
F = D/'followup2_v100'
APP = F/'appearance/dev'
TORSO = (5, 6, 12, 11)
EMA, CLEAN_IOU = 0.1, 0.3
GRID = (0.0, 0.5, 1.0, 2.0)


def hist(bgr, det):
    H, W = bgr.shape[:2]
    pts = [det['xy'][i] for i in TORSO if det['kpt_scores'][i] >= 0.3]
    mask = np.zeros((H, W), np.uint8)
    if len(pts) >= 3: cv2.fillPoly(mask, [np.array(pts, np.int32)], 255)
    if mask.sum() < 255 * 50:
        x1, y1, x2, y2 = [int(v) for v in det['box']]; mask[:] = 0; mask[max(0, y1):max(0, y1 + (y2 - y1) // 2), max(0, x1):max(0, x2)] = 255
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], mask, [16, 4], [0, 180, 0, 256]).ravel()
    return (h / h.sum()).tolist() if h.sum() > 0 else None


def features():
    APP.mkdir(parents=True, exist_ok=True)
    for dp in sorted((D/'track_v90/dense').glob('G*.json')):
        dd = json.loads(dp.read_text(encoding='utf-8')); g = dd['group']
        if (APP/f'{g}.json').exists(): continue
        video = json.loads((D/'eval_keyframes_v79/packets'/g/'packet_v79.json').read_text(encoding='utf-8'))['video_path']
        byi = {f['frame']: f for f in dd['frames']}; want = sorted(byi)
        cap = cv2.VideoCapture(video); cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, want[0] - 60)); idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES)); out = {}
        while idx <= want[-1]:
            ok, bgr = cap.read()
            if not ok: break
            if idx in byi: out[idx] = [hist(bgr, p) for p in byi[idx]['people']]
            idx += 1
        cap.release()
        (APP/f'{g}.json').write_text(json.dumps({str(k): v for k, v in out.items()}), encoding='utf-8'); print(g, len(out), flush=True)


def bhatt(a, b):
    if a is None or b is None: return 0.5
    return float(np.sqrt(max(0.0, 1 - np.sum(np.sqrt(np.asarray(a) * np.asarray(b))))))


def make_step(T, ev, W, feat_lookup, templates):
    """T.step with the appearance term (athlete-specific template)."""
    import itertools
    def cost(aid, t, det):
        c = T.cost(t, det)
        if W: c += W * bhatt(templates.get(aid), feat_lookup(det))
        return c
    def step(tracks, people):
        best, bc = {}, float('inf'); opts = [None] + list(range(len(people)))
        for i, j in itertools.product(opts, opts):
            if i is not None and i == j: continue
            pair = {'A': i, 'B': j}; c = 0.0
            for aid, k in pair.items():
                if tracks.get(aid) is None: c += 0 if k is None else 5; continue
                c += T.GATE if k is None else cost(aid, tracks[aid], people[k])
            if c < bc: best, bc = pair, c
        new = {}
        for aid, k in best.items():
            if k is not None and tracks.get(aid) is not None and cost(aid, tracks[aid], people[k]) <= T.GATE + W: new[aid] = dict(people[k], coast=0)
            else: new[aid] = dict(tracks[aid], coast=tracks[aid].get('coast', 0) + 1) if tracks.get(aid) else None
        # template init / clean-frame EMA update
        boxes = {a: (new[a]['box'] if new.get(a) and new[a].get('coast', 1) == 0 else None) for a in 'AB'}
        clean = not (boxes['A'] and boxes['B'] and ev.iou(boxes['A'], boxes['B']) >= CLEAN_IOU)
        for a in 'AB':
            if not boxes[a]: continue
            f = feat_lookup(new[a])
            if f is None: continue
            if a not in templates: templates[a] = np.asarray(f)
            elif clean: templates[a] = (1 - EMA) * templates[a] + EMA * np.asarray(f)
        return new
    return step


def evaluate():
    import eval_v77 as ev, eval_v78 as e8, eval_v79 as e9, track_link_v90 as T, eval_v97_candidates as C, box_fix_v88 as BF
    sys.stdout.reconfigure(encoding='utf-8')
    meta, ann, preds, cfg = C.load('dev')
    cats = {}
    with (D/'link_diag_v90/rows.csv').open(encoding='utf-8') as fh:
        import csv
        for r in csv.DictReader(fh): cats[(r['group'], int(r['frame']), r['athlete'])] = r['category']
    orig_step = T.step; res = {}; rows_by = {}
    feats = {g: {int(k): v for k, v in json.loads((APP/f'{g}.json').read_text(encoding='utf-8')).items()} for g in cfg['groups']}
    for W in GRID:
        out_l, out_t = {}, {}
        for g in cfg['groups']:
            dd = {f['frame']: f for f in json.loads((cfg['dense']/f'{g}.json').read_text(encoding='utf-8'))['frames']}
            box2f = {}
            for idx, fr_ in dd.items():
                for p, h in zip(fr_['people'], feats[g].get(idx, [])): box2f[tuple(round(v, 2) for v in p['box'])] = h
            lookup = lambda det, box2f=box2f: box2f.get(tuple(round(v, 2) for v in det['box'])) if det else None
            templates = {}
            T.step = make_step(T, ev, W, lookup, templates)
            try:
                with e9.with_hips():
                    fr = {f['source_frame_index']: f for f in ann[g]['frames'] if f['review_status'] == 'complete'}
                    pred = {i: preds[('rtmo_rtmw', gg, i)] for (m, gg, i) in preds if m == 'rtmo_rtmw' and gg == g}
                    once, *_ = C.run_once(g, fr, pred, cfg)
                    for k, o in once.items():
                        out_l[(g, k)] = (o['legs'], {'A': 0, 'B': 1}); out_t[(g, k)] = (pred[k], o['link'])
            finally:
                T.step = orig_step
        for name, o in ((f'①L W={W}', out_l), (f'①T W={W}', out_t)):
            rows, kn, okk = C.score_method(ann, o, cats); rows_by[name] = rows; res[name] = C.summary(rows, kn, okk)
    # baseline on the same keyframes
    out_b = {}
    with e9.with_hips():
        for (g, k) in {key for key in out_l}:
            f = next(x for x in ann[g]['frames'] if x['source_frame_index'] == k); P = preds[('rtmo_rtmw', g, k)]
            out_b[(g, k)] = (P, ev.match_athletes(C.boxes_of(f), P))
    rows, kn, okk = C.score_method(ann, out_b, cats); rows_by['B0'] = rows; res['B0'] = C.summary(rows, kn, okk)
    for n in res:
        res[n]['vs_B0'] = C.paired_boot(rows_by[n], rows_by['B0']); res[n]['vs_W0'] = C.paired_boot(rows_by[n], rows_by[n.split('W=')[0] + 'W=0.0']) if 'W=' in n else None
    (F/'dev_identity.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
    for n, s in res.items():
        print(f"{n:12s} acc={s['accuracy']:.3f} opp={s['opponent']} miss={s['missing']} vsB0 dAcc={s['vs_B0']['acc_diff'][0]*100:+.1f}..{s['vs_B0']['acc_diff'][1]*100:+.1f} "
              f"dOpp={s['vs_B0']['opp_rate_diff'][0]*100:+.1f}..{s['vs_B0']['opp_rate_diff'][1]*100:+.1f}" + (f" vsW0 dAcc={s['vs_W0']['acc_diff'][0]*100:+.1f}..{s['vs_W0']['acc_diff'][1]*100:+.1f}" if s.get('vs_W0') else ''))


if __name__ == '__main__':
    {'features': features, 'eval': evaluate}[sys.argv[1]]()
