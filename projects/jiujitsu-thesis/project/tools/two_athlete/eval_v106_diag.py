"""v106 diagnosis (.venv, EXPLORATORY, development data only, labels used for diagnosis only - not for tuning):
why "2번안" (manual first-frame pick simulated with pick-frame human boxes + DAM4SAM + plan A) dropped on the 25 dev groups.
Per group: accuracy A vs 2번안, opponent swaps by joint type / occlusion level; start-mask quality at the pick frame
(share of the opponent's labelled joints inside the athlete's mask, mask IoU with the athlete's / opponent's body box) for both
initialisations; pick box vs RTMW instance box; activity (demo / live) and A-B torso colour distance at the pick frame.
Output: followup7_v106/diag.json (+ printed tables)"""
import collections
import json
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_v101_method as M
import eval_v103_score as V3
import eval_v101_reid as RE
import eval_v100_dev_identity as I

D = M.D
F7 = D/'followup7_v106'
SRC = {'A': (D/'followup5_v103/D', D/'followup4_v102/dam4sam', D/'nolabel_v97/prompts'), 'P2': (F7/'pose/D', F7/'dam4sam', F7/'prompts')}


def lab_of(p):
    l = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    return l


def inside(m, xy):
    x, y = int(xy[0]), int(xy[1])
    return 0 <= y < m.shape[0] and 0 <= x < m.shape[1] and bool(m[y, x])


def box_iou_mask(m, box):
    import eval_v77 as ev
    ys, xs = np.nonzero(m)
    if not len(xs) or box is None: return None
    return ev.iou([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], box)


def main():
    import eval_v77 as ev, eval_v79 as e9, eval_v97_candidates as C
    sys.stdout.reconfigure(encoding='utf-8')
    meta, _, _, _ = C.load('dev')
    data = M.load('dev'); ann, rt, cfg, cats, _ = data
    res, rows_by = M.run('dev', 1.0, 0.5, data)
    base_keys = {(r['group'], r['frame']) for r in rows_by['B1']}
    rows = {}
    for name, (pose_root, _, _) in SRC.items():
        o = {}
        for g in cfg['groups']:
            for k, rec in json.loads((pose_root/'dev'/f'{g}.json').read_text(encoding='utf-8'))['frames'].items():
                if (g, int(k)) in base_keys: o[(g, int(k))] = ([V3.inst(rec.get('A'), False), V3.inst(rec.get('B'), False)], {'A': 0, 'B': 1})
        rows[name] = C.score_method(ann, o, cats)[0]
    per_group = {}
    for g in cfg['groups']:
        pg = {}
        for name in rows:
            rr = [r for r in rows[name] if r['group'] == g]
            pg[name] = dict(n=len(rr), acc=sum(r['outcome'] == 'correct' for r in rr) / len(rr) if rr else None,
                            opp=sum(r['outcome'] == 'opponent_swap' for r in rr), miss=sum(r['outcome'] == 'missing' for r in rr))
        # start-mask quality at the pick frame (both initialisations)
        doc = json.loads((F7/'prompts/dev'/f'{g}.json').read_text(encoding='utf-8')); k0 = doc['keyframes'][0]
        f0 = next(f for f in ann[g]['frames'] if f['source_frame_index'] == k0); ath = {a['athlete_id']: a for a in f0['athletes']}
        start = {}
        for name, (_, mroot, _) in SRC.items():
            p = mroot/'dev'/g/f'kf_{k0:05d}.png'
            if not p.exists(): start[name] = None; continue
            l = lab_of(p); s = {}
            for a, bit, o in (('A', 1, 'B'), ('B', 2, 'A')):
                m = (l & bit) > 0
                opp_pts = [kp['xy'] for kp in ath[o]['keypoints'].values() if kp.get('xy')]
                own_pts = [kp['xy'] for kp in ath[a]['keypoints'].values() if kp.get('xy')]
                s[a] = dict(area=int(m.sum()), opp_joints_inside=(sum(inside(m, q) for q in opp_pts) / len(opp_pts)) if opp_pts else None,
                            own_joints_inside=(sum(inside(m, q) for q in own_pts) / len(own_pts)) if own_pts else None,
                            iou_own_box=box_iou_mask(m, ath[a]['body_box']), iou_opp_box=box_iou_mask(m, ath[o]['body_box']))
            start[name] = s
        # pick boxes: plan A (RTMW instance box) vs 2번안 (human body box)
        pa = json.loads((D/'nolabel_v97/prompts/dev'/f'{g}.json').read_text(encoding='utf-8'))['pick_boxes']; pb = doc['pick_boxes']
        pick_iou = {a: (ev.iou(pa[a], pb[a]) if pa.get(a) and pb.get(a) else None) for a in 'AB'}
        ab_iou = ev.iou(pb['A'], pb['B']) if pb['A'] and pb['B'] else None
        # torso colour distance A-B at the pick frame (RTMW instances matched to the human boxes)
        pred0 = rt(g)[k0]
        with e9.with_hips(): link = ev.match_athletes(C.boxes_of(f0), pred0)
        img = cv2.imdecode(np.fromfile(RE.PACK['dev']/g/'frames'/f'{k0:05d}.png', np.uint8), cv2.IMREAD_COLOR)
        h = {a: (RE.hist_inst(img, pred0[link[a]], 'torso') if link.get(a) is not None else None) for a in 'AB'}
        colour = I.bhatt(h['A'], h['B']) if h['A'] is not None and h['B'] is not None else None
        per_group[g] = dict(score=pg, start=start, pick_box_iou_A_vs_P2=pick_iou, pick_AB_iou=ab_iou, colour_bhatt_AB=colour,
                            activity=meta.get(g, {}).get('activity'), condition=meta.get(g, {}).get('condition'))
    # opponent swaps by joint type / occlusion
    by = {}
    for name in rows:
        by[name] = dict(joint=dict(collections.Counter(r['joint_type'] for r in rows[name] if r['outcome'] == 'opponent_swap')),
                        occ=dict(collections.Counter(r['occlusion'] for r in rows[name] if r['outcome'] == 'opponent_swap')),
                        n_occ=dict(collections.Counter(r['occlusion'] for r in rows[name])))
    out = dict(per_group=per_group, opp_breakdown=by)
    (F7/'diag.json').write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
    # print
    print('group  nA  accA  accP2  d    oppA oppP2  startOppInside(A/P2)  ownInside(A/P2)  pickIoU  ABiou colour activity')
    for g, v in sorted(per_group.items(), key=lambda kv: (kv[1]['score']['P2']['acc'] or 0) - (kv[1]['score']['A']['acc'] or 0)):
        sa, sp = v['start']['A'], v['start']['P2']
        f = lambda s, key: np.nanmean([s[a][key] if s and s[a][key] is not None else np.nan for a in 'AB']) if s else np.nan
        print(f"{g} {v['score']['A']['n']:3d} {v['score']['A']['acc']:.2f} {v['score']['P2']['acc']:.2f} {v['score']['P2']['acc']-v['score']['A']['acc']:+.2f} "
              f"{v['score']['A']['opp']:4d} {v['score']['P2']['opp']:4d}   {f(sa,'opp_joints_inside'):.2f}/{f(sp,'opp_joints_inside'):.2f}   "
              f"{f(sa,'own_joints_inside'):.2f}/{f(sp,'own_joints_inside'):.2f}   "
              f"{np.nanmean([x if x is not None else np.nan for x in v['pick_box_iou_A_vs_P2'].values()]):.2f}  {v['pick_AB_iou'] or 0:.2f}  "
              f"{v['colour_bhatt_AB'] if v['colour_bhatt_AB'] is None else round(v['colour_bhatt_AB'], 2)}  {v['activity']}", flush=True)
    print(json.dumps(by, ensure_ascii=False))


if __name__ == '__main__':
    main()
