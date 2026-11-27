"""v114 judging items (.venv; plan docs/followup11_plan_v114.md). Claims from three methods on the G81-G88 test keyframes:
  box     : start mask from the user's box only -> DAM4SAM -> PMPose (P1)
  click5  : start mask from box + the user's clicks (<= 5 per athlete) -> same
  rtmw    : stored RTMO->RTMW instances linked to A/B by max IoU with the box-condition tracked mask box (one-to-one, IoU >= 0.1)
Each predicted lower-body joint with score >= 0.3 is a claim; identical points are merged; items are shuffled (seed 114) and written
without method/athlete (judge/items.json); claims go to judge/key.json. A test keyframe equal to the user's start frame is excluded
for all methods (plan addendum). Also writes judge/pick_candidates.json and the pre-filled picks for the v114 judging tool.
Nothing here is scored or printed beyond counts."""
import itertools
import json
from pathlib import Path
import random
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import eval_v77 as ev
import eval_v79 as e9

ROOT = Path('D:/Assign/JIUJITSU'); D = ROOT/'data/derived/two_athlete'; H = D/'holdout_v101'; import os
F14 = Path(os.environ.get('V114_OUT', D/'followup11_v114'))
SAVE = Path(os.environ.get('V114_SAVE', ROOT/'data/annotations/startfix_v114')); STORE = Path(os.environ.get('V114_STORE', ROOT/'data/annotations/judge_v114')); J = F14/'judge'
JOINTS = {'left_hip': '고관절', 'right_hip': '고관절', 'left_knee': '무릎', 'right_knee': '무릎', 'left_ankle': '발목', 'right_ankle': '발목'}
SCORE_MIN = 0.3


def mbox(p, shape):
    l = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) if p.exists() else None
    if l is None: return {}
    if l.shape != shape: l = cv2.resize(l, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    out = {}
    for a, bit in (('A', 1), ('B', 2)):
        ys, xs = np.nonzero(l & bit)
        out[a] = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)] if len(xs) else None
    return out


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    if (J/'items.json').exists(): raise SystemExit('items.json already exists; not overwritten')
    res = {'box': {}, 'click5': {}, 'rtmw': {}}; cand, picks = {}, {}
    for sp in sorted(SAVE.glob('G8*.json')):
        rec = json.loads(sp.read_text(encoding='utf-8')); g = rec['g']; s = int(rec['frame'])
        man = json.loads((H/'packets'/g/'manifest.json').read_text(encoding='utf-8')); ims = {im['source_frame_index']: im for im in man['images']}
        keys = [k for k in list(ims)[1:] if k != s]
        cand[g] = dict(frame=s, boxes=[rec['A']['box'], rec['B']['box']]); picks[g] = dict(A=0, B=1, saved_at='prefilled from startfix_v114')
        for c in ('box', 'click5'):
            pf = F14/'pose'/c/f'{g}.json'; fr = json.loads(pf.read_text(encoding='utf-8'))['frames'] if pf.exists() else {}
            for k in keys:
                r = fr.get(str(k), {}); res[c][(g, k)] = {a: (r[a]['lower'] if r.get(a, {}).get('mode') == 'mask' else None) for a in 'AB'}
        pr = {f['source_frame_index']: f['people'] for f in e9.add_hips(json.loads((H/'inference/rtmo_rtmw'/f'{g}.json').read_text(encoding='utf-8')))['frames']}
        for k in keys:
            mb = mbox(F14/'track/box'/g/f'kf_{k:05d}.png', (ims[k]['height'], ims[k]['width'])); P = pr.get(k, [])
            best, bv = {'A': None, 'B': None}, -1
            for ia, ib in itertools.permutations(list(range(len(P))) + [None, None], 2):
                if ia is not None and ia == ib: continue
                v = sum(ev.iou(mb[a], P[i]['box_xyxy']) if (i is not None and mb.get(a)) else 0 for a, i in (('A', ia), ('B', ib)))
                ok = all(i is None or (mb.get(a) and ev.iou(mb[a], P[i]['box_xyxy']) >= 0.1) for a, i in (('A', ia), ('B', ib)))
                if ok and v > bv: bv, best = v, {'A': ia, 'B': ib}
            res['rtmw'][(g, k)] = {a: (P[i]['lower'] if i is not None else None) for a, i in best.items()}
    merged, claims = {}, []
    for m, o in res.items():
        for (g, k), ab in o.items():
            for a, lower in ab.items():
                for n, jk in JOINTS.items():
                    q = (lower or {}).get(n); present = q is not None and q['score'] >= SCORE_MIN
                    claims.append(dict(method=m, g=g, f=k, athlete=a, joint=n, present=present, item=None))
                    if not present: continue
                    key = (g, k, jk, round(q['xy'][0]), round(q['xy'][1]))
                    merged.setdefault(key, dict(g=g, f=k, xy=[float(q['xy'][0]), float(q['xy'][1])], joint_ko=jk)); claims[-1]['item'] = key
    keys_ = sorted(merged); random.Random(114).shuffle(keys_); ids = {}; out = []
    for n_, key in enumerate(keys_):
        it = merged[key]; g = it['g']; iid = f'i{n_:04d}'; ids[key] = iid
        man = json.loads((H/'packets'/g/'manifest.json').read_text(encoding='utf-8'))
        im = next(x for x in man['images'] if x['source_frame_index'] == it['f']); Wd, Hd = im['width'], im['height']
        side = int(0.6 * min(Wd, Hd)); x1 = int(min(max(0, it['xy'][0] - side / 2), Wd - side)); y1 = int(min(max(0, it['xy'][1] - side / 2), Hd - side))
        out.append(dict(id=iid, g=g, f=it['f'], xy=it['xy'], crop=[x1, y1, x1 + side, y1 + side], pick_frame=cand[g]['frame'], joint_ko=it['joint_ko'],
                        ref_boxes={'A': cand[g]['boxes'][0], 'B': cand[g]['boxes'][1]}))
    for c in claims: c['item'] = ids.get(c['item']) if c['item'] else None
    J.mkdir(parents=True, exist_ok=True); STORE.mkdir(parents=True, exist_ok=True)
    (J/'key.json').write_text(json.dumps(dict(claims=claims, score_min=SCORE_MIN), ensure_ascii=False, indent=0), encoding='utf-8')
    (J/'items.json').write_text(json.dumps(dict(items=out, seed=114), ensure_ascii=False), encoding='utf-8')
    (J/'pick_candidates.json').write_text(json.dumps(cand, ensure_ascii=False, indent=1), encoding='utf-8')
    if not (STORE/'picks.json').exists(): (STORE/'picks.json').write_text(json.dumps(picks, ensure_ascii=False, indent=1), encoding='utf-8')
    print('groups', len(cand), 'items', len(out))


if __name__ == '__main__':
    main()
