"""v102 follow-up 4 (EXPLORATORY, development data only): DAM4SAM (Videnovic, Lukezic & Kristan, CVPR 2025; distractor-aware
memory for SAM 2.1) as the athlete tracker, in place of the v97 SAM 2 video tracker. Run with .venv-dam4sam from any directory.
Code: vendor_ext/DAM4SAM (github jovanavidenovic/DAM4SAM, commit aad389b, Apache-2.0), weights sam2.1_hiera_large.pt (Meta, sha256 2647878d...).
Per group and athlete: one single-object tracker initialised with the athlete's picked RTMW instance box at the pick keyframe
(same one-time pick as v97/v100/v101 = click_pair), then propagated frame by frame over the same dense frames as the v97 SAM 2 run
(dev / G71-G80 ~10 fps from the source video; Harmony4D cam01 JPEGs at x0.5).
Variants: dam4sam  = sam21pp-L as published (DRM on)
          nodrm    = the same tracker with the distractor-resolving memory disabled (add_to_drm is a no-op) - ablation
Output: data/derived/two_athlete/followup4_v102/<variant>/<subset>/<group>/track.json (per-frame mask boxes/areas per athlete)
        + kf_<frame>.png (uint8: bit0 = A mask, bit1 = B mask) for keyframes. G81-G88 are NEVER processed (v101 test set).
Usage: eval_v102_dam4sam.py <variant> <subset: dev|harmony|holdout> [group ...]"""
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path('D:/Assign/JIUJITSU')
REPO = ROOT/'vendor_ext/DAM4SAM'
sys.path.insert(0, str(REPO))
os.chdir(REPO)                     # the repo resolves its configs / checkpoints relative to itself

import cv2
import numpy as np
import torch
from PIL import Image

D = ROOT/'data/derived/two_athlete'
OUT = D/'followup4_v102'
PROMPTS = {'dev': D/'nolabel_v97/prompts/dev', 'harmony': D/'nolabel_v97/prompts/harmony', 'holdout': D/'followup2_v100/prompts/holdout'}


def read_frames(src, frames):          # same decoding as eval_v97_sam2.read_frames
    if src['kind'] == 'video':
        cap = cv2.VideoCapture(src['path']); want = set(frames)
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frames[0] - 60)); idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        while idx <= frames[-1]:
            ok, bgr = cap.read()
            if not ok: break
            if idx in want: yield idx, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            idx += 1
        cap.release()
    else:
        for f in frames:
            im = Image.open(Path(src['path'])/f'{f:05d}.jpg').convert('RGB'); W, H = im.size
            yield f, np.asarray(im.resize((round(W * src['scale']), round(H * src['scale'])), Image.BILINEAR))


def box_of(m):
    ys, xs = np.nonzero(m)
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)] if len(xs) else None


def run_group(pf, variant, subset):
    from dam4sam_tracker import DAM4SAMTracker
    doc = json.loads(pf.read_text(encoding='utf-8')); g = doc['group']
    if g in {f'G{i}' for i in range(81, 89)}: raise SystemExit('G81-G88 are the frozen v101 test set; not processed')
    od = OUT/variant/subset/g
    if (od/'track.json').exists(): return
    od.mkdir(parents=True, exist_ok=True)
    if variant == 'nodrm':
        # with DRM off the tracker is identical until DRM would first add a frame; if DAM4SAM never added one, the runs are identical
        full = json.loads((OUT/'dam4sam'/subset/g/'track.json').read_text(encoding='utf-8'))
        if not any(full['drm_adds'].values()):
            import shutil
            for p in (OUT/'dam4sam'/subset/g).glob('kf_*.png'): shutil.copy(p, od/p.name)
            (od/'track.json').write_text(json.dumps(dict(full, variant='nodrm', copied_from_dam4sam='no DRM additions in the DAM4SAM run -> identical')), encoding='utf-8')
            print(dict(variant=variant, subset=subset, group=g, copied=True), flush=True); return
    aids =[a for a in 'AB' if doc['pick_boxes'].get(a)]
    trk = {}
    for a in aids:
        t = DAM4SAMTracker('sam21pp-L')
        if variant == 'nodrm': t.predictor.add_to_drm = lambda *x, **k: None
        trk[a] = t
    keys = set(doc['keyframes']); rows = []; t0 = time.time(); drm_adds = {a: 0 for a in aids}
    for n, (f, rgb) in enumerate(read_frames(doc['source'], doc['frames'])):
        im = Image.fromarray(rgb); masks = {}
        for a, t in trk.items():
            if n == 0:
                x1, y1, x2, y2 = doc['pick_boxes'][a]
                masks[a] = t.initialize(im, None, bbox=[x1, y1, x2 - x1, y2 - y1])['pred_mask']   # DAM4SAM boxes are x, y, w, h
            else:
                before = t.last_added; masks[a] = t.track(im)['pred_mask']; drm_adds[a] += t.last_added != before
        rows.append(dict(frame=f, **{a: dict(box=box_of(masks[a]) if a in masks else None, area=int(masks[a].sum()) if a in masks else 0) for a in 'AB'}))
        if f in keys:
            lab = np.zeros(rgb.shape[:2], np.uint8)
            if 'A' in masks: lab |= masks['A'].astype(np.uint8)
            if 'B' in masks: lab |= (masks['B'].astype(np.uint8) << 1)
            cv2.imwrite(str(od/f'kf_{f:05d}.png'), lab)
    for t in trk.values(): del t.predictor
    trk.clear(); torch.cuda.empty_cache()
    (od/'track.json').write_text(json.dumps(dict(group=g, variant=variant, tracker='DAM4SAM sam21pp-L', commit='aad389b', athletes=aids, pick_frame=doc['frames'][0],
                                                frames_out=len(rows), drm_adds=drm_adds, sec=round(time.time() - t0), rows=rows)), encoding='utf-8')
    print(dict(variant=variant, subset=subset, group=g, frames=len(rows), drm_adds=drm_adds, sec=round(time.time() - t0)), flush=True)


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    variant, subset = sys.argv[1], sys.argv[2]; only = sys.argv[3:]
    for pf in sorted(PROMPTS[subset].glob('*.json')):
        if only and pf.stem not in only: continue
        if subset == 'harmony' and not pf.stem.startswith('HGR'): continue       # grappling sequences only (as v101)
        try: run_group(pf, variant, subset)
        except SystemExit: raise
        except Exception as e:
            (OUT/variant/subset/pf.stem).mkdir(parents=True, exist_ok=True)
            (OUT/variant/subset/pf.stem/'FAILED.txt').write_text(repr(e), encoding='utf-8'); print(pf.stem, 'FAILED', repr(e), flush=True)


if __name__ == '__main__':
    main()
