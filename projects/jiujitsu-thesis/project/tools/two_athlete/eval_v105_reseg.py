"""v105 plan B step (.venv-tracking, GPU): keypoint-prompted re-segmentation of plan-A masks (rules docs/followup6_protocol_v105.md).
For each test keyframe x athlete of the plan-A D masks: decide targets (AB-t: empty or partial mask; AB-all: every athlete-keyframe),
prompt SAM 2.1-B (ultralytics image predictor, weights sam2.1_b.pt as in v97) with the athlete's top-3 COCO-17 keypoints of the plan-A
PMPose pose (positive; for an empty mask the v103 E2 fallback pose) and the opponent's top-3 (negative), keep the best mask.
Writes a full mask set per variant (re-segmented or original) + a copy of the DAM4SAM track.json so eval_v103_maskpose can re-run PMPose.
Output: followup6_v105/masks/<AB-t|AB-all>/<subset>/<group>/{kf_*.png, track.json, reseg.json}. G81-G88 never read."""
import json
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np

ROOT = Path('D:/Assign/JIUJITSU')
D = ROOT/'data/derived/two_athlete'
F6 = D/'followup6_v105'
DAM = D/'followup4_v102/dam4sam'
POSE = D/'followup5_v103/D'
PACK = {'dev': D/'eval_keyframes_v79/packets', 'holdout': D/'holdout_v96/packets', 'harmony': D/'eval_keyframes_h82/packets'}
WEIGHTS = D/'models/sam2.1_b.pt'
BLOCK = {f'G{i}' for i in range(81, 89)}
WIN, FRAC = 30, 0.5


def top3(rec):
    if not rec or rec.get('mode') == 'none' or not rec.get('xy'): return []
    sc = np.asarray(rec['scores'][:17]); idx = np.argsort(-sc)[:3]
    return [rec['xy'][i] for i in idx]


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    from ultralytics import SAM
    model = SAM(str(WEIGHTS))
    for variant in ('AB-t', 'AB-all'):
        for subset in ('holdout', 'dev', 'harmony'):
            for pf in sorted((POSE/subset).glob('*.json')):
                g = pf.stem
                if g in BLOCK: raise SystemExit('G81-G88 must not be read')
                od = F6/'masks'/variant/subset/g
                if (od/'reseg.json').exists(): continue
                od.mkdir(parents=True, exist_ok=True)
                src = DAM/subset/g; poses = json.loads(pf.read_text(encoding='utf-8'))['frames']
                rows = json.loads((src/'track.json').read_text(encoding='utf-8'))['rows']
                shutil.copy(src/'track.json', od/'track.json')
                log = []
                for k_str, rec in poses.items():
                    k = int(k_str); p = src/f'kf_{k:05d}.png'
                    if not p.exists(): continue
                    lab = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                    img = cv2.imdecode(np.fromfile(PACK[subset]/g/'frames'/f'{k:05d}.png', np.uint8), cv2.IMREAD_COLOR)
                    if lab.shape != img.shape[:2]: lab = cv2.resize(lab, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
                    new = lab.copy()
                    for a, bit in (('A', 1), ('B', 2)):
                        m = (lab & bit) > 0; area = int(m.sum())
                        hist = [r[a]['area'] for r in rows if k - WIN <= r['frame'] < k and r.get(a) and r[a].get('area', 0) > 0]
                        med = float(np.median(hist)) if hist else 0.0
                        partial = area > 0 and med > 0 and area < FRAC * med
                        target = variant == 'AB-all' or area == 0 or partial
                        if not target: continue
                        pos = top3(rec.get(a)); neg = top3(rec.get('B' if a == 'A' else 'A'))
                        if not pos: log.append(dict(frame=k, athlete=a, action='no_prompt', area=area)); continue
                        pts = pos + neg; labels = [1] * len(pos) + [0] * len(neg)
                        r = model.predict(img, points=[pts], labels=[labels], verbose=False)[0]
                        if r.masks is None or not len(r.masks.data): log.append(dict(frame=k, athlete=a, action='sam_empty', area=area)); continue
                        mm = r.masks.data[0].cpu().numpy() > 0.5
                        if mm.shape != m.shape: mm = cv2.resize(mm.astype(np.uint8), (m.shape[1], m.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
                        if not mm.any(): log.append(dict(frame=k, athlete=a, action='sam_empty', area=area)); continue
                        new = np.where(m, new & (255 - bit), new).astype(np.uint8)          # remove old mask bit
                        new = (new | (mm.astype(np.uint8) * bit)).astype(np.uint8)
                        log.append(dict(frame=k, athlete=a, action='resegmented', reason='all' if variant == 'AB-all' and not (area == 0 or partial) else ('empty' if area == 0 else 'partial'),
                                        old_area=area, new_area=int(mm.sum()), median_prev=med))
                    cv2.imwrite(str(od/f'kf_{k:05d}.png'), new)
                (od/'reseg.json').write_text(json.dumps(dict(group=g, variant=variant, weights=WEIGHTS.name, win=WIN, frac=FRAC, log=log)), encoding='utf-8')
                print(dict(variant=variant, subset=subset, group=g, reseg=sum(x['action'] == 'resegmented' for x in log)), flush=True)


if __name__ == '__main__':
    main()
