"""v103 plan A inference (.venv-maskpose, GPU if available): Track -> MaskPose (rules: docs/followup5_protocol_v103.md, frozen first).
For every test keyframe and athlete, the athlete's tracked mask (D = DAM4SAM v102, S = SAM 2 v97/v100 box-prompt) and its box go to the
frozen PMPose-S with the MaskBackground transform ON (bboxes=[box], masks=[mask]). If the mask is empty, the E2 fallback pose is computed
too: the latest non-empty tracked box at or before the keyframe, no mask (MaskBackground off). E1 simply leaves the athlete missing.
Development data only (dev 25 groups, G71-G80, Harmony4D HGR); G81-G88 are never read.
Output: data/derived/two_athlete/followup5_v103/<D|S>/<subset>/<group>.json"""
import copy
import json
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pmpose_probe import MODEL_HASH, load_pmpose
from heel_setup_geometry_probe_v1 import sha

ROOT = HERE.parent.parent
D = ROOT/'data/derived/two_athlete'
OUT = D/'followup5_v103'
VENDOR = D/'vendor/BBoxMaskPose'
MODEL = D/'models/PMPose-s-1.0.0.pth'
PROMPTS = {'dev': D/'nolabel_v97/prompts/dev', 'harmony': D/'nolabel_v97/prompts/harmony', 'holdout': D/'followup2_v100/prompts/holdout'}
PACK = {'dev': D/'eval_keyframes_v79/packets', 'holdout': D/'holdout_v96/packets', 'harmony': D/'eval_keyframes_h82/packets'}
MASKS = {'D': {s: D/'followup4_v102/dam4sam'/s for s in PROMPTS},
         'S': {'dev': D/'nolabel_v97/sam2_box/dev', 'harmony': D/'nolabel_v97/sam2_box/harmony', 'holdout': D/'followup2_v100/sam2_box/holdout'}}
LOWER = dict(left_hip=11, right_hip=12, left_knee=13, right_knee=14, left_ankle=15, right_ankle=16)
BLOCK = {f'G{i}' for i in range(81, 89)}


def athlete_mask(lab, src, a):
    if src == 'D': return ((lab & (1 if a == 'A' else 2)) > 0).astype(np.uint8)
    return (lab == (1 if a == 'A' else 2)).astype(np.uint8)


def box_of(m):
    ys, xs = np.nonzero(m)
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)] if len(xs) else None


def pose(model, pipes, bgr, box, mask):
    from mmpose.apis import inference_topdown
    model.cfg.test_dataloader.dataset.pipeline = pipes['mask' if mask is not None else 'nomask']
    pr = inference_topdown(model, bgr, bboxes=np.array([box], np.float32), masks=None if mask is None else mask[None])[0].pred_instances
    xy = np.asarray(pr.keypoints[0]); sc = np.asarray(pr.keypoint_scores[0])
    return dict(box_xyxy=box, xy=xy.tolist(), scores=sc.tolist(),
                lower={n: dict(xy=[float(xy[i][0]), float(xy[i][1])], score=float(sc[i])) for n, i in LOWER.items()})


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    sys.path.insert(0, str(VENDOR.resolve()))
    if sha(MODEL) != MODEL_HASH: raise ValueError('Frozen PMPose checkpoint mismatch')
    model = load_pmpose(VENDOR, MODEL)
    full = copy.deepcopy(model.cfg.test_dataloader.dataset.pipeline)
    pipes = {'mask': full, 'nomask': [p for p in full if p['type'] != 'MaskBackground']}
    for src in sys.argv[1].split(','):
        for subset in sys.argv[2].split(','):
            for pf in sorted(PROMPTS[subset].glob('*.json')):
                g = pf.stem
                if g in BLOCK: raise SystemExit('G81-G88 must not be read')
                if subset == 'harmony' and not g.startswith('HGR'): continue
                od = OUT/src/subset; target = od/f'{g}.json'
                if target.exists(): continue
                tj = MASKS[src][subset]/g/'track.json'
                if not tj.exists(): print(src, subset, g, 'no track'); continue
                doc = json.loads(pf.read_text(encoding='utf-8')); rows = json.loads(tj.read_text(encoding='utf-8'))['rows']
                out = {}
                for k in doc['keyframes'][1:]:
                    p = MASKS[src][subset]/g/f'kf_{k:05d}.png'
                    img = PACK[subset]/g/'frames'/f'{k:05d}.png'
                    if not p.exists() or not img.exists(): continue
                    bgr = cv2.imdecode(np.fromfile(img, np.uint8), cv2.IMREAD_COLOR); lab = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                    if lab.shape != bgr.shape[:2]: lab = cv2.resize(lab, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
                    rec = {}
                    for a in 'AB':
                        m = athlete_mask(lab, src, a); b = box_of(m)
                        if b is not None:
                            rec[a] = dict(mode='mask', **pose(model, pipes, bgr, b, m))
                        else:
                            prev = [r[a]['box'] for r in rows if r['frame'] <= k and r.get(a) and r[a].get('box')]
                            if prev:
                                rec[a] = dict(mode='fallback_box', **pose(model, pipes, bgr, prev[-1], None))
                            else:
                                rec[a] = dict(mode='none')
                    out[str(k)] = rec
                od.mkdir(parents=True, exist_ok=True)
                target.write_text(json.dumps(dict(group=g, source=src, subset=subset, model_sha256=MODEL_HASH, frames=out)), encoding='utf-8')
                print(dict(src=src, subset=subset, group=g, keyframes=len(out),
                           modes=dict(__import__('collections').Counter(r[a]['mode'] for r in out.values() for a in r))), flush=True)


if __name__ == '__main__':
    main()
