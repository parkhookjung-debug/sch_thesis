"""v80: frozen PMPose-S (BBoxMaskPose, crowd-oriented probabilistic top-down) on the 250 v79 keyframes.
Input boxes = the same RTMO-L boxes stored in eval_inference_v77/rtmo_l (no masks, no GT boxes, no tuning).
Output layout matches eval_inference_v77 (person: box_xyxy, xy, scores, lower) so eval_v79 can score it directly.
`scores` = PMPose default keypoint_scores (its predicted OKS); presence/visibility probabilities are stored separately."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from heel_setup_geometry_probe_v1 import sha, write
from pmpose_probe import MODEL_HASH, load_pmpose

BASE = Path('D:/Assign/JIUJITSU/data/derived/two_athlete')
PACKETS = BASE/'eval_keyframes_v79/packets'
BOXES = BASE/'eval_inference_v77/rtmo_l'
OUT = BASE/'eval_inference_v80/pmpose_s'
VENDOR = BASE/'vendor/BBoxMaskPose'
MODEL = BASE/'models/PMPose-s-1.0.0.pth'
LOWER = dict(left_hip=11, right_hip=12, left_knee=13, right_knee=14, left_ankle=15, right_ankle=16)
FIELDS = ('keypoint_scores', 'keypoints_probs', 'keypoints_visible', 'keypoints_oks', 'keypoints_conf')


def main():
    import cv2
    sys.path.insert(0, str(VENDOR.resolve()))
    from mmpose.apis import inference_topdown
    if sha(MODEL) != MODEL_HASH: raise ValueError('Frozen PMPose checkpoint mismatch')
    model = load_pmpose(VENDOR, MODEL)
    # same no-mask control as pmpose_probe.py: drop only the MaskBackground transform (no instance masks are given)
    model.cfg.test_dataloader.dataset.pipeline = [p for p in model.cfg.test_dataloader.dataset.pipeline if p['type'] != 'MaskBackground']
    OUT.mkdir(parents=True, exist_ok=True)
    for packet in sorted(p for p in PACKETS.iterdir() if (p/'manifest.json').exists()):
        g = packet.name; target = OUT/(g+'.json')
        if target.exists(): continue
        manifest = json.loads((packet/'manifest.json').read_text(encoding='utf-8'))
        boxes_doc = json.loads((BOXES/(g+'.json')).read_text(encoding='utf-8'))
        by_frame = {f['source_frame_index']: f for f in boxes_doc['frames']}
        rows = []
        for im in manifest['images']:
            idx = im['source_frame_index']; src = by_frame[idx]
            if src['image_sha256'] != im['sha256']: raise ValueError('Keyframe hash mismatch')
            bgr = cv2.imdecode(np.fromfile(packet/'frames'/f'{idx:05d}.png', np.uint8), cv2.IMREAD_COLOR)
            boxes = np.array([p['box_xyxy'] for p in src['people']], dtype=np.float32).reshape(-1, 4)
            people = []
            if len(boxes):
                preds = inference_topdown(model, bgr, bboxes=boxes, masks=None)
                for box, rtmo, pr in zip(boxes, src['people'], preds):
                    inst = pr.pred_instances
                    xy = np.asarray(inst.keypoints[0]); vals = {f: np.asarray(getattr(inst, f))[0] for f in FIELDS}
                    if xy.shape != (23, 2) or not np.isfinite(xy).all(): raise ValueError('Invalid PMPose output')
                    sc = vals['keypoint_scores']
                    people.append(dict(box_xyxy=[float(v) for v in box], detector_score=rtmo['detector_score'], keypoint_layout='body23',
                                       xy=xy.tolist(), scores=[float(v) for v in sc],
                                       probs={f: [float(v) for v in vals[f]] for f in FIELDS},
                                       lower={n: dict(xy=[float(xy[i][0]), float(xy[i][1])], score=float(sc[i])) for n, i in LOWER.items()}))
            rows.append(dict(source_frame_index=idx, image_sha256=im['sha256'], people=people))
        write(target, dict(schema='eval-inference-v80', model='pmpose_s', source_group=g, frames=rows, not_ground_truth=True,
                           tuning=False, gt_boxes_used=False, masks_used=False, model_sha256=dict(pmpose=MODEL_HASH),
                           boxes_from=str(BOXES/(g+'.json')), boxes_sha256=sha(BOXES/(g+'.json')),
                           rule='RTMO-L boxes (after duplicate suppression) -> PMPose-S body23, no masks (MaskBackground transform removed, as pmpose_probe no_mask control); scores=keypoint_scores (predicted OKS)'))
        print(dict(group=g, frames=len(rows), people=[len(r['people']) for r in rows]), flush=True)


if __name__ == '__main__':
    main()
