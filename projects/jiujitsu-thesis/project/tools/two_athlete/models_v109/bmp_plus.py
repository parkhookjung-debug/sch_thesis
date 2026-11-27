"""v109 A (plan docs/models_plan_v109.md): .venv-bmp, CPU.
A1 bmp_v2 re-run (same config as the stored BMPv2) -> also saves final boxes, masks (packed bits) and COCO keypoints for B3/B4;
A2 bmp_v2_plus = one extra PMPose-B pass on A1's final boxes + masks (BMPv2+, paper sec. 3.3).
Output: data/derived/two_athlete/models_v109/{inference/bmp_v2_rerun, inference/bmp_v2_plus, bmp_masks/<g>.npz}"""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'models_v108'))
import infer as I   # groups(), packet(), sha(), person()

OUT = I.D/'models_v109'
VENDOR = I.D/'vendor/BBoxMaskPose'
B = I.B


def frames_of(g):
    return [f['source_frame_index'] for f in json.loads((B/'inference/pmpose_s'/f'{g}.json').read_text(encoding='utf-8'))['frames']]


def main():
    import cv2
    sys.stdout.reconfigure(encoding='utf-8')
    cwd = os.getcwd(); os.chdir(VENDOR); sys.path.insert(0, str(VENDOR))
    from bboxmaskpose import BBoxMaskPose
    model = BBoxMaskPose(config='bmp_v2', device='cpu'); os.chdir(cwd)
    for d in ('inference/bmp_v2_rerun', 'inference/bmp_v2_plus', 'bmp_masks'): (OUT/d).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for g in I.groups():
        t1, t2, tm = OUT/'inference/bmp_v2_rerun'/f'{g}.json', OUT/'inference/bmp_v2_plus'/f'{g}.json', OUT/'bmp_masks'/f'{g}.npz'
        if t1.exists() and t2.exists() and tm.exists(): continue
        pk = I.packet(g); man = {im['source_frame_index']: im for im in json.loads((pk/'manifest.json').read_text(encoding='utf-8'))['images']}
        r1, r2, masks = [], [], {}
        for i in frames_of(g):
            im = man[i]; p = pk/'frames'/f'{i:05d}.png'
            if I.sha(p) != im['sha256']: raise ValueError('Keyframe hash mismatch')
            bgr = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
            r = model.predict(bgr)
            kp = np.asarray(r['keypoints']); boxes = np.asarray(r['bboxes']).reshape(-1, 4)[:, :4]; mk = np.asarray(r['masks']).astype(bool)
            p1 = [I.person(boxes[k], 1.0, kp[k, :, :2], kp[k, :, 2], 'coco17') for k in range(len(boxes))]
            p2 = []
            if len(boxes):
                # instances whose final mask is empty or has no polygon with >3 points (mmpose inference_topdown -> segmentation None) cannot go through MaskBackground -> use the filled box as their mask (plan addendum 2)
                ok = np.array([m.any() and any(len(c) > 3 for c in cv2.findContours((m.astype(np.uint8) * 255), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]) for m in mk], bool).reshape(-1); mk2 = mk.copy()
                for k in np.where(~ok)[0]:
                    x1, y1, x2, y2 = [int(round(v)) for v in boxes[k]]; mk2[k, max(0, y1):max(0, y2), max(0, x1):max(0, x2)] = True
                kp2 = np.asarray(model.pose_model.predict(bgr, boxes.astype(np.float32), masks=mk2)[0])[:, :17, :]
                n_empty = int((~ok).sum()); masks[f'e{i}'] = np.array([n_empty])
                p2 = [I.person(boxes[k], 1.0, kp2[k, :, :2], kp2[k, :, 2], 'coco17') for k in range(len(boxes))]
            masks[f'f{i}'] = np.packbits(mk.reshape(len(mk), -1), axis=1) if len(mk) else np.zeros((0, 0), np.uint8)
            masks[f's{i}'] = np.array(mk.shape)
            r1.append(dict(source_frame_index=i, image_sha256=im['sha256'], people=p1)); r2.append(dict(source_frame_index=i, image_sha256=im['sha256'], people=p2))
        base = dict(not_ground_truth=True, tuning=False, gt_boxes_used=False, plan='docs/models_plan_v109.md',
                    vendor_commit='49a070a6f8396147323b1c4959474077dbe2ce8e', config='bmp_v2', device='cpu')
        np.savez_compressed(tm, **masks)
        t1.write_text(json.dumps(dict(schema='eval-inference-v109', model='bmp_v2_rerun', source_group=g, frames=r1, rule='BMPv2 2D loop re-run', **base), ensure_ascii=False), encoding='utf-8')
        t2.write_text(json.dumps(dict(schema='eval-inference-v109', model='bmp_v2_plus', source_group=g, frames=r2,
                                      rule='BMPv2+ : one extra PMPose-B pass on the final BMPv2 boxes + masks', **base), ensure_ascii=False), encoding='utf-8')
        print(dict(group=g, frames=len(r1), sec=round(time.time() - t0)), flush=True)


if __name__ == '__main__':
    main()
