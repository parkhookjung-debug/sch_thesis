"""v80: BBoxMaskPose v2 2D pipeline (release 2.0.0, config bmp_v2: RTMDet-ins-L -> PMPose-b -> SAM-pose2seg, 2 BMP iterations)
on the 250 v79 keyframes. Frozen official weights, own detector (full-system reference), CPU, no 3D (SAM-3D-Body not used).
Output layout matches eval_inference_v77 so eval_v79 can score it. Usage: python eval_infer_v80_bmp.py [--limit N]"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

BASE = Path('D:/Assign/JIUJITSU/data/derived/two_athlete')
PACKETS = BASE/'eval_keyframes_v79/packets'
OUT = BASE/'eval_inference_v80/bmp_v2'
VENDOR = BASE/'vendor/BBoxMaskPose'
LOWER = dict(left_hip=11, right_hip=12, left_knee=13, right_knee=14, left_ankle=15, right_ankle=16)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def main(limit):
    import cv2
    os.chdir(VENDOR); sys.path.insert(0, str(VENDOR))
    from bboxmaskpose import BBoxMaskPose
    model = BBoxMaskPose(config='bmp_v2', device='cpu')
    OUT.mkdir(parents=True, exist_ok=True)
    done = 0
    for packet in sorted(p for p in PACKETS.iterdir() if (p/'manifest.json').exists()):
        g = packet.name; target = OUT/(g+'.json')
        if target.exists(): continue
        manifest = json.loads((packet/'manifest.json').read_text(encoding='utf-8'))
        rows = []
        for im in manifest['images']:
            idx = im['source_frame_index']; p = packet/'frames'/f'{idx:05d}.png'
            if sha(p) != im['sha256']: raise ValueError('Keyframe hash mismatch')
            bgr = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
            t = time.perf_counter(); r = model.predict(bgr); dt = time.perf_counter() - t
            people = []
            kp = np.asarray(r['keypoints']); boxes = np.asarray(r['bboxes'])
            pres = np.asarray(r.get('presence')) if r.get('presence') is not None else None
            for i in range(len(boxes)):
                xy = kp[i, :, :2]; sc = kp[i, :, 2]
                people.append(dict(box_xyxy=[float(v) for v in boxes[i][:4]], detector_score=None, keypoint_layout='coco17',
                                   xy=xy.tolist(), scores=[float(v) for v in sc],
                                   presence=[float(v) for v in np.ravel(pres[i])] if pres is not None and len(pres) > i else None,
                                   lower={n: dict(xy=[float(xy[j][0]), float(xy[j][1])], score=float(sc[j])) for n, j in LOWER.items()}))
            rows.append(dict(source_frame_index=idx, image_sha256=im['sha256'], people=people, seconds_cpu=round(dt, 2)))
            done += 1
            print(dict(group=g, frame=idx, people=len(people), seconds=round(dt, 1)), flush=True)
            if limit and done >= limit: print('limit reached; nothing saved for partial group'); return
        write = json.dumps(dict(schema='eval-inference-v80', model='bmp_v2', source_group=g, frames=rows, not_ground_truth=True,
                                tuning=False, gt_boxes_used=False, vendor_commit='49a070a6f8396147323b1c4959474077dbe2ce8e', bmp_version='2.0.0',
                                config='bboxmaskpose/configs/bmp_v2.yaml', rule='BMPv2 2D loop, own RTMDet-ins-L detector, CPU; scores=keypoint scores from BMP'),
                           ensure_ascii=False)
        target.write_text(write, encoding='utf-8')


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('--limit', type=int, default=0)
    main(a.parse_args().limit)
