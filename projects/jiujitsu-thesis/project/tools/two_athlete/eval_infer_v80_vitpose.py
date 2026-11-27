"""v80: ViTPose-B (HF transformers, usyd-community/vitpose-base-simple, COCO-17) on the 250 v79 keyframes,
using the same RTMO-L boxes as rtmw/dwpose/pmpose (no GT boxes, no tuning). Output layout matches eval_inference_v77."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

BASE = Path('D:/Assign/JIUJITSU/data/derived/two_athlete')
PACKETS = BASE/'eval_keyframes_v79/packets'
BOXES = BASE/'eval_inference_v77/rtmo_l'
OUT = BASE/'eval_inference_v80/vitpose_b'
REPO = 'usyd-community/vitpose-base-simple'
REVISION = 'a93ac0c67e0b7e2c55287d21d4c460c8f3c54d45'
LOCAL = BASE/'models/vitpose_base_simple'
LOWER = dict(left_hip=11, right_hip=12, left_knee=13, right_knee=14, left_ankle=15, right_ankle=16)


def main():
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoProcessor, VitPoseForPoseEstimation
    local = snapshot_download(REPO, revision=REVISION, local_dir=str(LOCAL))
    revision = REVISION
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    processor = AutoProcessor.from_pretrained(local)
    model = VitPoseForPoseEstimation.from_pretrained(local).to(device).eval()
    OUT.mkdir(parents=True, exist_ok=True)
    for packet in sorted(p for p in PACKETS.iterdir() if (p/'manifest.json').exists()):
        g = packet.name; target = OUT/(g+'.json')
        if target.exists(): continue
        manifest = json.loads((packet/'manifest.json').read_text(encoding='utf-8'))
        by_frame = {f['source_frame_index']: f for f in json.loads((BOXES/(g+'.json')).read_text(encoding='utf-8'))['frames']}
        rows = []
        for im in manifest['images']:
            idx = im['source_frame_index']; src = by_frame[idx]
            if src['image_sha256'] != im['sha256']: raise ValueError('Keyframe hash mismatch')
            people = []
            if src['people']:
                image = Image.open(packet/'frames'/f'{idx:05d}.png').convert('RGB')
                xyxy = np.array([p['box_xyxy'] for p in src['people']], dtype=np.float32)
                xywh = xyxy.copy(); xywh[:, 2:] -= xywh[:, :2]
                inputs = processor(image, boxes=[xywh], return_tensors='pt').to(device)
                with torch.no_grad(): outputs = model(**inputs)
                res = processor.post_process_pose_estimation(outputs, boxes=[xywh])[0]
                for box, rtmo, r in zip(xyxy, src['people'], res):
                    xy = r['keypoints'].cpu().numpy(); sc = r['scores'].cpu().numpy()
                    people.append(dict(box_xyxy=[float(v) for v in box], detector_score=rtmo['detector_score'], keypoint_layout='coco17',
                                       xy=xy.tolist(), scores=[float(v) for v in sc],
                                       lower={n: dict(xy=[float(xy[j][0]), float(xy[j][1])], score=float(sc[j])) for n, j in LOWER.items()}))
            rows.append(dict(source_frame_index=idx, image_sha256=im['sha256'], people=people))
        target.write_text(json.dumps(dict(schema='eval-inference-v80', model='vitpose_b', source_group=g, frames=rows, not_ground_truth=True,
            tuning=False, gt_boxes_used=False, hf_repo=REPO, hf_revision=revision, device=device,
            rule='RTMO-L boxes (after duplicate suppression) -> ViTPose-B simple (COCO-17), HF transformers'), ensure_ascii=False), encoding='utf-8')
        print(dict(group=g, frames=len(rows)), flush=True)


if __name__ == '__main__':
    main()
