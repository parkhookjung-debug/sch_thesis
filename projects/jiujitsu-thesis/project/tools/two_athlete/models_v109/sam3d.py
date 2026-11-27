"""v109 B (plan docs/models_plan_v109.md, addendum 4): SAM 3D Body (official repo b5c765a, dinov3 checkpoint) as a 2D estimator.
.venv-sam3d (GPU).  Usage: sam3d.py {gt,det,bmpmask}
  gt      = annotated body boxes (same as v108 gt), no mask
  det     = RTMO-L boxes (same as v108 det), no mask
  bmpmask = BMPv2 final boxes + masks from models_v109 A1 (bmp_v2_rerun + bmp_masks)
2D keypoints = pred_keypoints_2d (MHR70) -> COCO-17 layout (0-8 same, 11-16 <- MHR70 9-14, wrists unused, score 0); no keypoint
confidence exists, so all used joints get score 1.0. Output: data/derived/two_athlete/models_v109/inference/sam3d_<cond>/<g>.json"""
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'models_v108'))
import infer as I

OUT = I.D/'models_v109'
REPO = I.D/'vendor/sam-3d-body'
CK = I.D/'models/v109/sam-3d-body-dinov3'
H_CKPT = 'b5a2f9d305dd02626b967aa2e86021fba07065df66ce7a7e00ffb9664f150abf'
H_MHR = '352e271a6c42729c68554ceaea0c955e866970160c31e35506d782dc0f7377bc'


def to_coco(k70):
    xy = np.zeros((17, 2), np.float32); sc = np.zeros(17, np.float32)
    xy[0:9] = k70[0:9]; sc[0:9] = 1.0
    xy[11:17] = k70[9:15]; sc[11:17] = 1.0
    return xy, sc


def bmp_inputs(g):
    doc = json.loads((OUT/'inference/bmp_v2_rerun'/f'{g}.json').read_text(encoding='utf-8'))
    z = np.load(OUT/'bmp_masks'/f'{g}.npz'); out = {}
    for f in doc['frames']:
        i = f['source_frame_index']; shp = tuple(z[f's{i}'])
        bx = [(p['box_xyxy'], 1.0) for p in f['people']]
        mk = np.unpackbits(z[f'f{i}'], axis=1)[:, :int(np.prod(shp[1:]))].reshape(shp).astype(bool) if len(bx) else None
        out[i] = (bx, mk)
    return out


def main(cond):
    import cv2
    import torch
    sys.stdout.reconfigure(encoding='utf-8'); sys.path.insert(0, str(REPO))
    if I.sha(CK/'model.ckpt') != H_CKPT or I.sha(CK/'assets/mhr_model.pt') != H_MHR: raise ValueError('checkpoint hash mismatch')
    from sam_3d_body import load_sam_3d_body, SAM3DBodyEstimator
    model, cfg = load_sam_3d_body(str(CK/'model.ckpt'), device='cuda', mhr_path=str(CK/'assets/mhr_model.pt'))
    est = SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=cfg)
    od = OUT/'inference'/f'sam3d_{cond}'; od.mkdir(parents=True, exist_ok=True); t0 = time.time()
    for g in I.groups():
        target = od/f'{g}.json'
        if target.exists(): continue
        pk = I.packet(g); man = {im['source_frame_index']: im for im in json.loads((pk/'manifest.json').read_text(encoding='utf-8'))['images']}
        if cond == 'bmpmask': inp = bmp_inputs(g)
        else:
            bxs, _ = I.boxes_for(g, cond); inp = {i: (b, None) for i, b in bxs.items()}
        rows = []
        for i in sorted(inp):
            bx, mk = inp[i]; im = man[i]; people = []
            if bx:
                rgb = cv2.cvtColor(cv2.imdecode(np.fromfile(pk/'frames'/f'{i:05d}.png', np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                boxes = np.array([b for b, _ in bx], np.float32).reshape(-1, 4)
                with torch.no_grad():
                    res = est.process_one_image(rgb, bboxes=boxes, masks=(mk.astype(np.uint8) * 255) if mk is not None else None,
                                                use_mask=mk is not None, inference_type='full')
                assert len(res) == len(bx), 'output count mismatch'
                for (b, ds), r in zip(bx, res):
                    assert np.allclose(np.asarray(r['bbox'], float).ravel()[:4], np.asarray(b, float), atol=1.0), 'box order mismatch'
                    xy, sc = to_coco(np.asarray(r['pred_keypoints_2d'])[:, :2])
                    people.append(I.person(b, ds, xy, sc, 'coco17_from_mhr70'))
            rows.append(dict(source_frame_index=i, image_sha256=im['sha256'], people=people))
        target.write_text(json.dumps(dict(schema='eval-inference-v109', model=f'sam3d_{cond}', source_group=g, frames=rows, not_ground_truth=True,
                                          tuning=False, gt_boxes_used=cond == 'gt', masks_used=cond == 'bmpmask', plan='docs/models_plan_v109.md',
                                          repo_commit='b5c765a0d89d789985e186d396315e7590887b94', model_sha256=H_CKPT,
                                          rule='SAM 3D Body pred_keypoints_2d (MHR70) -> COCO lower body; scores 1.0 (model gives none)'),
                                     ensure_ascii=False), encoding='utf-8')
        print(dict(cond=cond, group=g, frames=len(rows), sec=round(time.time() - t0), gpu_c=I.guard()), flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
