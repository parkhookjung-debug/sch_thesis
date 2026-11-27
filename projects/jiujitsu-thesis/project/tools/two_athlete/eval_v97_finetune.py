"""v97 candidate D (.venv-vitpose, GPU): fine-tune ViTPose-B (HF usyd-community/vitpose-base-simple, the v80 revision) on Harmony4D
TRAIN-split grappling frames (eval_v97_ft_data), settings fixed in docs/nolabel_protocol_v97.md section 3D.
Targets: publisher SMPL-45 2D -> COCO-17 (nose 24, eyes 26/25, ears 28/27, elbows 18/19, wrists 20/21, knees 4/5, ankles 7/8);
hips (11,12) and shoulders (5,6) get weight 0 (different joint definitions); out-of-image joints weight 0.
Crops follow the HF VitPose processor geometry (box -> centre/scale, aspect 192/256, padding 1.25, unbiased warp matrix);
augmentation: flip 0.5, scale 0.75-1.25, rotation +-40 deg with prob 0.6. Heatmaps 64x48, Gaussian sigma 2, MSE.
AdamW lr 5e-5, wd 0.1, batch 32, 3 epochs, fp16 autocast. Learning curve: 25 / 50 / 100 % of training images (nested, seed 97).
Actions: prep | train <pct> | infer <pct>  (infer = same RTMO-L boxes as v80 on our 250 keyframes and on the Harmony4D test 250).
Outputs: data/derived/two_athlete/nolabel_v97/finetune/{cache, ckpt_<pct>, train_<pct>.json} and
         nolabel_v97/finetune/infer_<pct>/{dev,harmony}/<group>.json (eval-inference format, never overwritten)."""
import json
import math
from pathlib import Path
import random
import sys
import time

import cv2
import numpy as np

ROOT = Path('D:/Assign/JIUJITSU')
BASE = ROOT/'data/derived/two_athlete'
SRC = ROOT/'data/external/harmony4d_v97_train'
FT = BASE/'nolabel_v97/finetune'
LOCAL = BASE/'models/vitpose_base_simple'
SMPL2COCO = [24, 26, 25, 28, 27, 16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8]
WEIGHT = np.array([1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1], np.float32)
FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
IN_W, IN_H, HM_W, HM_H, SIGMA = 192, 256, 48, 64, 2.0
CACHE_PAD, CACHE_H = 1.6, 512
LR, WD, BATCH, EPOCHS = 5e-5, 0.1, 32, 3
LOWER = dict(left_hip=11, right_hip=12, left_knee=13, right_knee=14, left_ankle=15, right_ankle=16)


def warp(theta, center, scale, out_w, out_h):
    from transformers.models.vitpose.image_processing_vitpose import get_warp_matrix
    return get_warp_matrix(theta, np.asarray(center) * 2.0, np.array([out_w, out_h], np.float32) - 1.0, np.asarray(scale) * 200.0)


def centre_scale(box):
    x1, y1, x2, y2 = box[:4]; w, h = x2 - x1, y2 - y1; c = np.array([x1 + w / 2, y1 + h / 2], np.float32); ar = IN_W / IN_H
    if w > ar * h: h = w / ar
    else: w = h * ar
    return c, np.array([w / 200.0, h / 200.0], np.float32) * 1.25


def prep():
    """Decode each 4K training image once; store a padded person crop (CACHE_PAD x the processor crop) + its keypoints."""
    out = FT/'cache'; out.mkdir(parents=True, exist_ok=True); rows = []
    for name in ('grappling', 'grappling2'):
        for line in (SRC/name/'labels.jsonl').read_text(encoding='utf-8').splitlines():
            r = json.loads(line); im = cv2.imdecode(np.fromfile(SRC/name/'frames'/r['file'], np.uint8), cv2.IMREAD_COLOR)
            if im is None: continue
            H, W = im.shape[:2]
            for pid, p in r['people'].items():
                b = p['box']
                if b[2] - b[0] < 40 or b[3] - b[1] < 40: continue
                c, s = centre_scale(b); s2 = s * CACHE_PAD; cw = int(round(CACHE_H * IN_W / IN_H))
                M = warp(0, c, s2, cw, CACHE_H); crop = cv2.warpAffine(im, M, (cw, CACHE_H), flags=cv2.INTER_LINEAR)
                kp = np.array([p['pose'][i][:2] for i in SMPL2COCO], np.float32)
                vis = ((kp[:, 0] >= 0) & (kp[:, 0] < W) & (kp[:, 1] >= 0) & (kp[:, 1] < H)).astype(np.float32)
                kc = (np.c_[kp, np.ones(17)] @ M.T).astype(np.float32)
                fn = f"{name}_{r['file'][:-4]}_{pid}.jpg"; cv2.imwrite(str(out/fn), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                rows.append(dict(file=fn, seq=f"{name}/{r['seq']}", kp=kc.tolist(), vis=vis.tolist()))
    (FT/'cache.json').write_text(json.dumps(rows), encoding='utf-8'); print('crops', len(rows), 'sequences', len({x['seq'] for x in rows}))


def subset(rows, pct):
    files = sorted({r['file'].rsplit('_', 1)[0] for r in rows}); rng = random.Random(97); rng.shuffle(files)
    keep = set(files[:int(round(len(files) * pct / 100))])
    return [r for r in rows if r['file'].rsplit('_', 1)[0] in keep]


def sample(r, cache_dir, train=True):
    im = cv2.imread(str(cache_dir/r['file'])); h, w = im.shape[:2]
    kp = np.array(r['kp'], np.float32); vis = np.array(r['vis'], np.float32)
    c = np.array([w / 2, h / 2], np.float32); s = np.array([w / 200.0, h / 200.0], np.float32) / CACHE_PAD; rot = 0.0
    if train:
        s = s * random.uniform(0.75, 1.25)
        if random.random() < 0.6: rot = random.uniform(-40, 40)
        if random.random() < 0.5:
            im = im[:, ::-1].copy(); kp[:, 0] = w - 1 - kp[:, 0]; kp = kp[FLIP]; vis = vis[FLIP]
    M = warp(rot, c, s, IN_W, IN_H); x = cv2.warpAffine(im, M, (IN_W, IN_H), flags=cv2.INTER_LINEAR)
    kin = np.c_[kp, np.ones(17)] @ M.T; khm = kin * np.array([(HM_W - 1) / (IN_W - 1), (HM_H - 1) / (IN_H - 1)])
    ys, xs = np.mgrid[0:HM_H, 0:HM_W]; hm = np.zeros((17, HM_H, HM_W), np.float32); wt = WEIGHT * vis
    for j in range(17):
        if wt[j] == 0 or not (0 <= khm[j, 0] < HM_W and 0 <= khm[j, 1] < HM_H): wt[j] = 0; continue
        hm[j] = np.exp(-((xs - khm[j, 0]) ** 2 + (ys - khm[j, 1]) ** 2) / (2 * SIGMA ** 2))
    x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    return x.transpose(2, 0, 1), hm, wt


def train(pct):
    import torch
    from transformers import VitPoseForPoseEstimation
    pct = int(pct); ck = FT/f'ckpt_{pct}'
    if (ck/'model.safetensors').exists(): print('exists', ck); return
    rows = subset(json.loads((FT/'cache.json').read_text(encoding='utf-8')), pct)
    random.seed(97); np.random.seed(97); torch.manual_seed(97)
    dev = 'cuda'; model = VitPoseForPoseEstimation.from_pretrained(str(LOCAL)).to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD); scaler = torch.amp.GradScaler()
    from concurrent.futures import ThreadPoolExecutor
    ex = ThreadPoolExecutor(6); log = []; t0 = time.time(); it = 0
    steps = EPOCHS * math.ceil(len(rows) / BATCH)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / 100))   # 100-step linear warm-up (mmpose default 500 scaled down)
    for ep in range(EPOCHS):
        order = list(range(len(rows))); random.shuffle(order)
        for b0 in range(0, len(order), BATCH):
            items = list(ex.map(lambda i: sample(rows[i], FT/'cache'), order[b0:b0 + BATCH]))
            x = torch.from_numpy(np.stack([a[0] for a in items])).to(dev); hm = torch.from_numpy(np.stack([a[1] for a in items])).to(dev)
            wt = torch.from_numpy(np.stack([a[2] for a in items])).to(dev)
            with torch.autocast('cuda', dtype=torch.float16):
                out = model(pixel_values=x).heatmaps
            loss = (((out.float() - hm) ** 2).mean((2, 3)) * wt).sum() / wt.sum().clamp(min=1) * 0.5
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step(); it += 1
            if it % 50 == 0: log.append(dict(it=it, epoch=ep, loss=float(loss))); print(log[-1], f'{time.time() - t0:.0f}s', flush=True)
    model.save_pretrained(str(ck))
    (FT/f'train_{pct}.json').write_text(json.dumps(dict(pct=pct, crops=len(rows), sequences=len({r['seq'] for r in rows}), steps=steps,
                                                        sec=round(time.time() - t0), log=log, lr=LR, wd=WD, batch=BATCH, epochs=EPOCHS)), encoding='utf-8')


def infer(pct):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, VitPoseForPoseEstimation
    pct = int(pct); processor = AutoProcessor.from_pretrained(str(LOCAL))
    model = VitPoseForPoseEstimation.from_pretrained(str(FT/f'ckpt_{pct}')).to('cuda').eval()
    sets = {'dev': (BASE/'eval_keyframes_v79/packets', BASE/'eval_inference_v77/rtmo_l'), 'harmony': (BASE/'eval_keyframes_h82/packets', BASE/'eval_inference_h82/rtmo_l')}
    for name, (packets, boxes) in sets.items():
        out = FT/f'infer_{pct}'/name; out.mkdir(parents=True, exist_ok=True)
        for packet in sorted(p for p in packets.iterdir() if (p/'manifest.json').exists()):
            g = packet.name; target = out/f'{g}.json'
            if target.exists(): continue
            man = json.loads((packet/'manifest.json').read_text(encoding='utf-8'))
            by = {f['source_frame_index']: f for f in json.loads((boxes/f'{g}.json').read_text(encoding='utf-8'))['frames']}
            rows = []
            for im in man['images']:
                idx = im['source_frame_index']; src = by[idx]; people = []
                if src['people']:
                    image = Image.open(packet/'frames'/f'{idx:05d}.png').convert('RGB')
                    xyxy = np.array([p['box_xyxy'] for p in src['people']], np.float32); xywh = xyxy.copy(); xywh[:, 2:] -= xywh[:, :2]
                    inputs = processor(image, boxes=[xywh], return_tensors='pt').to('cuda')
                    with torch.no_grad(): o = model(**inputs)
                    res = processor.post_process_pose_estimation(o, boxes=[xywh])[0]
                    for box, rtmo, r in zip(xyxy, src['people'], res):
                        xy = r['keypoints'].cpu().numpy(); sc = r['scores'].cpu().numpy()
                        people.append(dict(box_xyxy=[float(v) for v in box], detector_score=rtmo['detector_score'], keypoint_layout='coco17', xy=xy.tolist(),
                                           scores=[float(v) for v in sc], lower={n: dict(xy=[float(xy[j][0]), float(xy[j][1])], score=float(sc[j])) for n, j in LOWER.items()}))
                rows.append(dict(source_frame_index=idx, image_sha256=im['sha256'], people=people))
            with target.open('x', encoding='utf-8') as fh:
                json.dump(dict(schema='eval-inference-v80', model=f'vitpose_b_ft{pct}_v97', source_group=g, frames=rows, not_ground_truth=True, tuning=False,
                               gt_boxes_used=False, rule='RTMO-L boxes -> ViTPose-B fine-tuned on Harmony4D train grappling (v97 D)'), fh)
        print(name, 'done', flush=True)


if __name__ == '__main__':
    a = sys.argv[1]
    if a == 'prep': prep()
    elif a == 'train': train(sys.argv[2])
    elif a == 'infer': infer(sys.argv[2])
