"""v118 training / checks / 38-group inference (.venv-vitpose, GPU; plan docs/followup15_plan_v118.md, fixed before training).
ViTPose-B (usyd-community/vitpose-base-simple @ a93ac0c, the v80/v108 weights) fine-tuned on COCO + CrowdPose person crops with
  - copy-paste of another person's legs near the target's knees/ankles (p=0.5); pasted joints = 'must not fire' points
  - synthetic occlusion by non-person COCO segments (p=0.2)
loss = MSE(visible GT joints) + BETA * 0.5*mean((relu(pred)*G_pasted)^2) on channels with a pasted joint (same + left/right partner; addendum 1)
       + LAM * MSE(teacher heatmaps, 17 joints) on samples without a pasted leg. Patch embedding + first 6 blocks frozen.
Actions: train [--steps N] [--tag T] | val [--tag T] | infer [--tag T] | demo (writes augmented samples to a PNG)
Outputs: data/derived/two_athlete/followup15_v118/{ckpt_<tag>, train_<tag>.json, val_<tag>.json, inference/vitpose_b_v118/<g>.json}"""
import argparse
import json
from pathlib import Path
import random
import subprocess
import sys
import time

import cv2
import numpy as np

ROOT = Path('D:/Assign/JIUJITSU'); OUT = ROOT/'data/derived/two_athlete/followup15_v118'
LOCAL = ROOT/'data/derived/two_athlete/models/vitpose_base_simple'
FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
IN_W, IN_H, HM_W, HM_H, SIGMA = 192, 256, 48, 64, 2.0
LR, WD, BATCH, SAMPLES, WARM, FREEZE = 2e-5, 0.1, 32, 60000, 100, 6
BETA, LAM, P_PASTE, P_OCC = 1.0, 1.0, 0.5, 0.2
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def gpu_temp():
    try: return int(subprocess.run(['nvidia-smi', '--query-gpu=temperature.gpu', '--format=csv,noheader'], capture_output=True, text=True, timeout=10).stdout.split()[0])
    except Exception: return None


class Data:
    def __init__(self, split, check=False):
        tag = 'cache_val_check' if check else f'cache_{split}'; self.dir = OUT/tag   # tool checks use a small val cache
        d = json.loads((OUT/f'{tag}.json').read_text(encoding='utf-8')); self.t, self.d, self.o = d['targets'], d['donors'], d['objects']

    def paste(self, im, kp, vis, rng):
        """paste a donor leg near a target knee/ankle; returns image, visibility after occlusion, pasted joint points (COCO idx, x, y)"""
        dn = self.d[rng.randrange(len(self.d))]; rgba = cv2.imread(str(self.dir/'donors'/dn['file']), cv2.IMREAD_UNCHANGED)
        lab = [j for j in (13, 14, 15, 16) if vis[j]] or [11, 12]
        anchor = kp[rng.choice(lab)]; th = (kp[vis > 0, 1].max() - kp[vis > 0, 1].min()) if vis.sum() >= 2 else im.shape[0] * 0.4
        s = max(0.2, rng.uniform(0.7, 1.3) * max(th, 40) / dn['h']); ang = rng.uniform(-30, 30); flip = rng.random() < 0.5
        if flip: rgba = rgba[:, ::-1].copy()
        pts = np.array([[p[0] if not flip else rgba.shape[1] - 1 - p[0], p[1], p[2]] for p in dn['pts']], np.float32)
        names = list(range(11, 17))
        if flip: names = [FLIP[j] for j in names]
        kn = pts[[2, 3]][pts[[2, 3], 2] > 0]; ref = kn[:, :2].mean(0) if len(kn) else pts[pts[:, 2] > 0, :2].mean(0)
        off = np.array([rng.uniform(-.25, .25), rng.uniform(-.25, .25)]) * max(th, 40)
        M = cv2.getRotationMatrix2D((float(ref[0]), float(ref[1])), ang, s); M[:, 2] += anchor + off - ref
        H, W = im.shape[:2]; w = cv2.warpAffine(rgba, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
        a = (w[:, :, 3:4].astype(np.float32) / 255.0); im = (im * (1 - a) + w[:, :, :3] * a).astype(np.uint8)
        tp = (np.c_[pts[:, :2], np.ones(6)] @ M.T); neg = [(j, *tp[i]) for i, j in enumerate(names) if pts[i, 2] > 0]
        vis = vis.copy()
        for j in range(17):
            x, y = int(round(kp[j, 0])), int(round(kp[j, 1]))
            if vis[j] and 0 <= x < W and 0 <= y < H and a[y, x, 0] > 0.5: vis[j] = 0      # target joint now hidden under the pasted leg
        return im, vis, neg

    def occlude(self, im, rng):
        ob = cv2.imread(str(self.dir/'objects'/self.o[rng.randrange(len(self.o))]['file']), cv2.IMREAD_UNCHANGED); H, W = im.shape[:2]
        s = rng.uniform(0.2, 0.5) * min(H, W) / max(ob.shape[:2]); ob = cv2.resize(ob, None, fx=s, fy=s)
        h, w = ob.shape[:2]; x, y = rng.randrange(0, max(1, W - w)), rng.randrange(0, max(1, H - h)); h, w = min(h, H - y), min(w, W - x)
        a = ob[:h, :w, 3:4].astype(np.float32) / 255.0; im = im.copy(); im[y:y + h, x:x + w] = (im[y:y + h, x:x + w] * (1 - a) + ob[:h, :w, :3] * a).astype(np.uint8)
        return im

    def sample(self, i, rng, train=True, force_paste=None):
        r = self.t[i]; im = cv2.imread(str(self.dir/r['file'])); kp = np.array(r['kp'], np.float32); vis = np.array(r['vis'], np.float32); neg = []
        pasted = (rng.random() < P_PASTE) if force_paste is None else force_paste
        if pasted and self.d: im, vis, neg = self.paste(im, kp, vis, rng)
        if train and self.o and rng.random() < P_OCC: im = self.occlude(im, rng)
        h, w = im.shape[:2]; c = np.array([w / 2, h / 2], np.float32); s = np.array([w, h], np.float32) / 1.6; rot = 0.0
        if train:
            s = s * rng.uniform(0.75, 1.25)
            if rng.random() < 0.6: rot = rng.uniform(-40, 40)
            if rng.random() < 0.5:
                im = im[:, ::-1].copy(); kp[:, 0] = w - 1 - kp[:, 0]; kp = kp[FLIP]; vis = vis[FLIP]; neg = [(FLIP[j], w - 1 - x, y) for j, x, y in neg]
        M = cv2.getRotationMatrix2D((float(c[0]), float(c[1])), rot, IN_H / s[1]); M[:, 2] += np.array([IN_W / 2, IN_H / 2]) - c
        x = cv2.warpAffine(im, M, (IN_W, IN_H), flags=cv2.INTER_LINEAR)
        hm_s = np.array([(HM_W - 1) / (IN_W - 1), (HM_H - 1) / (IN_H - 1)])
        khm = (np.c_[kp, np.ones(17)] @ M.T) * hm_s; ys, xs = np.mgrid[0:HM_H, 0:HM_W]
        hm = np.zeros((17, HM_H, HM_W), np.float32); wt = vis.copy(); nm = np.zeros((17, HM_H, HM_W), np.float32)
        for j in range(17):
            if wt[j] == 0 or not (0 <= khm[j, 0] < HM_W and 0 <= khm[j, 1] < HM_H): wt[j] = 0; continue
            hm[j] = np.exp(-((xs - khm[j, 0]) ** 2 + (ys - khm[j, 1]) ** 2) / (2 * SIGMA ** 2))
        for j, px, py in neg:
            q = (np.array([px, py, 1.0]) @ M.T) * hm_s
            if not (0 <= q[0] < HM_W and 0 <= q[1] < HM_H): continue
            g = np.exp(-((xs - q[0]) ** 2 + (ys - q[1]) ** 2) / (2 * SIGMA ** 2)).astype(np.float32)
            nm[j] = np.maximum(nm[j], g); nm[FLIP[j]] = np.maximum(nm[FLIP[j]], g)
        xr = ((cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)
        return xr, hm, wt, nm, np.float32(1.0 if neg else 0.0), x, khm, neg and [((np.array([px, py, 1.0]) @ M.T) * hm_s).tolist() for _, px, py in neg]


def load_model(path, train=False):
    import torch
    from transformers import VitPoseForPoseEstimation
    m = VitPoseForPoseEstimation.from_pretrained(str(path)).to('cuda')
    if train:
        m.train()
        for n, p in m.named_parameters():
            if 'embeddings' in n or any(f'layer.{i}.' in n for i in range(FREEZE)): p.requires_grad = False
    else: m.eval()
    return m


def train(steps, tag, check):
    import torch
    from concurrent.futures import ThreadPoolExecutor
    ck = OUT/f'ckpt_{tag}'
    if (ck/'model.safetensors').exists(): print('exists', ck); return
    random.seed(118); np.random.seed(118); torch.manual_seed(118)
    data = Data('train', check); model = load_model(LOCAL, True); teacher = load_model(LOCAL)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=WD); scaler = torch.amp.GradScaler()
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / WARM)); ex = ThreadPoolExecutor(6); log = []; t0 = time.time()
    rngs = [random.Random(118 + k) for k in range(BATCH)]
    for it in range(steps):
        idx = [random.randrange(len(data.t)) for _ in range(BATCH)]
        items = list(ex.map(lambda a: data.sample(a[1], rngs[a[0]]), enumerate(idx)))
        T = lambda k: torch.from_numpy(np.stack([a[k] for a in items])).to('cuda')
        x, hm, wt, nm, pasted = T(0), T(1), T(2), T(3), T(4)
        with torch.autocast('cuda', dtype=torch.float16):
            out = model(pixel_values=x).heatmaps
            with torch.no_grad(): tout = teacher(pixel_values=x).heatmaps
        out, tout = out.float(), tout.float()
        l_gt = (((out - hm) ** 2).mean((2, 3)) * wt).sum() / wt.sum().clamp(min=1) * 0.5
        nch = (nm.amax((2, 3)) > 0).float()   # channels with a pasted joint; same per-pixel squared scale as the GT term (plan addendum 1)
        l_neg = (((out.clamp(min=0) * nm) ** 2).mean((2, 3)) * nch).sum() / nch.sum().clamp(min=1) * 0.5
        keep = (1 - pasted)[:, None, None, None]; l_kd = (((out - tout) ** 2) * keep).mean((1, 2, 3)).sum() / keep.sum().clamp(min=1)
        loss = l_gt + BETA * l_neg + LAM * l_kd
        if not torch.isfinite(loss): raise SystemExit('loss not finite: stopped')
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        if (it + 1) % 25 == 0 or check:
            log.append(dict(it=it + 1, loss=float(loss), gt=float(l_gt), neg=float(l_neg), kd=float(l_kd), sec=round(time.time() - t0), gpu_c=gpu_temp()))
            print(log[-1], flush=True)
            if (log[-1]['gpu_c'] or 0) > 90: raise SystemExit('GPU > 90C: stopped')
    model.save_pretrained(str(ck))
    (OUT/f'train_{tag}.json').write_text(json.dumps(dict(steps=steps, batch=BATCH, lr=LR, wd=WD, freeze=FREEZE, beta=BETA, lam=LAM, p_paste=P_PASTE, p_occ=P_OCC,
                                                         targets=len(data.t), donors=len(data.d), objects=len(data.o), sec=round(time.time() - t0), log=log)), encoding='utf-8')


def val(tag, check):
    """COCO/CrowdPose val (reference only): lower-body PCK@0.05 of the crop height, and on pasted copies the share of lower joints whose
    argmax falls within 0.05 crop height of a pasted joint of the same/partner type."""
    import torch
    data = Data('val', check); res = {}
    for name, path in (('teacher', LOCAL), (tag, OUT/f'ckpt_{tag}')):
        m = load_model(path); hit = n = fire = nf = 0; rng = random.Random(1180)
        for i in range(len(data.t)):
            for fp in (False, True):
                xr, hm, wt, nm, pasted, _, khm, neg = data.sample(i, rng, train=False, force_paste=fp)
                with torch.no_grad(): out = m(pixel_values=torch.from_numpy(xr[None]).to('cuda')).heatmaps[0].float().cpu().numpy()
                am = np.array([np.unravel_index(out[j].argmax(), out[j].shape)[::-1] for j in range(17)], np.float32)
                thr = 0.05 * HM_H
                for j in range(11, 17):
                    if not fp and wt[j] > 0: n += 1; hit += np.linalg.norm(am[j] - khm[j, :2]) <= thr
                    if fp and neg:
                        nf += 1; fire += any(np.linalg.norm(am[j] - np.array(q[:2])) <= thr for q in neg)
        res[name] = dict(lower_pck=hit / max(1, n), n=n, fires_on_pasted=fire / max(1, nf), n_pasted=nf)
        print(name, res[name], flush=True)
    (OUT/f'val_{tag}.json').write_text(json.dumps(res, indent=1), encoding='utf-8')


def infer(tag):
    """38 groups, same RTMO-L boxes as v108 ViTPose-B (models_v108/infer.py run(), output under followup15_v118/inference)."""
    sys.path.insert(0, str(ROOT/'tools/two_athlete/models_v108')); sys.path.insert(0, str(ROOT/'tools/two_athlete'))
    import infer as I
    import torch
    from PIL import Image
    from transformers import AutoProcessor
    I.OUT = OUT/'inference'; proc = AutoProcessor.from_pretrained(LOCAL); model = load_model(OUT/f'ckpt_{tag}')

    def frame(img_path, bx):
        image = Image.open(img_path).convert('RGB')
        xyxy = np.array([b for b, _ in bx], np.float32).reshape(-1, 4); xywh = xyxy.copy(); xywh[:, 2:] -= xywh[:, :2]
        inputs = proc(image, boxes=[xywh], return_tensors='pt').to('cuda')
        with torch.no_grad(): outputs = model(**inputs)
        res = proc.post_process_pose_estimation(outputs, boxes=[xywh])[0]
        return [I.person(b, ds, r['keypoints'].cpu().numpy(), r['scores'].cpu().numpy(), 'coco17') for (b, ds), r in zip(bx, res)]
    I.run(f'vitpose_b_v118', 'det', frame, dict(checkpoint=str(OUT/f'ckpt_{tag}'), plan_v118='docs/followup15_plan_v118.md'))


def demo(n=8):
    data = Data('train', True); rng = random.Random(5); tiles = []
    for i in range(n):
        *_, x, khm, neg = data.sample(i % len(data.t), rng, train=True, force_paste=True)
        im = cv2.resize(x, (IN_W * 2, IN_H * 2)); sc = 2 * (IN_W - 1) / (HM_W - 1)
        r = data.t[i % len(data.t)]
        for j in range(11, 17):
            cv2.circle(im, (int(khm[j, 0] * sc), int(khm[j, 1] * sc)), 5, (0, 255, 0), -1)
        for q in (neg or []): cv2.circle(im, (int(q[0] * sc), int(q[1] * sc)), 6, (0, 0, 255), 2)
        tiles.append(im)
    cv2.imwrite(str(OUT/'demo_v118.png'), np.vstack([np.hstack(tiles[:n // 2]), np.hstack(tiles[n // 2:])])); print('demo', OUT/'demo_v118.png')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('action'); ap.add_argument('--steps', type=int, default=SAMPLES // BATCH)
    ap.add_argument('--tag', default='main'); ap.add_argument('--check', action='store_true'); a = ap.parse_args()
    if a.action == 'train': train(a.steps, a.tag, a.check)
    elif a.action == 'val': val(a.tag, a.check)
    elif a.action == 'infer': infer(a.tag)
    elif a.action == 'demo': demo()
