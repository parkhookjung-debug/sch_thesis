"""v117 training data (.venv; plan docs/followup14_plan_v117.md). Source: the Harmony4D TRAIN-split grappling frames already on disk
(data/external/harmony4d_v97_train: 02_grappling 35 seq, 03_grappling2 16 seq; MIT; no new download). Never uses our videos.
Per image and per athlete (aria01/aria02): a padded crop (PAD x processor crop, so box jitter fits) around the athlete's box, with
  kp      : the athlete's SMPL-45 2D -> COCO-17 order, in crop pixels
  opp_kp  : the opponent's keypoints (same mapping), in crop pixels (used only for the opponent-ownership checks, not as targets)
  box/opp : both boxes in crop pixels; iou = box IoU of the two athletes (contact proxy)
Split: sequences, not frames. VAL_SEQ fixed below (5 sequences, chosen by name before any training) for checkpoint/hyper-parameter checks.
Usage: data_v117.py [--limit N]  -> data/derived/two_athlete/finetune_v117/{cache/, cache.json}"""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path('D:/Assign/JIUJITSU'); SRC = ROOT/'data/external/harmony4d_v97_train'; OUT = ROOT/'data/derived/two_athlete/finetune_v117'
SMPL2COCO = [24, 26, 25, 28, 27, 16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8]
IN_W, IN_H, PAD, CACHE_H = 192, 256, 2.0, 640
VAL_SEQ = {'grappling/012_grappling', 'grappling/031_grappling', 'grappling/045_grappling', 'grappling2/001_grappling2', 'grappling2/014_grappling2'}   # rule: sorted list, idx 4/14/24/34/44


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]); i = max(0, x2 - x1) * max(0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def centre_scale(box):
    x1, y1, x2, y2 = box[:4]; w, h = x2 - x1, y2 - y1; c = np.array([x1 + w / 2, y1 + h / 2], np.float32); ar = IN_W / IN_H
    if w > ar * h: h = w / ar
    else: w = h * ar
    return c, np.array([w, h], np.float32) * 1.25


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--limit', type=int, default=0); a = ap.parse_args()
    cdir = OUT/('cache_check' if a.limit else 'cache'); cdir.mkdir(parents=True, exist_ok=True); rows = []; n = 0
    for name in ('grappling', 'grappling2'):
        for line in (SRC/name/'labels.jsonl').read_text(encoding='utf-8').splitlines():
            r = json.loads(line); ppl = r['people']
            if len(ppl) != 2: continue
            n += 1
            if a.limit and n > a.limit: break
            im = cv2.imdecode(np.fromfile(SRC/name/'frames'/r['file'], np.uint8), cv2.IMREAD_COLOR)
            if im is None: continue
            H, W = im.shape[:2]; ids = sorted(ppl)
            for pid in ids:
                oid = [i for i in ids if i != pid][0]; b, ob = ppl[pid]['box'], ppl[oid]['box']
                if b[2] - b[0] < 40 or b[3] - b[1] < 40: continue
                c, s = centre_scale(b); s2 = s * PAD; cw = int(round(CACHE_H * IN_W / IN_H)); sc = CACHE_H / s2[1]
                M = np.array([[sc, 0, cw / 2 - sc * c[0]], [0, sc, CACHE_H / 2 - sc * c[1]]], np.float32)
                crop = cv2.warpAffine(im, M, (cw, CACHE_H), flags=cv2.INTER_AREA)
                tf = lambda pts: (np.c_[np.asarray(pts, np.float32)[:, :2], np.ones(len(pts))] @ M.T).astype(np.float32)
                kp = np.array([ppl[pid]['pose'][i][:2] for i in SMPL2COCO], np.float32); okp = np.array([ppl[oid]['pose'][i][:2] for i in SMPL2COCO], np.float32)
                vis = ((kp[:, 0] >= 0) & (kp[:, 0] < W) & (kp[:, 1] >= 0) & (kp[:, 1] < H)).astype(np.float32)
                bb = tf([[b[0], b[1]], [b[2], b[3]]]).ravel().tolist(); obb = tf([[ob[0], ob[1]], [ob[2], ob[3]]]).ravel().tolist()
                fn = f"{name}_{r['file'][:-4]}_{pid}.jpg"; cv2.imwrite(str(cdir/fn), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                seq = f"{name}/{r['seq']}"
                rows.append(dict(file=fn, seq=seq, split='val' if seq in VAL_SEQ else 'train', kp=tf(kp).tolist(), vis=vis.tolist(),
                                 opp_kp=tf(okp).tolist(), box=bb, opp=obb, iou=round(iou(b, ob), 4)))
    (OUT/('cache_check.json' if a.limit else 'cache.json')).write_text(json.dumps(rows), encoding='utf-8')
    tr = [r for r in rows if r['split'] == 'train']
    print(dict(crops=len(rows), train=len(tr), val=len(rows) - len(tr), sequences=len({r['seq'] for r in rows}),
               contact_iou_gt_0_1=sum(r['iou'] > 0.1 for r in rows)))


if __name__ == '__main__':
    main()
