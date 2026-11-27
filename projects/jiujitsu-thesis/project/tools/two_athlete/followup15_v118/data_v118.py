"""v118 data cache (.venv; plan docs/followup15_plan_v118.md). COCO 2017 + CrowdPose only (never our videos, ViCoS or Harmony4D).
  targets : person crops (PAD x processor crop, height CACHE_H) + COCO-17 keypoints in crop pixels + visibility
            COCO: >= 8 labelled keypoints, short box side >= 64 px, not crowd.  CrowdPose: 14 points -> COCO 5..16 (face = no label).
  donors  : COCO person leg cut-outs (segmentation below the mean hip height) as RGBA + their hip/knee/ankle points (>= 2 of
            knees/ankles labelled, box height >= 128 px)
  objects : COCO non-person segment cut-outs as RGBA (area >= 48^2) for synthetic occlusion
Usage: data_v118.py --split train|val [--limit N]   -> data/derived/two_athlete/followup15_v118/cache_<split>[_check]/ + index json"""
import argparse
import json
from pathlib import Path
import random

import cv2
import numpy as np

ROOT = Path('D:/Assign/JIUJITSU'); COCO = ROOT/'data/external/coco2017_v118'; CP = ROOT/'data/external/crowdpose_v118'
OUT = ROOT/'data/derived/two_athlete/followup15_v118'
IN_W, IN_H, PAD, CACHE_H = 192, 256, 1.6, 384
N = {'train': dict(coco=30000, crowdpose=10000, donors=6000, objects=3000), 'val': dict(coco=2000, crowdpose=1000, donors=600, objects=300)}
CP2COCO = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]    # CrowdPose 0..11 -> COCO index; 12 head, 13 neck unused


def centre_scale(box):
    x, y, w, h = box; c = np.array([x + w / 2, y + h / 2], np.float32); ar = IN_W / IN_H
    if w > ar * h: h = w / ar
    else: w = h * ar
    return c, np.array([w, h], np.float32) * 1.25


def crop_target(im, box, kp, vis):
    c, s = centre_scale(box); s = s * PAD; cw = int(round(CACHE_H * IN_W / IN_H)); sc = CACHE_H / s[1]
    M = np.array([[sc, 0, cw / 2 - sc * c[0]], [0, sc, CACHE_H / 2 - sc * c[1]]], np.float32)
    out = cv2.warpAffine(im, M, (cw, CACHE_H), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT)
    k = (np.c_[kp, np.ones(17)] @ M.T).astype(np.float32); return out, k, vis


def poly_mask(segs, h, w):
    m = np.zeros((h, w), np.uint8)
    for s in segs: cv2.fillPoly(m, [np.array(s, np.float32).reshape(-1, 2).round().astype(np.int32)], 1)
    return m


def cutout(im, mask, pad=4):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0: return None, None
    x1, y1, x2, y2 = max(0, xs.min() - pad), max(0, ys.min() - pad), min(im.shape[1], xs.max() + pad + 1), min(im.shape[0], ys.max() + pad + 1)
    rgba = np.dstack([im[y1:y2, x1:x2], mask[y1:y2, x1:x2] * 255]).astype(np.uint8); return rgba, (x1, y1)


def imread(p):
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--split', default='train'); ap.add_argument('--limit', type=int, default=0); a = ap.parse_args()
    sp = a.split; rng = random.Random(118); n = dict(N[sp])
    if a.limit: n = {k: min(v, a.limit) for k, v in n.items()}
    tag = f"cache_{sp}" + ('_check' if a.limit else ''); cdir = OUT/tag; cdir.mkdir(parents=True, exist_ok=True)
    ann = json.loads((COCO/f'annotations/person_keypoints_{sp}2017.json').read_text(encoding='utf-8'))
    imgs = {i['id']: i for i in ann['images']}; rows, donors, objects = [], [], []
    persons = [x for x in ann['annotations'] if not x['iscrowd'] and x['num_keypoints'] >= 8 and min(x['bbox'][2:]) >= 64]
    rng.shuffle(persons)
    for x in persons[:n['coco']]:
        im = imread(COCO/f'{sp}2017'/imgs[x['image_id']]['file_name'])
        if im is None: continue
        k = np.array(x['keypoints'], np.float32).reshape(17, 3); out, kc, _ = crop_target(im, x['bbox'], k[:, :2], None)
        fn = f"coco_{x['id']}.jpg"; cv2.imwrite(str(cdir/fn), out, [cv2.IMWRITE_JPEG_QUALITY, 92])
        rows.append(dict(file=fn, src='coco', kp=kc.tolist(), vis=(k[:, 2] > 0).astype(int).tolist()))
    cpf = CP/f'crowdpose_{sp}.json'
    if cpf.exists() and (CP/'images').exists():
        cp = json.loads(cpf.read_text(encoding='utf-8')); cim = {i['id']: i for i in cp['images']}
        cpp = [x for x in cp['annotations'] if not x.get('iscrowd', 0) and x['num_keypoints'] >= 8 and min(x['bbox'][2:]) >= 64]; rng.shuffle(cpp)
        for x in cpp[:n['crowdpose']]:
            im = imread(CP/'images'/cim[x['image_id']]['file_name'])
            if im is None: continue
            k14 = np.array(x['keypoints'], np.float32).reshape(14, 3); k = np.zeros((17, 3), np.float32); k[CP2COCO] = k14[:12]
            out, kc, _ = crop_target(im, x['bbox'], k[:, :2], None)
            fn = f"cp_{x['id']}.jpg"; cv2.imwrite(str(cdir/fn), out, [cv2.IMWRITE_JPEG_QUALITY, 92])
            rows.append(dict(file=fn, src='crowdpose', kp=kc.tolist(), vis=(k[:, 2] > 0).astype(int).tolist()))
    # donors: leg cut-outs
    dd = cdir/'donors'; dd.mkdir(exist_ok=True)
    cand = [x for x in ann['annotations'] if not x['iscrowd'] and isinstance(x['segmentation'], list) and x['bbox'][3] >= 128]
    rng.shuffle(cand)
    for x in cand:
        if len(donors) >= n['donors']: break
        k = np.array(x['keypoints'], np.float32).reshape(17, 3)
        if (k[[11, 12], 2] > 0).sum() == 0 or (k[13:17, 2] > 0).sum() < 2: continue
        info = imgs[x['image_id']]; im = imread(COCO/f'{sp}2017'/info['file_name'])
        if im is None: continue
        m = poly_mask(x['segmentation'], info['height'], info['width']); hy = k[[11, 12], 1][k[[11, 12], 2] > 0].mean()
        m[:int(max(0, hy - 0.03 * x['bbox'][3]))] = 0
        if m.sum() < 400: continue
        rgba, (ox, oy) = cutout(im, m)
        if rgba is None: continue
        pts = [[float(k[j, 0] - ox), float(k[j, 1] - oy), int(k[j, 2] > 0)] for j in range(11, 17)]
        fn = f"d_{x['id']}.png"; cv2.imwrite(str(dd/fn), rgba); donors.append(dict(file=fn, pts=pts, h=float(x['bbox'][3])))
    # objects for synthetic occlusion
    od = cdir/'objects'; od.mkdir(exist_ok=True)
    inst = json.loads((COCO/f'annotations/instances_{sp}2017.json').read_text(encoding='utf-8'))
    obj = [x for x in inst['annotations'] if x['category_id'] != 1 and not x['iscrowd'] and isinstance(x['segmentation'], list) and x['area'] >= 48 * 48]
    rng.shuffle(obj); iim = {i['id']: i for i in inst['images']}
    for x in obj:
        if len(objects) >= n['objects']: break
        info = iim[x['image_id']]; im = imread(COCO/f'{sp}2017'/info['file_name'])
        if im is None: continue
        rgba, _ = cutout(im, poly_mask(x['segmentation'], info['height'], info['width']))
        if rgba is None: continue
        fn = f"o_{x['id']}.png"; cv2.imwrite(str(od/fn), rgba); objects.append(dict(file=fn))
    (OUT/f'{tag}.json').write_text(json.dumps(dict(targets=rows, donors=donors, objects=objects)), encoding='utf-8')
    print(dict(split=sp, targets=len(rows), coco=sum(r['src'] == 'coco' for r in rows), crowdpose=sum(r['src'] == 'crowdpose' for r in rows),
               donors=len(donors), objects=len(objects)))


if __name__ == '__main__':
    main()
