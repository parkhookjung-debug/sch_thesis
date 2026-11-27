"""v119 stage A1: no-click sanity on 200 COCO val images (official OKS AP via pycocotools). Plan: stop if AP < 0.60."""
import json
from pathlib import Path
import random
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import cp_common as C

COCO = C.ROOT/'data/external/coco2017_v118'
model, _ = C.load()
from pycocotools.coco import COCO as G
from pycocotools.cocoeval import COCOeval

gt = G(str(COCO/'annotations/person_keypoints_val2017.json')); ids = sorted(gt.getImgIds(catIds=[1])); random.Random(119).shuffle(ids); ids = ids[:200]; res = []
for n, i in enumerate(ids):
    rgb = cv2.cvtColor(cv2.imread(str(COCO/'val2017'/gt.loadImgs(i)[0]['file_name'])), cv2.COLOR_BGR2RGB)
    for p in C.run(model, rgb, thr=0.05):
        res.append(dict(image_id=i, category_id=1, keypoints=np.c_[p['xy'], np.ones(17)].ravel().tolist(), score=p['score']))
    if n % 50 == 0: print(n, flush=True)
e = COCOeval(gt, gt.loadRes(res), 'keypoints'); e.params.imgIds = ids; e.evaluate(); e.accumulate(); e.summarize()
(C.OUT/'stage_a1_clickpose.json').write_text(json.dumps(dict(ap=float(e.stats[0]), ap50=float(e.stats[1]), n=len(ids), detections=len(res))))
print('AP', e.stats[0])
