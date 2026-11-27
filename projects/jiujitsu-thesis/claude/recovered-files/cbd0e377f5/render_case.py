"""Render a failure-case figure: annotator-1 GT (filled) vs RTMW prediction assigned to each athlete (rings, dashed)."""
import json, sys
from pathlib import Path
import cv2
sys.path.insert(0, 'D:/Assign/JIUJITSU/tools/two_athlete')
import eval_v77 as ev, box_fix_v88 as BF, eval_v78 as e8

D = Path('D:/Assign/JIUJITSU/data/derived/two_athlete')
OUT = Path(sys.argv[1]); cases = [c.split(':') for c in sys.argv[2:]]
ann = e8.load_slot(BF.MERGED, 1)
COL = {'A': (131, 41, 227), 'B': (157, 173, 0)}   # BGR: pink, teal
CHAIN = [('left_hip', 'left_knee', 'left_ankle'), ('right_hip', 'right_knee', 'right_ankle')]
for g, i in cases:
    i = int(i)
    f = next(x for x in ann[g]['frames'] if x['source_frame_index'] == i)
    pred = next(x for x in json.loads((D/'eval_inference_v77/rtmo_rtmw'/f'{g}.json').read_text(encoding='utf-8'))['frames'] if x['source_frame_index'] == i)['people']
    img = cv2.imread(str(D/'eval_keyframes_v79/packets'/g/'frames'/f'{i:05d}.png'))
    boxes = {a['athlete_id']: a['body_box'] for a in f['athletes'] if a['identity_visibility'] == 'identifiable'}
    assign = ev.match_athletes(boxes, pred)
    dim = (img * 0.55).astype('uint8'); img = cv2.addWeighted(img, 0.45, dim, 0.55, 0)
    for aid, pi in assign.items():
        if pi is None: continue
        p = pred[pi]; xy = {'left_hip': p['xy'][11], 'right_hip': p['xy'][12], **{k: v['xy'] for k, v in p['lower'].items()}}
        for ch in CHAIN:
            pts = [tuple(int(c) for c in xy[n]) for n in ch]
            for a, b in zip(pts, pts[1:]):
                for t in range(0, 20):
                    s = t / 20; e = (t + 0.5) / 20
                    cv2.line(img, (int(a[0] + (b[0]-a[0])*s), int(a[1] + (b[1]-a[1])*s)), (int(a[0] + (b[0]-a[0])*e), int(a[1] + (b[1]-a[1])*e)), COL[aid], 3, cv2.LINE_AA)
            for q in pts: cv2.circle(img, q, 11, COL[aid], 3, cv2.LINE_AA)
    for a in f['athletes']:
        for ch in CHAIN:
            pts = [a['keypoints'][n]['xy'] for n in ch]
            for p in pts:
                if p: cv2.circle(img, tuple(int(c) for c in p), 8, COL[a['athlete_id']], -1, cv2.LINE_AA); cv2.circle(img, tuple(int(c) for c in p), 8, (245, 245, 245), 2, cv2.LINE_AA)
    cv2.imwrite(str(OUT/f'case_{g}_{i}.png'), img)
    print(g, i, img.shape, assign)
