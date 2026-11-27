"""v115 naming (.venv): at the athlete-pick keyframe k0 (excluded from scoring) match target 1/2 tracked masks to the GT body boxes
A/B (one-to-one, max IoU sum of mask box vs GT box) - the role of v101's one-time 'this one is A' pick. Failure (both chosen IoUs
< 0.1 or an empty mask at k0) -> both athletes missing for that group. Writes relabeled keyframe masks to track/T1a (bit0 = A, bit1 = B).
Also classifies the k0 masks with the v111d rule (reference only). Output followup12_v115/naming.json"""
import json
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'followup9_v111d')); sys.path.insert(0, str(HERE.parent/'followup9_v111')); sys.path.insert(0, str(HERE.parent))
import eval_v101_method as M
import eval_v77 as ev
import diag as Dg

F12 = M.D/'followup12_v115'


def bbox(m):
    ys, xs = np.nonzero(m)
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)] if len(xs) else None


def main():
    sys.stdout.reconfigure(encoding='utf-8'); res = []
    for ds in ('dev', 'holdout'):
        ann = M.load(ds)[0]
        for pf in sorted((F12/'prompts'/ds).glob('*.json')):
            d = json.loads(pf.read_text(encoding='utf-8')); g = d['group']; k0 = d['k0']
            raw = F12/'track/raw'/ds/g; out = F12/'track/T1a'/ds/g
            if not (raw/'track.json').exists(): res.append(dict(group=g, status='no_track')); continue
            f0 = next(x for x in ann[g]['frames'] if x['source_frame_index'] == k0)
            gt = {a['athlete_id']: (a['body_box'] if a['identity_visibility'] == 'identifiable' else None) for a in f0['athletes']}
            img = cv2.imdecode(np.fromfile(Dg.PACK[ds]/g/'frames'/f'{k0:05d}.png', np.uint8), cv2.IMREAD_COLOR)
            lab = cv2.imread(str(raw/f'kf_{k0:05d}.png'), cv2.IMREAD_GRAYSCALE)
            if lab is not None and lab.shape != img.shape[:2]: lab = cv2.resize(lab, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            m1 = None if lab is None else (lab & 1) > 0; m2 = None if lab is None else (lab & 2) > 0
            b1, b2 = (bbox(m1) if m1 is not None else None), (bbox(m2) if m2 is not None else None)
            io = lambda b, a: ev.iou(b, gt[a]) if (b and gt.get(a)) else 0.0
            keep = io(b1, 'A') + io(b2, 'B'); swap = io(b1, 'B') + io(b2, 'A')
            sw = swap > keep; chosen = (io(b1, 'B'), io(b2, 'A')) if sw else (io(b1, 'A'), io(b2, 'B'))
            fail = b1 is None or b2 is None or max(chosen) < 0.1
            out.mkdir(parents=True, exist_ok=True)
            for p in raw.glob('kf_*.png'):
                l = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                if fail: l = np.zeros_like(l)
                elif sw: l = (((l & 1) > 0).astype(np.uint8) << 1) | ((l & 2) > 0).astype(np.uint8)
                cv2.imwrite(str(out/p.name), l)
            shutil.copy(raw/'track.json', out/'track.json')
            fr = {f['source_frame_index']: f for f in ann[g]['frames'] if f['review_status'] == 'complete'}
            q = {}
            if not fail and lab is not None:
                ma, mb = (m2, m1) if sw else (m1, m2)
                for a, o, m in (('A', 'B', ma), ('B', 'A', mb)): q[a] = Dg.classify(m.astype(np.uint8), Dg.pts(fr[k0], a), Dg.pts(fr[k0], o))[0]
            res.append(dict(group=g, ds=ds, swapped=sw, iou=chosen, failed=fail, k0_quality=q))
            print(g, 'swap' if sw else 'keep', [round(x, 2) for x in chosen], 'FAIL' if fail else '', q, flush=True)
    (F12/'naming.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
