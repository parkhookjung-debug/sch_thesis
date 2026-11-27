"""v114 pose (.venv-maskpose): P1 (mask-conditioned PMPose-S, frozen v111 pose loader) on the 5 test keyframes of each G81-G88
group for both conditions (box, click5). Empty mask -> missing. Output followup11_v114/pose/<cond>/<g>.json (not inspected before judging)."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'followup9_v111')); sys.path.insert(0, str(HERE.parent))
import pose as PV

D = Path('D:/Assign/JIUJITSU/data/derived/two_athlete'); H = D/'holdout_v101'; import os
F14 = Path(os.environ.get('V114_OUT', D/'followup11_v114'))


def main():
    sys.stdout.reconfigure(encoding='utf-8'); run, info = PV.loaders('P1')
    for c in ('box', 'click5'):
        for td in sorted((F14/'track'/c).glob('G8*')):
            g = td.name; target = F14/'pose'/c/f'{g}.json'
            if target.exists() or not (td/'track.json').exists(): continue
            man = json.loads((H/'packets'/g/'manifest.json').read_text(encoding='utf-8')); keys = [im['source_frame_index'] for im in man['images']][1:]
            out = {}
            for k in keys:
                p = td/f'kf_{k:05d}.png'; img = H/'packets'/g/'frames'/f'{k:05d}.png'
                if not p.exists(): out[str(k)] = {'A': dict(mode='none'), 'B': dict(mode='none')}; continue
                bgr = cv2.imdecode(np.fromfile(img, np.uint8), cv2.IMREAD_COLOR); lab = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                if lab.shape != bgr.shape[:2]: lab = cv2.resize(lab, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
                rec = {}
                for a in 'AB':
                    m = PV.amask(lab, a); b = PV.box_of(m)
                    rec[a] = dict(mode='mask', **run(bgr, b, m)) if b is not None else dict(mode='none')
                out[str(k)] = rec
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(dict(group=g, cond=c, info=info, frames=out)), encoding='utf-8'); print(dict(cond=c, group=g, keyframes=len(out)), flush=True)


if __name__ == '__main__':
    main()
