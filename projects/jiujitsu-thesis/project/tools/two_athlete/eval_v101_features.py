"""v101 (.venv): torso colour histograms (same definition as v100) for every dense detection of other datasets.
  holdout : G71-G80 (now development data) from the source videos
  harmony : Harmony4D test sequences from the fetched cam01 JPEGs (downsized x0.5 as in v82)
  new     : new independent groups (G81~) once their dense outputs exist
Output: data/derived/two_athlete/followup3_v101/appearance/<dataset>/<g>.json"""
import json
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_v100_dev_identity as I

ROOT = HERE.parent.parent
D = ROOT/'data/derived/two_athlete'
F = D/'followup3_v101'
SETS = {'holdout': (D/'holdout_v96/dense', lambda g: ('video', json.loads((D/'holdout_v96/packets'/g/'packet_v79.json').read_text(encoding='utf-8'))['video_path'])),
        'harmony': (D/'nolabel_v97/harmony/dense', lambda g: ('jpg', ROOT/'data/external/harmony4d_v97_dense'/g)),
        'new': (D/'holdout_v101/dense', lambda g: ('video', json.loads((D/'holdout_v101/packets'/g/'packet_v79.json').read_text(encoding='utf-8'))['video_path']))}


def frames_of(kind, src, want):
    if kind == 'video':
        cap = cv2.VideoCapture(str(src)); cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, want[0] - 60)); idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES)); ws = set(want)
        while idx <= want[-1]:
            ok, bgr = cap.read()
            if not ok: break
            if idx in ws: yield idx, bgr
            idx += 1
        cap.release()
    else:
        for f in want:
            im = cv2.imdecode(np.fromfile(Path(src)/f'{f:05d}.jpg', np.uint8), cv2.IMREAD_COLOR)
            yield f, cv2.resize(im, (round(im.shape[1] * 0.5), round(im.shape[0] * 0.5)), interpolation=cv2.INTER_LINEAR)


def main(ds):
    dense, src = SETS[ds]; out = F/'appearance'/ds; out.mkdir(parents=True, exist_ok=True)
    for dp in sorted(dense.glob('*.json')):
        dd = json.loads(dp.read_text(encoding='utf-8')); g = dd['group']
        if (out/f'{g}.json').exists(): continue
        byi = {f['frame']: f for f in dd['frames']}; kind, s = src(g); res = {}
        for idx, bgr in frames_of(kind, s, sorted(byi)): res[str(idx)] = [I.hist(bgr, p) for p in byi[idx]['people']]
        (out/f'{g}.json').write_text(json.dumps(res), encoding='utf-8'); print(ds, g, len(res), flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
