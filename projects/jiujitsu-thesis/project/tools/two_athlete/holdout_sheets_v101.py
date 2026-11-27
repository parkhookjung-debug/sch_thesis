"""v101 new set (copy of v96) screening sheets: thumbnails every STEP seconds (6 x 5 grid per sheet) with time stamps and a red border
where a scene cut is detected (HSV histogram distance between consecutive sampled frames). No pose/detection model.
Output: data/derived/two_athlete/holdout_v101/sheets/<video_id>_<n>.jpg + cuts.json"""
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'data/derived/two_athlete/holdout_v101/sheets'
STEP = 2.0
COLS, ROWS, TW = 6, 5, 300


def hist(f):
    h = cv2.calcHist([cv2.cvtColor(f, cv2.COLOR_BGR2HSV)], [0, 1], None, [32, 32], [0, 180, 0, 256]); return cv2.normalize(h, h).flatten()


def sheets(video, vid):
    cap = cv2.VideoCapture(str(video)); fps = cap.get(cv2.CAP_PROP_FPS); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    tiles, cuts, prev, idx = [], [], None, 0; step = max(1, int(round(fps * STEP)))
    while idx < n:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx); ok, f = cap.read()
        if not ok: break
        h = hist(f); cut = prev is not None and cv2.compareHist(prev, h, cv2.HISTCMP_BHATTACHARYYA) > 0.45; prev = h
        t = idx / fps; th = cv2.resize(f, (TW, int(TW * f.shape[0] / f.shape[1])))
        if cut: cuts.append(round(t, 1)); cv2.rectangle(th, (0, 0), (th.shape[1] - 1, th.shape[0] - 1), (0, 0, 255), 6)
        cv2.putText(th, f'{t:.0f}s', (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4); cv2.putText(th, f'{t:.0f}s', (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        tiles.append(th); idx += step
    cap.release()
    per = COLS * ROWS; out = []
    for s in range(0, len(tiles), per):
        chunk = tiles[s:s + per]; h = chunk[0].shape[0]
        chunk += [np.zeros_like(chunk[0])] * (per - len(chunk))
        grid = np.vstack([np.hstack(chunk[r * COLS:(r + 1) * COLS]) for r in range(ROWS)])
        p = OUT/f'{vid}_{s // per}.jpg'; cv2.imwrite(str(p), grid, [cv2.IMWRITE_JPEG_QUALITY, 70]); out.append(p.name)
    return dict(fps=fps, frames=n, duration_s=n / fps, cuts=cuts, sheets=out)


def main(videos):
    OUT.mkdir(parents=True, exist_ok=True); res = {}
    p = OUT/'cuts.json'
    if p.exists(): res = json.loads(p.read_text(encoding='utf-8'))
    for vid, path in videos:
        if vid in res: continue
        res[vid] = sheets(path, vid); print(vid, res[vid]['duration_s'], len(res[vid]['sheets']), 'cuts', len(res[vid]['cuts']), flush=True)
        p.write_text(json.dumps(res, indent=1), encoding='utf-8')


if __name__ == '__main__':
    pairs = [(a.split('=')[0], a.split('=')[1]) for a in sys.argv[1:]]
    main(pairs)
