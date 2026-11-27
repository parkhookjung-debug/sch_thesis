"""v76 automatic scan of CC sources: shot cuts (ffmpeg scene score) + 1 fps person boxes (local yolo11x-pose).
Outputs are screening proxies only (no labels, no ground truth)."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path('D:/Assign/JIUJITSU')
DERIVED = ROOT/'data/derived/two_athlete'
FFMPEG = ROOT/'tools/ffmpeg/bin/ffmpeg.exe'
MODEL = DERIVED/'models/yolo11x-pose.pt'
SOURCE_DIRS = [('v73_gated', DERIVED/'heel_youtube_bulk_v73/gated/sources'),
               ('v75_new', DERIVED/'heel_youtube_collect_v75/sources'),
               ('v75_retry_v73', DERIVED/'heel_youtube_collect_v75/retry_v73_gated')]


def sources():
    rows = []
    for origin, base in SOURCE_DIRS:
        for receipt in sorted(base.glob('*/receipt.json')):
            folder = receipt.parent
            meta = json.loads((folder/'metadata.json').read_text(encoding='utf-8'))
            rows.append(dict(video_id=folder.name, origin=origin, path=str(folder/'source.mp4'),
                             receipt=json.loads(receipt.read_text(encoding='utf-8')), meta=meta))
    return rows


def write(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True), encoding='utf-8')
    tmp.replace(path)


def cuts(path):
    r = subprocess.run([str(FFMPEG), '-hide_banner', '-nostats', '-i', path, '-an', '-vf',
                        "scale=320:-2,select='gt(scene,0.35)',showinfo", '-f', 'null', '-'],
                       capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=3600)
    return [float(m) for m in re.findall(r'pts_time:([0-9.]+)', r.stderr)]


def detect(model, path, fps=1.0):
    import cv2
    cap = cv2.VideoCapture(path); native = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    samples = []; t = 0.0
    limit = (total/native if total > 0 else 4*3600) + 1   # guard: some files keep returning frames after seeking past the end
    while t < limit:
        cap.set(cv2.CAP_PROP_POS_MSEC, t*1000.0)
        ok, frame = cap.read()
        if not ok: break
        res = model.predict(frame, conf=0.3, classes=[0], verbose=False, imgsz=640)[0]
        people = []
        if res.boxes is not None and len(res.boxes):
            boxes = res.boxes.xyxy.cpu().numpy().tolist(); conf = res.boxes.conf.cpu().numpy().tolist()
            kp = res.keypoints.data.cpu().numpy().tolist() if res.keypoints is not None else [None]*len(boxes)
            for b, c, k in zip(boxes, conf, kp):
                people.append(dict(box=[round(v, 1) for v in b], conf=round(c, 3),
                                   lower=[[round(p[0], 1), round(p[1], 1), round(p[2], 3)] for p in k[13:17]] if k else None))
        samples.append(dict(t=round(t, 3), people=people))
        t += 1.0/fps
    cap.release()
    return dict(native_fps=native, frame_count=total, width=w, height=h, samples=samples)


def main(out):
    from ultralytics import YOLO
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(MODEL))
    rows = sources()
    for i, row in enumerate(rows):
        p = out/(row['video_id']+'.json')
        if p.exists(): continue
        scan = detect(model, row['path'])
        scan.update(video_id=row['video_id'], origin=row['origin'], path=row['path'], cuts=cuts(row['path']),
                    source_sha256=row['receipt']['source_sha256'], model='yolo11x-pose.pt', sample_fps=1.0,
                    proxy_only=True, ground_truth=False)
        write(p, scan)
        print(dict(i=i+1, total=len(rows), id=row['video_id'], samples=len(scan['samples']), cuts=len(scan['cuts'])), flush=True)


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('--output', type=Path, default=DERIVED/'segment_selection_v76/scan')
    main(a.parse_args().output)
