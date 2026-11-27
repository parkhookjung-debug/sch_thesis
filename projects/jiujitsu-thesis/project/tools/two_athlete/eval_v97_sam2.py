"""v97 candidate A, step 1 (.venv-tracking, GPU): SAM 2.1 video mask tracking of the two athletes (protocol v97 section 3A).
Prompts (eval_v97_prompts): at the pick keyframe, picked instance's body keypoints = positive, opponent's = negative.
Propagation over the same frames as the dense outputs (dev ~10 fps; Harmony4D all cam01 frames), re-encoded once into a
near-lossless temporary H.264 clip (scratch dir, deleted after use). Masks are made non-overlapping (per-pixel max logit).
Memory gate (SAMIDARE idea; --nogate disables): a non-conditioning frame whose two mask boxes have IoU > 0.5 is NOT kept as
memory (its own output is still used). Output: data/derived/two_athlete/nolabel_v97/sam2_{gate,nogate}/{dev,harmony}/<group>/
  kf_<frame>.png (uint8 label map 0 bg / 1 A / 2 B at full resolution, keyframes only) + track.json (per-frame boxes, areas, gated)."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from ultralytics.models.sam import SAM2VideoPredictor

ROOT = Path('D:/Assign/JIUJITSU')
D = ROOT/'data/derived/two_athlete/nolabel_v97'
FFMPEG = ROOT/'tools/ffmpeg/bin/ffmpeg.exe'
WEIGHTS = 'sam2.1_b.pt'
GATE_IOU = 0.5


def box_of(m):
    ys, xs = np.nonzero(m)
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)] if len(xs) else None


def iou(a, b):
    if a is None or b is None: return 0.0
    ix = max(0., min(a[2], b[2]) - max(a[0], b[0])); iy = max(0., min(a[3], b[3]) - max(a[1], b[1])); inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


class GatedPredictor(SAM2VideoPredictor):
    gate = True

    def inference(self, im, bboxes=None, points=None, labels=None, masks=None):
        out = super().inference(im, bboxes, points, labels, masks)
        frame = self.dataset.frame; od = self.inference_state['output_dict']
        key = 'cond_frame_outputs' if frame in od['cond_frame_outputs'] else 'non_cond_frame_outputs'
        cur = od[key][frame]; logits = cur['pred_masks'][:, 0].float()
        self.last = logits.detach().cpu(); self.last_gated = False
        if self.gate and key == 'non_cond_frame_outputs' and logits.shape[0] == 2:
            m = (logits > 0).cpu().numpy()
            if iou(box_of(m[0]), box_of(m[1])) > GATE_IOU:
                od['non_cond_frame_outputs'].pop(frame, None)
                for d in self.inference_state.get('output_dict_per_obj', {}).values(): d['non_cond_frame_outputs'].pop(frame, None)
                self.last_gated = True
        return out


def read_frames(src, frames):
    if src['kind'] == 'video':
        cap = cv2.VideoCapture(src['path']); want = set(frames)
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frames[0] - 60)); idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        while idx <= frames[-1]:
            ok, bgr = cap.read()
            if not ok: break
            if idx in want: yield idx, bgr
            idx += 1
        cap.release()
    else:
        from PIL import Image
        for f in frames:
            im = Image.open(Path(src['path'])/f'{f:05d}.jpg').convert('RGB'); W, H = im.size
            im = im.resize((round(W * src['scale']), round(H * src['scale'])), Image.BILINEAR)
            yield f, cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def full_res(logits, H, W, size=1024):
    """low-res logits (n,h,w) of the top-left letterboxed 1024 image -> (n,H,W) logits at the original size."""
    r = min(size / H, size / W)
    up = F.interpolate(logits[None], size=(size, size), mode='bilinear', align_corners=False)[0]
    up = up[:, :round(H * r), :round(W * r)]
    return F.interpolate(up[None], size=(H, W), mode='bilinear', align_corners=False)[0]


def run_group(pf, outdir, gate, box=False):
    doc = json.loads(pf.read_text(encoding='utf-8')); g = doc['group']
    od = outdir/g
    if (od/'track.json').exists(): return
    aids = [a for a in 'AB' if doc['prompts'][a]['pos']]
    tmp = Path(tempfile.mkdtemp(dir=os.environ.get('V97_SCRATCH')))
    clip = tmp/f'{g}.mp4'; order = []; proc = None
    for f, bgr in read_frames(doc['source'], doc['frames']):
        if proc is None:
            H, W = bgr.shape[:2]
            proc = subprocess.Popen([str(FFMPEG), '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', '10', '-i', '-',
                                     '-c:v', 'libx264', '-crf', '8', '-preset', 'fast', '-pix_fmt', 'yuv444p', str(clip)], stdin=subprocess.PIPE)
        proc.stdin.write(bgr.tobytes()); order.append(f)
    proc.stdin.close(); proc.wait()
    # pad point lists to equal length with label -1 (SAM "not a point")
    pts, labs = [], []
    for a in aids:
        p = doc['prompts'][a]['pos'] + doc['prompts'][a]['neg']; l = [1] * len(doc['prompts'][a]['pos']) + [0] * len(doc['prompts'][a]['neg'])
        pts.append(p); labs.append(l)
    n = max(len(p) for p in pts)
    pts = [p + [[0.0, 0.0]] * (n - len(p)) for p in pts]; labs = [l + [-1] * (n - len(l)) for l in labs]
    pred = GatedPredictor(overrides=dict(conf=0.0, task='segment', mode='predict', imgsz=1024, model=WEIGHTS, save=False, verbose=False))
    pred.gate = gate
    if box:   # exploratory variant (added after the Harmony4D point-prompt failure): picked instance boxes as prompts
        prompt = dict(bboxes=[doc['pick_boxes'][a] for a in aids])
    else:
        prompt = dict(points=pts, labels=labs)
    od.mkdir(parents=True, exist_ok=True); keys = set(doc['keyframes']); rows = []; t0 = time.time()
    for i, _ in enumerate(pred(source=str(clip), stream=True, **prompt)):
        f = order[i]; lg = full_res(pred.last.to(torch.float32), H, W)
        lab = np.zeros((H, W), np.uint8)
        if lg.shape[0]:
            best = lg.argmax(0).numpy(); pos = (lg.max(0).values > 0).numpy()
            for j, a in enumerate(aids): lab[(best == j) & pos] = 1 if a == 'A' else 2
        rows.append(dict(frame=f, gated=bool(pred.last_gated), **{a: dict(box=box_of(lab == (1 if a == 'A' else 2)), area=int((lab == (1 if a == 'A' else 2)).sum())) for a in 'AB'}))
        if f in keys: cv2.imwrite(str(od/f'kf_{f:05d}.png'), lab)
    pred.dataset = None; del pred; torch.cuda.empty_cache()
    for p in tmp.iterdir(): p.unlink()
    tmp.rmdir()
    (od/'track.json').write_text(json.dumps(dict(group=g, weights=WEIGHTS, gate=gate, box_prompt=box, gate_iou=GATE_IOU, athletes=aids, frames_in=len(doc['frames']),
                                                frames_out=len(rows), sec=round(time.time() - t0), rows=rows)), encoding='utf-8')
    print(dict(group=g, frames=len(rows), gated=sum(r['gated'] for r in rows), sec=round(time.time() - t0)), flush=True)


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    subset = sys.argv[1]; gate = '--nogate' not in sys.argv; box = '--box' in sys.argv
    outdir = D/(('sam2_box' if box else 'sam2_gate') if gate else 'sam2_nogate')/subset
    for pf in sorted((D/'prompts'/subset).glob('*.json')):
        if len(sys.argv) > 2 and not any(a == pf.stem for a in sys.argv[2:]):
            if any(not a.startswith('--') for a in sys.argv[2:]): continue
        run_group(pf, outdir, gate, box)


if __name__ == '__main__':
    main()
