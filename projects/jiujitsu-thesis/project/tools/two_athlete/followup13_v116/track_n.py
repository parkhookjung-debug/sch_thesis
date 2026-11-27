"""v116 click-count conditions (.venv-dam4sam; plan docs/followup13_plan_v116.md). Start = k*, ground-truth body box (as v111 T1),
then a click sequence from the k* L0 lower-body annotation points (simulated clicks at annotated visible joint points, not mask centres):
  click 1 (always): positive at the own L0 point nearest the mean of the own L0 points;
  clicks 2..: one at a time - negative at the first included opponent L0 point (hip > knee > ankle), else positive at the first
              missing own L0 point, else stop.  Mask recomputed after every click (5-px dilated check).
Conditions: n1 = first click only, n3 = up to 3 clicks, n5 = up to 5 clicks. Sequences are prefixes of one another, so when a
condition's start masks equal an earlier condition's, that condition's track is copied (identical start -> identical tracking).
Output followup13_v116/track/T1n{1,3,5}/<subset>/<g>/. Usage: track_n.py <subset> [group ...]"""
import gc
import json
from pathlib import Path
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'followup10_v113')); sys.path.insert(0, str(HERE.parent/'followup9_v111')); sys.path.insert(0, str(HERE.parent))
import track_c as TC

import cv2
import numpy as np
import torch
from PIL import Image

D = TC.R.D; F10 = D/'followup10_v113'; F13 = D/'followup13_v116'
KER = np.ones((11, 11), np.uint8)
ORDER = ('left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_ankle', 'right_ankle')


def decode(t, box, pos, neg):
    from sam2.utils.transforms import SAM2Transforms
    st = t.inference_state
    _, _, feats, _, sizes = t.predictor._get_image_feature(st, 0, 1)
    tr = SAM2Transforms(resolution=t.predictor.image_size, mask_threshold=0.0, max_hole_area=0.0, max_sprinkle_area=0.0)
    dev = feats[0].device; H, W = t.img_height, t.img_width
    bc = tr.transform_boxes(torch.as_tensor([box], dtype=torch.float, device=dev), normalize=True, orig_hw=(H, W)).reshape(-1, 2, 2)
    if pos or neg:
        pc = tr.transform_coords(torch.as_tensor([pos + neg], dtype=torch.float, device=dev), normalize=True, orig_hw=(H, W))
        coords = torch.cat([pc, bc], dim=1); labels = torch.tensor([[1] * len(pos) + [0] * len(neg) + [2, 3]], dtype=torch.int, device=dev)
    else:
        coords = bc; labels = torch.tensor([[2, 3]], dtype=torch.int, device=dev)
    sp, de = t.predictor.sam_prompt_encoder(points=(coords, labels), boxes=None, masks=None)
    hr = []
    for i in range(2):
        _, b_, c_ = feats[i].shape; hr.append(feats[i].permute(1, 2, 0).view(b_, c_, sizes[i][0], sizes[i][1]))
    emb = feats[2] + t.predictor.no_mem_embed if t.predictor.directly_add_no_mem_embed else feats[2]
    _, b_, c_ = feats[2].shape; emb = emb.permute(1, 2, 0).view(b_, c_, sizes[2][0], sizes[2][1])
    low, _, _, _ = t.predictor.sam_mask_decoder(image_embeddings=emb, image_pe=t.predictor.sam_prompt_encoder.get_dense_pe(),
                                                 sparse_prompt_embeddings=sp, dense_prompt_embeddings=de, multimask_output=False,
                                                 repeat_image=False, high_res_features=hr)
    return (tr.postprocess_masks(low, (H, W)) > 0).squeeze(0).float().cpu().numpy()[0]


def inside(m, p):
    return 0 <= int(round(p[1])) < m.shape[0] and 0 <= int(round(p[0])) < m.shape[1] and m[int(round(p[1])), int(round(p[0]))] > 0


def sequence(t, im, box, own, opp):
    """Returns masks after 1, <=3, <=5 clicks and the click log."""
    t.img_width, t.img_height = im.width, im.height; t.inference_state = t.init_state_tw(); st = t.inference_state
    st['video_height'], st['video_width'] = im.size[1], im.size[0]; st['images'] = {0: t._prepare_image(im)}; st['num_frames'] = 1
    t.predictor.reset_state(st); t.predictor._get_image_feature(st, frame_idx=0, batch_size=1)
    pos, neg, log, masks = [], [], [], {}
    if own:
        cx, cy = np.mean([p[0] for p in own]), np.mean([p[1] for p in own])
        first = min(own, key=lambda p: (p[0] - cx) ** 2 + (p[1] - cy) ** 2); pos.append(list(first)); log.append(dict(n=1, kind='pos', xy=first, why='first'))
    m = decode(t, box, pos, neg); masks[1] = m
    for n in range(2, 6):
        dm = cv2.dilate(m.astype(np.uint8), KER)
        bad = [p for p in opp if inside(dm, p) and list(p) not in neg]; miss = [p for p in own if not inside(dm, p) and list(p) not in pos]
        if bad: neg.append(list(bad[0])); log.append(dict(n=n, kind='neg', xy=bad[0]))
        elif miss: pos.append(list(miss[0])); log.append(dict(n=n, kind='pos', xy=miss[0]))
        else: break
        m = decode(t, box, pos, neg); masks[n] = m
    get = lambda k: masks[max(x for x in masks if x <= k)]
    dm = cv2.dilate(m.astype(np.uint8), KER)
    final_fail = lambda mm: (any(inside(cv2.dilate(mm.astype(np.uint8), KER), p) for p in opp) or any(not inside(cv2.dilate(mm.astype(np.uint8), KER), p) for p in own))
    return {k: get(k) for k in (1, 3, 5)}, dict(clicks=log, n_clicks={k: min(k, len(log)) for k in (1, 3, 5)}, failed={k: bool(final_fail(get(k))) for k in (1, 3, 5)},
                                                 no_first_click=not own)


def main():
    from dam4sam_tracker import DAM4SAMTracker
    sys.stdout.reconfigure(encoding='utf-8'); subset = sys.argv[1]; only = set(sys.argv[2:])
    for pf in sorted((F10/'prompts'/subset).glob('*.json')):
        if only and pf.stem not in only: continue
        doc = json.loads(pf.read_text(encoding='utf-8')); g = doc['group']
        if g in {f'G{i}' for i in range(81, 200)}: raise SystemExit('G81+ must not be read')
        dirs = {k: F13/'track'/f'T1n{k}'/subset/g for k in (1, 3, 5)}
        if all((d/'track.json').exists() for d in dirs.values()): continue
        tc = TC.TV.gpu_temp()
        while tc is not None and tc > 90:
            print(dict(gpu_c=tc, action='waiting to cool'), flush=True); time.sleep(120); tc = TC.TV.gpu_temp()
            if tc is not None and tc < 80: break
        t0 = time.time(); s = doc['kstar']; st_ = doc['start'][str(s)]
        L0 = json.loads((F10/'points'/subset/f'{g}.json').read_text(encoding='utf-8'))['L0']
        im0 = Image.fromarray(next(x for f, x in TC.R.read_frames(doc['source'], [s])))
        M_, LOG = {}, {}
        for a in [x for x in 'AB' if x in st_]:
            o = 'B' if a == 'A' else 'A'; t = DAM4SAMTracker('sam21pp-L')
            with torch.no_grad():
                b = st_[a]['box']; M_[a], LOG[a] = sequence(t, im0, [b[0], b[1], b[2], b[3]], L0.get(a, []), L0.get(o, []))
            t.inference_state = None; del t.predictor; del t; gc.collect(); torch.cuda.empty_cache()
        prev = None; fr = doc['frames']; keys = set(doc['keyframes'])
        for k in (1, 3, 5):
            od = dirs[k]
            if (od/'track.json').exists(): prev = k; continue
            init = {a: M_[a][k] for a in M_}
            od.mkdir(parents=True, exist_ok=True)
            same = prev is not None and all(np.array_equal(M_[a][k], M_[a][prev]) for a in M_)
            if same:
                for p in dirs[prev].glob('*'): shutil.copy(p, od/p.name)
                tj = json.loads((od/'track.json').read_text(encoding='utf-8')); tj.update(variant=f'T1n{k}', copied_from=f'T1n{prev}', correction={a: dict(LOG[a], used=k) for a in LOG})
                (od/'track.json').write_text(json.dumps(tj), encoding='utf-8'); print(dict(group=g, cond=k, copied=prev), flush=True); prev = k; continue
            rows = TC.run_pass(doc, [f for f in fr if f >= s], s, init, keys, od)
            bwd = [f for f in fr if f <= s][::-1]
            if len(bwd) > 1: rows = TC.run_pass(doc, bwd, s, init, keys - {s}, od)[::-1][:-1] + rows
            (od/'track.json').write_text(json.dumps(dict(group=g, variant=f'T1n{k}', start_frame=s, correction={a: dict(LOG[a], used=k) for a in LOG},
                                                        frames_out=len(rows), rows=rows)), encoding='utf-8')
            print(dict(group=g, cond=k, clicks={a: LOG[a]['n_clicks'][k] for a in LOG}, sec=round(time.time() - t0), gpu_c=TC.TV.gpu_temp()), flush=True)
            prev = k


if __name__ == '__main__':
    main()
