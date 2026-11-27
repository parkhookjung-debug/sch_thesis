"""v111 tracking (.venv-dam4sam; plan docs/followup9_plan_v111.md). DAM4SAM sam21pp-L (same code/weights/settings as v102/v106, DRM on).
T1 = start at k* with the body box, propagate forward and backward;  T2 = k* with box + torso clicks (own +, other -), both ways;
T3 = start at k0 with box + torso clicks, forward only. Output followup9_v111/track/<T>/<subset>/<g>/{track.json, kf_<frame>.png}
(same layout as v102: bit0 = A mask, bit1 = B mask). Usage: track.py <T1|T2|T3> <subset>"""
import json
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import eval_v102_dam4sam as R     # chdir to the DAM4SAM repo, read_frames, box_of

import cv2
import numpy as np
import torch
from PIL import Image

F9 = R.D/'followup9_v111'
BLOCK = {f'G{i}' for i in range(81, 89)}


def gpu_temp():
    try:
        return int(subprocess.run(['nvidia-smi', '--query-gpu=temperature.gpu', '--format=csv,noheader'], capture_output=True, text=True, timeout=10).stdout.split()[0])
    except Exception: return None


def make_init(t, pos, neg):
    """box + optional points -> init mask, same decoder path as DAM4SAMTracker.estimate_mask_from_box (labels: 2/3 box corners, 1 pos, 0 neg)."""
    orig = t.estimate_mask_from_box
    if pos is None: return orig
    def est(bbox):
        _, _, feats, _, sizes = t.predictor._get_image_feature(t.inference_state, 0, 1)
        from sam2.utils.transforms import SAM2Transforms
        tr = SAM2Transforms(resolution=t.predictor.image_size, mask_threshold=0.0, max_hole_area=0.0, max_sprinkle_area=0.0)
        dev = feats[0].device; H, W = t.img_height, t.img_width
        box = torch.as_tensor([[bbox[0], bbox[1], bbox[0] + bbox[2], bbox[1] + bbox[3]]], dtype=torch.float, device=dev)
        bc = tr.transform_boxes(box, normalize=True, orig_hw=(H, W)).reshape(-1, 2, 2)
        pts = [pos] + ([neg] if neg is not None else []); lab = [1] + ([0] if neg is not None else [])
        pc = tr.transform_coords(torch.as_tensor([pts], dtype=torch.float, device=dev), normalize=True, orig_hw=(H, W))
        coords = torch.cat([pc, bc], dim=1); labels = torch.tensor([lab + [2, 3]], dtype=torch.int, device=dev)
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
    return est


def run_pass(doc, frames, start, clicks, keys, od):
    from dam4sam_tracker import DAM4SAMTracker
    st = doc['start'][str(start)]; aids = [a for a in 'AB' if a in st]; trk = {}; rows = []; seen = {}
    for a in aids: trk[a] = DAM4SAMTracker('sam21pp-L')
    it = R.read_frames(doc['source'], frames) if frames == sorted(frames) else reversed(list(R.read_frames(doc['source'], sorted(frames))))
    for n, (f, rgb) in enumerate(it):
        im = Image.fromarray(rgb); masks = {}
        for a, t in trk.items():
            if n == 0:
                b = st[a]['box']; other = [x for x in aids if x != a]
                pos = st[a]['click'] if clicks else None; neg = st[other[0]]['click'] if clicks and other else None
                t.estimate_mask_from_box = make_init(t, pos, neg)
                masks[a] = t.initialize(im, None, bbox=[b[0], b[1], b[2] - b[0], b[3] - b[1]])['pred_mask']
                seen[a] = dict(init_area=int(masks[a].sum()))
            else:
                masks[a] = t.track(im)['pred_mask']
        rows.append(dict(frame=f, **{a: dict(box=R.box_of(masks[a]) if a in masks else None, area=int(masks[a].sum()) if a in masks else 0) for a in 'AB'}))
        if f in keys:
            lab = np.zeros(rgb.shape[:2], np.uint8)
            if 'A' in masks: lab |= masks['A'].astype(np.uint8)
            if 'B' in masks: lab |= (masks['B'].astype(np.uint8) << 1)
            cv2.imwrite(str(od/f'kf_{f:05d}.png'), lab)
    for t in trk.values(): del t.predictor
    trk.clear(); torch.cuda.empty_cache()
    return rows, seen


def main():
    sys.stdout.reconfigure(encoding='utf-8'); T, subset = sys.argv[1], sys.argv[2]; only = set(sys.argv[3:])
    for pf in sorted((F9/'prompts'/subset).glob('*.json')):
        if only and pf.stem not in only: continue
        doc = json.loads(pf.read_text(encoding='utf-8')); g = doc['group']
        if g in BLOCK: raise SystemExit('G81-G88 must not be read')
        od = F9/'track'/T/subset/g
        if (od/'track.json').exists(): continue
        tc = gpu_temp()
        while tc is not None and tc > 90:     # wait until the GPU has cooled, then resume (finished groups are kept)
            print(dict(gpu_c=tc, action='GPU > 90C: waiting to cool below 80C'), flush=True); time.sleep(120); tc = gpu_temp()
            if tc is not None and tc < 80: break
        od.mkdir(parents=True, exist_ok=True); t0 = time.time(); fr = doc['frames']; keys = set(doc['keyframes'])
        start = doc['k0'] if T == 'T3' else doc['kstar']; clicks = T in ('T2', 'T3')
        if str(start) not in doc['start']: (od/'FAILED.txt').write_text('start frame has no identifiable athlete', encoding='utf-8'); continue
        fwd = [f for f in fr if f >= start]; bwd = [f for f in fr if f <= start][::-1]
        rows, seen = run_pass(doc, fwd, start, clicks, keys, od)
        if T != 'T3' and len(bwd) > 1:
            rb, _ = run_pass(doc, bwd, start, clicks, keys - {start}, od); rows = rb[::-1][:-1] + rows
        (od/'track.json').write_text(json.dumps(dict(group=g, variant=T, tracker='DAM4SAM sam21pp-L', commit='aad389b', start_frame=start, clicks=clicks,
                                                    athletes=list(doc['start'][str(start)]), init=seen, frames_out=len(rows), sec=round(time.time() - t0), rows=rows)), encoding='utf-8')
        print(dict(T=T, subset=subset, group=g, start=start, frames=len(rows), sec=round(time.time() - t0), gpu_c=gpu_temp()), flush=True)


if __name__ == '__main__':
    main()
