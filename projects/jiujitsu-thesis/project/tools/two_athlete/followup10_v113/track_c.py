"""v113 tracking with a corrected start mask (.venv-dam4sam; plan docs/followup10_plan_v113.md).
T1 setting (k* body box, forward + backward DAM4SAM), but the start mask is corrected first: up to 3 rounds of
negative clicks on included opponent L0 lower-body points and positive clicks on missing own L0 points (5-px dilated check).
If neither athlete needs a click, the stored v111 T1 track is copied (identical start mask -> identical track).
Output followup10_v113/track/T1c/<subset>/<g>/{track.json, kf_*.png}. Usage: track_c.py <subset>"""
import json
from pathlib import Path
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'followup9_v111')); sys.path.insert(0, str(HERE.parent))
import track as TV        # v111 tracker helpers (imports eval_v102_dam4sam as R; chdir to DAM4SAM repo)

import cv2
import numpy as np
import torch
from PIL import Image

R = TV.R
F9 = R.D/'followup9_v111'; F10 = R.D/'followup10_v113'
KER = np.ones((11, 11), np.uint8)


def check(mask, own, opp):
    m = cv2.dilate(mask.astype(np.uint8), KER)
    ins = lambda p: 0 <= int(round(p[1])) < m.shape[0] and 0 <= int(round(p[0])) < m.shape[1] and m[int(round(p[1])), int(round(p[0]))] > 0
    return [p for p in opp if ins(p)], [p for p in own if not ins(p)]


def corrected_mask(t, im, box, own, opp):
    """Same decoder path as v111 make_init, with accumulated clicks. Returns (mask, log)."""
    from dam4sam_tracker import DAM4SAMTracker  # noqa (tracker already built)
    pos, neg, log = [], [], []
    t.img_width, t.img_height = im.width, im.height
    t.inference_state = t.init_state_tw(); st = t.inference_state
    st['video_height'], st['video_width'] = im.size[1], im.size[0]; st['images'] = {0: t._prepare_image(im)}; st['num_frames'] = 1
    t.predictor.reset_state(st); t.predictor._get_image_feature(st, frame_idx=0, batch_size=1)
    bb = [box[0], box[1], box[2] - box[0], box[3] - box[1]]
    def run(pos, neg):
        if not pos and not neg: return TV.make_init(t, None, None)(bb)
        # make_init supports one pos + one neg; generalise to lists
        from sam2.utils.transforms import SAM2Transforms
        _, _, feats, _, sizes = t.predictor._get_image_feature(st, 0, 1)
        tr = SAM2Transforms(resolution=t.predictor.image_size, mask_threshold=0.0, max_hole_area=0.0, max_sprinkle_area=0.0)
        dev = feats[0].device; H, W = t.img_height, t.img_width
        bx = torch.as_tensor([[box[0], box[1], box[2], box[3]]], dtype=torch.float, device=dev)
        bc = tr.transform_boxes(bx, normalize=True, orig_hw=(H, W)).reshape(-1, 2, 2)
        pc = tr.transform_coords(torch.as_tensor([pos + neg], dtype=torch.float, device=dev), normalize=True, orig_hw=(H, W))
        coords = torch.cat([pc, bc], dim=1); labels = torch.tensor([[1] * len(pos) + [0] * len(neg) + [2, 3]], dtype=torch.int, device=dev)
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
    m = run(pos, neg)
    for it in range(3):
        bad_opp, miss_own = check(m, own, opp); log.append(dict(round=it, opp_in=len(bad_opp), own_missing=len(miss_own)))
        if not bad_opp and not miss_own: break
        neg += [list(p) for p in bad_opp if list(p) not in neg]; pos += [list(p) for p in miss_own if list(p) not in pos]
        m = run(pos, neg)
    bad_opp, miss_own = check(m, own, opp); log.append(dict(final=True, opp_in=len(bad_opp), own_missing=len(miss_own)))
    return m, dict(rounds=log, n_pos=len(pos), n_neg=len(neg))


def run_pass(doc, frames, start, init_masks, keys, od):
    from dam4sam_tracker import DAM4SAMTracker
    aids = list(init_masks); trk = {a: DAM4SAMTracker('sam21pp-L') for a in aids}; rows = []
    it = R.read_frames(doc['source'], frames) if frames == sorted(frames) else reversed(list(R.read_frames(doc['source'], sorted(frames))))
    for n, (f, rgb) in enumerate(it):
        im = Image.fromarray(rgb); masks = {}
        for a, t in trk.items():
            masks[a] = t.initialize(im, init_masks[a].astype(np.uint8))['pred_mask'] if n == 0 else t.track(im)['pred_mask']
        rows.append(dict(frame=f, **{a: dict(box=R.box_of(masks[a]) if a in masks else None, area=int(masks[a].sum()) if a in masks else 0) for a in 'AB'}))
        if f in keys:
            lab = np.zeros(rgb.shape[:2], np.uint8)
            if 'A' in masks: lab |= masks['A'].astype(np.uint8)
            if 'B' in masks: lab |= (masks['B'].astype(np.uint8) << 1)
            cv2.imwrite(str(od/f'kf_{f:05d}.png'), lab)
    for t in trk.values(): del t.predictor
    trk.clear(); torch.cuda.empty_cache()
    return rows


def main():
    from dam4sam_tracker import DAM4SAMTracker
    sys.stdout.reconfigure(encoding='utf-8'); subset = sys.argv[1]; only = set(sys.argv[2:])
    for pf in sorted((F10/'prompts'/subset).glob('*.json')):
        if only and pf.stem not in only: continue
        doc = json.loads(pf.read_text(encoding='utf-8')); g = doc['group']
        if g in {f'G{i}' for i in range(81, 200)}: raise SystemExit('G81+ must not be read')
        od = F10/'track'/'T1c'/subset/g
        if (od/'track.json').exists(): continue
        tc = TV.gpu_temp()
        while tc is not None and tc > 90:
            print(dict(gpu_c=tc, action='waiting to cool'), flush=True); time.sleep(120); tc = TV.gpu_temp()
            if tc is not None and tc < 80: break
        od.mkdir(parents=True, exist_ok=True); t0 = time.time(); s = doc['kstar']; st = doc['start'][str(s)]
        L0 = json.loads((F10/'points'/subset/f'{g}.json').read_text(encoding='utf-8'))['L0']
        rgb0 = next(x for f, x in R.read_frames(doc['source'], [s]))
        im0 = Image.fromarray(rgb0); init, cost = {}, {}
        for a in [x for x in 'AB' if x in st]:
            o = 'B' if a == 'A' else 'A'; t = DAM4SAMTracker('sam21pp-L')
            with torch.no_grad():
                init[a], cost[a] = corrected_mask(t, im0, st[a]['box'], L0.get(a, []), L0.get(o, []))
            t.inference_state = None; del t.predictor; del t; import gc; gc.collect(); torch.cuda.empty_cache()   # free all correction-tracker GPU state
        clicks = sum(c['n_pos'] + c['n_neg'] for c in cost.values())
        if clicks == 0:
            src = F9/'track'/'T1'/subset/g
            for p in src.glob('kf_*.png'): shutil.copy(p, od/p.name)
            full = json.loads((src/'track.json').read_text(encoding='utf-8'))
            (od/'track.json').write_text(json.dumps(dict(full, variant='T1c', copied_from_T1='no clicks needed -> identical start mask', correction=cost)), encoding='utf-8')
            print(dict(group=g, clicks=0, copied=True), flush=True); continue
        fr = doc['frames']; keys = set(doc['keyframes'])
        rows = run_pass(doc, [f for f in fr if f >= s], s, init, keys, od)
        bwd = [f for f in fr if f <= s][::-1]
        if len(bwd) > 1: rows = run_pass(doc, bwd, s, init, keys - {s}, od)[::-1][:-1] + rows
        (od/'track.json').write_text(json.dumps(dict(group=g, variant='T1c', start_frame=s, correction=cost, athletes=list(init), frames_out=len(rows),
                                                    sec=round(time.time() - t0), rows=rows)), encoding='utf-8')
        print(dict(group=g, clicks=clicks, frames=len(rows), sec=round(time.time() - t0), gpu_c=TV.gpu_temp()), flush=True)


if __name__ == '__main__':
    main()
