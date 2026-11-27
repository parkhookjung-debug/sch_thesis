"""v119 joint prompts with SAM 3D Body (.venv-sam3d, GPU; plan docs/followup16_plan_v119.md addendum 1). Official code untouched: forward_step(body)
then the model's own run_keypoint_prompt. Prompt = (x, y, MHR70 joint) with x,y in crop coordinates [0,1]; people without a prompt get the official
dummy (label -2). All clicks are simulated from ground truth (L0 knees/ankles). Never touches G81+.
Usage: sam3d_prompt.py a | b
Output: data/derived/two_athlete/followup16_v119/{stage_a.json, inference/<cond>/<g>.json, clicks_b.json}"""
import json
from pathlib import Path
import random
import sys
import time

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'models_v108')); sys.path.insert(0, str(HERE.parent))
import infer as I
import eval_v77 as ev
import eval_v78 as e8

OUT = I.D/'followup16_v119'; B = I.B; REPO = I.D/'vendor/sam-3d-body'; CK = I.D/'models/v109/sam-3d-body-dinov3'
MHR = dict(left_hip=9, right_hip=10, left_knee=11, right_knee=12, left_ankle=13, right_ankle=14)
CLICKABLE = ('left_knee', 'right_knee', 'left_ankle', 'right_ankle')


def to_coco(k70):
    xy = np.zeros((17, 2), np.float32); sc = np.zeros(17, np.float32)
    xy[0:9] = k70[0:9]; sc[0:9] = 1.0; xy[11:17] = k70[9:15]; sc[11:17] = 1.0
    return xy, sc


def load():
    import torch
    sys.path.insert(0, str(REPO))
    from sam_3d_body import load_sam_3d_body, SAM3DBodyEstimator
    from sam_3d_body.data.utils.prepare_batch import prepare_batch
    from sam_3d_body.utils import recursive_to
    model, cfg = load_sam_3d_body(str(CK/'model.ckpt'), device='cuda', mhr_path=str(CK/'assets/mhr_model.pt'))
    return torch, model, cfg, SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=cfg), prepare_batch, recursive_to


class Runner:
    def __init__(self):
        self.torch, self.model, self.cfg, self.est, self.prep, self.rt = load(); self.size = np.array(self.cfg.MODEL.IMAGE_SIZE, np.float32)

    def base(self, rgb, boxes):
        batch = self.rt(self.prep(rgb, self.est.transform, boxes, None, None), 'cuda'); self.model._initialize_batch(batch)
        out = self.model.run_inference(rgb, batch, inference_type='body')
        return batch, out

    @staticmethod
    def k2d(out):
        return out['mhr']['pred_keypoints_2d'].detach().cpu().numpy()[..., :2]

    def in_crop(self, batch, i, x, y):
        c = batch['affine_trans'][0].cpu().numpy()[i] @ np.array([x, y, 1.0], np.float32) / self.size
        return bool(0 < c[0] < 1 and 0 < c[1] < 1)

    def prompt(self, batch, out, prompts):
        """prompts: per person list of (mhr_idx, x_px, y_px) in full-image pixels"""
        torch = self.torch; n = max(1, max(len(p) for p in prompts)); P = len(prompts); kp = torch.zeros((P, n, 3)).to(batch['img']); kp[:, :, 2] = -2
        at = batch['affine_trans'][0].cpu().numpy()   # person x 2 x 3, full -> crop
        for i, ps in enumerate(prompts):
            for k, (j, x, y) in enumerate(ps):
                c = at[i] @ np.array([x, y, 1.0], np.float32); kp[i, k, 0], kp[i, k, 1], kp[i, k, 2] = float(c[0] / self.size[0]), float(c[1] / self.size[1]), j
        res, _ = self.model.run_keypoint_prompt(batch, dict(out), kp)
        return res


def frames():
    """annotated frames with both the RTMO boxes and the GT athletes"""
    meta = {g: v for g, v in json.loads((B/'group_meta.json').read_text(encoding='utf-8'))['groups'].items() if v['decision'] == 'include'}
    ann = {g: r for g, r in e8.load_slot(B/'annotations', 1).items() if g in meta}
    assert not any(g in {f'G{i}' for i in range(81, 200)} for g in ann)
    for g in sorted(ann):
        pk = I.packet(g); bxs, _ = I.boxes_for(g, 'det')
        for f in ann[g]['frames']:
            if f['review_status'] != 'complete' or f['shot_or_replay_transition'] is True: continue
            i = f['source_frame_index']
            if not bxs.get(i): continue
            yield g, i, pk, bxs[i], f


def read(pk, i):
    return cv2.cvtColor(cv2.imdecode(np.fromfile(pk/'frames'/f'{i:05d}.png', np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def link(f, bx):
    """GT athlete -> box index via the paper's own IoU linking"""
    boxes = {a['athlete_id']: (a['body_box'] if a['identity_visibility'] == 'identifiable' else None) for a in f['athletes']}
    return ev.match_athletes(boxes, [dict(box_xyxy=b, detector_score=d) for b, d in bx])


def l0(a, names=CLICKABLE):
    return {n: a['keypoints'][n]['xy'] for n in names if a['keypoints'][n]['occlusion'] == 'L0' and a['keypoints'][n]['xy'] is not None}


def stage_a():
    R = Runner(); torch = R.torch; res = {}
    fr = list(frames()); random.Random(119).shuffle(fr); dif = []
    for g, i, pk, bx, f in fr[:10]:
        p = I.D/'models_v109/inference/sam3d_det'/f'{g}.json'
        doc = {x['source_frame_index']: x for x in json.loads(p.read_text(encoding='utf-8'))['frames']}[i]
        boxes = np.array([b for b, _ in bx], np.float32).reshape(-1, 4)
        with torch.no_grad(): _, o = R.base(read(pk, i), boxes)
        k = R.k2d(o)
        for b_, pp in enumerate(doc['people']):
            for n, j in MHR.items(): dif.append(float(np.linalg.norm(k[b_, j] - np.array(pp['lower'][n]['xy']))))
    res['a1_median_px'] = float(np.median(dif)); res['a1_pass'] = res['a1_median_px'] <= 5; print('A1', res['a1_median_px'], flush=True)
    if not res['a1_pass']:
        (OUT/'stage_a.json').write_text(json.dumps(res, indent=1)); return
    rows = []; used = 0
    for g, i, pk, bx, f in fr:
        if used >= 20: break
        ath = {a['athlete_id']: a for a in f['athletes']}; ln = link(f, bx)
        if ln.get('A') is None or ln.get('B') is None: continue
        c = [(t, n) for t, o_ in (('A', 'B'), ('B', 'A')) for n in l0(ath[t]) if n in l0(ath[o_])]
        if not c: continue
        t, n = c[0]; o_ = 'B' if t == 'A' else 'A'; rgb = read(pk, i); boxes = np.array([b for b, _ in bx], np.float32).reshape(-1, 4); ib, ob = ln[t], ln[o_]; j = MHR[n]
        with torch.no_grad():
            batch, out = R.base(rgb, boxes); k0 = R.k2d(out).copy()
            for kind, xy in (('right', l0(ath[t])[n]), ('other', l0(ath[o_])[n])):
                if not R.in_crop(batch, ib, xy[0], xy[1]): continue
                ps = [[] for _ in bx]; ps[ib] = [(j, xy[0], xy[1])]
                k1 = R.k2d(R.prompt(batch, out, ps))
                mv = lambda who: float(np.median(np.linalg.norm((k1 - k0)[who, 9:15], axis=1)))
                rows.append(dict(g=g, f=i, kind=kind, before=float(np.linalg.norm(k0[ib, j] - xy)), after=float(np.linalg.norm(k1[ib, j] - xy)), move_target=mv(ib), move_other=mv(ob)))
        used += 1; print(rows[-2:], flush=True)
    a = [r for r in rows if r['kind'] == 'right']
    res['closer_rate'] = sum(r['after'] < r['before'] for r in a) / max(1, len(a)); res['closer_rate_other'] = sum(r['after'] < r['before'] for r in rows if r['kind'] == 'other') / max(1, len(a))
    res['median_after_px'] = float(np.median([r['after'] for r in a])); res['median_before_px'] = float(np.median([r['before'] for r in a]))
    res['median_move_target'] = float(np.median([r['move_target'] for r in a])); res['median_move_other'] = float(np.median([r['move_other'] for r in a]))
    res['a2_pass'] = res['closer_rate'] >= 0.8 and res['median_move_other'] < res['median_move_target']; res['rows'] = rows
    (OUT/'stage_a.json').write_text(json.dumps(res, indent=1)); print({k: v for k, v in res.items() if k != 'rows'}, flush=True)


def stage_b():
    R = Runner(); torch = R.torch; docs = {c: {} for c in ('J0', 'J1', 'J2', 'J2over')}; clicks = {}; t0 = time.time(); n = 0
    for g, i, pk, bx, f in frames():
        boxes = np.array([b for b, _ in bx], np.float32).reshape(-1, 4); rgb = read(pk, i); ath = {a['athlete_id']: a for a in f['athletes']}; ln = link(f, bx)
        with torch.no_grad():
            batch, out = R.base(rgb, boxes); k0 = R.k2d(out).copy(); sel = [[] for _ in bx]
            for aid, a in ath.items():
                b_ = ln.get(aid)
                if b_ is None or a['lr_uncertain']: continue
                c = {nm: xy for nm, xy in l0(a).items() if R.in_crop(batch, b_, xy[0], xy[1])}   # a point outside the crop cannot be prompted
                order = sorted(c, key=lambda nm: -float(np.linalg.norm(k0[b_, MHR[nm]] - np.array(c[nm]))))[:2]
                sel[b_] = [(MHR[nm], float(c[nm][0]), float(c[nm][1])) for nm in order]
                clicks.setdefault(g, {}).setdefault(str(i), {})[aid] = order
            pr = lambda m: [[x for x in s[:m]] for s in sel]
            res = {'J0': k0}
            if any(sel):
                res['J1'] = R.k2d(R.prompt(batch, out, pr(1))).copy(); res['J2'] = R.k2d(R.prompt(batch, out, pr(2))).copy()
            else: res['J1'] = k0; res['J2'] = k0
            ov = k0.copy()
            for b_, s in enumerate(sel):
                for j, x, y in s: ov[b_, j] = (x, y)
            res['J2over'] = ov
        for c, k in res.items():
            pe = []
            for b_, (b, ds) in enumerate(bx):
                xy, sc = to_coco(k[b_]); pe.append(I.person(b, ds, xy, sc, 'coco17_from_mhr70'))
            docs[c].setdefault(g, []).append(dict(source_frame_index=i, people=pe))
        n += 1
        if n % 25 == 0: print(dict(frames=n, sec=round(time.time() - t0), gpu_c=I.guard()), flush=True)
    for c, d in docs.items():
        od = OUT/'inference'/c; od.mkdir(parents=True, exist_ok=True)
        for g, rows in d.items(): (od/f'{g}.json').write_text(json.dumps(dict(schema='eval-inference-v119', model=c, source_group=g, frames=rows, not_ground_truth=True), ensure_ascii=False), encoding='utf-8')
    (OUT/'clicks_b.json').write_text(json.dumps(clicks), encoding='utf-8'); print('done', n, round(time.time() - t0), flush=True)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8'); (dict(a=stage_a, b=stage_b))[sys.argv[1]]()
