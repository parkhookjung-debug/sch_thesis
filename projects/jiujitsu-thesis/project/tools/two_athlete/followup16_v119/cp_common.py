"""v119 Click-Pose loader (.venv-clickpose). Official code (vendor/Click-Pose @31d72bb, IDEA License 1.0, non-commercial research), official
inference loop human_feedback_loop_inference untouched. The compiled MSDA extension is replaced by an equivalent grid_sample forward (inference only;
PyTorch 1.9 does not support the RTX 5070). Clicks are passed the official way: as `targets` whose visible keypoints are the click points."""
import os
from pathlib import Path
import sys
import types

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path('D:/Assign/JIUJITSU'); CP = ROOT/'data/derived/two_athlete/vendor/Click-Pose'; CK = ROOT/'data/derived/two_athlete/models/v119/ClickPose_interactive_R50.pth'
OUT = ROOT/'data/derived/two_athlete/followup16_v119'
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def _msda_forward(value, shapes, starts, loc, attn, im2col_step):
    """value (N,S,M,D); loc (N,Lq,M,L,P,2) in [0,1]; attn (N,Lq,M,L,P) -> (N,Lq,M*D)"""
    N, S, M, D = value.shape; _, Lq, M, L, P, _ = loc.shape
    vals = value.split([int(h * w) for h, w in shapes], dim=1); grid = 2 * loc - 1; out = []
    for l, (h, w) in enumerate(shapes):
        v = vals[l].permute(0, 2, 3, 1).reshape(N * M, D, int(h), int(w))
        g = grid[:, :, :, l].transpose(1, 2).flatten(0, 1)   # N*M, Lq, P, 2
        out.append(F.grid_sample(v, g, mode='bilinear', padding_mode='zeros', align_corners=False))   # N*M, D, Lq, P
    a = attn.transpose(1, 2).reshape(N * M, 1, Lq, L * P)
    o = (torch.stack(out, dim=-2).flatten(-2) * a).sum(-1)   # N*M, D, Lq
    return o.view(N, M * D, Lq).transpose(1, 2)


def load():
    sys.modules['MultiScaleDeformableAttention'] = types.SimpleNamespace(ms_deform_attn_forward=_msda_forward, ms_deform_attn_backward=None)
    sys.path.insert(0, str(CP)); os.chdir(CP)
    from util.config import Config
    from models.registry import MODULE_BUILD_FUNCS
    import models.clickpose  # noqa: F401  (registers the builder)
    a = Config.fromfile('config/clickpose.cfg.py')
    ns = types.SimpleNamespace(**{k: a[k] for k in a.keys()})
    ns.device = 'cuda'; ns.dataset_file = 'coco'; ns.human_feedback = True; ns.feedback_inference = True; ns.feedback_loop_NOC_test = False
    ns.num_select = 20; ns.only_correction = False; ns.use_ema = True; ns.modelname = 'clickpose'
    for k, v in dict(num_body_points=17, masks=False, use_checkpoint=False, seed=119).items():
        if not hasattr(ns, k): setattr(ns, k, v)
    model, _, post = MODULE_BUILD_FUNCS.get('clickpose')(ns)
    ck = torch.load(CK, map_location='cpu', weights_only=False)
    sd = ck.get('ema_model') or ck['model']
    sd = {k.replace('module.', '', 1) if k.startswith('module.') else k: v for k, v in sd.items()}
    miss, unexp = model.load_state_dict(sd, strict=False); print('missing', len(miss), 'unexpected', len(unexp), list(miss)[:4], list(unexp)[:4], flush=True)
    return model.to('cuda').eval(), post


def prep(rgb, short=800, mx=1333):
    """rgb HxWx3 uint8 -> normalized tensor (official eval resize: short side 800, long <= 1333)"""
    h, w = rgb.shape[:2]; s = short / min(h, w)
    if max(h, w) * s > mx: s = mx / max(h, w)
    nh, nw = int(round(h * s)), int(round(w * s))
    t = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
    t = F.interpolate(t, size=(nh, nw), mode='bilinear', align_corners=False, antialias=True)[0]
    return ((t.permute(1, 2, 0).numpy() - MEAN) / STD).transpose(2, 0, 1)


def targets_for(people, wh):
    """people: [{box_xyxy (px), clicks: {coco_joint: (x, y)}}]. keypoints vector layout = official: 34 xy (normalised) + 17 vis."""
    W, H = wh; boxes, kps = [], []
    for p in people:
        x1, y1, x2, y2 = p['box_xyxy']; boxes.append([(x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H])
        v = np.zeros(51, np.float32)
        for j, (x, y) in p['clicks'].items(): v[2 * j], v[2 * j + 1], v[34 + j] = x / W, y / H, 1
        kps.append(v)
    b = torch.tensor(boxes, dtype=torch.float32, device='cuda'); k = torch.tensor(np.stack(kps), device='cuda')
    return dict(boxes=b, labels=torch.zeros(len(people), dtype=torch.long, device='cuda'), keypoints=k, area=(b[:, 2] * b[:, 3]) * W * H,
                size=torch.tensor([H, W], device='cuda'), orig_size=torch.tensor([H, W], device='cuda'), iscrowd=torch.zeros(len(people), device='cuda'), image_id=torch.tensor([0], device='cuda'))


@torch.no_grad()
def run(model, rgb, people=None, n_click=0, thr=0.3):
    """people=None / n_click=0 -> no-click first pass. Returns [{box_xyxy, score, xy (17x2, px)}] sorted by score."""
    h, w = rgb.shape[:2]; x = torch.from_numpy(prep(rgb)).float().to('cuda')[None]
    if n_click and people:
        os.environ['CLICKPOSE_Click_Number'] = str(n_click); model.feedback_inference = True
        o = model(x, [targets_for(people, (w, h))])
    else:
        model.feedback_inference = False; o = model(x)
    prob = o['pred_logits'][0].sigmoid().max(-1)[0]; idx = torch.nonzero(prob >= thr)[:, 0]; idx = idx[prob[idx].argsort(descending=True)]
    from util import box_ops
    b = box_ops.box_cxcywh_to_xyxy(o['pred_boxes'][0][idx]) * torch.tensor([w, h, w, h], device='cuda'); k = o['pred_keypoints'][0][idx, :34].reshape(-1, 17, 2) * torch.tensor([w, h], device='cuda')
    return [dict(box_xyxy=b[i].tolist(), score=float(prob[idx[i]]), xy=k[i].cpu().numpy()) for i in range(len(idx))]
