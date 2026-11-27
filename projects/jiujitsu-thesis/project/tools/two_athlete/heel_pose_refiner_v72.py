"""Small RGB/pose refiner; synthetic COCO feasibility, not BJJ or persistent ID proof."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SIZE = (320, 192)
GRID = (80, 48)
LOWER = (13, 14, 15, 16)
FLIP = (0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15)
MODES = ('good', 'jitter', 'inversion', 'swap', 'miss')
SETTINGS = dict(seed=7212, steps=240, checkpoint_every=60, batch=4,
                lr=.001, weight_decay=.0001, grad_clip=2., threads=2,
                coordinate_loss_weight=2., input_sigma_px=6., target_sigma_px=4.,
                synthetic_prior='uniform five types; not fitted BJJ error statistics',
                upper_input='GT visible anchors; privileged synthetic diagnostic',
                original_baseline='synthetically corrupted human pose, NOT RTMW')


def validate_pose(xy, valid):
    xy = np.asarray(xy, np.float32)
    valid = np.asarray(valid, bool)
    if xy.shape != (2, 17, 2) or valid.shape != (2, 17):
        raise ValueError('Two anatomical COCO17 poses required')
    if not np.isfinite(xy).all() or (xy[valid] < -.5).any() or (xy[valid] >= np.asarray(SIZE)-.5).any():
        raise ValueError('Finite in-frame known coordinates required')
    if not valid[:, LOWER].all():
        raise ValueError('All eight visible lower targets required for this smoke cohort')
    return xy.copy(), valid.copy()


def corrupt(xy, valid, seed, mode=None):
    xy, valid = validate_pose(xy, valid)
    if mode is not None and mode not in MODES:
        raise ValueError('Unknown corruption mode')
    rng = np.random.default_rng(seed)
    output, available = xy.copy(), valid.copy()
    labels = np.empty((2, 4), dtype=np.int64)
    for p in range(2):
        for k, j in enumerate(LOWER):
            m = rng.integers(5) if mode is None else MODES.index(mode)
            labels[p, k] = m
            if m == 1:
                output[p, j] += rng.normal(0, 8., 2)
            elif m == 2:
                output[p, j] = xy[p, FLIP[j]]
            elif m == 3:
                output[p, j] = xy[1-p, j]
            elif m == 4:
                output[p, j] = 0
                available[p, j] = False
            output[p, j] = np.clip(output[p, j], 0, np.asarray(SIZE)-1)
    return output, available, labels


def heatmaps(xy, valid, sigma):
    xy = np.asarray(xy, np.float32)
    valid = np.asarray(valid, bool)
    if xy.shape[:-1] != valid.shape or xy.shape[-1] != 2 or sigma <= 0 or not np.isfinite(sigma):
        raise ValueError('Heatmap coordinates/mask contract')
    if not np.isfinite(xy).all():
        raise ValueError('Nonfinite heatmap coordinate')
    x = (np.arange(GRID[0], dtype=np.float32)+.5)*SIZE[0]/GRID[0]-.5
    y = (np.arange(GRID[1], dtype=np.float32)+.5)*SIZE[1]/GRID[1]-.5
    dx = x-xy[..., 0, None, None]
    dy = y[:, None]-xy[..., 1, None, None]
    maps = np.exp(-(dx*dx+dy*dy)/(2*sigma*sigma))
    return (maps*valid[..., None, None]).astype(np.float32)


def example(rgb, xy, valid, seed, mode=None):
    xy, valid = validate_pose(xy, valid)
    if rgb.shape != (SIZE[1], SIZE[0], 3) or rgb.dtype != np.uint8:
        raise ValueError('Exact full-image letterboxed uint8 RGB required')
    noisy, available, labels = corrupt(xy, valid, seed, mode)
    poses = heatmaps(noisy, available, SETTINGS['input_sigma_px'])
    image = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float()/255.
    image = F.interpolate(image[None], size=(GRID[1], GRID[0]), mode='area')[0]
    inputs = torch.cat((image, torch.from_numpy(poses.reshape(34, GRID[1], GRID[0]))))
    prior = torch.from_numpy(poses[:, LOWER].reshape(8, GRID[1], GRID[0]))
    target = heatmaps(xy[:, LOWER], np.ones((2, 4), bool), SETTINGS['target_sigma_px'])
    target = target.reshape(8, GRID[1], GRID[0])
    target /= target.sum((1, 2), keepdims=True)
    return dict(x=inputs, prior=prior, target=torch.from_numpy(target),
                xy=torch.from_numpy(xy[:, LOWER].reshape(8, 2)),
                baseline_xy=noisy[:, LOWER].reshape(8, 2),
                baseline_available=available[:, LOWER].reshape(8), modes=labels.reshape(8))


class PoseRefiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(37, 32, 3, padding=1), nn.GroupNorm(4, 32), nn.SiLU(),
                                  nn.Conv2d(32, 32, 3, padding=1), nn.GroupNorm(4, 32), nn.SiLU(),
                                  nn.Conv2d(32, 32, 3, padding=2, dilation=2), nn.SiLU())
        self.head = nn.Conv2d(32, 8, 1)
        self.context = nn.Sequential(nn.Linear(102, 64), nn.SiLU(), nn.Linear(64, 32))
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, image_pose, prior):
        if image_pose.ndim != 4 or image_pose.shape[1:] != (37, GRID[1], GRID[0]):
            raise ValueError('RGB plus two COCO17 map tensors required')
        if prior.shape != (image_pose.shape[0], 8, GRID[1], GRID[0]):
            raise ValueError('Eight lower prior maps required')
        maps = image_pose[:, 3:]
        mass = maps.sum((-1, -2)).clamp_min(1e-6)
        x = torch.arange(GRID[0], device=maps.device, dtype=maps.dtype)/GRID[0]
        y = torch.arange(GRID[1], device=maps.device, dtype=maps.dtype)/GRID[1]
        context = torch.cat(((maps*x).sum((-1, -2))/mass,
                             (maps*y[:, None]).sum((-1, -2))/mass,
                             (maps.sum((-1, -2)) > 0).to(maps.dtype)), 1)
        features = self.body(image_pose)+self.context(context)[..., None, None]
        return self.head(features)+prior.clamp_min(1e-6).log()


def coordinates(logits):
    if logits.ndim != 4 or logits.shape[1:] != (8, GRID[1], GRID[0]):
        raise ValueError('Eight fixed-grid output maps required')
    probs = logits.flatten(2).softmax(-1).reshape_as(logits)
    x = (torch.arange(GRID[0], device=logits.device, dtype=logits.dtype)+.5)*4-.5
    y = (torch.arange(GRID[1], device=logits.device, dtype=logits.dtype)+.5)*4-.5
    return torch.stack(((probs*x).sum((-1, -2)), (probs*y[:, None]).sum((-1, -2))), -1)


def loss(model, batch):
    logits = model(batch['x'], batch['prior'])
    ce = -(batch['target'].flatten(2)*logits.flatten(2).log_softmax(-1)).sum(-1).mean()
    coords = coordinates(logits)
    distance = ((coords-batch['xy']).abs()/coords.new_tensor(SIZE)).mean()
    value = ce+SETTINGS['coordinate_loss_weight']*distance
    return value, dict(heatmap=float(ce.detach()), coordinate=float(distance.detach()))


def metrics(target, baseline, available, refined, radius):
    arrays = [np.asarray(v) for v in (target, baseline, available, refined, radius)]
    target, baseline, available, refined, radius = arrays
    if target.shape != (8, 2) or baseline.shape != target.shape or refined.shape != target.shape:
        raise ValueError('Exactly eight target/source-slot anatomical lower points required')
    if available.shape != (8,) or radius.shape != (8,) or (radius <= 0).any():
        raise ValueError('Fixed per-target positive radii required')
    if not all(np.isfinite(a).all() for a in (target, baseline, refined, radius)):
        raise ValueError('Nonfinite evaluation')
    before = available & (np.linalg.norm(baseline-target, axis=-1) <= radius)
    after = np.linalg.norm(refined-target, axis=-1) <= radius
    return dict(reference_points=8, baseline_available=int(available.sum()),
                baseline_hits=int(before.sum()), refined_hits=int(after.sum()),
                recovered=int((~before & after).sum()), damaged=int((before & ~after).sum()),
                net_hits=int(after.sum()-before.sum()))
