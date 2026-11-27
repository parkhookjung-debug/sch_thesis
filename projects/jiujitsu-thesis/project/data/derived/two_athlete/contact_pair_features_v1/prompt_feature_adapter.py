"""Upper-body-conditioned residual features; no lower-joint prompt inputs."""
import numpy as np
import torch
from torch import nn

UPPER_IDS = (0, 5, 6)


def gaussian_prompts(anchors, center, scale, shape=(16, 12), sigma=1.25):
    """Shared crop coordinates, with explicit missing/outside prompt handling."""
    center, scale = np.asarray(center, float), np.asarray(scale, float)
    if len(anchors) != 2 or center.shape != (2,) or scale.shape != (2,) or not np.isfinite([center, scale]).all() or (scale <= 0).any():
        raise ValueError('Two athlete anchors and a valid shared crop required')
    h, w = shape
    if min(h, w) < 2 or sigma <= 0:
        raise ValueError('Invalid prompt grid')
    yy, xx = np.mgrid[:h, :w]
    maps, counts = [], []
    for points in anchors:
        canvas = np.zeros((h, w), np.float32)
        count = 0
        for p in points:
            p = np.asarray(p, float)
            if p.shape != (2,) or not np.isfinite(p).all():
                raise ValueError('Invalid upper anchor')
            uv = (p-center)/scale+.5
            if not ((0 <= uv).all() and (uv <= 1).all()):
                continue
            x, y = uv*np.array([w-1, h-1])
            canvas = np.maximum(canvas, np.exp(-((xx-x)**2+(yy-y)**2)/(2*sigma*sigma)).astype(np.float32))
            count += 1
        maps.append(canvas)
        counts.append(count)
    pair = np.stack(maps)
    # A and B see identical features, but target/opponent channels exchange.
    return np.stack([pair, pair[::-1].copy()]), counts


class PromptFeatureAdapter(nn.Module):
    def __init__(self, channels=384, hidden=32):
        super().__init__()
        self.project = nn.Conv2d(channels, hidden, 1)
        self.mix = nn.Conv2d(hidden+2, hidden, 3, padding=1)
        self.restore = nn.Conv2d(hidden, channels, 1)
        nn.init.zeros_(self.restore.weight)
        nn.init.zeros_(self.restore.bias)

    def forward(self, features, prompts):
        if (features.ndim != 4 or prompts.shape != (features.shape[0], 2, *features.shape[2:])
                or not torch.isfinite(features).all() or not torch.isfinite(prompts).all()):
            raise ValueError('Feature/prompt tensor mismatch')
        latent = torch.nn.functional.silu(self.project(features))
        delta = self.restore(torch.nn.functional.silu(self.mix(torch.cat([latent, prompts], dim=1))))
        return features+delta


def decode_original(model, heatmaps, meta):
    """Use the pinned head codec and the official estimator's restore formula."""
    predictions = model.head.decode(heatmaps)
    result = []
    for prediction in predictions:
        xy = prediction.keypoints.copy()
        xy[..., :2] = (xy[..., :2]/np.asarray(meta['input_size'])*np.asarray(meta['input_scale'])
                      +np.asarray(meta['input_center'])-.5*np.asarray(meta['input_scale']))
        result.append(dict(xy=xy[0].tolist(), scores=prediction.keypoint_scores[0].tolist(),
                           identity_verified=False, measurement_eligible=False))
    return result
