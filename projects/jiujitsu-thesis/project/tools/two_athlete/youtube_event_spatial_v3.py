"""Fixed spatial-region experiment settings, not semantic hand/heel localization."""
import numpy as np

FINE_TILES = [(x, y, x + 160, y + 120) for y in (0, 80, 160, 240) for x in (0, 120, 240, 360, 480)]
ARMS = ('coarse_attention', 'fine_uniform', 'fine_attention')
SETTINGS = dict(steps=60, checkpoint_every=15, seed=721, hidden=32, attention_hidden=8,
                attention_temperature=.25, global_context_weight=.5, learning_rate=.003,
                weight_decay=.001, grad_clip=1., weak_weight=.35, encoder_frozen=True,
                tile_semantics_verified=False, calibrated=False, clinical_warning=False,
                attention_priority_min_ratio=1.25, attention_priority_min_gap=.02,
                hyperparameters_frozen_before_scores=True)


def fine_coverage():
    mask = np.zeros((360, 640), np.uint8)
    for x1, y1, x2, y2 in FINE_TILES:
        mask[y1:y2, x1:x2] += 1
    return mask


def priority(weights):
    weights = np.asarray(weights, float)
    if weights.ndim != 1 or len(weights) not in (6, 20) or not np.isfinite(weights).all() or np.any(weights < 0) or not np.isclose(weights.sum(), 1):
        raise ValueError('Normalized region weights required')
    order = sorted(range(len(weights)), key=lambda i: (-weights[i], i))
    ratio = float(weights[order[0]] * len(weights))
    gap = float(weights[order[0]] - weights[order[1]])
    return dict(top_region=int(order[0]), top_weight=float(weights[order[0]]),
                uniform_ratio=ratio, top_gap=gap,
                priority_distinct=ratio >= SETTINGS['attention_priority_min_ratio'] and gap >= SETTINGS['attention_priority_min_gap'],
                hand_or_heel_localization_verified=False, semantic_grip=None)
