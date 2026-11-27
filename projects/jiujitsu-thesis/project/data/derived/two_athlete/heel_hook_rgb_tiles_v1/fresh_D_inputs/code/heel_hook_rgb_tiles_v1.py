"""Pose-independent RGB region coverage and motion priority; no event detector."""
import cv2
import numpy as np

TILES = [(x, y, x + 320, y + 240) for y in (0, 120) for x in (0, 160, 320)]
SETTINGS = dict(tile_size=[320, 240], tile_bounds=[list(b) for b in TILES],
                all_tiles_preserved=True, source_shape=[16, 360, 640, 3],
                flow_shape=[90, 160], farneback=[.5, 3, 15, 3, 5, 1.2, 0],
                residual='subtract median 2D flow; heuristic, not certified camera compensation',
                tile_statistic='mean across 15 transitions of residual magnitude 75th percentile',
                maximum_transition_gray_change=35., minimum_peak=.15,
                minimum_score_spread=.08, ranked_tiles=2,
                pose_used=False, person_detector_used=False, event_model_trained=False,
                temporal_context='offline 1.28s window', training_steps=0)


def rgb_schedule(window):
    if window['event_labels'] is not None:
        raise ValueError('Unlabeled input contract required')
    indices = window['native_indices']
    if len(indices) != 16 or any(type(i) is not int or i < 0 for i in indices) or any(b <= a for a, b in zip(indices, indices[1:])):
        raise ValueError('Sixteen increasing native indices required')
    fields = ('key', 'clip', 'source_group', 'start_s', 'end_s', 'targets_s', 'native_indices', 'rgb_sample_ages_s')
    return {name: window[name] for name in fields}


def coverage(bounds=TILES):
    mask = np.zeros((360, 640), np.uint8)
    for x1, y1, x2, y2 in bounds:
        if not (0 <= x1 < x2 <= 640 and 0 <= y1 < y2 <= 360):
            raise ValueError('Tile outside native frame')
        mask[y1:y2, x1:x2] += 1
    return mask


def select(scores, maximum_gray_change=0.):
    scores = np.asarray(scores, float)
    if scores.shape != (6,) or not np.isfinite(scores).all() or np.any(scores < 0):
        raise ValueError('Six finite nonnegative motion scores required')
    if not np.isfinite(maximum_gray_change) or maximum_gray_change < 0:
        raise ValueError('Invalid gray change')
    reason = None
    if maximum_gray_change > SETTINGS['maximum_transition_gray_change']:
        reason = 'possible_transition_or_illumination_change'
    elif scores.max() < SETTINGS['minimum_peak']:
        reason = 'weak_motion'
    elif np.ptp(scores) < SETTINGS['minimum_score_spread']:
        reason = 'spatial_priority_uninformative'
    if reason:
        return dict(status='all_tile_fallback', reason=reason, selected=list(range(6)),
                    weights=[1 / 6] * 6, semantic_event=None, identity_verified=False)
    order = sorted(range(6), key=lambda i: (-scores[i], i))[:2]
    weights = np.zeros(6)
    weights[order] = scores[order] / scores[order].sum()
    return dict(status='rgb_motion_priority_not_semantic', reason='relative_rgb_motion_only',
                selected=order, weights=weights.tolist(), semantic_event=None, identity_verified=False)


def motion_priority(frames):
    frames = np.asarray(frames)
    if frames.shape != (16, 360, 640, 3) or frames.dtype != np.uint8:
        raise ValueError('Native uint8 RGB sixteen-frame window required')
    gray = [cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), (160, 90),
                       interpolation=cv2.INTER_AREA) for frame in frames]
    scores, changes, global_flow = [], [], []
    for previous, current in zip(gray, gray[1:]):
        changes.append(float(np.abs(current.astype(float) - previous).mean()))
        flow = cv2.calcOpticalFlowFarneback(previous, current, None, *SETTINGS['farneback'])
        if flow.shape != (90, 160, 2) or not np.isfinite(flow).all():
            raise ValueError('Optical flow failed')
        median = np.median(flow.reshape(-1, 2), axis=0)
        global_flow.append(float(np.linalg.norm(median)))
        magnitude = np.linalg.norm(flow - median, axis=2)
        scores.append([float(np.quantile(magnitude[y1 // 4:y2 // 4, x1 // 4:x2 // 4], .75))
                       for x1, y1, x2, y2 in TILES])
    result = select(np.mean(scores, axis=0), max(changes))
    result.update(scores=np.mean(scores, axis=0).tolist(), maximum_gray_change=max(changes),
                  global_flow_median_norm_mean=float(np.mean(global_flow)),
                  score_units='pixels at 160x90 per 0.08s sample transition',
                  pose_used=False, all_tiles_retained=True,
                  foot_visibility_verified=False, semantic_grip=False)
    return result


def pooled_features(features, weights):
    features = np.asarray(features, np.float32)
    weights = np.asarray(weights, np.float32)
    if features.shape != (6, 512) or weights.shape != (6,) or not np.isfinite(features).all() or not np.isfinite(weights).all():
        raise ValueError('Invalid feature/weight contract')
    if np.any(weights < 0) or not np.isclose(weights.sum(), 1, atol=1e-6):
        raise ValueError('Weights must be nonnegative and sum to one')
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError('Zero tile feature')
    mean = ((features / norms) * weights[:, None]).sum(0)
    norm = np.linalg.norm(mean)
    if norm <= 1e-12:
        raise ValueError('Degenerate pooled feature')
    return mean / norm
