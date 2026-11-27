"""Observed-pose region hypotheses and fixed-time sampling, not grip detection."""
import bisect
import re
import numpy as np
from upper_duplicate_v1 import suppress, upper

SETTINGS = dict(sample_step_s=.08, frames=16, window_s=1.28, hop_s=.32,
                pose_max_age_s=.24, minimum_pair_frames=8, minimum_contact_frames=8,
                maximum_wrist_ankle_distance_px=110., minimum_crop_side=160,
                pair_margin_px=24, contact_margin_px=36,
                local_generation_change='abstain both crops', force_two=False,
                crop_fixed_within_window=True, temporal_context='offline',
                semantic_grip_labels=False, training_steps=0)
FRAME = [0, 0, 640, 360]


def temporal_windows(times, duration):
    times = np.asarray(times, float)
    if times.ndim != 1 or not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError('Strictly increasing finite native timestamps required')
    if not np.isfinite(duration) or duration <= times[-1] or abs(times[0]) > 1e-7:
        raise ValueError('Native timeline must start at zero and end before duration')
    result = []
    for ordinal in range(int(np.floor((duration - SETTINGS['window_s'] + 1e-8) / SETTINGS['hop_s'])) + 1):
        start = ordinal * SETTINGS['hop_s']
        targets = [start + i * SETTINGS['sample_step_s'] for i in range(16)]
        indices = [bisect.bisect_right(times, t + 1e-8) - 1 for t in targets]
        ages = [max(0., t - float(times[i])) for i, t in zip(indices, targets)]
        if any(i < 0 for i in indices) or max(ages) > .06:
            raise ValueError('Insufficient native RGB temporal coverage')
        result.append(dict(key=f'w_{ordinal:04d}', start_s=start,
                           end_s=start + SETTINGS['window_s'], targets_s=targets,
                           native_indices=indices, rgb_sample_ages_s=ages, event_labels=None))
    return result


def enclosing_crop(points, margin):
    points = np.asarray(points, float)
    if points.ndim != 2 or points.shape[1] != 2 or not len(points) or not np.isfinite(points).all():
        raise ValueError('Finite Nx2 crop points required')
    if np.any(points < [0, 0]) or np.any(points >= [640, 360]) or not np.isfinite(margin) or margin < 0:
        raise ValueError('Points must be inside the source frame')
    low = np.maximum(0, np.floor(points.min(0) - margin)).astype(int)
    high = np.minimum([640, 360], np.ceil(points.max(0) + margin + 1)).astype(int)
    for axis, limit in enumerate((640, 360)):
        size = max(SETTINGS['minimum_crop_side'], int(high[axis] - low[axis]))
        center = (low[axis] + high[axis]) / 2
        begin = max(0, min(limit - size, int(np.floor(center - size / 2))))
        low[axis], high[axis] = begin, min(limit, begin + size)
    return [int(low[0]), int(low[1]), int(high[0]), int(high[1])]


def region_plan(window, rgb_index, cache, associations):
    usable = []
    generations = set()
    for index in window['native_indices']:
        ref = rgb_index[index]['pose_reference']
        if ref is None:
            continue
        association = associations[ref]
        if association['status'] != 'geometry_only_unverified':
            continue
        people = suppress(cache[ref]['people'])['candidates']
        order = association['detection_order']
        if len(people) != 2 or sorted(order) != [0, 1] or not association['rows']:
            raise ValueError('Invalid pair association')
        generation = association['rows'][0]['actor_track'].split(':')[0]
        if not re.fullmatch(r'g\d+', generation):
            raise ValueError('Malformed local generation')
        generations.add(generation)
        usable.append([upper(people[i]) for i in order])
    result = dict(pair_bounds=FRAME[:], contact_bounds=FRAME[:],
                  pair_status='full_scene_fallback', contact_status='full_scene_fallback',
                  pair_frames=len(usable), contact_frames=0, contact_key=None,
                  generations=sorted(generations), physical_identity_verified=False,
                  semantic_grip=False, event_label=None,
                  reason='insufficient_pair_observations')
    if len(generations) > 1:
        result['reason'] = 'local_generation_changed'
        return result
    if len(usable) < SETTINGS['minimum_pair_frames']:
        return result
    points = np.concatenate([xy[valid] for pair in usable for xy, valid in pair])
    result['pair_bounds'] = enclosing_crop(points, SETTINGS['pair_margin_px'])
    result['pair_status'] = 'observed_pair_region_unverified'
    result['reason'] = 'insufficient_consistent_wrist_ankle_context'
    hypotheses = []
    for actor in (0, 1):
        target = 1 - actor
        for wrist, elbow in ((9, 7), (10, 8)):
            for ankle, knee in ((15, 13), (16, 14)):
                hits, distances = [], []
                for pair in usable:
                    a, amask = pair[actor]
                    b, bmask = pair[target]
                    if not (amask[wrist] and amask[elbow] and bmask[ankle] and bmask[knee]):
                        continue
                    distance = float(np.linalg.norm(a[wrist] - b[ankle]))
                    if distance <= SETTINGS['maximum_wrist_ankle_distance_px']:
                        hits.append(np.stack((a[wrist], a[elbow], b[ankle], b[knee])))
                        distances.append(distance)
                if len(hits) >= SETTINGS['minimum_contact_frames']:
                    hypotheses.append((float(np.median(distances)), -len(hits),
                                       (actor, wrist, target, ankle), hits))
    if not hypotheses:
        return result
    _, _, key, hits = min(hypotheses, key=lambda h: h[:3])
    result.update(contact_bounds=enclosing_crop(np.concatenate(hits), SETTINGS['contact_margin_px']),
                  contact_status='wrist_ankle_context_hypothesis_not_grip',
                  contact_frames=len(hits), contact_key=list(key), reason='geometry_only_unverified')
    return result


def resize_gain(bounds):
    x1, y1, x2, y2 = bounds
    if not (0 <= x1 < x2 <= 640 and 0 <= y1 < y2 <= 360):
        raise ValueError('Invalid crop bounds')
    return 640 / max(x2 - x1, y2 - y1)
