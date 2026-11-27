"""Cross-orientation pair corroboration without joint fusion or physical ID claims."""
from itertools import permutations
import numpy as np
from heel_event_pair_v9 import select_pair, torso
from wholebody_rotation_probe import restore_points, rotate_box

SETTINGS = dict(rotations_ccw=[0, 90, 180, 270], native_pair_preserved=True,
                minimum_support_views=2, mean_anchor_distance_torso=.20,
                max_anchor_distance_torso=.35, rival_margin_torso=.15,
                require_common_shoulder_and_hip=True, joint_fusion=False,
                independent_models=False, training_steps=0)


def bounded_box(box, width, height):
    values = np.asarray(box, float)
    if values.shape != (4,) or not np.isfinite(values).all():
        raise ValueError('Finite XYXY box required')
    x1, y1, x2, y2 = values
    clipped = [max(0., x1), max(0., y1), min(float(width), x2), min(float(height), y2)]
    if clipped[0] >= clipped[2] or clipped[1] >= clipped[3]:
        raise ValueError('No image intersection for box')
    return clipped


def restore_person(person, k, width=640, height=360):
    rw, rh = (height, width) if k % 2 else (width, height)
    box = bounded_box(person['box_xyxy'], rw, rh)
    return dict(person, xy=restore_points(person['xy'], k, width, height).tolist(),
                box_xyxy=rotate_box(box, (4-k) % 4, rw, rh))


def anchor_distance(a, b):
    if a is None or b is None:
        return None
    common = [j for j in a['upper'] if j in b['upper']]
    if not any(j in (5, 6) for j in common) or not any(j in (11, 12) for j in common):
        return None
    distances = np.linalg.norm(a['xy'][common] - b['xy'][common], axis=1)
    scale = (a['scale'] + b['scale']) / 2
    return dict(mean=float(distances.mean()/scale), maximum=float(distances.max()/scale))


def match_pairs(first, second):
    """Same named anchors must match uniquely; shoulders alone cannot own a leg."""
    if len(first) != 2 or len(second) != 2:
        return None
    a, b = [torso(p) for p in first], [torso(p) for p in second]
    matrix = [[anchor_distance(x, y) for y in b] for x in a]
    accepted = []
    for order in permutations((0, 1)):
        distances = []
        for i, j in enumerate(order):
            own, rival, reverse = matrix[i][j], matrix[i][1-j], matrix[1-i][j]
            if own is None or rival is None or reverse is None:
                break
            if (own['mean'] > .20 or own['maximum'] > .35 or
                    min(rival['mean'], reverse['mean']) - own['mean'] < .15):
                break
            distances.append(own['mean'])
        if len(distances) == 2:
            accepted.append(dict(order=list(order), mean_distance_torso=float(np.mean(distances))))
    return accepted[0] if len(accepted) == 1 else None


def choose_view(views):
    ks = [v['rotation_k'] for v in views]
    if len(set(ks)) != len(ks) or any(type(k) is not int or k not in (0, 1, 2, 3) for k in ks) or 0 not in ks:
        raise ValueError('Unique quarter-turn views including native required')
    decisions = {v['rotation_k']: select_pair(v['people']) for v in views}
    pairs = {v['rotation_k']: [v['people'][i] for i in decisions[v['rotation_k']]['selected_indices']]
             for v in views if decisions[v['rotation_k']]['selected_indices'] is not None}
    base = dict(per_view_selection={str(k): v for k, v in decisions.items()}, physical_pair_verified=False,
                correlated_views=True, joint_fusion=False)
    if 0 in pairs:
        return dict(base, status='native_pair_preserved', chosen_rotation_k=0,
                    selected_indices=decisions[0]['selected_indices'], support=[])
    support = []
    for k in sorted(pairs):
        matches = []
        for other in sorted(pairs):
            if k == other:
                continue
            match = match_pairs(pairs[k], pairs[other])
            if match is not None:
                matches.append(dict(rotation_k=other, **match))
        if matches:
            support.append(dict(rotation_k=k, matches=matches))
    if not support:
        return dict(base, status='unknown_no_cross_view_pair', chosen_rotation_k=None,
                    selected_indices=None, support=[])
    supported = [r['rotation_k'] for r in support]
    if any(match_pairs(pairs[a], pairs[b]) is None for a in supported for b in supported if a < b):
        return dict(base, status='unknown_conflicting_view_pairs', chosen_rotation_k=None,
                    selected_indices=None, support=support)
    support.sort(key=lambda r: (-len(r['matches']),
                 np.mean([m['mean_distance_torso'] for m in r['matches']]), r['rotation_k']))
    k = support[0]['rotation_k']
    return dict(base, status='cross_view_pair_candidate', chosen_rotation_k=k,
                selected_indices=decisions[k]['selected_indices'], support=support)
