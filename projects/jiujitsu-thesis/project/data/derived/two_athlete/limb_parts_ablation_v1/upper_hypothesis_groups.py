"""Conservative upper-instance grouping; preserve competing lower hypotheses."""
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

SETTINGS = dict(score_threshold=.3, min_shoulder_px=4., upper_distance=.30,
                lower_distance=.30, lower_conflict_distance=.35,
                lower_control_min_shared=3, clustering='complete', averaging=False)
UPPER = (0, 5, 6)
LOWER = tuple(range(11, 17))


def observation(person, width, height):
    xy, scores = np.asarray(person['xy'], float), np.asarray(person['scores'], float)
    if xy.shape != (17, 2) or scores.shape != (17,) or width <= 0 or height <= 0:
        raise ValueError('Invalid COCO17 observation')
    if not np.isfinite(xy).all() or not np.isfinite(scores).all():
        raise ValueError('Nonfinite model record')
    valid = (scores >= SETTINGS['score_threshold']) & (xy[:, 0] >= 0) & (xy[:, 0] < width) & (xy[:, 1] >= 0) & (xy[:, 1] < height)
    scale = float(np.linalg.norm(xy[5]-xy[6])) if valid[5] and valid[6] else None
    eligible = scale is not None and scale >= SETTINGS['min_shoulder_px']
    return dict(xy=xy, scores=scores, valid=valid, scale=scale, eligible=eligible)


def compatibility(a, b, require_lower=False):
    out = dict(compatible=False, reason='insufficient_shoulders', distance=None,
               upper_shared=[], lower_shared=[])
    if not a['eligible'] or not b['eligible']:
        return out
    scale = min(a['scale'], b['scale'])
    common = [j for j in UPPER if a['valid'][j] and b['valid'][j]]
    distances = np.linalg.norm(a['xy'][common]-b['xy'][common], axis=1)/scale
    distance = float(distances.max())
    out.update(upper_shared=common, distance=distance)
    if distance > SETTINGS['upper_distance']:
        out['reason'] = 'different_upper_geometry'
        return out
    if require_lower:
        lower = [j for j in LOWER if a['valid'][j] and b['valid'][j]]
        out['lower_shared'] = lower
        if len(lower) < SETTINGS['lower_control_min_shared']:
            out['reason'] = 'control_insufficient_lower'
            return out
        lower_distance = float((np.linalg.norm(a['xy'][lower]-b['xy'][lower], axis=1)/scale).max())
        out['lower_distance'] = lower_distance
        if lower_distance > SETTINGS['lower_distance']:
            out['reason'] = 'control_lower_disagreement'
            return out
    out.update(compatible=True, reason='unverified_upper_duplicate_candidate')
    return out


def complete_groups(pair_matrix):
    matrix = np.asarray(pair_matrix, float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError('Square symmetric distance matrix required')
    if not np.isfinite(matrix).all() or not np.allclose(matrix, matrix.T) or np.any(matrix < 0) or np.any(np.diag(matrix) != 0):
        raise ValueError('Invalid distance matrix')
    if len(matrix) < 2:
        return [[0]] if len(matrix) else []
    tree = linkage(squareform(matrix, checks=True), method='complete')
    labels = fcluster(tree, t=SETTINGS['upper_distance'], criterion='distance')
    groups = [[i for i, value in enumerate(labels) if value == label] for label in sorted(set(labels))]
    return sorted(groups, key=lambda members: min(members))


def group_candidates(people, width, height, require_lower=False):
    obs = [observation(p, width, height) for p in people]
    n = len(obs)
    matrix, pairs = np.zeros((n, n)), []
    for i in range(n):
        for j in range(i+1, n):
            record = compatibility(obs[i], obs[j], require_lower)
            record.update(a=i, b=j)
            pairs.append(record)
            matrix[i, j] = matrix[j, i] = record['distance'] if record['compatible'] else 1e6
    result = []
    for members in complete_groups(matrix):
        # Keep an original hypothesis; averaging can create a nonexistent limb.
        def quality(i):
            indices = [j for j in UPPER if obs[i]['valid'][j]]
            return (float(obs[i]['scores'][indices].mean()) if indices else -1., -i)
        representative = max(members, key=quality)
        eligible_scales = [obs[i]['scale'] for i in members if obs[i]['eligible']]
        scale = min(eligible_scales) if eligible_scales else None
        lower = []
        for joint in LOWER:
            values = [dict(source_index=i, xy=people[i]['xy'][joint], score=people[i]['scores'][joint])
                      for i in members if obs[i]['valid'][joint]]
            spread = None
            if not values:
                status = 'missing'
            elif len(values) == 1:
                status = 'single_hypothesis_unverified'
            elif scale is None:
                status = 'no_scale_unverified'
            else:
                points = np.asarray([v['xy'] for v in values], float)
                spread = float(np.linalg.norm(points[:, None]-points[None, :], axis=2).max()/scale)
                status = ('conflicting_hypotheses' if spread > SETTINGS['lower_conflict_distance']
                          else 'within_group_agreement_unverified')
            lower.append(dict(joint=joint, status=status, normalized_spread=spread,
                              hypotheses=values, measurement_eligible=False))
        result.append(dict(group_index=len(result), source_indices=members, representative=representative,
            upper_group_eligible=any(obs[i]['eligible'] for i in members), lower=lower,
            athlete_id=None, identity_verified=False, training_eligible=False,
            representative_xy=people[representative]['xy'], representative_scores=people[representative]['scores']))
    return dict(groups=result, pair_diagnostics=pairs, raw_count=n, group_count=len(result),
                condition='upper_and_lower_control' if require_lower else 'upper_only',
                selected_athlete_pair=None, accuracy=None, automatic_tracking=False)
