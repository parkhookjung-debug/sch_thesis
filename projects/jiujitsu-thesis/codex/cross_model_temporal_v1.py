"""Causal, abstaining cross-model evidence, never a ground-truth or safety gate."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from raft_flow_prior import dense_propagate

SETTINGS = dict(upper_indices=[0, 5, 6], minimum_common_upper=2,
    rtmo_threshold=.3, presence_threshold=.5, visibility_threshold=.5,
    upper_normalized_distance=.75, assignment_margin=.15,
    minimum_shoulder_span_px=16., lower_agreement_px=12.,
    duplicate_named_joint_px=6., temporal_residual_px=12.,
    flow_forward_backward_px=1.5, max_gap_s=.25,
    units='640x360 analysis image pixels; no angle, torque or clinical thresholds',
    temporal='previous cross-model candidates, current image, no future frames',
    cross_coordinates='current PMPose coordinate, no averaging or flow-only fill',
    automatic_deployment=False, independent_accuracy=None)
LOWER = {13: 'knee', 14: 'knee', 15: 'ankle', 16: 'ankle'}


def valid(xy, scores, threshold):
    xy, scores = np.asarray(xy, float), np.asarray(scores, float)
    if xy.shape != (2, 17, 2) or scores.shape != (2, 17):
        raise ValueError('Expected paired COCO17 arrays')
    return (np.isfinite(xy).all(2) & np.isfinite(scores) & (scores >= threshold)
            & (xy[:, :, 0] >= 0) & (xy[:, :, 0] < 640)
            & (xy[:, :, 1] >= 0) & (xy[:, :, 1] < 360))


def associate(first, second, first_valid, second_valid):
    """Return first-row -> second-row only if BOTH rows/columns are unambiguous."""
    first, second = np.asarray(first, float), np.asarray(second, float)
    fv, sv = np.asarray(first_valid, bool), np.asarray(second_valid, bool)
    if first.shape != (2, 17, 2) or second.shape != first.shape or fv.shape != (2, 17) or sv.shape != fv.shape:
        raise ValueError('Invalid upper association shape')
    costs = np.full((2, 2), 1e6)
    common_counts = np.zeros((2, 2), int)
    upper = SETTINGS['upper_indices']
    for a in range(2):
        for b in range(2):
            common = [j for j in upper if fv[a, j] and sv[b, j]
                      and np.isfinite(first[a, j]).all() and np.isfinite(second[b, j]).all()]
            common_counts[a, b] = len(common)
            if len(common) < SETTINGS['minimum_common_upper']:
                continue
            spans = [np.linalg.norm(p[5]-p[6]) for p, v in ((first[a], fv[a]), (second[b], sv[b]))
                     if v[5] and v[6] and np.isfinite(p[[5, 6]]).all()]
            scale = max(SETTINGS['minimum_shoulder_span_px'], min(spans) if spans else 16.)
            costs[a, b] = np.mean(np.linalg.norm(first[a, common]-second[b, common], axis=1))/scale
    rows, cols = linear_sum_assignment(costs)
    mapping = cols[np.argsort(rows)]
    approved = all(costs[a, b] <= SETTINGS['upper_normalized_distance']
                   and costs[a, 1-b]-costs[a, b] >= SETTINGS['assignment_margin']
                   and costs[1-a, b]-costs[a, b] >= SETTINGS['assignment_margin']
                   for a, b in enumerate(mapping))
    return dict(mapping=mapping.tolist() if approved else None,
                costs=costs.tolist(), common_counts=common_counts.tolist(),
                status='tentative_upper_match' if approved else 'ambiguous_upper_withheld',
                identity_verified=False)


def poses(rtmo, pmpose):
    if len(rtmo) != 2:
        raise ValueError('Exactly two detector candidates required')
    rxy = np.asarray([p['xy'] for p in rtmo], float)
    rscore = np.asarray([p['scores'] for p in rtmo], float)
    pxy = np.asarray(pmpose['xy'], float)[:, :17]
    fields = pmpose['fields']
    presence = np.asarray(fields['keypoints_probs'], float)[:, :17]
    visibility = np.asarray(fields['keypoints_visible'], float)[:, :17]
    rv = valid(rxy, rscore, SETTINGS['rtmo_threshold'])
    pv = valid(pxy, presence, SETTINGS['presence_threshold']) & valid(pxy, visibility, SETTINGS['visibility_threshold'])
    return rxy, pxy, rv, pv


def raw_lower(xy, availability, source):
    points = []
    for owner in range(2):
        for j, kind in LOWER.items():
            if availability[owner, j]:
                points.append(dict(owner=owner, joint_index=j, kind=kind, xy=xy[owner, j].tolist(),
                    source=source, side='model_named_unverified', identity_verified=False,
                    measurement_eligible=False, current_model_candidate=True))
    return points


def cross(rtmo, pmpose):
    rxy, pxy, rv, pv = poses(rtmo, pmpose)
    association = associate(rxy, pxy, rv, pv)
    result = dict(association=association, points=[], decisions=[])
    if association['mapping'] is None:
        return result
    pxy = pxy[association['mapping']]; pv = pv[association['mapping']]
    for owner in range(2):
        for j, kind in LOWER.items():
            reasons = []
            if not rv[owner, j]: reasons.append('rtmo_unavailable')
            if not pv[owner, j]: reasons.append('pmpose_unavailable')
            distance = float(np.linalg.norm(rxy[owner, j]-pxy[owner, j])) if rv[owner, j] and pv[owner, j] else None
            if distance is not None and distance > SETTINGS['lower_agreement_px']:
                reasons.append('models_disagree')
            if ((rv[:, j].all() and np.linalg.norm(rxy[0, j]-rxy[1, j]) <= SETTINGS['duplicate_named_joint_px'])
                or (pv[:, j].all() and np.linalg.norm(pxy[0, j]-pxy[1, j]) <= SETTINGS['duplicate_named_joint_px'])):
                reasons.append('named_joint_duplicate_ambiguous')
            decision = dict(owner=owner, joint_index=j, disagreement_px=distance, reasons=reasons)
            result['decisions'].append(decision)
            if not reasons:
                result['points'].append(dict(owner=owner, joint_index=j, kind=kind, xy=pxy[owner, j].tolist(),
                    source='current_PMPose_supported_by_RTMO', side='model_named_unverified',
                    identity_verified=False, measurement_eligible=False, current_model_candidate=True))
    return result


def same_sequence(previous, current):
    return (all(previous[k] == current[k] for k in ('video_id', 'clip', 'shot'))
            and current['frame'] > previous['frame']
            and 0 < current['pts_s']-previous['pts_s'] <= SETTINGS['max_gap_s'])


def temporal(previous, current, old_rtmo, new_rtmo, old_points, new_points, forward, backward):
    result = dict(points=[], decisions=[], association=None, status='sequence_reset_withheld')
    if not same_sequence(previous, current): return result
    old_xy = np.asarray([p['xy'] for p in old_rtmo], float)
    new_xy = np.asarray([p['xy'] for p in new_rtmo], float)
    ov = valid(old_xy, np.asarray([p['scores'] for p in old_rtmo]), SETTINGS['rtmo_threshold'])
    nv = valid(new_xy, np.asarray([p['scores'] for p in new_rtmo]), SETTINGS['rtmo_threshold'])
    keys = [(o, j) for o in range(2) for j in SETTINGS['upper_indices'] if ov[o, j]]
    propagated = dense_propagate(forward, backward, {key:old_xy[key] for key in keys},
                                 SETTINGS['flow_forward_backward_px'])
    warped = old_xy.copy(); supported = np.zeros((2, 17), bool)
    for (o, j), point in propagated.items():
        warped[o, j] = point; supported[o, j] = True
    assoc = associate(new_xy, warped, nv, supported)
    result['association'] = assoc
    if assoc['mapping'] is None:
        result['status'] = 'temporal_upper_ambiguous_withheld'; return result
    result['status'] = 'causal_current_candidates_only'
    if not old_points: return result
    predictions = dense_propagate(forward, backward, {i:p['xy'] for i,p in enumerate(old_points)},
                                   SETTINGS['flow_forward_backward_px'])
    for p in new_points:
        previous_owner = assoc['mapping'][p['owner']]
        choices = [(q, predictions.get(i)) for i,q in enumerate(old_points)
                   if q['owner'] == previous_owner and q['joint_index'] == p['joint_index']]
        reason = 'no_prior_cross_candidate'; residual = None
        if choices:
            q, target = choices[0]
            reason = 'flow_inconsistent'
            if target is not None:
                residual = float(np.linalg.norm(np.asarray(p['xy'])-target))
                reason = 'temporal_supported' if residual <= SETTINGS['temporal_residual_px'] else 'temporal_disagreement'
        result['decisions'].append(dict(owner=p['owner'], joint_index=p['joint_index'],
                                       residual_px=residual, reason=reason))
        if reason == 'temporal_supported': result['points'].append(dict(p, previous_local_owner=previous_owner,
            flow_residual_px=residual, evidence='current cross-model + causal bidirectional flow',
            propagated_only=False))
    return result
