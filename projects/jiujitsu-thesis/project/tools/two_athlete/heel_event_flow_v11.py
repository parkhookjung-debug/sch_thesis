"""Causal upper-body search queries; transported coordinates are never measurements."""
import copy
import hashlib
import json
import math
import numpy as np
from heel_event_body_v8 import points
from heel_event_pair_v9 import select_pair, torso, pair_option
from heel_event_rotation_v10 import bounded_box

ARMS = ('memory_native', 'flow_native', 'flow_roi')
UPPER = (5, 6, 11, 12)
SETTINGS = dict(arms=list(ARMS), max_sample_gap_s=.35, query_ttl_s=.64,
                upper_match_max_px=40., upper_margin_px=12., require_shoulder_and_hip=True,
                lk_window_px=21, lk_levels=3, lk_iterations=30, lk_epsilon=.01,
                lk_min_eigenvalue=1e-4, lk_fb_max_px=1.5, lk_patch_error_max=20.,
                max_flow_frame_gap_s=.15, roi_padding_fraction=.15, minimum_roi_side_px=32,
                initial_slots='current unverified interaction-pair detector order, not left/right ordering',
                force_two=False, transported_points_are_measurements=False, training_steps=0)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode('utf-8')).hexdigest()


def query(person):
    xy, valid = points(person, 17)
    scores = np.zeros(17)
    scores[list(UPPER)] = np.asarray(person['scores'])[list(UPPER)]
    scores[~valid] = 0
    return dict(xy=xy.tolist(), scores=scores.tolist(), box_xyxy=bounded_box(person['box_xyxy'], 640, 360),
                search_only=True, physical_identity_verified=False)


def anchor_cost(first, second):
    ax, av = points(first, 17)
    bx, bv = points(second, 17)
    common = [j for j in UPPER if av[j] and bv[j]]
    if not any(j in (5, 6) for j in common) or not any(j in (11, 12) for j in common):
        return math.inf
    return float(np.linalg.norm(ax[common]-bx[common], axis=1).mean())


def match_queries(queries, people):
    if len(queries) != 2:
        raise ValueError('Two provisional search slots required')
    if not 1 <= len(people) <= 8:
        return dict(indices=[None, None], costs=[], status='unknown_candidate_count')
    costs = np.asarray([[anchor_cost(q, p) if torso(p) is not None else math.inf for p in people] for q in queries])
    chosen = []
    for i in (0, 1):
        ranked = sorted(range(len(people)), key=lambda j: (costs[i, j], j))
        j = ranked[0]
        own, other = costs[i, j], costs[1-i, j]
        alternatives = [costs[i, k] for k in ranked[1:]]
        if (not np.isfinite(own) or not np.isfinite(other) or own > 40 or other-own < 12 or
                (alternatives and min(alternatives)-own < 12)):
            chosen.append(None)
        else:
            chosen.append(j)
    if chosen[0] is not None and chosen[0] == chosen[1]:
        chosen = [None, None]
    serial_costs = [[float(v) if np.isfinite(v) else None for v in row] for row in costs]
    return dict(indices=chosen, costs=serial_costs, status='unverified_observed_assignment')


def search_box(person):
    if not np.isfinite(anchor_cost(person, person)):
        return None
    x1, y1, x2, y2 = bounded_box(person['box_xyxy'], 640, 360)
    dx, dy = .15*(x2-x1), .15*(y2-y1)
    box = [int(max(0, math.floor(x1-dx))), int(max(0, math.floor(y1-dy))),
           int(min(640, math.ceil(x2+dx))), int(min(360, math.ceil(y2+dy)))]
    return box if min(box[2]-box[0], box[3]-box[1]) >= 32 else None


def flow_valid(old, new, back, forward_status, backward_status, error):
    arrays = [np.asarray(x) for x in (old, new, back)]
    if any(a.ndim != 2 or a.shape[1] != 2 for a in arrays) or any(a.shape != arrays[0].shape for a in arrays):
        raise ValueError('Aligned sparse flow coordinates required')
    n = len(arrays[0])
    fs, bs, error = (np.asarray(x).reshape(-1) for x in (forward_status, backward_status, error))
    if any(len(a) != n for a in (fs, bs, error)):
        raise ValueError('Sparse flow status count differs')
    old, new, back = arrays
    valid = np.isfinite(old).all(1) & np.isfinite(new).all(1) & np.isfinite(back).all(1)
    valid &= (fs == 1) & (bs == 1) & np.isfinite(error) & (error <= 20)
    valid &= np.linalg.norm(old-back, axis=1) <= 1.5
    valid &= (new[:, 0] >= 10) & (new[:, 0] < 630) & (new[:, 1] >= 10) & (new[:, 1] < 350)
    return valid


def transport(person, frames):
    import cv2
    result = copy.deepcopy(person)
    xy, valid = points(result, 17)
    original = xy.copy()
    use = valid & np.isin(np.arange(17), UPPER)
    diagnostics = []
    params = dict(winSize=(21, 21), maxLevel=3,
                  criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .01), minEigThreshold=1e-4)
    calls = 0
    for previous, current in zip(frames, frames[1:]):
        dt = current['time_s']-previous['time_s']
        if not 0 < dt <= .15+1e-8:
            use[:] = False
            diagnostics.append(dict(status='unknown_native_frame_gap', dt_s=dt))
            break
        ids = np.flatnonzero(use)
        if not len(ids):
            break
        old = xy[ids].astype(np.float32).reshape(-1, 1, 2)
        moved, forward, error = cv2.calcOpticalFlowPyrLK(previous['gray'], current['gray'], old, None, **params)
        calls += 1
        if moved is None:
            use[:] = False
            break
        moved = moved.reshape(-1, 2)
        finite = np.isfinite(moved).all(1)
        safe = moved.copy()
        safe[~finite] = old.reshape(-1, 2)[~finite]
        back, backward, _ = cv2.calcOpticalFlowPyrLK(current['gray'], previous['gray'], safe.reshape(-1, 1, 2), None, **params)
        calls += 1
        if back is None:
            use[:] = False
            break
        good = flow_valid(old.reshape(-1, 2), moved, back.reshape(-1, 2), forward, backward, error)
        use[ids[~good]] = False
        xy[ids[good]] = moved[good]
        diagnostics.append(dict(status='patch_flow_only_not_visibility', native_index=current['native_index'],
                                input_points=len(ids), retained_points=int(good.sum())))
    scores = np.asarray(result['scores'], float)
    scores[~use] = 0
    box = np.asarray(result['box_xyxy'], float)
    if use.any():
        delta = np.median(xy[use]-original[use], axis=0)
        box += np.tile(delta, 2)
        try:
            result['box_xyxy'] = bounded_box(box, 640, 360)
        except ValueError:
            scores[:] = 0
    result.update(xy=xy.tolist(), scores=scores.tolist(), search_only=True)
    return result, dict(steps=diagnostics, lk_calls=calls, valid_upper_points=int((scores >= .3).sum()),
                        anatomical_visibility_verified=False, transported_points_are_measurements=False)


class TemporalQueries:
    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError('Unknown temporal comparison arm')
        self.arm = arm
        self.state = dict(arm=arm, tracks=None, generation=-1, last_time_s=None, previous_pair_observed=False)
        self.predicted = None

    def restore(self, state):
        if state['arm'] != self.arm:
            raise ValueError('Wrong stream state')
        self.state = copy.deepcopy(state)

    def begin(self, time_s, flow=None):
        s = self.state
        if not math.isfinite(time_s) or (s['last_time_s'] is not None and time_s <= s['last_time_s']):
            raise ValueError('Nonmonotone observation time')
        expired = s['tracks'] is not None and any(time_s-t['last_observed_s'] > .64+1e-8 for t in s['tracks'])
        gap = s['last_time_s'] is not None and time_s-s['last_time_s'] > .35+1e-8
        if expired or gap:
            s['tracks'] = None
            s['previous_pair_observed'] = False
        self.predicted = None if s['tracks'] is None else [copy.deepcopy(t['query']) for t in s['tracks']]
        diagnostics = []
        if self.predicted is not None and self.arm != 'memory_native':
            if flow is None:
                raise ValueError('Image-flow callback required')
            predicted = []
            for q in self.predicted:
                q, diagnostic = flow(q)
                predicted.append(q)
                diagnostics.append(diagnostic)
            self.predicted = predicted
        return dict(queries=copy.deepcopy(self.predicted), flow=diagnostics, expired=expired, sample_gap=gap)

    def finish(self, native, time_s, roi_people=None):
        s = self.state
        initialized = s['tracks'] is None
        origins = [None, None]
        chosen = [None, None]
        native_match = None
        if initialized:
            decision = select_pair(native)
            if decision['selected_indices'] is not None:
                chosen = [native[i] for i in decision['selected_indices']]
                origins = [dict(scope='native', index=i) for i in decision['selected_indices']]
                s['generation'] += 1
        else:
            if self.predicted is None:
                raise ValueError('begin must precede observation association')
            native_match = match_queries(self.predicted, native)
            for slot, index in enumerate(native_match['indices']):
                if index is not None:
                    chosen[slot] = native[index]
                    origins[slot] = dict(scope='native', index=index)
                elif roi_people is not None and self.arm == 'flow_roi':
                    assignment = match_queries(self.predicted, roi_people[slot])
                    index = assignment['indices'][slot]
                    if index is not None:
                        chosen[slot] = roi_people[slot][index]
                        origins[slot] = dict(scope='roi', slot=slot, index=index)
        complete = all(p is not None for p in chosen)
        compatible = complete and pair_option(torso(chosen[0]), torso(chosen[1]), 0, 1) is not None
        if initialized and not compatible:
            chosen = [None, None]
            origins = [None, None]
        continued = bool(compatible and not initialized and s['previous_pair_observed'])
        if any(p is not None for p in chosen):
            if initialized:
                s['tracks'] = [dict(query=query(p), last_observed_s=time_s) for p in chosen]
            else:
                for slot, p in enumerate(chosen):
                    if p is not None:
                        s['tracks'][slot] = dict(query=query(p), last_observed_s=time_s)
                    else:
                        s['tracks'][slot]['query'] = copy.deepcopy(self.predicted[slot])
        elif s['tracks'] is not None:
            for slot in (0, 1):
                s['tracks'][slot]['query'] = copy.deepcopy(self.predicted[slot])
        s['previous_pair_observed'] = bool(compatible)
        s['last_time_s'] = time_s
        return dict(pair_people=chosen if compatible else [], observed_people=[p for p in chosen if p is not None],
                    observed_slots=[i for i,p in enumerate(chosen) if p is not None], origins=origins,
                    complete_pair=bool(compatible), initialized=bool(compatible and initialized), continued=continued,
                    generation=s['generation'], native_match=native_match, state=copy.deepcopy(s),
                    physical_identity_verified=False, imputed_measurements=0)


def body_context(record, time_s):
    people = record['pair_people']
    if not record['complete_pair']:
        return dict(status='unknown_observed_pair', rows=[], continued=False)
    norm = float(np.mean([torso(p)['scale'] for p in people]))
    rows = []
    prepared = [points(p, 17) for p in people]
    for actor, target in ((0, 1), (1, 0)):
        ax, av = prepared[actor]
        tx, tv = prepared[target]
        for side, knee, ankle in (('left', 13, 15), ('right', 14, 16)):
            wrists, knees = [j for j in (9,10) if av[j]], [j for j in (13,14) if av[j]]
            hand = leg = None
            if wrists and knees and tv[knee] and tv[ankle]:
                hand = float(min(np.linalg.norm(ax[j]-tx[ankle]) for j in wrists)/norm)
                leg = float(min(np.linalg.norm(ax[j]-tx[knee]) for j in knees)/norm)
            rows.append(dict(actor_track=f"g{record['generation']}:T{actor}",
                             target_track=f"g{record['generation']}:T{target}", side_unverified=side,
                             hand_distance_torso=hand, leg_distance_torso=leg))
    return dict(status='geometry_only_unverified', rows=rows, continued=record['continued'],
                detection_order=[0,1], torso_scale_px=norm, time_s=time_s, identity_verified=False)
