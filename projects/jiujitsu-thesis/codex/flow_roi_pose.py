"""Past whole-pose flow proposes crops; only fresh RGB inference supplies joints."""
import copy

import numpy as np

ARMS = ('detector_box', 'flow_box')
SETTINGS = dict(score_display=.3, seed_score=.3, max_gap_s=.25,
                min_flow_joints=6, min_flow_lower=2, margin_per_side=.15,
                min_box_side=32., area_ratio_min=.2, area_ratio_max=2.,
                future_frames=False, flow_joints_are_measurements=False,
                identity_verified=False, measurement_eligible=False)
MODEL_SHA = 'bd033156e5104c4f5d2edfe0453e02661e30a2f3da453ec93c8764d561b83054'
VENDOR_COMMIT = '03a1693e59e4f7cd84582c0fb30459b3bf18ad42'
LOWER = (11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22)
EDGES = ((5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12),
         (11, 12), (11, 13), (13, 15), (12, 14), (14, 16))


def pose_arrays(person, width, height, count=17):
    xy = np.asarray(person['xy'], float)
    scores = np.asarray(person['scores'], float)
    if xy.shape != (count, 2) or scores.shape != (count,) or not np.isfinite(xy).all() or not np.isfinite(scores).all():
        raise ValueError('Invalid finite pose shape')
    valid = ((scores >= SETTINGS['score_display']) & (xy[:, 0] >= 0) &
             (xy[:, 0] < width) & (xy[:, 1] >= 0) & (xy[:, 1] < height))
    return xy, scores, valid


def clip_box(box, width, height):
    b = np.asarray(box, float)
    if width <= 0 or height <= 0 or b.shape != (4,) or not np.isfinite(b).all():
        raise ValueError('Finite xyxy box and positive dimensions required')
    if b[0] >= b[2] or b[1] >= b[3]:
        raise ValueError('Reversed/empty box')
    b = np.clip(b, [0, 0, 0, 0], [width, height, width, height])
    if b[2] - b[0] < 4 or b[3] - b[1] < 4:
        return None
    return b.tolist()


def flow_box(points, current, detector, width, height):
    if len(points) < SETTINGS['min_flow_joints'] or not {5, 6}.issubset(points) or sum(j in points for j in range(11, 17)) < SETTINGS['min_flow_lower']:
        return None, 'insufficient_flow_body'
    p = np.asarray(list(points.values()), float)
    if p.ndim != 2 or p.shape[1] != 2 or not np.isfinite(p).all():
        raise ValueError('Finite propagated points required')
    lo, hi = p.min(axis=0), p.max(axis=0)
    span = np.maximum(hi - lo, SETTINGS['min_box_side'])
    center = (lo + hi) / 2
    half = span * (.5 + SETTINGS['margin_per_side'])
    box = clip_box(np.r_[center - half, center + half], width, height)
    if box is None:
        return None, 'empty_flow_box'
    xy, _, valid = pose_arrays(current, width, height)
    if not valid[5] or not valid[6]:
        return None, 'current_upper_missing'
    if not all(box[0] <= xy[j, 0] <= box[2] and box[1] <= xy[j, 1] <= box[3] for j in (5, 6)):
        return None, 'current_shoulders_outside_flow_box'
    ratio = ((box[2] - box[0]) * (box[3] - box[1]) /
             ((detector[2] - detector[0]) * (detector[3] - detector[1])))
    if not SETTINGS['area_ratio_min'] <= ratio <= SETTINGS['area_ratio_max']:
        return None, 'flow_area_outlier'
    return box, 'past_body_flow_box'


class CropMemory:
    def __init__(self, flow):
        self.flow = flow
        self.memory = {}
        self.shot = None
        self.last_pts = None

    def step(self, people, groups, upper, pair, gray, pts, shot):
        if not np.isfinite(pts) or self.last_pts is not None and pts <= self.last_pts:
            raise ValueError('Increasing finite PTS required')
        if len(groups) != len(upper['rows']):
            raise ValueError('Group/track mismatch')
        if pair is not None and (len(pair) != 2 or len(set(pair)) != 2):
            raise ValueError('Two distinct provisional IDs required')
        if self.shot != shot:
            self.memory = {}
            self.shot = shot
        self.last_pts = pts
        self.memory = {k: v for k, v in self.memory.items() if pts - v['pts'] <= SETTINGS['max_gap_s']}
        height, width = gray.shape
        slots = []
        if pair is None:
            return slots
        for tid in pair:
            active = [(g, r) for g, r in zip(groups, upper['rows']) if r['track_id'] == tid and r['state'] == 'continued']
            if not active:
                continue
            if len(active) != 1:
                raise ValueError('Duplicate current upper ID')
            group, row = active[0]
            index = group['representative']
            person = people[index]
            xy, scores, valid = pose_arrays(person, width, height)
            detector = clip_box(person['box'], width, height)
            if detector is None:
                continue
            points = {j: xy[j].tolist() for j in range(17) if valid[j]}
            proposed, reason, past_pts, propagated = None, 'no_past_pose', None, {}
            old = self.memory.get(tid)
            if old is not None:
                past_pts = old['pts']
                propagated, _ = self.flow(old['gray'], gray, old['points'], old['pts'], pts)
                proposed, reason = flow_box(propagated, person, detector, width, height)
            slots.append(dict(track_id=tid, group_index=row['group_index'], source_index=index,
                current_rtmo=copy.deepcopy(person), detector_box=detector,
                flow_box=proposed if proposed is not None else copy.deepcopy(detector),
                proposal_status=reason, past_pts=past_pts,
                propagated_prior={str(j):p for j, p in propagated.items()},
                identity_verified=False, measurement_eligible=False, risk_warning=None))
            # Use unchanged past RTMO only, not one arm's re-inferred pose, for shared proposals.
            self.memory[tid] = dict(points=points, gray=gray.copy(), pts=pts)
        return slots


def validate_prediction(xy, scores):
    xy, scores = np.asarray(xy, float), np.asarray(scores, float)
    if xy.shape != (1, 133, 2) or scores.shape != (1, 133) or not np.isfinite(xy).all() or not np.isfinite(scores).all():
        raise ValueError('Finite one-crop COCO-WholeBody-133 prediction required')
    return dict(xy=xy[0].tolist(), scores=scores[0].tolist(),
                coordinate_source='fresh_current_rgb_rtmw', identity_verified=False,
                measurement_eligible=False, joint_measurements=None, risk_warning=None)


def frame_diagnostics(task, outputs):
    width, height = task['width'], task['height']
    result = {}
    for arm in ARMS:
        shown, shanks, duplicate, anchor_errors, upper_preference = 0, 0, 0, [], []
        poses = []
        for slot, row in zip(task['slots'], outputs):
            pose = row[arm]
            xy, _, valid = pose_arrays(pose, width, height, 133)
            shown += int(valid[list(LOWER)].sum())
            shanks += sum(bool(valid[k] and valid[a]) for k, a in ((13, 15), (14, 16)))
            poses.append((xy, valid))
            own, _, own_valid = pose_arrays(slot['current_rtmo'], width, height)
            if all(valid[j] and own_valid[j] for j in (5, 6)):
                scale = np.linalg.norm(own[5] - own[6])
                if scale >= 4:
                    distance = float(np.linalg.norm(xy[[5, 6]] - own[[5, 6]], axis=1).mean() / scale)
                    anchor_errors.append(distance)
                    others = [s for s in task['slots'] if s['track_id'] != slot['track_id']]
                    if len(others) == 1:
                        other, _, ov = pose_arrays(others[0]['current_rtmo'], width, height)
                        if ov[5] and ov[6]:
                            other_distance = float(np.linalg.norm(xy[[5, 6]] - other[[5, 6]], axis=1).mean() / scale)
                            upper_preference.append(distance < other_distance)
        if len(poses) == 2:
            a, av = poses[0]; b, bv = poses[1]
            duplicate = sum(bool(av[j] and bv[j] and np.linalg.norm(a[j] - b[j]) <= 6) for j in LOWER)
        result[arm] = dict(displayed_lower_points=shown, displayed_shanks=shanks,
            same_label_near_pairs=duplicate, raw_upper_anchor_errors=anchor_errors,
            raw_upper_own_preference=upper_preference, accuracy=None)
    return result
