"""Conservative all-person upper-body association, never verified athlete identity."""
import numpy as np
from scipy.optimize import linear_sum_assignment

from upper_hypothesis_groups import observation

SETTINGS = dict(max_gap_s=.45, max_upper_distance=.8, assignment_margin=.15,
                confirmation_observations=3, max_lower_speed_scales_s=6.,
                scale_ratio_limit=2., motion_model='last observed upper joints',
                interpolation=False, athlete_pair_selection=False)


def association_cost(a, b):
    if not a['eligible'] or not b['eligible']:
        return 1e6
    ratio = max(a['scale'], b['scale'])/min(a['scale'], b['scale'])
    if ratio > SETTINGS['scale_ratio_limit']:
        return 1e6
    joints = [5, 6] + ([0] if a['valid'][0] and b['valid'][0] else [])
    distance = np.linalg.norm(a['xy'][joints]-b['xy'][joints], axis=1).max()
    return float(distance/min(a['scale'], b['scale'])/SETTINGS['max_upper_distance'])


def conservative_assignment(cost):
    cost = np.asarray(cost, float)
    if cost.ndim != 2 or not np.isfinite(cost).all() or (cost < 0).any():
        raise ValueError('Expected finite nonnegative cost matrix')
    m, n = cost.shape
    if not m or not n:
        return []
    rows, cols = linear_sum_assignment(np.concatenate([cost, np.ones((m, m))], axis=1))
    accepted = []
    for r, c in zip(rows, cols):
        if c >= n or cost[r, c] >= 1.:
            continue
        row_alt = min(1., np.delete(cost[r], c).min(initial=1.))
        col_alt = min(1., np.delete(cost[:, c], r).min(initial=1.))
        margin = min(row_alt, col_alt)-cost[r, c]
        if margin >= SETTINGS['assignment_margin']:
            accepted.append((int(r), int(c), float(margin)))
    return accepted


class UpperTracker:
    def __init__(self):
        self.tracks = {}
        self.next_id = 1
        self.shot = None
        self.last_pts = None

    def step(self, groups, width, height, pts, shot=0):
        if not np.isfinite(pts) or (self.last_pts is not None and pts <= self.last_pts):
            raise ValueError('PTS must be finite and strictly increasing')
        reset = self.shot is not None and shot != self.shot
        if shot != self.shot:
            self.tracks = {}
            self.shot = shot
        self.last_pts = pts
        expired = [k for k, t in self.tracks.items() if pts-t['pts'] > SETTINGS['max_gap_s']]
        for k in expired:
            del self.tracks[k]
        observations = [observation(dict(xy=g['representative_xy'], scores=g['representative_scores']),
                                    width, height) for g in groups]
        ids = sorted(self.tracks)
        cost = np.asarray([[association_cost(self.tracks[k]['observation'], o) for o in observations]
                           for k in ids], float).reshape((len(ids), len(groups)))
        matches = {c: (ids[r], margin) for r, c, margin in conservative_assignment(cost)}
        used = {k for k, _ in matches.values()}
        for k in ids:
            if k not in used:
                self.tracks[k]['streak'] = 0
        rows = []
        for i, (g, obs) in enumerate(zip(groups, observations)):
            old = None
            tid, margin, state = None, None, 'upper_unavailable'
            if i in matches:
                tid, margin = matches[i]
                old = self.tracks[tid]
                streak = old['streak']+1
                state = 'continued' if streak >= SETTINGS['confirmation_observations'] else 'tentative'
            elif obs['eligible']:
                if len(ids) and np.any(cost[:, i] < 1.):
                    state = 'ambiguous_withheld'
                else:
                    tid = self.next_id
                    self.next_id += 1
                    streak, state = 1, 'new_tentative'
            lower = []
            for joint in range(11, 17):
                source = next(x for x in g['lower'] if x['joint'] == joint)
                status = source['status']
                point, speed = None, None
                if not obs['valid'][joint]:
                    status = 'missing'
                elif status == 'conflicting_hypotheses':
                    status = 'within_frame_conflict'
                elif tid is None or state != 'continued':
                    status = 'identity_tentative_or_withheld'
                elif old is None or old['streak'] == 0 or not old['observation']['valid'][joint]:
                    status = 'no_previous_observation'
                else:
                    speed = float(np.linalg.norm(obs['xy'][joint]-old['observation']['xy'][joint]) /
                                  min(obs['scale'], old['observation']['scale'])/(pts-old['pts']))
                    if speed > SETTINGS['max_lower_speed_scales_s']:
                        status = 'temporal_motion_outlier'
                    else:
                        status = 'continuous_unverified'
                        point = obs['xy'][joint].tolist()
                lower.append(dict(joint=joint, status=status, xy=point,
                                  speed_shoulder_scales_s=speed, measurement_eligible=False))
            if tid is not None:
                self.tracks[tid] = dict(observation=obs, pts=pts, streak=streak)
            rows.append(dict(group_index=i, track_id=tid, state=state, margin=margin,
                             source_indices=g['source_indices'], upper_eligible=obs['eligible'],
                             lower=lower, identity_verified=False, athlete_id=None))
        return dict(rows=rows, expired_ids=expired, shot_reset=reset,
                    selected_athlete_pair=None, accuracy=None, measurement_eligible=False)
