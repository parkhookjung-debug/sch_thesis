"""Causal current-frame limb selection under provisional upper-body tracks."""
from dataclasses import asdict, dataclass

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from upper_hypothesis_groups import observation
from temporal_flow_probe import propagate

SIDES = {'left': (11, 13, 15), 'right': (12, 14, 16)}


@dataclass(frozen=True)
class LimbSettings:
    merge_distance: float = .35
    match_distance: float = .45
    match_margin: float = .12
    duplicate_distance: float = .12
    max_gap_s: float = .25
    confirmation_observations: int = 3
    image_motion: bool = True

    def __post_init__(self):
        for field in ('merge_distance', 'match_distance', 'match_margin', 'duplicate_distance', 'max_gap_s'):
            if not np.isfinite(getattr(self, field)) or getattr(self, field) <= 0:
                raise ValueError('Invalid limb settings')
        if type(self.confirmation_observations) is not int or self.confirmation_observations < 1:
            raise ValueError('Invalid confirmation count')
        if type(self.image_motion) is not bool:
            raise ValueError('Invalid image-motion switch')


def chain_distance(a, b, scale):
    """Both lower joints are required; a hip contributes only when present in both."""
    common = sorted(set(a) & set(b))
    if len(common) < 2:
        return float('inf')
    return float(max(np.linalg.norm(np.asarray(a[j])-b[j]) for j in common)/scale)


def limb_candidates(people, group, width, height, side):
    hip, knee, ankle = SIDES[side]
    candidates = []
    for index in group['source_indices']:
        obs = observation(people[index], width, height)
        if not obs['valid'][knee] or not obs['valid'][ankle]:
            continue
        if np.linalg.norm(obs['xy'][knee]-obs['xy'][ankle]) < 4:
            continue
        joints = [knee, ankle]
        if obs['valid'][hip] and np.linalg.norm(obs['xy'][hip]-obs['xy'][knee]) >= 4:
            joints.insert(0, hip)
        candidates.append(dict(source_index=index,
                               points={j:obs['xy'][j].tolist() for j in joints},
                               scores={j:float(obs['scores'][j]) for j in joints}))
    return candidates


def candidate_clusters(candidates, scale, threshold):
    if len(candidates) < 2:
        return [[0]] if candidates else []
    distance = np.zeros((len(candidates), len(candidates)))
    for i in range(len(candidates)):
        for j in range(i+1, len(candidates)):
            distance[i, j] = distance[j, i] = chain_distance(candidates[i]['points'], candidates[j]['points'], scale)
    labels = fcluster(linkage(squareform(distance), method='complete'), threshold, criterion='distance')
    return sorted([[i for i, label in enumerate(labels) if label == value] for value in set(labels)], key=min)


def image_prior(previous_gray, current_gray, points):
    tracks = [dict(point_id=str(j), xy=xy) for j, xy in points.items()]
    kept, duplicate = propagate(previous_gray, current_gray, tracks)
    return {int(t['point_id']):t['xy'] for t in kept}, duplicate


class LimbHypothesisTracker:
    def __init__(self, settings=None, flow_provider=None, candidate_filter=None):
        self.settings = settings or LimbSettings()
        if flow_provider is not None and not callable(flow_provider):
            raise ValueError('Invalid flow provider')
        self.flow_provider = flow_provider
        if candidate_filter is not None and not callable(candidate_filter):
            raise ValueError('Invalid candidate filter')
        self.candidate_filter = candidate_filter
        self.memory = {}
        self.last_pts = None
        self.shot = None

    def step(self, people, groups, upper_result, gray, pts, shot=0):
        if gray.dtype != np.uint8 or gray.ndim != 2:
            raise ValueError('Expected uint8 grayscale image')
        if not np.isfinite(pts) or (self.last_pts is not None and pts <= self.last_pts):
            raise ValueError('Strictly increasing finite PTS required')
        if len(groups) != len(upper_result['rows']):
            raise ValueError('Upper/group count mismatch')
        height, width = gray.shape
        cfg = self.settings
        reset = self.shot is not None and self.shot != shot
        if self.shot != shot:
            self.memory.clear()
            self.shot = shot
        self.last_pts = pts
        for key in list(self.memory):
            if pts-self.memory[key]['pts'] > cfg.max_gap_s:
                del self.memory[key]
        rows, proposals = [], []
        for group, upper in zip(groups, upper_result['rows']):
            if group['group_index'] != upper['group_index'] or group['source_indices'] != upper['source_indices']:
                raise ValueError('Upper/group association mismatch')
            obs = observation(dict(xy=group['representative_xy'], scores=group['representative_scores']), width, height)
            row = dict(group_index=group['group_index'], track_id=upper['track_id'], upper_state=upper['state'], limbs=[])
            rows.append(row)
            for side, joints in SIDES.items():
                item = dict(side=side, status='upper_unavailable', points=[], selected_source_index=None,
                            candidate_count=0, cluster_count=0, matching_distance=None, margin=None,
                            flow_supported_joints=[], duplicate_gray_frame=False, partial=False,
                            identity_verified=False, athlete_id=None, measurement_eligible=False,
                            projected_knee_angle_deg=None, shank_orientation_deg=None)
                row['limbs'].append(item)
                if upper['track_id'] is None or not obs['eligible']:
                    continue
                candidates = limb_candidates(people, group, width, height, side)
                if self.candidate_filter is not None:
                    keep = [self.candidate_filter(side, c) for c in candidates]
                    if any(type(value) is not bool for value in keep):
                        raise ValueError('Candidate filter must return bool')
                    item['surface_rejected_candidates'] = sum(not value for value in keep)
                    candidates = [c for c, value in zip(candidates, keep) if value]
                clusters = candidate_clusters(candidates, obs['scale'], cfg.merge_distance)
                item.update(candidate_count=len(candidates), cluster_count=len(clusters))
                key = (upper['track_id'], side)
                old = self.memory.get(key)
                if not candidates:
                    item['status'] = 'no_current_knee_ankle_chain'
                    if old:
                        old['streak'] = 0
                    continue
                choice = None
                if old is None:
                    if len(clusters) == 1:
                        choice = max(range(len(candidates)), key=lambda i:(np.mean(list(candidates[i]['scores'].values())), -candidates[i]['source_index']))
                        item['status'] = 'bootstrap_tentative'
                    else:
                        item['status'] = 'no_unambiguous_history'
                else:
                    prior = old['candidate']['points']
                    if cfg.image_motion:
                        if self.flow_provider is None:
                            prior, duplicate = image_prior(old['gray'], gray, prior)
                        else:
                            prior, duplicate = self.flow_provider(old['gray'], gray, prior, old['pts'], pts)
                        item.update(flow_supported_joints=sorted(prior), duplicate_gray_frame=duplicate)
                    knee, ankle = joints[1:]
                    if knee not in prior or ankle not in prior:
                        item['status'] = 'image_correspondence_unavailable'
                    else:
                        distances = [chain_distance(c['points'], prior, min(obs['scale'], old['scale'])) for c in candidates]
                        ranked = sorted((min((distances[i], i) for i in cluster), cluster) for cluster in clusters)
                        best, choice = ranked[0][0]
                        runner = min(cfg.match_distance, ranked[1][0][0] if len(ranked) > 1 else cfg.match_distance)
                        margin = runner-best
                        item.update(matching_distance=best, margin=margin)
                        if best > cfg.match_distance or margin < cfg.match_margin:
                            choice = None
                            item['status'] = 'motion_or_alternative_ambiguous'
                if choice is None:
                    if old:
                        old['streak'] = 0
                    continue
                proposals.append(dict(key=key, item=item, candidate=candidates[choice], old=old,
                                      scale=obs['scale'], upper_state=upper['state'], conflicted=False))
        # Reject duplicate entire lower chains across persons or anatomical sides.
        for i, a in enumerate(proposals):
            for b in proposals[i+1:]:
                pa = np.asarray(list(a['candidate']['points'].values())[-2:])
                pb = np.asarray(list(b['candidate']['points'].values())[-2:])
                if float(np.linalg.norm(pa-pb, axis=1).max()/min(a['scale'], b['scale'])) <= cfg.duplicate_distance:
                    a['conflicted'] = b['conflicted'] = True
        for p in proposals:
            item, old, candidate = p['item'], p['old'], p['candidate']
            if p['conflicted']:
                item['status'] = 'shared_chain_ambiguous'
                if old:
                    old['streak'] = 0
                continue
            streak = old['streak']+1 if old else 1
            self.memory[p['key']] = dict(candidate=candidate, pts=pts, gray=gray.copy(), scale=p['scale'], streak=streak)
            if p['upper_state'] != 'continued' or streak < cfg.confirmation_observations:
                item['status'] = 'bootstrap_tentative'
                continue
            item.update(status='current_chain_unverified', selected_source_index=candidate['source_index'],
                        partial=len(candidate['points']) == 2,
                        points=[dict(joint=j, xy=xy, score=candidate['scores'][j], measurement_eligible=False)
                                for j, xy in candidate['points'].items()])
            hip, knee, ankle = SIDES[item['side']]
            points = candidate['points']
            delta = np.asarray(points[ankle])-points[knee]
            item['shank_orientation_deg'] = float(np.degrees(np.arctan2(delta[1], delta[0])))
            if hip in points:
                a, b = np.asarray(points[hip])-points[knee], delta
                item['projected_knee_angle_deg'] = float(np.degrees(np.arccos(np.clip(np.dot(a, b)/np.linalg.norm(a)/np.linalg.norm(b), -1, 1))))
        return dict(rows=rows, shot_reset=reset, settings=asdict(cfg),
                    selected_athlete_pair=None, identity_accuracy=None, measurement_eligible=False,
                    future_frames_used=False, interpolated_joints=0)
