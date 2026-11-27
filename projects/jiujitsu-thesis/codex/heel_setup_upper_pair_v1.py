"""Missingness-aware causal interaction proxy; does not establish physical identity."""
import itertools
import numpy as np
from heel_setup_video_v1 import checked, finite, SETTINGS

UPPER = (0, 5, 6, 11, 12)
VARIANT = dict(name='visible_upper_chain_v1', minimum_common_named_anchors=2,
               requires_common_shoulder=True, nose_required=False,
               torso_scale='mean of observed shoulder-hip chains, at least one per candidate',
               learned=False, imputed_joints=False, force_two=False,
               thresholds_from_baseline=True, identity_verified=False)


def anchor_cost(a, b):
    ax, au = a
    bx, bu = b
    indices = [k for k in UPPER if au[k] and bu[k]]
    if len(indices) < 2 or not any(k in (5, 6) for k in indices):
        return float('inf')
    return float(np.linalg.norm(ax[indices] - bx[indices], axis=1).mean())


class UpperPairCandidates:
    def __init__(self):
        self.previous = None
        self.last_time = None
        self.pending = {}
        self.generation = -1

    def reset(self):
        self.previous = None
        self.pending = {}

    def step(self, people, time_s):
        if not finite(time_s) or (self.last_time is not None and time_s <= self.last_time):
            raise ValueError('Nonmonotone source PTS')
        gap = self.last_time is not None and time_s - self.last_time > SETTINGS['max_gap_s']
        self.last_time = time_s
        if gap:
            self.reset()
        base = dict(time_s=time_s, setup_determined=False, injury_probability=None,
                    identity_verified=False, rows=[])
        if len(people) != 2:
            self.reset()
            return dict(base, status='unknown_person_count')
        prepared = [checked(p) for p in people]
        if any(not np.isfinite(anchor_cost(p, p)) for p in prepared):
            self.reset()
            return dict(base, status='unknown_upper_anchors')
        continued = False
        if self.previous is not None:
            costs = np.array([[anchor_cost(p, q) for q in self.previous] for p in prepared])
            mapping = min(itertools.permutations((0, 1)), key=lambda m:sum(costs[i,m[i]] for i in (0,1)))
            if not all(np.isfinite(costs[i,j]) and costs[i,j] <= SETTINGS['upper_match_max_px'] and
                       costs[i,1-j] - costs[i,j] >= SETTINGS['upper_margin_px'] and
                       costs[1-i,j] - costs[i,j] >= SETTINGS['upper_margin_px']
                       for i,j in enumerate(mapping)):
                self.reset()
                return dict(base, status='unknown_temporal_association')
            order = [mapping.index(i) for i in (0,1)]
            continued = True
        else:
            centers = [float(xy[[k for k in UPPER if use[k]],0].mean()) for xy,use in prepared]
            if abs(centers[0] - centers[1]) < SETTINGS['upper_margin_px']:
                return dict(base, status='unknown_initial_order')
            order = list(np.argsort(centers))
            self.generation += 1
            self.pending = {}
        prepared = [prepared[i] for i in order]
        scales = []
        for xy, use in prepared:
            lengths = [float(np.linalg.norm(xy[s] - xy[h])) for s,h in ((5,11),(6,12)) if use[s] and use[h]]
            if not lengths:
                self.reset()
                return dict(base, status='unknown_torso_scale')
            scales.append(float(np.mean(lengths)))
        norm = float(np.mean(scales))
        if not 20 <= norm <= 240:
            self.reset()
            return dict(base, status='unknown_torso_scale')
        self.previous = prepared
        rows = []
        for actor,target in ((0,1),(1,0)):
            ax, au = prepared[actor]
            tx, tu = prepared[target]
            for side,knee,ankle in (('left',13,15),('right',14,16)):
                key = (actor,target,side)
                wrists = [j for j in (9,10) if au[j]]
                knees = [j for j in (13,14) if au[j]]
                row = dict(actor_track=f'g{self.generation}:T{actor}', target_track=f'g{self.generation}:T{target}',
                           side_unverified=side, hand_distance_torso=None, leg_distance_torso=None,
                           hand_foot_only=None, pair_relational_static=None, pair_relational_temporal=None)
                if wrists and knees and tu[knee] and tu[ankle]:
                    hand = float(min(np.linalg.norm(ax[j] - tx[ankle]) for j in wrists) / norm)
                    leg = float(min(np.linalg.norm(ax[j] - tx[knee]) for j in knees) / norm)
                    simple = hand <= SETTINGS['hand_ankle_distance_torso']
                    relational = simple and leg <= SETTINGS['leg_distance_torso']
                    if relational:
                        self.pending.setdefault(key, time_s)
                    else:
                        self.pending.pop(key, None)
                    temporal = bool(relational and continued and time_s - self.pending[key] >= SETTINGS['dwell_s'] - 1e-9)
                    row.update(hand_distance_torso=hand, leg_distance_torso=leg, hand_foot_only=simple,
                               pair_relational_static=relational, pair_relational_temporal=temporal)
                else:
                    self.pending.pop(key, None)
                rows.append(row)
        return dict(base, status='geometry_only_unverified', continued=continued,
                    detection_order=[int(i) for i in order], torso_scale_px=norm, rows=rows)
