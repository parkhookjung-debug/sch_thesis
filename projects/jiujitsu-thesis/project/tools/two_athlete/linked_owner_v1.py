"""Conditional local/body-route ownership evidence and causal confirmation only."""
import copy
import math
import cv2
import numpy as np
import torch
from torchvision.ops import nms
from candidate_validator_v1 import patch_feature

ARMS = ('local', 'upper_path', 'pelvis_path')
DIMS = dict(local=48, upper_path=144, pelvis_path=144)
SETTINGS = dict(seed=10031, steps=100, lr=.01, checkpoint_every=20,
    owner_margins=[0., .5, 1., 2.], display_margin=.5, path_samples=9,
    duplicate_radius_px=6., capacity_per_owner_kind=2, confirmations=3,
    max_gap_s=.25, motion_shoulder_scale=.45, minimum_shoulder_span_px=4.,
    no_future_frames=True, interpolation=False, measured_pelvis=False,
    identity_verified=False, automatic_deployment=False, independent_accuracy=None)


def project(row, owner, xy, transforms):
    tr = transforms.get_affine_transform(row['centers'][owner].numpy(),
        row['scales'][owner].numpy(), 0, [288, 384])
    return transforms.affine_transform(np.asarray(xy, dtype=float), tr) / 4


def route_feature(features, owner, route):
    route = np.asarray(route, dtype=float)
    if route.ndim != 2 or route.shape[1] != 2 or len(route) < 2 or not np.isfinite(route).all():
        raise ValueError('Finite feature-sampling route required')
    values = []
    for start, end in zip(route[:-1], route[1:]):
        for xy in np.linspace(start, end, SETTINGS['path_samples']):
            value = patch_feature(features, owner, xy)
            if value is None:
                return None
            values.append(value)
    return torch.stack(values).mean(0)


def evidence(features, teacher, row, upper_xy, upper_valid, point, arm, transforms):
    if arm not in ARMS:
        raise ValueError('Unknown ownership comparison')
    if teacher.shape != (2,17,96,72) or not torch.isfinite(teacher).all():
        raise ValueError('Finite frozen COCO17 teacher required')
    xy = np.asarray(upper_xy, dtype=float); valid = np.asarray(upper_valid)
    if xy.shape != (2,17,2) or valid.shape != (2,17) or valid.dtype != np.bool_:
        raise ValueError('Paired current upper conditions required')
    if valid[:,11:].any():
        raise ValueError('Lower targets cannot be upper ownership prompts')
    if not np.isfinite(xy[valid]).all() or np.asarray(point).shape != (2,) or not np.isfinite(point).all():
        raise ValueError('Finite observed candidate and valid upper points required')
    vectors = []; anchors = []
    for owner in (0,1):
        here = project(row, owner, point, transforms)
        local = patch_feature(features, owner, here)
        if local is None:
            return None, 'point_patch_outside_owner_or_rival_crop'
        anchor = dict(owner_condition=owner, upper_xy=None, predicted_pelvis_xy=None,
            pelvis_observed=False, anatomical_side='unknown')
        if arm == 'local':
            vector = local
        else:
            if not valid[owner,5:7].all():
                return None, 'both_current_shoulders_required'
            upper = xy[owner,5:7].mean(0); at = project(row,owner,upper,transforms)
            upper_feature = patch_feature(features,owner,at)
            if upper_feature is None:
                return None, 'upper_anchor_patch_outside_crop'
            anchor['upper_xy'] = upper.tolist()
            route = [at,here]
            if arm == 'pelvis_path':
                score,index = teacher[owner,11:13].reshape(-1).max(0)
                if float(score) <= 0:
                    return None, 'no_positive_predicted_pelvis_peak'
                offset = int(index) % (96*72)
                hip = np.array([offset%72, offset//72],dtype=float)
                if patch_feature(features,owner,hip) is None:
                    return None, 'predicted_pelvis_patch_outside_crop'
                anchor['predicted_pelvis_xy'] = transforms.transform_preds(
                    hip[None],row['centers'][owner].numpy(),row['scales'][owner].numpy(),[72,96])[0].tolist()
                route = [at,hip,here]
            path = route_feature(features,owner,route)
            if path is None:
                return None, 'incomplete_body_route_feature_support'
            vector = torch.cat((local,upper_feature,path))
        vectors.append(vector);anchors.append(anchor)
    return torch.stack(vectors), anchors


def normalize_fit(x):
    if x.ndim != 3 or x.shape[1] != 2 or x.shape[2] not in DIMS.values() or not len(x) or not torch.isfinite(x).all():
        raise ValueError('Finite nonempty paired training features required')
    return x.mean((0,1)), x.flatten(0,1).std(0,unbiased=False).clamp_min(1e-4)


def model(arm):
    if arm not in DIMS:raise ValueError('Unknown owner head')
    return torch.nn.Linear(DIMS[arm],1,bias=False)


def logits(m,x,mean,scale):
    if x.ndim != 3 or x.shape[1:] != (2,m.in_features) or not torch.isfinite(x).all():
        raise ValueError('Paired features must refer to the same physical point')
    if mean.shape != (m.in_features,) or scale.shape != mean.shape or not torch.isfinite(mean).all() or not torch.isfinite(scale).all() or not (scale>0).all():
        raise ValueError('Finite training-only normalization required')
    scores = m((x-mean)/scale).squeeze(-1)
    return scores[:,1]-scores[:,0]


def decide(value,margin):
    if not math.isfinite(value) or not math.isfinite(margin) or margin<0:
        raise ValueError('Finite owner contrast and nonnegative margin required')
    return dict(proposed_owner=1 if value>0 else 0, owner_logit_contrast=value,
        owner_logit_margin=abs(value), ownership_retained=abs(value)>margin,
        identity_verified=False, measurement_eligible=False, side='unknown',
        owner_score_is_probability=False, risk_warning=None, clinical_angles=None)


def exclusive(points):
    """Conservative conflicts plus library NMS; no global pose/tracker claim."""
    out = copy.deepcopy(points)
    for p in out:
        if type(p['owner']) is not int or p['owner'] not in (0,1) or p['kind'] not in ('knee','ankle') or np.asarray(p['xy']).shape!=(2,) or not np.isfinite(p['xy']).all():
            raise ValueError('Finite current paired joint candidates required')
        if p['candidate_retained'] and (p['assigned_owner']!=p['owner'] or not math.isfinite(p['owner_logit_margin']) or p['owner_logit_margin']<=0):
            raise ValueError('Retained ownership must have positive contrast evidence')
    active = [i for i,p in enumerate(out) if p['candidate_retained']]
    conflicts = set()
    for i in active:
        for j in active:
            if j<=i or out[i]['kind']!=out[j]['kind']:continue
            if np.linalg.norm(np.asarray(out[i]['xy'])-out[j]['xy'])<=SETTINGS['duplicate_radius_px'] and out[i]['owner']!=out[j]['owner']:
                conflicts.update((i,j))
    for i in conflicts:out[i].update(candidate_retained=False,assigned_owner=None,reason='nearby_opposite_owner_conflict')
    for owner in (0,1):
        for kind in ('knee','ankle'):
            ids=[i for i,p in enumerate(out) if p['candidate_retained'] and p['owner']==owner and p['kind']==kind]
            if not ids:continue
            xy=torch.tensor([out[i]['xy'] for i in ids],dtype=torch.float32)
            radius=SETTINGS['duplicate_radius_px']/2
            boxes=torch.cat((xy-radius,xy+radius),1)
            scores=torch.tensor([out[i]['owner_logit_margin'] for i in ids],dtype=torch.float32)
            keep=nms(boxes,scores,0.).tolist(); kept={ids[j] for j in keep[:SETTINGS['capacity_per_owner_kind']]}
            for i in ids:
                if i not in kept:out[i].update(candidate_retained=False,assigned_owner=None,reason='duplicate_or_owner_kind_capacity')
    return out


class CausalConfirmation:
    """Confirm current candidates under existing upper IDs, not a new ID tracker."""
    def __init__(self):
        self.epoch=None;self.pts=None;self.previous=[];self.spans=None

    def step(self,points,pts,epoch,spans):
        spans=np.asarray(spans,dtype=float)
        if not math.isfinite(pts) or spans.shape!=(2,) or not np.isfinite(spans).all() or (spans<0).any():
            raise ValueError('Finite current time and shoulder spans required')
        for p in points:
            if p['identity_verified'] or p['measurement_eligible'] or p['side']!='unknown':
                raise ValueError('Causal persistence cannot verify identity or anatomy')
            if p['owner'] not in (0,1) or p['kind'] not in ('knee','ankle') or np.asarray(p['xy']).shape!=(2,) or not np.isfinite(p['xy']).all():
                raise ValueError('Finite current observations required')
        reset=epoch!=self.epoch
        if not reset and self.pts is not None and pts<=self.pts:
            raise ValueError('Strictly increasing within-epoch time required')
        dt=None if reset or self.pts is None else pts-self.pts
        previous=[] if reset or dt is None or dt>SETTINGS['max_gap_s'] else self.previous
        out=copy.deepcopy(points); current=[]
        for p in out:
            p.update(confirmation_streak=0,past_support_pts=None)
            if p['candidate_retained']:
                p.update(candidate_retained=False,reason='causal_bootstrap_or_unmatched')
        for owner in (0,1):
            for kind in ('knee','ankle'):
                ids=[i for i,p in enumerate(points) if p['candidate_retained'] and p['owner']==owner and p['kind']==kind]
                old=[p for p in previous if p['owner']==owner and p['kind']==kind]
                matches={}
                if ids and old and spans[owner]>=SETTINGS['minimum_shoulder_span_px'] and self.spans[owner]>=SETTINGS['minimum_shoulder_span_px']:
                    query=np.array([points[i]['xy'] for i in ids],np.float32)
                    train=np.array([p['xy'] for p in old],np.float32)
                    matcher=cv2.BFMatcher(cv2.NORM_L2,crossCheck=True)
                    for match in matcher.match(query,train):
                        limit=SETTINGS['motion_shoulder_scale']*min(spans[owner],self.spans[owner])
                        if match.distance<limit:matches[ids[match.queryIdx]]=old[match.trainIdx]
                for i in ids:
                    p=out[i]; prior=matches.get(i); streak=1 if prior is None else prior['confirmation_streak']+1
                    support=None if prior is None else self.pts
                    p.update(confirmation_streak=streak,past_support_pts=support)
                    if spans[owner]<SETTINGS['minimum_shoulder_span_px']:
                        p['reason']='current_shoulder_scale_unavailable';streak=0;p['confirmation_streak']=0
                    elif streak>=SETTINGS['confirmations']:
                        p.update(candidate_retained=True,reason='causally_confirmed_unverified_owner')
                    current.append(dict(owner=owner,kind=kind,xy=copy.deepcopy(p['xy']),confirmation_streak=streak))
        for p in out:
            if not p['candidate_retained']:p['assigned_owner']=None
        self.previous=current;self.spans=spans.copy();self.epoch=copy.deepcopy(epoch);self.pts=pts
        return out
