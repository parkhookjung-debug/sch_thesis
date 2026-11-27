"""Condition-perturbation reliability is weak evidence, never absent-joint truth."""
import torch
from ai_owner_data import partial_maps
from ai_owner_model import sidefree_loss, sample_value

ARMS = ('control', 'uniform_release', 'selective_release', 'selective_label')
SETTINGS = dict(steps=80, checkpoints=[20,40,80], seed=10031, learning_rate=1e-4,
    grad_clip=1., evidence_sigma=.05, point_spread_sigma_heatmap=3., point_weight_floor=.25,
    views=['clean','noisy','stress'], initialization='paired_decoder_v1/cache/initial.pt independent decoder',
    final_checkpoint_fixed=80, trainable_parameters=28034,
    temporal_training=False, new_negative_labels=False, automatic_deployment=False,
    independent_accuracy=None)


def train_role(row):
    if (row.get('role')!='licensed_AI_weak_train' or row.get('weak_train_only') is not True
            or row.get('independent_ground_truth') is not False):
        raise ValueError('Only licensed AI-weak training inputs may build or use trust')


def derive(views, row):
    train_role(row)
    if views.shape!=(3,2,2,96,72) or not torch.isfinite(views).all():
        raise ValueError('Three finite condition-perturbed evidence views required')
    if views.device.type!='cpu':
        raise ValueError('Trust preparation uses immutable CPU maps')
    for point in row['points']:
        if (type(point['owner']) is not int or point['owner'] not in (0,1)
                or type(point['kind']) is not int or point['kind'] not in (0,1)):
            raise ValueError('Paired owner and knee/ankle kind required')
    target, mask = partial_maps(row['points'])
    if not torch.equal(target, row['targets']) or not torch.equal(mask, row['mask']):
        raise ValueError('Original partial supervision does not reconstruct')
    variance = views.var(0, unbiased=False)
    anchor_trust = torch.exp(-variance/SETTINGS['evidence_sigma']**2)
    yy, xx = torch.meshgrid(torch.arange(96), torch.arange(72), indexing='ij')
    field = torch.ones_like(mask); weights=[]; spreads=[]
    for point in row['points']:
        o,k=int(point['owner']),int(point['kind'])
        x,y=point['heatmap_xy'].tolist()
        region=((xx-x).square()+(yy-y).square())<=36.
        coords=[]
        for view in views:
            flat=view[o,k].masked_fill(~region, float('-inf')).flatten().argmax()
            coords.append([int(flat)%72,int(flat)//72])
        coords=torch.tensor(coords,dtype=torch.float32)
        spread=float(((coords-coords.mean(0))**2).sum(1).mean())
        weight=SETTINGS['point_weight_floor']+(1-SETTINGS['point_weight_floor'])*float(
            torch.exp(torch.tensor(-spread/SETTINGS['point_spread_sigma_heatmap']**2)))
        field[o,k][region]=torch.minimum(field[o,k][region], torch.tensor(weight))
        weights.append(weight);spreads.append(spread)
    return dict(anchor_trust=anchor_trust, supervision_trust=field,
        point_weights=torch.tensor(weights), point_spread_square=spreads,
        role='licensed_AI_weak_train', weak_train_only=True, independent_ground_truth=False)


def checked(row, pred):
    train_role(row)
    for key in ('anchor_trust','supervision_trust'):
        value=row[key]
        if value.shape!=pred.shape or not torch.isfinite(value).all() or (value<0).any() or (value>1).any():
            raise ValueError('Trust fields must be finite unit-interval evidence')
    weights=row['point_weights']
    if (weights.shape!=(len(row['points']),) or not torch.isfinite(weights).all()
            or (weights<SETTINGS['point_weight_floor']).any() or (weights>1).any()):
        raise ValueError('Invalid weak point reliability')
    if (row['supervision_trust'][row['mask']>0]<SETTINGS['point_weight_floor']).any():
        raise ValueError('Known weak support cannot be erased')


def loss(pred, row, arm):
    if arm not in ARMS:
        raise ValueError('Unknown trust arm')
    checked(row,pred)
    baseline, parts=sidefree_loss(pred,row,True)
    outside=1-row['mask'].amax(0,keepdim=True).expand_as(pred)
    delta=(pred-row['teacher_grouped']).square()
    anchor=(delta*outside).sum()/outside.sum().clamp_min(1)
    mass=(row['anchor_trust']*outside).sum()/outside.sum().clamp_min(1)
    if arm=='control':
        effective_anchor=anchor;total=baseline
    else:
        keep=mass if arm=='uniform_release' else row['anchor_trust']
        effective_anchor=(delta*outside*keep).sum()/outside.sum().clamp_min(1)
        total=baseline+.1*(effective_anchor-anchor)
    weighted_region=pred.sum()*0; weighted_rank=pred.sum()*0
    if arm=='selective_label':
        mask=row['mask']*row['supervision_trust']
        weighted_region=((pred-row['targets']).square()*mask).sum()/mask.sum()
        original_region=((pred-row['targets']).square()*row['mask']).sum()/row['mask'].sum()
        terms=[]; weights=[]; unweighted=[]
        for point,weight in zip(row['points'],row['point_weights']):
            if not point['ranking_eligible']:continue
            o,k=point['owner'],point['kind'];xy=point['heatmap_xy']
            term=torch.relu(.1-sample_value(pred,o,k,xy)+sample_value(pred,1-o,k,xy))
            terms.append(term*weight);weights.append(weight);unweighted.append(term)
        if terms:
            weighted_rank=torch.stack(terms).sum()/torch.stack(weights).sum()
            total=total+.1*(weighted_rank-torch.stack(unweighted).mean())
        total=total+weighted_region-original_region
    return total,dict(**parts, effective_teacher_anchor=float(effective_anchor.detach()),
        retained_anchor_mass=float(mass.detach()), weighted_partial_region=float(weighted_region.detach()),
        weighted_ownership_margin=float(weighted_rank.detach()))
