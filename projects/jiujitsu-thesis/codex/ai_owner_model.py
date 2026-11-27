"""Side-free knee/ankle evidence maps with a small upper-conditioned residual."""
import copy
import torch
from torch import nn
from torch.nn import functional as F

SETTINGS=dict(seed=10031,steps=120,adapter_lr=1e-4,checkpoint_every=20,
              anchor_weight=.1,ownership_weight=.1,ownership_margin=.1,
              minimum_rival_separation_heatmap_px=6.,grad_clip=1.,
              input_conditions='publisher upper 0..10 only, existing frozen cache',
              output='unordered knee and ankle evidence, not COCO17 anatomical pose',
              independent_accuracy=None,automatic_deployment=False)
KINDS={'knee':0,'ankle':1}


def grouped(heatmaps):
    if heatmaps.shape!=(2,17,96,72) or not torch.isfinite(heatmaps).all():
        raise ValueError('Finite paired COCO17 heatmaps required')
    return torch.stack((heatmaps[:,13:15].amax(1),heatmaps[:,15:17].amax(1)),1)


class OwnerHead(nn.Module):
    def __init__(self,base):
        super().__init__()
        if (base.in_channels,base.out_channels,base.kernel_size)!=(48,17,(1,1)):
            raise ValueError('Expected original preNet final layer')
        self.base=copy.deepcopy(base)
        for p in self.base.parameters():p.requires_grad_(False)
        self.adapter=nn.Sequential(nn.Conv2d(48,32,3,padding=1),nn.ReLU(),nn.Conv2d(32,2,1))
        nn.init.zeros_(self.adapter[-1].weight);nn.init.zeros_(self.adapter[-1].bias)

    def forward(self,features):
        if features.shape!=(2,48,96,72):
            raise ValueError('Paired upper-conditioned features required')
        return grouped(self.base(features))+self.adapter(features)


def sample_value(maps,owner,kind,xy):
    if xy.shape!=(2,) or not torch.isfinite(xy).all() or not (0<=xy[0]<=71 and 0<=xy[1]<=95):
        raise ValueError('Point outside heatmap')
    grid=torch.stack((xy[0]/71*2-1,xy[1]/95*2-1)).reshape(1,1,1,2)
    return F.grid_sample(maps[owner,kind].reshape(1,1,96,72),grid,
                         mode='bilinear',padding_mode='zeros',align_corners=True).reshape(())


def sidefree_loss(pred,entry,ownership):
    targets,mask,teacher=entry['targets'],entry['mask'],entry['teacher_grouped']
    if pred.shape!=(2,2,96,72) or targets.shape!=pred.shape or mask.shape!=pred.shape or teacher.shape!=pred.shape:
        raise ValueError('Side-free paired map contract mismatch')
    if not all(torch.isfinite(x).all() for x in (pred,targets,mask,teacher)) or not torch.isin(mask,mask.new_tensor([0.,1.])).all():
        raise ValueError('Nonfinite or nonbinary partial targets')
    if not mask.any():raise ValueError('Empty partial annotation cannot optimize')
    # Unannotated regions are teacher-preserved, never interpreted as absent joints.
    supervised=((pred-targets).square()*mask).sum()/mask.sum()
    outside=1-mask.amax(0,keepdim=True).expand_as(mask)
    anchor=((pred-teacher).square()*outside).sum()/outside.sum().clamp_min(1)
    terms=[]
    for point in entry['points']:
        if not point['ranking_eligible']:continue
        o,k=int(point['owner']),int(point['kind'])
        xy=point['heatmap_xy']
        own=sample_value(pred,o,k,xy)
        rival=sample_value(pred,1-o,k,xy)
        terms.append(torch.relu(SETTINGS['ownership_margin']-own+rival))
    ranking=torch.stack(terms).mean() if terms else pred.sum()*0
    loss=supervised+SETTINGS['anchor_weight']*anchor+(SETTINGS['ownership_weight']*ranking if ownership else 0)
    return loss,dict(partial_region_mse=float(supervised.detach()),teacher_anchor=float(anchor.detach()),
                     weak_ownership_margin=float(ranking.detach()),ranking_points=len(terms))


def candidate_peaks(maps,centers,scales,transforms):
    """At most two side-unknown local maxima per kind; not a calibrated detection."""
    if maps.shape!=(2,2,96,72) or not torch.isfinite(maps).all():
        raise ValueError('Invalid unordered evidence maps')
    peaks=[]
    local=maps==F.max_pool2d(maps,kernel_size=13,stride=1,padding=6)
    for owner in range(2):
        for kind in range(2):
            scores=maps[owner,kind].detach().cpu()
            candidates=local[owner,kind].detach().cpu().nonzero().tolist()
            candidates=sorted(candidates,key=lambda yx:(-float(scores[yx[0],yx[1]]),yx[0],yx[1]))
            kept=[]
            for y,x in candidates:
                if float(scores[y,x])<=0:continue
                if any((x-a)**2+(y-b)**2<36 for a,b in kept):continue
                kept.append((x,y))
                if len(kept)==2:break
            if kept:
                import numpy as np
                xy=transforms.transform_preds(np.asarray(kept,dtype=float),centers[owner],scales[owner],[72,96])
                for (x,y),coord in zip(kept,xy):
                    peaks.append(dict(owner=owner,kind='knee' if kind==0 else 'ankle',
                        xy=coord.tolist(),score=float(scores[y,x]),side='unknown',
                        score_is_probability=False,identity_verified=False,measurement_eligible=False))
    return peaks
