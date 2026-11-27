"""Local weak nonjoint loss on uncalibrated side-free evidence maps."""
import torch
from ai_owner_model import sidefree_loss, sample_value

ARMS=('control','release_only','nonjoint')
SETTINGS=dict(steps=80,checkpoint_every=20,negative_cap=.05,negative_weight=1.,
    contrast_margin=.1,contrast_weight=.1,minimum_mask_radius_heatmap_px=1.,
    independent_accuracy=None,automatic_deployment=False)


def safe_mask(proposals,positive_mask):
    if proposals.ndim!=5 or proposals.shape[1:]!=(2,2,96,72) or positive_mask.shape!=(2,2,96,72):
        raise ValueError('Invalid local negative proposal shapes')
    if not torch.isfinite(proposals).all() or not torch.isin(proposals,proposals.new_tensor([0.,1.])).all():
        raise ValueError('Invalid negative binary masks')
    if not torch.isfinite(positive_mask).all() or not torch.isin(positive_mask,positive_mask.new_tensor([0.,1.])).all():
        raise ValueError('Invalid positive binary masks')
    protect=positive_mask.amax((0,1),keepdim=True)
    kept=[];rejected=[]
    for i,p in enumerate(proposals):
        if not p.any() or (p*protect).any():rejected.append(i)
        else:kept.append(i)
    mask=proposals[kept].amax(0) if kept else torch.zeros_like(positive_mask)
    return mask,kept,rejected


def loss(pred,row,arm):
    if arm not in ARMS:raise ValueError('Unknown nonjoint arm')
    base,parts=sidefree_loss(pred,row,True)
    neg=row['negative_mask']
    if neg.shape!=pred.shape or not torch.isfinite(neg).all() or not torch.isin(neg,neg.new_tensor([0.,1.])).all():
        raise ValueError('Invalid negative mask')
    protect=row['mask'].amax((0,1),keepdim=True)
    if (neg*protect).any():raise ValueError('Negative label intersects a known joint support')
    if not neg.any():raise ValueError('No valid explicit nonjoint pixels')
    old_outside=1-row['mask'].amax(0,keepdim=True).expand_as(pred)
    difference=(pred-row['teacher_grouped']).square()
    old_anchor=(difference*old_outside).sum()/old_outside.sum().clamp_min(1)
    new_outside=old_outside*(1-neg.amax((0,1),keepdim=True))
    new_anchor=(difference*new_outside).sum()/new_outside.sum().clamp_min(1)
    negative=(torch.relu(pred-SETTINGS['negative_cap']).square()*neg).sum()/neg.sum()
    comparisons=[]
    for p in row['points']:
        o,k=p['owner'],p['kind']
        hard=pred[o,k].masked_fill(neg[o,k]==0,float('-inf')).amax()
        if torch.isfinite(hard):
            comparisons.append(torch.relu(SETTINGS['contrast_margin']+hard-sample_value(pred,o,k,p['heatmap_xy'])))
    contrast=torch.stack(comparisons).mean() if comparisons else pred.sum()*0
    if arm=='control':total=base
    else:
        total=base-.1*old_anchor+.1*new_anchor
        if arm=='nonjoint':total=total+SETTINGS['negative_weight']*negative+SETTINGS['contrast_weight']*contrast
    return total,dict(**parts,negative_excess_mse=float(negative.detach()),
        local_nonjoint_mean_score=float((pred*neg).sum().detach()/neg.sum()),
        positive_vs_nonjoint_margin=float(contrast.detach()),
        effective_teacher_anchor=float((old_anchor if arm=='control' else new_anchor).detach()))
