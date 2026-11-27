"""Small trainable residual head and weak ownership loss, not clinical prediction."""
import copy
import torch
from torch import nn

SETTINGS=dict(seed=10031,steps=120,head_lr=1e-5,adapter_lr=1e-4,ownership_weight=.05,
    ownership_margin=.05,minimum_rival_separation_heatmap_px=6,anchor_weight=.1,
    lower_loss_weight=2.,grad_clip=1.,checkpoint_every=20,weak_threshold=.7,
    frozen_feature_extractor=True,frozen_batchnorm=True,input_conditions='upper joints 0..10 only',
    train_crop='shared union of publisher athlete boxes',test_crop='fixed current detector boxes',
    training_resize='aspect-preserving rounded resize + centered zero RGB letterbox with pixel-center coordinate mapping',
    independent_accuracy=None,automatic_deployment=False)


class DomainHead(nn.Module):
    def __init__(self,base):
        super().__init__()
        if base.in_channels!=48 or base.out_channels!=17 or base.kernel_size!=(1,1):
            raise ValueError('Expected released preNet final 48-to-17 1x1 convolution')
        self.base=copy.deepcopy(base)
        self.adapter=nn.Sequential(nn.Conv2d(48,32,3,padding=1),nn.ReLU(),nn.Conv2d(32,17,1))
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)
        for p in self.parameters():
            p.requires_grad_(True)

    def forward(self,x):
        return self.base(x)+self.adapter(x)


def weak_loss(pred,entry,ownership):
    target,weights,teacher=entry['targets'],entry['weights'],entry['teacher']
    if pred.shape!=(2,17,96,72) or target.shape!=pred.shape or teacher.shape!=pred.shape or weights.shape!=(2,17):
        raise ValueError('Paired COCO17 heatmaps required')
    if not all(torch.isfinite(x).all() for x in (pred,target,teacher,weights)) or not torch.isin(weights,weights.new_tensor([0,1])).all():
        raise ValueError('Invalid weak supervision tensors')
    if not weights.any():
        raise ValueError('Cannot optimize an empty weak target')
    scaled=weights.clone()
    scaled[:,11:]*=SETTINGS['lower_loss_weight']
    supervised=(((pred-target)**2).mean((2,3))*scaled).sum()/scaled.sum()
    preserve=1-weights
    preserve[:,:11]=1
    anchor=(((pred-teacher)**2).mean((2,3))*preserve).sum()/preserve.sum().clamp_min(1)
    # Rival coordinates are used only for distinct, retained complete weak leg chains.
    indices=target.flatten(2).argmax(2)
    terms=[]
    for chain in ((11,13,15),(12,14,16)):
        if not weights[:,list(chain)].all():
            continue
        for j in chain[1:]:
            a,b=indices[0,j],indices[1,j]
            sep=torch.sqrt(((a%72-b%72)**2+(a//72-b//72)**2).float())
            if sep<SETTINGS['minimum_rival_separation_heatmap_px']:
                continue
            for r in (0,1):
                own=indices[r,j];rival=indices[1-r,j]
                values=pred[r,j].flatten()
                terms.append(torch.relu(SETTINGS['ownership_margin']-values[own]+values[rival]))
    ranking=torch.stack(terms).mean() if terms else pred.sum()*0
    total=supervised+SETTINGS['anchor_weight']*anchor+(SETTINGS['ownership_weight']*ranking if ownership else 0)
    return total,dict(supervised=float(supervised.detach()),anchor=float(anchor.detach()),
        weak_ownership_margin_loss=float(ranking.detach()),weak_ownership_terms=len(terms))


def decode_pair(heatmaps,flipped,api,centers,scales):
    from buctd_core import FLIP_PAIRS
    import numpy as np
    transformed=api[2].flip_back(flipped.copy(),FLIP_PAIRS).copy()
    transformed[:,:,:,1:]=transformed.copy()[:,:,:,0:-1]
    mean=(heatmaps+transformed)*.5
    if mean.shape!=(2,17,96,72) or not np.isfinite(mean).all():
        raise ValueError('Invalid decoded adapted heatmaps')
    return api[3](api[0],mean,centers,scales)
