"""Small human-supervised heads on fixed conditional RGB features, not risk."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ARMS=('local','upper_route')
DIMS={'local':48,'upper_route':144}
SETTINGS=dict(seeds=[10031,10032,10033],steps=100,checkpoint_every=20,lr=.01,
    weight_decay=.01,grad_clip=1.,minimum_train_points=2,path_samples=9,
    patch_offsets=[-1,0,1],normalization='training fold only',
    main_prediction='mean of three fixed-seed logits, no best-seed selection',
    joint_classes=['knee','ankle'],nonjoint_class=False,shared_rgb_crop=True,
    fixed_feature_extractor=True,frozen_batchnorm=True,independent_test=False,
    production_alerts=0,anatomical_side='unknown',candidate_kind_changed=False)


def group_folds(records):
    groups=sorted({r['source_group'] for r in records})
    if len(groups)<2:raise ValueError('At least two source groups required')
    result=[]
    for held in groups:
        train=[r['key'] for r in records if r['source_group']!=held]
        test=[r['key'] for r in records if r['source_group']==held]
        if not train or not test or set(train)&set(test):raise ValueError('Invalid source split')
        train_hash={r['source_sha256'] for r in records if r['key'] in train}
        test_hash={r['source_sha256'] for r in records if r['key'] in test}
        if train_hash&test_hash:raise ValueError('Same original media in both splits')
        result.append(dict(held_out_source=held,train_frames=train,test_frames=test))
    return result


def sample(features,slot,xy):
    xy=torch.as_tensor(xy,dtype=features.dtype)
    if xy.shape!=(2,) or not torch.isfinite(xy).all() or not (1<=xy[0]<=70 and 1<=xy[1]<=94):return None
    offsets=features.new_tensor(SETTINGS['patch_offsets']);yy,xx=torch.meshgrid(offsets,offsets,indexing='ij')
    grid=torch.stack(((xy[0]+xx)/71*2-1,(xy[1]+yy)/95*2-1),-1)[None]
    return F.grid_sample(features[slot:slot+1],grid,align_corners=True,mode='bilinear').mean((0,2,3))


def evidence(features,affines,shoulders,point,arm):
    if arm not in ARMS or features.shape!=(2,48,96,72):raise ValueError('Conditional feature contract')
    point=np.asarray(point,float);affines=np.asarray(affines,float)
    if point.shape!=(2,) or affines.shape!=(2,2,3) or not np.isfinite(point).all() or not np.isfinite(affines).all():
        raise ValueError('Finite query and model affine required')
    values=[]
    for slot in (0,1):
        here=affines[slot]@np.r_[point,1.]/4;local=sample(features,slot,here)
        if local is None:return None
        if arm=='local':value=local
        else:
            if shoulders[slot] is None:return None
            upper=affines[slot]@np.r_[shoulders[slot],1.]/4;anchor=sample(features,slot,upper)
            if anchor is None:return None
            path=[sample(features,slot,xy) for xy in np.linspace(upper,here,SETTINGS['path_samples'])]
            if any(x is None for x in path):return None
            value=torch.cat((local,anchor,torch.stack(path).mean(0)))
        values.append(value)
    out=torch.stack(values)
    if not torch.isfinite(out).all():raise ValueError('Nonfinite query feature')
    return out


def fit_normalization(x):
    if x.ndim!=3 or x.shape[1]!=2 or not len(x) or not torch.isfinite(x).all():raise ValueError('Finite training-only feature rows')
    return x.mean((0,1)),x.flatten(0,1).std(0,unbiased=False).clamp_min(1e-4)


class OwnerKindHead(nn.Module):
    def __init__(self,dim):
        super().__init__();self.owner=nn.Linear(dim,1,bias=False);self.kind=nn.Linear(dim,2)
    def forward(self,x,mean,scale):
        z=(x-mean)/scale
        return self.owner(z).squeeze(-1)[:,1]-self.owner(z).squeeze(-1)[:,0],self.kind(z.mean(1))


def loss(model,x,y_owner,y_kind,normalization):
    owner,kind=model(x,*normalization)
    counts=torch.bincount(y_kind,minlength=2).float();weights=(1/counts.clamp_min(1))
    own=F.binary_cross_entropy_with_logits(owner,y_owner.float())
    joint=F.cross_entropy(kind,y_kind,weight=weights)
    return (own+joint)*.5,dict(owner=float(own.detach()),kind=float(joint.detach()))


def training_indices(metadata,fold):
    train=[i for i,m in enumerate(metadata) if m['frame'] in fold['train_frames']]
    test=[i for i,m in enumerate(metadata) if m['frame'] in fold['test_frames']]
    if set(train)&set(test):raise ValueError('Training/evaluation overlap')
    if len(train)<SETTINGS['minimum_train_points']:raise ValueError('Insufficient supported training points')
    if any(metadata[i]['source_group']==fold['held_out_source'] for i in train):raise ValueError('Held-out group in optimizer')
    return train,test
