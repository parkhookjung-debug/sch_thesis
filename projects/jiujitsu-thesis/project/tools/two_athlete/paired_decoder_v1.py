"""Aligned two-condition residual decoder with an appearance-independent control."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ai_owner_model import grouped

ARMS=('independent','paired')
SETTINGS=dict(seed=10031,steps=80,learning_rate=1e-4,weight_decay=0.,grad_clip=1.,
    checkpoints=[20,40,80],trainable_parameters=28034,
    inputs='own48 + masked own48/control or aligned peer48/paired + crop coverage1',
    initialization='previous adapter own block copied; added 49 input channels zero',
    backbone='frozen upper_robust_v1/fusion_robust with no backbone backward',
    initial_legacy_map_max_tolerance=1e-6,independent_accuracy=None,
    exclusive_spatial_assignment=False,automatic_deployment=False)


def image_geometry(centers,scales,transforms,flipped=False):
    centers=np.asarray(centers,float);scales=np.asarray(scales,float)
    if centers.shape!=(2,2) or scales.shape!=(2,2) or not np.isfinite(centers).all() or not np.isfinite(scales).all() or (scales<=0).any():
        raise ValueError('Finite positive paired crop geometry required')
    stride=np.diag([4.,4.,1.]);reflection=np.array([[-1.,0.,287.],[0.,1.,0.],[0.,0.,1.]])
    out=[]
    for center,scale in zip(centers,scales):
        affine=np.eye(3);affine[:2]=transforms.get_affine_transform(center,scale,0,[288,384])
        out.append(np.linalg.inv(affine)@(reflection if flipped else np.eye(3))@stride)
    return np.stack(out)


def alignment(geometry):
    geometry=np.asarray(geometry,float)
    if geometry.shape!=(2,3,3) or not np.isfinite(geometry).all() or not np.allclose(geometry[:,2],[[0,0,1],[0,0,1]],atol=1e-12,rtol=0):
        raise ValueError('Finite paired affine heatmap-to-image geometry required')
    if any(abs(np.linalg.det(g))<1e-12 for g in geometry):raise ValueError('Singular geometry')
    same=np.array_equal(geometry[0],geometry[1])
    y,x=np.mgrid[:96,:72];points=np.stack((x,y,np.ones_like(x)),0).reshape(3,-1)
    grids=[];masks=[]
    for owner in range(2):
        q=(np.linalg.inv(geometry[1-owner])@geometry[owner]@points).reshape(3,96,72)
        valid=(q[0]>=0)&(q[0]<=71)&(q[1]>=0)&(q[1]<=95)
        grids.append(np.stack((q[0]/71*2-1,q[1]/95*2-1),-1))
        masks.append(valid[None].astype(np.float32))
    return same,torch.tensor(np.stack(grids),dtype=torch.float32),torch.tensor(np.stack(masks),dtype=torch.float32)


def align_peers(features,geometry):
    if features.shape!=(2,48,96,72) or not torch.isfinite(features).all():
        raise ValueError('Finite paired high-resolution features required')
    same,grid,mask=alignment(geometry)
    if same:return features.flip(0),features.new_ones(2,1,96,72)
    grid=grid.to(features.device);mask=mask.to(features.device)
    peer=F.grid_sample(features.flip(0),grid,mode='bilinear',padding_mode='zeros',align_corners=True)
    return peer*mask,mask


class PairDecoder(nn.Module):
    def __init__(self,arm,previous_adapter=None):
        super().__init__()
        if arm not in ARMS:raise ValueError('Unknown decoder arm')
        self.arm=arm
        self.adapter=nn.Sequential(nn.Conv2d(97,32,3,padding=1),nn.ReLU(),nn.Conv2d(32,2,1))
        with torch.no_grad():
            self.adapter[0].weight.zero_()
            if previous_adapter is None:
                self.adapter[0].bias.zero_();self.adapter[2].weight.zero_();self.adapter[2].bias.zero_()
            else:
                if previous_adapter['0.weight'].shape!=(32,48,3,3):raise ValueError('Expected previous 48-channel adapter')
                self.adapter[0].weight[:,:48].copy_(previous_adapter['0.weight'])
                self.adapter[0].bias.copy_(previous_adapter['0.bias'])
                self.adapter[2].weight.copy_(previous_adapter['2.weight'])
                self.adapter[2].bias.copy_(previous_adapter['2.bias'])

    def forward(self,own,peer,coverage,base):
        if own.shape!=(2,48,96,72) or peer.shape!=own.shape or coverage.shape!=(2,1,96,72) or base.shape!=(2,2,96,72):
            raise ValueError('Paired decoder input shape mismatch')
        if not all(torch.isfinite(t).all() for t in (own,peer,coverage,base)) or not torch.isin(coverage,coverage.new_tensor([0.,1.])).all():
            raise ValueError('Finite evidence and binary crop coverage required')
        other=(own if self.arm=='independent' else peer)*coverage
        return base+self.adapter(torch.cat((own,other,coverage),1))


class RuntimeHead(nn.Module):
    def __init__(self,base,decoder,geometry):
        super().__init__();self.base=base;self.decoder=decoder;self.geometry=np.asarray(geometry,float).copy()
        alignment(self.geometry)

    def forward(self,features):
        peer,coverage=align_peers(features,self.geometry)
        return self.decoder(features,peer,coverage,grouped(self.base(features)))
