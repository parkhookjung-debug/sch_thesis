"""Quarantined publisher weak BJJ data; no human GT or test-image optimization."""
import ast
import copy
from pathlib import Path

import cv2
import numpy as np
from recovery_probe import read, digest
from publisher_weak_data import weak_targets23, flip_sample, checked_path


def select_pairs(root):
    from expanded_weak_train import select_rows
    packet=root/'data/external/vicos_bjj_v1/expansion_v1'
    review=root/'config/weak_expansion_review_v2.json'
    rows=select_rows(packet,read(review))
    grouped={k:sorted([r for r in rows if r['image_id']==k],key=lambda r:r['sample_id'])
             for k in sorted(set(r['image_id'] for r in rows))}
    if len(grouped)!=16 or any(len(p)!=2 for p in grouped.values()):
        raise ValueError('Expected prior screened sixteen two-athlete weak images')
    result=[]
    for k,pair in grouped.items():
        if any(r['identity_verified'] or r['training_eligible'] for r in pair):
            raise ValueError('Weak rows falsely promoted')
        p=checked_path(packet,pair[0]['image_file'])
        if any(digest(p)!=r['image_sha256'] for r in pair):
            raise ValueError('Changed publisher pair image')
        result.append(dict(image_id=k,rows=copy.deepcopy(pair),source_image=str(p),image_sha256=digest(p),
            split='weak_train_only',independent_ground_truth=False))
    return result,dict(packet_sha256=digest(packet/'progress.json'),review_sha256=digest(review),
        scope_sha256=digest(root/'config/weak_training_scope_v1.json'))


def training_pixels(pair,flip):
    rows=copy.deepcopy(pair['rows'])
    path=Path(pair['source_image'])
    if digest(path)!=pair['image_sha256']:
        raise ValueError('Training image changed')
    bgr=cv2.imdecode(np.fromfile(str(path),np.uint8),cv2.IMREAD_COLOR)
    if bgr is None or bgr.shape!=(rows[0]['height'],rows[0]['width'],3):
        raise ValueError('Wrong training image dimensions')
    if flip:
        variants=[flip_sample(r,bgr) for r in rows]
        rows,bgr=[v[0] for v in variants],variants[0][1]
    h,w=bgr.shape[:2]
    resized,factor,offset=letterbox(bgr)
    xy,valid=[],[]
    for r in rows:
        points,weights,_=weak_targets23(r,.7)
        xy.append((points[0,:17]+.5)*factor-.5+offset)
        valid.append(weights[0,:17].astype(bool))
    xy,valid=np.asarray(xy),np.asarray(valid)
    condition=valid.copy()
    condition[:,11:]=False
    if (condition.sum(1)<2).any():
        raise ValueError('Insufficient current upper weak anchors')
    boxes=(np.asarray([r['bbox_xyxy'] for r in rows]).reshape(2,2,2)+.5)*factor-.5+offset
    union=np.r_[boxes[:,0].min(0),boxes[:,1].max(0)]
    boxes=np.stack([union,union])
    rgb=cv2.cvtColor(resized,cv2.COLOR_BGR2RGB)
    return rgb,boxes,xy,valid,condition


def letterbox(bgr):
    if bgr.ndim!=3 or bgr.shape[2]!=3 or bgr.dtype!=np.uint8 or min(bgr.shape[:2])<1:
        raise ValueError('Valid uint8 RGB-sized input required')
    h,w=bgr.shape[:2]
    scale=min(640/w,360/h)
    nw,nh=max(1,round(w*scale)),max(1,round(h*scale))
    offset=np.array([(640-nw)//2,(360-nh)//2])
    output=np.zeros((360,640,3),np.uint8)
    output[offset[1]:offset[1]+nh,offset[0]:offset[0]+nw]=cv2.resize(bgr,(nw,nh),interpolation=cv2.INTER_LINEAR)
    return output,np.array([nw/w,nh/h]),offset


def target_generator(vendor,api):
    source=vendor/'lib/dataset/JointsDataset.py'
    tree=ast.parse(source.read_text(encoding='utf-8'))
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='JointsDataset')
    func=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='generate_target')
    namespace={'np':np}
    exec(compile(ast.Module(body=[func],type_ignores=[]),str(source),'exec'),namespace)
    helper=api[1]
    helper.num_joints=17
    helper.target_type='gaussian'
    helper.heatmap_size=np.array([72,96])
    helper.sigma=int(api[0].MODEL.SIGMA)
    helper.use_different_joints_weight=False
    return lambda points,weights:namespace['generate_target'](helper,points,weights)


def crop_targets(xy,valid,inputs,api,generate):
    maps,weights=[],[]
    for r in range(2):
        transform=api[2].get_affine_transform(inputs[1][r],inputs[2][r],0,[288,384])
        points=np.zeros((17,3),np.float32)
        vis=np.zeros((17,3),np.float32)
        for j in np.flatnonzero(valid[r]):
            points[j,:2]=api[2].affine_transform(xy[r,j],transform)
            vis[j]=1
        hm,weight=generate(points,vis)
        maps.append(hm);weights.append(weight[:,0])
    return np.asarray(maps),np.asarray(weights)
