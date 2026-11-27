"""Current torso-axis upright crop ablation around the official CTD models."""
import argparse
import hashlib
import importlib.metadata
import os
from pathlib import Path

import cv2
import numpy as np
from recovery_probe import read, digest
from two_only_refine import image
from buctd_core import WEIGHTS, verify_weight, vendor_api, condition_points, infer
from buctd_experiment import source_contract, checkpoint, save, picture, diagnosis

SETTINGS=dict(axis_joints=[5,6,11,12], rtmo_score=.3, minimum_torso_span_px=20,
    padding=1.25, angles='current shoulder midpoint minus hip midpoint; fallback zero',
    crop='rotated detector-box extent expanded to model aspect ratio',
    arms=['rtmo_all_upright','rtmo_upper_upright'], future_frames=False,
    upper_only_still_uses_hips_for_rotation=True, independent_accuracy=None)


def torso_rotation(person):
    xy=np.asarray(person['xy'],float)
    scores=np.asarray(person['scores'],float)
    if xy.shape!=(17,2) or scores.shape!=(17,) or not np.isfinite(xy).all() or not np.isfinite(scores).all():
        raise ValueError('Invalid current torso observation')
    p=xy[[5,6,11,12]]
    if (scores[[5,6,11,12]]<.3).any() or (p<0).any() or (p[:,0]>=640).any() or (p[:,1]>=360).any():
        return 0.,'insufficient_current_torso'
    vec=(p[0]+p[1]-p[2]-p[3])/2
    if np.linalg.norm(vec)<20:
        return 0.,'short_or_ambiguous_torso'
    angle=(np.degrees(np.arctan2(vec[1],vec[0]))+90+180)%360-180
    return float(angle),'unverified_current_torso_axis'


def rotated_extent(box,angle):
    b=np.asarray(box,float)
    if b.shape!=(4,) or not np.isfinite(b).all() or not np.isfinite(angle) or (b[2:]<=b[:2]).any():
        raise ValueError('Invalid rotation geometry')
    center=(b[:2]+b[2:])/2
    w,h=b[2:]-b[:2]
    c,s=np.abs(np.cos(np.radians(angle))),np.abs(np.sin(np.radians(angle)))
    width,height=c*w+s*h,s*w+c*h
    return center,np.array([width,height])


def prepare_upright(rgb,boxes,xy,valid,angles,api):
    if rgb.shape!=(360,640,3) or xy.shape!=(2,17,2) or valid.shape!=(2,17) or len(angles)!=2:
        raise ValueError('Invalid upright input')
    cfg,helper,transforms,official_decoder,module=api
    tensors,centers,scales,kpts_all,vis_all,crops=[],[],[],[],[],[]
    for r,b in enumerate(boxes):
        center,extent=rotated_extent(b,angles[r])
        _,scale=helper._xywh2cs(*(center-extent/2),*extent)
        center=center.astype(np.float32)
        trans=transforms.get_affine_transform(center,scale,angles[r],[288,384])
        crop=cv2.warpAffine(rgb,trans,(288,384),flags=cv2.INTER_LINEAR)
        kpts=np.zeros((17,3),np.float32)
        vis=np.zeros((17,3),np.float32)
        for j in np.flatnonzero(valid[r]):
            kpts[j,:2]=transforms.affine_transform(xy[r,j],trans)
            kpts[j,2],vis[j]=1.,1.
        hm=helper.get_condition_image_colored(kpts,(384,288,3),helper.kpt_colors,crop)
        norm=(crop.astype(np.float32)/255-[.485,.456,.406])/[.229,.224,.225]
        tensors.append(np.concatenate([norm.transpose(2,0,1),hm.transpose(2,0,1)]).astype(np.float32))
        centers.append(center);scales.append(scale);kpts_all.append(kpts);vis_all.append(vis);crops.append(crop)
    def decode_rotated(cfg,heatmaps,centers,scales):
        pseudo,scores=official_decoder(cfg,heatmaps,centers,scales)
        xy=pseudo.copy()
        for r in range(2):
            to_crop=transforms.get_affine_transform(centers[r],scales[r],0,[288,384])
            to_original=transforms.get_affine_transform(centers[r],scales[r],angles[r],[288,384],inv=1)
            for j in range(17):
                xy[r,j]=transforms.affine_transform(transforms.affine_transform(pseudo[r,j],to_crop),to_original)
        return xy,scores
    adjusted=(cfg,helper,transforms,decode_rotated,module)
    inputs=(np.stack(tensors),np.asarray(centers),np.asarray(scales),np.asarray(kpts_all),np.asarray(vis_all),np.stack(crops))
    if inputs[0].shape!=(2,6,384,288) or not np.isfinite(inputs[0]).all():
        raise ValueError('Invalid upright tensor')
    return inputs,adjusted


def run(args):
    packet,source=source_contract(args)
    if read(args.base_compare/'source_contract.json')!=source:
        raise ValueError('Changed unrotated comparison source')
    path=args.models/WEIGHTS[args.architecture][0]
    provenance=dict(source=source,model_sha256=verify_weight(path,args.architecture),
        architecture=args.architecture,settings=SETTINGS,
        code={n:digest(Path(__file__).with_name(n)) for n in ('buctd_orientation.py','buctd_core.py','buctd_experiment.py')},
        packages={n:importlib.metadata.version(n) for n in ('torch','torchvision','numpy','opencv-python','matplotlib')},
        runtime_python={str(p.relative_to(args.runtime)):digest(p) for p in sorted(args.runtime.rglob('*.py'))},
        precision='float32, TF32 off; cuDNN deterministic')
    folder=args.output/args.architecture
    cp=checkpoint(folder,provenance)
    if cp['status']=='complete':
        print('Verified complete upright run; zero model loads/forwards',flush=True)
        return
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    import torch
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    api=vendor_api(args.vendor,args.runtime,args.architecture)
    model=api[4].get_pose_net(api[0],is_train=False)
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
    model=model.cuda().eval()
    calls=[0]
    def count_forward(m,i,o):
        calls[0]+=1
    hook=model.register_forward_hook(count_forward)
    for i in range(len(cp['completed']),min(args.limit or 42,42)):
        task=packet['tasks'][i]
        row=dict(index=i,clip=task['clip'],frame=task['frame'],image_sha256=task['image_sha256'],
            boxes=[s['detector_box'] for s in task['slots']],track_ids=[s['track_id'] for s in task['slots']],
            conditions={},identity_verified=False,measurement_eligible=False,independent_accuracy=None,risk_warning=None)
        files=[]
        if not task['slots']:
            row['status']='no_current_pair_withheld'
        else:
            start_calls=calls[0]
            pmpose=read(args.source/'baseline'/f'frame_{i:03d}.json')['conditions']['no_mask']
            rgb=cv2.cvtColor(image(task),cv2.COLOR_BGR2RGB)
            axes=[torso_rotation(s['current_rtmo']) for s in task['slots']]
            angles=[a for a,_ in axes]
            row['rotations']=axes
            for arm in ('rtmo_all','rtmo_upper'):
                xy,valid=condition_points(task,arm,pmpose)
                inp,adjusted=prepare_upright(rgb,np.asarray(row['boxes']),xy,valid,angles,api)
                before=calls[0]
                pred=infer(model,inp,adjusted)
                if calls[0]-before!=2:
                    raise ValueError('Upright actual forward budget differs')
                pred.update(condition_xy=xy.tolist(),condition_valid=valid.tolist(),
                    crop_centers=inp[1].tolist(),crop_scales=inp[2].tolist(),
                    condition_tensor_sha256=[hashlib.sha256(x[3:].tobytes()).hexdigest() for x in inp[0]],
                    rgb_tensor_sha256=[hashlib.sha256(x[:3].tobytes()).hexdigest() for x in inp[0]])
                pred['diagnostics']=diagnosis(pred,task)
                row['conditions'][arm+'_upright']=pred
            row['actual_model_forwards']=calls[0]-start_calls
            if i%21 in (2,10,18):
                n=f'compare_{i:03d}.jpg'
                picture(rgb,row,pmpose,args.architecture+'_upright').save(folder/n,quality=95)
                files.append(n)
        save(folder,cp,i,row,files)
        print(f"{args.architecture} upright {i+1}/42 {task['clip']} f{task['frame']}",flush=True)
    hook.remove()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--architecture',choices=list(WEIGHTS),required=True)
    p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--source',type=Path,default=Path('D:/Assign/JIUJITSU/data/derived/two_athlete/two_only_refine_v1'))
    p.add_argument('--vendor',type=Path,default=Path('output/vendor_buctd_v1'))
    p.add_argument('--runtime',type=Path,default=Path('output/runtime_buctd_v1'))
    p.add_argument('--models',type=Path,default=Path('output/models_buctd_v1'))
    p.add_argument('--base-compare',type=Path,default=Path('output/buctd_compare_v2'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--limit',type=int)
    args=p.parse_args()
    if args.limit is not None and not 1<=args.limit<=42:
        p.error('limit must be 1..42')
    folder=args.output/args.architecture
    folder.mkdir(parents=True,exist_ok=True)
    lock=folder/'.running.lock'
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    try:
        os.close(fd)
        run(args)
    finally:
        lock.unlink()
