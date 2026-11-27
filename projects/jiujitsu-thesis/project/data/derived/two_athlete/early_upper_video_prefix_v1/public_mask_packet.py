"""Frozen weak-pose prompts -> auxiliary masks, never segmentation ground truth."""
import argparse
import importlib.metadata
import os
from pathlib import Path
import shutil
import site
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw
from recovery_probe import atomic_json, digest, read

CODE=('public_mask_packet.py','pose_mask_refine.py','pmpose_probe.py','cross_video_pose_probe.py',
      'cross_video_mask_probe.py','maskpose_probe.py','topdown_pose_probe.py','recovery_probe.py')


def select_prompt(row,policy='upper'):
    if policy not in ('upper','distributed'):
        raise ValueError('Unknown prompt policy')
    allowed=[j for j in row['keep_indices'] if policy=='distributed' or j<=10]
    points=row['keypoints']
    if len(allowed)<3:
        raise ValueError('Three selected upper-body source points required')
    selected=[]
    groups=(range(5),(5,6),(15,16)) if policy=='distributed' else (range(5),(5,6),range(7,11))
    for group in groups:
        candidates=[j for j in allowed if j in group]
        if candidates:
            selected.append(max(candidates,key=lambda j:(points[j]['publisher_score'],-j)))
    while len(selected)<3:
        selected.append(max((j for j in allowed if j not in selected),
                            key=lambda j:(points[j]['publisher_score'],-j)))
    xy=np.asarray([points[j]['xy'] for j in selected],dtype=float)
    if (xy.shape!=(3,2) or not np.isfinite(xy).all() or (xy<0).any()
            or (xy[:,0]>=row['width']).any() or (xy[:,1]>=row['height']).any()
            or len(set(map(tuple,xy)))!=3):
        raise ValueError('Invalid source prompts')
    return dict(xy=xy.tolist(),joint_indices=selected,labels=[1,1,1],owner_verified=False,
                origin='frozen_publisher_weak_points',policy=policy,not_ground_truth=True)


def verify(output,state):
    for name,sha in state['files'].items():
        if Path(name).name!=name or digest(output/name)!=sha:
            raise ValueError('Changed mask artifact')
    if state['status']=='complete' and state['completed']!=state['provenance']['image_ids']:
        raise ValueError('Premature mask completion')


def load_training_masks(output,rows):
    state=read(output/'progress.json')
    verify(output,state)
    requested=[r['sample_id'] for r in rows]
    available=state['provenance']['sample_ids']
    if (state['status']!='complete' or len(set(requested))!=len(requested)
            or [s for s in available if s in requested]!=requested):
        raise ValueError('Mask packet does not match training rows')
    result={}
    for row in rows:
        name=row['sample_id'].replace(':','_')+'.png'
        mask=np.asarray(Image.open(output/name))
        if mask.shape!=(row['height'],row['width']) or not set(np.unique(mask))<={0,255} or np.count_nonzero(mask)<16:
            raise ValueError('Invalid or empty auxiliary mask')
        result[row['sample_id']]=(mask>0).astype(np.uint8)
    return result


def apply_official_mask(image,mask,alpha=.25):
    from mmpose.datasets.transforms.common_transforms import MaskBackground
    import pycocotools.mask as rle
    if image.ndim!=3 or mask.shape!=image.shape[:2] or not set(np.unique(mask))<={0,1}:
        raise ValueError('Image and binary mask dimensions must match')
    transform=MaskBackground(alpha=alpha,prob=1.,continue_on_failure=False)
    encoded=rle.encode(np.asfortranarray(mask.astype(np.uint8)))
    result=transform(dict(img=image.copy(),img_shape=image.shape[:2],segmentation=encoded))['img']
    expected=cv2.addWeighted(image,1-alpha,image*mask[:,:,None],alpha,0)
    if not np.array_equal(result,expected):
        raise ValueError('Official mask transform differs from its declared alpha blend')
    return result


def preview(rgb,masks,rows,prompts,path):
    canvas=Image.new('RGB',(1200,650),'white')
    boxes=np.asarray([r['bbox_xyxy'] for r in rows])
    lo=np.maximum(np.floor(boxes[:,:2].min(axis=0)-20),0).astype(int)
    hi=np.minimum(np.ceil(boxes[:,2:].max(axis=0)+20),[rgb.shape[1],rgb.shape[0]]).astype(int)
    for p,row in enumerate(rows):
        tint=rgb.copy()
        keep=masks[p].astype(bool)
        tint[keep]=(.55*tint[keep]+.45*np.array([0,225,140])).astype(np.uint8)
        for xy in prompts[p]['xy']:
            cv2.circle(tint,tuple(np.rint(xy).astype(int)),4,(255,0,0),-1)
        picture=Image.fromarray(tint[lo[1]:hi[1],lo[0]:hi[0]])
        picture.thumbnail((590,550))
        canvas.paste(picture,(p*600+(600-picture.width)//2,60+(550-picture.height)//2))
        ImageDraw.Draw(canvas).text((p*600+5,10),row['sample_id']+' | automatic mask; owner UNVERIFIED',fill='black')
    ImageDraw.Draw(canvas).text((5,630),'Frozen source prompts: '+prompts[0]['policy']+'; no label correction or exclusive-mask cutting.',fill='black')
    canvas.save(path,quality=95)


def run(args):
    root,output=args.root.resolve(),args.output.resolve()
    baseline=root/'data/derived/two_athlete/expanded_weak_v2'
    base_state=read(baseline/'progress.json')
    if base_state['status']!='complete' or digest(baseline/'rows_snapshot.json')!=base_state['files']['rows_snapshot.json']:
        raise ValueError('Completed unmodified baseline rows required')
    rows=read(baseline/'rows_snapshot.json')
    ids=list(dict.fromkeys(r['image_id'] for r in rows))
    prompts={r['sample_id']:select_prompt(r,args.prompt_policy) for r in rows}
    vendor=root/'data/derived/two_athlete/vendor/BBoxMaskPose'
    from pose_mask_refine import SAM_HASH, sam_predictor, mask_diagnostics
    from maskpose_probe import COMMIT
    model_path=root/'data/derived/two_athlete/models/SAM-pose2seg_hiera_b+.pt'
    git=lambda *x:subprocess.check_output(['git','-C',str(vendor),*x],text=True).strip()
    if digest(model_path)!=SAM_HASH or git('rev-parse','HEAD')!=COMMIT or git('status','--porcelain','--untracked-files=no'):
        raise ValueError('SAM model/vendor changed')
    provenance=dict(image_ids=ids,sample_ids=[r['sample_id'] for r in rows],
        rows_sha256=digest(baseline/'rows_snapshot.json'),sam_sha256=SAM_HASH,vendor_commit=COMMIT,
        code_hashes={n:digest(Path(__file__).with_name(n)) for n in CODE},
        torch_version=importlib.metadata.version('torch'),seed=0,tf32=False,
        prompt_policy=args.prompt_policy,
        mask_ground_truth=False,segmentation_training=False,source_labels_unchanged=True)
    cp=output/'progress.json'
    if cp.exists():
        state=read(cp)
        if state['provenance']!=provenance:
            raise ValueError('Changed mask inputs/code')
        verify(output,state)
        if state['status']=='complete':
            print('Auxiliary masks verified without model load/inference.')
            return
    else:
        if any(p.name!='.running.lock' for p in output.iterdir()):
            raise ValueError('Nonempty output')
        atomic_json(output/'prompts.json',prompts)
        files={'prompts.json':digest(output/'prompts.json')}
        for name in CODE:
            shutil.copyfile(Path(__file__).with_name(name),output/name)
            files[name]=digest(output/name)
        state=dict(provenance=provenance,status='in_progress',completed=[],files=files)
        atomic_json(cp,state)
    dependencies=root/'data/derived/two_athlete/runtime/sam_pose2seg_v1'
    site.addsitedir(str(dependencies))
    sys.path.insert(0,str(dependencies))
    import torch
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if not torch.cuda.is_available():
        raise ValueError('Existing SAM CUDA runtime unavailable')
    predictor=sam_predictor(vendor,model_path)
    for key in [k for k in ids if k not in state['completed']][:args.max_images]:
        pair=[r for r in rows if r['image_id']==key]
        if len(pair)!=2:
            raise ValueError('Two weak instances required')
        path=root/'data/external/vicos_bjj_v1/expansion_v1'/pair[0]['image_file']
        if digest(path)!=pair[0]['image_sha256']:
            raise ValueError('Source changed')
        rgb=np.array(Image.open(path).convert('RGB'))
        masks,scores=[],[]
        start=time.perf_counter()
        with torch.inference_mode():
            predictor.set_image(rgb)
            for row in pair:
                m,score,_=predictor.predict(point_coords=np.asarray(prompts[row['sample_id']]['xy'],dtype=np.float32),
                    point_labels=np.ones(3,dtype=np.int32),box=None,multimask_output=False)
                masks.append(m[0].astype(np.uint8))
                scores.append(float(score[0]))
        masks=np.stack(masks)
        record=dict(image_id=key,diagnostics=mask_diagnostics(masks),model_scores=scores,
                    inference_seconds=time.perf_counter()-start,identity_verified=False)
        for row,mask in zip(pair,masks):
            name=row['sample_id'].replace(':','_')+'.png'
            Image.fromarray(mask*255).save(output/name)
            state['files'][name]=digest(output/name)
        atomic_json(output/(key+'.json'),record)
        preview(rgb,masks,pair,[prompts[r['sample_id']] for r in pair],output/(key+'.jpg'))
        for name in (key+'.json',key+'.jpg'):
            state['files'][name]=digest(output/name)
        state['completed'].append(key)
        atomic_json(cp,state)
        print(f"Mask {len(state['completed'])}/{len(ids)} {key}: pair IoU={record['diagnostics']['pair_mask_iou']}",flush=True)
    if state['completed']==ids:
        state['status']='complete'
        atomic_json(cp,state)
    print(state['status'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path.cwd())
    parser.add_argument('--output',type=Path,default=Path('data/derived/two_athlete/public_masks_v1'))
    parser.add_argument('--max-images',type=int,default=8)
    parser.add_argument('--prompt-policy',choices=['upper','distributed'],default='upper')
    args=parser.parse_args()
    if not 1<=args.max_images<=16:
        parser.error('Use 1..16 images')
    args.output.mkdir(parents=True,exist_ok=True)
    lock=args.output/'.running.lock'
    with lock.open('x',encoding='ascii') as stream:
        stream.write(str(os.getpid()))
    try:
        run(args)
    finally:
        lock.unlink()
