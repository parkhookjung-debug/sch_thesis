"""Bounded PMPose -> SAM-pose2seg -> PMPose experiment, not full BMPv2."""
import argparse
import importlib.machinery
import importlib.metadata
import os
from pathlib import Path
import shutil
import site
import subprocess
import sys
import time
import types

import cv2
import numpy as np
from PIL import Image, ImageDraw

from cross_video_pose_probe import overlay, verify_outputs
from pmpose_probe import MODEL_HASH as POSE_HASH, extract_predictions, load_pmpose, probability_table, review_flags
from maskpose_probe import COMMIT, body_candidates, polygon_masks
from recovery_probe import atomic_json, digest, pending_frames, read

SAM_HASH = 'c89ee52fdc323f61ec5c52075d49bebb7b4e76f39b4e1e0c87b331bf0dcd3b98'
SAM_URL = 'https://huggingface.co/vrg-prague/BBoxMaskPose/resolve/cfc89052cf16655a52889f1f4e1b866e74a6c19c/SAM-pose2seg_hiera_b%2B.pt'


def validate_prompt_config(config, tasks, samples):
    if config.get('not_ground_truth') is not True or config.get('annotator') != 'codex_visual_developer':
        raise ValueError('Developer prompts must not claim independent ground truth')
    frames = config.get('frames', [])
    if len(frames) != len(tasks) or len(samples) != len(tasks):
        raise ValueError('Prompt plan differs')
    for row, task, (_, sample) in zip(frames, tasks, samples):
        if (row.get('video_id'), row.get('frame')) != (task['video_id'], task['frame']):
            raise ValueError('Prompt frame order differs')
        if set(row.get('points', {})) != {'A', 'B'}:
            raise ValueError('Expected A/B prompt groups')
        groups = []
        for target in ('A', 'B'):
            points = np.asarray(row['points'][target], dtype=float)
            if points.shape != (3, 2) or not np.isfinite(points).all():
                raise ValueError('Expected three finite points per target')
            if ((points < 0).any() or (points[:, 0] >= sample['width']).any()
                    or (points[:, 1] >= sample['height']).any()):
                raise ValueError('Developer point outside image')
            groups.extend(map(tuple, points))
        if len(set(groups)) != 6:
            raise ValueError('Duplicate or conflicting prompt points')


def developer_prompts(row, condition):
    if condition not in ('positive', 'positive_negative'):
        raise ValueError('Unknown developer prompt condition')
    prompts = []
    for target, other in (('A', 'B'), ('B', 'A')):
        positive = row['points'][target]
        negative = row['points'][other] if condition == 'positive_negative' else []
        prompts.append({'xy': positive + negative, 'labels': [1]*3 + [0]*len(negative),
                        'joint_indices': list(range(1, 4)) + list(range(1, len(negative)+1)),
                        'owner_verified': False, 'selected_by': 'codex_visual_developer',
                        'not_anatomical_landmarks': True, 'policy': condition})
    return prompts


def select_prompts(xy, visibility, width, height):
    xy, visibility = np.asarray(xy), np.asarray(visibility)
    if xy.shape != (23,2) or visibility.shape != (23,) or not np.isfinite(xy).all() or not np.isfinite(visibility).all():
        raise ValueError('Invalid PMPose prompts')
    if (visibility < 0).any() or (visibility > 1).any():
        raise ValueError('Invalid visibility probability')
    eligible = np.flatnonzero((xy[:,0]>=0)&(xy[:,0]<width)&(xy[:,1]>=0)&(xy[:,1]<height))
    order = eligible[np.argsort(-visibility[eligible], kind='stable')][:3]
    return {'joint_indices': order.tolist(), 'xy': xy[order].tolist(),
            'model_visibility': visibility[order].tolist(), 'owner_verified': False,
            'policy': 'Top three predicted visible in-image points; no score threshold, box or negative prompts'}


def mask_diagnostics(masks):
    if masks.ndim != 3 or masks.shape[0] != 2 or not set(np.unique(masks)) <= {0,1}:
        raise ValueError('Expected two binary masks')
    intersection = int((masks[0]&masks[1]).sum())
    union = int((masks[0]|masks[1]).sum())
    return {'area_px':[int(m.sum()) for m in masks], 'intersection_px':intersection,
            'pair_mask_iou': intersection/union if union else None,
            'identity_verified':False, 'not_ground_truth_metric':True}


def mask_preview(rgb, masks, prompts, title):
    sheet=Image.new('RGB',(800,720),'white')
    d=ImageDraw.Draw(sheet)
    d.text((8,8),title+' | SAM-pose2seg | ownership UNVERIFIED',fill='black')
    assisted = 'labels' in prompts[0]
    caption = ('Developer region points: red +, blue -. Not expert GT.' if assisted else
               'Top-3 visibility prompts. Independent masks may overlap or select the same person.')
    d.text((8,27),caption,fill='black')
    for slot,target in enumerate(('A','B')):
        tint=rgb.copy()
        keep=masks[slot].astype(bool)
        tint[keep]=(.6*tint[keep]+.4*np.array([0,225,140])).astype(np.uint8)
        labels = prompts[slot].get('labels', [1]*len(prompts[slot]['xy']))
        for j,point,positive in zip(prompts[slot]['joint_indices'],prompts[slot]['xy'],labels):
            pos=tuple(np.rint(point).astype(int))
            cv2.circle(tint,pos,10,(255,40,30) if positive else (40,80,255),-1)
            text = (('+' if positive else '-') + str(j)) if assisted else str(j)
            cv2.putText(tint,text,pos,cv2.FONT_HERSHEY_SIMPLEX,.7,(255,255,255),2)
        tile=Image.fromarray(tint)
        tile.thumbnail((390,640))
        sheet.paste(tile,(slot*400+(400-tile.width)//2,72))
        d.text((slot*400+8,52),f'INPUT {target} | region not approved',fill='black')
    return sheet


def sam_predictor(vendor, model_path):
    import torch
    if digest(model_path)!=SAM_HASH:
        raise ValueError('Untrusted SAM checkpoint')
    # Import the official SAM subpackage without eagerly importing unrelated MMDetection.
    namespace=types.ModuleType('bboxmaskpose')
    namespace.__path__=[str((vendor/'bboxmaskpose').resolve())]
    namespace.__spec__=importlib.machinery.ModuleSpec('bboxmaskpose',loader=None,is_package=True)
    sys.modules['bboxmaskpose']=namespace
    from bboxmaskpose.sam2.build_sam import build_sam2
    from bboxmaskpose.sam2.sam2_image_predictor import SAM2ImagePredictor
    config=vendor/'bboxmaskpose/sam2/configs/sam-pose2seg/sam-pose2seg_hiera_b+.yaml'
    # Upstream treats a Windows drive letter as a URL scheme. Load the verified
    # local state directly, keeping the upstream source unchanged.
    model=build_sam2(str(config.resolve()),ckpt_path=None,device='cuda')
    model.load_state_dict(torch.load(model_path,map_location='cpu',weights_only=True)['model'],strict=True)
    return SAM2ImagePredictor(model,max_hole_area=0,max_sprinkle_area=0)


def verify_complete(root):
    cp=read(root/'checkpoint.json')
    if cp['status']!='complete':
        raise ValueError('Complete input stage required')
    _,pending=pending_frames(root,cp['provenance'])
    if pending:
        raise ValueError('Input stage incomplete')
    verify_outputs(root,cp)
    return cp


def run(args):
    assisted = args.prompt_config is not None
    if assisted != (args.prompt_condition != 'automatic'):
        raise ValueError('Developer condition and prompt config must be supplied together')
    if assisted and args.output.resolve() == Path('data/derived/two_athlete/pose_mask_refine_v3').resolve():
        raise ValueError('Developer experiment needs a NEW explicit output directory')
    if args.stage=='sam':
        site.addsitedir(str(args.dependencies.resolve()))
        sys.path.insert(0,str(args.dependencies.resolve()))
    import torch
    torch.manual_seed(0)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    pc=verify_complete(args.pmpose)
    cfg=read(args.pmpose/'boxes_snapshot.json')
    regions=read(args.pmpose/'regions_snapshot.json')
    if digest(args.pmpose/'boxes_snapshot.json')!=digest(args.baseline/'boxes_snapshot.json') or digest(args.pmpose/'regions_snapshot.json')!=digest(args.mask_baseline/'regions_snapshot.json'):
        raise ValueError('Input snapshots differ')
    verify_complete(args.baseline)
    verify_complete(args.mask_baseline)
    tasks=cfg['tasks']
    if pc['provenance']['planned_frames']!=list(range(len(tasks))):
        raise ValueError('Unexpected task plan')
    git=lambda *p:subprocess.check_output(['git','-C',str(args.vendor),*p],text=True).strip()
    if git('rev-parse','HEAD')!=COMMIT or git('status','--porcelain','--untracked-files=no'):
        raise ValueError('Vendor changed')
    model_path=args.sam_model if args.stage=='sam' else args.pose_model
    model_hash=SAM_HASH if args.stage=='sam' else POSE_HASH
    if digest(model_path)!=model_hash:
        raise ValueError('Model changed')
    code={n:Path(__file__).with_name(n) for n in ('pose_mask_refine.py','pmpose_probe.py',
        'cross_video_pose_probe.py','cross_video_mask_probe.py','maskpose_probe.py','topdown_pose_probe.py','recovery_probe.py')}
    for name,h in pc['provenance']['code_hashes'].items():
        if digest(code[name])!=h or digest(args.pmpose/name)!=h:
            raise ValueError('PMPose dependency changed')
    for vid,data in cfg['videos'].items():
        receipt=read(args.batch/vid/'receipt.json')
        if digest(Path(receipt['source_path']))!=data['source_sha256']:
            raise ValueError('Source changed')
    samples=[]
    for task in tasks:
        receipt=read(args.batch/task['video_id']/'receipt.json')
        sample=next(s for s in receipt['samples'] if s['source_frame_index']==task['frame'])
        path=args.batch/task['video_id']/sample['file']
        if digest(path)!=sample['sha256']:
            raise ValueError('Raw image changed')
        samples.append((path,sample))
    prompt_config = read(args.prompt_config) if assisted else None
    if assisted:
        validate_prompt_config(prompt_config, tasks, samples)
    sam_dir=args.output/'sam'
    if args.stage=='pose':
        sc = verify_complete(sam_dir)
        if (sc['provenance'].get('prompt_condition', 'automatic') != args.prompt_condition or
                sc['provenance'].get('prompt_config_sha256') != (digest(args.prompt_config) if assisted else None)):
            raise ValueError('SAM prompt condition/config does not match pose stage')
    provenance={'stage':args.stage,'planned_frames':list(range(len(tasks))),
        'pmpose_checkpoint_sha256':digest(args.pmpose/'checkpoint.json'),
        'sam_checkpoint_sha256':digest(sam_dir/'checkpoint.json') if args.stage=='pose' else None,
        'model_sha256':model_hash,'vendor_commit':COMMIT,'source_condition':'no_mask',
        'sample_hashes':[s['sha256'] for _,s in samples],
        'receipt_hashes':{v:digest(args.batch/v/'receipt.json') for v in cfg['videos']},
        'box_sha256':digest(args.pmpose/'boxes_snapshot.json'),'regions_sha256':digest(args.pmpose/'regions_snapshot.json'),
        'code_hashes':{n:digest(p) for n,p in code.items()},
        'packages':{d.metadata['Name']:d.version for d in importlib.metadata.distributions()},
        'device':'cuda' if args.stage=='sam' else 'cpu','seed':0,'tf32':False,
        'torch_threads':4,'multimask_output':False,'exclusive_masks':False,'full_BMPv2':False,
        'prompt_policy':args.prompt_condition if assisted else 'top3 visibility, in-image only, positive only, no bbox',
        'prompt_condition':args.prompt_condition,
        'prompt_config_sha256':digest(args.prompt_config) if assisted else None,
        'split':'development_only'}
    directory=args.output/args.stage
    checkpoint,pending=pending_frames(directory,provenance)
    verify_outputs(directory,checkpoint)
    for name,path in code.items():
        target=directory/name
        if target.exists():
            if digest(target)!=digest(path):
                raise ValueError('Code snapshot changed')
        elif checkpoint['completed']:
            raise ValueError('Missing snapshot')
        else:
            shutil.copyfile(path,target)
    if assisted:
        snapshot = directory/'prompts_snapshot.json'
        if snapshot.exists():
            if digest(snapshot) != digest(args.prompt_config):
                raise ValueError('Prompt snapshot changed')
        elif checkpoint['completed']:
            raise ValueError('Missing prompt snapshot')
        else:
            shutil.copyfile(args.prompt_config, snapshot)
    if checkpoint['status']=='complete':
        if pending:
            raise ValueError('Premature complete')
        print('Complete refinement stage verified without inference.')
        return
    if pending:
        if args.stage=='sam':
            if not torch.cuda.is_available():
                raise RuntimeError('Expected CUDA runtime')
            predictor=sam_predictor(args.vendor,args.sam_model)
        else:
            sys.path.insert(0,str(args.vendor.resolve()))
            from mmpose.apis import inference_topdown
            model=load_pmpose(args.vendor,args.pose_model)
        for i in pending[:args.max_samples]:
            task,(path,sample)=tasks[i],samples[i]
            rgb=np.array(Image.open(path).convert('RGB'))
            if rgb.shape[:2]!=(sample['height'],sample['width']):
                raise ValueError('Dimensions changed')
            prior=next(v for v in read(args.pmpose/f'frame_{i:05d}.json')['variants'] if v['condition']=='no_mask')
            label=f"{task['video_id']} frame {task['frame']}"
            if assisted:
                label += ' | dev ' + args.prompt_condition
            files={}
            start=time.perf_counter()
            if args.stage=='sam':
                prompts = (developer_prompts(prompt_config['frames'][i], args.prompt_condition) if assisted else
                    [select_prompts(prior['xy'][s],prior['fields']['keypoints_visible'][s],sample['width'],sample['height']) for s in range(2)])
                masks=np.zeros((2,sample['height'],sample['width']),dtype=np.uint8)
                scores=[]
                with torch.inference_mode():
                    predictor.set_image(rgb)
                    for slot,prompt in enumerate(prompts):
                        if not prompt['xy']:
                            scores.append(None)
                            continue
                        m,score,_=predictor.predict(point_coords=np.asarray(prompt['xy'],dtype=np.float32),
                            point_labels=np.asarray(prompt.get('labels', [1]*len(prompt['xy'])),dtype=np.int32),box=None,multimask_output=False)
                        masks[slot]=m[0].astype(np.uint8)
                        scores.append(float(score[0]))
                row={'prompts':prompts,'sam_model_scores':scores,'mask_diagnostics':mask_diagnostics(masks),
                     'identity_verified':False,'automatic_masks_from_box_assisted_pose':not assisted,
                     'developer_assisted':assisted,'prompt_condition':args.prompt_condition}
                preview=mask_preview(rgb,masks,prompts,label)
                for slot,target in enumerate(('A','B')):
                    name=f'mask_{i:05d}_{target}.png'
                    Image.fromarray(masks[slot]*255).save(directory/name)
                    files[name]=digest(directory/name)
            else:
                masks=np.stack([np.asarray(Image.open(sam_dir/f'mask_{i:05d}_{t}.png'))//255 for t in ('A','B')]).astype(np.uint8)
                mask_diagnostics(masks)
                if min(int(m.sum()) for m in masks)<16:
                    # Never substitute a no-mask input for failed segmentation.
                    row={'status':'abstained_empty_mask','identity_verified':False,'measurement_eligible':False}
                    preview=Image.new('RGB',(1200,100),'white')
                    ImageDraw.Draw(preview).text((8,8),label+' | EMPTY MASK: no pose inferred',fill='black')
                else:
                    predictions=inference_topdown(model,cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),bboxes=np.asarray(task['boxes'],dtype=np.float32),masks=masks)
                    xy,values=extract_predictions(predictions)
                    # Developer regions are a diagnostic reference only, never an inference input here.
                    dev=polygon_masks(regions['frames'][i],sample['width'],sample['height'])
                    flags=review_flags(xy,values['keypoints_probs'],values['keypoints_visible'],dev,np.asarray(task['boxes']))
                    sheet=overlay(rgb,np.asarray(task['boxes']),xy,np.ones((2,23)),label)
                    d=ImageDraw.Draw(sheet)
                    d.rectangle((0,0,1200,23),fill='white')
                    d.text((8,8),'PMPose + SAM-pose2seg mask | '+label+' | ownership UNVERIFIED',fill='black')
                    preview=Image.new('RGB',(1200,1480),'white')
                    with Image.open(args.pmpose/f'pose_{i:05d}_no_mask.jpg') as im:
                        preview.paste(im,(0,0))
                    preview.paste(sheet,(0,580))
                    preview.paste(probability_table(values,flags,'SAM-pose2seg input'),(0,1160))
                    row={'status':'predicted_unverified','xy':xy.tolist(),'fields':{k:v.tolist() for k,v in values.items()},
                         'review_flags':flags,'athletes':body_candidates(xy,values['keypoint_scores'],sample['width'],sample['height']),
                         'identity_verified':False,'accuracy':None,'joint_measurements':None}
            name=f'frame_{i:05d}.jpg'
            preview.save(directory/name,quality=95)
            files[name]=digest(directory/name)
            row.update(video_id=task['video_id'],source_frame_index=task['frame'],not_ground_truth=True,
                       developer_assisted=assisted,prompt_condition=args.prompt_condition,
                       elapsed_seconds=time.perf_counter()-start,files=files,preview_sha256=files[name])
            path=directory/f'frame_{i:05d}.json'
            atomic_json(path,row)
            checkpoint['completed'][str(i)]=digest(path)
            atomic_json(directory/'checkpoint.json',checkpoint)
            print(f'Saved {args.stage} task {i}',flush=True)
    if len(checkpoint['completed'])==len(tasks):
        rows=[read(directory/f'frame_{i:05d}.json') for i in range(len(tasks))]
        atomic_json(directory/'summary.json',{'stage':args.stage,'frames':len(tasks),'full_BMPv2_executed':False,
            'developer_assisted':assisted,'prompt_condition':args.prompt_condition,
            'mask_pair_ious':[r['mask_diagnostics']['pair_mask_iou'] for r in rows] if args.stage=='sam' else None,
            'predicted_frames':sum(r.get('status')=='predicted_unverified' for r in rows) if args.stage=='pose' else None,
            'accuracy':None,'measurement_eligible':False,'training_steps':0})
        checkpoint['artifacts']={'summary.json':digest(directory/'summary.json')}
        checkpoint['status']='complete'
        atomic_json(directory/'checkpoint.json',checkpoint)
    print(f"{args.stage}: {checkpoint['status']} {len(checkpoint['completed'])}/{len(tasks)}",flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['sam','pose'],required=True)
    parser.add_argument('--prompt-config',type=Path)
    parser.add_argument('--prompt-condition',choices=['automatic','positive','positive_negative'],default='automatic')
    for name,default in {'pmpose':'data/derived/two_athlete/pmpose_v1','baseline':'data/derived/two_athlete/cross_video_pose_v1',
        'mask-baseline':'data/derived/two_athlete/cross_video_mask_v1','batch':'data/derived/video_batch_v1',
        'vendor':'data/derived/two_athlete/vendor/BBoxMaskPose','dependencies':'data/derived/two_athlete/runtime/sam_pose2seg_v1',
        'sam-model':'data/derived/two_athlete/models/SAM-pose2seg_hiera_b+.pt','pose-model':'data/derived/two_athlete/models/PMPose-s-1.0.0.pth',
        'output':'data/derived/two_athlete/pose_mask_refine_v3'}.items():
        parser.add_argument('--'+name,type=Path,default=Path(default))
    parser.add_argument('--max-samples',type=int,default=2)
    args=parser.parse_args()
    if args.max_samples<1:
        parser.error('max-samples must be positive')
    directory=args.output/args.stage
    directory.mkdir(parents=True,exist_ok=True)
    lock=directory/'.running.lock'
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    try:
        os.write(fd,str(os.getpid()).encode('ascii'))
        os.close(fd)
        run(args)
    finally:
        lock.unlink()
