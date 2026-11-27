"""Matched training audit and three-model/two-input developer comparison."""
import argparse
import copy
from pathlib import Path
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw
from bjj_head_train import fingerprint
from cross_video_pose_probe import overlay, verify_outputs
from expanded_weak_train import CODE as TRAIN_CODE
from maskpose_probe import COMMIT, MODEL_HASH, load_model
from pose_mask_refine import verify_complete
from public_mask_packet import CODE as MASK_CODE, apply_official_mask
from recovery_probe import atomic_json, digest, read
from weak_adaptation import verify_progress

CODE=tuple(sorted(set(TRAIN_CODE+MASK_CODE+('mask_training_compare.py',))))
MODELS=('base','control','conditioned')


def check_pair(control,conditioned):
    for key in ('total_steps','settings','model_sha256','review_sha256','sample_ids','reference_cache_sha256'):
        if control.get(key)!=conditioned.get(key):
            raise ValueError('Unmatched comparison: '+key)
    if control.get('input_condition')!='no_mask' or conditioned.get('input_condition')!='mask_alpha_0.25':
        raise ValueError('Wrong input arms')
    if control.get('mask_packet_sha256') is not None or not conditioned.get('mask_packet_sha256'):
        raise ValueError('Wrong mask provenance')


def verify(output,state):
    for name,sha in state['files'].items():
        if Path(name).name!=name or digest(output/name)!=sha:
            raise ValueError('Changed comparison artifact')
    if state['status']=='complete' and len(state['completed'])!=18:
        raise ValueError('Premature comparison completion')


def run(args):
    root,output=args.root.resolve(),args.output.resolve()
    common=root/'data/derived/two_athlete'
    directories={'control':common/'mask_matched_control_v1','conditioned':common/'mask_conditioned_train_v1'}
    states={}
    for name,path in directories.items():
        state=read(path/'progress.json')
        verify_progress(path,state['provenance'])
        if state['status']!='complete':
            raise ValueError('Complete paired training required')
        states[name]=state
    check_pair(states['control']['provenance'],states['conditioned']['provenance'])
    baseline=common/'cross_video_pose_v1'
    base_state=read(baseline/'checkpoint.json')
    verify_outputs(baseline,base_state)
    if base_state['status']!='complete' or base_state['provenance']['model_sha256']!=MODEL_HASH:
        raise ValueError('Wrong base prediction packet')
    sam=common/'ownership_positive_v1/sam'
    verify_complete(sam)
    vendor=common/'vendor/BBoxMaskPose'
    model_path=common/'models/MaskPose-s-1.1.0.pth'
    git=lambda *x:subprocess.check_output(['git','-C',str(vendor),*x],text=True).strip()
    if digest(model_path)!=MODEL_HASH or git('rev-parse','HEAD')!=COMMIT or git('status','--porcelain','--untracked-files=no'):
        raise ValueError('Model/vendor changed')
    provenance=dict(train_progress={n:digest(p/'progress.json') for n,p in directories.items()},
        baseline_sha256=digest(baseline/'checkpoint.json'),sam_sha256=digest(sam/'checkpoint.json'),
        code_hashes={n:digest(Path(__file__).with_name(n)) for n in CODE},
        models=list(MODELS),input_conditions=['no_mask','mask_alpha_0.25'],
        independent_validation=False,inference_masks='fixed AI developer positive prompts from prior experiment',
        inference_prompt_distribution_differs_from_training=True)
    cp=output/'progress.json'
    if cp.exists():
        progress=read(cp)
        if progress['provenance']!=provenance:
            raise ValueError('Changed comparison inputs/code')
        verify(output,progress)
        if progress['status']=='complete':
            print('Matched comparison verified offline without inference.')
            return
    else:
        if any(output.iterdir()):
            raise ValueError('Nonempty comparison output')
        files={}
        for name in CODE:
            shutil.copyfile(Path(__file__).with_name(name),output/name)
            files[name]=digest(output/name)
        progress=dict(provenance=provenance,status='in_progress',completed=[],files=files)
        atomic_json(cp,progress)
    import torch
    if 'paired_audit.json' not in progress['files']:
        count=len(states['control']['provenance']['sample_ids'])*2
        changed=0
        for i in range(count):
            a,b=[torch.load(p/f'entry_{i:03d}.pt',map_location='cpu',weights_only=True) for p in directories.values()]
            if (a['sample_id'],a['condition'])!=(b['sample_id'],b['condition']):
                raise ValueError('Cache order differs')
            for key in ('weights','anchor_weights','targets','teacher'):
                if not torch.equal(a[key],b[key]):
                    raise ValueError('Conditions differ in supervision: '+key)
            changed+=any(not torch.equal(x,y) for x,y in zip(a['features'],b['features']))
        histories=[read(p/'summary.json')['history'] for p in directories.values()]
        if [[(r['sample_id'],r['condition']) for r in h] for h in histories][0]!=[(r['sample_id'],r['condition']) for r in histories[1]]:
            raise ValueError('Optimizer sample orders differ')
        audit=dict(variants=count,targets_weights_teacher_exactly_equal=True,
            sample_order_exactly_equal=True,feature_variants_changed=changed,
            independent_accuracy=None,base_model_same=True)
        atomic_json(output/'paired_audit.json',audit)
        progress['files']['paired_audit.json']=digest(output/'paired_audit.json')
        atomic_json(cp,progress)
    sys.path.insert(0,str(vendor))
    from mmpose.apis import inference_topdown
    model=load_model(vendor,model_path)
    model.eval()
    base_head=copy.deepcopy(model.head.state_dict())
    transforms=[x for x in model.cfg.test_dataloader.dataset.pipeline if x['type']=='MaskBackground']
    if len(transforms)!=1 or transforms[0].get('alpha')!=.25:
        raise ValueError('Unexpected inference mask alpha')
    cfg=read(baseline/'boxes_snapshot.json')
    used=0
    for kind in MODELS:
        pending=[i for i in range(6) if f'{kind}_{i:02d}' not in progress['completed']]
        if not pending or used>=args.max_cases:
            continue
        if kind=='base':
            model.head.load_state_dict(base_head)
        else:
            path=directories[kind]
            checkpoint=torch.load(path/states[kind]['state_file'],map_location='cpu',weights_only=True)
            model.head.load_state_dict(checkpoint['head'],strict=True)
            if fingerprint(model.head.state_dict())!=read(path/'summary.json')['final_head']:
                raise ValueError('Head differs from recorded result')
        for i in pending:
            if used>=args.max_cases:
                break
            task=cfg['tasks'][i]
            batch=root/'data/derived/video_batch_v1'/task['video_id']
            receipt=read(batch/'receipt.json')
            source=next(r for r in receipt['samples'] if r['source_frame_index']==task['frame'])
            path=batch/source['file']
            old=read(baseline/f'frame_{i:05d}.json')
            if digest(path)!=old['raw_image_sha256']:
                raise ValueError('Comparison image changed')
            sam_record=read(sam/f'frame_{i:05d}.json')
            if (sam_record['video_id'],sam_record['source_frame_index'])!=(task['video_id'],task['frame']):
                raise ValueError('Mask/frame association differs')
            image=cv2.imread(str(path))
            masks=np.stack([np.asarray(Image.open(sam/f'mask_{i:05d}_{t}.png'))//255 for t in ('A','B')]).astype(np.uint8)
            if masks.shape!=(2,*image.shape[:2]) or not set(np.unique(masks))<={0,1}:
                raise ValueError('Mask dimensions differ')
            if kind=='base':
                unmasked=dict(xy=old['xy'],scores=old['scores'])
            else:
                old=read(directories[kind]/f'comparison_{i:02d}.json')
                unmasked=dict(xy=old['adapted_xy'],scores=old['adapted_scores'])
            start=time.perf_counter()
            predictions=inference_topdown(model,image,bboxes=np.asarray(task['boxes'],dtype=np.float32),masks=masks)
            xy=np.stack([p.pred_instances.keypoints[0] for p in predictions])
            scores=np.stack([p.pred_instances.keypoint_scores[0] for p in predictions])
            if not np.isfinite(xy).all() or not np.isfinite(scores).all():
                raise ValueError('Nonfinite prediction')
            record=dict(model=kind,task=task,no_mask=unmasked,masked=dict(xy=xy.tolist(),scores=scores.tolist()),
                unmasked_prediction_reused=True,inference_seconds=time.perf_counter()-start,
                identity_verified=False,accuracy=None)
            name=f'{kind}_{i:02d}.json'
            atomic_json(output/name,record)
            progress['files'][name]=digest(output/name)
            progress['completed'].append(f'{kind}_{i:02d}')
            atomic_json(cp,progress)
            used+=1
            print(f'Saved {kind} mask inference {i+1}/6',flush=True)
    if len(progress['completed'])==18:
        deltas={'no_mask':[],'masked':[]}
        for i,task in enumerate(cfg['tasks']):
            results={kind:read(output/f'{kind}_{i:02d}.json') for kind in MODELS}
            batch=root/'data/derived/video_batch_v1'/task['video_id']
            source=next(r for r in read(batch/'receipt.json')['samples'] if r['source_frame_index']==task['frame'])
            rgb=np.array(Image.open(batch/source['file']).convert('RGB'))
            canvas=Image.new('RGB',(1200,1800),'white')
            for row,kind in enumerate(MODELS):
                value=results[kind]['masked']
                tile=overlay(rgb,np.asarray(task['boxes']),np.asarray(value['xy']),np.asarray(value['scores']),
                             kind+' | SAME MASK INPUT | '+str(task['frame']))
                ImageDraw.Draw(tile).rectangle((0,0,1200,28),fill='white')
                ImageDraw.Draw(tile).text((8,8),kind+' | same developer-assisted mask | '+task['video_id']+' '+str(task['frame']),fill='black')
                canvas.paste(tile,(0,row*590))
            ImageDraw.Draw(canvas).text((8,1780),'Not GT or accuracy. Top=base, middle=matched no-mask training, bottom=mask training.',fill='black')
            name=f'matrix_{i:02d}.jpg'
            canvas.save(output/name,quality=95)
            progress['files'][name]=digest(output/name)
            for condition in deltas:
                a=np.asarray(results['control'][condition]['xy'])[:,11:17]
                b=np.asarray(results['conditioned'][condition]['xy'])[:,11:17]
                deltas[condition].extend(np.linalg.norm(a-b,axis=-1).reshape(-1).tolist())
        summary=dict(models=3,input_conditions=2,frames=6,total_pose_outputs=72,
            new_masked_pose_outputs=36,reused_no_mask_pose_outputs=36,
            delta_conditioned_vs_control={k:dict(median_px=float(np.median(v)),max_px=max(v)) for k,v in deltas.items()},
            accuracy=None,independent_validation=False,automatic_deployment=False,
            training_masks='automatic publisher-prompt distributed masks',evaluation_masks='prior AI developer positive region prompts')
        atomic_json(output/'summary.json',summary)
        progress['files']['summary.json']=digest(output/'summary.json')
        progress['status']='complete'
        atomic_json(cp,progress)
    print(progress['status'],len(progress['completed']),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path.cwd())
    parser.add_argument('--output',type=Path,default=Path('data/derived/two_athlete/mask_training_compare_v1'))
    parser.add_argument('--max-cases',type=int,default=6)
    args=parser.parse_args()
    if not 1<=args.max_cases<=18:
        parser.error('Use 1..18 model/frame cases')
    args.output.mkdir(parents=True,exist_ok=True)
    run(args)
