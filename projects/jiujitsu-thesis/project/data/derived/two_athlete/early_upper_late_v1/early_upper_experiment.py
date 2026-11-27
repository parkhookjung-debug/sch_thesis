"""Matched weak early/late upper conditioning; no new annotation or deployment."""
import argparse
import copy
import os
from pathlib import Path
import shutil
import time

import cv2
import numpy as np
import torch

from bjj_head_train import fingerprint,save_state
from contact_pose_learning import (CODE as OLD_CODE,SETTINGS,verified,check_files,
    model_setup,meta_values,public_anchors,cutout_plan,erase_input,objective,learned_fingerprint)
from early_upper_conditioning import EarlyUpperBridge,capture_prefix,MODES
from expanded_weak_train import select_rows
from publisher_weak_data import flip_sample,prepare_official
from prompt_feature_adapter import gaussian_prompts
from recovery_probe import atomic_json,digest,read
from weak_adaptation import sample_order

CODE=tuple(sorted(set(OLD_CODE+('early_upper_conditioning.py','early_upper_experiment.py'))))
EXPERIMENT=dict(SETTINGS,injection_before_zero_based_block=9,remaining_frozen_blocks=3,
    spatial_loss_weight=.0005,current_upper_only=True,shared_rgb=True,full_backbone_training=False)


def begin(output,provenance):
    path=output/'progress.json'
    if path.exists():
        cp=read(path);check_files(output,cp)
        if cp['provenance']!=provenance:raise ValueError('Changed early experiment inputs/code')
        return cp
    if any(p.name!='.running.lock' for p in output.iterdir()):raise ValueError('Use a new output folder')
    cp=dict(provenance=provenance,files={},entries=[],step=0,status='in_progress')
    for name in CODE:
        shutil.copyfile(Path(__file__).with_name(name),output/name)
        cp['files'][name]=digest(output/name)
    atomic_json(path,cp);return cp


def register(output,cp,names):
    for name in names:cp['files'][name]=digest(output/name)
    atomic_json(output/'progress.json',cp)


def prepare(args):
    old=read(args.reference/'progress.json');verified(args.reference)
    point_path=args.root/'config/weak_expansion_review_v2.json'
    packet=args.root/'data/external/vicos_bjj_v1/expansion_v1'
    if digest(point_path)!=old['provenance']['point_review_sha256']:
        raise ValueError('Weak source review changed')
    rows=select_rows(packet,read(point_path))
    provenance=dict(settings=EXPERIMENT,reference_sha256=digest(args.reference/'progress.json'),
        code={n:digest(Path(__file__).with_name(n)) for n in CODE})
    cp=begin(args.output,provenance)
    if cp['status']=='complete':print('Early prefix cache verified without inference');return
    model=model_setup(args.root)
    from mmengine.dataset import Compose
    pipeline=Compose([dict(type='LoadImage'),dict(type='GetBBoxCenterScale'),
        dict(type='TopdownAffine',input_size=(192,256),use_udp=True),
        dict(type='GenerateTarget',encoder=dict(model.cfg.codec)),dict(type='PackPoseInputs')])
    for i in range(len(cp['entries']),32):
        prior=torch.load(args.reference/f'entry_{i:03d}.pt',weights_only=True)
        key=prior['image_id'];pair=sorted([r for r in rows if r['image_id']==key],key=lambda r:r['sample_id'])
        if len(pair)!=2:raise ValueError('Missing source pair')
        path=(packet/pair[0]['image_file']).resolve()
        if not path.is_relative_to(packet.resolve()) or digest(path)!=prior['source_image_sha256']:
            raise ValueError('Weak image source changed')
        image=cv2.imdecode(np.fromfile(str(path),np.uint8),cv2.IMREAD_COLOR)
        if prior['flip']:
            transformed=[flip_sample(row,image) for row in pair]
            pair,image=[r[0] for r in transformed],transformed[0][1]
        boxes=np.asarray([r['bbox_xyxy'] for r in pair]);box=np.r_[boxes[:,:2].min(0),boxes[:,2:].max(0)].tolist()
        data_pair=[]
        for row in pair:
            selected=copy.deepcopy(row);selected['bbox_xyxy']=box
            data_pair.append(prepare_official(model,pipeline,selected,image,.5)[0])
        if not torch.equal(data_pair[0]['inputs'],data_pair[1]['inputs']):raise ValueError('Different athlete RGB')
        meta=meta_values(data_pair[0]['data_samples'][0])
        targets=torch.stack([d['data_samples'][0].gt_fields.heatmaps for d in data_pair])
        weights=torch.cat([d['data_samples'][0].gt_instance_labels.keypoint_weights for d in data_pair])
        if meta!=prior['metadata'] or not torch.equal(targets,prior['targets']) or not torch.equal(weights,prior['weights']):
            raise ValueError('Earlier experiment targets/crop changed')
        anchors=[public_anchors(row) for row in pair]
        maps,counts=gaussian_prompts(anchors,meta['input_center'],meta['input_scale'])
        if not np.array_equal(maps,prior['prompts'].numpy()) or anchors!=prior['anchors']:
            raise ValueError('Earlier upper prompts changed')
        clean=data_pair[0]['inputs'];cut=cutout_plan(targets,weights,key+str(prior['flip']))
        if cut!=prior['cutout']:raise ValueError('Earlier cutout changed')
        occluded=erase_input(clean,cut)
        tokens,features=capture_prefix(model,clean)
        occ_tokens,occ_features=capture_prefix(model,occluded)
        if not torch.equal(features,prior['features']) or not torch.equal(occ_features,prior['occluded_features']):
            raise ValueError('Final official features changed from prior experiment')
        record=dict(prior,tokens=tokens,occluded_tokens=occ_tokens,
            actual_clean_input=clean,actual_occluded_input=occluded,
            source_entry_sha256=digest(args.reference/f'entry_{i:03d}.pt'))
        name=f'entry_{i:03d}.pt';save_state(args.output/name,record)
        cp['entries'].append(dict(index=i,image_id=key,flip=prior['flip'],split=prior['split'],
            exact_reference_features=True,exact_suffix_replay=True))
        register(args.output,cp,[name]);print(f'Early prefix {i+1}/32; official feature/replay exact',flush=True)
    cp['status']='complete';atomic_json(args.output/'progress.json',cp)


def setup(root):
    model=model_setup(root);torch.manual_seed(SETTINGS['seed'])
    bridge=EarlyUpperBridge();head=copy.deepcopy(model.head).eval()
    for p in head.parameters():p.requires_grad_(True)
    return model,head,bridge


def predict(model,head,bridge,entry,mode,occluded=False):
    tokens=entry['occluded_tokens'] if occluded else entry['tokens']
    features=entry['occluded_features'] if occluded else entry['features']
    return head((bridge(model.backbone,tokens,features,entry['prompts'],mode),))


def metrics(model,head,bridge,entries,mode):
    result={}
    for group in ('easy_train','contact_train','old_image_holdout_not_subject_independent'):
        chosen=[e for e in entries if e['eligible'] and ((e['split']!='weak_train') if group.startswith('old_')
            else (e['split']=='weak_train' and e['hard']==(group=='contact_train')))]
        for variant in ('clean','synthetic_occluded'):
            losses=[];distances=[];own_closer=0;negatives=0
            with torch.no_grad():
                for e in chosen:
                    out=predict(model,head,bridge,e,mode,variant!='clean')
                    losses.append(float(objective(head,out,e)))
                    pred=out.flatten(2).argmax(-1);ref=e['targets'].flatten(2).argmax(-1)
                    px=torch.stack((pred%48,pred//48),-1).float()
                    rx=torch.stack((ref%48,ref//48),-1).float()
                    d=(px-rx).norm(dim=-1)
                    distances+=d[:,11:17][e['weights'][:,11:17]>0].tolist()
                    separate=(rx[0]-rx[1]).norm(dim=-1)>=8
                    valid=(e['weights'][0]>0)&(e['weights'][1]>0)&separate
                    valid[:11]=False;valid[17:]=False
                    rival=(px-rx.flip(0)).norm(dim=-1)
                    own_closer+=int((d[:,valid]<rival[:,valid]).sum());negatives+=2*int(valid.sum())
            result[group+'_'+variant]=dict(pairs=len(chosen),objective=float(np.mean(losses)),
                lower_weak_peak_distance_heatmap_median=float(np.median(distances)),
                selected_weak_lower_points=len(distances),weak_own_closer=own_closer,
                selected_weak_separated_negatives=negatives,
                weak_own_preference=own_closer/negatives if negatives else None,accuracy=None)
    return result


def train(args):
    cache_cp=verified(args.cache)
    provenance=dict(settings=EXPERIMENT,cache_sha256=digest(args.cache/'progress.json'),mode=args.mode,
        code={n:digest(Path(__file__).with_name(n)) for n in CODE})
    cp=begin(args.output,provenance)
    if cp['status']=='complete':print('Completed early learning verified without optimization');return
    entries=[torch.load(args.cache/f'entry_{i:03d}.pt',weights_only=True) for i in range(32)]
    if any(e['weak_optimization_authorized'] is not True or e['independent_ground_truth'] is not False for e in entries):
        raise ValueError('Separate weak learning scope required')
    selected=[e for e in entries if e['eligible'] and e['split']=='weak_train']
    model,head,bridge=setup(args.root)
    base_hash=fingerprint(model.state_dict());init_hash=learned_fingerprint(head,bridge.adapter)
    buffers={k:v.clone() for k,v in head.named_buffers()}
    parameters=list(head.parameters())+list(bridge.parameters())
    optimizer=torch.optim.AdamW([dict(params=head.parameters(),lr=SETTINGS['head_lr']),
        dict(params=bridge.parameters(),lr=SETTINGS['adapter_lr'])],weight_decay=0.)
    initial=metrics(model,head,bridge,entries,args.mode);history=[]
    if cp['step']:
        saved=torch.load(args.output/f"step_{cp['step']:05d}.pt",weights_only=True)
        if saved['provenance']!=provenance or saved['step']!=cp['step']:raise ValueError('Checkpoint mismatch')
        head.load_state_dict(saved['head'],strict=True);bridge.adapter.load_state_dict(saved['adapter'],strict=True)
        optimizer.load_state_dict(saved['optimizer']);history=saved['history']
    order=sample_order(len(selected),96,SETTINGS['seed']);stop=min(96,cp['step']+args.max_steps)
    for step in range(cp['step'],stop):
        entry=selected[order[step]];occluded=step%2==1
        start=time.perf_counter();optimizer.zero_grad(set_to_none=True)
        output=predict(model,head,bridge,entry,args.mode,occluded)
        loss=objective(head,output,entry,.0005)
        if not torch.isfinite(loss):raise ValueError('Nonfinite early loss')
        loss.backward();norm=torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
        if float(norm)<=0:raise ValueError('Missing training gradient')
        optimizer.step()
        history.append(dict(step=step+1,image_id=entry['image_id'],flip=entry['flip'],
            hard=entry['hard'],synthetic_occlusion=occluded,objective=float(loss.detach()),
            gradient_norm=float(norm),step_ms=1000*(time.perf_counter()-start)))
        if (step+1)%24==0 or step+1==stop:
            name=f'step_{step+1:05d}.pt';save_state(args.output/name,dict(provenance=provenance,step=step+1,
                head=head.state_dict(),adapter=bridge.adapter.state_dict(),optimizer=optimizer.state_dict(),history=history))
            cp['step']=step+1;register(args.output,cp,[name]);print(f'{args.mode}: {step+1}/96 updates',flush=True)
    if fingerprint(model.state_dict())!=base_hash or any(p.grad is not None for p in model.parameters()):
        raise ValueError('Original model changed or received gradients')
    if any(not torch.equal(v,buffers[k]) for k,v in head.named_buffers()):raise ValueError('Frozen head buffers changed')
    if stop==96:
        summary=dict(mode=args.mode,initial=initial,final=metrics(model,head,bridge,entries,args.mode),
            actual_updates=96,trainable_parameters=sum(p.numel() for p in parameters),
            initial_fingerprint=init_hash,final_fingerprint=learned_fingerprint(head,bridge.adapter),
            original_model_unchanged=True,head_buffers_unchanged=True,accuracy=None,
            independent_validation=False,automatic_deployment=False,
            optimizer_step_median_ms=float(np.median([h['step_ms'] for h in history])),
            optimizer_step_p95_ms=float(np.percentile([h['step_ms'] for h in history],95)),
            timing_scope='CPU4 optimizer step only; excludes prefix, evaluation, checkpoint, camera and render')
        atomic_json(args.output/'summary.json',summary);cp['status']='complete';register(args.output,cp,['summary.json'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','train'))
    parser.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--reference',type=Path)
    parser.add_argument('--cache',type=Path)
    parser.add_argument('--mode',choices=MODES,default='early_prompt')
    parser.add_argument('--max-steps',type=int,default=24)
    args=parser.parse_args()
    if not 1<=args.max_steps<=96 or (args.stage=='prepare' and args.reference is None) or (args.stage=='train' and args.cache is None):
        parser.error('Preparation needs reference; training needs cache; max-steps 1..96')
    torch.set_num_threads(4);args.output.mkdir(parents=True,exist_ok=True)
    lock=args.output/'.running.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    try:
        os.write(fd,str(os.getpid()).encode('ascii'));os.close(fd)
        (prepare if args.stage=='prepare' else train)(args)
    finally:lock.unlink()
