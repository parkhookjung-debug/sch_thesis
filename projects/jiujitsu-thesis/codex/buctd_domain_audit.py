"""Recompute all weak inputs/targets and learned head outputs; replay a resume segment."""
import argparse
import hashlib
from pathlib import Path
import random

import cv2
import numpy as np
import torch
from bjj_head_train import fingerprint
from recovery_probe import atomic_json,digest,read
from buctd_core import condition_points,prepare_inputs,verify_weight,WEIGHTS,vendor_api
from buctd_domain import source,verify,seed,new_head,gpu_entry,ARMS
from buctd_domain_data import select_pairs,training_pixels,target_generator,crop_targets
from buctd_domain_model import weak_loss,decode_pair,SETTINGS
from buctd_experiment import diagnosis
from two_only_refine import image


def require(test,message):
    if not test:
        raise ValueError(message)


def expected_order():
    rng=random.Random(SETTINGS['seed']);order=[]
    while len(order)<SETTINGS['steps']:
        block=list(range(32));rng.shuffle(block);order+=block
    return order[:SETTINGS['steps']]


def validate_history(history,entries,steps):
    require(len(history)==steps,'History does not cover actual updates')
    for i,row in enumerate(history):
        idx=expected_order()[i]
        require(row['step']==i+1 and row['training_entry_index']==idx,'Changed fixed training order')
        require(row['image_id']==entries[idx]['image_id'] and row['flip']==entries[idx]['flip'],'Optimizer sample mismatch')
        require(np.isfinite(row['loss']) and np.isfinite(row['gradient_norm']),'Nonfinite training receipt')


def run(args):
    packet,contract=source(args)
    cache=args.output/'cache'
    cp=verify(cache)
    require(cp['status']=='complete' and cp['provenance']['contract']==contract,'Cache contract mismatch')
    prepared=read(args.output/'prepared.json')
    pairs,pub=select_pairs(args.root)
    require(pairs==prepared['pairs'] and pub==prepared['publisher_source'],'Changed original publisher screening')
    weight_path=args.models/WEIGHTS['prenet'][0]
    require(verify_weight(weight_path,'prenet')==cp['provenance']['model_sha256'],'Official weight mismatch')
    weights=torch.load(weight_path,map_location='cpu',weights_only=True)
    require(fingerprint(weights)==cp['frozen_model_fingerprint'],'Frozen base model fingerprint mismatch')
    final={n.removeprefix('final_layer.'):v for n,v in weights.items() if n.startswith('final_layer.')}
    saved_base=torch.load(cache/'base_final_layer.pt',weights_only=True)
    require(fingerprint(saved_base)==fingerprint(final),'Cached original final head changed')
    del weights
    seed()
    api=vendor_api(args.vendor,args.runtime,'prenet')
    generate=target_generator(args.vendor,api)
    original=torch.nn.Conv2d(48,17,1).cuda().eval()
    original.load_state_dict(saved_base,strict=True)
    train_entries=[]
    eval_entries={}
    head_calls=0
    max_teacher_delta=0.
    expected=[f'train_{i:03d}' for i in range(32)]+[f'eval_{t["index"]:03d}' for t in packet['tasks'] if t['slots']]
    require(cp['completed']==expected and cp['actual_model_forwards']==108,'Changed cache budget or prefix')
    with torch.inference_mode():
        for item in cp['provenance']['plan']:
            e=torch.load(cache/(item['key']+'.pt'),weights_only=True)
            if item['role']=='weak_train':
                pair=pairs[item['pair_index']]
                rgb,boxes,xy,valid,condition=training_pixels(pair,item['flip'])
                inp=prepare_inputs(rgb,boxes,xy,condition,api,'prenet')
                targets,mask=crop_targets(xy,valid,inp,api,generate)
                require(e['role']=='weak_train' and e['weak_train_only'] is True,'Wrong optimizer role')
                require(np.array_equal(e['targets'].numpy(),targets) and np.array_equal(e['weights'].numpy(),mask),'Weak target does not reproduce')
                require(e['condition_valid']==condition.tolist() and not condition[:,11:].any(),'Lower target leaked into condition')
                require(e['boxes']==boxes.tolist() and np.array_equal(boxes[0],boxes[1]),'Training RGB crop not shared')
                require(e['natural_visibility_known'] is False and e['independent_ground_truth'] is False,'Weak targets called visible GT')
                train_entries.append(e)
            else:
                task=packet['tasks'][item['task_index']]
                rgb=cv2.cvtColor(image(task),cv2.COLOR_BGR2RGB)
                xy,condition=condition_points(task,'rtmo_upper',None)
                boxes=np.asarray([s['detector_box'] for s in task['slots']])
                inp=prepare_inputs(rgb,boxes,xy,condition,api,'prenet')
                require(e['role']=='external_development' and e['weak_train_only'] is False and 'targets' not in e and 'weights' not in e,'External sample contains training targets')
                eval_entries[task['index']]=e
            require(e['condition_xy']==xy.tolist() and e['condition_valid']==condition.tolist(),'Condition changed')
            require(e['input_sha256']==[hashlib.sha256(v.tobytes()).hexdigest() for v in inp[0]],'Actual input hashes differ')
            require(e['rgb_tensor_sha256']==[hashlib.sha256(v[:3].tobytes()).hexdigest() for v in inp[0]],'RGB hash mismatch')
            delta=float((original(e['features'].cuda()).cpu()-e['teacher']).abs().max());head_calls+=1
            max_teacher_delta=max(max_teacher_delta,delta)
            if e['role']=='external_development':
                delta=float((original(e['flipped_features'].cuda()).cpu()-e['flipped_teacher']).abs().max());head_calls+=1
                max_teacher_delta=max(max_teacher_delta,delta)
            require(max_teacher_delta<1e-5,'Cached features and official head disagree')
    require(len(train_entries)==32 and len(eval_entries)==38,'Sample roles differ')
    require(not {e['source_image_sha256'] for e in train_entries}&{e['source_image_sha256'] for e in eval_entries.values()},'Exact-image leakage')
    manifest=read(args.output/'report_manifest.json')
    require(manifest['source_contract']==contract and manifest['cache_sha256']==digest(cache/'progress.json'),'Changed report provenance')
    for n,sha in manifest['files'].items():
        require(digest(args.output/n)==sha,'Changed report artifact')
    summary=read(args.output/'summary.json')
    heads={}
    weak_metrics={}
    for arm in ARMS:
        folder=args.output/arm
        p=verify(folder)
        require(p['status']=='complete' and p['step']==120 and manifest['training_sha256'][arm]==digest(folder/'progress.json'),'Training checkpoint changed')
        require(p['provenance']['cache_sha256']==digest(cache/'progress.json') and p['provenance']['contract']==contract,'Wrong training cache')
        state=torch.load(folder/p['state_file'],map_location='cpu',weights_only=True)
        validate_history(state['history'],train_entries,120)
        require(fingerprint(state['head'])==p['final_head_fingerprint'] and p['final_head_fingerprint']!=p['initial_head_fingerprint'],'No actual parameter update')
        require(all(int(s['step'])==120 for s in state['optimizer']['state'].values()),'Optimizer counters differ')
        head=new_head(cache).eval();head.load_state_dict(state['head'],strict=True);heads[arm]=head
        metrics=[]
        with torch.inference_mode():
            for e in train_entries:
                row=gpu_entry(e)
                b=weak_loss(row['teacher'],row,arm=='weak_ownership')[1]
                a=weak_loss(head(row['features']),row,arm=='weak_ownership')[1];head_calls+=1
                metrics.append((b,a))
        weak_metrics[arm]={n:dict(before=float(np.mean([b[n] for b,_ in metrics])),after=float(np.mean([a[n] for _,a in metrics])))
            for n in ('supervised','anchor','weak_ownership_margin_loss')}
    require(weak_metrics==summary['weak_train'],'Weak train metrics do not reproduce')
    with torch.inference_mode():
        for i,e in eval_entries.items():
            task=packet['tasks'][i]
            r=read(args.output/f'evaluation_{i:03d}.json')
            require(r['identity_verified'] is False and r['measurement_eligible'] is False and r['independent_accuracy'] is None and r['risk_warning'] is None,'Unverified prediction promoted')
            predictions={'frozen_prenet':(e['teacher'].numpy(),e['flipped_teacher'].numpy())}
            for arm,head in heads.items():
                predictions[arm]=(head(e['features'].cuda()).cpu().numpy(),head(e['flipped_features'].cuda()).cpu().numpy());head_calls+=2
            for arm,(h,f) in predictions.items():
                xy,peak=decode_pair(h,f,api,e['centers'].numpy(),e['scales'].numpy())
                pred=r['conditions'][arm]
                require(np.array_equal(xy,np.asarray(pred['xy'])) and np.array_equal(peak[...,0],np.asarray(pred['heatmap_peak'])),'Adapted head outputs differ')
                require(pred['diagnostics']==diagnosis(pred,task),'Changed diagnostic')
    # Replay 20 already-completed updates in a disposable head, never rewriting trained arms.
    replay_head=new_head(cache)
    optimizer=torch.optim.AdamW([dict(params=replay_head.base.parameters(),lr=SETTINGS['head_lr']),
        dict(params=replay_head.adapter.parameters(),lr=SETTINGS['adapter_lr'])],weight_decay=0.)
    state20=torch.load(args.output/'weak_pose/state_020.pt',map_location='cpu',weights_only=True)
    replay_head.load_state_dict(state20['head'],strict=True);optimizer.load_state_dict(state20['optimizer'])
    for step in range(20,40):
        e=gpu_entry(train_entries[expected_order()[step]])
        optimizer.zero_grad(set_to_none=True)
        loss,_=weak_loss(replay_head(e['features']),e,False)
        loss.backward();torch.nn.utils.clip_grad_norm_(replay_head.parameters(),SETTINGS['grad_clip']);optimizer.step();head_calls+=1
    expected40=torch.load(args.output/'weak_pose/state_040.pt',map_location='cpu',weights_only=True)
    replay_delta=max(float((v.detach().cpu()-expected40['head'][n]).abs().max()) for n,v in replay_head.state_dict().items())
    require(replay_delta==0.,'Resume replay differs from recorded step40')
    # Revalidate protected original data/models after all audit/replay operations.
    source(args)
    result=dict(training_updates_main=240,additional_disposable_resume_updates=20,
        frozen_cache_base_forwards=108,audit_new_base_forwards=0,audit_head_forwards=head_calls,
        all_70_input_and_target_contracts_recomputed=True,all_38_external_predictions_reproduced=True,
        max_cached_teacher_delta=max_teacher_delta,resume_parameter_delta=replay_delta,
        optimizer_used_only_16_publisher_images=True,independent_accuracy=None,
        default_pipeline_changed=False,original_models_and_reviewer_heads_unchanged=True,
        summary_sha256=digest(args.output/'summary.json'),audit_code_sha256=digest(Path(__file__)))
    args.audit_output.mkdir(parents=True,exist_ok=True)
    atomic_json(args.audit_output/'audit.json',result)
    print(result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    common=Path('D:/Assign/JIUJITSU/data/derived/two_athlete')
    p.add_argument('--source',type=Path,default=common/'two_only_refine_v1')
    p.add_argument('--compare',type=Path,default=common/'buctd_compare_v2')
    p.add_argument('--vendor',type=Path,default=common/'vendor/BUCTD')
    p.add_argument('--runtime',type=Path,default=common/'runtime/buctd_v1')
    p.add_argument('--models',type=Path,default=common/'models/buctd_v1')
    p.add_argument('--output',type=Path,default=Path('output/buctd_domain_v2'))
    p.add_argument('--audit-output',type=Path,default=Path('output/buctd_domain_audit_v1'))
    run(p.parse_args())
