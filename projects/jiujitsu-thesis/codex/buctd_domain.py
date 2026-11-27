"""Resumable weak BJJ adaptation of an upper-conditioned preNet residual head."""
import argparse
import copy
import hashlib
import importlib.metadata
import os
from pathlib import Path
import random
import shutil

import cv2
import numpy as np
import torch
from PIL import Image,ImageDraw

from bjj_head_train import fingerprint,save_state
from recovery_probe import atomic_json,digest,read
from buctd_core import WEIGHTS,verify_weight,vendor_api,prepare_inputs,condition_points
from buctd_experiment import source_contract,picture,diagnosis
from buctd_domain_data import select_pairs,training_pixels,target_generator,crop_targets
from buctd_domain_model import DomainHead,weak_loss,decode_pair,SETTINGS
from two_only_refine import image

CODE=('buctd_domain.py','buctd_domain_data.py','buctd_domain_model.py')
ARMS=('weak_pose','weak_ownership')


def source(args):
    packet,base=source_contract(args)
    if read(args.compare/'source_contract.json')!=base:
        raise ValueError('Changed external comparison source')
    if digest(args.output/'screen_snapshot.json')!=read(args.output/'prepared.json')['scope_sha256']:
        raise ValueError('Changed two-person training screen snapshot')
    for name,sha in read(args.output/'prepared.json')['publisher_source'].items():
        path=dict(packet_sha256=args.root/'data/external/vicos_bjj_v1/expansion_v1/progress.json',
            review_sha256=args.root/'config/weak_expansion_review_v2.json',
            scope_sha256=args.root/'config/weak_training_scope_v1.json')[name]
        if digest(path)!=sha:
            raise ValueError('Changed publisher source/review/scope')
    scope=read(args.root/'config/weak_training_scope_v1.json')
    if scope['local_only'] is not True or scope['automatic_deployment'] is not False or scope['independent_ground_truth'] is not False:
        raise ValueError('Weak local research scope changed')
    return packet,dict(base=base,prepared_sha256=digest(args.output/'prepared.json'),settings=SETTINGS,
        code={n:digest(Path(__file__).with_name(n)) for n in CODE},
        dependency_code={n:digest(Path(__file__).with_name(n)) for n in (
            'publisher_weak_data.py','bjj_head_train.py','bjj_training_data.py','training_readiness.py',
            'public_bjj_prepare.py','vicos_expansion.py','expanded_weak_train.py','weak_adaptation.py')})


def verify(folder,provenance=None):
    cp=read(folder/'progress.json')
    if provenance is not None and cp['provenance']!=provenance:
        raise ValueError('Changed training/cache contract; use a new output')
    for name,version in cp['provenance'].get('packages',{}).items():
        if importlib.metadata.version(name)!=version:
            raise ValueError('Changed cache/optimizer runtime package')
    for n,sha in cp['files'].items():
        p=(folder/n).resolve()
        if not p.is_relative_to(folder.resolve()) or digest(p)!=sha:
            raise ValueError('Changed cached/trained artifact: '+n)
    return cp


def register(folder,cp,names):
    cp['files'].update({n:digest(folder/n) for n in names})
    atomic_json(folder/'progress.json',cp)


def seed():
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    torch.manual_seed(SETTINGS['seed'])
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)


def prepare(args):
    # Retain the old data quality gate; this route is explicitly weak, not reviewed_bjj.
    scope=read(args.root/'config/weak_training_scope_v1.json')
    from weak_adaptation import validate_scope
    validate_scope(scope)
    pairs,provenance=select_pairs(args.root)
    screen=read(args.screen)
    if screen['image_ids']!=[p['image_id'] for p in pairs] or screen['raw_two_person_no_referee_reviewed'] is not True or screen['independent_ground_truth'] is not False:
        raise ValueError('Two-person weak training scope not screened')
    value=dict(publisher_source=provenance,scope_sha256=digest(args.screen),pairs=pairs,
        dataset_kind='publisher_weak_bjj_domain_adaptation',expert_joint_gt=False,
        split='all_unresolved_publisher_subject_pool_is_weak_train_only',
        external_evaluation='two previously used development clips; no independent test accuracy',
        no_test_optimizer_data=True,training_updates=0)
    path=args.output/'prepared.json'
    if path.exists() and read(path)!=value:
        raise ValueError('Prepared data changed')
    atomic_json(path,value)
    shutil.copyfile(args.screen,args.output/'screen_snapshot.json')
    for n in CODE:
        shutil.copyfile(Path(__file__).with_name(n),args.output/n)
    print('Prepared 16 weak training images, 32 people; no human GT or optimizer',flush=True)


def cache(args):
    packet,contract=source(args)
    path=args.models/WEIGHTS['prenet'][0]
    model_sha=verify_weight(path,'prenet')
    pairs=read(args.output/'prepared.json')['pairs']
    plan=[dict(key=f'train_{i:03d}',role='weak_train',pair_index=i//2,flip=bool(i%2)) for i in range(32)]
    plan += [dict(key=f'eval_{t["index"]:03d}',role='external_development',task_index=t['index'])
             for t in packet['tasks'] if t['slots']]
    prov=dict(contract=contract,model_sha256=model_sha,plan=plan,
        packages={n:importlib.metadata.version(n) for n in ('torch','torchvision','numpy','opencv-python')},
        runtime_python={str(p.relative_to(args.runtime)):digest(p) for p in sorted(args.runtime.rglob('*.py'))},
        train_forward_per_pair=1,external_forward_per_pair=2,
        precision='float32, TF32 off, deterministic',test_used_for_optimization=False)
    folder=args.output/'cache'
    if (folder/'progress.json').exists():
        cp=verify(folder,prov)
        if cp['status']=='complete':
            print('Complete cache verified: zero model loads/forwards',flush=True)
            return
    else:
        cp=dict(provenance=prov,completed=[],files={},actual_model_forwards=0,status='in_progress')
        atomic_json(folder/'progress.json',cp)
    if cp['completed']!=[p['key'] for p in plan[:len(cp['completed'])]]:
        raise ValueError('Cache prefix changed')
    seed()
    api=vendor_api(args.vendor,args.runtime,'prenet')
    generate=target_generator(args.vendor,api)
    model=api[4].get_pose_net(api[0],is_train=False)
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
    model=model.cuda().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    captured=[]
    def capture(m,inp):
        captured.append(inp[0].detach().cpu().clone())
    hook=model.final_layer.register_forward_pre_hook(capture)
    original=fingerprint(model.state_dict())
    base_path='base_final_layer.pt'
    if base_path not in cp['files']:
        save_state(folder/base_path,{k:v.detach().cpu() for k,v in model.final_layer.state_dict().items()})
        register(folder,cp,[base_path])
    limit=min(args.limit or len(plan),len(plan))
    for index in range(len(cp['completed']),limit):
        item=plan[index]
        if item['role']=='weak_train':
            pair=pairs[item['pair_index']]
            rgb,boxes,xy,valid,condition=training_pixels(pair,item['flip'])
            inputs=prepare_inputs(rgb,boxes,xy,condition,api,'prenet')
            target,weights=crop_targets(xy,valid,inputs,api,generate)
            entry=dict(role='weak_train',image_id=pair['image_id'],flip=item['flip'],
                source_image_sha256=pair['image_sha256'],condition_xy=xy.tolist(),condition_valid=condition.tolist(),
                boxes=boxes.tolist(),targets=torch.from_numpy(target),weights=torch.from_numpy(weights),
                natural_visibility_known=False,identity_verified=False,independent_ground_truth=False)
        else:
            task=packet['tasks'][item['task_index']]
            rgb=cv2.cvtColor(image(task),cv2.COLOR_BGR2RGB)
            xy,condition=condition_points(task,'rtmo_upper',None)
            boxes=np.asarray([s['detector_box'] for s in task['slots']])
            inputs=prepare_inputs(rgb,boxes,xy,condition,api,'prenet')
            entry=dict(role='external_development',task_index=task['index'],
                source_image_sha256=task['image_sha256'],condition_xy=xy.tolist(),condition_valid=condition.tolist(),boxes=boxes.tolist(),
                centers=torch.from_numpy(inputs[1]),scales=torch.from_numpy(inputs[2]),
                identity_verified=False,independent_ground_truth=False)
        captured.clear()
        x=torch.from_numpy(inputs[0]).cuda()
        with torch.inference_mode():
            teacher=model(x).cpu()
            if item['role']=='external_development':
                cond=api[2].flip_hm(x[:,3:],api[1],torch.from_numpy(inputs[3]),torch.from_numpy(inputs[4])).cuda()
                flipped=model(torch.cat([x[:,:3].flip(3),cond],1)).cpu()
        if len(captured)!=(1 if item['role']=='weak_train' else 2) or captured[0].shape!=(2,48,96,72):
            raise ValueError('Unexpected actual preNet feature hook')
        entry.update(features=captured[0],teacher=teacher,
            input_sha256=[hashlib.sha256(v.tobytes()).hexdigest() for v in inputs[0]],
            rgb_tensor_sha256=[hashlib.sha256(v[:3].tobytes()).hexdigest() for v in inputs[0]],
            model_forwards=len(captured),weak_train_only=item['role']=='weak_train')
        if item['role']=='external_development':
            entry.update(flipped_features=captured[1],flipped_teacher=flipped)
            pred,scores=decode_pair(teacher.numpy(),flipped.numpy(),api,inputs[1],inputs[2])
            reference=read(args.compare/'prenet'/f'frame_{task["index"]:03d}.json')['conditions']['rtmo_upper']
            if not np.array_equal(pred,np.asarray(reference['xy'])) or not np.array_equal(scores[...,0],np.asarray(reference['heatmap_peak'])):
                raise ValueError('Frozen external baseline differs from prior recorded upper condition')
        n=item['key']+'.pt'
        save_state(folder/n,entry)
        cp['completed'].append(item['key'])
        cp['actual_model_forwards']+=len(captured)
        cp['status']='complete' if len(cp['completed'])==len(plan) else 'in_progress'
        cp['frozen_model_fingerprint']=original
        register(folder,cp,[n])
        print(f'Cached {index+1}/{len(plan)} {item["key"]}',flush=True)
    hook.remove()
    if fingerprint(model.state_dict())!=original:
        raise ValueError('Frozen feature model changed during caching')


def new_head(folder):
    base=torch.nn.Conv2d(48,17,1)
    base.load_state_dict(torch.load(folder/'base_final_layer.pt',weights_only=True),strict=True)
    return DomainHead(base).cuda()


def entries(folder,cp):
    return [torch.load(folder/(n+'.pt'),weights_only=True) for n in cp['completed'] if n.startswith('train_')]


def gpu_entry(entry):
    if entry['role']!='weak_train' or not entry['weak_train_only']:
        raise ValueError('External evaluation data cannot enter optimizer')
    return {k:entry[k].cuda() for k in ('features','targets','weights','teacher')}


def train(args):
    _,contract=source(args)
    cp_cache=verify(args.output/'cache')
    if cp_cache['status']!='complete' or cp_cache['actual_model_forwards']!=108 or cp_cache['provenance']['contract']!=contract:
        raise ValueError('Matching complete frozen cache required')
    prov=dict(contract=contract,cache_sha256=digest(args.output/'cache/progress.json'),arm=args.arm,settings=SETTINGS)
    folder=args.output/args.arm
    if (folder/'progress.json').exists():
        cp=verify(folder,prov)
        if cp['status']=='complete':
            print('Complete domain training verified: zero new optimizer steps',flush=True)
            return
    else:
        cp=dict(provenance=prov,status='in_progress',step=0,files={},state_file=None)
        atomic_json(folder/'progress.json',cp)
    seed()
    head=new_head(args.output/'cache')
    initial=fingerprint(head.state_dict())
    optimizer=torch.optim.AdamW([dict(params=head.base.parameters(),lr=SETTINGS['head_lr']),
        dict(params=head.adapter.parameters(),lr=SETTINGS['adapter_lr'])],weight_decay=0.)
    data=entries(args.output/'cache',cp_cache)
    if len(data)!=32 or any(e['role']!='weak_train' for e in data):
        raise ValueError('Training set not isolated')
    order=[]
    rng=random.Random(SETTINGS['seed'])
    while len(order)<SETTINGS['steps']:
        block=list(range(len(data)))
        rng.shuffle(block);order+=block
    order=order[:SETTINGS['steps']]
    history=[]
    if cp['step']:
        saved=torch.load(folder/cp['state_file'],weights_only=True)
        if saved['provenance']!=prov or saved['step']!=cp['step'] or len(saved['history'])!=cp['step']:
            raise ValueError('Optimizer checkpoint contract changed')
        head.load_state_dict(saved['head'],strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        history=saved['history']
    limit=min(args.limit or SETTINGS['steps'],SETTINGS['steps'])
    for step in range(cp['step'],limit):
        row=gpu_entry(data[order[step]])
        head.train()
        optimizer.zero_grad(set_to_none=True)
        loss,parts=weak_loss(head(row['features']),row,args.arm=='weak_ownership')
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(head.parameters(),SETTINGS['grad_clip'])
        if not torch.isfinite(loss) or not torch.isfinite(norm):
            raise ValueError('Non-finite domain update')
        optimizer.step()
        history.append(dict(step=step+1,training_entry_index=order[step],image_id=data[order[step]]['image_id'],
            flip=data[order[step]]['flip'],loss=float(loss.detach()),gradient_norm=float(norm),**parts))
        if (step+1)%SETTINGS['checkpoint_every']==0 or step+1==limit:
            n=f'state_{step+1:03d}.pt'
            save_state(folder/n,dict(provenance=prov,step=step+1,head=head.state_dict(),
                optimizer=optimizer.state_dict(),history=history,initial_head_fingerprint=initial))
            cp.update(step=step+1,state_file=n,status='complete' if step+1==SETTINGS['steps'] else 'in_progress',
                initial_head_fingerprint=initial,final_head_fingerprint=fingerprint(head.state_dict()),
                trainable_parameters=sum(p.numel() for p in head.parameters()),optimizer_image_ids=sorted(set(e['image_id'] for e in data)))
            register(folder,cp,[n])
            print(f'{args.arm}: {step+1}/{SETTINGS["steps"]} optimizer steps; weak loss {float(loss):.6f}',flush=True)
    if cp['status']=='complete' and cp['final_head_fingerprint']==initial:
        raise ValueError('Training claimed but weights did not change')


def report(args):
    packet,contract=source(args)
    cache_cp=verify(args.output/'cache')
    if cache_cp['status']!='complete' or cache_cp['provenance']['contract']!=contract:
        raise ValueError('Changed evaluation cache')
    seed()
    api=vendor_api(args.vendor,args.runtime,'prenet')
    heads={}
    for arm in ARMS:
        cp=verify(args.output/arm)
        if cp['status']!='complete' or cp['step']!=120 or cp['provenance']['cache_sha256']!=digest(args.output/'cache/progress.json'):
            raise ValueError('Incomplete arm or cache changed')
        heads[arm]=new_head(args.output/'cache').eval()
        saved=torch.load(args.output/arm/cp['state_file'],weights_only=True)
        heads[arm].load_state_dict(saved['head'],strict=True)
    train_data=entries(args.output/'cache',cache_cp)
    summary=dict(training_images=16,training_person_samples=32,augmented_pair_inputs=32,
        optimizer_steps={a:120 for a in ARMS},cache_model_forwards=108,
        training_signals='publisher automatic poses, quality-screened weak targets, not expert GT',
        external_pairs=38,independent_accuracy=None,athlete_disjoint_verified=False,
        external_clips_previously_used_for_development=True,default_pipeline_changed=False,risk_warning=None,
        weak_train={},external_descriptive={},training_code_sha256={n:digest(Path(__file__).with_name(n)) for n in CODE})
    with torch.inference_mode():
        for arm,head in heads.items():
            metrics=[]
            for e in train_data:
                row=gpu_entry(e)
                baseparts=weak_loss(row['teacher'],row,arm=='weak_ownership')[1]
                parts=weak_loss(head(row['features']),row,arm=='weak_ownership')[1]
                metrics.append((baseparts,parts))
            summary['weak_train'][arm]={n:dict(before=float(np.mean([b[n] for b,_ in metrics])),
                after=float(np.mean([p[n] for _,p in metrics]))) for n in ('supervised','anchor','weak_ownership_margin_loss')}
        for task in packet['tasks']:
            i=task['index']
            row=dict(index=i,clip=task['clip'],frame=task['frame'],image_sha256=task['image_sha256'],
                boxes=[s['detector_box'] for s in task['slots']],track_ids=[s['track_id'] for s in task['slots']],
                conditions={},identity_verified=False,measurement_eligible=False,independent_accuracy=None,risk_warning=None)
            if not task['slots']:
                row['status']='no_current_pair_withheld'
            else:
                e=torch.load(args.output/'cache'/f'eval_{i:03d}.pt',weights_only=True)
                x,f=e['features'].cuda(),e['flipped_features'].cuda()
                predictions={'frozen_prenet':(e['teacher'].numpy(),e['flipped_teacher'].numpy())}
                predictions.update({arm:(head(x).cpu().numpy(),head(f).cpu().numpy()) for arm,head in heads.items()})
                for arm,(hm,flip) in predictions.items():
                    xy,peaks=decode_pair(hm,flip,api,e['centers'].numpy(),e['scales'].numpy())
                    pred=dict(xy=xy.tolist(),heatmap_peak=peaks[...,0].tolist(),heatmap_peak_is_probability=False,
                        identity_verified=False,measurement_eligible=False,independent_accuracy=None,risk_warning=None)
                    pred['diagnostics']=diagnosis(pred,task)
                    row['conditions'][arm]=pred
                if i%21 in (2,10,18):
                    pmpose=read(args.source/'baseline'/f'frame_{i:03d}.json')['conditions']['no_mask']
                    picture(cv2.cvtColor(image(task),cv2.COLOR_BGR2RGB),row,pmpose,'weak_domain').save(args.output/f'compare_{i:03d}.jpg',quality=95)
            atomic_json(args.output/f'evaluation_{i:03d}.json',row)
    for clip in ('gym_seated','gym_inverted'):
        rows=[read(args.output/f'evaluation_{t["index"]:03d}.json') for t in packet['tasks'] if t['clip']==clip and t['slots']]
        summary['external_descriptive'][clip]={}
        for arm in ('frozen_prenet',*ARMS):
            ds=[r['conditions'][arm]['diagnostics'] for r in rows]
            shifts=[np.linalg.norm(np.asarray(r['conditions'][arm]['xy'])[:,13:17]-np.asarray(r['conditions']['frozen_prenet']['xy'])[:,13:17],axis=2).mean() for r in rows]
            summary['external_descriptive'][clip][arm]=dict(knee_near_predicted_head=sum(d['knee_within_20px_predicted_head'] for d in ds),
                near_same_named_lower=sum(d['near_same_named_lower'] for d in ds),
                median_own_upper_px=float(np.median([v for d in ds for v in d['upper_own_px']])),
                in_image_lower=sum(d['in_image_lower'] for d in ds),
                mean_lower_change_from_frozen_px=float(np.mean(shifts)),independent_accuracy=None)
    atomic_json(args.output/'summary.json',summary)
    result_files=[args.output/'summary.json',*args.output.glob('evaluation_*.json'),*args.output.glob('compare_*.jpg')]
    atomic_json(args.output/'report_manifest.json',dict(source_contract=contract,
        cache_sha256=digest(args.output/'cache/progress.json'),
        training_sha256={a:digest(args.output/a/'progress.json') for a in ARMS},
        files={p.name:digest(p) for p in sorted(result_files)},independent_accuracy=None))
    print(summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['prepare','cache','train','report'],required=True)
    p.add_argument('--arm',choices=ARMS,default='weak_pose')
    p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    common=Path('D:/Assign/JIUJITSU/data/derived/two_athlete')
    p.add_argument('--source',type=Path,default=common/'two_only_refine_v1')
    p.add_argument('--compare',type=Path,default=common/'buctd_compare_v2')
    p.add_argument('--vendor',type=Path,default=common/'vendor/BUCTD')
    p.add_argument('--runtime',type=Path,default=common/'runtime/buctd_v1')
    p.add_argument('--models',type=Path,default=common/'models/buctd_v1')
    p.add_argument('--screen',type=Path,default=Path('buctd_domain_scope_v1.json'))
    p.add_argument('--output',type=Path,default=Path('output/buctd_domain_v1'))
    p.add_argument('--limit',type=int)
    args=p.parse_args()
    if args.limit is not None and args.limit<1:
        p.error('limit must be positive')
    folder=args.output/('cache' if args.stage=='cache' else args.arm) if args.stage in ('cache','train') else args.output
    folder.mkdir(parents=True,exist_ok=True)
    lock=folder/'.running.lock'
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    try:
        os.close(fd)
        dict(prepare=prepare,cache=cache,train=train,report=report)[args.stage](args)
    finally:
        lock.unlink()
