"""Bounded side-free AI-region ownership adaptation on licensed frozen features."""
import argparse
import copy
import hashlib
import os
from pathlib import Path
import random
import shutil
import torch
import numpy as np
from PIL import Image,ImageDraw

from ai_owner_data import base_contract,validate_seed,prepare_entry,gpu_entry
from ai_owner_model import OwnerHead,SETTINGS,sidefree_loss,grouped,candidate_peaks
from buctd_domain import verify,register,seed,source as original_source
from buctd_core import vendor_api,verify_weight,WEIGHTS
from bjj_head_train import fingerprint,save_state
from recovery_probe import atomic_json,digest,read
from two_only_refine import image

CODE=('ai_owner_train.py','ai_owner_data.py','ai_owner_model.py','ai_owner_inspect.py','ai_owner_seed_v1.json')
ARMS=('AI_regions','AI_ownership')


def contract(args):
    original=copy.copy(args);original.output=args.domain
    packet,old_contract=original_source(original)
    pairs,cp,base=base_contract(args.root,args.domain)
    if cp['provenance']['contract']!=old_contract:
        raise ValueError('Frozen feature contract no longer matches original inputs')
    if verify_weight(args.models/WEIGHTS['prenet'][0],'prenet')!=base['model_sha256']:
        raise ValueError('Changed official base model')
    annotation=read(args.labels);summary=validate_seed(annotation)
    return packet,pairs,dict(base=base,labels_sha256=digest(args.labels),settings=SETTINGS,
        code={n:digest(Path(__file__).with_name(n)) for n in CODE},
        original_cache_code=dict(old_contract['code']),label_summary=summary,
        independent_ground_truth=False,local_noncommercial_only=True,automatic_deployment=False)


def order():
    rng=random.Random(SETTINGS['seed']);result=[]
    while len(result)<SETTINGS['steps']:
        block=list(range(16));rng.shuffle(block);result+=block
    return result[:SETTINGS['steps']]


def prepared(args,prov):
    doc=read(args.output/'prepared.json')
    if doc['contract']!=prov:raise ValueError('Changed AI data/code; use new output')
    for n,expected in read(args.output/'prepared_manifest.json')['files'].items():
        p=(args.output/n).resolve()
        if not p.is_relative_to(args.output.resolve()) or digest(p)!=expected:
            raise ValueError('Changed prepared AI region artifact')
    if len(doc['entries'])!=16:raise ValueError('Expected eight paired frames and their mirrored inputs')
    return doc


def prepare(args):
    _,pairs,prov=contract(args)
    if (args.output/'prepared.json').exists():
        prepared(args,prov);print('Prepared AI data verified; zero new model loads/forwards');return
    api=vendor_api(args.vendor,args.runtime,'prenet')
    annotations=read(args.labels)
    rows={r['image_id']:r for r in annotations['frames']}
    entries=[]
    (args.output/'data').mkdir(parents=True,exist_ok=True)
    point_count=rank_count=0
    for index,pair in enumerate(pairs):
        if pair['image_id'] not in rows:continue
        for flip in (False,True):
            key=f'train_{index*2+int(flip):03d}.pt'
            old=torch.load(args.domain/'cache'/key,weights_only=True)
            entry=prepare_entry(pair,rows[pair['image_id']],flip,old,api)
            name=f'data/input_{len(entries):03d}.pt'
            entry['old_cache_key']=key
            save_state(args.output/name,entry)
            point_count+=len(entry['points']);rank_count+=sum(p['ranking_eligible'] for p in entry['points'])
            entries.append(dict(file=name,old_cache_key=key,image_id=pair['image_id'],flip=flip))
    doc=dict(contract=prov,entries=entries,augmented_AI_regions=point_count,
        augmented_ranking_eligible_regions=rank_count,training_frames=8,augmented_pair_inputs=16,
        side='unknown',clinical_angles=None,independent_accuracy=None,
        new_feature_extractor_forwards=0,no_Youtube_candidate_optimizer_data=True)
    atomic_json(args.output/'prepared.json',doc)
    shutil.copyfile(args.labels,args.output/'labels_snapshot.json')
    files=[args.output/'prepared.json',args.output/'labels_snapshot.json',*list((args.output/'data').glob('*.pt'))]
    atomic_json(args.output/'prepared_manifest.json',dict(files={p.relative_to(args.output).as_posix():digest(p) for p in files}))
    print(f'Prepared 8 frames / 16 paired inputs, {point_count} augmented AI regions, {rank_count} eligible ranking points; new backbone forwards=0',flush=True)


def new_head(args):
    base=torch.nn.Conv2d(48,17,1)
    base.load_state_dict(torch.load(args.domain/'cache/base_final_layer.pt',weights_only=True),strict=True)
    return OwnerHead(base).cuda()


def load_data(args,doc):
    data=[]
    for plan in doc['entries']:
        e=torch.load(args.output/plan['file'],weights_only=True)
        old=torch.load(args.domain/'cache'/plan['old_cache_key'],weights_only=True)
        if e['image_id']!=plan['image_id'] or e['flip']!=plan['flip'] or e['old_cache_key']!=plan['old_cache_key']:
            raise ValueError('Prepared cache plan differs')
        data.append((e,old))
    return data


def optimizer(head):
    return torch.optim.AdamW(head.adapter.parameters(),lr=SETTINGS['adapter_lr'],weight_decay=0.)


def update(head,opt,e,old,ownership):
    row=gpu_entry(e,old);opt.zero_grad(set_to_none=True)
    loss,parts=sidefree_loss(head(row['features']),row,ownership)
    loss.backward();norm=torch.nn.utils.clip_grad_norm_(head.adapter.parameters(),SETTINGS['grad_clip'])
    if not torch.isfinite(loss) or not torch.isfinite(norm):raise ValueError('Nonfinite side-free update')
    opt.step()
    return dict(loss=float(loss.detach()),gradient_norm=float(norm),**parts)


def train(args):
    _,_,prov=contract(args);doc=prepared(args,prov)
    training_prov=dict(contract=prov,prepared_sha256=digest(args.output/'prepared_manifest.json'),arm=args.arm)
    folder=args.output/args.arm
    if (folder/'progress.json').exists():
        cp=verify(folder,training_prov)
        if cp['status']=='complete':print('Complete AI ownership training verified; zero model loads/optimizer updates');return
    else:
        cp=dict(provenance=training_prov,status='in_progress',step=0,files={},state_file=None)
        atomic_json(folder/'progress.json',cp)
    seed();head=new_head(args);opt=optimizer(head)
    initial=fingerprint(head.state_dict());base_hash=fingerprint(head.base.state_dict());history=[]
    if cp['step']:
        saved=torch.load(folder/cp['state_file'],weights_only=True)
        if saved['provenance']!=training_prov or saved['step']!=cp['step']:raise ValueError('Changed checkpoint')
        head.load_state_dict(saved['head'],strict=True);opt.load_state_dict(saved['optimizer']);history=saved['history']
    data=load_data(args,doc);schedule=order();limit=min(args.limit or SETTINGS['steps'],SETTINGS['steps'])
    for step in range(cp['step'],limit):
        idx=schedule[step];e,old=data[idx]
        parts=update(head,opt,e,old,args.arm=='AI_ownership')
        history.append(dict(step=step+1,input_index=idx,image_id=e['image_id'],flip=e['flip'],**parts))
        if (step+1)%SETTINGS['checkpoint_every']==0 or step+1==limit:
            n=f'state_{step+1:03d}.pt'
            save_state(folder/n,dict(provenance=training_prov,step=step+1,head=head.state_dict(),optimizer=opt.state_dict(),history=history))
            cp.update(step=step+1,state_file=n,status='complete' if step+1==SETTINGS['steps'] else 'in_progress',
                initial_fingerprint=initial,final_fingerprint=fingerprint(head.state_dict()),
                frozen_base_fingerprint=base_hash,trainable_parameters=sum(p.numel() for p in head.parameters() if p.requires_grad))
            register(folder,cp,[n]);print(f'{args.arm}: {step+1}/120 loss={parts["loss"]:.6f}',flush=True)
    if fingerprint(head.base.state_dict())!=base_hash:raise ValueError('Original copied base convolution changed')
    if cp['status']=='complete' and cp['final_fingerprint']==initial:raise ValueError('No actual trainable weight change')


def loaded_heads(args):
    heads={}
    for arm in ARMS:
        cp=verify(args.output/arm)
        if cp['status']!='complete' or cp['step']!=120:raise ValueError('Incomplete comparison arm')
        head=new_head(args).eval();state=torch.load(args.output/arm/cp['state_file'],weights_only=True)
        head.load_state_dict(state['head'],strict=True);heads[arm]=head
    return heads


def merged(hm,flipped):
    back=flipped.flip(-1).clone();back[:,:,:,1:]=back.clone()[:,:,:,0:-1]
    return (hm+back)*.5


def comparison(rgb,conditions):
    out=Image.new('RGB',(1920,414),'white')
    for i,(name,points) in enumerate(conditions.items()):
        pic=Image.fromarray(rgb.copy());draw=ImageDraw.Draw(pic)
        for p in points:
            x,y=p['xy'];color='#007d91' if p['owner']==0 else '#c45500'
            draw.ellipse((x-4,y-4,x+4,y+4),outline=color,width=2)
            draw.text((x+4,y),f"{p['owner']}:{p['kind'][0]}",fill=color,stroke_width=1,stroke_fill='white')
        out.paste(pic,(i*640,54));d=ImageDraw.Draw(out)
        d.text((i*640+8,8),name,fill='black');d.text((i*640+8,28),'unordered candidates / side unknown / NOT injury or accuracy labels',fill='black')
    return out


def report(args):
    packet,_,prov=contract(args);doc=prepared(args,prov);seed();api=vendor_api(args.vendor,args.runtime,'prenet')
    heads=loaded_heads(args);data=load_data(args,doc)
    metrics={k:[] for k in ('frozen_grouped',*ARMS)};component_calls=0
    with torch.inference_mode():
        for e,old in data:
            row=gpu_entry(e,old)
            metrics['frozen_grouped'].append(sidefree_loss(row['teacher_grouped'],row,True)[1])
            for arm,head in heads.items():
                metrics[arm].append(sidefree_loss(head(row['features']),row,True)[1]);component_calls+=1
        for task in packet['tasks']:
            if not task['slots']:continue
            old=torch.load(args.domain/'cache'/f'eval_{task["index"]:03d}.pt',weights_only=True)
            if old['role']!='external_development':raise ValueError('Wrong development cache role')
            conditions={'frozen_grouped':candidate_peaks(merged(grouped(old['teacher']),grouped(old['flipped_teacher'])),old['centers'].numpy(),old['scales'].numpy(),api[2])}
            for arm,head in heads.items():
                hm=head(old['features'].cuda());flipped=head(old['flipped_features'].cuda());component_calls+=2
                conditions[arm]=candidate_peaks(merged(hm,flipped),old['centers'].numpy(),old['scales'].numpy(),api[2])
            atomic_json(args.output/f'external_{task["index"]:03d}.json',dict(task_index=task['index'],clip=task['clip'],frame=task['frame'],image_sha256=task['image_sha256'],
                track_ids=[s['track_id'] for s in task['slots']],conditions=conditions,
                independent_accuracy=None,measurement_eligible=False,risk_warning=None))
            if task['index'] in (2,23):
                comparison(cv2_rgb(image(task)),conditions).save(args.output/f'comparison_{task["index"]:03d}.jpg',quality=95)
    weak={arm:{key:float(np.mean([m[key] for m in rows])) for key in ('partial_region_mse','teacher_anchor','weak_ownership_margin')} for arm,rows in metrics.items()}
    summary=dict(label_summary=prov['label_summary'],augmented_inputs=16,
        optimizer_updates={a:120 for a in ARMS},new_backbone_forwards=0,reused_previous_feature_cache=True,
        report_head_component_calls=component_calls,training_fit_only=weak,
        external_development_pairs=38,external_source_previously_used_and_AI_annotated=True,
        independent_accuracy=None,independent_athlete_groups_verified=False,
        default_pipeline_changed=False,clinical_angles=None,risk_warning=None,
        output_is_COCO17=False,output_is_sidefree_candidate_evidence=True)
    atomic_json(args.output/'summary.json',summary)
    files=[args.output/'summary.json',*args.output.glob('external_*.json'),*args.output.glob('comparison_*.jpg')]
    atomic_json(args.output/'report_manifest.json',dict(contract=prov,
        training_progress_sha256={a:digest(args.output/a/'progress.json') for a in ARMS},
        files={p.name:digest(p) for p in files}))
    print(summary,flush=True)


def cv2_rgb(bgr):
    import cv2
    return cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)


def defaults():
    p=argparse.ArgumentParser(description=__doc__);common=Path('D:/Assign/JIUJITSU/data/derived/two_athlete')
    p.add_argument('--stage',choices=('prepare','train','report'),required=True)
    p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--domain',type=Path,default=common/'buctd_domain_v2')
    p.add_argument('--source',type=Path,default=common/'two_only_refine_v1')
    p.add_argument('--compare',type=Path,default=common/'buctd_compare_v2')
    p.add_argument('--vendor',type=Path,default=common/'vendor/BUCTD')
    p.add_argument('--runtime',type=Path,default=common/'runtime/buctd_v1')
    p.add_argument('--models',type=Path,default=common/'models/buctd_v1')
    p.add_argument('--labels',type=Path,default=Path(__file__).with_name('ai_owner_seed_v1.json'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--arm',choices=ARMS,default='AI_regions');p.add_argument('--limit',type=int)
    return p


if __name__=='__main__':
    parser=defaults();a=parser.parse_args()
    if a.limit is not None and a.limit<1:parser.error('limit must be positive')
    folder=a.output/a.arm if a.stage=='train' else a.output
    folder.mkdir(parents=True,exist_ok=True);lock=folder/'.running.lock'
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    try:dict(prepare=prepare,train=train,report=report)[a.stage](a)
    finally:lock.unlink()
