"""Matched continued model learning: old 14 frames vs old+4 visible open-guard frames."""
import argparse
import copy
import os
from pathlib import Path
import random
import numpy as np
import torch
from PIL import Image, ImageDraw
import rotation_occlusion_v1 as base
from recovery_probe import read, digest, atomic_json
from buctd_domain import verify, register
from bjj_head_train import save_state, fingerprint
from buctd_core import prepare_inputs
from ai_owner_model import grouped, candidate_peaks
from ai_owner_train import merged
from rotation_occlusion_review_v1 import render

ARMS=('control14','expanded18')
SETTINGS=dict(seed=10031,steps=80,checkpoint_steps=[20,40,80],
    common_start='rotation_occlusion_v1_verified/module_clean/state_080.pt',
    optimizer='fresh AdamW in BOTH arms; previous optimizer state not reused',
    new_data_budget='expanded18 replaces every fourth old input (step%4==2) with a new-frame input; 20/80 updates',
    head_lr=1e-4,module_lr=1e-5,independent_accuracy=None,automatic_deployment=False)


def source_contract(a):
    provenance,rest=base.contract(a)
    seed_options=copy.copy(a);seed_options.output=a.seed_run
    old=verify(a.seed_run/'module_clean',base.train_provenance(seed_options,provenance,'module_clean'))
    if old['step']!=80 or old['status']!='complete':raise ValueError('Incomplete common starting model')
    intake=read(a.new_intake/'intake.json');labels=read(a.new_labels)
    if intake['contract']['license']!='CC BY-NC-SA 4.0' or intake['contract']['independent_ground_truth'] is not False:
        raise ValueError('Unlicensed or promoted intake')
    if digest(a.root/'data/external/vicos_bjj_v1/annotations.json')!=intake['contract']['annotation_sha256']:
        raise ValueError('Changed publisher source')
    for name,sha in intake['files'].items():
        path=(a.new_intake/name).resolve()
        if not path.is_relative_to(a.new_intake.resolve()) or digest(path)!=sha:raise ValueError('Changed acquired frame')
    selected=[f['image_id'] for f in labels['frames']]
    excluded=[f['image_id'] for f in labels['excluded']]
    if len(selected)!=4 or len(excluded)!=2 or set(selected)&set(excluded) or set(selected+excluded)!={r['image'] for r in intake['rows']}:
        raise ValueError('Six raw frames must split into four visible weak and two quarantined')
    base.prior.validate_labels(labels,selected)
    prior_ids={torch.load(a.cache/'cache'/name,weights_only=True)['image_id'] for name in read(a.cache/'prepared.json')['train_files']}
    if prior_ids&set(selected+excluded):raise ValueError('New frames overlap previous data')
    prov=dict(settings=SETTINGS,base_contract=provenance,
        common_checkpoint_sha256=digest(a.seed_run/'module_clean'/old['state_file']),
        intake_sha256=digest(a.new_intake/'intake.json'),labels_sha256=digest(a.new_labels),
        training_code_sha256=digest(Path(__file__)),acquire_code_sha256=digest(Path(__file__).with_name('open_guard_acquire_v1.py')),
        packages=provenance['packages'],new_independent_athlete_groups=0,independent_accuracy=None)
    return prov,intake,labels,rest


def prepare(a):
    prov,intake,labels,_=source_contract(a);folder=a.output/'cache';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'progress.json').exists():
        cp=verify(folder,prov)
        if cp['status']=='complete':print('New cache verified; zero full forwards');return
    else:
        cp=dict(provenance=prov,status='in_progress',completed=[],files={},actual_full_model_forwards=0)
        atomic_json(folder/'progress.json',cp)
    api,official=base.prior.load_official(a);jobs=[]
    for name in read(a.cache/'prepared.json')['train_files']:
        jobs.append(dict(group='old',file=name))
    rows={r['image']:r for r in intake['rows']};options=copy.copy(a);options.intake=a.new_intake
    for label in labels['frames']:
        for flip in (False,True):
            key=f"new_{len(jobs)-28:03d}.pt";jobs.append(dict(group='new',file=key))
            if key in cp['completed']:continue
            rgb,boxes,xy,valid,shape=base.prior.new_pixels(options,rows[label['image_id']],label,flip)
            inputs=prepare_inputs(rgb,boxes,xy,valid,api,'prenet')
            entry=base.prior.target_entry(label,flip,shape,inputs,api)
            entry.update(base.prior.capture(official,inputs[0]));cp['actual_full_model_forwards']+=1
            entry.update(role='licensed_AI_weak_train',weak_train_only=True,upper_only=True,
                image_id=label['image_id'],flip=flip,input_sha256=[base.array_sha(v) for v in inputs[0]],
                centers=torch.tensor(inputs[1]),scales=torch.tensor(inputs[2]),upper_valid=torch.tensor(valid),
                teacher_grouped=grouped(entry['teacher']))
            save_state(folder/key,entry);cp['completed'].append(key);register(folder,cp,[key]);print('cached',key,flush=True)
    cp['status']='complete';atomic_json(folder/'progress.json',cp)
    atomic_json(a.output/'prepared.json',dict(contract=prov,jobs=jobs,training_frames=18,
        old_frames=14,new_frames=4,raw_acquired_frames=6,quarantined_frames=excluded_ids(labels),
        new_sequences_with_frames=3,new_independent_athlete_groups=0,
        new_AI_regions=sum(len(f['points']) for f in labels['frames']),new_pair_inputs=8,
        actual_full_model_forwards=cp['actual_full_model_forwards'],instructional_videos_downloaded=0))


def excluded_ids(labels):return [r['image_id'] for r in labels['excluded']]


def row(a,job):return torch.load((a.cache/'cache' if job['group']=='old' else a.output/'cache')/job['file'],weights_only=True)


def component(a):
    model,api=base.component(a,'module_clean')
    state=torch.load(a.seed_run/'module_clean/state_080.pt',weights_only=True)['learned']
    model.restore(state);return model,api


def schedule(n,seed=10031):
    rng=random.Random(seed);order=[]
    while len(order)<80:
        part=list(range(n));rng.shuffle(part);order.extend(part)
    return order[:80]


def input_order(arm):
    if arm not in ARMS:raise ValueError('Unknown arm')
    old=schedule(28);new=schedule(8,10032);counter=0;out=[]
    for step,index in enumerate(old):
        if arm=='expanded18' and step%4==2:
            index=28+new[counter];counter+=1
        out.append(index)
    return out


def training_prov(a,prov,arm):return dict(contract=prov,cache_sha256=digest(a.output/'cache/progress.json'),arm=arm)


def train(a):
    prov,*_=source_contract(a);verify(a.output/'cache',prov);doc=read(a.output/'prepared.json')
    folder=a.output/a.new_arm;training=training_prov(a,prov,a.new_arm)
    if (folder/'progress.json').exists():
        cp=verify(folder,training)
        if cp['status']=='complete':print('Complete arm verified; zero optimizer updates');return
    else:
        cp=dict(provenance=training,status='in_progress',step=0,files={});atomic_json(folder/'progress.json',cp)
    model,_=component(a);opt=base.optimizer(model,'module_clean');frozen=base.prior.frozen_fingerprint(model)
    initial=dict(head=fingerprint(model.head.state_dict()),module=fingerprint(model.module.state_dict()));history=[]
    if cp['step']:
        state=torch.load(folder/cp['state_file'],weights_only=True);model.restore(state['learned']);opt.load_state_dict(state['optimizer']);history=state['history']
    limit=min(a.limit or 80,80);order=input_order(a.new_arm)
    for step in range(cp['step'],limit):
        index=order[step];entry=row(a,doc['jobs'][index]);parts=base.update(model,opt,entry,'module_clean')
        history.append(dict(step=step+1,input_index=index,image_id=entry['image_id'],group=doc['jobs'][index]['group'],**parts))
        if step+1 in (20,40,80) or step+1==limit:
            if base.prior.frozen_fingerprint(model)!=frozen:raise ValueError('Frozen/BN changed')
            name=f'state_{step+1:03d}.pt';save_state(folder/name,dict(learned=model.learned_state(),optimizer=opt.state_dict(),history=history,step=step+1,provenance=training))
            cp.update(step=step+1,state_file=name,status='complete' if step+1==80 else 'in_progress',
                initial_fingerprints=initial,final_fingerprints=dict(head=fingerprint(model.head.state_dict()),module=fingerprint(model.module.state_dict())),
                frozen_fingerprint=frozen,trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
            register(folder,cp,[name]);print(a.new_arm,step+1,parts,flush=True)


def loaded(a,arm,prov):
    cp=verify(a.output/arm,training_prov(a,prov,arm))
    if cp['status']!='complete' or cp['step']!=80:raise ValueError('Incomplete learning')
    model,api=component(a);model.restore(torch.load(a.output/arm/cp['state_file'],weights_only=True)['learned']);return model,api


def report(a):
    prov,_,labels,rest=source_contract(a);verify(a.output/'cache',prov);doc=read(a.output/'prepared.json');packet=rest[-1]
    fit={};conditions={i:{} for i in base.prior.SETTINGS['external_indices']}
    for arm in ('common_start',*ARMS):
        model,api=component(a) if arm=='common_start' else loaded(a,arm,prov)
        metrics={'old':[],'new':[]}
        with torch.no_grad():
            for job in doc['jobs']:
                entry=row(a,job);_,parts=base.train_loss(model(entry,True),base.prior.gpu_row(entry));metrics[job['group']].append(parts)
            for index in conditions:
                orig=torch.load(a.cache/'cache'/f'eval_{index:03d}_0.pt',weights_only=True)
                flip=torch.load(a.cache/'cache'/f'eval_{index:03d}_1.pt',weights_only=True)
                maps=merged(model(orig,True),model(flip,True)).cpu()
                conditions[index][arm]=candidate_peaks(maps,orig['centers'].numpy(),orig['scales'].numpy(),api[2])
        fit[arm]={group:{k:float(np.mean([m[k] for m in rows])) for k in ('partial_region_mse','teacher_anchor','weak_ownership_margin')} for group,rows in metrics.items()}
        del model;torch.cuda.empty_cache()
    for index,candidates in conditions.items():
        task=packet['tasks'][index]
        atomic_json(a.output/f'external_{index:03d}.json',dict(index=index,conditions=candidates,independent_accuracy=None,measurement_eligible=False,risk_warning=None))
        render(Image.open(task['image']).convert('RGB'),candidates).save(a.output/f'comparison_{index:03d}.jpg',quality=95)
    canvas=Image.new('RGB',(1280,828),'white')
    for i,label in enumerate(labels['frames']):
        im=Image.open(a.new_intake/'inspect'/f"{label['image_id']}_raw.png").convert('RGB');d=ImageDraw.Draw(im)
        for owner,kind,x,y,r in label['points']:
            color='#007d91' if owner==0 else '#c45500';d.ellipse((x-r,y-r,x+r,y+r),outline=color,width=2);d.text((x+r,y),f'{owner}:{kind}',fill=color,stroke_width=1,stroke_fill='white')
        x=(i%2)*640;y=(i//2)*414;canvas.paste(im,(x,y+54));ImageDraw.Draw(canvas).text((x+8,y+8),label['image_id']+' | AI approximate visible regions - NOT GT',fill='black')
    canvas.save(a.output/'new_AI_regions.jpg',quality=95)
    atomic_json(a.output/'summary.json',dict(settings=SETTINGS,training_fit_only=fit,old_frames=14,new_frames=4,
        screened_raw_frames=6,excluded=excluded_ids(labels),new_AI_regions=doc['new_AI_regions'],
        new_independent_athlete_groups=0,main_optimizer_updates={arm:80 for arm in ARMS},
        new_data_updates={'control14':0,'expanded18':20},cache_full_model_forwards=8,
        external_development_frames=6,independent_accuracy=None,default_pipeline_changed=False,risk_warning=None))
    files=[a.output/'summary.json',a.output/'new_AI_regions.jpg',*a.output.glob('external_*.json'),*a.output.glob('comparison_*.jpg')]
    atomic_json(a.output/'report_manifest.json',dict(contract=prov,files={p.name:digest(p) for p in files}));print(fit,flush=True)


def defaults():
    p=base.defaults();p.set_defaults(output=Path('output/open_guard_training_v1'))
    p.add_argument('--seed-run',type=Path,default=Path('D:/Assign/JIUJITSU/data/derived/two_athlete/rotation_occlusion_v1_verified'))
    p.add_argument('--new-intake',type=Path,default=Path('output/open_guard_intake_v1'))
    p.add_argument('--new-labels',type=Path,default=Path(__file__).with_name('open_guard_labels_v1.json'))
    p.add_argument('--new-arm',choices=ARMS,default='control14');return p


if __name__=='__main__':
    p=defaults();a=p.parse_args()
    if a.limit is not None and a.limit<1:p.error('Positive limit required')
    folder=a.output/a.new_arm if a.stage=='train' else a.output;folder.mkdir(parents=True,exist_ok=True)
    lock=folder/'.running.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    try:dict(prepare=prepare,train=train,report=report)[a.stage](a)
    finally:lock.unlink()
