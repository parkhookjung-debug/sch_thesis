"""Bounded paired decoder learning on licensed weak regions and frozen RGB features."""
import os
from pathlib import Path
import numpy as np
import torch
from PIL import Image
import upper_robust_v1 as prior
import upper_prompt_diagnostic_v1 as prompt
from paired_decoder_v1 import ARMS,SETTINGS,PairDecoder,image_geometry,align_peers,RuntimeHead
from buctd_domain import verify,register,seed
from bjj_head_train import save_state,fingerprint
from ai_owner_model import grouped,candidate_peaks
from ai_owner_train import merged
from recovery_probe import read,digest,atomic_json
from rotation_occlusion_review_v1 import render


def contract(a):
    previous,doc,packet=prior.contract(a)
    verify(a.run/'inputs',previous)
    cp=verify(a.run/'fusion_robust',prior.training_prov(a,previous,'fusion_robust'))
    return dict(prior=previous,settings=SETTINGS,
        input_manifest_sha256=digest(a.run/'inputs/progress.json'),
        checkpoint_sha256=digest(a.run/'fusion_robust'/cp['state_file']),
        code={n:digest(Path(__file__).with_name(n)) for n in ('paired_decoder_v1.py','paired_decoder_experiment_v1.py')},
        prompt_code_sha256=digest(Path(prompt.__file__)),packages=previous['packages']),doc,packet


def plan(a,doc,packet):
    jobs=[dict(key=f'train_{i:03d}_clean',group=j['group'],role='licensed_AI_weak_train',flip=False) for i,j in enumerate(doc['jobs'])]
    cases=prompt.cases(a,packet)
    jobs += [dict(key=f'{key}_clean_{flip}',role='development_only',case=key,flip=bool(flip))
        for key,*_ in cases for flip in (0,1)]
    return jobs,cases


def capture(model,row,api,development_flip=False):
    if row['upper_valid'][:,11:].any() or min(row['upper_valid'].sum(1))<2:
        raise ValueError('Lower prompt leakage or missing upper conditions')
    found={}
    def features(m,args):found['features']=args[0].detach().cpu().clone()
    def base(m,args,out):found['base']=grouped(out).detach().cpu().clone()
    h=model.final_layer.register_forward_pre_hook(features)
    b=model.final_layer.base.register_forward_hook(base)
    try:
        with torch.inference_mode():prediction=model(row['tensor'].cuda()).cpu().clone()
    finally:h.remove();b.remove()
    geometry=image_geometry(row['centers'].numpy(),row['scales'].numpy(),api[2],development_flip)
    with torch.inference_mode():peer,coverage=align_peers(found['features'].cuda(),geometry)
    found.update(peer=peer.cpu().clone(),coverage=coverage.cpu().clone(),geometry=torch.tensor(geometry),
        previous_prediction=prediction,input_sha256=row['input_sha256'])
    for k in ('role','weak_train_only','independent_ground_truth','points','targets','mask','teacher_grouped','image_id','flip','centers','scales'):
        if k in row:found[k]=row[k]
    return found


def prepare(a):
    prov,doc,packet=contract(a);folder=a.pair_output/'cache';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'progress.json').exists():
        if verify(folder,prov)['status']=='complete':print('52 frozen paired features verified; zero new full forwards');return
        raise ValueError('Incomplete cache; use a separate experiment output')
    jobs,cases=plan(a,doc,packet)
    cp=dict(provenance=prov,status='in_progress',files={},completed=[]);atomic_json(folder/'progress.json',cp)
    model,api=prior.loaded(a,'fusion_robust',prov['prior'])
    for p in model.parameters():p.requires_grad_(False)
    frozen=fingerprint(model.state_dict())
    initial={k:v.detach().cpu().clone() for k,v in model.final_layer.adapter.state_dict().items()}
    save_state(folder/'initial.pt',initial);register(folder,cp,['initial.pt'])
    first=PairDecoder('independent',initial).cuda().eval();second=PairDecoder('paired',initial).cuda().eval()
    if fingerprint(first.state_dict())!=fingerprint(second.state_dict()):raise ValueError('Different initialization')
    initial_error=0.;different_crops=0
    for job in jobs:
        row=torch.load(a.run/'inputs'/f"{job['key']}.pt",weights_only=True)
        if job['role']=='licensed_AI_weak_train' and (not torch.equal(row['tensor'][0,:3],row['tensor'][1,:3]) or not torch.equal(row['centers'][0],row['centers'][1]) or not torch.equal(row['scales'][0],row['scales'][1])):
            raise ValueError('Weak ranking assumes the same training crop')
        data=capture(model,row,api,job['role']=='development_only' and job['flip'])
        with torch.inference_mode():
            args=[data[k].cuda() for k in ('features','peer','coverage','base')]
            p0=first(*args);p1=second(*args)
            if not torch.equal(p0,p1):raise ValueError('Arm initial predictions differ')
            error=float((p0.cpu()-data['previous_prediction']).abs().max());initial_error=max(error,initial_error)
        if error>SETTINGS['initial_legacy_map_max_tolerance']:raise ValueError('Initial widened convolution differs beyond registered FP32 tolerance')
        different_crops+=int(not torch.equal(data['geometry'][0],data['geometry'][1]))
        data['role']=job['role'];data['group']=job.get('group','development')
        name=f"{job['key']}.pt";save_state(folder/name,data);cp['completed'].append(name);register(folder,cp,[name])
        print(f"Captured {len(cp['completed'])}/52 {job['key']}",flush=True)
    if fingerprint(model.state_dict())!=frozen:raise ValueError('Frozen network or BN changed during capture')
    cp.update(status='complete',full_RGB_forwards=52,frozen_fingerprint=frozen,
        initial_arm_predictions_exact=True,initial_legacy_max_error=initial_error,
        different_crop_inputs=different_crops);atomic_json(folder/'progress.json',cp)
    atomic_json(a.pair_output/'prepared.json',dict(contract=prov,jobs=jobs,
        cases=[dict(key=key,image=path) for key,path,*_ in cases],
        training_frames=18,new_expert_labels=0,automatic_deployment=False,
        final_step_fixed=80,selection_from_development=False))


def decoder(a,arm):
    seed()
    torch.manual_seed(SETTINGS['seed'])
    initial=torch.load(a.pair_output/'cache/initial.pt',weights_only=True)
    model=PairDecoder(arm,initial).cuda().train()
    if sum(p.numel() for p in model.parameters())!=SETTINGS['trainable_parameters']:raise ValueError('Wrong parameter budget')
    return model


def training_contract(a,prov,arm):
    return dict(contract=prov,cache_sha256=digest(a.pair_output/'cache/progress.json'),arm=arm)


def gpu(row):
    if row.get('role')!='licensed_AI_weak_train' or row.get('weak_train_only') is not True or row.get('independent_ground_truth') is not False:
        raise ValueError('Only licensed partial AI-weak TRAIN may optimize')
    data=prior.focus.prior.base.prior.gpu_row(row)
    data.update({k:row[k].cuda() for k in ('features','peer','coverage','base')})
    return data


def update(model,opt,row):
    data=gpu(row);opt.zero_grad(set_to_none=True)
    prediction=model(*(data[k] for k in ('features','peer','coverage','base')))
    loss,parts=prior.focus.prior.base.train_loss(prediction,data);loss.backward()
    peer_grad=float(model.adapter[0].weight.grad[:,48:96].norm())
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),SETTINGS['grad_clip'])
    if not torch.isfinite(loss) or not torch.isfinite(norm):raise ValueError('Nonfinite optimization')
    opt.step();return dict(loss=float(loss.detach()),gradient_norm=float(norm),peer_block_gradient_norm=peer_grad,**parts)


def train(a,arm):
    prov,_,_=contract(a);verify(a.pair_output/'cache',prov)
    folder=a.pair_output/arm;folder.mkdir(parents=True,exist_ok=True)
    tc=training_contract(a,prov,arm)
    if (folder/'progress.json').exists():
        cp=verify(folder,tc)
        if cp['status']=='complete':print(f'{arm}: zero additional updates');return
    else:
        cp=dict(provenance=tc,status='in_progress',step=0,files={});atomic_json(folder/'progress.json',cp)
    model=decoder(a,arm);opt=torch.optim.AdamW(model.parameters(),lr=SETTINGS['learning_rate'],weight_decay=0.)
    initial=fingerprint(model.state_dict());history=[]
    if cp['step']:
        saved=torch.load(folder/cp['state_file'],weights_only=True)
        model.load_state_dict(saved['learned']);opt.load_state_dict(saved['optimizer']);history=list(saved['history'])
    order=prior.focus.prior.input_order('expanded18');limit=min(a.limit or 80,80)
    for step in range(cp['step'],limit):
        index=order[step];row=torch.load(a.pair_output/'cache'/f'train_{index:03d}_clean.pt',weights_only=True)
        history.append(dict(step=step+1,input_index=index,**update(model,opt,row)))
        if step+1 in SETTINGS['checkpoints'] or step+1==limit:
            name=f'state_{step+1:03d}.pt'
            save_state(folder/name,dict(learned=model.state_dict(),optimizer=opt.state_dict(),history=history,step=step+1))
            cp.update(step=step+1,state_file=name,status='complete' if step+1==80 else 'in_progress',
                initial_fingerprint=initial,final_fingerprint=fingerprint(model.state_dict()),parameters=28034)
            register(folder,cp,[name]);print(f'{arm}: {step+1}/80',flush=True)


def predict(model,row):
    return model(*(row[k].cuda() for k in ('features','peer','coverage','base'))).cpu()


def report(a):
    prov,doc,packet=contract(a);verify(a.pair_output/'cache',prov)
    prepared=read(a.pair_output/'prepared.json');fit={};points={key['key']:{} for key in prepared['cases']};all_maps={}
    api=prior.focus.prior.base.prior.vendor_api(a.vendor,a.runtime,'prenet')
    for arm in ('initial',*ARMS):
        model=decoder(a,arm if arm!='initial' else 'independent').eval()
        if arm!='initial':
            cp=verify(a.pair_output/arm,training_contract(a,prov,arm))
            if cp['status']!='complete' or cp['step']!=80:raise ValueError('Incomplete decoder')
            model.load_state_dict(torch.load(a.pair_output/arm/cp['state_file'],weights_only=True)['learned'])
        records={g:[] for g in ('old','new')};peer_effect=[]
        with torch.inference_mode():
            for index,job in enumerate(doc['jobs']):
                row=torch.load(a.pair_output/'cache'/f'train_{index:03d}_clean.pt',weights_only=True)
                maps=predict(model,row);_,parts=prior.focus.prior.base.train_loss(maps,row)
                parts.update(prompt.contrast(maps,row['points']));records[job['group']].append(parts)
                if arm in ARMS:
                    neutral=dict(row);neutral['peer']=row['features']*row['coverage']
                    peer_effect.append(float((predict(model,neutral)-maps).square().mean().sqrt()))
                all_maps[f'{arm}/train_{index:03d}']=maps
            for case in prepared['cases']:
                key=case['key'];rows=[torch.load(a.pair_output/'cache'/f'{key}_clean_{flip}.pt',weights_only=True) for flip in (0,1)]
                maps=merged(predict(model,rows[0]),predict(model,rows[1]))
                all_maps[f'{arm}/{key}']=maps
                points[key][arm]=candidate_peaks(maps,rows[0]['centers'].numpy(),rows[0]['scales'].numpy(),api[2])
        fit[arm]={g:metrics(rows) for g,rows in records.items()}
        fit[arm]['peer_replaced_by_own_RMS']=float(np.mean(peer_effect)) if peer_effect else None
        del model;torch.cuda.empty_cache()
    for case in prepared['cases']:
        key=case['key']
        atomic_json(a.pair_output/f'{key}.json',dict(conditions=points[key],identity_verified=False,
            measurement_eligible=False,independent_accuracy=None,risk_warning=None))
        render(Image.open(case['image']).convert('RGB'),{**points[key],'original RGB / no prediction':[]}).save(a.pair_output/f'{key}.jpg',quality=95)
    save_state(a.pair_output/'report_maps.pt',all_maps)
    atomic_json(a.pair_output/'summary.json',dict(settings=SETTINGS,weak_training_fit_only=fit,
        main_optimizer_updates=160,feature_cache_full_RGB_forwards=52,report_full_RGB_forwards=0,
        cached_decoder_report_calls=228,independent_accuracy=None,risk_warning=None,operating_pipeline_changed=False,
        maps_fingerprint=fingerprint(all_maps)))
    files=[a.pair_output/'summary.json',a.pair_output/'report_maps.pt',a.pair_output/'prepared.json',
        *a.pair_output.glob('old_*.json'),*a.pair_output.glob('demo_*.json'),*a.pair_output.glob('*.jpg')]
    atomic_json(a.pair_output/'report_manifest.json',dict(contract=prov,files={p.name:digest(p) for p in files}))
    print(fit,flush=True)


def metrics(records):
    values=[v for r in records for v in r['values']]
    return dict(**{k:float(np.mean([r[k] for r in records])) for k in ('partial_region_mse','teacher_anchor','weak_ownership_margin')},
        eligible_weak_point_exposures=len(values),weak_signed_contrast_mean=float(np.mean(values)),
        weak_positive_contrast_exposures=sum(v>0 for v in values),not_independent_accuracy=True)


def defaults():
    p=prior.defaults();p.set_defaults(run=Path('D:/Assign/JIUJITSU/data/derived/two_athlete/upper_robust_v1'))
    p.add_argument('--pair-output',type=Path,default=Path('output/paired_decoder_v1'))
    p.add_argument('--pair-stage',choices=('prepare','train','report','all'),default='all')
    p.add_argument('--pair-arm',choices=ARMS,default='independent');return p


if __name__=='__main__':
    a=defaults().parse_args();torch.set_num_threads(4)
    if a.limit is not None and a.limit<1:raise ValueError('Positive step limit required')
    a.pair_output.mkdir(parents=True,exist_ok=True)
    lock=a.pair_output/'.running.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    try:
        if a.pair_stage=='all':
            prepare(a)
            for arm in ARMS:train(a,arm)
            report(a)
        elif a.pair_stage=='prepare':prepare(a)
        elif a.pair_stage=='train':train(a,a.pair_arm)
        else:report(a)
    finally:lock.unlink()
