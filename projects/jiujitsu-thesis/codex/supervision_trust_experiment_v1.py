"""Bounded supervision-reliability ablation; no invented negatives or pose labels."""
import os
from pathlib import Path
import numpy as np
import torch
from PIL import Image
import paired_decoder_experiment_v1 as prior
from supervision_trust_v1 import ARMS, SETTINGS, derive, loss, train_role
from buctd_domain import verify, register
from bjj_head_train import save_state, fingerprint
from recovery_probe import read, digest, atomic_json
from ai_owner_model import candidate_peaks
from ai_owner_train import merged
from rotation_occlusion_review_v1 import render


def contract(a):
    original,doc,packet=prior.contract(a)
    verify(a.pair_output/'cache', original)
    cp=verify(a.pair_output/'independent', prior.training_contract(a,original,'independent'))
    if cp['status']!='complete' or cp['step']!=80:
        raise ValueError('Incomplete comparison baseline')
    prov=dict(prior=original, settings=SETTINGS,
        paired_cache_sha256=digest(a.pair_output/'cache/progress.json'),
        previous_control_sha256=digest(a.pair_output/'independent'/cp['state_file']),
        code={name:digest(Path(__file__).with_name(name)) for name in
              ('supervision_trust_v1.py','supervision_trust_experiment_v1.py')})
    return prov,doc,packet


def source(a,index):
    return torch.load(a.pair_output/'cache'/f'train_{index:03d}_clean.pt',weights_only=True)


def prepare(a):
    prov,doc,_=contract(a); folder=a.trust_output/'trust';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'progress.json').exists():
        cp=verify(folder,prov)
        if cp['status']=='complete': print('Trust verified: zero extra RGB forwards');return
        raise ValueError('Incomplete trust preparation: preserve and use another output')
    cp=dict(provenance=prov,status='in_progress',files={},completed=[])
    atomic_json(folder/'progress.json',cp)
    model,_=prior.prior.loaded(a,'fusion_robust',prov['prior']['prior'])
    model.requires_grad_(False); frozen=fingerprint(model.state_dict())
    for index,job in enumerate(doc['jobs']):
        row=source(a,index); train_role(row)
        views=[row['previous_prediction']]
        original=torch.load(a.run/'inputs'/f'train_{index:03d}_clean.pt',weights_only=True)
        for variant in ('noisy','stress'):
            altered=torch.load(a.run/'inputs'/f'train_{index:03d}_{variant}.pt',weights_only=True)
            if (not torch.equal(altered['tensor'][:,:3],original['tensor'][:,:3])
                    or not torch.equal(altered['centers'],original['centers'])
                    or not torch.equal(altered['scales'],original['scales'])
                    or altered['upper_valid'][:,11:].any() or min(altered['upper_valid'].sum(1))<2):
                raise ValueError('Condition perturbation changed RGB/geometry or leaked lower prompts')
            for key in ('targets','mask','teacher_grouped'):
                if not torch.equal(altered[key],original[key]):raise ValueError('Changed weak supervision')
            with torch.inference_mode():views.append(model(altered['tensor'].cuda()).cpu().clone())
        views=torch.stack(views)
        data=derive(views,row)
        data.update(views=views,input_key=f'train_{index:03d}_clean',image_id=row['image_id'],
                    flip=row['flip'],group=job['group'])
        name=f'{index:03d}.pt';save_state(folder/name,data)
        cp['completed'].append(name); register(folder,cp,[name])
        print(f'Trust {index+1}/36',flush=True)
    if fingerprint(model.state_dict())!=frozen:raise ValueError('Frozen encoder or BN changed')
    cp.update(status='complete',full_RGB_forwards=72,frozen_fingerprint=frozen)
    atomic_json(folder/'progress.json',cp)
    atomic_json(a.trust_output/'preregistration.json',dict(contract=prov,
        main_updates={arm:80 for arm in ARMS},training_frames=18,training_inputs=36,
        new_expert_labels=0,automatic_deployment=False,temporal_training=False,
        final_step_fixed=80,selection_from_development=False))


def row(a,index):
    original=source(a,index)
    trust=torch.load(a.trust_output/'trust'/f'{index:03d}.pt',weights_only=True)
    if trust['input_key']!=f'train_{index:03d}_clean' or trust['image_id']!=original['image_id'] or trust['flip']!=original['flip']:
        raise ValueError('Misassociated trust input')
    train_role(trust)
    original.update({k:trust[k] for k in ('anchor_trust','supervision_trust','point_weights')})
    return original


def gpu(data):
    train_role(data)
    result=prior.gpu(data)
    result.update({k:data[k].cuda() for k in ('anchor_trust','supervision_trust','point_weights')})
    return result


def update(model,opt,data,arm):
    entry=gpu(data);opt.zero_grad(set_to_none=True)
    maps=model(*(entry[k] for k in ('features','peer','coverage','base')))
    total,parts=loss(maps,entry,arm);total.backward()
    peer_grad=float(model.adapter[0].weight.grad[:,48:96].norm())
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    if not torch.isfinite(total) or not torch.isfinite(norm):raise ValueError('Nonfinite optimization')
    opt.step()
    return dict(loss=float(total.detach()),gradient_norm=float(norm),peer_block_gradient_norm=peer_grad,**parts)


def training_contract(a,prov,arm):
    return dict(contract=prov,trust_sha256=digest(a.trust_output/'trust/progress.json'),arm=arm)


def train(a,arm):
    prov,_,_=contract(a);verify(a.trust_output/'trust',prov)
    folder=a.trust_output/arm;folder.mkdir(parents=True,exist_ok=True)
    tc=training_contract(a,prov,arm)
    if (folder/'progress.json').exists():
        cp=verify(folder,tc)
        if cp['status']=='complete':print(f'{arm}: zero additional updates');return
    else:
        cp=dict(provenance=tc,status='in_progress',step=0,files={});atomic_json(folder/'progress.json',cp)
    model=prior.decoder(a,'independent')
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=0.)
    initial=fingerprint(model.state_dict());history=[]
    if cp['step']:
        saved=torch.load(folder/cp['state_file'],weights_only=True)
        model.load_state_dict(saved['learned']);opt.load_state_dict(saved['optimizer']);history=list(saved['history'])
    order=prior.prior.focus.prior.input_order('expanded18');limit=min(a.limit or 80,80)
    for step in range(cp['step'],limit):
        index=order[step];history.append(dict(step=step+1,input_index=index,**update(model,opt,row(a,index),arm)))
        if step+1 in SETTINGS['checkpoints'] or step+1==limit:
            name=f'state_{step+1:03d}.pt'
            save_state(folder/name,dict(learned=model.state_dict(),optimizer=opt.state_dict(),history=history,step=step+1))
            cp.update(step=step+1,state_file=name,status='complete' if step+1==80 else 'in_progress',
                initial_fingerprint=initial,final_fingerprint=fingerprint(model.state_dict()),parameters=28034)
            register(folder,cp,[name]);print(f'{arm}: {step+1}/80',flush=True)


def report(a):
    prov,doc,_=contract(a);verify(a.trust_output/'trust',prov)
    prepared=read(a.pair_output/'prepared.json');all_maps={};fit={};points={c['key']:{} for c in prepared['cases']}
    api=prior.prior.focus.prior.base.prior.vendor_api(a.vendor,a.runtime,'prenet')
    for arm in ('initial',*ARMS):
        model=prior.decoder(a,'independent').eval()
        if arm!='initial':
            cp=verify(a.trust_output/arm,training_contract(a,prov,arm))
            if cp['status']!='complete' or cp['step']!=80:raise ValueError('Incomplete training')
            model.load_state_dict(torch.load(a.trust_output/arm/cp['state_file'],weights_only=True)['learned'])
        records={g:[] for g in ('old','new')}
        with torch.inference_mode():
            for index,job in enumerate(doc['jobs']):
                data=row(a,index);maps=prior.predict(model,data)
                _,parts=loss(maps,data,'control' if arm=='initial' else arm)
                parts.update(prior.prompt.contrast(maps,data['points']));records[job['group']].append(parts)
                all_maps[f'{arm}/train_{index:03d}']=maps
            for case in prepared['cases']:
                key=case['key'];data=[torch.load(a.pair_output/'cache'/f'{key}_clean_{flip}.pt',weights_only=True) for flip in (0,1)]
                maps=merged(prior.predict(model,data[0]),prior.predict(model,data[1]))
                all_maps[f'{arm}/{key}']=maps
                points[key][arm]=candidate_peaks(maps,data[0]['centers'].numpy(),data[0]['scales'].numpy(),api[2])
        fit[arm]={g:dict(**prior.metrics(items),effective_teacher_anchor=float(np.mean([v['effective_teacher_anchor'] for v in items])),
                         retained_anchor_mass=float(np.mean([v['retained_anchor_mass'] for v in items]))) for g,items in records.items()}
        del model;torch.cuda.empty_cache()
    baseline=torch.load(a.pair_output/'report_maps.pt',weights_only=True)
    for key,maps in all_maps.items():
        if key.startswith('control/') and not torch.equal(maps,baseline[key.replace('control/','independent/')]):
            raise ValueError('Control maps do not reproduce previous independent baseline')
    for case in prepared['cases']:
        key=case['key']
        atomic_json(a.trust_output/f'{key}.json',dict(conditions=points[key],identity_verified=False,
            measurement_eligible=False,independent_accuracy=None,risk_warning=None))
        render(Image.open(case['image']).convert('RGB'),{**points[key],'original RGB / no prediction':[]}).save(a.trust_output/f'{key}.jpg',quality=95)
    weights=torch.cat([torch.load(a.trust_output/'trust'/f'{i:03d}.pt',weights_only=True)['point_weights'] for i in range(36)])
    save_state(a.trust_output/'report_maps.pt',all_maps)
    atomic_json(a.trust_output/'summary.json',dict(settings=SETTINGS,weak_training_fit_only=fit,
        main_optimizer_updates=320,preparation_full_RGB_forwards=72,cached_report_decoder_calls=260,
        point_weight_min=float(weights.min()),point_weight_max=float(weights.max()),point_weight_mean=float(weights.mean()),
        point_exposures=len(weights),control_maps_exact_previous=True,new_negative_labels=0,
        operating_pipeline_changed=False,independent_accuracy=None,risk_warning=None,maps_fingerprint=fingerprint(all_maps)))
    files=[a.trust_output/'summary.json',a.trust_output/'report_maps.pt',a.trust_output/'preregistration.json',
           *a.trust_output.glob('old_*.json'),*a.trust_output.glob('demo_*.json'),*a.trust_output.glob('*.jpg')]
    atomic_json(a.trust_output/'report_manifest.json',dict(contract=prov,files={p.name:digest(p) for p in files}))
    print(fit,flush=True)


def defaults():
    parser=prior.defaults()
    parser.set_defaults(pair_output=Path('D:/Assign/JIUJITSU/data/derived/two_athlete/paired_decoder_v1'))
    parser.add_argument('--trust-output',type=Path,default=Path('output/supervision_trust_v1'))
    parser.add_argument('--trust-stage',choices=('prepare','train','report','all'),default='all')
    parser.add_argument('--trust-arm',choices=ARMS,default='control')
    return parser


if __name__=='__main__':
    a=defaults().parse_args();torch.set_num_threads(4)
    if a.limit is not None and a.limit<1:raise ValueError('Positive update limit required')
    a.trust_output.mkdir(parents=True,exist_ok=True)
    lock=a.trust_output/'.running.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    try:
        if a.trust_stage=='all':
            prepare(a)
            for arm in ARMS:train(a,arm)
            report(a)
        elif a.trust_stage=='prepare':prepare(a)
        elif a.trust_stage=='train':train(a,a.trust_arm)
        else:report(a)
    finally:lock.unlink()
