"""Full-RGB early conditional-fusion learning, clean vs noisy upper prompts."""
import copy
import os
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw
import heatmap_focus_v1 as focus
from buctd_core import prepare_inputs, condition_points
from recovery_probe import read, digest, atomic_json
from buctd_domain import verify, register
from bjj_head_train import save_state, fingerprint
from ai_owner_model import OwnerHead, candidate_peaks
from ai_owner_train import merged
from rotation_occlusion_review_v1 import render

ARMS = ('fusion_clean', 'fusion_robust')
SETTINGS = dict(seed=10031, steps=80, checkpoints=[20, 40, 80],
    trainable='cond_preNet[0] Conv only and residual head adapter; all other parameters and BN frozen',
    cond_lr=1e-5, head_lr=1e-4, grad_clip=1.,
    common_start='heatmap_focus_v1/mse/state_080.pt, official conditional preNet unchanged',
    schedule='same expanded18 order; robust odd zero-based updates use jitter+partial upper miss',
    train_jitter_px=8., stress_jitter_px=12., minimum_upper_per_owner=2,
    corruption='upper 0..10 only; no lower coordinates, identity swaps, or invented missing athlete',
    independent_accuracy=None, automatic_deployment=False,
    reference='https://arxiv.org/html/2306.07879#S3',
    paper_scope='B.5 jitter/miss motivation, NOT empirical error-distribution or full paper reproduction')


def corrupt(xy, valid, index, stress=False):
    xy = np.asarray(xy, float).copy(); valid = np.asarray(valid, bool).copy()
    if xy.shape != (2,17,2) or valid.shape != (2,17) or not np.isfinite(xy).all() or valid[:,11:].any():
        raise ValueError('Finite paired upper-only prompts required')
    if min(valid.sum(1)) < 2:
        raise ValueError('Cannot invent missing upper identity')
    rng = np.random.default_rng((21031 if stress else 11031)+index)
    jitter = 12. if stress else 8.
    dropped = []
    for owner in range(2):
        indices = np.flatnonzero(valid[owner])
        xy[owner, indices] += rng.uniform(-jitter, jitter, (len(indices),2))
        xy[owner, indices, 0] = np.clip(xy[owner, indices, 0], 0, 639)
        xy[owner, indices, 1] = np.clip(xy[owner, indices, 1], 0, 359)
        candidates = [j for j in (5,7,9,6,8,10) if valid[owner,j]]
        rng.shuffle(candidates)
        count = min(2 if stress else 1, len(candidates), len(indices)-2)
        for j in candidates[:count]:
            valid[owner,j] = False; dropped.append([owner,j])
    return xy, valid, dict(jitter_bound_px=jitter, dropped_upper=dropped,
        lower_prompt_used=False, image_occlusion=False, identity_swap=False, stress=stress)


def contract(a):
    previous, doc, packet = focus.contract(a)
    cp = verify(a.experiment/'mse', focus.train_prov(a, previous, 'mse'))
    if cp['status'] != 'complete': raise ValueError('Incomplete common starting model')
    prov = dict(settings=SETTINGS, prior_contract=previous,
        common_checkpoint_sha256=digest(a.experiment/'mse'/cp['state_file']),
        code_sha256=digest(Path(__file__)), packages=previous['packages'])
    return prov, doc, packet


def component(a):
    api, model = focus.prior.base.prior.load_official(a)
    state = torch.load(a.experiment/'mse/state_080.pt', weights_only=True)['learned']
    model.stage4[-1].load_state_dict(state['module'], strict=True)
    model.final_layer = OwnerHead(model.final_layer).cuda()
    model.final_layer.load_state_dict(state['head'], strict=True)
    for parameter in model.parameters(): parameter.requires_grad_(False)
    for parameter in model.cond_preNet[0].parameters(): parameter.requires_grad_(True)
    for parameter in model.final_layer.adapter.parameters(): parameter.requires_grad_(True)
    return model.eval(), api


def learned(model):
    return dict(cond=model.cond_preNet[0].state_dict(), adapter=model.final_layer.adapter.state_dict())


def restore(model, state):
    model.cond_preNet[0].load_state_dict(state['cond'], strict=True)
    model.final_layer.adapter.load_state_dict(state['adapter'], strict=True)


def optimizer(model):
    return torch.optim.AdamW([dict(params=model.cond_preNet[0].parameters(),lr=1e-5),
        dict(params=model.final_layer.adapter.parameters(),lr=1e-4)], weight_decay=0.)


def pixels(a, job, entry, old_rest, new_intake, labels):
    if job['group'] == 'old':
        rgb, boxes, xy, valid, _ = focus.prior.base.reconstruct(a, entry, old_rest)
        return rgb, boxes, xy, valid
    label = next(f for f in labels['frames'] if f['image_id'] == entry['image_id'])
    row = next(r for r in new_intake['rows'] if r['image'] == entry['image_id'])
    options = copy.copy(a); options.intake = a.new_intake
    rgb, boxes, xy, valid, _ = focus.prior.base.prior.new_pixels(options, row, label, entry['flip'])
    return rgb, boxes, xy, valid


def tensor_entry(entry, inputs, altered, upper_valid):
    keys = ('role','weak_train_only','independent_ground_truth','points','targets','mask',
            'teacher_grouped','image_id','flip','centers','scales')
    out = {k:entry[k] for k in keys}
    out.update(tensor=torch.from_numpy(inputs[0]), upper_only=True,
        upper_valid=torch.tensor(upper_valid), alteration=altered,
        input_sha256=[focus.prior.base.array_sha(v) for v in inputs[0]])
    return out


def prepare(a):
    prov, doc, packet = contract(a)
    folder = a.run/'inputs'; folder.mkdir(parents=True, exist_ok=True)
    if (folder/'progress.json').exists():
        cp = verify(folder, prov)
        if cp['status'] == 'complete': print('RGB input cache verified; zero model forwards'); return
    else:
        cp = dict(provenance=prov,status='in_progress',completed=[],files={})
        atomic_json(folder/'progress.json',cp)
    _, old_rest = focus.prior.base.contract(a)
    _, new_intake, labels, _ = focus.prior.source_contract(a)
    api = focus.prior.base.prior.vendor_api(a.vendor,a.runtime,'prenet')
    for index, job in enumerate(doc['jobs']):
        entry = focus.prior.row(a,job)
        rgb, boxes, xy, valid = pixels(a,job,entry,old_rest,new_intake,labels)
        clean = prepare_inputs(rgb,boxes,xy,valid,api,'prenet')
        if [focus.prior.base.array_sha(v) for v in clean[0]] != entry['input_sha256']:
            raise ValueError('Reconstructed training RGB/upper input differs')
        for variant in ('clean','noisy','stress'):
            name = f'train_{index:03d}_{variant}.pt'
            if name in cp['completed']: continue
            q,v,meta = (xy,valid,dict(stress=False,lower_prompt_used=False)) if variant=='clean' else corrupt(xy,valid,index,variant=='stress')
            inputs = prepare_inputs(rgb,boxes,q,v,api,'prenet')
            if not np.array_equal(inputs[0][:,:3],clean[0][:,:3]) or not np.array_equal(inputs[1],clean[1]):
                raise ValueError('Condition augmentation changed image or target geometry')
            save_state(folder/name,tensor_entry(entry,inputs,meta,v))
            cp['completed'].append(name); register(folder,cp,[name])
    for index in (2,11,20,23,32,41):
        task = packet['tasks'][index]
        rgb = np.asarray(Image.open(task['image']).convert('RGB'))
        xy,valid = condition_points(task,'rtmo_upper',None)
        boxes = np.asarray([s['detector_box'] for s in task['slots']])
        save_eval(a,folder,cp,api,f'old_{index:03d}',rgb,boxes,xy,valid,300+index)
    for ref in read(a.demo_upper/'upper.json')['rows']:
        if not ref['eligible']:continue
        rgb = np.asarray(Image.open(a.demo_intake/ref['file']).convert('RGB'))
        xy = np.asarray([p['raw_xy'] for p in ref['candidates']],float)
        valid = np.asarray([p['upper_valid'] for p in ref['candidates']],bool)
        boxes = np.asarray([p['box_xyxy'] for p in ref['candidates']],float)
        boxes[:,[0,2]]=np.clip(boxes[:,[0,2]],0,640); boxes[:,[1,3]]=np.clip(boxes[:,[1,3]],0,360)
        save_eval(a,folder,cp,api,f"demo_{ref['frame']:06d}",rgb,boxes,xy,valid,600+ref['frame'])
    cp['status']='complete'; atomic_json(folder/'progress.json',cp)
    atomic_json(a.run/'preregistration.json',dict(contract=prov,training_inputs=36,
        train_variants=['clean','noisy','stress'],stress_seed_distinct=True,
        main_update_budget={arm:80 for arm in ARMS},full_model_forwards_during_prepare=0,
        synthetic_condition_stress_is_not_independent_accuracy=True,
        new_images=0,new_human_labels=0,automatic_deployment=False))
    print('108 train RGB tensors and 32 held-out RGB tensors; no neural inference during prepare',flush=True)


def save_eval(a,folder,cp,api,key,rgb,boxes,xy,valid,index):
    for variant in ('clean','stress'):
        q,v,meta = (xy,valid,{}) if variant=='clean' else corrupt(xy,valid,index,True)
        inputs = prepare_inputs(rgb,boxes,q,v,api,'prenet')
        cond = api[2].flip_hm(torch.from_numpy(inputs[0][:,3:]).clone(),api[1],
                            torch.from_numpy(inputs[3]).clone(),torch.from_numpy(inputs[4]).clone())
        flip_tensor = np.concatenate((inputs[0][:,:3,:,:,][:,:,:,::-1].copy(),cond.numpy()),axis=1)
        for flip,tensor in enumerate((inputs[0],flip_tensor)):
            name=f'{key}_{variant}_{flip}.pt'
            if name in cp['completed']:continue
            save_state(folder/name,dict(tensor=torch.from_numpy(tensor),role='development_only',
                independent_ground_truth=False,upper_only=True,upper_valid=torch.tensor(v),
                centers=torch.tensor(inputs[1]),scales=torch.tensor(inputs[2]),alteration=meta,
                input_sha256=[focus.prior.base.array_sha(x) for x in tensor]))
            cp['completed'].append(name); register(folder,cp,[name])


def update(model,opt,entry):
    if entry['role']!='licensed_AI_weak_train' or entry['independent_ground_truth'] is not False or not entry['upper_only'] or entry['upper_valid'][:,11:].any():
        raise ValueError('Optimizer accepts licensed upper-only partial weak TRAIN data only')
    opt.zero_grad(set_to_none=True)
    prediction=model(entry['tensor'].cuda())
    objective,parts=focus.prior.base.train_loss(prediction,focus.prior.base.prior.gpu_row(entry))
    objective.backward()
    cond_norm=float(torch.linalg.vector_norm(model.cond_preNet[0].weight.grad))
    norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.)
    if not torch.isfinite(objective) or not torch.isfinite(norm):raise ValueError('Nonfinite optimization')
    opt.step()
    return dict(loss=float(objective.detach()),gradient_norm=float(norm),conditional_gradient_norm=cond_norm,**parts)


def training_prov(a,prov,arm):return dict(contract=prov,input_manifest_sha256=digest(a.run/'inputs/progress.json'),arm=arm)


def train(a):
    prov,_,_=contract(a); verify(a.run/'inputs',prov)
    folder=a.run/a.fusion_arm; folder.mkdir(parents=True,exist_ok=True)
    training=training_prov(a,prov,a.fusion_arm)
    if (folder/'progress.json').exists():
        cp=verify(folder,training)
        if cp['status']=='complete':print('Complete training verified; zero additional updates');return
    else:
        cp=dict(provenance=training,status='in_progress',step=0,files={}); atomic_json(folder/'progress.json',cp)
    model,_=component(a); opt=optimizer(model)
    frozen=focus.prior.base.prior.frozen_fingerprint(model)
    initial={k:fingerprint(v) for k,v in learned(model).items()}; history=[]
    if cp['step']:
        state=torch.load(folder/cp['state_file'],weights_only=True);restore(model,state['learned'])
        opt.load_state_dict(state['optimizer']);history=state['history']
    order=focus.prior.input_order('expanded18');limit=min(a.limit or 80,80)
    torch.cuda.reset_peak_memory_stats()
    for step in range(cp['step'],limit):
        index=order[step];variant='noisy' if a.fusion_arm=='fusion_robust' and step%2 else 'clean'
        entry=torch.load(a.run/'inputs'/f'train_{index:03d}_{variant}.pt',weights_only=True)
        parts=update(model,opt,entry)
        history.append(dict(step=step+1,input_index=index,image_id=entry['image_id'],variant=variant,**parts))
        if step+1 in (20,40,80) or step+1==limit:
            if focus.prior.base.prior.frozen_fingerprint(model)!=frozen:raise ValueError('Frozen/BN state changed')
            name=f'state_{step+1:03d}.pt'
            save_state(folder/name,dict(learned=learned(model),optimizer=opt.state_dict(),history=history,step=step+1,provenance=training))
            cp.update(step=step+1,state_file=name,status='complete' if step+1==80 else 'in_progress',
                initial_fingerprints=initial,final_fingerprints={k:fingerprint(v) for k,v in learned(model).items()},
                frozen_fingerprint=frozen,trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                peak_allocated_bytes=torch.cuda.max_memory_allocated())
            register(folder,cp,[name]);print(a.fusion_arm,step+1,parts,'peak',cp['peak_allocated_bytes'],flush=True)


def loaded(a,arm,prov):
    model,api=component(a)
    if arm!='common_start':
        cp=verify(a.run/arm,training_prov(a,prov,arm))
        if cp['status']!='complete' or cp['step']!=80:raise ValueError('Incomplete model')
        restore(model,torch.load(a.run/arm/cp['state_file'],weights_only=True)['learned'])
    return model,api


def report(a):
    prov,doc,packet=contract(a);verify(a.run/'inputs',prov)
    upper=read(a.demo_upper/'upper.json')
    cases=[(f'old_{i:03d}',packet['tasks'][i]['image']) for i in (2,11,20,23,32,41)]
    cases += [(f"demo_{r['frame']:06d}",str(a.demo_intake/r['file'])) for r in upper['rows'] if r['eligible']]
    predictions={key:{v:{} for v in ('clean','stress')} for key,_ in cases};fit={}
    for arm in ('common_start',*ARMS):
        model,api=loaded(a,arm,prov);metrics={v:{g:[] for g in ('old','new')} for v in ('clean','stress')}
        with torch.no_grad():
            for i,job in enumerate(doc['jobs']):
                for variant in metrics:
                    entry=torch.load(a.run/'inputs'/f'train_{i:03d}_{variant}.pt',weights_only=True)
                    prediction=model(entry['tensor'].cuda())
                    metrics[variant][job['group']].append(focus.prior.base.train_loss(prediction,focus.prior.base.prior.gpu_row(entry))[1])
            for key,_ in cases:
                for variant in ('clean','stress'):
                    rows=[torch.load(a.run/'inputs'/f'{key}_{variant}_{flip}.pt',weights_only=True) for flip in (0,1)]
                    maps=merged(model(rows[0]['tensor'].cuda()),model(rows[1]['tensor'].cuda())).cpu()
                    predictions[key][variant][arm]=candidate_peaks(maps,rows[0]['centers'].numpy(),rows[0]['scales'].numpy(),api[2])
        fit[arm]={v:{g:{k:float(np.mean([r[k] for r in records])) for k in
            ('partial_region_mse','teacher_anchor','weak_ownership_margin')} for g,records in groups.items()} for v,groups in metrics.items()}
        del model;torch.cuda.empty_cache()
    for key,path in cases:
        atomic_json(a.run/f'{key}.json',dict(conditions=predictions[key],identity_verified=False,independent_accuracy=None,measurement_eligible=False,risk_warning=None))
        for variant in ('clean','stress'):
            render(Image.open(path).convert('RGB'),predictions[key][variant]).save(a.run/f'{key}_{variant}.jpg',quality=95)
    atomic_json(a.run/'summary.json',dict(settings=SETTINGS,training_fit_only=fit,
        main_optimizer_updates={arm:80 for arm in ARMS},actual_full_model_training_forwards=160,
        actual_full_model_report_forwards=3*(36*2+8*2*2),training_frames=18,
        novel_videos=0,novel_human_labels=0,new_video_optimizer_frames=0,
        stress_is_synthetic_conditions_on_training_images=True,independent_accuracy=None,risk_warning=None,
        default_pipeline_changed=False))
    files=[a.run/'summary.json',a.run/'preregistration.json',*a.run.glob('old_*.json'),*a.run.glob('demo_*.json'),*a.run.glob('old_*.jpg'),*a.run.glob('demo_*.jpg')]
    atomic_json(a.run/'report_manifest.json',dict(contract=prov,files={p.name:digest(p) for p in files}));print(fit,flush=True)


def defaults():
    p=focus.defaults();d=Path('D:/Assign/JIUJITSU/data/derived/two_athlete')
    p.set_defaults(experiment=d/'heatmap_focus_v1',demo_intake=d/'demo_intake_v1',demo_upper=d/'demo_upper_v1')
    p.add_argument('--run',type=Path,default=Path('output/upper_robust_v1'))
    p.add_argument('--fusion-arm',choices=ARMS,default='fusion_clean');return p


if __name__=='__main__':
    p=defaults();a=p.parse_args()
    if a.limit is not None and a.limit<1:p.error('Positive step limit required')
    folder=a.run/a.fusion_arm if a.stage=='train' else a.run;folder.mkdir(parents=True,exist_ok=True)
    lock=folder/'.running.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    try:dict(prepare=prepare,train=train,report=report)[a.stage](a)
    finally:lock.unlink()
