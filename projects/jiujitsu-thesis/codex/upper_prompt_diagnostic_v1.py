"""Causal upper-prompt ablation and fixed equal-weight evidence fusion, not GT."""
import copy
import os
from pathlib import Path
import numpy as np
import torch
from PIL import Image
import upper_robust_v1 as prior
from buctd_core import condition_points, prepare_inputs
from buctd_domain import verify, register
from bjj_head_train import save_state, fingerprint
from ai_owner_model import sample_value, candidate_peaks
from ai_owner_train import merged
from recovery_probe import read, digest, atomic_json
from rotation_occlusion_review_v1 import render

MODELS = ('common_start', 'fusion_robust')
VARIANTS = ('full', 'head_shoulders', 'zero', 'average')
SETTINGS = dict(core_ids=list(range(7)), minimum_core_per_owner=2,
    fusion='0.5 full + 0.5 head_shoulders, fixed before evaluation',
    zero='negative control, no person-specific condition, NOT a detection mode',
    optimizer_updates=0, new_labels=0, independent_accuracy=None,
    operating_pipeline_changed=False,
    reference='https://arxiv.org/abs/2306.07879')


def core_prompt(xy, valid):
    xy=np.asarray(xy,float).copy(); valid=np.asarray(valid,bool).copy()
    if xy.shape!=(2,17,2) or valid.shape!=(2,17) or not np.isfinite(xy).all() or valid[:,11:].any():
        raise ValueError('Finite paired upper-only conditions required')
    valid[:,7:]=False
    if min(valid.sum(1))<2:
        raise ValueError('Insufficient existing head/shoulder points; no fallback or invention')
    return xy,valid


def input_variant(full, core, name):
    if full.shape!=(2,6,384,288) or core.shape!=full.shape or not torch.isfinite(full).all() or not torch.isfinite(core).all():
        raise ValueError('Finite paired RGB plus condition tensors required')
    if not torch.equal(full[:,:3],core[:,:3]):
        raise ValueError('Prompt ablation must not change RGB')
    if name=='full':return full.clone()
    if name=='head_shoulders':return core.clone()
    if name=='zero':
        x=full.clone();x[:,3:]=0;return x
    raise ValueError('Average is map fusion, not a fourth network input')


def fuse(full, core):
    if full.shape!=(2,2,96,72) or core.shape!=full.shape or not torch.isfinite(full).all() or not torch.isfinite(core).all():
        raise ValueError('Finite paired side-free evidence required')
    return (full+core)*.5


def contrast(maps, points):
    values=[float((sample_value(maps,int(p['owner']),int(p['kind']),p['heatmap_xy'])-
        sample_value(maps,1-int(p['owner']),int(p['kind']),p['heatmap_xy'])).detach())
        for p in points if p['ranking_eligible']]
    return dict(values=values,eligible_weak_points=len(values))


def contract(a):
    prov,doc,packet=prior.contract(a)
    verify(a.run/'inputs',prov)
    verify(a.run/'fusion_robust',prior.training_prov(a,prov,'fusion_robust'))
    for name,sha in read(a.run/'report_manifest.json')['files'].items():
        if digest(a.run/name)!=sha:raise ValueError('Changed previous report')
    return dict(prior=prov,input_manifest_sha256=digest(a.run/'inputs/progress.json'),
        robust_checkpoint_sha256=digest(a.run/'fusion_robust/state_080.pt'),settings=SETTINGS,
        code_sha256=digest(Path(__file__)),packages=prov['packages']),doc,packet


def cases(a, packet):
    out=[]
    for index in (2,11,20,23,32,41):
        task=packet['tasks'][index]
        xy,valid=condition_points(task,'rtmo_upper',None)
        out.append((f'old_{index:03d}',task['image'],np.asarray([s['detector_box'] for s in task['slots']]),xy,valid))
    for row in read(a.demo_upper/'upper.json')['rows']:
        if not row['eligible']:continue
        xy=np.asarray([p['raw_xy'] for p in row['candidates']],float)
        valid=np.asarray([p['upper_valid'] for p in row['candidates']],bool)
        boxes=np.asarray([p['box_xyxy'] for p in row['candidates']],float)
        boxes[:,[0,2]]=np.clip(boxes[:,[0,2]],0,640);boxes[:,[1,3]]=np.clip(boxes[:,[1,3]],0,360)
        out.append((f"demo_{row['frame']:06d}",str(a.demo_intake/row['file']),boxes,xy,valid))
    return out


def store_core(a, cp, key, rgb, boxes, xy, valid, api, flip=False):
    q,v=core_prompt(xy,valid)
    inputs=prepare_inputs(rgb,boxes,q,v,api,'prenet')
    tensor=torch.from_numpy(inputs[0])
    if flip:
        condition=api[2].flip_hm(tensor[:,3:].clone(),api[1],
            torch.from_numpy(inputs[3]).clone(),torch.from_numpy(inputs[4]).clone())
        tensor=torch.cat((tensor[:,:3].flip(3),condition),1)
    original=torch.load(a.run/'inputs'/f'{key}.pt',weights_only=True)
    if not torch.equal(tensor[:,:3],original['tensor'][:,:3]) or not torch.equal(torch.tensor(inputs[1]),original['centers']) or not torch.equal(torch.tensor(inputs[2]),original['scales']):
        raise ValueError('Core prompt changed RGB/crop geometry')
    name=f'{key}.pt'
    save_state(a.prompt_output/'inputs'/name,dict(tensor=tensor,upper_valid=torch.tensor(v),
        role='diagnostic_only',independent_ground_truth=False,measurement_eligible=False))
    cp['completed'].append(name);register(a.prompt_output/'inputs',cp,[name])


def prepare(a):
    prov,doc,packet=contract(a);folder=a.prompt_output/'inputs';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'progress.json').exists():
        if verify(folder,prov)['status']=='complete':print('52 core tensors verified; no inference');return
        raise ValueError('Incomplete preparation; use a separate output')
    cp=dict(provenance=prov,status='in_progress',completed=[],files={});atomic_json(folder/'progress.json',cp)
    _,old_rest=prior.focus.prior.base.contract(a)
    _,intake,labels,_=prior.focus.prior.source_contract(a)
    api=prior.focus.prior.base.prior.vendor_api(a.vendor,a.runtime,'prenet')
    for index,job in enumerate(doc['jobs']):
        original=prior.focus.prior.row(a,job)
        rgb,boxes,xy,valid=prior.pixels(a,job,original,old_rest,intake,labels)
        store_core(a,cp,f'train_{index:03d}_clean',rgb,boxes,xy,valid,api)
    for key,path,boxes,xy,valid in cases(a,packet):
        rgb=np.asarray(Image.open(path).convert('RGB'))
        for flip in (0,1):store_core(a,cp,f'{key}_clean_{flip}',rgb,boxes,xy,valid,api,bool(flip))
    cp['status']='complete';atomic_json(folder/'progress.json',cp)
    atomic_json(a.prompt_output/'preregistration.json',dict(contract=prov,models=MODELS,
        variants=VARIANTS,core_inputs=52,network_calls_per_report=314,
        optimizer_updates=0,blind_test=False,selection_from_results=False))
    print('52 core tensors prepared; unchanged RGB/geometry; zero model forwards',flush=True)


def maps_for(model, full, core):
    out={v:model(input_variant(full,core,v).cuda()).cpu() for v in VARIANTS[:3]}
    out['average']=fuse(out['full'],out['head_shoulders'])
    return out


def report(a):
    prov,doc,packet=contract(a);verify(a.prompt_output/'inputs',prov)
    outputs={};fit={};identical_rgb=0;swap_check={};nn_calls=0
    for model_name in MODELS:
        model,api=prior.loaded(a,model_name,prov['prior']);records={v:{g:[] for g in ('old','new')} for v in VARIANTS}
        with torch.inference_mode():
            for index,job in enumerate(doc['jobs']):
                key=f'train_{index:03d}_clean'
                row=torch.load(a.run/'inputs'/f'{key}.pt',weights_only=True)
                core=torch.load(a.prompt_output/'inputs'/f'{key}.pt',weights_only=True)
                if not torch.equal(row['tensor'][0,:3],row['tensor'][1,:3]) or not torch.equal(row['centers'][0],row['centers'][1]) or not torch.equal(row['scales'][0],row['scales'][1]):
                    raise ValueError('Training pair is not the same physical crop')
                identical_rgb+=int(model_name==MODELS[0])
                maps=maps_for(model,row['tensor'],core['tensor']);nn_calls+=3
                if not torch.equal(maps['zero'][0],maps['zero'][1]):raise ValueError('Zero prompt failed identical-owner negative control')
                if index==0:
                    swapped=model(row['tensor'].flip(0).cuda()).cpu();nn_calls+=1
                    if not torch.equal(swapped,maps['full'].flip(0)):raise ValueError('Batch permutation is not equivariant')
                    swap_check[model_name]=True
                for variant,value in maps.items():
                    _,parts=prior.focus.prior.base.train_loss(value,row)
                    parts.update(contrast(value,row['points']))
                    parts.update(owner_map_RMS=float(torch.mean((value[0]-value[1]).square()).sqrt()),
                        difference_from_full_RMS=float(torch.mean((value-maps['full']).square()).sqrt()))
                    records[variant][job['group']].append(parts)
                    outputs[f'{model_name}/{key}/{variant}']=value
            for key,path,_,_,_ in cases(a,packet):
                paired=[];row=None
                for flip in (0,1):
                    row=torch.load(a.run/'inputs'/f'{key}_clean_{flip}.pt',weights_only=True)
                    core=torch.load(a.prompt_output/'inputs'/f'{key}_clean_{flip}.pt',weights_only=True)
                    paired.append(maps_for(model,row['tensor'],core['tensor']));nn_calls+=3
                conditions={}
                for variant in VARIANTS:
                    value=merged(paired[0][variant],paired[1][variant])
                    outputs[f'{model_name}/{key}/{variant}']=value
                    conditions[variant]=candidate_peaks(value,row['centers'].numpy(),row['scales'].numpy(),api[2])
                previous=read(a.run/f'{key}.json')['conditions']['clean'][model_name]
                if conditions['full']!=previous:raise ValueError('Full prompt no longer reproduces previous candidates')
                atomic_json(a.prompt_output/f'{model_name}_{key}.json',dict(conditions=conditions,
                    identity_verified=False,measurement_eligible=False,risk_warning=None,independent_accuracy=None,
                    zero_is_diagnostic_no_identity=True))
                panels={k:conditions[k] for k in ('full','head_shoulders','average')}
                panels['original RGB / no prediction']=[]
                render(Image.open(path).convert('RGB'),panels).save(a.prompt_output/f'{model_name}_{key}.jpg',quality=95)
        fit[model_name]={v:{g:aggregate(rows) for g,rows in groups.items()} for v,groups in records.items()}
        del model;torch.cuda.empty_cache()
    if nn_calls!=314 or identical_rgb!=36:raise ValueError('Unexpected inference/common-crop budget')
    save_state(a.prompt_output/'evidence_maps.pt',outputs)
    summary=dict(settings=SETTINGS,weak_training_fit_only=fit,same_RGB_crop_pairs=identical_rgb,
        swapped_input_output_exact=swap_check,swap_loss_duplicates_existing_ownership_on_common_crop=True,
        zero_prompt_maps_identical_on_all_common_training_crops=True,model_forwards=nn_calls,
        evidence_fingerprint=fingerprint(outputs),optimizer_updates=0,new_video_frames=0,
        independent_accuracy=None,risk_warning=None,operating_pipeline_changed=False)
    atomic_json(a.prompt_output/'summary.json',summary)
    files=[a.prompt_output/'summary.json',a.prompt_output/'preregistration.json',a.prompt_output/'evidence_maps.pt',
        *a.prompt_output.glob('common_start_*.json'),*a.prompt_output.glob('fusion_robust_*.json'),*a.prompt_output.glob('*.jpg')]
    atomic_json(a.prompt_output/'report_manifest.json',dict(contract=prov,files={p.name:digest(p) for p in files}))
    print(summary,flush=True)


def aggregate(rows):
    keys=('partial_region_mse','teacher_anchor','weak_ownership_margin','owner_map_RMS','difference_from_full_RMS')
    values=[v for r in rows for v in r['values']]
    return dict(**{k:float(np.mean([r[k] for r in rows])) for k in keys},
        eligible_weak_point_exposures=len(values),weak_signed_contrast_mean=float(np.mean(values)) if values else None,
        weak_positive_contrast_exposures=sum(v>0 for v in values),not_independent_accuracy=True)


def audit(a):
    before=read(a.prompt_output/'report_manifest.json')
    for name,sha in before['files'].items():
        if digest(a.prompt_output/name)!=sha:raise ValueError('Changed frozen diagnostic report')
    report(a)
    if read(a.prompt_output/'report_manifest.json')!=before:raise ValueError('Diagnostic replay differs')
    _,_,packet=contract(a)
    for name,sha in packet['protected'].items():
        if digest(a.root/name)!=sha:raise ValueError('Changed protected original')
    a.prompt_audit.mkdir(parents=True,exist_ok=True)
    atomic_json(a.prompt_audit/'audit.json',dict(report_recomputed_exactly=True,
        full_RGB_inference_forwards=314,optimizer_updates=0,protected_originals_unchanged=True,
        summary_sha256=digest(a.prompt_output/'summary.json'),
        evidence_sha256=digest(a.prompt_output/'evidence_maps.pt'),
        code_sha256=digest(Path(__file__)),independent_accuracy=None,automatic_promotion=False))
    print('314 inference calls replay exactly; no optimizer or operating change',flush=True)


if __name__=='__main__':
    p=prior.defaults();p.set_defaults(run=Path('D:/Assign/JIUJITSU/data/derived/two_athlete/upper_robust_v1'))
    p.add_argument('--prompt-output',type=Path,default=Path('output/upper_prompt_diagnostic_v1'))
    p.add_argument('--prompt-audit',type=Path,default=Path('output/upper_prompt_diagnostic_audit_v1'))
    p.add_argument('--audit',action='store_true');a=p.parse_args()
    if a.stage=='train':p.error('No training stage; diagnostic only')
    a.prompt_output.mkdir(parents=True,exist_ok=True)
    lock=a.prompt_output/'.running.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    try: (audit if a.audit else dict(prepare=prepare,report=report)[a.stage])(a)
    finally:lock.unlink()
