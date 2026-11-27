"""Exploratory rank-only control after partial-region/ownership objectives conflicted."""
import copy
from pathlib import Path
import os
import torch
import numpy as np

from ai_owner_model import sidefree_loss,sample_value,SETTINGS,candidate_peaks,grouped
from ai_owner_train import (defaults,contract,prepared,new_head,optimizer,load_data,order,
                            merged,cv2_rgb,comparison)
from ai_owner_data import gpu_entry
from buctd_domain import seed,verify,register
from buctd_core import vendor_api
from bjj_head_train import fingerprint,save_state
from recovery_probe import atomic_json,read,digest
from two_only_refine import image


def rank_only_loss(pred,row):
    # Reuse the frozen partial-data validation, but not its coordinate-fit objective.
    _,parts=sidefree_loss(pred,row,True)
    terms=[]
    for p in row['points']:
        if p['ranking_eligible']:
            own=sample_value(pred,p['owner'],p['kind'],p['heatmap_xy'])
            rival=sample_value(pred,1-p['owner'],p['kind'],p['heatmap_xy'])
            terms.append(torch.relu(SETTINGS['ownership_margin']-own+rival))
    ranking=torch.stack(terms).mean() if terms else pred.sum()*0
    # Preserve the entire teacher map, including labelled regions: avoid free
    # score excursions when the only new information is ownership, not position.
    anchor=(pred-row['teacher_grouped']).square().mean()
    loss=SETTINGS['ownership_weight']*ranking+SETTINGS['anchor_weight']*anchor
    return loss,dict(parts,rank_only_teacher_anchor=float(anchor.detach()))


def provenance(args):
    packet,_,prov=contract(args)
    source=copy.copy(args);source.output=args.source_run
    doc=prepared(source,prov)
    return packet,source,doc,dict(contract=prov,source_prepared_sha256=digest(args.source_run/'prepared_manifest.json'),
        code_sha256=digest(Path(__file__)),arm='AI_rank_only',
        exploratory_after_first_control_result=True,position_fit_weight=0.,teacher_anchor='entire map')


def train(args):
    _,source,doc,prov=provenance(args)
    if (args.output/'progress.json').exists():
        cp=verify(args.output,prov)
        if cp['status']=='complete':print('Complete rank-only control verified; no new optimizer updates');return
    else:
        cp=dict(provenance=prov,status='in_progress',step=0,files={},state_file=None)
        atomic_json(args.output/'progress.json',cp)
    seed();head=new_head(args);opt=optimizer(head);initial=fingerprint(head.state_dict());base=fingerprint(head.base.state_dict());history=[]
    if cp['step']:
        saved=torch.load(args.output/cp['state_file'],weights_only=True)
        if saved['provenance']!=prov:raise ValueError('Changed rank-only checkpoint')
        head.load_state_dict(saved['head'],strict=True);opt.load_state_dict(saved['optimizer']);history=saved['history']
    data=load_data(source,doc);schedule=order();limit=min(args.limit or 120,120)
    for step in range(cp['step'],limit):
        idx=schedule[step];e,old=data[idx];row=gpu_entry(e,old)
        opt.zero_grad(set_to_none=True);loss,parts=rank_only_loss(head(row['features']),row);loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(head.adapter.parameters(),SETTINGS['grad_clip'])
        if not torch.isfinite(loss) or not torch.isfinite(norm):raise ValueError('Nonfinite rank-only update')
        opt.step();history.append(dict(step=step+1,input_index=idx,image_id=e['image_id'],flip=e['flip'],loss=float(loss.detach()),gradient_norm=float(norm),**parts))
        if (step+1)%20==0 or step+1==limit:
            name=f'state_{step+1:03d}.pt'
            save_state(args.output/name,dict(provenance=prov,step=step+1,head=head.state_dict(),optimizer=opt.state_dict(),history=history))
            cp.update(step=step+1,state_file=name,status='complete' if step+1==120 else 'in_progress',
                initial_fingerprint=initial,final_fingerprint=fingerprint(head.state_dict()),frozen_base_fingerprint=base)
            register(args.output,cp,[name]);print(f'AI_rank_only {step+1}/120 loss={float(loss.detach()):.6f}',flush=True)
    if fingerprint(head.base.state_dict())!=base:raise ValueError('Frozen base changed')


def report(args):
    packet,source,doc,prov=provenance(args);cp=verify(args.output,prov)
    if cp['status']!='complete':raise ValueError('Complete exploratory control required')
    seed();api=vendor_api(args.vendor,args.runtime,'prenet');head=new_head(args).eval()
    head.load_state_dict(torch.load(args.output/cp['state_file'],weights_only=True)['head'],strict=True)
    metrics=[];calls=0
    with torch.inference_mode():
        for e,old in load_data(source,doc):
            row=gpu_entry(e,old);metrics.append(rank_only_loss(head(row['features']),row)[1]);calls+=1
        for task in packet['tasks']:
            if not task['slots']:continue
            old=torch.load(args.domain/'cache'/f'eval_{task["index"]:03d}.pt',weights_only=True)
            if old['role']!='external_development':raise ValueError('Wrong development role')
            hm=merged(head(old['features'].cuda()),head(old['flipped_features'].cuda()));calls+=2
            points=candidate_peaks(hm,old['centers'].numpy(),old['scales'].numpy(),api[2])
            atomic_json(args.output/f'external_{task["index"]:03d}.json',dict(task_index=task['index'],image_sha256=task['image_sha256'],candidates=points,
                independent_accuracy=None,measurement_eligible=False,risk_warning=None))
            if task['index'] in (2,23):
                previous=read(args.source_run/f'external_{task["index"]:03d}.json')['conditions']
                conditions={'frozen_grouped':previous['frozen_grouped'],'AI_ownership':previous['AI_ownership'],'AI_rank_only':points}
                comparison(cv2_rgb(image(task)),conditions).save(args.output/f'comparison_{task["index"]:03d}.jpg',quality=95)
    weak={k:float(np.mean([r[k] for r in metrics])) for k in ('partial_region_mse','teacher_anchor','weak_ownership_margin','rank_only_teacher_anchor')}
    summary=dict(training_fit_only=weak,optimizer_updates=120,report_head_component_calls=calls,
        exploratory_after_initial_two_arm_result=True,new_backbone_forwards=0,
        external_development_pairs=38,independent_accuracy=None,risk_warning=None,
        default_pipeline_changed=False,anatomical_sides_known=False)
    atomic_json(args.output/'summary.json',summary)
    files=[args.output/'summary.json',*args.output.glob('external_*.json'),*args.output.glob('comparison_*.jpg')]
    atomic_json(args.output/'report_manifest.json',dict(provenance=prov,files={p.name:digest(p) for p in files}))
    print(summary,flush=True)


if __name__=='__main__':
    p=defaults();p.add_argument('--source-run',type=Path,required=True);a=p.parse_args()
    if a.stage=='prepare':p.error('Use the immutable prepared inputs from source-run')
    if a.limit is not None and a.limit<1:p.error('limit must be positive')
    a.output.mkdir(parents=True,exist_ok=True);lock=a.output/'.running.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    try:dict(train=train,report=report)[a.stage](a)
    finally:lock.unlink()
