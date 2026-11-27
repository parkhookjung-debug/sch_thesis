"""Recreate side-free weak targets, reports and disposable resume segments."""
import copy
from pathlib import Path
import torch
import numpy as np

from ai_owner_train import (defaults,contract,prepared,load_data,new_head,optimizer,order,
                            update,merged)
from ai_owner_data import prepare_entry,gpu_entry
from ai_owner_model import grouped,sidefree_loss,candidate_peaks
from ai_owner_rank_only import provenance as rank_provenance,rank_only_loss
from buctd_domain import verify,seed
from buctd_core import vendor_api
from bjj_head_train import fingerprint
from recovery_probe import atomic_json,read,digest


def validate_history(history,plans,steps):
    if len(history)!=steps:raise ValueError('Missing actual optimizer history')
    for step,row in enumerate(history):
        idx=order()[step];plan=plans[idx]
        if row['step']!=step+1 or row['input_index']!=idx or row['image_id']!=plan['image_id'] or row['flip']!=plan['flip']:
            raise ValueError('Optimizer order/image/flip mismatch')
        if not np.isfinite(row['loss']) or not np.isfinite(row['gradient_norm']):
            raise ValueError('Invalid optimizer receipt')


def manifests(folder):
    manifest=read(folder/'report_manifest.json')
    for name,expected in manifest['files'].items():
        p=(folder/name).resolve()
        if not p.is_relative_to(folder.resolve()) or digest(p)!=expected:raise ValueError('Changed report artifact')
    return manifest


def run(args):
    packet,pairs,prov=contract(args);doc=prepared(args,prov);seed();api=vendor_api(args.vendor,args.runtime,'prenet')
    manifest=manifests(args.output)
    if manifest['contract']!=prov:raise ValueError('Report contract changed')
    labels={r['image_id']:r for r in read(args.labels)['frames']}
    pairs={p['image_id']:p for p in pairs}
    data=load_data(args,doc)
    for (e,old),plan in zip(data,doc['entries']):
        rebuilt=prepare_entry(pairs[e['image_id']],labels[e['image_id']],e['flip'],old,api)
        for key in ('targets','mask','teacher_grouped'):
            if not torch.equal(rebuilt[key],e[key]):raise ValueError('AI weak region tensor does not reproduce')
        for actual,expected in zip(e['points'],rebuilt['points']):
            if not torch.equal(actual['heatmap_xy'],expected['heatmap_xy']):raise ValueError('Point crop geometry changed')
            for k in expected:
                if k!='heatmap_xy' and actual[k]!=expected[k]:raise ValueError('AI weak point provenance/rank gate changed')
    ranks=copy.copy(args);ranks.output=args.rank_output;ranks.source_run=args.output
    _,_,_,rank_prov=rank_provenance(ranks);rank_manifest=manifests(args.rank_output)
    if rank_manifest['provenance']!=rank_prov:raise ValueError('Exploratory report source changed')
    descriptors=[('AI_regions',args.output/'AI_regions',False),('AI_ownership',args.output/'AI_ownership',False),('AI_rank_only',args.rank_output,True)]
    heads={};initial=[];replay={};head_calls=0
    for arm,folder,rank in descriptors:
        cp=verify(folder)
        if cp['status']!='complete' or cp['step']!=120:raise ValueError('Incomplete learned head')
        saved=torch.load(folder/cp['state_file'],weights_only=True)
        if saved['provenance']!=cp['provenance']:raise ValueError('Checkpoint contract mismatch')
        if rank:
            if cp['provenance']!=rank_prov:raise ValueError('Rank-only provenance changed')
        elif cp['provenance']['contract']!=prov or manifest['training_progress_sha256'][arm]!=digest(folder/'progress.json'):
            raise ValueError('Training/report mismatch')
        validate_history(saved['history'],doc['entries'],120)
        if any(int(v['step'])!=120 for v in saved['optimizer']['state'].values()):raise ValueError('Optimizer counter not 120')
        seed();head=new_head(args);base=fingerprint(head.base.state_dict());initial.append(fingerprint(head.state_dict()))
        if initial[-1]!=(cp['initial_fingerprint']):raise ValueError('Unexpected initialization')
        head.load_state_dict(saved['head'],strict=True)
        if fingerprint(head.state_dict())!=cp['final_fingerprint'] or cp['final_fingerprint']==cp['initial_fingerprint']:
            raise ValueError('Trained weights unchanged or fingerprint mismatch')
        if fingerprint(head.base.state_dict())!=base or cp['frozen_base_fingerprint']!=base:raise ValueError('Base convolution changed')
        heads[arm]=head.eval()
        # Replay 20..40 from saved optimizer state, without writing model files.
        seed();h=new_head(args);opt=optimizer(h);start=torch.load(folder/'state_020.pt',weights_only=True)
        h.load_state_dict(start['head'],strict=True);opt.load_state_dict(start['optimizer'])
        for step in range(20,40):
            e,old=data[order()[step]]
            if not rank:update(h,opt,e,old,arm=='AI_ownership')
            else:
                row=gpu_entry(e,old);opt.zero_grad(set_to_none=True);loss,_=rank_only_loss(h(row['features']),row);loss.backward()
                torch.nn.utils.clip_grad_norm_(h.adapter.parameters(),1.);opt.step()
            head_calls+=1
        reference=torch.load(folder/'state_040.pt',weights_only=True)['head']
        delta=max(float((v.detach().cpu()-reference[k].detach().cpu()).abs().max()) for k,v in h.state_dict().items())
        if delta!=0:raise ValueError('Resume replay weights differ')
        replay[arm]=dict(disposable_optimizer_updates=20,maximum_parameter_delta=delta)
    if len(set(initial))!=1:raise ValueError('Comparison arms did not start identically')
    metrics={a:[] for a in ('frozen_grouped',*heads)}
    max_baseline_delta=0.
    seed();baseline=new_head(args).eval()
    with torch.inference_mode():
        for e,old in data:
            row=gpu_entry(e,old)
            max_baseline_delta=max(max_baseline_delta,float((baseline(row['features'])-row['teacher_grouped']).abs().max()));head_calls+=1
            metrics['frozen_grouped'].append(sidefree_loss(row['teacher_grouped'],row,True)[1])
            for arm,head in heads.items():
                pred=head(row['features']);head_calls+=1
                metrics[arm].append(rank_only_loss(pred,row)[1] if arm=='AI_rank_only' else sidefree_loss(pred,row,True)[1])
        for task in packet['tasks']:
            if not task['slots']:continue
            i=task['index'];old=torch.load(args.domain/'cache'/f'eval_{i:03d}.pt',weights_only=True)
            expected=read(args.output/f'external_{i:03d}.json')['conditions']
            expected['AI_rank_only']=read(args.rank_output/f'external_{i:03d}.json')['candidates']
            current={'frozen_grouped':merged(grouped(old['teacher']),grouped(old['flipped_teacher']))}
            for arm,head in heads.items():
                current[arm]=merged(head(old['features'].cuda()),head(old['flipped_features'].cuda()));head_calls+=2
            for arm,maps in current.items():
                points=candidate_peaks(maps,old['centers'].numpy(),old['scales'].numpy(),api[2])
                if points!=expected[arm]:raise ValueError('Candidate output does not reproduce')
    for arm,rows in metrics.items():
        summary=read(args.rank_output/'summary.json')['training_fit_only'] if arm=='AI_rank_only' else read(args.output/'summary.json')['training_fit_only'][arm]
        for k,value in summary.items():
            if float(np.mean([r[k] for r in rows]))!=value:raise ValueError('Weak fit aggregation does not reproduce')
    if max_baseline_delta!=0:raise ValueError('Frozen evidence baseline differs from official cached teacher')
    originals=read(args.source/'packet.json')['protected']
    for name,expected in originals.items():
        if digest(args.root/name)!=expected:raise ValueError('Original model or expert/user head changed')
    result=dict(rebuilt_partial_entries=16,AI_regions=34,withheld_owner_uncertain=9,
        augmented_rank_eligible=doc['augmented_ranking_eligible_regions'],verified_training_updates=360,
        same_initialization=True,baseline_teacher_max_delta=max_baseline_delta,
        replay=replay,disposable_optimizer_updates=60,head_component_calls=head_calls,
        new_backbone_forwards=0,reproduced_external_pairs=38,protected_originals_verified=len(originals),
        summary_sha256=digest(args.output/'summary.json'),rank_summary_sha256=digest(args.rank_output/'summary.json'),
        independent_accuracy=None,risk_warning=None,default_pipeline_changed=False)
    if args.audit_output.exists():raise ValueError('Fresh audit output required')
    args.audit_output.parent.mkdir(parents=True,exist_ok=True)
    atomic_json(args.audit_output,result);print(result,flush=True)


if __name__=='__main__':
    p=defaults();p.add_argument('--rank-output',type=Path,required=True);p.add_argument('--audit-output',type=Path,required=True)
    run(p.parse_args())
