"""Exact full-RGB conditional-fusion resume and input/no-label-leak audit."""
from pathlib import Path
import numpy as np
import torch
import upper_robust_v1 as exp
from rotation_occlusion_audit_v1 import exact
from buctd_core import prepare_inputs
from buctd_domain import verify
from recovery_probe import read, digest, atomic_json


def run(a):
    prov,doc,packet=exp.contract(a);cp=verify(a.run/'inputs',prov)
    if cp['status']!='complete' or len(cp['completed'])!=140:
        raise ValueError('Expected all 140 full RGB input tensors')
    _,old_rest=exp.focus.prior.base.contract(a)
    _,intake,labels,_=exp.focus.prior.source_contract(a)
    api=exp.focus.prior.base.prior.vendor_api(a.vendor,a.runtime,'prenet')
    checked=0; dropped=0
    for index,job in enumerate(doc['jobs']):
        original=exp.focus.prior.row(a,job)
        rgb,boxes,xy,valid=exp.pixels(a,job,original,old_rest,intake,labels)
        for variant in ('clean','noisy','stress'):
            row=torch.load(a.run/'inputs'/f'train_{index:03d}_{variant}.pt',weights_only=True)
            q,use,meta=(xy,valid,dict(stress=False,lower_prompt_used=False)) if variant=='clean' else exp.corrupt(xy,valid,index,variant=='stress')
            inputs=prepare_inputs(rgb,boxes,q,use,api,'prenet')
            if not exact(torch.from_numpy(inputs[0]),row['tensor']) or row['alteration']!=meta or not exact(torch.tensor(use),row['upper_valid']):
                raise ValueError('Altered RGB condition no longer reproduces')
            if use[:,11:].any() or min(use.sum(1))<2:
                raise ValueError('Lower leakage or invented upper identity')
            for key in ('points','targets','mask','teacher_grouped'):
                if not exact(row[key],original[key]):raise ValueError('Condition perturbation changed supervision')
            if variant=='clean' and row['input_sha256']!=original['input_sha256']:
                raise ValueError('Changed original full RGB tensor')
            dropped+=len(meta.get('dropped_upper',[]));checked+=1
    manifest=read(a.run/'report_manifest.json')
    if manifest['contract']!=prov:raise ValueError('Report provenance differs')
    for name,sha in manifest['files'].items():
        if digest(a.run/name)!=sha:raise ValueError('Changed reported artifact')
    initial=[];arms={};updates=0
    for arm in exp.ARMS:
        cp=verify(a.run/arm,exp.training_prov(a,prov,arm))
        if cp['status']!='complete' or cp['step']!=80:raise ValueError('Incomplete full RGB training')
        final=torch.load(a.run/arm/cp['state_file'],weights_only=True)
        if len(final['history'])!=80 or [h['input_index'] for h in final['history']]!=exp.focus.prior.input_order('expanded18'):
            raise ValueError('Unequal training order')
        if sum(h['variant']=='noisy' for h in final['history'])!=(40 if arm=='fusion_robust' else 0):
            raise ValueError('Different corruption budget')
        if not all(h['conditional_gradient_norm']>0 for h in final['history']):
            raise ValueError('No actual early-condition learning gradient')
        if cp['initial_fingerprints']['cond']==cp['final_fingerprints']['cond'] or cp['initial_fingerprints']['adapter']==cp['final_fingerprints']['adapter']:
            raise ValueError('Conditional layer or head did not learn')
        initial.append(cp['initial_fingerprints'])
        model,_=exp.component(a);opt=exp.optimizer(model)
        if opt.state:raise ValueError('Optimizer did not reset equally')
        frozen=exp.focus.prior.base.prior.frozen_fingerprint(model)
        before=torch.load(a.run/arm/'state_020.pt',weights_only=True)
        expected=torch.load(a.run/arm/'state_040.pt',weights_only=True)
        exp.restore(model,before['learned']);opt.load_state_dict(before['optimizer']);history=list(before['history'])
        for step in range(20,40):
            index=exp.focus.prior.input_order('expanded18')[step]
            variant='noisy' if arm=='fusion_robust' and step%2 else 'clean'
            row=torch.load(a.run/'inputs'/f'train_{index:03d}_{variant}.pt',weights_only=True)
            parts=exp.update(model,opt,row);updates+=1
            history.append(dict(step=step+1,input_index=index,image_id=row['image_id'],variant=variant,**parts))
        if not exact(exp.learned(model),expected['learned']) or not exact(opt.state_dict(),expected['optimizer']) or history!=expected['history']:
            raise ValueError('Full-RGB resume differs')
        if exp.focus.prior.base.prior.frozen_fingerprint(model)!=frozen or frozen!=cp['frozen_fingerprint']:
            raise ValueError('Backbone or BN changed')
        arms[arm]=dict(trainable_parameters=cp['trainable_parameters'],main_updates=80,
            exact_resume_20_to_40=True,conditional_weights_and_adapter_changed=True,
            frozen_BN_and_backbone_unchanged=True,all_conditional_gradients_nonzero=True)
        del model,opt,final,before,expected;torch.cuda.empty_cache()
    if initial[0]!=initial[1]:raise ValueError('Unequal starting conditional model')
    for key in ('old_002','old_011','old_020','old_023','old_032','old_041','demo_000300','demo_001379'):
        previous=read(a.experiment/(f"external_{key[4:]}.json" if key.startswith('old_') else f'{key}.json'))
        common=read(a.run/f'{key}.json')['conditions']['clean']['common_start']
        if common!=previous['conditions']['mse']:
            raise ValueError('Actual clean full-RGB common model does not reproduce previous cached predictions')
    exp.report(a)
    if read(a.run/'report_manifest.json')!=manifest:raise ValueError('Report replay differs')
    for name,sha in packet['protected'].items():
        if digest(a.root/name)!=sha:raise ValueError('Changed protected originals')
    a.audit_output.mkdir(parents=True,exist_ok=True)
    atomic_json(a.audit_output/'audit.json',dict(input_tensors_verified=140,
        training_condition_tensors_reconstructed=checked,dropped_upper_across_train_noisy_and_stress=dropped,
        target_changes=0,lower_prompt_leakage=False,common_initial_model_identical=True,
        main_optimizer_updates=160,disposable_resume_updates=updates,
        additional_full_RGB_training_forwards=updates,additional_full_RGB_report_forwards=312,
        arms=arms,previous_common_start_predictions_exact=True,report_recomputed_exactly=True,
        new_video_optimizer_frames=0,new_expert_labels=0,independent_accuracy=None,risk_warning=None,
        protected_originals_unchanged=True,summary_sha256=digest(a.run/'summary.json'),
        audit_code_sha256=digest(Path(__file__))))
    print(read(a.audit_output/'audit.json'),flush=True)


if __name__=='__main__':
    p=exp.defaults();p.add_argument('--audit-output',type=Path,default=Path('output/upper_robust_audit_v1'))
    run(p.parse_args())
