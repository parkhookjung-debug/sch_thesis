"""Exact cache/optimizer checks for the newly acquired visible-only weak data."""
from pathlib import Path
import copy
import numpy as np
import torch
from PIL import Image
import open_guard_training_v1 as exp
from rotation_occlusion_audit_v1 import exact
from buctd_core import prepare_inputs, condition_points
from buctd_domain import verify
from recovery_probe import read, digest, atomic_json


def run(a):
    prov,intake,labels,rest=exp.source_contract(a);cp=verify(a.output/'cache',prov)
    if cp['status']!='complete' or len(cp['completed'])!=8 or cp['actual_full_model_forwards']!=8:
        raise ValueError('Incomplete new raw cache')
    manifest=read(a.output/'report_manifest.json')
    if manifest['contract']!=prov:raise ValueError('Changed report provenance')
    for name,sha in manifest['files'].items():
        if digest(a.output/name)!=sha:raise ValueError('Changed report artifact')
    doc=read(a.output/'prepared.json');options=copy.copy(a);options.intake=a.new_intake
    api,official=exp.base.prior.load_official(a);byid={r['image']:r for r in intake['rows']}
    calls=0;max_delta=0.;regions=0;new_ids=set()
    for i,job in enumerate(doc['jobs'][28:]):
        entry=exp.row(a,job);label=next(f for f in labels['frames'] if f['image_id']==entry['image_id'])
        new_ids.add(entry['image_id'])
        rgb,boxes,xy,valid,shape=exp.base.prior.new_pixels(options,byid[entry['image_id']],label,entry['flip'])
        inputs=prepare_inputs(rgb,boxes,xy,valid,api,'prenet')
        expected=exp.base.prior.target_entry(label,entry['flip'],shape,inputs,api)
        for key in ('targets','mask','points'):
            if not exact(expected[key],entry[key]):raise ValueError('Changed partial visible targets')
        if valid[:,11:].any() or [exp.base.array_sha(v) for v in inputs[0]]!=entry['input_sha256']:
            raise ValueError('Lower leakage or changed RGB/upper inputs')
        regions+=len(entry['points'])
        if i in (0,3,6):
            fresh=exp.base.prior.capture(official,inputs[0]);calls+=1
            for key in ('features','teacher'):
                max_delta=max(max_delta,float((fresh[key]-entry[key]).abs().max()))
            for x,y in zip(fresh['branches'],entry['branches']):max_delta=max(max_delta,float((x-y).abs().max()))
    if max_delta>1e-6 or new_ids&set(exp.excluded_ids(labels)):raise ValueError('Quarantined frame used or cache differs')
    del official;torch.cuda.empty_cache()
    arms={};initial=[];updates=0
    for arm in exp.ARMS:
        cp=verify(a.output/arm,exp.training_prov(a,prov,arm))
        if cp['status']!='complete' or cp['step']!=80:raise ValueError('Incomplete new learning')
        final=torch.load(a.output/arm/cp['state_file'],weights_only=True)
        if len(final['history'])!=80 or [h['input_index'] for h in final['history']]!=exp.input_order(arm):
            raise ValueError('Different predeclared old/new data budget')
        initial.append(cp['initial_fingerprints'])
        model,_=exp.component(a);opt=exp.base.optimizer(model,'module_clean')
        if opt.state:raise ValueError('Optimizer should start reset for both arms')
        before=torch.load(a.output/arm/'state_020.pt',weights_only=True)
        model.restore(before['learned']);opt.load_state_dict(before['optimizer']);frozen=exp.base.prior.frozen_fingerprint(model)
        history=list(before['history'])
        for step in range(20,40):
            index=exp.input_order(arm)[step];entry=exp.row(a,doc['jobs'][index])
            parts=exp.base.update(model,opt,entry,'module_clean');updates+=1
            history.append(dict(step=step+1,input_index=index,image_id=entry['image_id'],group=doc['jobs'][index]['group'],**parts))
        expected=torch.load(a.output/arm/'state_040.pt',weights_only=True)
        if not exact(model.learned_state(),expected['learned']) or not exact(opt.state_dict(),expected['optimizer']) or history!=expected['history']:
            raise ValueError('New training resume differs')
        if exp.base.prior.frozen_fingerprint(model)!=frozen:raise ValueError('BN/frozen changed')
        arms[arm]=dict(main_updates=80,new_data_updates=sum(h['group']=='new' for h in final['history']),
            exact_resume_20_to_40=True,trainable_parameters=cp['trainable_parameters'],frozen_BN_unchanged=True)
        del model,opt,before,expected,final;torch.cuda.empty_cache()
    if initial[0]!=initial[1]:raise ValueError('Different starting trained model')
    task=rest[-1]['tasks'][2];probes={}
    for arm in exp.ARMS:
        api,official=exp.base.prior.load_official(a)
        state=torch.load(a.output/arm/'state_080.pt',weights_only=True)['learned']
        official.stage4[-1].load_state_dict(state['module'],strict=True)
        official.final_layer=exp.base.OwnerHead(official.final_layer).cuda()
        official.final_layer.load_state_dict(state['head'],strict=True);official.eval()
        xy,valid=condition_points(task,'rtmo_upper',None)
        inputs=prepare_inputs(np.asarray(Image.open(task['image']).convert('RGB')),
            np.asarray([s['detector_box'] for s in task['slots']]),xy,valid,api,'prenet')
        cond=api[2].flip_hm(torch.from_numpy(inputs[0][:,3:]).clone(),api[1],torch.from_numpy(inputs[3]).clone(),torch.from_numpy(inputs[4]).clone())
        tensors=(inputs[0],np.concatenate((inputs[0][:,:3,:,:,][:,:,:,::-1].copy(),cond.numpy()),axis=1))
        model,_=exp.loaded(a,arm,prov);diffs=[]
        with torch.no_grad():
            for flip,tensor in enumerate(tensors):
                output=official(torch.from_numpy(tensor).cuda()).cpu();calls+=1
                cached=torch.load(a.cache/'cache'/f'eval_002_{flip}.pt',weights_only=True)
                if [exp.base.array_sha(v) for v in tensor]!=cached['input_sha256']:raise ValueError('Fresh RGB mismatch')
                diffs.append(float((model(cached,True).cpu()-output).abs().max()))
        if max(diffs)>1e-6:raise ValueError('Assembled adapted model differs')
        probes[arm]=dict(full_model_forwards=2,max_map_delta=max(diffs))
        del model,official,state;torch.cuda.empty_cache()
    for name,sha in rest[-1]['protected'].items():
        if digest(a.root/name)!=sha:raise ValueError('Protected originals changed')
    a.audit_output.mkdir(parents=True,exist_ok=True)
    atomic_json(a.audit_output/'audit.json',dict(new_pair_inputs=8,new_AI_augmented_regions=regions,
        new_real_frames_used=4,quarantined_frames=exp.excluded_ids(labels),new_independent_athlete_groups=0,
        fresh_cache_max_delta=max_delta,main_optimizer_updates=160,additional_disposable_resume_updates=updates,
        additional_fresh_full_model_forwards=calls,arms=arms,fresh_assembled_models=probes,
        common_initial_model_identical=True,optimizer_reset_in_both=True,lower_prompt_leakage=False,
        protected_originals_unchanged=True,default_pipeline_changed=False,independent_accuracy=None,
        summary_sha256=digest(a.output/'summary.json'),audit_code_sha256=digest(Path(__file__))))
    print(read(a.audit_output/'audit.json'),flush=True)


if __name__=='__main__':
    p=exp.defaults();p.add_argument('--audit-output',type=Path,default=Path('output/open_guard_audit_v1'));run(p.parse_args())
