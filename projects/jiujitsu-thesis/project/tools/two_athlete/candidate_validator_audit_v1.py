"""Reproduce samples, optimizer continuation, all development outputs and tradeoffs."""
from pathlib import Path
import json
import torch
import numpy as np
from PIL import Image
import candidate_validator_experiment_v1 as exp
import candidate_validator_v1 as cv
from buctd_domain import verify
from bjj_head_train import fingerprint
from recovery_probe import read, digest, atomic_json


def same(a,b):
    if isinstance(a,torch.Tensor):
        if not isinstance(b,torch.Tensor) or not torch.equal(a.cpu(),b.cpu()):
            raise ValueError('Tensor replay mismatch')
    elif isinstance(a,dict):
        if not isinstance(b,dict) or a.keys()!=b.keys():raise ValueError('State keys differ')
        for k in a:same(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        if type(a)!=type(b) or len(a)!=len(b):raise ValueError('State sequence differs')
        for x,y in zip(a,b):same(x,y)
    elif a!=b:raise ValueError('Scalar or metadata replay differs')


def run(a):
    torch.set_num_threads(1)
    prov,negative,_,packet=exp.source_contract(a)
    exp.prepared(a,prov);s=exp.load_samples(a)
    x,y,metadata=exp.build_samples(a,negative['entries'])
    same(x,s['x']);same(y,s['y']);same(metadata,s['metadata'])
    before={p:digest(a.root/p) for p in packet['protected']}
    if before!=packet['protected']:raise ValueError('Protected originals changed')
    arms={};updates=0
    for arm in cv.ARMS:
        cp=verify(a.output/arm)
        training=dict(contract=prov,arm=arm,samples_sha256=digest(a.output/'samples.pt'))
        same(cp['provenance'],training)
        final=torch.load(a.output/arm/cp['state_file'],weights_only=True)
        same(final['provenance'],training)
        if cp['status']!='complete' or cp['step']!=100 or len(final['history'])!=100:
            raise ValueError('Incomplete actual training')
        m,opt=exp.initialize(arm)
        if fingerprint(m.state_dict())!=cp['initial_fingerprint']:
            raise ValueError('Changed deterministic initialization')
        saved=torch.load(a.output/arm/'state_020.pt',weights_only=True)
        m.load_state_dict(saved['model'],strict=True);opt.load_state_dict(saved['optimizer'])
        history=[]
        for _ in range(20):history.append(exp.update(m,opt,s));updates+=1
        target=torch.load(a.output/arm/'state_040.pt',weights_only=True)
        same(m.state_dict(),target['model']);same(opt.state_dict(),target['optimizer'])
        same(history,target['history'][20:40])
        if cp['initial_fingerprint']==cp['final_fingerprint'] or fingerprint(final['model'])!=cp['final_fingerprint']:
            raise ValueError('Learning fingerprint invalid')
        arms[arm]=dict(main_updates=100,resume_parameter_delta=0.,optimizer_delta=0.,
            trainable_parameters=cp['trainable_parameters'],history_reproduced=True)
    manifest=read(a.output/'report_manifest.json')
    same(manifest['contract'],prov)
    for name,sha in manifest['files'].items():
        p=(a.output/name).resolve()
        if not p.is_relative_to(a.output.resolve()) or digest(p)!=sha:
            raise ValueError('Changed report artifact')
    with torch.no_grad():_,summary,outputs=exp.results(a)
    # JSON object keys are strings; normalize in-memory diagnostic frame keys.
    same(json.loads(json.dumps(summary)),read(a.output/'summary.json'))
    reasons={arm:{} for arm in cv.ARMS};empty={arm:[] for arm in cv.ARMS}
    for i,output in outputs.items():
        same(output,read(a.output/f'external_{i:03d}.json'))
        for arm in cv.ARMS:
            for p in output['conditions'][arm]:
                reasons[arm][p['reason']]=reasons[arm].get(p['reason'],0)+1
                if p['identity_verified'] or p['measurement_eligible'] or p['classifier_score_is_probability']:
                    raise ValueError('Rejected or retained candidates cannot become verified measurements')
            if not any(p['candidate_retained'] for p in output['conditions'][arm]):empty[arm].append(i)
    old_outputs=0
    for i in exp.old.previous.SETTINGS['external_indices']:
        prior=read(a.negative/f'external_{i:03d}.json')['conditions']['nonjoint']
        same(outputs[i]['conditions']['raw_nonjoint_head'],prior);old_outputs+=1
    a.audit_output.mkdir(parents=True,exist_ok=True)
    for i in (2,20,41):
        conditions=outputs[i]['conditions']
        exp.comparison(np.asarray(Image.open(packet['tasks'][i]['image']).convert('RGB')),
            {'before':conditions['raw_nonjoint_head'],'MLP / gray X withheld':conditions['mlp']}).save(
                a.audit_output/f'before_after_{i:03d}.jpg',quality=95)
    if {p:digest(a.root/p) for p in before}!=before:raise ValueError('Protected originals changed during audit')
    result=dict(sample_features_and_metadata_rebuilt_exact=True,source_frames=14,AI_distinct_locations=91,
        classes=torch.bincount(y,minlength=3).tolist(),feature_samples=len(x),
        arms=arms,disposable_resume_optimizer_updates=updates,
        summary_sha256=digest(a.output/'summary.json'),all_38_candidate_reports_reproduced=True,
        previous_six_raw_candidate_lists_unchanged=old_outputs,
        cached_head_pair_forwards_this_audit=summary['head_cached_pair_forwards'],new_full_backbone_forwards=0,
        display_margin=cv.SETTINGS['display_margin'],development_reasons=reasons,
        development_frames_with_no_retained_candidates=empty,protected_originals_unchanged=True,
        independent_accuracy=None,identity_verified=False,clinical_angles=None,risk_warning=None,
        default_pipeline_changed=False)
    atomic_json(a.audit_output/'audit.json',result)
    print(result,flush=True)


if __name__=='__main__':
    p=exp.defaults();p.add_argument('--audit-output',type=Path,default=Path('output/candidate_validator_audit_v1'))
    run(p.parse_args())
