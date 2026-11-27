"""Replay weak owner features and causal reports without granting GT status."""
import json
from pathlib import Path
import torch
import numpy as np
from PIL import Image,ImageDraw
import linked_owner_experiment_v1 as exp
import linked_owner_v1 as link
from candidate_validator_audit_v1 import same
from buctd_core import vendor_api
from buctd_domain import verify
from bjj_head_train import fingerprint
from recovery_probe import read,digest,atomic_json


def run(a):
    torch.set_num_threads(1)
    prov,negative,_,packet=exp.source_contract(a);doc=exp.prepared(a,prov);s=exp.load_samples(a)
    protected={p:digest(a.root/p) for p in packet['protected']}
    if protected!=packet['protected']:raise ValueError('Protected original changed')
    oldhash={str(a.validator/'report_manifest.json'):digest(a.validator/'report_manifest.json'),
        str(a.negative/'nonjoint/progress.json'):digest(a.negative/'nonjoint/progress.json')}
    rebuilt=exp.build_samples(a,negative,vendor_api(a.vendor,a.runtime,'prenet'))
    for key in ('x','y','metadata','excluded','proposed_weak_owned_points','role','independent_ground_truth','weak_train_only'):
        same(rebuilt[key],s[key])
    arms={};updates=0
    for arm in link.ARMS:
        expected=dict(contract=prov,arm=arm,samples_sha256=digest(a.output/'samples.pt'))
        cp=verify(a.output/arm,expected);final=torch.load(a.output/arm/cp['state_file'],weights_only=True)
        if cp['status']!='complete' or cp['step']!=100 or len(final['history'])!=100:
            raise ValueError('Incomplete real training')
        same(final['provenance'],expected)
        m,opt=exp.initialize(arm)
        if fingerprint(m.state_dict())!=cp['initial_fingerprint']:raise ValueError('Different initialization')
        state=torch.load(a.output/arm/'state_020.pt',weights_only=True)
        m.load_state_dict(state['model'],strict=True);opt.load_state_dict(state['optimizer'])
        history=[]
        for _ in range(20):history.append(exp.update(m,opt,s,arm));updates+=1
        target=torch.load(a.output/arm/'state_040.pt',weights_only=True)
        same(m.state_dict(),target['model']);same(opt.state_dict(),target['optimizer']);same(history,target['history'][20:40])
        if cp['final_fingerprint']!=fingerprint(final['model']) or cp['initial_fingerprint']==cp['final_fingerprint']:
            raise ValueError('Invalid actual-learning fingerprint')
        arms[arm]=dict(main_optimizer_updates=100,resume_parameter_delta=0.,optimizer_delta=0.,
            trainable_parameters=link.DIMS[arm],history_reproduced=True)
    manifest=read(a.output/'report_manifest.json');same(manifest['contract'],prov)
    for name,sha in manifest['files'].items():
        p=(a.output/name).resolve()
        if not p.is_relative_to(a.output.resolve()) or digest(p)!=sha:raise ValueError('Changed report artifact')
    with torch.no_grad():_,summary,outputs=exp.results(a)
    same(json.loads(json.dumps(summary)),read(a.output/'summary.json'))
    causal_checks=0;retained=0;reassigned={arm:0 for arm in link.ARMS}
    for i,result in outputs.items():
        same(result,read(a.output/f'external_{i:03d}.json'))
        baseline=read(a.validator/f'external_{i:03d}.json')['conditions']['mlp']
        same(result['conditions']['anatomy_only'],baseline)
        for arm in link.ARMS:
            reassigned[arm]+=sum(p['candidate_retained'] and p['source_owner']!=p['owner'] for p in result['conditions'][arm])
        for name,points in result['conditions'].items():
            if name=='anatomy_only':continue
            for p in points:
                source=baseline[p['source_candidate_index']]
                same(p['xy'],source['xy'])
                if p['source_owner']!=source['owner'] or p['kind']!=source['kind']:
                    raise ValueError('Changed source point semantics')
                if p['identity_verified'] or p['measurement_eligible'] or p['owner_score_is_probability'] or p['side']!='unknown' or p['clinical_angles'] is not None or p['risk_warning'] is not None:
                    raise ValueError('Unverified output promoted to measured anatomy')
                if name.endswith('_causal'):
                    causal_checks+=1
                    support=p['past_support_pts']
                    if support is not None and not support<result['pts_s']:raise ValueError('Future memory')
                    if p['candidate_retained']:
                        retained+=1
                        if p['confirmation_streak']<link.SETTINGS['confirmations'] or support is None:
                            raise ValueError('Unconfirmed causal output')
                if p['candidate_retained'] and p['assigned_owner']!=p['owner']:
                    raise ValueError('Inconsistent assigned owner')
    if {p:digest(a.root/p) for p in protected}!=protected or any(digest(Path(p))!=sha for p,sha in oldhash.items()):
        raise ValueError('Frozen original/source changed during audit')
    a.audit_output.mkdir(parents=True,exist_ok=True)
    for i in (2,20,41):
        rgb=np.asarray(Image.open(packet['tasks'][i]['image']).convert('RGB'))
        conditions=outputs[i]['conditions']
        exp.render(rgb,{'before anatomy only':conditions['anatomy_only'],
            'pelvis route + causal (unverified)':conditions['pelvis_path_causal']}).save(a.audit_output/f'before_after_{i:03d}.jpg',quality=95)
    for i in (20,32):
        im=Image.open(packet['tasks'][i]['image']).convert('RGB');draw=ImageDraw.Draw(im)
        points=outputs[i]['conditions']['pelvis_path']
        anchor_pair=next((p['body_anchors'] for p in points if p['body_anchors'] is not None),None)
        if anchor_pair is not None:
            for anchor in anchor_pair:
                color='#007d91' if anchor['owner_condition']==0 else '#c45500'
                upper=anchor['upper_xy'];hip=anchor['predicted_pelvis_xy']
                draw.line([tuple(upper),tuple(hip)],fill=color,width=2)
                for xy,label in ((upper,'upper'),(hip,'predicted pelvis')):
                    x,y=xy;draw.rectangle((x-5,y-5,x+5,y+5),outline=color,width=2)
                    draw.text((x+7,y),f"{anchor['owner_condition']}:{label}",fill=color,stroke_width=1,stroke_fill='white')
        panel=Image.new('RGB',(640,400),'white');panel.paste(im,(0,40));d=ImageDraw.Draw(panel)
        d.text((8,8),'Upper anchors and predicted pelvis route / NOT measured anatomy',fill='black')
        d.text((8,24),'Colors: provisional owner 0 / 1; straight lines are feature sampling',fill='black')
        panel.save(a.audit_output/f'route_anchors_{i:03d}.jpg',quality=95)
    result=dict(all_paired_training_features_and_exclusions_reproduced=True,
        training_frames=doc['training_frames'],AI_owned_locations=doc['distinct_AI_owned_locations'],
        augmented_AI_owned_variants=doc['shared_supported_AI_owned_variants'],
        arms=arms,disposable_resume_optimizer_updates=updates,
        all_38_candidate_reports_and_summary_reproduced=True,
        prior_38_anatomy_candidate_lists_unchanged=True,all_output_coordinates_from_current_sources=True,
        causal_point_checks=causal_checks,causally_retained_current_candidates=retained,
        development_reassigned_current_candidates=reassigned,
        summary_sha256=digest(a.output/'summary.json'),new_full_backbone_forwards=0,
        new_cached_heatmap_head_forwards=0,protected_originals_unchanged=True,
        independent_accuracy=None,identity_verified=False,clinical_angles=None,risk_warning=None,
        default_pipeline_changed=False)
    atomic_json(a.audit_output/'audit.json',result);print(result,flush=True)


if __name__=='__main__':
    p=exp.defaults();p.add_argument('--audit-output',type=Path,default=Path('output/linked_owner_audit_v1'))
    run(p.parse_args())
