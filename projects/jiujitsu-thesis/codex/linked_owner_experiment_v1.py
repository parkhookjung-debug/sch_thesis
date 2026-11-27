"""Matched weak owner contrasts: local vs upper route vs predicted pelvis route."""
import copy
import hashlib
import os
from collections import Counter
from pathlib import Path
import torch
import numpy as np
from PIL import Image,ImageDraw
import candidate_validator_experiment_v1 as prior
import candidate_validator_v1 as anatomy
import linked_owner_v1 as link
from buctd_core import vendor_api,prepare_inputs
from buctd_domain_data import training_pixels
from buctd_domain import verify,register
from ai_owner_train import merged
from recovery_probe import read,digest,atomic_json
from bjj_head_train import save_state,fingerprint

CODE=('linked_owner_v1.py','linked_owner_experiment_v1.py')


def prior_args(a):
    b=copy.copy(a);b.output=a.validator
    return b


def source_contract(a):
    b=prior_args(a);old,negative,labels,packet=prior.source_contract(b)
    prior.prepared(b,old)
    manifest=read(a.validator/'report_manifest.json')
    if manifest['contract']!=old:raise ValueError('Changed previous candidate contract')
    for name,sha in manifest['files'].items():
        p=(a.validator/name).resolve()
        if not p.is_relative_to(a.validator.resolve()) or digest(p)!=sha:
            raise ValueError('Changed frozen candidate report')
    prov=dict(previous=old,settings=link.SETTINGS,
        code={n:digest(Path(__file__).with_name(n)) for n in CODE},
        validator_manifest_sha256=digest(a.validator/'report_manifest.json'),
        validator_model_sha256=digest(a.validator/'mlp/progress.json'),
        packages=dict(torch=str(torch.__version__),numpy=str(np.__version__)),
        publisher_AI_weak_only=True,independent_accuracy=None,
        default_pipeline_changed=False)
    return prov,negative,labels,packet


def reconstruct(a,row,api,pairs,new_rows,new_labels):
    key=row['image_id']
    if key in pairs:
        rgb,boxes,xy,_,valid=training_pixels(pairs[key],row['flip'])
    else:
        rgb,boxes,xy,valid,_=prior.old.previous.new_pixels(a,new_rows[key],new_labels[key],row['flip'])
    inputs=prepare_inputs(rgb,boxes,xy,valid,api,'prenet')
    hashes=[hashlib.sha256(v.tobytes()).hexdigest() for v in inputs[0]]
    if hashes!=row['input_sha256'] or not np.array_equal(inputs[1],row['centers'].numpy()) or not np.array_equal(inputs[2],row['scales'].numpy()):
        raise ValueError('Upper anchors must come from the exact cached RGB/condition input')
    return xy,valid


def build_samples(a,negative,api):
    pairs={p['image_id']:p for p in read(a.domain/'prepared.json')['pairs']}
    new_rows={r['image']:r for r in read(a.intake/'intake.json')['rows']}
    new_labels={r['image_id']:r for r in read(a.labels)['frames']}
    arrays={arm:[] for arm in link.ARMS};owners=[];metadata=[];excluded=[];proposed=0
    for entry in negative['entries']:
        row=prior.old.data_row(prior.previous_args(prior_args(a)),entry)
        xy,valid=reconstruct(a,row,api,pairs,new_rows,new_labels)
        for index,point in enumerate(row['points']):
            if not point['ranking_eligible']:continue
            proposed+=1
            display=api[2].transform_preds(point['heatmap_xy'].numpy()[None],
                row['centers'][point['owner']].numpy(),row['scales'][point['owner']].numpy(),[72,96])[0]
            results={arm:link.evidence(row['features'],row['teacher'],row,xy,valid,display,arm,api[2]) for arm in link.ARMS}
            meta=dict(image_id=row['image_id'],flip=row['flip'],point_index=index,
                kind=point['kind'],AI_target_owner=point['owner'],
                role='licensed_AI_weak_train',independent_ground_truth=False)
            failures={arm:value[1] for arm,value in results.items() if value[0] is None}
            if failures:
                excluded.append(dict(meta,failures=failures));continue
            for arm in link.ARMS:arrays[arm].append(results[arm][0])
            owners.append(point['owner']);metadata.append(meta)
    if proposed!=70 or len(owners)<12 or len(set(owners))!=2:
        raise ValueError('Changed bounded ownership sample scope or insufficient shared support')
    return dict(x={arm:torch.stack(values) for arm,values in arrays.items()},
        y=torch.tensor(owners,dtype=torch.float32),metadata=metadata,excluded=excluded,
        proposed_weak_owned_points=proposed,role='licensed_AI_weak_train',
        independent_ground_truth=False,weak_train_only=True)


def prepare(a):
    torch.set_num_threads(1)
    prov,negative,_,_=source_contract(a)
    if (a.output/'prepared.json').exists():prepared(a,prov);print('Owner evidence preparation verified; zero new forwards');return
    api=vendor_api(a.vendor,a.runtime,'prenet');samples=build_samples(a,negative,api)
    samples['normalization']={arm:link.normalize_fit(x) for arm,x in samples['x'].items()}
    save_state(a.output/'samples.pt',samples)
    doc=dict(contract=prov,samples_sha256=digest(a.output/'samples.pt'),
        proposed_AI_owned_variants=70,shared_supported_AI_owned_variants=len(samples['y']),
        distinct_AI_owned_locations=len({(m['image_id'],m['point_index']) for m in samples['metadata']}),
        training_frames=len({m['image_id'] for m in samples['metadata']}),source_frames_considered=14,
        target_owner_counts=[int((samples['y']==o).sum()) for o in (0,1)],
        excluded=samples['excluded'],new_full_backbone_forwards=0,
        independent_accuracy=None,default_pipeline_changed=False)
    atomic_json(a.output/'prepared.json',doc)
    print({k:v for k,v in doc.items() if k not in ('contract','excluded')},flush=True)


def prepared(a,prov):
    doc=read(a.output/'prepared.json')
    if doc['contract']!=prov or digest(a.output/'samples.pt')!=doc['samples_sha256']:
        raise ValueError('Changed owner sample contract; use a new output')
    return doc


def load_samples(a):
    s=torch.load(a.output/'samples.pt',weights_only=True)
    if s['role']!='licensed_AI_weak_train' or s['weak_train_only'] is not True or s['independent_ground_truth'] is not False:
        raise ValueError('Development labels cannot optimize ownership')
    if s['y'].ndim!=1 or not torch.isin(s['y'],torch.tensor([0.,1.])).all() or len(set(s['y'].tolist()))!=2:
        raise ValueError('Two weak owner classes required')
    if len(s['metadata'])!=len(s['y']) or any(m['role']!=s['role'] or m['independent_ground_truth'] is not False or m['AI_target_owner']!=int(s['y'][i]) for i,m in enumerate(s['metadata'])):
        raise ValueError('Mixed label roles')
    if set(s['x'])!=set(link.ARMS) or set(s['normalization'])!=set(link.ARMS):
        raise ValueError('Incomplete comparison arms')
    for arm,x in s['x'].items():
        if x.shape!=(len(s['y']),2,link.DIMS[arm]):raise ValueError('Unmatched sample budgets')
        mean,scale=link.normalize_fit(x);saved=s['normalization'][arm]
        if not torch.equal(mean,saved[0]) or not torch.equal(scale,saved[1]):
            raise ValueError('Normalization was not fitted only to licensed training data')
    return s


def initialize(arm):
    torch.set_num_threads(1);torch.manual_seed(link.SETTINGS['seed']);torch.use_deterministic_algorithms(True)
    m=link.model(arm)
    return m,torch.optim.AdamW(m.parameters(),lr=link.SETTINGS['lr'],weight_decay=0.)


def update(m,opt,s,arm):
    opt.zero_grad(set_to_none=True)
    mean,scale=s['normalization'][arm]
    value=link.logits(m,s['x'][arm],mean,scale)
    counts=torch.stack([(s['y']==o).sum() for o in (0,1)]).float()
    weights=1/counts[s['y'].long()]
    loss=(torch.nn.functional.binary_cross_entropy_with_logits(value,s['y'],reduction='none')*weights).sum()/weights.sum()
    loss.backward();norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
    if not torch.isfinite(loss) or not torch.isfinite(norm):raise ValueError('Nonfinite ownership training')
    opt.step();return float(loss.detach())


def train(a):
    prov,*_=source_contract(a);prepared(a,prov)
    training=dict(contract=prov,arm=a.arm,samples_sha256=digest(a.output/'samples.pt'))
    folder=a.output/a.arm
    if (folder/'progress.json').exists():
        cp=verify(folder,training)
        if cp['status']=='complete':print('Completed owner head verified; zero new updates');return
    else:cp=dict(provenance=training,status='in_progress',step=0,files={})
    m,opt=initialize(a.arm);s=load_samples(a);history=[];initial=fingerprint(m.state_dict())
    if cp['step']:
        state=torch.load(folder/cp['state_file'],weights_only=True)
        m.load_state_dict(state['model'],strict=True);opt.load_state_dict(state['optimizer']);history=state['history']
    limit=min(a.limit or 100,100)
    for step in range(cp['step'],limit):
        history.append(update(m,opt,s,a.arm))
        if (step+1)%20==0 or step+1==limit:
            name=f'state_{step+1:03d}.pt'
            save_state(folder/name,dict(provenance=training,model=m.state_dict(),optimizer=opt.state_dict(),history=history,step=step+1))
            cp.update(step=step+1,state_file=name,status='complete' if step+1==100 else 'in_progress',
                trainable_parameters=sum(p.numel() for p in m.parameters()),initial_fingerprint=initial,final_fingerprint=fingerprint(m.state_dict()))
            register(folder,cp,[name]);print(a.arm,step+1,history[-1],flush=True)


def loaded(a,arm):
    training=dict(contract=read(a.output/'prepared.json')['contract'],arm=arm,samples_sha256=digest(a.output/'samples.pt'))
    cp=verify(a.output/arm,training)
    if cp['status']!='complete' or cp['step']!=100:raise ValueError('Incomplete ownership arm')
    m,_=initialize(arm);m.load_state_dict(torch.load(a.output/arm/cp['state_file'],weights_only=True)['model'],strict=True)
    return m.eval()


def fit_metrics(m,s,arm):
    with torch.no_grad():values=link.logits(m,s['x'][arm],*s['normalization'][arm])
    correct=(values>0)==s['y'].bool()
    return dict(role='AI_weak_training_fit_only_not_identity_accuracy',variants=len(values),
        correct_sign_against_AI_weak_owner=int(correct.sum()),
        curves=[dict(margin=t,retained=int((values.abs()>t).sum()),
            retained_AI_sign_agreement=int((correct&(values.abs()>t)).sum()),
            retained_AI_sign_disagreement=int((~correct&(values.abs()>t)).sum())) for t in link.SETTINGS['owner_margins']],
        independent_accuracy=None)


def owner_points(baseline,row,features,teacher,xy,valid,m,s,arm,classifier,anatomy_samples,transforms,margin):
    out=[]
    for i,candidate in enumerate(baseline):
        p=copy.deepcopy(candidate);p.update(source_owner=candidate['owner'],source_candidate_index=i,
            assigned_owner=None,owner_logit_margin=None,owner_logit_contrast=None,
            identity_verified=False,measurement_eligible=False,side='unknown',
            owner_score_is_probability=False,clinical_angles=None,risk_warning=None,
            body_anchors=None,body_route_is_anatomy_observation=False)
        if not p['candidate_retained']:
            p['reason']='prior_anatomy_'+p['reason'];out.append(p);continue
        vectors,anchors=link.evidence(features,teacher,row,xy,valid,p['xy'],arm,transforms)
        if vectors is None:
            p.update(candidate_retained=False,reason=anchors);out.append(p);continue
        value=float(link.logits(m,vectors[None],*s['normalization'][arm])[0])
        d=link.decide(value,margin);p.update(d,body_anchors=anchors)
        if not d['ownership_retained']:
            p.update(candidate_retained=False,reason='owner_logit_margin_insufficient');out.append(p);continue
        owner=d['proposed_owner'];at=link.project(row,owner,p['xy'],transforms)
        class_logits=prior.classify_point(classifier,anatomy_samples,features,owner,at)
        if class_logits is None or not anatomy.decision(class_logits,0 if p['kind']=='knee' else 1,anatomy.SETTINGS['display_margin'])['candidate_retained']:
            p.update(candidate_retained=False,reason='assigned_owner_anatomy_disagreement');out.append(p);continue
        p.update(owner=owner,assigned_owner=owner,candidate_retained=True,
            reason='reassigned_owner_unverified' if owner!=p['source_owner'] else 'source_owner_contrast_consistent_unverified')
        out.append(p)
    return link.exclusive(out)


def render(rgb,conditions):
    canvas=Image.new('RGB',(640*len(conditions),412),'white');draw=ImageDraw.Draw(canvas)
    for col,(name,points) in enumerate(conditions.items()):
        im=Image.fromarray(rgb);d=ImageDraw.Draw(im)
        for p in points:
            x,y=p['xy'];keep=p['candidate_retained'];color=('#007d91' if p['owner']==0 else '#c45500') if keep else '#777777'
            if keep:d.ellipse((x-4,y-4,x+4,y+4),outline=color,width=2)
            else:d.line((x-4,y-4,x+4,y+4),fill=color,width=2);d.line((x-4,y+4,x+4,y-4),fill=color,width=2)
            d.text((x+5,y),f"{p['owner']}:{p['kind'][0]}",fill=color,stroke_width=1,stroke_fill='white')
        canvas.paste(im,(col*640,52));draw.text((col*640+8,8),name,fill='black')
        draw.text((col*640+8,28),'gray X withheld / ownership remains unverified',fill='black')
    return canvas


def merged_teacher(row,api):
    back=torch.from_numpy(api[2].flip_back(row['flipped_teacher'].numpy().copy(),api[1].flip_pairs).copy())
    back[:,:,:,1:]=back.clone()[:,:,:,0:-1]
    return (row['teacher']+back)*.5


def results(a):
    prov,_,_,packet=source_contract(a);doc=prepared(a,prov);s=load_samples(a)
    models={arm:loaded(a,arm) for arm in link.ARMS}
    b=prior_args(a);classifier=prior.loaded(b,'mlp');anatomy_samples=prior.load_samples(b)
    api=vendor_api(a.vendor,a.runtime,'prenet');memories={arm:link.CausalConfirmation() for arm in link.ARMS}
    counts=Counter();reasons={arm:Counter() for arm in (*link.ARMS,*[x+'_causal' for x in link.ARMS])};outputs={}
    sweeps={arm:{str(t):dict(retained=0,reassigned=0) for t in link.SETTINGS['owner_margins']} for arm in link.ARMS}
    with torch.no_grad():
        for i,task in enumerate(packet['tasks']):
            if not task['slots']:continue
            row=torch.load(a.domain/'cache'/f'eval_{i:03d}.pt',weights_only=True)
            if row['role']!='external_development' or row['weak_train_only'] is not False or row['source_image_sha256']!=task['image_sha256']:
                raise ValueError('Different quarantined development row')
            xy=np.asarray(row['condition_xy'],dtype=float);valid=np.asarray(row['condition_valid'],dtype=bool)
            features=merged(row['features'],row['flipped_features']);teacher=merged_teacher(row,api)
            baseline=read(a.validator/f'external_{i:03d}.json')['conditions']['mlp']
            conditions={'anatomy_only':baseline}
            ids=[slot['track_id'] for slot in task['slots']]
            if len(set(ids))!=2:raise ValueError('Distinct provisional upper IDs required')
            epoch=(task['clip'],task['shot'],tuple(ids))
            spans=np.array([np.linalg.norm(xy[o,5]-xy[o,6]) if valid[o,5:7].all() else 0. for o in (0,1)])
            for arm,m in models.items():
                for margin in link.SETTINGS['owner_margins']:
                    points=owner_points(baseline,row,features,teacher,xy,valid,m,s,arm,classifier,anatomy_samples,api[2],margin)
                    sweeps[arm][str(margin)]['retained']+=sum(p['candidate_retained'] for p in points)
                    sweeps[arm][str(margin)]['reassigned']+=sum(p['candidate_retained'] and p['owner']!=p['source_owner'] for p in points)
                    if margin==link.SETTINGS['display_margin']:conditions[arm]=points
                conditions[arm+'_causal']=memories[arm].step(conditions[arm],task['pts_s'],epoch,spans)
            for name,points in conditions.items():
                counts[name]+=sum(p['candidate_retained'] for p in points)
                if name!='anatomy_only':reasons[name].update(p['reason'] for p in points)
            outputs[i]=dict(index=i,clip=task['clip'],frame=task['frame'],pts_s=task['pts_s'],
                shot=task['shot'],provisional_upper_track_ids=ids,conditions=conditions,
                role='previously_used_development_not_independent_test',independent_accuracy=None,
                identity_verified=False,measurement_eligible=False,clinical_angles=None,risk_warning=None)
    summary=dict(settings=link.SETTINGS,training={k:v for k,v in doc.items() if k not in ('contract','excluded')},
        weak_owner_training_fit_only={arm:fit_metrics(m,s,arm) for arm,m in models.items()},
        development_frames=len(outputs),development_clips=2,development_retained=dict(counts),
        development_reasons={arm:dict(values) for arm,values in reasons.items()},development_owner_margin_sweeps=sweeps,
        actual_main_optimizer_updates={arm:100 for arm in link.ARMS},
        trainable_parameters=link.DIMS,new_training_videos=0,new_independent_athlete_groups=0,
        new_user_annotations=0,new_full_backbone_forwards=0,new_cached_heatmap_head_forwards=0,
        independent_accuracy=None,identity_verified=False,clinical_angles=None,risk_warning=None,
        default_pipeline_changed=False,body_routes_are_predicted_feature_sampling_not_observed_anatomy=True)
    return prov,summary,outputs


def report(a):
    prov,summary,outputs=results(a);packet=read(a.source/'packet.json');files=[]
    for i,doc in outputs.items():
        path=a.output/f'external_{i:03d}.json';atomic_json(path,doc);files.append(path)
        if i in prior.old.previous.SETTINGS['external_indices']:
            rgb=np.asarray(Image.open(packet['tasks'][i]['image']).convert('RGB'));conditions=doc['conditions']
            for name,selected in [('comparison',{k:conditions[k] for k in ('anatomy_only',*link.ARMS)}),
                                  ('causal',{k:conditions[k] for k in ('anatomy_only','pelvis_path','pelvis_path_causal')})]:
                path=a.output/f'{name}_{i:03d}.jpg';render(rgb,selected).save(path,quality=95);files.append(path)
    path=a.output/'summary.json';atomic_json(path,summary);files.append(path)
    atomic_json(a.output/'report_manifest.json',dict(contract=prov,files={p.name:digest(p) for p in files}))
    print('weak fit',summary['weak_owner_training_fit_only'],flush=True)
    print('development retained',summary['development_retained'],flush=True)


def defaults():
    p=prior.defaults();p.add_argument('--validator',type=Path,default=Path('D:/Assign/JIUJITSU/data/derived/two_athlete/candidate_validator_v1'))
    p.set_defaults(output=Path('output/linked_owner_v1'),arm='local')
    next(x for x in p._actions if x.dest=='arm').choices=link.ARMS
    return p


if __name__=='__main__':
    p=defaults();a=p.parse_args()
    if a.limit is not None and a.limit<1:p.error('Positive limit required')
    folder=a.output/a.arm if a.stage=='train' else a.output;folder.mkdir(parents=True,exist_ok=True)
    lock=folder/'.running.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    try:dict(prepare=prepare,train=train,report=report)[a.stage](a)
    finally:lock.unlink()
