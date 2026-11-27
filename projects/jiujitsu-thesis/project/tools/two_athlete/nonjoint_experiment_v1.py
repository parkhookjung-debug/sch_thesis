"""Three matched heads: old loss, local teacher release, explicit hard negatives."""
import argparse
import copy
import hashlib
import os
from pathlib import Path
import torch
import numpy as np
from PIL import Image,ImageDraw
import contact_feature_v2 as previous
from nonjoint_loss_v1 import ARMS,SETTINGS,loss,safe_mask
from ai_owner_data import flip_region_xy
from ai_owner_model import candidate_peaks
from ai_owner_train import merged
from buctd_core import vendor_api
from buctd_domain import seed,verify,register
from bjj_head_train import fingerprint,save_state
from recovery_probe import atomic_json,read,digest

CODE=('nonjoint_experiment_v1.py','nonjoint_loss_v1.py','nonjoint_seed_v1.json')


def old_args(a):
    b=copy.copy(a);b.output=a.cache
    return b


def validate_seed(s,ids):
    for name,value in [('schema_version',1),('label_origin','AI_visual_local_nonjoint_regions_not_expert_GT'),
        ('independent_ground_truth',False),('identity_verified',False),('no_multicamera_fusion',True),
        ('local_noncommercial_only',True),('publisher_license','CC BY-NC-SA 4.0'),('clinical_angles',None),('risk_label',None)]:
        if name not in s or s[name]!=value or (isinstance(value,bool) and s[name] is not value):raise ValueError('Invalid weak nonjoint scope: '+name)
    if [f['image_id'] for f in s['frames']]!=ids:raise ValueError('Unexpected licensed frame list')
    for f in s['frames']:
        if f['two_athletes_only'] is not True or f['visually_checked'] is not True or not f['regions']:raise ValueError('Unreviewed training patch')
        validate_regions(f['regions'],6)
    d=s['external_diagnostics']
    if d['role']!='external_development_only_never_optimizer' or d['independent_ground_truth'] is not False or d['usage_permission']!='unverified_training_blocked':
        raise ValueError('Development diagnostics cannot authorize training')
    if [r['index'] for r in d['regions']]!=previous.SETTINGS['external_indices']:raise ValueError('Changed fixed diagnostic list')
    for row in d['regions']:validate_regions(row['regions'],10)


def validate_regions(regions,max_radius):
    for x,y,r,kind in regions:
        if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not np.isfinite(v) for v in (x,y,r)):
            raise ValueError('Nonfinite or nonnumeric patch')
        if not(0<=x<640 and 0<=y<360 and 1<=r<=max_radius) or kind not in ('head','palm'):
            raise ValueError('Invalid small inspected patch')


def contract(a):
    oldprov,*_=previous.source_contract(old_args(a));cp=verify(a.cache/'cache',oldprov)
    if cp['status']!='complete' or cp['actual_full_model_forwards']!=40:raise ValueError('Audited deterministic conditioned cache required')
    doc=read(a.cache/'prepared.json');ids=list(dict.fromkeys(torch.load(a.cache/'cache'/n,weights_only=True)['image_id'] for n in doc['train_files']))
    annotation=read(a.negative_labels);validate_seed(annotation,ids)
    return dict(previous=oldprov,cache_sha256=digest(a.cache/'cache/progress.json'),settings=SETTINGS,
        code={n:digest(Path(__file__).with_name(n)) for n in CODE},
        frozen_previous_code_sha256=digest(Path(__file__).with_name('contact_feature_v2.py')),
        prepared_source_sha256=digest(a.cache/'prepared.json'),
        independent_accuracy=None,all_training_pool='ViCoS_BJJ:unresolved_subject_pool',default_pipeline_changed=False),doc,annotation


def region_proposals(row,regions,api,flip=False,shape=None):
    masks=[];coords=[]
    yy,xx=torch.meshgrid(torch.arange(96),torch.arange(72),indexing='ij')
    for x,y,r,kind in regions:
        xy=np.array([x,y],float)
        if flip:xy=flip_region_xy(xy,shape)
        proposal=torch.zeros(2,2,96,72);local=[]
        for owner in range(2):
            tr=api[2].get_affine_transform(row['centers'][owner].numpy(),row['scales'][owner].numpy(),0,[288,384])
            center=api[2].affine_transform(xy,tr)/4
            if not (0<=center[0]<=71 and 0<=center[1]<=95):raise ValueError('Inspected patch outside shared crop')
            offset=api[2].affine_transform(xy+np.array([r,r]),tr)/4-center
            rx,ry=np.maximum(np.abs(offset),SETTINGS['minimum_mask_radius_heatmap_px'])
            disk=(((xx-center[0])/rx).square()+((yy-center[1])/ry).square()<=1).float()
            proposal[owner]=disk.expand(2,-1,-1)
            local.append(dict(owner=owner,heatmap_xy=torch.tensor(center,dtype=torch.float32),radius_heatmap_xy=[float(rx),float(ry)]))
        masks.append(proposal);coords.append(dict(display_xy=xy.tolist(),semantic=kind,owners=local))
    return torch.stack(masks),coords


def prepared(a,prov):
    doc=read(a.output/'prepared.json')
    if doc['contract']!=prov:raise ValueError('Changed inputs or loss code; new output required')
    for n,s in read(a.output/'prepared_manifest.json')['files'].items():
        p=(a.output/n).resolve()
        if not p.is_relative_to(a.output.resolve()) or digest(p)!=s:raise ValueError('Changed negative target cache')
    return doc


def prepare(a):
    prov,old,s=contract(a)
    if (a.output/'prepared.json').exists():prepared(a,prov);print('Prepared negatives verified; zero new backbone forwards');return
    api=vendor_api(a.vendor,a.runtime,'prenet');rows={f['image_id']:f for f in s['frames']}
    pairs={p['image_id']:p for p in read(a.domain/'prepared.json')['pairs']}
    intake={r['image']:r for r in read(a.intake/'intake.json')['rows']}
    entries=[];rejected=0;accepted=0
    (a.output/'data').mkdir(parents=True,exist_ok=True)
    for i,name in enumerate(old['train_files']):
        row=torch.load(a.cache/'cache'/name,weights_only=True);key=row['image_id']
        if key in pairs:shape=(pairs[key]['rows'][0]['height'],pairs[key]['rows'][0]['width'])
        else:
            im=Image.open(a.intake/'images'/f'{key}.jpg');shape=(im.height,im.width)
        proposals,coords=region_proposals(row,rows[key]['regions'],api,row['flip'],shape)
        mask,keep,skip=safe_mask(proposals,row['mask'])
        if not keep:raise ValueError('No safe negative patch after joint protection')
        target=dict(role='licensed_AI_weak_nonjoint_train',image_id=key,flip=row['flip'],
            old_cache_file=name,negative_mask=mask,negative_regions=[coords[k] for k in keep],
            rejected_overlap_region_indices=skip,independent_ground_truth=False,weak_train_only=True)
        n=f'data/negative_{i:03d}.pt';save_state(a.output/n,target)
        entries.append(dict(file=n,old_cache_file=name,image_id=key,flip=row['flip']));accepted+=len(keep);rejected+=len(skip)
    doc=dict(contract=prov,entries=entries,augmented_accepted_negative_regions=accepted,
        augmented_rejected_overlap_regions=rejected,training_frames=14,training_inputs=28,
        raw_AI_negative_regions=sum(len(f['regions']) for f in s['frames']),new_backbone_forwards=0,
        diagnostics_never_optimizer=True)
    atomic_json(a.output/'prepared.json',doc)
    atomic_json(a.output/'prepared_manifest.json',dict(files={p.relative_to(a.output).as_posix():digest(p) for p in [a.output/'prepared.json',*list((a.output/'data').glob('*.pt'))]}))
    print('prepared',doc['raw_AI_negative_regions'],accepted,rejected,flush=True)


def data_row(a,entry):
    label=torch.load(a.output/entry['file'],weights_only=True);row=torch.load(a.cache/'cache'/entry['old_cache_file'],weights_only=True)
    if label['role']!='licensed_AI_weak_nonjoint_train' or label['independent_ground_truth'] is not False or label['weak_train_only'] is not True:
        raise ValueError('Invalid weak negative role')
    if row['role']!='licensed_AI_weak_train' or row['weak_train_only'] is not True or row['image_id']!=label['image_id'] or row['flip']!=label['flip']:
        raise ValueError('External development data cannot optimize')
    return dict(row,negative_mask=label['negative_mask'],negative_regions=label['negative_regions'])


def new_model(a):return previous.component(old_args(a),'head_only')


def optimizer(m):return torch.optim.AdamW(m.head.adapter.parameters(),lr=previous.SETTINGS['head_lr'],weight_decay=0.)


def update(m,opt,row,arm):
    gpu=previous.gpu_row(row);gpu['negative_mask']=row['negative_mask'].cuda()
    opt.zero_grad(set_to_none=True);value,parts=loss(m(row,False),gpu,arm)
    value.backward();norm=torch.nn.utils.clip_grad_norm_(m.head.adapter.parameters(),1.)
    if not torch.isfinite(value) or not torch.isfinite(norm):raise ValueError('Nonfinite nonjoint training')
    opt.step();return dict(loss=float(value.detach()),gradient_norm=float(norm),**parts)


def train(a):
    prov,_,_=contract(a);doc=prepared(a,prov);folder=a.output/a.arm
    training=dict(contract=prov,prepared_sha256=digest(a.output/'prepared_manifest.json'),arm=a.arm)
    if (folder/'progress.json').exists():
        cp=verify(folder,training)
        if cp['status']=='complete':print('Completed arm verified; zero model loads or updates');return
    else:
        cp=dict(provenance=training,files={},step=0,status='in_progress');atomic_json(folder/'progress.json',cp)
    seed();model,_=new_model(a);opt=optimizer(model);initial=fingerprint(model.head.state_dict());frozen=previous.frozen_fingerprint(model);history=[]
    if cp['step']:
        state=torch.load(folder/cp['state_file'],weights_only=True);model.head.load_state_dict(state['head'],strict=True);opt.load_state_dict(state['optimizer']);history=state['history']
    order=previous.schedule(28);limit=min(a.limit or 80,80)
    for step in range(cp['step'],limit):
        index=order[step];row=data_row(a,doc['entries'][index]);parts=update(model,opt,row,a.arm)
        history.append(dict(step=step+1,input_index=index,image_id=row['image_id'],flip=row['flip'],**parts))
        if (step+1)%20==0 or step+1==limit:
            if previous.frozen_fingerprint(model)!=frozen:raise ValueError('Frozen model changed')
            n=f'state_{step+1:03d}.pt';save_state(folder/n,dict(provenance=training,head=model.head.state_dict(),optimizer=opt.state_dict(),history=history,step=step+1))
            cp.update(step=step+1,state_file=n,status='complete' if step+1==80 else 'in_progress',
                initial_fingerprint=initial,final_fingerprint=fingerprint(model.head.state_dict()),
                frozen_fingerprint=frozen,trainable_parameters=13922)
            register(folder,cp,[n]);print(a.arm,step+1,parts,flush=True)


def loaded(a,arm):
    cp=verify(a.output/arm)
    if cp['status']!='complete' or cp['step']!=80:raise ValueError('Incomplete loss comparison')
    seed();m,api=new_model(a);m.head.load_state_dict(torch.load(a.output/arm/cp['state_file'],weights_only=True)['head'],strict=True)
    return m,api


def comparison(rgb,conditions):
    canvas=Image.new('RGB',(2560,412),'white');d=ImageDraw.Draw(canvas)
    for i,(name,points) in enumerate(conditions.items()):
        im=Image.fromarray(rgb);draw=ImageDraw.Draw(im)
        for p in points:
            x,y=p['xy'];c='#007d91' if p['owner']==0 else '#c45500'
            draw.ellipse((x-4,y-4,x+4,y+4),outline=c,width=2);draw.text((x+4,y),f"{p['owner']}:{p['kind'][0]}",fill=c,stroke_width=1,stroke_fill='white')
        canvas.paste(im,(i*640,52));d.text((i*640+8,8),name,fill='black');d.text((i*640+8,28),'candidates / side unknown / not accuracy or injury labels',fill='black')
    return canvas


def results(a):
    prov,_,annotation=contract(a);doc=prepared(a,prov)
    models={};api=None
    for arm in ARMS:models[arm],api=loaded(a,arm)
    metrics={k:[] for k in ('frozen_grouped',*ARMS)};outputs={};diagnostics={k:[] for k in metrics}
    packet=read(a.source/'packet.json')
    with torch.no_grad():
        for entry in doc['entries']:
            row=data_row(a,entry);gpu=previous.gpu_row(row);gpu['negative_mask']=row['negative_mask'].cuda()
            metrics['frozen_grouped'].append(loss(gpu['teacher_grouped'],gpu,'nonjoint')[1])
            for arm,m in models.items():metrics[arm].append(loss(m(row,False),gpu,arm)[1])
        for d in annotation['external_diagnostics']['regions']:
            i=d['index'];row=torch.load(a.cache/'cache'/f'eval_{i:03d}_0.pt',weights_only=True);flip=torch.load(a.cache/'cache'/f'eval_{i:03d}_1.pt',weights_only=True)
            maps={'frozen_grouped':merged(row['teacher_grouped'],flip['teacher_grouped'])}
            for arm,m in models.items():maps[arm]=merged(m(row,False),m(flip,False)).cpu()
            proposals,_=region_proposals(row,d['regions'],api);mask=proposals.amax(0)
            conditions={}
            for name,hm in maps.items():
                diagnostics[name].append(float((hm*mask).sum()/mask.sum()))
                conditions[name]=candidate_peaks(hm,row['centers'].numpy(),row['scales'].numpy(),api[2])
            task=packet['tasks'][i];outputs[i]=dict(index=i,clip=task['clip'],frame=task['frame'],conditions=conditions,
                independent_accuracy=None,measurement_eligible=False,risk_warning=None)
    fit={k:{f:float(np.mean([m[f] for m in rows])) for f in ('partial_region_mse','weak_ownership_margin','negative_excess_mse','local_nonjoint_mean_score','positive_vs_nonjoint_margin')} for k,rows in metrics.items()}
    summary=dict(settings=SETTINGS,training_frames=14,training_fit_only=fit,
        raw_AI_nonjoint_regions=doc['raw_AI_negative_regions'],augmented_accepted_nonjoint_regions=doc['augmented_accepted_negative_regions'],
        augmented_overlap_rejected=doc['augmented_rejected_overlap_regions'],new_backbone_forwards=0,
        actual_optimizer_updates={a:80 for a in ARMS},external_AI_patch_mean_score={k:float(np.mean(v)) for k,v in diagnostics.items()},
        external_development_pairs=6,external_AI_diagnostics_not_ground_truth=True,
        independent_accuracy=None,default_pipeline_changed=False,clinical_angles=None,risk_warning=None,
        note='Head patch scores are uncalibrated and scores alone do not prove recognition improvement')
    return prov,summary,outputs


def report(a):
    prov,summary,outputs=results(a);packet=read(a.source/'packet.json')
    for i,doc in outputs.items():
        atomic_json(a.output/f'external_{i:03d}.json',doc)
        comparison(np.asarray(Image.open(packet['tasks'][i]['image']).convert('RGB')),doc['conditions']).save(a.output/f'comparison_{i:03d}.jpg',quality=95)
    atomic_json(a.output/'summary.json',summary)
    atomic_json(a.output/'report_manifest.json',dict(contract=prov,files={p.name:digest(p) for p in [a.output/'summary.json',*a.output.glob('external_*.json'),*a.output.glob('comparison_*.jpg')]}))
    print(summary,flush=True)


def defaults():
    p=previous.defaults();d=Path('D:/Assign/JIUJITSU/data/derived/two_athlete')
    p.add_argument('--cache',type=Path,default=d/'contact_feature_v2')
    p.add_argument('--negative-labels',type=Path,default=Path(__file__).with_name('nonjoint_seed_v1.json'))
    p.set_defaults(output=Path('output/nonjoint_v1'),intake=d/'hard_contact_intake_v1',arm='control')
    next(x for x in p._actions if x.dest=='arm').choices=ARMS
    return p


if __name__=='__main__':
    p=defaults();a=p.parse_args()
    if a.limit is not None and a.limit<1:p.error('Positive limit required')
    folder=a.output/a.arm if a.stage=='train' else a.output;folder.mkdir(parents=True,exist_ok=True)
    lock=folder/'.running.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    try:dict(prepare=prepare,train=train,report=report)[a.stage](a)
    finally:lock.unlink()
