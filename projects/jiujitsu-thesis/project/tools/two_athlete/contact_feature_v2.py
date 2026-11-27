"""Matched head-only vs pretrained high-resolution branch adaptation."""
import argparse
import copy
import hashlib
import os
from pathlib import Path
import random
import torch
import numpy as np
from PIL import Image, ImageDraw
from ai_owner_model import OwnerHead, grouped, sidefree_loss, candidate_peaks, KINDS
from ai_owner_data import partial_maps, mark_ranking, flip_region_xy
from ai_owner_train import merged, comparison
from buctd_core import vendor_api, verify_weight, WEIGHTS, prepare_inputs, condition_points
from buctd_domain import seed, verify, register
from buctd_domain_data import training_pixels, letterbox
from bjj_head_train import fingerprint, save_state
from recovery_probe import atomic_json, digest, read
from two_only_refine import image

ARMS=('head_only','feature_branch')
SETTINGS=dict(seed=10031,steps=80,checkpoint_every=20,head_lr=1e-4,feature_lr=1e-5,
    grad_clip=1.,feature_scope='stage4[-1].branches[0] convolution weights only',
    batch_norm='all statistics and affine parameters frozen',external_indices=[2,11,20,23,32,41],
    independent_accuracy=None,automatic_deployment=False)
CODE=('contact_feature_v2.py','hard_contact_acquire.py','contact_feature_labels_v1.json')


def validate_labels(labels,ids):
    if labels.get('independent_ground_truth') is not False or labels.get('side')!='unknown':
        raise ValueError('AI partial regions are not ground truth or anatomical side labels')
    if labels.get('local_noncommercial_only') is not True or labels.get('no_multicamera_fusion') is not True:
        raise ValueError('Changed use scope')
    if [f['image_id'] for f in labels['frames']]!=ids:raise ValueError('Different raw intake')
    for f in labels['frames']:
        if f['two_athletes_only'] is not True or f['upper_owner_reviewed'] is not True:
            raise ValueError('Raw athlete count and upper row ownership must be inspected')
        if not f['points']:raise ValueError('No visible owned regions')
        seen={}
        for o,k,x,y,r in f['points']:
            if type(o) is not int or o not in (0,1) or k not in KINDS or not np.isfinite([x,y,r]).all():
                raise ValueError('Invalid region')
            if not (0<=x<640 and 0<=y<360 and 1<=r<=16):raise ValueError('Out of bounds')
            seen[o,k]=seen.get((o,k),0)+1
            if seen[o,k]>2:raise ValueError('Too many unordered regions')
        b=np.asarray(f['box'],float)
        if b.shape!=(4,) or not np.isfinite(b).all() or not(0<=b[0]<b[2]<=640 and 0<=b[1]<b[3]<=360):
            raise ValueError('Invalid visual union box')


def source_contract(a):
    from weak_adaptation import validate_scope
    validate_scope(read(a.root/'config/weak_training_scope_v1.json'))
    intake=read(a.intake/'intake.json')
    if intake['contract']['license']!='CC BY-NC-SA 4.0' or intake['contract']['independent_ground_truth'] is not False:
        raise ValueError('Wrong intake scope')
    if digest(a.root/'data/external/vicos_bjj_v1/annotations.json')!=intake['contract']['annotation_sha256']:
        raise ValueError('Publisher index changed')
    for n,s in intake['files'].items():
        p=(a.intake/n).resolve()
        if not p.is_relative_to(a.intake.resolve()) or digest(p)!=s:raise ValueError('Changed intake image')
    labels=read(a.labels);validate_labels(labels,[r['image'] for r in intake['rows']])
    prior=read(a.previous/'prepared.json')
    for n,s in read(a.previous/'prepared_manifest.json')['files'].items():
        if digest(a.previous/n)!=s:raise ValueError('Changed old AI regions')
    pairs=read(a.domain/'prepared.json')['pairs']
    packet=read(a.source/'packet.json')
    for i in SETTINGS['external_indices']:
        task=packet['tasks'][i]
        if len(task['slots'])!=2 or digest(Path(task['image']))!=task['image_sha256']:
            raise ValueError('Changed external development pair')
    deps=('ai_owner_model.py','ai_owner_data.py','ai_owner_train.py','buctd_core.py','buctd_domain.py',
          'buctd_domain_data.py','bjj_head_train.py','recovery_probe.py','two_only_refine.py','public_bjj_prepare.py')
    vendor_files=('lib/models/pose_hrnet.py','lib/config/default.py','lib/dataset/JointsDataset.py',
                  'lib/utils/transforms.py','lib/core/inference.py','experiments/coco/hrnet/w48_384x288_adam_lr1e-3.yaml')
    prov=dict(settings=SETTINGS,code={n:digest(Path(__file__).with_name(n)) for n in (*CODE,*deps)},
        intake_sha256=digest(a.intake/'intake.json'),previous_sha256=digest(a.previous/'prepared_manifest.json'),
        domain_pairs_sha256=digest(a.domain/'prepared.json'),packet_sha256=digest(a.source/'packet.json'),
        scope_sha256=digest(a.root/'config/weak_training_scope_v1.json'),
        official_model_sha256=verify_weight(a.models/WEIGHTS['prenet'][0],'prenet'),
        vendor={n:digest(a.vendor/n) for n in vendor_files},
        independent_ground_truth=False,all_training_pool='ViCoS_BJJ:unresolved_subject_pool',
        external_role='previously used gym development; NOT blind evaluation')
    return prov,intake,labels,prior,pairs,packet


def load_official(a):
    seed()
    api=vendor_api(a.vendor,a.runtime,'prenet')
    model=api[4].get_pose_net(api[0],is_train=False)
    model.load_state_dict(torch.load(a.models/WEIGHTS['prenet'][0],weights_only=True,map_location='cpu'),strict=True)
    return api,model.cuda().eval()


def new_pixels(a,row,label,flip):
    rgb0=np.asarray(Image.open(a.intake/'images'/f"{row['image']}.jpg").convert('RGB'))
    h,w=rgb0.shape[:2]
    raw=np.asarray([row['pose1'],row['pose2']],float)
    xy=raw[:,:,:2].copy();valid=(raw[:,:,2]>=.7)&(xy[:,:,0]>=0)&(xy[:,:,0]<w)&(xy[:,:,1]>=0)&(xy[:,:,1]<h)
    valid[:,11:]=False
    if min(valid.sum(1))<2:raise ValueError('Not enough upper prompt candidates; do not force lower prompts')
    if flip:
        rgb0=rgb0[:,::-1].copy();xy[:,:,0]=w-1-xy[:,:,0]
        for left,right in ((1,2),(3,4),(5,6),(7,8),(9,10)):
            xy[:,[left,right]]=xy[:,[right,left]];valid[:,[left,right]]=valid[:,[right,left]]
    rgb,factor,offset=letterbox(rgb0);xy=(xy+.5)*factor-.5+offset
    box=np.array(label['box'],float)
    if flip:box[[0,2]]=np.array([flip_region_xy([box[2],0],(h,w))[0],flip_region_xy([box[0],0],(h,w))[0]])
    return rgb,np.stack((box,box)),xy,valid,(h,w)


def target_entry(label,flip,shape,inputs,api):
    points=[]
    for owner,kind,x,y,radius in label['points']:
        xy=np.array([x,y],float)
        if flip:xy=flip_region_xy(xy,shape)
        tr=api[2].get_affine_transform(inputs[1][owner],inputs[2][owner],0,[288,384])
        hm=api[2].affine_transform(xy,tr)/4.
        points.append(dict(owner=owner,kind=KINDS[kind],heatmap_xy=torch.tensor(hm,dtype=torch.float32),
            ranking_eligible=False,side='unknown',AI_marker_radius_px=radius))
    mark_ranking(points);target,mask=partial_maps(points)
    return dict(points=points,targets=target,mask=mask,independent_ground_truth=False)


def capture(model,tensor):
    found={}
    def before(m,inputs):found['branches']=[x.detach().cpu().clone() for x in inputs[0]]
    def after(m,inputs):found['features']=inputs[0].detach().cpu().clone()
    h=model.stage4[-1].register_forward_pre_hook(before)
    f=model.final_layer.register_forward_pre_hook(after)
    try:
        with torch.inference_mode():teacher=model(torch.from_numpy(tensor).cuda()).cpu().clone()
    finally:h.remove();f.remove()
    return dict(branches=found['branches'],features=found['features'],teacher=teacher)


def prepare(a):
    prov,intake,labels,prior,pairs,packet=source_contract(a)
    (a.output/'cache').mkdir(parents=True,exist_ok=True)
    if (a.output/'cache/progress.json').exists():
        cp=verify(a.output/'cache',prov)
        if cp['status']=='complete':print('Complete branch cache verified; zero new full-model calls');return
    else:
        cp=dict(provenance=prov,status='in_progress',files={},completed=[],actual_full_model_forwards=0)
        atomic_json(a.output/'cache/progress.json',cp)
    api,model=load_official(a)
    common=a.output/'cache/common.pt'
    if not common.exists():
        save_state(common,dict(module=model.stage4[-1].cpu().state_dict(),base=model.final_layer.cpu().state_dict()))
        model.cuda();register(a.output/'cache',cp,['common.pt'])
    labelrows={r['image_id']:r for r in read(a.previous/'labels_snapshot.json')['frames']}
    pairrows={p['image_id']:p for p in pairs};jobs=[]
    for old in prior['entries']:
        jobs.append(dict(key=f'train_{len(jobs):03d}.pt',role='licensed_AI_weak_train',image_id=old['image_id'],
            flip=old['flip'],old=old))
    for row,label in zip(intake['rows'],labels['frames']):
        for flip in (False,True):jobs.append(dict(key=f'train_{len(jobs):03d}.pt',role='licensed_AI_weak_train',image_id=row['image'],flip=flip,new_row=row,label=label))
    for i in SETTINGS['external_indices']:
        for flip in (False,True):jobs.append(dict(key=f'eval_{i:03d}_{int(flip)}.pt',role='external_development',index=i,flip=flip))
    for job in jobs:
        if job['key'] in cp['completed']:continue
        if 'old' in job:
            pair=pairrows[job['image_id']];rgb,boxes,xy,_,valid=training_pixels(pair,job['flip'])
            inputs=prepare_inputs(rgb,boxes,xy,valid,api,'prenet')
            old=torch.load(a.previous/job['old']['file'],weights_only=True)
            if [hashlib.sha256(v.tobytes()).hexdigest() for v in inputs[0]]!=old['input_sha256']:
                raise ValueError('Old RGB upper prompt reproduction failed')
            entry={k:old[k] for k in ('points','targets','mask','independent_ground_truth')}
        elif 'new_row' in job:
            rgb,boxes,xy,valid,shape=new_pixels(a,job['new_row'],job['label'],job['flip'])
            inputs=prepare_inputs(rgb,boxes,xy,valid,api,'prenet');entry=target_entry(job['label'],job['flip'],shape,inputs,api)
        else:
            task=packet['tasks'][job['index']];rgb=np.asarray(Image.open(task['image']).convert('RGB'))
            xy,valid=condition_points(task,'rtmo_upper',None)
            boxes=np.asarray([s['detector_box'] for s in task['slots']]);inputs=prepare_inputs(rgb,boxes,xy,valid,api,'prenet')
            if job['flip']:
                cond=api[2].flip_hm(torch.from_numpy(inputs[0][:,3:]),api[1],torch.from_numpy(inputs[3]),torch.from_numpy(inputs[4]))
                tensors=np.concatenate((inputs[0][:,:3,:,:,][:,:,:,::-1].copy(),cond.cpu().numpy()),axis=1)
                inputs=(tensors,*inputs[1:])
            entry={}
        if job['role']=='licensed_AI_weak_train' and valid[:,11:].any():raise ValueError('Lower target leaks into prompts')
        entry.update(capture(model,inputs[0]));cp['actual_full_model_forwards']+=1
        entry.update(role=job['role'],image_id=job.get('image_id'),index=job.get('index'),flip=job['flip'],
            upper_only=True,centers=torch.tensor(inputs[1]),scales=torch.tensor(inputs[2]),
            input_sha256=[hashlib.sha256(v.tobytes()).hexdigest() for v in inputs[0]],
            teacher_grouped=grouped(entry['teacher']),weak_train_only=job['role']=='licensed_AI_weak_train')
        save_state(a.output/'cache'/job['key'],entry);cp['completed'].append(job['key'])
        register(a.output/'cache',cp,[job['key']]);print('cached',job['key'],flush=True)
    cp['status']='complete';atomic_json(a.output/'cache/progress.json',cp)
    atomic_json(a.output/'prepared.json',dict(contract=prov,training_frames=14,training_inputs=28,
        new_frames=6,new_sequences=6,new_independent_athlete_groups=0,
        actual_full_model_forwards=cp['actual_full_model_forwards'],external_pairs=6,
        acquired_position_strata=['closed_guard','5050_guard'],AI_weak_only=True,
        train_files=[j['key'] for j in jobs if j['role']=='licensed_AI_weak_train']))


class BranchHead(torch.nn.Module):
    def __init__(self,module,base,adapt):
        super().__init__();self.module=copy.deepcopy(module);self.head=OwnerHead(base)
        for p in self.module.parameters():p.requires_grad_(False)
        if adapt:
            for m in self.module.branches[0].modules():
                if isinstance(m,torch.nn.Conv2d):
                    for p in m.parameters():p.requires_grad_(True)
        self.module.eval()

    def forward(self,row,adapt):
        features=self.module([x.cuda() for x in row['branches']])[0] if adapt else row['features'].cuda()
        return self.head(features)

    def learned_state(self):return dict(branch=self.module.branches[0].state_dict(),head=self.head.state_dict())
    def restore(self,state):
        self.module.branches[0].load_state_dict(state['branch'],strict=True);self.head.load_state_dict(state['head'],strict=True)


def component(a,arm):
    api=vendor_api(a.vendor,a.runtime,'prenet');official=api[4].get_pose_net(api[0],is_train=False)
    common=torch.load(a.output/'cache/common.pt',weights_only=True)
    official.stage4[-1].load_state_dict(common['module'],strict=True);official.final_layer.load_state_dict(common['base'],strict=True)
    return BranchHead(official.stage4[-1],official.final_layer,arm=='feature_branch').cuda().eval(),api


def frozen_fingerprint(model):
    train=set(n for n,p in model.named_parameters() if p.requires_grad)
    return fingerprint({n:v for n,v in model.state_dict().items() if n not in train})


def schedule(n):
    rng=random.Random(SETTINGS['seed']);order=[]
    while len(order)<SETTINGS['steps']:
        part=list(range(n));rng.shuffle(part);order+=part
    return order[:SETTINGS['steps']]


def gpu_row(row):
    if row['role']!='licensed_AI_weak_train' or row['weak_train_only'] is not True or row['independent_ground_truth'] is not False:
        raise ValueError('External or independent-label claim cannot enter optimizer')
    return {**row,**{k:row[k].cuda() for k in ('targets','mask','teacher_grouped')},
        'points':[dict(p,heatmap_xy=p['heatmap_xy'].cuda()) for p in row['points']]}


def setup_optimizer(model,arm):
    groups=[dict(params=model.head.adapter.parameters(),lr=SETTINGS['head_lr'])]
    if arm=='feature_branch':groups.append(dict(params=[p for p in model.module.parameters() if p.requires_grad],lr=SETTINGS['feature_lr']))
    return torch.optim.AdamW(groups,weight_decay=0.)


def update(model,opt,row,arm):
    opt.zero_grad(set_to_none=True);loss,parts=sidefree_loss(model(row,arm=='feature_branch'),gpu_row(row),True)
    loss.backward();norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],SETTINGS['grad_clip'])
    if not torch.isfinite(loss) or not torch.isfinite(norm):raise ValueError('Nonfinite training')
    opt.step();return dict(loss=float(loss.detach()),gradient_norm=float(norm),**parts)


def train(a):
    prov,*_=source_contract(a);verify(a.output/'cache',prov)
    doc=read(a.output/'prepared.json');folder=a.output/a.arm
    training=dict(contract=prov,cache_sha256=digest(a.output/'cache/progress.json'),arm=a.arm)
    if (folder/'progress.json').exists():
        cp=verify(folder,training)
        if cp['status']=='complete':print('Complete arm verified; zero model loads or updates');return
    else:
        cp=dict(provenance=training,status='in_progress',step=0,files={});atomic_json(folder/'progress.json',cp)
    seed();model,_=component(a,a.arm);opt=setup_optimizer(model,a.arm)
    initial=fingerprint(model.learned_state()['head']);frozen=frozen_fingerprint(model)
    initialbranch=fingerprint(model.module.branches[0].state_dict());history=[]
    if cp['step']:
        saved=torch.load(folder/cp['state_file'],weights_only=True);model.restore(saved['learned']);opt.load_state_dict(saved['optimizer']);history=saved['history']
    order=schedule(len(doc['train_files']));limit=min(a.limit or SETTINGS['steps'],SETTINGS['steps'])
    for step in range(cp['step'],limit):
        index=order[step];row=torch.load(a.output/'cache'/doc['train_files'][index],weights_only=True)
        parts=update(model,opt,row,a.arm);history.append(dict(step=step+1,input_index=index,image_id=row['image_id'],flip=row['flip'],**parts))
        if (step+1)%20==0 or step+1==limit:
            if frozen_fingerprint(model)!=frozen:raise ValueError('Frozen parameters or BN buffers changed')
            name=f'state_{step+1:03d}.pt';save_state(folder/name,dict(learned=model.learned_state(),optimizer=opt.state_dict(),history=history,step=step+1,provenance=training))
            cp.update(step=step+1,status='complete' if step+1==SETTINGS['steps'] else 'in_progress',state_file=name,
                initial_head_fingerprint=initial,final_head_fingerprint=fingerprint(model.head.state_dict()),
                initial_branch_fingerprint=initialbranch,final_branch_fingerprint=fingerprint(model.module.branches[0].state_dict()),
                frozen_fingerprint=frozen,trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                trainable_names=[n for n,p in model.named_parameters() if p.requires_grad])
            register(folder,cp,[name]);print(a.arm,step+1,parts,flush=True)


def loaded(a,arm):
    cp=verify(a.output/arm)
    if cp['status']!='complete' or cp['step']!=SETTINGS['steps']:raise ValueError('Incomplete arm')
    seed();m,api=component(a,arm);m.restore(torch.load(a.output/arm/cp['state_file'],weights_only=True)['learned'])
    return m,api


def report(a):
    prov,*rest=source_contract(a);verify(a.output/'cache',prov);doc=read(a.output/'prepared.json');packet=rest[-1]
    models={};api=None
    for arm in ARMS:models[arm],api=loaded(a,arm)
    metrics={k:[] for k in ('frozen_grouped',*ARMS)}
    with torch.no_grad():
        for name in doc['train_files']:
            row=torch.load(a.output/'cache'/name,weights_only=True);r=gpu_row(row)
            metrics['frozen_grouped'].append(sidefree_loss(r['teacher_grouped'],r,True)[1])
            for arm,m in models.items():metrics[arm].append(sidefree_loss(m(row,arm=='feature_branch'),r,True)[1])
        for i in SETTINGS['external_indices']:
            row=torch.load(a.output/'cache'/f'eval_{i:03d}_0.pt',weights_only=True)
            flip=torch.load(a.output/'cache'/f'eval_{i:03d}_1.pt',weights_only=True)
            maps={'frozen_grouped':merged(row['teacher_grouped'],flip['teacher_grouped'])}
            for arm,m in models.items():maps[arm]=merged(m(row,arm=='feature_branch'),m(flip,arm=='feature_branch')).cpu()
            conditions={k:candidate_peaks(v,row['centers'].numpy(),row['scales'].numpy(),api[2]) for k,v in maps.items()}
            task=packet['tasks'][i];atomic_json(a.output/f'external_{i:03d}.json',dict(index=i,clip=task['clip'],frame=task['frame'],conditions=conditions,
                independent_accuracy=None,measurement_eligible=False,risk_warning=None))
            comparison(np.asarray(Image.open(task['image']).convert('RGB')),conditions).save(a.output/f'comparison_{i:03d}.jpg',quality=95)
    fit={k:{f:float(np.mean([x[f] for x in rows])) for f in ('partial_region_mse','teacher_anchor','weak_ownership_margin')} for k,rows in metrics.items()}
    atomic_json(a.output/'summary.json',dict(settings=SETTINGS,training_frames=14,new_frames=6,
        new_verified_athlete_groups=0,AI_regions_training_only=True,training_fit_only=fit,
        actual_full_model_cache_forwards=verify(a.output/'cache')['actual_full_model_forwards'],
        optimizer_updates={k:SETTINGS['steps'] for k in ARMS},external_development_pairs=6,
        equal_updates_not_equal_compute=True,default_pipeline_changed=False,independent_accuracy=None,clinical_angles=None,risk_warning=None))
    atomic_json(a.output/'report_manifest.json',dict(contract=prov,files={p.name:digest(p) for p in [a.output/'summary.json',*a.output.glob('external_*.json'),*a.output.glob('comparison_*.jpg')]}))
    print(fit,flush=True)


def defaults():
    p=argparse.ArgumentParser(description=__doc__);d=Path('D:/Assign/JIUJITSU/data/derived/two_athlete')
    p.add_argument('--stage',choices=('prepare','train','report'),required=True)
    p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    for n,sub in [('domain','buctd_domain_v2'),('previous','ai_owner_v1'),('source','two_only_refine_v1'),('vendor','vendor/BUCTD'),('runtime','runtime/buctd_v1'),('models','models/buctd_v1')]:p.add_argument('--'+n,type=Path,default=d/sub)
    p.add_argument('--intake',type=Path,default=Path('output/hard_contact_intake_v1'))
    p.add_argument('--labels',type=Path,default=Path(__file__).with_name('contact_feature_labels_v1.json'))
    p.add_argument('--output',type=Path,default=Path('output/contact_feature_v2'))
    p.add_argument('--arm',choices=ARMS,default='head_only');p.add_argument('--limit',type=int)
    return p


if __name__=='__main__':
    p=defaults();a=p.parse_args()
    if a.limit is not None and a.limit<1:p.error('Positive limit required')
    folder=a.output/a.arm if a.stage=='train' else a.output;folder.mkdir(parents=True,exist_ok=True)
    lock=folder/'.running.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    try:dict(prepare=prepare,train=train,report=report)[a.stage](a)
    finally:lock.unlink()
