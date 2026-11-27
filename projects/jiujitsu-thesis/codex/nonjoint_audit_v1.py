"""Audit three loss conditions, exact continuation, and fresh preNet assembly."""
import copy
from pathlib import Path
import torch
import numpy as np
from PIL import Image,ImageDraw
import nonjoint_experiment_v1 as exp
import nonjoint_report_v1 as reporting
from nonjoint_loss_v1 import ARMS,safe_mask
from buctd_core import prepare_inputs,condition_points
from buctd_domain import verify,seed
from bjj_head_train import fingerprint
from recovery_probe import read,digest,atomic_json
from contact_feature_audit_v2 import delta


def run(a):
    prov,_,s=exp.contract(a);doc=exp.prepared(a,prov);api=exp.previous.vendor_api(a.vendor,a.runtime,'prenet')
    pairs={p['image_id']:p for p in read(a.domain/'prepared.json')['pairs']};regions={f['image_id']:f['regions'] for f in s['frames']}
    accepted=rejected=0
    for entry in doc['entries']:
        row=exp.data_row(a,entry);key=row['image_id']
        if key in pairs:shape=(pairs[key]['rows'][0]['height'],pairs[key]['rows'][0]['width'])
        else:
            im=Image.open(a.intake/'images'/f'{key}.jpg');shape=(im.height,im.width)
        proposal,coords=exp.region_proposals(row,regions[key],api,row['flip'],shape)
        mask,keep,skip=safe_mask(proposal,row['mask'])
        label=torch.load(a.output/entry['file'],weights_only=True)
        if not torch.equal(mask,row['negative_mask']) or skip!=label['rejected_overlap_region_indices']:raise ValueError('Negative geometry does not reproduce')
        accepted+=len(keep);rejected+=len(skip)
    if accepted!=74 or rejected!=2:raise ValueError('Changed inspected region coverage')
    arms={};initials=[];frozen=[];steps=0
    for arm in ARMS:
        cp=verify(a.output/arm);state=torch.load(a.output/arm/cp['state_file'],weights_only=True)
        expected_prov=dict(contract=prov,prepared_sha256=digest(a.output/'prepared_manifest.json'),arm=arm)
        if cp['provenance']!=expected_prov or state['provenance']!=expected_prov or cp['step']!=80 or len(state['history'])!=80:
            raise ValueError('Training contract changed')
        order=exp.previous.schedule(28)
        if [h['input_index'] for h in state['history']]!=order:raise ValueError('Unmatched input schedule')
        if cp['initial_fingerprint']==cp['final_fingerprint']:raise ValueError('No actual learning')
        seed();model,_=exp.new_model(a);opt=exp.optimizer(model)
        if fingerprint(model.head.state_dict())!=cp['initial_fingerprint']:raise ValueError('Different initial head')
        originals=exp.previous.frozen_fingerprint(model)
        saved=torch.load(a.output/arm/'state_020.pt',weights_only=True);model.head.load_state_dict(saved['head'],strict=True);opt.load_state_dict(saved['optimizer'])
        for step in range(20,40):exp.update(model,opt,exp.data_row(a,doc['entries'][order[step]]),arm);steps+=1
        reference=torch.load(a.output/arm/'state_040.pt',weights_only=True)
        parameter_delta=delta(model.head.state_dict(),reference['head'])
        optimizer_delta=max(delta(v,reference['optimizer']['state'][k]) for k,v in opt.state_dict()['state'].items())
        if parameter_delta or optimizer_delta or exp.previous.frozen_fingerprint(model)!=originals:raise ValueError('Resume or frozen state failed')
        initials.append(cp['initial_fingerprint']);frozen.append(cp['frozen_fingerprint'])
        arms[arm]=dict(main_updates=80,resume_20_to_40_parameter_delta=parameter_delta,optimizer_delta=optimizer_delta,
            trainable_parameters=13922,frozen_model_unchanged=True)
    if len(set(initials))!=1 or len(set(frozen))!=1:raise ValueError('Different initial/frozen parameters')
    control=torch.load(a.output/'control/state_080.pt',weights_only=True)['head']
    old=torch.load(a.cache/'head_only/state_080.pt',weights_only=True)['learned']['head']
    control_delta=delta(control,old)
    if control_delta:raise ValueError('Control no longer reproduces prior accepted head-only experiment')
    manifest=read(a.output/'report_manifest.json')
    if manifest['report_code_sha256']!=digest(Path(reporting.__file__)):raise ValueError('Changed diagnostic reporting code')
    for name,sha in manifest['files'].items():
        if digest(a.output/name)!=sha:raise ValueError('Changed report artifact')
    _,summary,outputs=reporting.results(a)
    if summary!=read(a.output/'summary.json'):raise ValueError('Summary does not reproduce')
    for i,output in outputs.items():
        if output!=read(a.output/f'external_{i:03d}.json'):raise ValueError('Development candidate report differs')
    task=read(a.source/'packet.json')['tasks'][2];fullcalls=0;probes={}
    for arm in ARMS:
        api,model=exp.previous.load_official(a)
        model.final_layer=exp.previous.OwnerHead(model.final_layer).cuda()
        model.final_layer.load_state_dict(torch.load(a.output/arm/'state_080.pt',weights_only=True)['head'],strict=True);model.eval()
        xy,valid=condition_points(task,'rtmo_upper',None)
        inputs=prepare_inputs(np.asarray(Image.open(task['image']).convert('RGB')),np.asarray([s['detector_box'] for s in task['slots']]),xy,valid,api,'prenet')
        with torch.no_grad():
            raw=model(torch.from_numpy(inputs[0]).cuda()).cpu();fullcalls+=1
            cond=api[2].flip_hm(torch.from_numpy(inputs[0][:,3:]),api[1],torch.from_numpy(inputs[3]),torch.from_numpy(inputs[4]))
            flip_input=np.concatenate((inputs[0][:,:3,:,:,][:,:,:,::-1].copy(),cond.numpy()),axis=1)
            flip=model(torch.from_numpy(flip_input).cuda()).cpu();fullcalls+=1
        component,_=exp.loaded(a,arm);differences=[]
        with torch.no_grad():
            for i,value in enumerate((raw,flip)):
                row=torch.load(a.cache/'cache'/f'eval_002_{i}.pt',weights_only=True)
                expected_input=inputs[0] if i==0 else flip_input
                import hashlib
                if row['input_sha256']!=[hashlib.sha256(v.tobytes()).hexdigest() for v in expected_input]:raise ValueError('Fresh input differs from cache')
                differences.append(float((component(row,False).cpu()-value).abs().max()))
        if max(differences):raise ValueError('Assembled preNet differs from cached head comparison')
        probes[arm]=dict(full_model_forwards=2,max_raw_flip_map_delta=max(differences))
        del model,component;torch.cuda.empty_cache()
    a.audit_output.mkdir(parents=True,exist_ok=True)
    gallery=Image.new('RGB',(1280,2800),'white');draw=ImageDraw.Draw(gallery)
    for i,f in enumerate(s['frames']):
        folder=a.root/'data/derived/two_athlete/ai_owner_inspect_v1' if i<8 else a.intake/'inspect'
        im=Image.open(folder/f"{f['image_id']}_raw.png").convert('RGB');d=ImageDraw.Draw(im)
        for x,y,r,semantic in f['regions']:
            d.ellipse((x-r,y-r,x+r,y+r),outline='#c8004b',width=2);d.text((x+r,y),semantic,fill='#c8004b',stroke_width=1,stroke_fill='white')
        x=(i%2)*640;y=(i//2)*400;gallery.paste(im,(x,y+40));draw.text((x+8,y+8),f['image_id']+' | AI local nonjoint patches NOT independent GT',fill='black')
    gallery.save(a.audit_output/'AI_nonjoint_regions.jpg',quality=95)
    packet=read(a.source/'packet.json')
    for i in (2,20):
        before_after=Image.new('RGB',(1280,412),'white');d=ImageDraw.Draw(before_after)
        for c,name in enumerate(('control','nonjoint')):
            im=Image.open(packet['tasks'][i]['image']).convert('RGB');p=ImageDraw.Draw(im)
            for point in outputs[i]['conditions'][name]:
                x,y=point['xy'];color='#007d91' if point['owner']==0 else '#c45500'
                p.ellipse((x-4,y-4,x+4,y+4),outline=color,width=2);p.text((x+4,y),f"{point['owner']}:{point['kind'][0]}",fill=color,stroke_width=1,stroke_fill='white')
            before_after.paste(im,(640*c,52));d.text((640*c+8,8),name,fill='black');d.text((640*c+8,28),'Candidates, not measured joints or injury warnings',fill='black')
        before_after.save(a.audit_output/f'before_after_{i:03d}.jpg',quality=95)
    atomic_json(a.audit_output/'audit.json',dict(main_optimizer_updates=240,additional_disposable_resume_verification_updates=steps,
        new_training_backbone_forwards=0,additional_fresh_full_model_verification_forwards=fullcalls,
        accepted_augmented_nonjoint_regions=accepted,overlap_rejected_augmented_regions=rejected,
        arms=arms,control_vs_previous_accepted_head_parameter_delta=control_delta,
        fresh_preNet_probes=probes,all_six_candidate_reports_and_summary_reproduced=True,
        summary_sha256=digest(a.output/'summary.json'),audit_code_sha256=digest(Path(__file__)),
        independent_accuracy=None,automatic_deployment=False))
    print(read(a.audit_output/'audit.json'),flush=True)


if __name__=='__main__':
    p=exp.defaults();p.add_argument('--audit-output',type=Path,default=Path('output/nonjoint_audit_v1'));run(p.parse_args())
