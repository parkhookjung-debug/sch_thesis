"""Reproduce branch cache, resume training, and fresh conditioned RGB outputs."""
import argparse
from pathlib import Path
import torch
import numpy as np
from PIL import Image, ImageDraw
import contact_feature_v2 as exp
from recovery_probe import digest, read, atomic_json
from buctd_domain import verify, seed
from buctd_core import prepare_inputs, condition_points
from ai_owner_model import grouped
from ai_owner_data import partial_maps, mark_ranking
from bjj_head_train import fingerprint


def delta(a,b):
    if set(a)!=set(b):raise ValueError('Changed state keys')
    return max(float((a[k].detach().cpu()-b[k].detach().cpu()).abs().max()) for k in a)


def run(a):
    prov,intake,labels,prior,pairs,packet=exp.source_contract(a)
    cp=verify(a.output/'cache',prov)
    if cp['status']!='complete' or cp['actual_full_model_forwards']!=40 or len(cp['completed'])!=40:
        raise ValueError('Incomplete actual conditioned feature cache')
    manifest=read(a.output/'report_manifest.json')
    if manifest['contract']!=prov:raise ValueError('Changed report contract')
    for name,sha in manifest['files'].items():
        if digest(a.output/name)!=sha:raise ValueError('Changed report')
    seed();baseline,api=exp.component(a,'head_only')
    max_feature=max_teacher=0.;regions=rank=0
    shapes=[(2,48,96,72),(2,96,48,36),(2,192,24,18),(2,384,12,9)]
    doc=read(a.output/'prepared.json')
    with torch.no_grad():
        for name in cp['completed']:
            row=torch.load(a.output/'cache'/name,weights_only=True)
            if [tuple(x.shape) for x in row['branches']]!=shapes or row['upper_only'] is not True:
                raise ValueError('Not actual upper-conditioned final module inputs')
            replay=baseline.module([x.cuda() for x in row['branches']])[0]
            max_feature=max(max_feature,float((replay.cpu()-row['features']).abs().max()))
            max_teacher=max(max_teacher,float((baseline.head(replay).cpu()-row['teacher_grouped']).abs().max()))
            if row['role']=='licensed_AI_weak_train':
                target,mask=partial_maps(row['points'])
                if not torch.equal(target,row['targets']) or not torch.equal(mask,row['mask']):raise ValueError('Changed partial masks')
                copied=[dict(p) for p in row['points']];mark_ranking(copied)
                if [p['ranking_eligible'] for p in copied]!=[p['ranking_eligible'] for p in row['points']]:raise ValueError('Changed rival separation gate')
                regions+=len(copied);rank+=sum(p['ranking_eligible'] for p in copied)
            elif row['role']!='external_development':raise ValueError('Wrong cache role')
    if max_feature>1e-6 or max_teacher>1e-6:raise ValueError('Cached last module does not reproduce original conditioned model')
    arms={};initialheads=[];initialbranches=[];verification_updates=0
    for arm in exp.ARMS:
        progress=verify(a.output/arm);saved=torch.load(a.output/arm/progress['state_file'],weights_only=True)
        if progress['step']!=80 or progress['status']!='complete' or len(saved['history'])!=80:raise ValueError('Incomplete optimization')
        if [h['input_index'] for h in saved['history']]!=exp.schedule(28):raise ValueError('Unmatched input order')
        changed=progress['initial_branch_fingerprint']!=progress['final_branch_fingerprint']
        if changed!=(arm=='feature_branch'):raise ValueError('Wrong pretrained branch update scope')
        initialheads.append(progress['initial_head_fingerprint']);initialbranches.append(progress['initial_branch_fingerprint'])
        if any('module.' in n and (not n.startswith('module.branches.0.') or '.bn' in n) for n in progress['trainable_names']):
            raise ValueError('Trainable features outside branch convolutions')
        seed();model,_=exp.component(a,arm);opt=exp.setup_optimizer(model,arm)
        before=torch.load(a.output/arm/'state_020.pt',weights_only=True)
        model.restore(before['learned']);opt.load_state_dict(before['optimizer'])
        frozen_before=exp.frozen_fingerprint(model)
        for step in range(20,40):
            row=torch.load(a.output/'cache'/doc['train_files'][exp.schedule(28)[step]],weights_only=True)
            exp.update(model,opt,row,arm);verification_updates+=1
        expected=torch.load(a.output/arm/'state_040.pt',weights_only=True)
        diffs={k:delta(model.learned_state()[k],expected['learned'][k]) for k in ('head','branch')}
        got=opt.state_dict();want=expected['optimizer']
        optimizer_delta=max(delta(got['state'][k],want['state'][k]) for k in got['state'])
        if max(*diffs.values(),optimizer_delta)!=0 or exp.frozen_fingerprint(model)!=frozen_before:
            raise ValueError('Resume does not exactly reproduce continuous optimization')
        arms[arm]=dict(trainable_parameters=progress['trainable_parameters'],actual_main_updates=80,
            branch_changed=changed,resume_20_to_40_parameter_delta=diffs,optimizer_delta=optimizer_delta,
            frozen_BN_and_base_unchanged=True)
    if len(set(initialheads))!=1 or len(set(initialbranches))!=1:raise ValueError('Different starting head or pretrained branch')
    full_calls=0;probes={}
    task=packet['tasks'][2];rgb=np.asarray(Image.open(task['image']).convert('RGB'))
    for arm in exp.ARMS:
        api,model=exp.load_official(a)
        learned=torch.load(a.output/arm/'state_080.pt',weights_only=True)['learned']
        model.stage4[-1].branches[0].load_state_dict(learned['branch'],strict=True)
        model.final_layer=exp.OwnerHead(model.final_layer).cuda();model.final_layer.load_state_dict(learned['head'],strict=True);model.eval()
        xy,valid=condition_points(task,'rtmo_upper',None)
        inputs=prepare_inputs(rgb,np.asarray([s['detector_box'] for s in task['slots']]),xy,valid,api,'prenet')
        with torch.no_grad():
            outputs=[model(torch.from_numpy(inputs[0]).cuda()).cpu()];full_calls+=1
            cond=api[2].flip_hm(torch.from_numpy(inputs[0][:,3:]),api[1],torch.from_numpy(inputs[3]),torch.from_numpy(inputs[4]))
            flip=np.concatenate((inputs[0][:,:3,:,:,][:,:,:,::-1].copy(),cond.numpy()),axis=1)
            outputs.append(model(torch.from_numpy(flip).cuda()).cpu());full_calls+=1
        component,_=exp.loaded(a,arm)
        diffs=[]
        with torch.no_grad():
            for i,o in enumerate(outputs):
                row=torch.load(a.output/'cache'/f'eval_002_{i}.pt',weights_only=True)
                h=[digest_bytes(v) for v in (inputs[0] if i==0 else flip)]
                if row['input_sha256']!=h:raise ValueError('Fresh RGB/upper prompt differs')
                diffs.append(float((component(row,arm=='feature_branch').cpu()-o).abs().max()))
        if max(diffs)>1e-6:raise ValueError('Assembled model does not reproduce cached comparison')
        probes[arm]=dict(full_model_forwards=2,max_raw_flip_map_delta=max(diffs))
        del model,component;torch.cuda.empty_cache()
    out=a.audit_output;out.mkdir(parents=True,exist_ok=True)
    canvas=Image.new('RGB',(1280,1200),'white');draw=ImageDraw.Draw(canvas)
    for i,f in enumerate(labels['frames']):
        im=Image.open(a.intake/'inspect'/f"{f['image_id']}_raw.png").convert('RGB');d=ImageDraw.Draw(im)
        for owner,kind,x,y,r in f['points']:
            c='#007d91' if owner==0 else '#c45500';d.ellipse((x-r,y-r,x+r,y+r),outline=c,width=2)
            d.text((x+r,y),f'{owner}:{kind}',fill=c,stroke_width=1,stroke_fill='white')
        x=(i%2)*640;y=(i//2)*400;canvas.paste(im,(x,y+40));draw.text((x+10,y+8),f['image_id']+' | AI approximate weak regions - NOT GT',fill='black')
    canvas.save(out/'new_AI_regions.jpg',quality=95)
    atomic_json(out/'audit.json',dict(cache_pair_inputs=40,actual_main_optimizer_updates=160,
        additional_disposable_resume_verification_updates=verification_updates,
        actual_additional_fresh_full_model_forwards=full_calls,
        original_last_module_replay_max_feature_delta=max_feature,original_grouped_map_max_delta=max_teacher,
        augmented_AI_regions=regions,augmented_ranking_eligible_regions=rank,
        arms=arms,fresh_RGB_probes=probes,all_frozen_statistics_preserved=True,
        all_data_train_pool='ViCoS_BJJ:unresolved_subject_pool',independent_accuracy=None,
        original_model_sha256=prov['official_model_sha256'],summary_sha256=digest(a.output/'summary.json'),
        audit_code_sha256=digest(Path(__file__)),default_pipeline_changed=False))
    print(read(out/'audit.json'),flush=True)


def digest_bytes(value):
    import hashlib
    return hashlib.sha256(value.tobytes()).hexdigest()


if __name__=='__main__':
    p=exp.defaults();p.add_argument('--audit-output',type=Path,default=Path('output/contact_feature_audit_v2'))
    run(p.parse_args())
