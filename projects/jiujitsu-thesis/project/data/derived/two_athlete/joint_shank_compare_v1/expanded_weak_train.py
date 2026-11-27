"""Cache official features on expanded publisher weak data; no automatic deployment."""
import argparse
import copy
import importlib.metadata
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw
from bjj_head_train import fingerprint, save_state, rng_state, restore_rng
from maskpose_probe import COMMIT, MODEL_HASH, load_model
from publisher_weak_data import flip_sample, prepare_official
from public_mask_packet import load_training_masks, apply_official_mask
from recovery_probe import atomic_json, digest, read
from vicos_expansion import verify as verify_packet, SETTINGS as SCREEN_SETTINGS
from weak_adaptation import (CODE as BASE_CODE, SETTINGS as BASE_SETTINGS, loss_masks,
                             sample_order, step_loss, validate_scope, verify_progress, evaluate)

CODE = tuple(sorted(set(BASE_CODE + ('expanded_weak_train.py','vicos_expansion.py','public_mask_packet.py'))))


def reference_entries(directory,rows):
    state=read(directory/'progress.json')
    verify_progress(directory,state['provenance'])
    if state['status']!='complete' or state['provenance']['model_sha256']!=MODEL_HASH:
        raise ValueError('Complete matching reference cache required')
    if state['provenance'].get('mask_packet_sha256') is not None:
        raise ValueError('Teacher reference must be unmasked')
    original=read(directory/'rows_snapshot.json')
    by_id={r['sample_id']:(i,r) for i,r in enumerate(original)}
    result={}
    for row in rows:
        if row['sample_id'] not in by_id or by_id[row['sample_id']][1]!=row:
            raise ValueError('Reference rows differ')
        index=by_id[row['sample_id']][0]
        for j,condition in enumerate(('original','horizontal_flip')):
            name=f'entry_{index*2+j:03d}.pt'
            if name not in state['files']:
                raise ValueError('Reference entry is not hash-verified')
            result[(row['sample_id'],condition)]=directory/name
    return result


def select_rows(packet, review):
    state = read(packet/'progress.json')
    verify_packet(packet,state)
    if (state['status']!='complete' or review.get('schema_version')!=1
            or review.get('source_progress_sha256')!=digest(packet/'progress.json')
            or review.get('reviewer_kind')!='AI_developer_nonblind_exclusion_only_not_expert_GT'
            or review.get('all_24_previews_inspected') is not True
            or review.get('independent_ground_truth') is not False
            or review.get('coordinates_edited') is not False):
        raise ValueError('Unverified expansion or wrong review route')
    excluded = review.get('excluded_images')
    if (not isinstance(excluded,dict) or not set(excluded)<=set(state['completed'])
            or any(not isinstance(v,str) or not v.strip() for v in excluded.values())):
        raise ValueError('Invalid exclusions')
    rows = []
    for key in state['completed']:
        if key in excluded:
            continue
        for source in read(packet/(key+'.json'))['rows']:
            if (not source['automatic_weak_eligible'] or source['identity_verified']
                    or source['training_eligible'] or source['group_ids']!=['ViCoS_BJJ:unresolved_subject_pool']):
                raise ValueError('Invalid weak row or false GT')
            rows.append(copy.deepcopy(source))
    if not rows or len({r['sample_id'] for r in rows})!=len(rows):
        raise ValueError('Empty/duplicate weak training rows')
    return rows


def input_tile(data, sample_id, condition):
    array = data['inputs'][0].detach().cpu().numpy().transpose(1,2,0)
    rgb = np.clip(array*np.array([58.395,57.12,57.375])+np.array([123.675,116.28,103.53]),0,255).astype(np.uint8)
    tile = Image.new('RGB',(240,292),'white')
    picture = Image.fromarray(rgb)
    draw = ImageDraw.Draw(picture)
    sample=data['data_samples'][0]
    maps=sample.gt_fields.heatmaps.detach().cpu().numpy()
    weights=sample.gt_instance_labels.keypoint_weights[0].detach().cpu().numpy()
    for j in np.flatnonzero(weights):
        y,x=np.unravel_index(np.argmax(maps[j]),maps[j].shape)
        x,y=x*191/47,y*255/63
        draw.ellipse((x-2,y-2,x+2,y+2),fill='cyan')
        draw.text((x+2,y),str(j),fill='cyan')
    tile.paste(picture,(24,30))
    ImageDraw.Draw(tile).text((4,3),sample_id+' '+condition,fill='black')
    return tile


def run(args):
    root,output=args.root.resolve(),args.output.resolve()
    packet=root/'data/external/vicos_bjj_v1/expansion_v1'
    review_path=args.review.resolve() if args.review else root/'config/weak_expansion_review_v1.json'
    scope_path=root/'config/weak_training_scope_v1.json'
    validate_scope(read(scope_path))
    rows=select_rows(packet,read(review_path))
    reference=args.reference_cache.resolve() if args.reference_cache else None
    references=reference_entries(reference,rows) if reference else {}
    mask_packet=args.mask_packet.resolve() if args.mask_packet else None
    masks=load_training_masks(mask_packet,rows) if mask_packet else {}
    if masks and not reference:
        raise ValueError('Masked experiment requires fixed unmasked teacher cache')
    variants=len(rows)*2
    total_steps=variants*2
    vendor=root/'data/derived/two_athlete/vendor/BBoxMaskPose'
    model_path=root/'data/derived/two_athlete/models/MaskPose-s-1.1.0.pth'
    git=lambda *x:subprocess.check_output(['git','-C',str(vendor),*x],text=True).strip()
    if digest(model_path)!=MODEL_HASH or git('rev-parse','HEAD')!=COMMIT or git('status','--porcelain','--untracked-files=no'):
        raise ValueError('Base model/vendor changed')
    settings=dict(BASE_SETTINGS,training_variants=variants,checkpoint_every=24)
    provenance=dict(total_steps=total_steps,settings=settings,model_sha256=MODEL_HASH,
        vendor_commit=COMMIT,packet_sha256=digest(packet/'progress.json'),review_sha256=digest(review_path),
        scope_sha256=digest(scope_path),sample_ids=[r['sample_id'] for r in rows],
        reference_cache_sha256=digest(reference/'progress.json') if reference else None,
        mask_packet_sha256=digest(mask_packet/'progress.json') if mask_packet else None,
        input_condition='mask_alpha_0.25' if masks else 'no_mask',
        baseline_sha256=digest(root/'data/derived/two_athlete/cross_video_pose_v1/checkpoint.json'),
        code_hashes={n:digest(Path(__file__).with_name(n)) for n in CODE},
        packages={n:importlib.metadata.version(n) for n in ('torch','numpy','mmcv','mmengine')})
    progress=verify_progress(output,provenance)
    if progress and progress['status']=='complete':
        print('Expanded weak experiment verified without model load or optimizer.')
        return
    if progress is None:
        for name in CODE:
            shutil.copyfile(Path(__file__).with_name(name),output/name)
        atomic_json(output/'rows_snapshot.json',rows)
        shutil.copyfile(review_path,output/'review_snapshot.json')
        shutil.copyfile(scope_path,output/'scope_snapshot.json')
        progress=dict(provenance=provenance,status='in_progress',step=0,state_file=None,
            files={n:digest(output/n) for n in ('rows_snapshot.json','review_snapshot.json','scope_snapshot.json')})
        atomic_json(output/'progress.json',progress)
    sys.path.insert(0,str(vendor))
    import torch
    from mmengine.dataset import Compose
    random.seed(settings['seed'])
    np.random.seed(settings['seed'])
    torch.manual_seed(settings['seed'])
    torch.use_deterministic_algorithms(True)
    model=load_model(vendor,model_path)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.head.parameters():
        p.requires_grad_(True)
    backbone_hash=fingerprint(model.backbone.state_dict())
    base_head=fingerprint(model.head.state_dict())
    pipeline=Compose([dict(type='LoadImage'),dict(type='GetBBoxCenterScale'),
        dict(type='TopdownAffine',input_size=(192,256),use_udp=True),
        dict(type='GenerateTarget',encoder=dict(model.cfg.codec)),dict(type='PackPoseInputs')])
    entries=[]
    for i,row in enumerate(rows):
        image_path=(packet/row['image_file']).resolve()
        if not image_path.is_relative_to(packet.resolve()) or digest(image_path)!=row['image_sha256']:
            raise ValueError('Image changed or path escaped')
        image=cv2.imread(str(image_path))
        if image is None or image.shape!=(row['height'],row['width'],3):
            raise ValueError('Image shape changed')
        if masks:
            image=apply_official_mask(image,masks[row['sample_id']],.25)
        for j,condition in enumerate(('original','horizontal_flip')):
            index=i*2+j
            name=f'entry_{index:03d}.pt'
            if name in progress['files']:
                entry=torch.load(output/name,map_location='cpu',weights_only=True)
            else:
                current,pixels=(row,image) if j==0 else flip_sample(row,image)
                data,_,_=prepare_official(model,pipeline,current,pixels,SCREEN_SETTINGS['score_threshold'])
                target=data['data_samples'][0]
                weights,anchor=loss_masks(target.gt_instance_labels.keypoint_weights.detach().cpu().numpy())
                prior=torch.load(references[(row['sample_id'],condition)],map_location='cpu',weights_only=True) if reference else None
                if prior is not None and (not torch.equal(prior['weights'],torch.from_numpy(weights))
                        or not torch.equal(prior['targets'],target.gt_fields.heatmaps.unsqueeze(0))):
                    raise ValueError('Condition altered fixed target or loss mask')
                start=time.perf_counter()
                with torch.no_grad():
                    features=prior['features'] if prior is not None and not masks else tuple(x.detach() for x in model.extract_feat(data['inputs']))
                    teacher=prior['teacher'] if prior is not None else model.head(features).detach()
                entry=dict(sample_id=row['sample_id'],condition=condition,features=features,teacher=teacher,
                    targets=target.gt_fields.heatmaps.unsqueeze(0).detach(),weights=torch.from_numpy(weights),
                    anchor_weights=torch.from_numpy(anchor),feature_seconds=(time.perf_counter()-start) if masks or prior is None else 0.,
                    features_reused=prior is not None and not masks,teacher_reused=prior is not None)
                save_state(output/name,entry)
                picture=f'input_{index:03d}.jpg'
                input_tile(data,row['sample_id'],condition).save(output/picture,quality=95)
                progress['files'][name]=digest(output/name)
                progress['files'][picture]=digest(output/picture)
                atomic_json(output/'progress.json',progress)
            entries.append(entry)
        print(f'Cached {i+1}/{len(rows)} persons',flush=True)
    for start in range(0,variants,12):
        name=f'inputs_{start//12:02d}.jpg'
        if name not in progress['files']:
            sheet=Image.new('RGB',(960,900),'white')
            ImageDraw.Draw(sheet).text((5,5),'Actual model inputs + weak target peaks; NOT ground truth',fill='black')
            for k in range(start,min(start+12,variants)):
                with Image.open(output/f'input_{k:03d}.jpg') as tile:
                    sheet.paste(tile,(((k-start)%4)*240,24+((k-start)//4)*292))
            sheet.save(output/name,quality=95)
            progress['files'][name]=digest(output/name)
            atomic_json(output/'progress.json',progress)
    with torch.no_grad():
        initial_loss=float(np.mean([float(step_loss(model,e)[1]) for e in entries]))
    optimizer=torch.optim.AdamW(model.head.parameters(),lr=settings['lr'],weight_decay=0.)
    history=[]
    if progress['step']:
        saved=torch.load(output/progress['state_file'],map_location='cpu',weights_only=True)
        if saved['provenance']!=provenance or saved['step']!=progress['step'] or len(saved['history'])!=saved['step']:
            raise ValueError('Changed optimizer checkpoint')
        model.head.load_state_dict(saved['head'],strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        restore_rng(saved['rng'])
        history=saved['history']
    order=sample_order(variants,total_steps,settings['seed'])
    stop=min(total_steps,progress['step']+args.max_steps)
    for step in range(progress['step'],stop):
        entry=entries[order[step]]
        start=time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss,weak,anchor=step_loss(model,entry)
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite objective')
        loss.backward()
        grad=model.head.final_layer.weight.grad
        if grad is None or grad[17:].count_nonzero().item():
            raise ValueError('Extra channels supervised')
        torch.nn.utils.clip_grad_norm_(model.head.parameters(),settings['grad_clip'],error_if_nonfinite=True)
        optimizer.step()
        history.append(dict(step=step+1,sample_id=entry['sample_id'],condition=entry['condition'],
            weak_loss=float(weak.detach()),anchor_loss=float(anchor.detach()),compute_seconds=time.perf_counter()-start))
        if (step+1)%settings['checkpoint_every']==0 or step+1==stop:
            name=f'step_{step+1:05d}.pt'
            save_state(output/name,dict(provenance=provenance,step=step+1,head=model.head.state_dict(),
                optimizer=optimizer.state_dict(),rng=rng_state(),history=history))
            progress.update(step=step+1,state_file=name)
            progress['files'][name]=digest(output/name)
            atomic_json(output/'progress.json',progress)
            print(f'Saved {step+1}/{total_steps} weak updates',flush=True)
    if fingerprint(model.backbone.state_dict())!=backbone_hash:
        raise ValueError('Frozen backbone changed')
    if progress['step']==total_steps:
        with torch.no_grad():
            final_loss=float(np.mean([float(step_loss(model,e)[1]) for e in entries]))
        comparisons=evaluate(root,model,output,progress)
        delta=np.asarray([r['lower_body_displacement_px'] for r in comparisons])
        original=entries[::2]
        summary=dict(status='complete_expanded_weak_experiment',images=len(rows)//2,person_samples=len(rows),
            input_variants=variants,optimizer_steps=total_steps,initial_same_training_pool_weak_loss=initial_loss,
            final_same_training_pool_weak_loss=final_loss,weak_body_points=sum(int(e['weights'].sum()) for e in original),
            weak_lower_points=sum(int(e['weights'][:,11:17].sum()) for e in original),
            feature_compute_seconds=sum(e['feature_seconds'] for e in entries),
            head_compute_seconds=sum(e['compute_seconds'] for e in history),
            backbone_unchanged=True,base_head=base_head,final_head=fingerprint(model.head.state_dict()),
            head_changed=base_head!=fingerprint(model.head.state_dict()),comparison_frames=len(comparisons),
            new_pose_outputs=len(comparisons)*2,lower_displacement_median_px=float(np.median(delta)),
            lower_displacement_max_px=float(delta.max()),accuracy=None,independent_validation=False,
            automatic_identity_tracking=False,automatic_deployment=False,history=history)
        summary.update(input_condition=provenance['input_condition'],
            feature_variants_reused=sum(e.get('features_reused',False) for e in entries),
            teacher_variants_reused=sum(e.get('teacher_reused',False) for e in entries))
        atomic_json(output/'summary.json',summary)
        progress['files']['summary.json']=digest(output/'summary.json')
        progress['status']='complete'
        atomic_json(output/'progress.json',progress)
    print(progress['status'],progress['step'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path.cwd())
    parser.add_argument('--output',type=Path,default=Path('data/derived/two_athlete/expanded_weak_v1'))
    parser.add_argument('--review',type=Path,help='Exclusion-only review; changed inputs require a new output')
    parser.add_argument('--mask-packet',type=Path)
    parser.add_argument('--reference-cache',type=Path)
    parser.add_argument('--max-steps',type=int,default=24)
    args=parser.parse_args()
    if not 1<=args.max_steps<=256:
        parser.error('Use 1..256 steps per invocation')
    args.output.mkdir(parents=True,exist_ok=True)
    lock=args.output/'.running.lock'
    with lock.open('x',encoding='ascii') as stream:
        stream.write(str(os.getpid()))
    try:
        run(args)
    finally:
        lock.unlink()
