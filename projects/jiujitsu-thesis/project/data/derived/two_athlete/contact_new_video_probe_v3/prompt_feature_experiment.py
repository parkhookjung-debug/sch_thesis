"""Matched same-crop weak experiment: prompt features versus zero-prompt control."""
import argparse
from collections import defaultdict
import copy
import hashlib
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

from bjj_head_train import fingerprint, save_state
from maskpose_probe import COMMIT, MODEL_HASH, load_model, EDGES
from publisher_weak_data import flip_sample, prepare_official, weak_targets23
from recovery_probe import atomic_json, digest, read
from prompt_feature_adapter import PromptFeatureAdapter, UPPER_IDS, gaussian_prompts, decode_original
from prompt_ownership_loss import ownership_loss
from weak_adaptation import CODE as OLD_CODE, verify_progress, validate_scope, sample_order
from torso_temporal import validate_progress

SETTINGS = dict(seed=928, total_steps=96, learning_rate=.001, hidden=32,
                checkpoint_every=24, prompt_sigma=1.25, anchor_weight=.1,
                same_rgb_for_both=True, frozen_backbone=True, frozen_head=True,
                conditioning_joint_ids=list(UPPER_IDS), weak_score_threshold=.5,
                identity_verified=False, automatic_deployment=False)
CODE = tuple(sorted(set(OLD_CODE+('prompt_feature_adapter.py', 'prompt_feature_experiment.py',
                                'prompt_ownership_loss.py',
                                'torso_temporal.py', 'torso_paf_probe.py', 'temporal_flow_probe.py'))))


def check_files(folder, cp):
    for name, sha in cp['files'].items():
        if Path(name).name != name or digest(folder/name) != sha:
            raise ValueError('Changed artifact: '+name)


def model_setup(root):
    vendor = root/'data/derived/two_athlete/vendor/BBoxMaskPose'
    weights = root/'data/derived/two_athlete/models/MaskPose-s-1.1.0.pth'
    git = ['git', '-c', 'safe.directory='+vendor.as_posix(), '-C', str(vendor)]
    if digest(weights) != MODEL_HASH or subprocess.check_output([*git, 'rev-parse', 'HEAD'], text=True).strip() != COMMIT:
        raise ValueError('Model/vendor mismatch')
    if subprocess.check_output([*git, 'status', '--porcelain', '--untracked-files=no'], text=True).strip():
        raise ValueError('Modified vendor')
    sys.path.insert(0, str(vendor))
    model = load_model(vendor, weights).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    torch.manual_seed(SETTINGS['seed'])
    torch.use_deterministic_algorithms(True)
    return model


def meta_values(sample):
    return {k: np.asarray(sample.metainfo[k]).tolist() for k in ('input_center', 'input_scale', 'input_size')}


def public_anchors(row):
    _, weights, _ = weak_targets23(row, SETTINGS['weak_score_threshold'])
    return [row['keypoints'][j]['xy'] for j in UPPER_IDS if weights[0, j]]


def input_picture(data, prompts, label):
    arr = data['inputs'][0].detach().numpy().transpose(1, 2, 0)
    rgb = np.rint(arr*np.array([58.395,57.12,57.375])+[123.675,116.28,103.53]).clip(0,255).astype(np.uint8)
    sheet = Image.new('RGB', (600, 300), 'white')
    sheet.paste(Image.fromarray(rgb), (4, 30))
    for row in range(2):
        heat = np.rint(prompts[0, row]*255).astype(np.uint8)
        color = cv2.cvtColor(cv2.applyColorMap(heat, cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)
        sheet.paste(Image.fromarray(color).resize((192,256)), (200+row*200,30))
    ImageDraw.Draw(sheet).text((4,8), label+' | same RGB / A upper / B upper', fill='black')
    return sheet


def prepare(args):
    common = args.root/'data/derived/two_athlete'
    reference = common/'mask_matched_control_v1'
    ref_cp = read(reference/'progress.json')
    verify_progress(reference, ref_cp['provenance'])
    if ref_cp['status'] != 'complete':
        raise ValueError('Incomplete public reference')
    validate_scope(read(args.root/'config/weak_training_scope_v1.json'))
    rows = read(reference/'rows_snapshot.json')
    grouped = defaultdict(list)
    for row in rows:
        if row['identity_verified'] or row['training_eligible'] or not row['automatic_weak_eligible']:
            raise ValueError('Weak data route changed')
        grouped[row['image_id']].append(row)
    if len(grouped) != 10 or any(len(v) != 2 for v in grouped.values()):
        raise ValueError('Expected the fixed ten two-person images')
    ordered = sorted(grouped, key=lambda k: hashlib.sha256(('928:'+k).encode()).hexdigest())
    split = {k: 'image_holdout_not_subject_independent' if i < 2 else 'weak_train' for i,k in enumerate(ordered)}
    provenance = dict(settings=SETTINGS, reference=digest(reference/'progress.json'),
                      model_sha256=MODEL_HASH, split=split,
                      code={n: digest(Path(__file__).with_name(n)) for n in CODE})
    output = args.output
    cp_path = output/'progress.json'
    if cp_path.exists():
        cp = read(cp_path)
        check_files(output, cp)
        if cp['provenance'] != provenance:
            raise ValueError('Changed preparation')
        if cp['status'] == 'complete':
            print('Prepared pair features verified without model load')
            return
    else:
        if any(p.name != '.running.lock' for p in output.iterdir()):
            raise ValueError('Nonempty preparation output')
        cp = dict(provenance=provenance, files={}, entries=[], status='in_progress')
        for n in CODE:
            shutil.copyfile(Path(__file__).with_name(n), output/n)
            cp['files'][n] = digest(output/n)
        atomic_json(output/'rows_snapshot.json', rows)
        cp['files']['rows_snapshot.json'] = digest(output/'rows_snapshot.json')
        atomic_json(cp_path, cp)
    model = model_setup(args.root)
    from mmengine.dataset import Compose
    pipeline = Compose([dict(type='LoadImage'), dict(type='GetBBoxCenterScale'),
                        dict(type='TopdownAffine', input_size=(192,256), use_udp=True),
                        dict(type='GenerateTarget', encoder=dict(model.cfg.codec)), dict(type='PackPoseInputs')])
    packet = args.root/'data/external/vicos_bjj_v1/expansion_v1'
    for index in range(len(cp['entries']), 20):
        image_id, flip = ordered[index//2], index%2
        pair = sorted(grouped[image_id], key=lambda r:r['sample_id'])
        image_path = (packet/pair[0]['image_file']).resolve()
        if not image_path.is_relative_to(packet.resolve()) or digest(image_path) != pair[0]['image_sha256'] or pair[0]['image_sha256'] != pair[1]['image_sha256']:
            raise ValueError('Image source mismatch')
        image = cv2.imread(str(image_path))
        if flip:
            transformed = [flip_sample(row,image) for row in pair]
            pair, image = [x[0] for x in transformed], transformed[0][1]
        anchors = [public_anchors(row) for row in pair]
        boxes = np.asarray([r['bbox_xyxy'] for r in pair])
        box = np.r_[boxes[:,:2].min(0), boxes[:,2:].max(0)].tolist()
        data_pair = []
        for row in pair:
            selected = copy.deepcopy(row)
            _, weights, _ = weak_targets23(row, SETTINGS['weak_score_threshold'])
            selected['keep_indices'] = np.flatnonzero(weights[0,:17]).tolist()
            selected['bbox_xyxy'] = box
            data_pair.append(prepare_official(model,pipeline,selected,image,SETTINGS['weak_score_threshold'])[0])
        if not torch.equal(data_pair[0]['inputs'], data_pair[1]['inputs']):
            raise ValueError('Different athlete RGB inputs')
        meta = meta_values(data_pair[0]['data_samples'][0])
        if meta != meta_values(data_pair[1]['data_samples'][0]):
            raise ValueError('Different crop transforms')
        with torch.no_grad():
            features = model.extract_feat(data_pair[0]['inputs'])[0].detach()
            teacher = model.head((features,)).detach().repeat(2,1,1,1)
        maps, counts = gaussian_prompts(anchors,meta['input_center'],meta['input_scale'],tuple(features.shape[-2:]))
        weights = torch.cat([d['data_samples'][0].gt_instance_labels.keypoint_weights for d in data_pair])
        targets = torch.stack([d['data_samples'][0].gt_fields.heatmaps for d in data_pair])
        anchor_weights = torch.zeros_like(weights)
        anchor_weights[:,:17] = 1-weights[:,:17]
        record = dict(image_id=image_id, flip=bool(flip), split=split[image_id], features=features,
                      prompts=torch.from_numpy(maps), prompt_counts=counts, eligible=min(counts)>=2,
                      targets=targets, weights=weights, anchor_weights=anchor_weights, teacher=teacher,
                      metadata=meta, sample_ids=[r['sample_id'] for r in pair], anchors=anchors,
                      weak_label_only=True, identity_verified=False)
        name, pic = f'entry_{index:03d}.pt', f'input_{index:03d}.png'
        save_state(output/name, record)
        input_picture(data_pair[0],maps,image_id+(' flip' if flip else '')).save(output/pic)
        cp['entries'].append(dict(index=index,image_id=image_id,split=split[image_id],eligible=record['eligible']))
        for n in (name,pic):
            cp['files'][n] = digest(output/n)
        atomic_json(cp_path,cp)
        print(f'Prepared {index+1}/20 pairs: {image_id}, prompt counts {counts}', flush=True)
    cp['status'] = 'complete'
    atomic_json(cp_path,cp)


def predict(model, adapter, entry, arm):
    prompts = entry['prompts'] if arm == 'conditioned' else torch.zeros_like(entry['prompts'])
    features = entry['features'].expand(2,-1,-1,-1)
    return model.head((adapter(features,prompts),))


def losses(model, output, entry, ranking_weight=0.):
    weak = model.head.loss_module(output,entry['targets'],entry['weights'])
    preserve = model.head.loss_module(output,entry['teacher'],entry['anchor_weights'])
    lower_weights = torch.zeros_like(entry['weights'])
    lower_weights[:,11:17] = entry['weights'][:,11:17]
    lower = model.head.loss_module(output,entry['targets'],lower_weights)
    ranking=ownership_loss(output,entry['targets'],entry['weights'])[0] if ranking_weight else 0.
    return weak+SETTINGS['anchor_weight']*preserve+ranking_weight*ranking, weak, lower


def metrics(model, adapter, entries, arm, ranking_weight=0.):
    result = {}
    with torch.no_grad():
        for split in ('weak_train','image_holdout_not_subject_independent'):
            selected = [e for e in entries if e['split']==split and e['eligible']]
            values = [losses(model,predict(model,adapter,e,arm),e,ranking_weight) for e in selected]
            ranks = [ownership_loss(predict(model,adapter,e,arm),e['targets'],e['weights']) for e in selected]
            result[split] = dict(pairs=len(selected),
                                objective=float(np.mean([float(v[0]) for v in values])),
                                weak=float(np.mean([float(v[1]) for v in values])),
                                lower_weak=float(np.mean([float(v[2]) for v in values])),
                                ownership_ranking=float(np.mean([float(v[0]) for v in ranks])),
                                selected_weak_negatives=sum(v[1] for v in ranks))
    return result


def train(args):
    prepared = read(args.cache/'progress.json')
    check_files(args.cache,prepared)
    if prepared['status']!='complete':
        raise ValueError('Incomplete paired cache')
    provenance = dict(cache=digest(args.cache/'progress.json'),settings=SETTINGS,arm=args.arm,
                      ranking_weight=args.ranking_weight,ranking_margin=.2,ranking_min_distance_heatmap=8.,
                      code={n:digest(Path(__file__).with_name(n)) for n in CODE})
    cp_path = args.output/'progress.json'
    if cp_path.exists():
        cp=read(cp_path)
        check_files(args.output,cp)
        if cp['provenance']!=provenance:
            raise ValueError('Changed training')
        if cp['status']=='complete':
            print('Completed feature adapter verified without optimization')
            return
    else:
        if any(p.name!='.running.lock' for p in args.output.iterdir()):
            raise ValueError('Nonempty training output')
        cp=dict(provenance=provenance,step=0,status='in_progress',files={})
        for n in CODE:
            shutil.copyfile(Path(__file__).with_name(n),args.output/n)
            cp['files'][n]=digest(args.output/n)
        atomic_json(cp_path,cp)
    model=model_setup(args.root)
    base_fingerprint=fingerprint(model.state_dict())
    adapter=PromptFeatureAdapter(hidden=SETTINGS['hidden'])
    initial_adapter=fingerprint(adapter.state_dict())
    entries=[torch.load(args.cache/f'entry_{i:03d}.pt',map_location='cpu',weights_only=True) for i in range(20)]
    train_entries=[e for e in entries if e['eligible'] and e['split']=='weak_train']
    if not train_entries or not any(e['eligible'] and e['split']!='weak_train' for e in entries):
        raise ValueError('Empty train or diagnostic holdout')
    initial=metrics(model,adapter,entries,args.arm,args.ranking_weight)
    optimizer=torch.optim.AdamW(adapter.parameters(),lr=SETTINGS['learning_rate'],weight_decay=0.)
    history=[]
    if cp['step']:
        saved=torch.load(args.output/f"step_{cp['step']:05d}.pt",weights_only=True)
        if saved['provenance']!=provenance or saved['step']!=cp['step']:
            raise ValueError('Checkpoint mismatch')
        adapter.load_state_dict(saved['adapter'],strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        history=saved['history']
    order=sample_order(len(train_entries),SETTINGS['total_steps'],SETTINGS['seed'])
    stop=min(SETTINGS['total_steps'],cp['step']+args.max_steps)
    for step in range(cp['step'],stop):
        entry=train_entries[order[step]]
        optimizer.zero_grad(set_to_none=True)
        objective,weak,lower=losses(model,predict(model,adapter,entry,args.arm),entry,args.ranking_weight)
        if not torch.isfinite(objective):
            raise ValueError('Nonfinite objective')
        objective.backward()
        norm=torch.nn.utils.clip_grad_norm_(adapter.parameters(),1.,error_if_nonfinite=True)
        if float(norm)==0:
            raise ValueError('Adapter did not receive gradient')
        optimizer.step()
        history.append(dict(step=step+1,image_id=entry['image_id'],flip=entry['flip'],
                            loss=float(objective.detach()),lower_weak=float(lower.detach()),grad_norm=float(norm)))
        if (step+1)%SETTINGS['checkpoint_every']==0 or step+1==stop:
            name=f'step_{step+1:05d}.pt'
            save_state(args.output/name,dict(provenance=provenance,step=step+1,adapter=adapter.state_dict(),
                                           optimizer=optimizer.state_dict(),history=history))
            cp['files'][name]=digest(args.output/name)
            cp['step']=step+1
            atomic_json(cp_path,cp)
            print(f'{args.arm}: {step+1}/{SETTINGS["total_steps"]} updates',flush=True)
    if fingerprint(model.state_dict())!=base_fingerprint or any(p.grad is not None for p in model.parameters()):
        raise ValueError('Frozen model changed')
    if stop==SETTINGS['total_steps']:
        report=dict(initial=initial,final=metrics(model,adapter,entries,args.arm,args.ranking_weight),
                    trainable_parameters=sum(p.numel() for p in adapter.parameters()),
                    base_model_unchanged=True,initial_adapter_fingerprint=initial_adapter,
                    final_adapter_fingerprint=fingerprint(adapter.state_dict()),
                    actual_updates=stop,accuracy=None,independent_validation=False,automatic_deployment=False)
        atomic_json(args.output/'summary.json',report)
        cp['files']['summary.json']=digest(args.output/'summary.json')
        cp['status']='complete'
        atomic_json(cp_path,cp)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','train'))
    parser.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--cache',type=Path)
    parser.add_argument('--arm',choices=('conditioned','zero_control'),default='conditioned')
    parser.add_argument('--max-steps',type=int,default=24)
    parser.add_argument('--ranking-weight',type=float,default=0.,choices=(0.,.005))
    args=parser.parse_args()
    if args.stage=='train' and (args.cache is None or not 1<=args.max_steps<=96):
        parser.error('Training requires cache and max-steps 1..96')
    args.output.mkdir(parents=True,exist_ok=True)
    lock=args.output/'.running.lock'
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    try:
        os.write(fd,str(os.getpid()).encode('ascii'))
        os.close(fd)
        (prepare if args.stage=='prepare' else train)(args)
    finally:
        lock.unlink()
