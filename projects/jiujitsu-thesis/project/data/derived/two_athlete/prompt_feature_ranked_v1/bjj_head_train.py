"""Bounded MaskPose head adaptation with reviewed-data gate and exact resume smoke mode."""
import argparse
import copy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys

import numpy as np

from bjj_training_data import synthetic_fixture, targets23, validate_manifest
from maskpose_probe import COMMIT, MODEL_HASH, load_model
from recovery_probe import atomic_json, digest, read

SETTINGS = {'model':'MaskPose-s-1.1.0','adaptation':'head_only_no_mask_visible_COCO17',
            'lr':1e-5,'weight_decay':0.,'batch_size':1,'seed':719,'cpu_threads':4,
            'frozen_backbone':True,'frozen_batchnorm_statistics':True,
            'augmentation':False,'target_extra_six_weights':0,'grad_clip':1.0}


def fingerprint(state):
    h = hashlib.sha256()
    for name, value in sorted(state.items()):
        arr = value.detach().cpu().contiguous().numpy()
        h.update(name.encode('utf-8'))
        h.update(str((arr.shape,str(arr.dtype))).encode('ascii'))
        h.update(arr.tobytes())
    return h.hexdigest()


def save_state(path, payload):
    import torch
    temp = path.with_suffix('.tmp')
    with temp.open('wb') as stream:
        torch.save(payload,stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp,path)


def rng_state():
    import torch
    state = np.random.get_state()
    return {'python':random.getstate(),'torch':torch.get_rng_state(),
            'numpy':[state[0],state[1].tolist(),int(state[2]),int(state[3]),float(state[4])]}


def restore_rng(state):
    import torch
    random.setstate(state['python'])
    torch.set_rng_state(state['torch'])
    v = state['numpy']
    np.random.set_state((v[0],np.asarray(v[1],dtype=np.uint32),v[2],v[3],v[4]))


def prepare_sample(model, pipeline, row, image):
    from mmengine.dataset import pseudo_collate
    xy, weights = targets23(row['keypoints'],row['width'],row['height'])
    info = copy.deepcopy(model.dataset_meta)
    info.update(img=image.copy(),bbox=np.asarray([row['bbox_xyxy']],dtype=np.float32),
                bbox_score=np.ones(1,dtype=np.float32),keypoints=xy,keypoints_visible=weights)
    packed = pipeline(info)
    data = model.data_preprocessor(pseudo_collate([packed]),training=True)
    target = data['data_samples'][0].gt_instance_labels.keypoint_weights
    if target.shape != (1,23) or target[0,17:].count_nonzero().item() != 0:
        raise ValueError('Unmapped body channels must not receive supervision')
    missing = np.flatnonzero(weights[0] == 0)
    if target[0,missing].count_nonzero().item() != 0 or target.count_nonzero().item() == 0:
        raise ValueError('Target visibility contract failed after official codec')
    return data


def verify_progress(output, provenance):
    path = output/'progress.json'
    if not path.exists():
        if any(p.name != '.running.lock' for p in output.iterdir()):
            raise ValueError('Nonempty output without progress; use a new folder')
        return {'provenance':provenance,'step':0,'status':'in_progress','state_file':None}
    progress = read(path)
    if progress['provenance'] != provenance:
        raise ValueError('Changed code/data/runtime/settings; use a new output')
    if not 0 <= progress['step'] <= provenance['total_steps']:
        raise ValueError('Invalid checkpoint cursor')
    if progress['state_file']:
        name = f"step_{progress['step']:05d}.pt"
        if progress['state_file'] != name or digest(output/name) != progress['state_sha256']:
            raise ValueError('Checkpoint name/hash mismatch; do not deserialize')
    elif progress['step']:
        raise ValueError('Missing optimizer checkpoint')
    if progress['status'] == 'complete':
        if progress['step'] != provenance['total_steps'] or digest(output/'summary.json') != progress['summary_sha256']:
            raise ValueError('Incomplete or changed final summary')
    return progress


def run(args):
    if args.mode == 'smoke':
        if args.manifest is not None or args.data_root is not None:
            raise ValueError('Smoke mode only uses built-in procedural fixtures')
        manifest, images = synthetic_fixture()
        rows = manifest['rows']
    else:
        if args.manifest is None or args.data_root is None:
            raise ValueError('Reviewed mode requires manifest and data root')
        manifest = read(args.manifest)
        rows, images = validate_manifest(manifest,args.data_root)
    # All data gates precede model construction and checkpoint deserialization.
    if digest(args.model) != MODEL_HASH:
        raise ValueError('Untrusted base model')
    git = lambda *p: subprocess.check_output(['git','-C',str(args.vendor),*p],text=True).strip()
    if git('rev-parse','HEAD') != COMMIT or git('status','--porcelain','--untracked-files=no'):
        raise ValueError('Vendor changed')
    code = {n:Path(__file__).with_name(n) for n in ('bjj_head_train.py','bjj_training_data.py',
        'training_readiness.py','public_bjj_prepare.py','maskpose_probe.py','topdown_pose_probe.py','recovery_probe.py')}
    data_hash = hashlib.sha256(json.dumps(manifest,sort_keys=True,allow_nan=False).encode('utf-8')).hexdigest()
    provenance = {'mode':args.mode,'total_steps':args.steps,'settings':SETTINGS,'manifest_sha256':data_hash,
        'base_model_sha256':MODEL_HASH,'vendor_commit':COMMIT,'code_hashes':{n:digest(p) for n,p in code.items()},
        'packages':{d.metadata['Name']:d.version for d in importlib.metadata.distributions()},
        'data_root':str(args.data_root.resolve()) if args.data_root else None,
        'test_split_never_used':True,'validation_metric':'visible_target_heatmap_loss_not_pose_accuracy'}
    progress = verify_progress(args.output,provenance)
    if not (args.output/'progress.json').exists():
        atomic_json(args.output/'progress.json',progress)
    for name,path in code.items():
        dest = args.output/name
        if dest.exists():
            if digest(dest) != digest(path):
                raise ValueError('Changed code snapshot')
        elif progress['step']:
            raise ValueError('Missing code snapshot')
        else:
            shutil.copyfile(path,dest)
    snapshot = args.output/'manifest_snapshot.json'
    if snapshot.exists():
        if read(snapshot) != manifest:
            raise ValueError('Changed manifest snapshot')
    elif progress['step']:
        raise ValueError('Missing manifest snapshot')
    else:
        atomic_json(snapshot,manifest)
    if progress['status'] == 'complete':
        print('Complete training infrastructure run verified without optimization.')
        return
    sys.path.insert(0,str(args.vendor.resolve()))
    import torch
    from mmengine.dataset import Compose
    random.seed(SETTINGS['seed'])
    np.random.seed(SETTINGS['seed'])
    torch.manual_seed(SETTINGS['seed'])
    torch.set_num_threads(SETTINGS['cpu_threads'])
    torch.use_deterministic_algorithms(True)
    model = load_model(args.vendor,args.model)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.head.parameters():
        p.requires_grad_(True)
    # Head gradients stay enabled in eval mode; BN statistics remain frozen for batch size 1.
    optimizer = torch.optim.AdamW(model.head.parameters(),lr=SETTINGS['lr'],weight_decay=SETTINGS['weight_decay'])
    backbone_before = fingerprint(model.backbone.state_dict())
    base_head = fingerprint(model.head.state_dict())
    pipeline = Compose([dict(type='LoadImage'),dict(type='GetBBoxCenterScale'),
        dict(type='TopdownAffine',input_size=(192,256),use_udp=True),
        dict(type='GenerateTarget',encoder=dict(model.cfg.codec)),dict(type='PackPoseInputs')])
    history = []
    if progress['step']:
        state = torch.load(args.output/progress['state_file'],map_location='cpu',weights_only=True)
        if state['step'] != progress['step'] or state['provenance'] != provenance:
            raise ValueError('Optimizer state provenance differs')
        model.head.load_state_dict(state['head'],strict=True)
        optimizer.load_state_dict(state['optimizer'])
        restore_rng(state['rng'])
        history = state['history']
        if len(history) != progress['step']:
            raise ValueError('History/cursor mismatch')
    train = [r for r in rows if r['split'] == 'train']
    validation = [r for r in rows if r['split'] == 'validation']
    prepared = {r['sample_id']:prepare_sample(model,pipeline,r,images[r['sample_id']]) for r in train+validation}
    # This limited baseline uses fixed crops, no stochastic augmentations or feature training.
    with torch.no_grad():
        features = {key:model.extract_feat(data['inputs']) for key,data in prepared.items()}
    for step in range(progress['step'],min(args.steps,progress['step']+args.max_steps_per_run)):
        row = train[step % len(train)]
        key = row['sample_id']
        optimizer.zero_grad(set_to_none=True)
        loss = model.head.loss(features[key],prepared[key]['data_samples'],train_cfg={'compute_acc':False})['loss_kpt']
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite training loss')
        loss.backward()
        gradient = model.head.final_layer.weight.grad
        if gradient is None or not torch.isfinite(gradient).all() or gradient[17:].count_nonzero().item():
            raise ValueError('Unmapped output channels received gradients')
        norm = torch.nn.utils.clip_grad_norm_(model.head.parameters(),SETTINGS['grad_clip'],error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            values = [float(model.head.loss(features[r['sample_id']],prepared[r['sample_id']]['data_samples'],
                      train_cfg={'compute_acc':False})['loss_kpt']) for r in validation]
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite validation loss')
        history.append({'step':step+1,'sample_id':key,'train_loss_before_step':float(loss.detach()),
                        'validation_loss_after_step':float(np.mean(values)),'grad_norm_before_clip':float(norm),
                        'unmapped_output_gradient_max':0.0})
        state = {'step':step+1,'provenance':provenance,'head':model.head.state_dict(),
                 'optimizer':optimizer.state_dict(),'rng':rng_state(),'history':history}
        name = f'step_{step+1:05d}.pt'
        save_state(args.output/name,state)
        progress.update(step=step+1,state_file=name,state_sha256=digest(args.output/name))
        atomic_json(args.output/'progress.json',progress)
        print(f"Saved optimizer step {step+1}/{args.steps} ({args.mode}); train loss {history[-1]['train_loss_before_step']:.6f}",flush=True)
    if fingerprint(model.backbone.state_dict()) != backbone_before:
        raise ValueError('Frozen backbone changed')
    if progress['step'] == args.steps:
        summary = {'status':'complete','mode':args.mode,'optimizer_steps':args.steps,
            'bjj_optimizer_steps':args.steps if args.mode == 'reviewed' else 0,
            'synthetic_optimizer_steps':args.steps if args.mode == 'smoke' else 0,
            'base_head_fingerprint':base_head,'final_head_fingerprint':fingerprint(model.head.state_dict()),
            'head_changed':fingerprint(model.head.state_dict()) != base_head,'backbone_unchanged':True,
            'history':history,'accuracy':None,'injury_risk':None,'test_split_used':False,
            'scope':'MaskPose head-only no-mask infrastructure; NOT PMPose or whole-pipeline adaptation',
            'trainable_parameters':sum(p.numel() for p in model.head.parameters())}
        atomic_json(args.output/'summary.json',summary)
        progress.update(status='complete',summary_sha256=digest(args.output/'summary.json'))
        atomic_json(args.output/'progress.json',progress)
    print(f"{progress['status']}: {progress['step']}/{args.steps}",flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['smoke','reviewed'],required=True)
    parser.add_argument('--manifest',type=Path)
    parser.add_argument('--data-root',type=Path)
    parser.add_argument('--steps',type=int,default=4)
    parser.add_argument('--max-steps-per-run',type=int,default=2)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--vendor',type=Path,default=Path('data/derived/two_athlete/vendor/BBoxMaskPose'))
    parser.add_argument('--model',type=Path,default=Path('data/derived/two_athlete/models/MaskPose-s-1.1.0.pth'))
    args = parser.parse_args()
    if not 1 <= args.steps <= 100 or args.max_steps_per_run < 1:
        parser.error('This bounded trainer accepts 1..100 total steps and positive batch budget')
    args.output.mkdir(parents=True,exist_ok=True)
    lock = args.output/'.running.lock'
    fd = os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    try:
        os.write(fd,str(os.getpid()).encode('ascii'))
        os.close(fd)
        run(args)
    finally:
        lock.unlink()
