"""Cached, bounded weak head adaptation. Separate from reviewed BJJ training."""
import argparse
import importlib.metadata
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

import numpy as np
from bjj_head_train import fingerprint, save_state, rng_state, restore_rng
from maskpose_probe import COMMIT, MODEL_HASH, load_model
from recovery_probe import atomic_json, digest, read
from weak_loader_probe import verify as verify_loader

CODE = ('weak_adaptation.py','bjj_head_train.py','bjj_training_data.py','training_readiness.py',
        'public_bjj_prepare.py','maskpose_probe.py','topdown_pose_probe.py','recovery_probe.py',
        'weak_loader_probe.py','publisher_weak_data.py','cross_video_pose_probe.py')
SETTINGS = dict(seed=921,lr=1e-5,weight_decay=0.,anchor_weight=.1,grad_clip=1.,
                head_only=True,batch_size=1,cpu_threads=4,checkpoint_every=10,
                frozen_batchnorm_statistics=True,training_variants=20)


def loss_masks(weights):
    values = np.asarray(weights)
    if (values.shape != (1,23) or not np.isfinite(values).all()
            or not np.isin(values,[0,1]).all() or values[:,17:].any() or not values.any()):
        raise ValueError('Nonempty binary COCO17 weak mask required; extra six stay zero')
    anchor = np.zeros_like(values,dtype=np.float32)
    anchor[:,:17] = 1-values[:,:17]
    return values.astype(np.float32),anchor


def sample_order(count,steps,seed):
    if count <= 0 or steps <= 0:
        raise ValueError('Positive count and steps required')
    rng,order = random.Random(seed),[]
    while len(order) < steps:
        block = list(range(count))
        rng.shuffle(block)
        order.extend(block)
    return order[:steps]


def validate_scope(scope):
    required = {'local_only':True,'commercial_use':False,'external_distribution':False,
                'independent_ground_truth':False,'source_candidates_unchanged':True,
                'original_model_unchanged':True,'automatic_deployment':False}
    if (scope.get('schema_version') != 1 or scope.get('route') != 'local_publisher_weak_experiment'
            or any(scope.get(k) is not value for k,value in required.items())
            or scope.get('publisher_license') != 'CC BY-NC-SA 4.0'
            or scope.get('training_pool') != 'ViCoS_BJJ:unresolved_subject_pool'
            or scope.get('validation_split') is not None):
        raise ValueError('Separate local noncommercial weak experiment scope required')


def step_loss(model,entry):
    output = model.head(entry['features'])
    weak = model.head.loss_module(output,entry['targets'],entry['weights'])
    anchor = model.head.loss_module(output,entry['teacher'],entry['anchor_weights'])
    return weak + SETTINGS['anchor_weight']*anchor,weak,anchor


def verify_progress(output,provenance):
    path = output/'progress.json'
    if not path.exists():
        if any(p.name != '.running.lock' for p in output.iterdir()):
            raise ValueError('Nonempty output without checkpoint')
        return None
    state = read(path)
    if state['provenance'] != provenance or not 0 <= state['step'] <= provenance['total_steps']:
        raise ValueError('Changed inputs/code or invalid step')
    for name,sha in state['files'].items():
        if Path(name).name != name or digest(output/name) != sha:
            raise ValueError('Changed artifact: '+name)
    for name,sha in provenance['code_hashes'].items():
        if digest(output/name) != sha:
            raise ValueError('Changed code snapshot')
    if state['step'] and state['state_file'] != f"step_{state['step']:05d}.pt":
        raise ValueError('Checkpoint cursor mismatch')
    if state['status'] == 'complete' and state['step'] != provenance['total_steps']:
        raise ValueError('Premature completion')
    return state


def evaluate(root,model,output,progress):
    import cv2
    from PIL import Image,ImageDraw
    from mmpose.apis import inference_topdown
    from cross_video_pose_probe import overlay,validate_task,verify_outputs
    baseline_dir = root/'data/derived/two_athlete/cross_video_pose_v1'
    baseline_state = read(baseline_dir/'checkpoint.json')
    if baseline_state['status'] != 'complete' or baseline_state['provenance']['model_sha256'] != MODEL_HASH:
        raise ValueError('Fixed baseline incomplete or different model')
    verify_outputs(baseline_dir,baseline_state)
    cfg = read(baseline_dir/'boxes_snapshot.json')
    if digest(baseline_dir/'boxes_snapshot.json') != baseline_state['provenance']['boxes_sha256']:
        raise ValueError('Baseline crops changed')
    model.cfg.test_dataloader.dataset.pipeline = [p for p in model.cfg.test_dataloader.dataset.pipeline if p['type'] != 'MaskBackground']
    results = []
    for i,task in enumerate(cfg['tasks']):
        name = f'comparison_{i:02d}.json'
        if name in progress['files']:
            results.append(read(output/name))
            continue
        baseline = read(baseline_dir/f'frame_{i:05d}.json')
        directory = root/'data/derived/video_batch_v1'/task['video_id']
        receipt = read(directory/'receipt.json')
        source = next(r for r in receipt['samples'] if r['source_frame_index'] == task['frame'])
        image_path = directory/source['file']
        if digest(image_path) != baseline['raw_image_sha256']:
            raise ValueError('Comparison image changed')
        image = cv2.imread(str(image_path))
        boxes = validate_task(task,image.shape[1],image.shape[0])
        start = time.perf_counter()
        predictions = inference_topdown(model,image,bboxes=boxes,masks=None)
        seconds = time.perf_counter()-start
        xy = np.stack([p.pred_instances.keypoints[0] for p in predictions])
        scores = np.stack([p.pred_instances.keypoint_scores[0] for p in predictions])
        before = np.asarray(baseline['xy'])
        delta = np.linalg.norm(xy[:,11:17]-before[:,11:17],axis=-1)
        if not np.isfinite(xy).all() or not np.isfinite(scores).all():
            raise ValueError('Nonfinite adapted predictions')
        rgb = cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
        sheet = Image.new('RGB',(1200,1180),'white')
        sheet.paste(overlay(rgb,boxes,before,np.asarray(baseline['scores']),'BASE MODEL '+task['video_id']), (0,0))
        sheet.paste(overlay(rgb,boxes,xy,scores,'WEAK ADAPTED '+str(task['frame'])), (0,590))
        ImageDraw.Draw(sheet).text((10,1168),'Displacement is NOT error reduction. Fixed developer crops; no automatic athlete identity validation.',fill='black')
        preview = f'comparison_{i:02d}.jpg'
        sheet.save(output/preview,quality=95)
        row = dict(task=task,baseline_json_sha256=digest(baseline_dir/f'frame_{i:05d}.json'),
                   raw_image_sha256=digest(image_path),baseline_xy=before.tolist(),adapted_xy=xy.tolist(),
                   adapted_scores=scores.tolist(),lower_body_displacement_px=delta.tolist(),
                   inference_seconds=seconds,independent_test=False,accuracy=None,
                   identity_verified=False,preview=preview)
        atomic_json(output/name,row)
        progress['files'][name] = digest(output/name)
        progress['files'][preview] = digest(output/preview)
        atomic_json(output/'progress.json',progress)
        results.append(row)
        print(f'Comparison {i+1}/{len(cfg["tasks"])} saved',flush=True)
    return results


def run(args):
    root = args.root.resolve()
    loader = root/'data/derived/two_athlete/weak_loader_v1'
    loader_state = read(loader/'progress.json')
    verify_loader(loader,loader_state)
    if loader_state['status'] != 'complete':
        raise ValueError('Complete verified weak loader required')
    scope_path = root/'config/weak_training_scope_v1.json'
    scope = read(scope_path)
    validate_scope(scope)
    vendor = root/'data/derived/two_athlete/vendor/BBoxMaskPose'
    model_path = root/'data/derived/two_athlete/models/MaskPose-s-1.1.0.pth'
    git = lambda *p: subprocess.check_output(['git','-C',str(vendor),*p],text=True).strip()
    if digest(model_path) != MODEL_HASH or git('rev-parse','HEAD') != COMMIT or git('status','--porcelain','--untracked-files=no'):
        raise ValueError('Base model/vendor changed')
    provenance = dict(loader_progress_sha256=digest(loader/'progress.json'),scope_sha256=digest(scope_path),
                      baseline_checkpoint_sha256=digest(root/'data/derived/two_athlete/cross_video_pose_v1/checkpoint.json'),
                      total_steps=args.steps,settings=SETTINGS,model_sha256=MODEL_HASH,vendor_commit=COMMIT,
                      code_hashes={n:digest(Path(__file__).with_name(n)) for n in CODE},
                      packages={n:importlib.metadata.version(n) for n in ('torch','numpy','mmcv','mmengine')})
    progress = verify_progress(args.output,provenance)
    if progress and progress['status'] == 'complete':
        print('Completed weak adaptation verified without model load or optimizer.')
        return
    if progress is None:
        for name in CODE:
            shutil.copyfile(Path(__file__).with_name(name),args.output/name)
        atomic_json(args.output/'scope_snapshot.json',scope)
        progress = dict(provenance=provenance,step=0,status='in_progress',state_file=None,
                        files={'scope_snapshot.json':digest(args.output/'scope_snapshot.json')})
        atomic_json(args.output/'progress.json',progress)
    sys.path.insert(0,str(vendor))
    import torch
    random.seed(SETTINGS['seed'])
    np.random.seed(SETTINGS['seed'])
    torch.manual_seed(SETTINGS['seed'])
    torch.use_deterministic_algorithms(True)
    model = load_model(vendor,model_path)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in model.head.parameters():
        parameter.requires_grad_(True)
    backbone_hash = fingerprint(model.backbone.state_dict())
    base_head_hash = fingerprint(model.head.state_dict())
    optimizer = torch.optim.AdamW(model.head.parameters(),lr=SETTINGS['lr'],weight_decay=0.)
    cache_path = args.output/'features.pt'
    if 'features.pt' in progress['files']:
        cache = torch.load(cache_path,map_location='cpu',weights_only=True)
    else:
        entries,timings = [],[]
        for i in range(10):
            for condition in ('original','horizontal_flip'):
                with np.load(loader/f'tensors_{i:02d}_{condition}.npz',allow_pickle=False) as packed:
                    weights,anchor = loss_masks(packed['weights'])
                    inputs = torch.from_numpy(packed['inputs'])
                    start = time.perf_counter()
                    with torch.no_grad():
                        features = tuple(v.detach() for v in model.extract_feat(inputs))
                        teacher = model.head(features).detach()
                    timings.append(time.perf_counter()-start)
                    entries.append(dict(sample_id=loader_state['provenance']['sample_ids'][i],condition=condition,
                                        features=features,teacher=teacher,targets=torch.from_numpy(packed['heatmaps']),
                                        weights=torch.from_numpy(weights),anchor_weights=torch.from_numpy(anchor)))
        with torch.no_grad():
            baseline_loss = float(np.mean([float(step_loss(model,e)[1]) for e in entries]))
        cache = dict(entries=entries,feature_and_teacher_seconds=timings,baseline_weak_fit_loss=baseline_loss,
                     base_head_fingerprint=base_head_hash,loader_sha256=provenance['loader_progress_sha256'])
        save_state(cache_path,cache)
        progress['files']['features.pt'] = digest(cache_path)
        atomic_json(args.output/'progress.json',progress)
        print('Cached 20 inputs: backbone features and base teacher outputs',flush=True)
    if cache['base_head_fingerprint'] != base_head_hash or cache['loader_sha256'] != provenance['loader_progress_sha256']:
        raise ValueError('Feature cache belongs to different base/input')
    history = []
    if progress['step']:
        saved = torch.load(args.output/progress['state_file'],map_location='cpu',weights_only=True)
        if saved['provenance'] != provenance or saved['step'] != progress['step']:
            raise ValueError('Optimizer provenance changed')
        model.head.load_state_dict(saved['head'],strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        restore_rng(saved['rng'])
        history = saved['history']
        if len(history) != progress['step']:
            raise ValueError('History length differs')
    order = sample_order(20,args.steps,SETTINGS['seed'])
    stop = min(args.steps,progress['step']+args.max_steps)
    for step in range(progress['step'],stop):
        entry = cache['entries'][order[step]]
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss,weak,anchor = step_loss(model,entry)
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite weak objective')
        loss.backward()
        grad = model.head.final_layer.weight.grad
        if grad is None or grad[17:].count_nonzero().item():
            raise ValueError('Extra six channels unexpectedly supervised')
        norm = torch.nn.utils.clip_grad_norm_(model.head.parameters(),SETTINGS['grad_clip'],error_if_nonfinite=True)
        optimizer.step()
        history.append(dict(step=step+1,sample_id=entry['sample_id'],condition=entry['condition'],
                            weak_loss=float(weak.detach()),anchor_loss=float(anchor.detach()),
                            objective=float(loss.detach()),grad_norm=float(norm),compute_seconds=time.perf_counter()-start))
        if (step+1)%SETTINGS['checkpoint_every'] == 0 or step+1 == stop:
            name = f'step_{step+1:05d}.pt'
            save_state(args.output/name,dict(step=step+1,provenance=provenance,head=model.head.state_dict(),
                        optimizer=optimizer.state_dict(),rng=rng_state(),history=history))
            progress.update(step=step+1,state_file=name)
            progress['files'][name] = digest(args.output/name)
            atomic_json(args.output/'progress.json',progress)
            print(f'Saved weak optimizer step {step+1}/{args.steps}',flush=True)
    if fingerprint(model.backbone.state_dict()) != backbone_hash:
        raise ValueError('Frozen backbone changed')
    if progress['step'] == args.steps:
        with torch.no_grad():
            final_loss = float(np.mean([float(step_loss(model,e)[1]) for e in cache['entries']]))
        comparisons = evaluate(root,model,args.output,progress)
        displacement = np.asarray([r['lower_body_displacement_px'] for r in comparisons])
        summary = dict(status='complete_local_weak_experiment',optimizer_steps=args.steps,images=5,person_samples=10,
                       cached_training_variants=20,weak_body_points=96,weak_lower_body_points=16,
                       initial_same_training_pool_weak_loss=cache['baseline_weak_fit_loss'],
                       final_same_training_pool_weak_loss=final_loss,independent_validation=False,accuracy=None,
                       head_changed=fingerprint(model.head.state_dict()) != base_head_hash,backbone_unchanged=True,
                       base_head_fingerprint=base_head_hash,final_head_fingerprint=fingerprint(model.head.state_dict()),
                       feature_and_teacher_total_seconds=sum(cache['feature_and_teacher_seconds']),
                       head_step_compute_total_seconds=sum(r['compute_seconds'] for r in history),
                       head_step_compute_median_seconds=float(np.median([r['compute_seconds'] for r in history])),
                       comparison_frames=len(comparisons),new_comparison_pose_outputs=2*len(comparisons),
                       baseline_prediction_reused=True,lower_body_displacement_median_px=float(np.median(displacement)),
                       lower_body_displacement_max_px=float(displacement.max()),
                       automatic_identity_tracking=False,automatic_deployment=False,
                       interpretation='Weak training fit and prediction changes only; neither is proof of true pose accuracy.',history=history)
        atomic_json(args.output/'summary.json',summary)
        progress['files']['summary.json'] = digest(args.output/'summary.json')
        progress['status'] = 'complete'
        atomic_json(args.output/'progress.json',progress)
    print(f"{progress['status']}: {progress['step']}/{args.steps}",flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path.cwd())
    parser.add_argument('--output',type=Path,default=Path('data/derived/two_athlete/weak_adaptation_v1'))
    parser.add_argument('--steps',type=int,default=40)
    parser.add_argument('--max-steps',type=int,default=10)
    args = parser.parse_args()
    if not 1 <= args.steps <= 100 or args.max_steps < 1:
        parser.error('Use 1..100 total steps and a positive per-run budget')
    args.output.mkdir(parents=True,exist_ok=True)
    lock = args.output/'.running.lock'
    with lock.open('x',encoding='ascii') as stream:
        stream.write(str(os.getpid()))
    try:
        run(args)
    finally:
        lock.unlink()
