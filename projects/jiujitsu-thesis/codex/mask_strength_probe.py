"""Fixed assisted masks, three background strengths, captured actual PMPose inputs."""
import argparse
import copy
import importlib.metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from cross_video_pose_probe import overlay, validate_task, verify_outputs
from maskpose_probe import COMMIT, body_candidates, polygon_masks
from pmpose_probe import MODEL_HASH, extract_predictions, load_pmpose, probability_table, review_flags
from pose_mask_refine import mask_diagnostics, verify_complete
from recovery_probe import atomic_json, digest, pending_frames, read

ALPHAS = (0.25, 0.75, 1.0)
MEAN = np.array([123.675, 116.28, 103.53])
STD = np.array([58.395, 57.12, 57.375])


def strength_pipeline(pipeline, alpha):
    if not np.isfinite(alpha) or alpha not in ALPHAS:
        raise ValueError('Strength outside frozen experiment plan')
    result = copy.deepcopy(pipeline)
    steps = [s for s in result if s['type'] == 'MaskBackground']
    if len(steps) != 1:
        raise ValueError('Exactly one mask transform required')
    step = steps[0]
    if step.get('alpha') != .25 or step.get('continue_on_failure') is not False:
        raise ValueError('Unexpected official baseline masking')
    if any(step.get(k, default) != default for k, default in
           [('prob', 1.), ('erode_prob', 0.), ('dilate_prob', 0.)]):
        raise ValueError('Stochastic mask changes not allowed')
    step['alpha'] = alpha
    return result


def actual_rgb(captured):
    if len(captured) != 1 or captured[0].shape != (2, 3, 256, 192):
        raise ValueError('Actual input missing or wrong shape')
    raw = captured[0]
    if not np.isfinite(raw).all():
        raise ValueError('Non-finite model input')
    decoded = raw.transpose(0, 2, 3, 1)*STD + MEAN
    if decoded.min() < -.01 or decoded.max() > 255.01:
        raise ValueError('Unexpected normalization/range')
    return decoded.clip(0, 255).round().astype(np.uint8)


def check_control(xy, fields, prior):
    errors = {}
    for name, current, old in [('xy', xy, prior['xy'])] + [
            (key, value, prior['fields'][key]) for key, value in fields.items()]:
        old = np.asarray(old)
        if current.shape != old.shape or not np.isfinite(old).all():
            raise ValueError('Invalid prior control')
        errors[name] = float(np.abs(current-old).max())
        if not np.allclose(current, old, atol=1e-6, rtol=0):
            raise ValueError('Alpha .25 does not reproduce prior positive-mask output')
    return errors


def input_diagnostics(images):
    if len(images) != len(ALPHAS) or any(a.shape != (2,256,192,3) or a.dtype != np.uint8 for a in images):
        raise ValueError('Unexpected RGB input plan')
    for first, second in zip(images, images[1:]):
        if np.any(second.astype(int) > first.astype(int) + 1):
            raise ValueError('Stronger suppression unexpectedly brightens inputs')
    return [{'alpha': alpha, 'background_retention': 1-alpha,
             'black_pixel_fraction_per_target': [float(np.all(a == 0, axis=-1).mean()) for a in im],
             'changed_pixel_fraction_vs_control': [float(np.any(a != b, axis=-1).mean()) for a,b in zip(im,images[0])],
             'not_accuracy': True} for alpha, im in zip(ALPHAS, images)]


def input_sheet(images, label):
    sheet = Image.new('RGB', (1200, 310), 'white')
    d = ImageDraw.Draw(sheet)
    d.text((8, 5), label+' | actual preprocessor RGB; developer masks, NOT ground truth', fill='black')
    for col, (alpha, im) in enumerate(zip(ALPHAS, images)):
        for slot, target in enumerate(('A', 'B')):
            x = (col*2+slot)*200
            d.text((x+4, 27), f'alpha={alpha:.2f} / {target}', fill='black')
            sheet.paste(Image.fromarray(im[slot]), (x+4, 50))
    return sheet


def run(args):
    baseline = args.assisted/'pose'
    sam = args.assisted/'sam'
    pc, sc = verify_complete(baseline), verify_complete(sam)
    verify_complete(args.pmpose)
    if pc['provenance']['sam_checkpoint_sha256'] != digest(sam/'checkpoint.json'):
        raise ValueError('Mismatched assisted stages')
    if any(c['provenance']['prompt_condition'] != 'positive' for c in (pc,sc)):
        raise ValueError('Only frozen positive-point masks are allowed')
    if pc['provenance']['pmpose_checkpoint_sha256'] != digest(args.pmpose/'checkpoint.json'):
        raise ValueError('PMPose source changed')
    cfg = read(args.pmpose/'boxes_snapshot.json')
    regions = read(args.pmpose/'regions_snapshot.json')
    for name, key in [('boxes_snapshot.json','box_sha256'),('regions_snapshot.json','regions_sha256')]:
        if digest(args.pmpose/name) != pc['provenance'][key]:
            raise ValueError('Input geometry changed')
    tasks = cfg['tasks']
    if pc['provenance']['planned_frames'] != list(range(len(tasks))):
        raise ValueError('Task plan changed')
    packages = {d.metadata['Name']:d.version for d in importlib.metadata.distributions()}
    if packages != pc['provenance']['packages']:
        raise ValueError('Control runtime must match')
    git = lambda *p: subprocess.check_output(['git','-C',str(args.vendor),*p],text=True).strip()
    if git('rev-parse','HEAD') != COMMIT or git('status','--porcelain','--untracked-files=no'):
        raise ValueError('Vendor changed')
    if digest(args.model) != MODEL_HASH:
        raise ValueError('Model changed')
    code = {n:Path(__file__).with_name(n) for n in pc['provenance']['code_hashes']}
    for name, path in code.items():
        if digest(path) != pc['provenance']['code_hashes'][name] or digest(baseline/name) != digest(path):
            raise ValueError('Assisted helper changed')
    code[Path(__file__).name] = Path(__file__)
    samples = []
    for vid, data in cfg['videos'].items():
        receipt = args.batch/vid/'receipt.json'
        if digest(receipt) != pc['provenance']['receipt_hashes'][vid]:
            raise ValueError('Receipt changed')
        if digest(Path(read(receipt)['source_path'])) != data['source_sha256']:
            raise ValueError('Source changed')
    for i, task in enumerate(tasks):
        receipt = read(args.batch/task['video_id']/'receipt.json')
        sample = next(s for s in receipt['samples'] if s['source_frame_index'] == task['frame'])
        path = args.batch/task['video_id']/sample['file']
        if digest(path) != sample['sha256'] or sample['sha256'] != pc['provenance']['sample_hashes'][i]:
            raise ValueError('Sample changed')
        prior = read(baseline/f'frame_{i:05d}.json')
        if (prior['video_id'],prior['source_frame_index'],prior['status']) != (task['video_id'],task['frame'],'predicted_unverified'):
            raise ValueError('Prior row differs')
        samples.append((path,sample))
    provenance = {'planned_frames':list(range(len(tasks))), 'alphas':list(ALPHAS),
        'assisted_pose_checkpoint_sha256':digest(baseline/'checkpoint.json'),
        'assisted_sam_checkpoint_sha256':digest(sam/'checkpoint.json'),
        'pmpose_checkpoint_sha256':digest(args.pmpose/'checkpoint.json'),
        'code_hashes':{n:digest(p) for n,p in code.items()},'packages':packages,
        'model_sha256':MODEL_HASH,'vendor_commit':COMMIT,'device':'cpu','threads':4,'seed':0,
        'input_wh':[192,256],'capture':'post-normalization tensor and inverted RGB',
        'control_repeated_to_verify_capture':True,'mask_condition':'AI developer positive points',
        'accuracy':None,'split':'development_only','training_steps':0}
    cp, pending = pending_frames(args.output,provenance)
    verify_outputs(args.output,cp)
    for name,path in {**code, 'boxes_snapshot.json':args.pmpose/'boxes_snapshot.json',
                      'regions_snapshot.json':args.pmpose/'regions_snapshot.json'}.items():
        target = args.output/name
        if target.exists():
            if digest(target) != digest(path):
                raise ValueError('Snapshot changed')
        elif cp['completed']:
            raise ValueError('Missing snapshot')
        else:
            shutil.copyfile(path,target)
    if cp['status'] == 'complete':
        if pending:
            raise ValueError('Premature complete')
        print('Complete mask-strength outputs verified without inference.')
        return
    sys.path.insert(0,str(args.vendor.resolve()))
    import torch
    from mmpose.apis import inference_topdown
    torch.manual_seed(0)
    np.random.seed(0)
    model = load_pmpose(args.vendor,args.model)
    prep = model.data_preprocessor
    if not np.allclose(prep.mean.detach().cpu().numpy().reshape(3),MEAN) or not np.allclose(prep.std.detach().cpu().numpy().reshape(3),STD):
        raise ValueError('Unexpected preprocessing normalization')
    pipeline = copy.deepcopy(model.cfg.test_dataloader.dataset.pipeline)
    captured = []
    hook = prep.register_forward_hook(lambda module, inputs, output: captured.append(output['inputs'].detach().cpu().numpy().copy()))
    try:
        for i in pending[:args.max_samples]:
            task, (path,sample) = tasks[i],samples[i]
            bgr = cv2.imread(str(path))
            if bgr is None or bgr.shape[:2] != (sample['height'],sample['width']):
                raise ValueError('Decode mismatch')
            rgb = cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
            boxes = validate_task(task,sample['width'],sample['height'])
            masks = np.stack([np.asarray(Image.open(sam/f'mask_{i:05d}_{t}.png'))//255 for t in ('A','B')]).astype(np.uint8)
            mask_diagnostics(masks)
            if min(int(m.sum()) for m in masks) < 16:
                raise ValueError('Empty fixed mask; no fallback permitted')
            dev = polygon_masks(regions['frames'][i],sample['width'],sample['height'])
            variants, files, images = [], {}, []
            comparison = Image.new('RGB',(1200,1740),'white')
            label = f"{task['video_id']} frame {task['frame']}"
            for k,alpha in enumerate(ALPHAS):
                model.cfg.test_dataloader.dataset.pipeline = strength_pipeline(pipeline,alpha)
                captured.clear()
                start = time.perf_counter()
                preds = inference_topdown(model,bgr,bboxes=boxes,masks=masks)
                elapsed = time.perf_counter()-start
                xy,fields = extract_predictions(preds)
                actual = actual_rgb(captured)
                images.append(actual)
                control = check_control(xy,fields,read(baseline/f'frame_{i:05d}.json')) if k == 0 else None
                stem = f'{i:05d}_alpha_{alpha:.2f}'
                for slot,target in enumerate(('A','B')):
                    name = f'input_{stem}_{target}.png'
                    Image.fromarray(actual[slot]).save(args.output/name)
                    files[name] = digest(args.output/name)
                name = f'tensor_{stem}.npz'
                temp = args.output/(name+'.tmp.npz')
                np.savez_compressed(temp,normalized_inputs=captured[0])
                os.replace(temp,args.output/name)
                files[name] = digest(args.output/name)
                flags = review_flags(xy,fields['keypoints_probs'],fields['keypoints_visible'],dev,boxes)
                pose = overlay(rgb,boxes,xy,np.ones((2,23)),label)
                d = ImageDraw.Draw(pose)
                d.rectangle((0,0,1200,23),fill='white')
                d.text((8,8),f'{label} | alpha={alpha:.2f}, outside retention={1-alpha:.2f} | assisted masks, UNVERIFIED',fill='black')
                comparison.paste(pose,(0,k*580))
                for name,im in [(f'pose_{stem}.jpg',pose),(f'uncertainty_{stem}.jpg',probability_table(fields,flags,f'alpha {alpha:.2f}'))]:
                    im.save(args.output/name,quality=95)
                    files[name] = digest(args.output/name)
                variants.append({'alpha':alpha,'xy':xy.tolist(),'fields':{n:v.tolist() for n,v in fields.items()},
                    'review_flags':flags,'control_max_abs_differences':control,'inference_seconds':elapsed,
                    'athletes':body_candidates(xy,fields['keypoint_scores'],sample['width'],sample['height']),
                    'identity_verified':False,'joint_measurements':None,'accuracy':None})
            diagnostics = input_diagnostics(images)
            for name,im in [(f'frame_{i:05d}.jpg',comparison),(f'inputs_{i:05d}.jpg',input_sheet(images,label))]:
                im.save(args.output/name,quality=95)
                files[name] = digest(args.output/name)
            row = {'video_id':task['video_id'],'source_frame_index':task['frame'],'pts_s':sample['pts_s'],
                'variants':variants,'input_diagnostics':diagnostics,'files':files,'not_ground_truth':True,
                'preview_sha256':files[f'frame_{i:05d}.jpg']}
            file = args.output/f'frame_{i:05d}.json'
            atomic_json(file,row)
            cp['completed'][str(i)] = digest(file)
            atomic_json(args.output/'checkpoint.json',cp)
            print(f'Saved strength task {i}: three conditions, actual inputs, control verified',flush=True)
    finally:
        hook.remove()
    if len(cp['completed']) == len(tasks):
        rows = [read(args.output/f'frame_{i:05d}.json') for i in range(len(tasks))]
        counts = []
        for k,alpha in enumerate(ALPHAS):
            flagged = [sum(bool(j['review_reasons']) for a in row['variants'][k]['review_flags'] for j in a['joints'].values()) for row in rows]
            counts.append({'alpha':alpha,'flagged_per_frame':flagged,'flagged_total':sum(flagged),'candidate_count':12*len(rows)})
        atomic_json(args.output/'summary.json',{'frames':len(rows),'pose_outputs':6*len(rows),
            'repeated_control_poses':2*len(rows),'stronger_mask_poses':4*len(rows),'review_counts':counts,
            'all_controls_reproduced':True,'measurement_approved':0,'accuracy':None,'training_steps':0,
            'automatic_tracking':False,'foot_landmarks':None,'not_ground_truth':True})
        cp.update(status='complete',artifacts={'summary.json':digest(args.output/'summary.json')})
        atomic_json(args.output/'checkpoint.json',cp)
    print(f"{cp['status']}: {len(cp['completed'])}/{len(tasks)}",flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name,default in {'assisted':'data/derived/two_athlete/ownership_positive_v1',
        'pmpose':'data/derived/two_athlete/pmpose_v1','batch':'data/derived/video_batch_v1',
        'vendor':'data/derived/two_athlete/vendor/BBoxMaskPose','model':'data/derived/two_athlete/models/PMPose-s-1.0.0.pth',
        'output':'data/derived/two_athlete/mask_strength_v1'}.items():
        parser.add_argument('--'+name,type=Path,default=Path(default))
    parser.add_argument('--max-samples',type=int,default=2)
    args = parser.parse_args()
    if args.max_samples < 1:
        parser.error('max-samples must be positive')
    args.output.mkdir(parents=True,exist_ok=True)
    lock = args.output/'.running.lock'
    fd = os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    try:
        os.write(fd,str(os.getpid()).encode('ascii'))
        os.close(fd)
        run(args)
    finally:
        lock.unlink()
