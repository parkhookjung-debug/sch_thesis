"""Paper-based PMPose-S paired probe with explicit probabilistic output contracts."""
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
from cross_video_mask_probe import validate_regions
from maskpose_probe import BODY, COMMIT, body_candidates, polygon_masks
from recovery_probe import atomic_json, digest, pending_frames, read

MODEL_HASH = '7255986ab80a4e2c7b60f135fd4b0ffb9438991f21ac1c23a7c54cd1ecf79bee'
MODEL_URL = 'https://huggingface.co/vrg-prague/BBoxMaskPose/resolve/cfc89052cf16655a52889f1f4e1b866e74a6c19c/PMPose/PMPose-s-1.0.0.pth'
CONDITIONS = ('no_mask', 'developer_coarse')
FIELDS = ('keypoint_scores', 'keypoints_probs', 'keypoints_visible', 'keypoints_oks', 'keypoints_conf')
RULES = {'presence_threshold': .5, 'visibility_threshold': .5,
         'same_joint_distance_fraction_of_smaller_box_diagonal': .025,
         'purpose': 'Uncalibrated developer review flags, NEVER correctness approval'}


def extract_predictions(predictions):
    if len(predictions) != 2:
        raise ValueError('Exactly two input-target outputs required')
    xy = np.stack([p.pred_instances.keypoints[0] for p in predictions])
    if xy.shape != (2, 23, 2) or not np.isfinite(xy).all():
        raise ValueError('Invalid body23 coordinates')
    values = {}
    for field in FIELDS:
        # No score-to-visibility fallback: missing outputs invalidate this probe.
        arr = np.stack([np.asarray(getattr(p.pred_instances, field))[0] for p in predictions])
        if arr.shape != (2, 23) or not np.isfinite(arr).all() or (arr < 0).any() or (arr > 1).any():
            raise ValueError('Invalid probability/quality field: ' + field)
        values[field] = arr
    if not np.array_equal(values['keypoint_scores'], values['keypoints_oks']):
        raise ValueError('Expected PMPose keypoint_scores to equal predicted OKS')
    return xy, values


def review_flags(xy, presence, visibility, masks, boxes):
    height, width = masks.shape[1:]
    athletes = []
    diagonal = np.linalg.norm(boxes[:, 2:] - boxes[:, :2], axis=1).min()
    threshold = RULES['same_joint_distance_fraction_of_smaller_box_diagonal'] * diagonal
    for slot, target in enumerate(('A', 'B')):
        joints = {}
        for j, name in BODY.items():
            x, y = xy[slot, j]
            other_x, other_y = xy[1-slot, j]
            reasons = []
            inside = 0 <= x < width and 0 <= y < height
            other_inside = 0 <= other_x < width and 0 <= other_y < height
            if not inside:
                reasons.append('out_of_image')
            if presence[slot, j] < RULES['presence_threshold']:
                reasons.append('low_predicted_presence')
            if visibility[slot, j] < RULES['visibility_threshold']:
                reasons.append('low_predicted_visibility')
            if inside:
                ix, iy = int(x), int(y)
                own, other = bool(masks[slot, iy, ix]), bool(masks[1-slot, iy, ix])
                if other and not own:
                    reasons.append('other_region_only')
                elif own and other:
                    reasons.append('overlapping_regions')
                elif not own:
                    reasons.append('outside_both_regions')
            if inside and other_inside and np.linalg.norm(xy[0, j]-xy[1, j]) < threshold:
                reasons.append('two_targets_near_same_named_joint')
            joints[name] = {'review_reasons': reasons, 'owner_verified': False,
                            'measurement_eligible': False, 'raw_xy': [float(x), float(y)]}
        athletes.append({'target_athlete_id': target, 'athlete_id': None, 'joints': joints,
                         'identity_verified': False, 'absence_of_flags_is_not_approval': True})
    return athletes


def probability_table(values, flags, label):
    sheet = Image.new('RGB', (1200, 320), 'white')
    d = ImageDraw.Draw(sheet)
    d.text((8, 8), label + ' | MODEL estimates only; flags are uncalibrated, NOT annotations', fill='black')
    for slot, target in enumerate(('A', 'B')):
        x = slot*600+8
        d.text((x, 34), f'{target}    joint          presence  visibility  expected OKS', fill='black')
        for k, (j, name) in enumerate(BODY.items()):
            y = 61+k*39
            d.text((x, y), f'{name:14s}    {values["keypoints_probs"][slot,j]:.3f}      {values["keypoints_visible"][slot,j]:.3f}      {values["keypoints_oks"][slot,j]:.3f}', fill='black')
            reasons = flags[slot]['joints'][name]['review_reasons']
            short = {'out_of_image': 'off-image', 'low_predicted_presence': 'low-pres',
                     'low_predicted_visibility': 'low-vis', 'other_region_only': 'other-region',
                     'overlapping_regions': 'region-overlap', 'outside_both_regions': 'outside-regions',
                     'two_targets_near_same_named_joint': 'pair-collision'}
            d.text((x, y+16), ', '.join(short[r] for r in reasons) if reasons else 'No flag does NOT establish correctness', fill='#a22b22')
    return sheet


def load_pmpose(vendor, path):
    import torch
    from mmengine.config import Config
    from mmpose.apis import init_model
    cfg = Config.fromfile(vendor / 'mmpose/configs/ProbMaskPose/PMPose-s-1.0.0.py')
    meta = vendor / 'mmpose/configs/_base_/datasets/merged_COCO_AIC_MPII_mergable.py'
    for name in ('train_dataloader', 'val_dataloader', 'test_dataloader'):
        cfg[name].dataset.metainfo = {'from_file': str(meta.resolve())}
    cfg.model.test_cfg.output_heatmaps = True
    model = init_model(cfg, checkpoint=None, device='cpu')
    if digest(path) != MODEL_HASH:
        raise ValueError('Untrusted model: refuse checkpoint deserialization')
    weights = torch.load(path, map_location='cpu', weights_only=False)
    model.load_state_dict(weights['state_dict'], strict=True)
    if type(model.head).__name__ != 'MultiHead' or model.head.freeze_oks:
        raise ValueError('Not the probabilistic head expected')
    if model.dataset_meta['num_keypoints'] != 23:
        raise ValueError('Unexpected keypoint count')
    for j, name in BODY.items():
        if model.dataset_meta['keypoint_id2name'][j] != name:
            raise ValueError('Body joint mapping changed')
    torch.set_num_threads(4)
    return model


def run(args):
    roots = {'no_mask': args.baseline, 'developer_coarse': args.mask_baseline}
    checkpoints = {c: read(p / 'checkpoint.json') for c, p in roots.items()}
    cfg = read(args.baseline / 'boxes_snapshot.json')
    regions = read(args.mask_baseline / 'regions_snapshot.json')
    tasks = cfg['tasks']
    validate_regions(regions, tasks)
    if checkpoints['developer_coarse']['provenance']['baseline_checkpoint_sha256'] != digest(args.baseline / 'checkpoint.json'):
        raise ValueError('Baselines not paired')
    packages = {d.metadata['Name']: d.version for d in importlib.metadata.distributions()}
    for condition, root in roots.items():
        cp = checkpoints[condition]
        if cp['status'] != 'complete' or cp['provenance']['packages'] != packages:
            raise ValueError('Complete baseline and identical runtime required')
        _, missing = pending_frames(root, cp['provenance'])
        if missing or cp['provenance']['planned_frames'] != list(range(len(tasks))):
            raise ValueError('Incomplete baseline plan')
        verify_outputs(root, cp)
        for name, h in cp['provenance']['code_hashes'].items():
            if digest(root / name) != h or digest(Path(__file__).with_name(name)) != h:
                raise ValueError('Baseline dependency changed')
    if digest(args.baseline / 'boxes_snapshot.json') != checkpoints['no_mask']['provenance']['boxes_sha256']:
        raise ValueError('Boxes changed')
    if digest(args.mask_baseline / 'regions_snapshot.json') != checkpoints['developer_coarse']['provenance']['regions_sha256']:
        raise ValueError('Regions changed')
    if digest(args.model) != MODEL_HASH:
        raise ValueError('Model changed')
    git = lambda *p: subprocess.check_output(['git', '-C', str(args.vendor), *p], text=True).strip()
    if git('rev-parse', 'HEAD') != COMMIT or git('status', '--porcelain', '--untracked-files=no'):
        raise ValueError('Vendor changed')
    for vid, h in checkpoints['no_mask']['provenance']['receipts_sha256'].items():
        receipt_path = args.batch / vid / 'receipt.json'
        receipt = read(receipt_path)
        if digest(receipt_path) != h or digest(Path(receipt['source_path'])) != cfg['videos'][vid]['source_sha256']:
            raise ValueError('Source/receipt changed')
    samples = []
    for i, task in enumerate(tasks):
        receipt = read(args.batch / task['video_id'] / 'receipt.json')
        sample = next(s for s in receipt['samples'] if s['source_frame_index'] == task['frame'])
        path = args.batch / task['video_id'] / sample['file']
        if digest(path) != sample['sha256']:
            raise ValueError('Raw frame changed')
        for root in roots.values():
            row = read(root / f'frame_{i:05d}.json')
            if (row['video_id'], row['source_frame_index'], row['boxes_xyxy'], row['raw_image_sha256']) != (
                    task['video_id'], task['frame'], task['boxes'], sample['sha256']):
                raise ValueError('Input mismatch')
        samples.append((path, sample))
    names = ('pmpose_probe.py', 'cross_video_pose_probe.py', 'cross_video_mask_probe.py',
             'maskpose_probe.py', 'topdown_pose_probe.py', 'recovery_probe.py')
    code = {n: Path(__file__).with_name(n) for n in names}
    provenance = {'model_sha256': MODEL_HASH, 'model_url': MODEL_URL, 'vendor_commit': COMMIT,
                  'baseline_checkpoints': {c: digest(p / 'checkpoint.json') for c, p in roots.items()},
                  'planned_frames': list(range(len(tasks))), 'conditions': list(CONDITIONS),
                  'input_wh': [192, 256], 'mask_alpha': .25, 'flip_test': True, 'device': 'cpu',
                  'rules': RULES, 'packages': packages, 'split': 'development_only',
                  'code_hashes': {n: digest(p) for n, p in code.items()}}
    checkpoint, pending = pending_frames(args.output, provenance)
    verify_outputs(args.output, checkpoint)
    snapshots = {**code, 'boxes_snapshot.json': args.baseline / 'boxes_snapshot.json',
                 'regions_snapshot.json': args.mask_baseline / 'regions_snapshot.json'}
    for name, path in snapshots.items():
        target = args.output / name
        if target.exists():
            if digest(target) != digest(path):
                raise ValueError('Snapshot changed')
        elif checkpoint['completed']:
            raise ValueError('Missing snapshot')
        else:
            shutil.copyfile(path, target)
    if checkpoint['status'] == 'complete':
        if pending:
            raise ValueError('Premature complete')
        print('Complete PMPose outputs verified without inference.')
        return
    if pending:
        sys.path.insert(0, str(args.vendor.resolve()))
        from mmpose.apis import inference_topdown
        model = load_pmpose(args.vendor, args.model)
        pipeline = copy.deepcopy(model.cfg.test_dataloader.dataset.pipeline)
        captured = []
        hook = model.data_preprocessor.register_forward_hook(
            lambda module, inputs, output: captured.append(output['inputs'].detach().cpu().numpy().copy()))
        try:
            for i in pending[:args.max_samples]:
                task, (path, sample) = tasks[i], samples[i]
                bgr = cv2.imread(str(path))
                if bgr is None or bgr.shape[:2] != (sample['height'], sample['width']):
                    raise ValueError('Image decode mismatch')
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                boxes = validate_task(task, sample['width'], sample['height'])
                masks = polygon_masks(regions['frames'][i], sample['width'], sample['height'])
                variants, files = [], {}
                for condition in CONDITIONS:
                    model.cfg.test_dataloader.dataset.pipeline = [p for p in pipeline if condition != 'no_mask' or p['type'] != 'MaskBackground']
                    captured.clear()
                    start = time.perf_counter()
                    predictions = inference_topdown(model, bgr, bboxes=boxes, masks=None if condition == 'no_mask' else masks)
                    elapsed = time.perf_counter() - start
                    xy, values = extract_predictions(predictions)
                    maps = np.stack([p.pred_fields.heatmaps.detach().cpu().numpy() for p in predictions])
                    if maps.shape != (2, 23, 64, 48) or not np.isfinite(maps).all() or (maps < 0).any() or not np.allclose(maps.sum(axis=(2,3)), 1, atol=1e-4):
                        raise ValueError('Invalid normalized probability maps')
                    if len(captured) != 1 or captured[0].shape != (2, 3, 256, 192):
                        raise ValueError('Actual input missing')
                    actual = np.clip(captured[0].transpose(0,2,3,1)*np.array([58.395,57.12,57.375])+np.array([123.675,116.28,103.53]),0,255).round().astype(np.uint8)
                    for slot, target in enumerate(('A', 'B')):
                        with Image.open(roots[condition] / f'input_{i:05d}_{target}.png') as im:
                            if not np.array_equal(actual[slot], np.asarray(im.convert('RGB'))):
                                raise ValueError('Actual RGB input differs from corresponding MaskPose condition')
                        name = f'input_{i:05d}_{condition}_{target}.png'
                        Image.fromarray(actual[slot]).save(args.output / name)
                        files[name] = digest(args.output / name)
                    athletes = body_candidates(xy, values['keypoint_scores'], sample['width'], sample['height'])
                    flags = review_flags(xy, values['keypoints_probs'], values['keypoints_visible'], masks, boxes)
                    label = f"{task['video_id']} frame {task['frame']}"
                    sheet = overlay(rgb, boxes, xy, np.ones_like(values['keypoint_scores']), label)
                    d = ImageDraw.Draw(sheet)
                    d.rectangle((0,0,1200,23), fill='white')
                    d.text((8,8), f'PMPose-s | {condition} | {label} | ALL finite in-image candidates, NOT accepted poses', fill='black')
                    table = probability_table(values, flags, condition)
                    pair = Image.new('RGB', (1200,1480), 'white')
                    ref_name = f'frame_{i:05d}.jpg' if condition == 'no_mask' else f'pose_{i:05d}.jpg'
                    with Image.open(roots[condition] / ref_name) as im:
                        pair.paste(im,(0,0))
                    pair.paste(sheet,(0,580))
                    pair.paste(table,(0,1160))
                    for name, im in [(f'compare_{i:05d}_{condition}.jpg',pair), (f'pose_{i:05d}_{condition}.jpg',sheet), (f'uncertainty_{i:05d}_{condition}.jpg',table)]:
                        im.save(args.output / name, quality=95)
                        files[name] = digest(args.output / name)
                    name = f'probabilities_{i:05d}_{condition}.npz'
                    temp = args.output / (name+'.tmp.npz')
                    np.savez_compressed(temp, heatmaps=maps, xy=xy, **values)
                    os.replace(temp, args.output / name)
                    files[name] = digest(args.output / name)
                    variants.append({'condition': condition, 'xy': xy.tolist(),
                        'fields': {k: v.tolist() for k,v in values.items()}, 'athletes': athletes,
                        'review_flags': flags, 'actual_input_equals_maskpose_baseline': True,
                        'inference_seconds': elapsed, 'score_semantics': 'predicted_OKS_not_MaskPose_confidence',
                        'presence_semantics': 'model activation-window presence, not whole-image visibility',
                        'visibility_calibrated_on_BJJ': False, 'accuracy': None})
                row = {'video_id': task['video_id'], 'source_frame_index': task['frame'],
                       'pts_s': sample['pts_s'], 'not_ground_truth': True, 'variants': variants, 'files': files}
                path = args.output / f'frame_{i:05d}.json'
                atomic_json(path,row)
                checkpoint['completed'][str(i)] = digest(path)
                atomic_json(args.output / 'checkpoint.json',checkpoint)
                print(f'Saved PMPose {i}: both conditions; raw probability outputs retained',flush=True)
        finally:
            hook.remove()
    if len(checkpoint['completed']) == len(tasks):
        counts = {}
        for condition in CONDITIONS:
            count = {'joint_candidates':0, 'flagged_for_review':0, 'measurement_approved':0}
            for i in range(len(tasks)):
                v = next(v for v in read(args.output / f'frame_{i:05d}.json')['variants'] if v['condition']==condition)
                for a in v['review_flags']:
                    for point in a['joints'].values():
                        count['joint_candidates'] += 1
                        count['flagged_for_review'] += bool(point['review_reasons'])
            counts[condition] = count
        atomic_json(args.output / 'summary.json', {'frames':len(tasks),'new_pose_outputs':4*len(tasks),
            'model':'PMPose-s-1.0.0','conditions':list(CONDITIONS),'review_counts':counts,
            'accuracy':None,'automatic_tracking':False,'training_steps':0,'foot_landmarks':None,
            'model_probability_is_not_ground_truth':True,'full_BMPv2_executed':False})
        checkpoint['artifacts']={'summary.json':digest(args.output / 'summary.json')}
        checkpoint['status']='complete'
        atomic_json(args.output / 'checkpoint.json',checkpoint)
    print(f"{checkpoint['status']}: {len(checkpoint['completed'])}/{len(tasks)}",flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name,default in {'baseline':'data/derived/two_athlete/cross_video_pose_v1',
        'mask-baseline':'data/derived/two_athlete/cross_video_mask_v1','batch':'data/derived/video_batch_v1',
        'vendor':'data/derived/two_athlete/vendor/BBoxMaskPose','model':'data/derived/two_athlete/models/PMPose-s-1.0.0.pth',
        'output':'data/derived/two_athlete/pmpose_v1'}.items():
        parser.add_argument('--'+name,type=Path,default=Path(default))
    parser.add_argument('--max-samples',type=int,default=2)
    args=parser.parse_args()
    if args.max_samples<1:
        parser.error('max-samples must be positive')
    args.output.mkdir(parents=True,exist_ok=True)
    lock=args.output / '.running.lock'
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    try:
        os.write(fd,str(os.getpid()).encode('ascii'))
        os.close(fd)
        run(args)
    finally:
        lock.unlink()
