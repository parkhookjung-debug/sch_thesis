"""Paired coarse-mask diagnostic using the frozen cross-video no-mask baseline."""
import argparse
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
from maskpose_probe import BODY, COMMIT, MODEL_HASH, body_candidates, load_model, polygon_masks
from recovery_probe import atomic_json, digest, pending_frames, read


def validate_regions(config, tasks):
    if config.get('not_ground_truth') is not True or config.get('condition') != 'developer_coarse':
        raise ValueError('Only unverified developer regions supported')
    keys = [(t['video_id'], t['frame']) for t in tasks]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError('Empty or duplicate baseline plan')
    if [(r['video_id'], r['frame']) for r in config['frames']] != keys:
        raise ValueError('Region order must exactly match baseline')


def displacement(reference, predicted):
    reference, predicted = np.asarray(reference), np.asarray(predicted)
    if reference.shape != (2, 23, 2) or predicted.shape != reference.shape:
        raise ValueError('Expected two body-23 outputs')
    if not np.isfinite(reference).all() or not np.isfinite(predicted).all():
        raise ValueError('Nonfinite coordinates')
    delta = np.linalg.norm(predicted[:, list(BODY)] - reference[:, list(BODY)], axis=2)
    return {'per_target_joint_px': delta.tolist(), 'median_px': float(np.median(delta)),
            'max_px': float(delta.max()), 'is_ground_truth_error': False,
            'meaning': 'Input-conditioning sensitivity, NOT accuracy or motion'}


def masked_overlay(rgb, boxes, xy, scores, label):
    sheet = overlay(rgb, boxes, xy, scores, label)
    # Reuse the frozen baseline renderer without changing its source/snapshot hash.
    draw = ImageDraw.Draw(sheet)
    draw.rectangle((0, 0, sheet.width, 23), fill='white')
    draw.text((8, 8), label + ' | developer_coarse alpha=.25 | NOT GROUND TRUTH', fill='black')
    return sheet


def region_audit(rgb, masks, actual, baseline_inputs):
    sheet = Image.new('RGB', (1200, 520), 'white')
    draw = ImageDraw.Draw(sheet)
    for slot, target in enumerate(('A', 'B')):
        x = slot * 600
        draw.text((x+8, 8), f'{target}: coarse region (green); actual inputs: no_mask / masked', fill='black')
        draw.text((x+8, 28), 'Unverified region; alpha=.25 leaves 75% background brightness', fill='black')
        tint = rgb.copy()
        keep = masks[slot].astype(bool)
        tint[keep] = (.65*tint[keep] + .35*np.array([0, 220, 130])).astype(np.uint8)
        tile = Image.fromarray(tint)
        tile.thumbnail((192, 450))
        sheet.paste(tile, (x+5, 60))
        sheet.paste(Image.fromarray(baseline_inputs[slot]), (x+205, 60))
        sheet.paste(Image.fromarray(actual[slot]), (x+405, 60))
    return sheet


def run(args):
    base = read(args.baseline / 'checkpoint.json')
    bp = base['provenance']
    cfg = read(args.baseline / 'boxes_snapshot.json')
    tasks = cfg['tasks']
    if base['status'] != 'complete' or bp['condition'] != 'no_mask' or bp['planned_frames'] != list(range(len(tasks))):
        raise ValueError('Completed no-mask baseline required')
    _, missing = pending_frames(args.baseline, bp)
    if missing:
        raise ValueError('Incomplete baseline')
    verify_outputs(args.baseline, base)
    if digest(args.baseline / 'boxes_snapshot.json') != bp['boxes_sha256']:
        raise ValueError('Baseline boxes changed')
    regions = read(args.regions)
    validate_regions(regions, tasks)
    packages = {d.metadata['Name']: d.version for d in importlib.metadata.distributions()}
    expected = {'model_sha256': MODEL_HASH, 'vendor_commit': COMMIT, 'input_wh': [192, 256],
                'bbox_padding': 1.25, 'flip_test': True, 'device': 'cpu', 'torch_threads': 4,
                'packages': packages}
    if any(bp[k] != v for k, v in expected.items()):
        raise ValueError('Model/runtime differs from baseline')
    if digest(args.model) != MODEL_HASH:
        raise ValueError('Untrusted checkpoint')
    git = lambda *p: subprocess.check_output(['git', '-C', str(args.vendor), *p], text=True).strip()
    if git('rev-parse', 'HEAD') != COMMIT or git('status', '--porcelain', '--untracked-files=no'):
        raise ValueError('Vendor changed')
    code = {n: Path(__file__).with_name(n) for n in ('cross_video_mask_probe.py',
            'cross_video_pose_probe.py', 'maskpose_probe.py', 'topdown_pose_probe.py', 'recovery_probe.py')}
    for name, expected_hash in bp['code_hashes'].items():
        if digest(code[name]) != expected_hash or digest(args.baseline / name) != expected_hash:
            raise ValueError('Baseline dependency changed')
    samples, baseline_rows = [], []
    for vid, expected_hash in bp['receipts_sha256'].items():
        receipt_path = args.batch / vid / 'receipt.json'
        if digest(receipt_path) != expected_hash:
            raise ValueError('Receipt changed')
        receipt = read(receipt_path)
        if digest(Path(receipt['source_path'])) != cfg['videos'][vid]['source_sha256']:
            raise ValueError('Source changed')
    for i, task in enumerate(tasks):
        receipt = read(args.batch / task['video_id'] / 'receipt.json')
        sample = next(s for s in receipt['samples'] if s['source_frame_index'] == task['frame'])
        path = args.batch / task['video_id'] / sample['file']
        row = read(args.baseline / f'frame_{i:05d}.json')
        if (row['video_id'], row['source_frame_index'], row['boxes_xyxy'], row['raw_image_sha256']) != (
                task['video_id'], task['frame'], task['boxes'], digest(path)) or digest(path) != sample['sha256']:
            raise ValueError('Paired input mismatch')
        validate_task(task, sample['width'], sample['height'])
        polygon_masks(regions['frames'][i], sample['width'], sample['height'])
        samples.append((path, sample))
        baseline_rows.append(row)
    provenance = {**expected, 'planned_frames': list(range(len(tasks))),
                  'baseline_checkpoint_sha256': digest(args.baseline / 'checkpoint.json'),
                  'regions_sha256': digest(args.regions), 'condition': 'developer_coarse', 'alpha': .25,
                  'not_ground_truth': True, 'split': 'development_only',
                  'code_hashes': {n: digest(p) for n, p in code.items()}}
    checkpoint, pending = pending_frames(args.output, provenance)
    verify_outputs(args.output, checkpoint)
    for name, path in {**code, 'regions_snapshot.json': args.regions,
                       'boxes_snapshot.json': args.baseline / 'boxes_snapshot.json'}.items():
        target = args.output / name
        if target.exists():
            if digest(target) != digest(path):
                raise ValueError('Snapshot changed')
        elif checkpoint['completed']:
            raise ValueError('Snapshot missing')
        else:
            shutil.copyfile(path, target)
    if checkpoint['status'] == 'complete':
        if pending:
            raise ValueError('Premature completion')
        print('Complete paired outputs verified; no inference repeated.')
        return
    if pending:
        sys.path.insert(0, str(args.vendor.resolve()))
        from mmpose.apis import inference_topdown
        model = load_model(args.vendor, args.model)
        mask_steps = [p for p in model.cfg.test_dataloader.dataset.pipeline if p['type'] == 'MaskBackground']
        if len(mask_steps) != 1 or mask_steps[0]['alpha'] != .25 or mask_steps[0]['continue_on_failure']:
            raise ValueError('Unexpected mask pipeline')
        captured = []
        hook = model.data_preprocessor.register_forward_hook(
            lambda module, inputs, output: captured.append(output['inputs'].detach().cpu().numpy().copy()))
        try:
            for i in pending[:args.max_samples]:
                task, (path, sample), reference = tasks[i], samples[i], baseline_rows[i]
                bgr = cv2.imread(str(path))
                if bgr is None or bgr.shape[:2] != (sample['height'], sample['width']):
                    raise ValueError('Image decode mismatch')
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                boxes = validate_task(task, sample['width'], sample['height'])
                masks = polygon_masks(regions['frames'][i], sample['width'], sample['height'])
                captured.clear()
                start = time.perf_counter()
                predictions = inference_topdown(model, bgr, bboxes=boxes, masks=masks)
                elapsed = time.perf_counter() - start
                xy = np.stack([p.pred_instances.keypoints[0] for p in predictions])
                scores = np.stack([p.pred_instances.keypoint_scores[0] for p in predictions])
                athletes = body_candidates(xy, scores, sample['width'], sample['height'])
                if len(captured) != 1 or captured[0].shape != (2, 3, 256, 192):
                    raise ValueError('Input capture failed')
                actual = np.clip(captured[0].transpose(0, 2, 3, 1)*np.array([58.395, 57.12, 57.375]) + np.array([123.675, 116.28, 103.53]), 0, 255).round().astype(np.uint8)
                files, old_inputs, changes = {}, [], []
                for slot, target in enumerate(('A', 'B')):
                    with Image.open(args.baseline / f'input_{i:05d}_{target}.png') as im:
                        old_inputs.append(np.asarray(im.convert('RGB')))
                    changes.append(float(np.abs(old_inputs[-1].astype(float)-actual[slot]).mean()))
                    if changes[-1] <= 0:
                        raise ValueError('Mask did not change captured input')
                    for prefix, pixels in [('input', actual[slot]), ('mask', masks[slot]*255)]:
                        name = f'{prefix}_{i:05d}_{target}.png'
                        Image.fromarray(pixels).save(args.output / name)
                        files[name] = digest(args.output / name)
                label = f"{task['video_id']} frame {task['frame']}"
                masked = masked_overlay(rgb, boxes, xy, scores, label)
                paired = Image.new('RGB', (1200, 1160), 'white')
                with Image.open(args.baseline / f'frame_{i:05d}.jpg') as im:
                    paired.paste(im, (0, 0))
                paired.paste(masked, (0, 580))
                for name, im in [(f'frame_{i:05d}.jpg', paired), (f'pose_{i:05d}.jpg', masked),
                                 (f'audit_{i:05d}.jpg', region_audit(rgb, masks, actual, old_inputs))]:
                    im.save(args.output / name, quality=95)
                    files[name] = digest(args.output / name)
                row = {'task_index': i, 'video_id': task['video_id'], 'source_frame_index': task['frame'],
                       'pts_s': sample['pts_s'], 'raw_image_sha256': sample['sha256'], 'boxes_xyxy': boxes.tolist(),
                       'xy': xy.tolist(), 'scores': scores.tolist(), 'athletes': athletes,
                       'inference_seconds': elapsed, 'not_ground_truth': True, 'accuracy': None,
                       'automatic_tracking': False, 'mask_area_px': [int(m.sum()) for m in masks],
                       'mask_overlap_px': int((masks[0] & masks[1]).sum()),
                       'actual_input_mean_abs_change_0_255': changes,
                       'conditioning_displacement': displacement(reference['xy'], xy), 'files': files,
                       'preview_sha256': files[f'frame_{i:05d}.jpg']}
                path = args.output / f'frame_{i:05d}.json'
                atomic_json(path, row)
                checkpoint['completed'][str(i)] = digest(path)
                atomic_json(args.output / 'checkpoint.json', checkpoint)
                print(f"Saved {i}: {label}; measurements remain blocked", flush=True)
        finally:
            hook.remove()
    if len(checkpoint['completed']) == len(tasks):
        rows = [read(args.output / f'frame_{i:05d}.json') for i in range(len(tasks))]
        values = np.array([r['conditioning_displacement']['per_target_joint_px'] for r in rows])
        atomic_json(args.output / 'summary.json', {'frames': len(tasks), 'new_pose_outputs': 2*len(tasks),
            'condition': 'developer_coarse', 'alpha': .25, 'mask_automatic': False, 'automatic_tracking': False,
            'accuracy': None, 'injury_risk': None, 'training_steps': 0, 'measurement_eligible': False,
            'split': 'development_only', 'median_conditioning_displacement_px': float(np.median(values)),
            'max_conditioning_displacement_px': float(values.max()), 'displacement_is_accuracy': False})
        checkpoint['artifacts'] = {'summary.json': digest(args.output / 'summary.json')}
        checkpoint['status'] = 'complete'
        atomic_json(args.output / 'checkpoint.json', checkpoint)
    print(f"{checkpoint['status']}: {len(checkpoint['completed'])}/{len(tasks)}", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in {
        'baseline': 'data/derived/two_athlete/cross_video_pose_v1',
        'batch': 'data/derived/video_batch_v1', 'regions': 'config/cross_video_regions_v1.json',
        'vendor': 'data/derived/two_athlete/vendor/BBoxMaskPose',
        'model': 'data/derived/two_athlete/models/MaskPose-s-1.1.0.pth',
        'output': 'data/derived/two_athlete/cross_video_mask_v1'}.items():
        parser.add_argument('--'+name, type=Path, default=Path(default))
    parser.add_argument('--max-samples', type=int, default=3)
    args = parser.parse_args()
    if args.max_samples < 1:
        parser.error('max-samples must be positive')
    args.output.mkdir(parents=True, exist_ok=True)
    lock = args.output / '.running.lock'
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        os.write(fd, str(os.getpid()).encode('ascii'))
        os.close(fd)
        run(args)
    finally:
        lock.unlink()
