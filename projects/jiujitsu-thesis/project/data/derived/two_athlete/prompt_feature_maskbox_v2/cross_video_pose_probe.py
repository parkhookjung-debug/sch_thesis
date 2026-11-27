"""Fixed MaskPose no-mask control across videos; developer boxes, no tracking."""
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

from recovery_probe import atomic_json, digest, pending_frames, read
from maskpose_probe import BODY, COMMIT, EDGES, MODEL_HASH, body_candidates, load_model


def validate_task(task, width, height):
    if task['targets'] != ['A', 'B']:
        raise ValueError('Expected ordered A/B input targets')
    boxes = np.asarray(task['boxes'])
    if boxes.shape != (2, 4) or not np.isfinite(boxes).all():
        raise ValueError('Expected two finite boxes')
    for x1, y1, x2, y2 in boxes:
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError('Invalid box bounds')
    return boxes.astype(np.float32)


def overlay(rgb, boxes, xy, scores, label):
    # One common pair crop preserves scale and context between the A/B panels.
    height, width = rgb.shape[:2]
    x1 = max(0, int(min(boxes[:, 0])) - 30)
    y1 = max(0, int(min(boxes[:, 1])) - 30)
    x2 = min(width, int(max(boxes[:, 2])) + 30)
    y2 = min(height, int(max(boxes[:, 3])) + 30)
    sheet = Image.new('RGB', (1200, 580), 'white')
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 8), label + ' | no_mask | developer boxes | NOT GROUND TRUTH', fill='black')
    draw.text((8, 26), '11/12 hip; 13/14 knee; 15/16 ankle. Cyan=left; red=right. A/B are INPUT targets only.', fill='black')
    for slot, target in enumerate(('A', 'B')):
        canvas = rgb.copy()
        valid = ((scores[slot] > 0) & (xy[slot, :, 0] >= 0) & (xy[slot, :, 0] < width)
                 & (xy[slot, :, 1] >= 0) & (xy[slot, :, 1] < height))
        for a, b in EDGES:
            if valid[a] and valid[b]:
                cv2.line(canvas, tuple(np.rint(xy[slot, a]).astype(int)),
                         tuple(np.rint(xy[slot, b]).astype(int)), (230, 230, 230), 2)
        for j in range(5, 17):
            if valid[j]:
                pos = tuple(np.rint(xy[slot, j]).astype(int))
                cv2.circle(canvas, pos, 5, (0, 200, 240) if j % 2 else (250, 40, 40), -1)
                cv2.putText(canvas, str(j), pos, cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
        box = np.rint(boxes[slot]).astype(int)
        cv2.rectangle(canvas, tuple(box[:2]), tuple(box[2:]), (240, 200, 0), 2)
        tile = Image.fromarray(canvas[y1:y2, x1:x2])
        tile.thumbnail((590, 490))
        sheet.paste(tile, (slot * 600 + (600-tile.width)//2, 80 + (490-tile.height)//2))
        draw.text((slot*600+8, 57), f'INPUT {target} | output ownership / visibility UNVERIFIED', fill='black')
    return sheet


def verify_outputs(directory, checkpoint):
    for index in checkpoint['completed']:
        row = read(directory / f'frame_{int(index):05d}.json')
        for name, expected in row['files'].items():
            if digest(directory / name) != expected:
                raise ValueError('Output changed: ' + name)
    for name, expected in checkpoint.get('artifacts', {}).items():
        if digest(directory / name) != expected:
            raise ValueError('Artifact changed: ' + name)


def run(args):
    cfg = read(args.boxes)
    if cfg.get('not_ground_truth') is not True or cfg['condition'] != 'no_mask':
        raise ValueError('Only developer no-mask control supported')
    tasks = cfg['tasks']
    if not tasks or len({(t['video_id'], t['frame']) for t in tasks}) != len(tasks):
        raise ValueError('Empty or duplicate plan')
    images, receipts = [], {}
    for task in tasks:
        vid = task['video_id']
        folder = args.batch / vid
        if vid not in receipts:
            receipt = read(folder / 'receipt.json')
            if receipt['source_sha256'] != cfg['videos'][vid]['source_sha256'] or digest(Path(receipt['source_path'])) != receipt['source_sha256']:
                raise ValueError('Source changed')
            receipts[vid] = receipt
        receipt = receipts[vid]
        sample = next(s for s in receipt['samples'] if s['source_frame_index'] == task['frame'])
        path = folder / sample['file']
        if digest(path) != sample['sha256']:
            raise ValueError('Raw frame changed')
        validate_task(task, sample['width'], sample['height'])
        images.append((path, sample))
    if digest(args.model) != MODEL_HASH:
        raise ValueError('Untrusted model checkpoint')
    git = lambda *p: subprocess.check_output(['git', '-C', str(args.vendor), *p], text=True).strip()
    if git('rev-parse', 'HEAD') != COMMIT or git('status', '--porcelain', '--untracked-files=no'):
        raise ValueError('Vendor changed')
    code = {n: Path(__file__).with_name(n) for n in
            ('cross_video_pose_probe.py', 'maskpose_probe.py', 'topdown_pose_probe.py', 'recovery_probe.py')}
    provenance = {'planned_frames': list(range(len(tasks))), 'boxes_sha256': digest(args.boxes),
                  'receipts_sha256': {v: digest(args.batch / v / 'receipt.json') for v in receipts},
                  'model_sha256': MODEL_HASH, 'vendor_commit': COMMIT, 'condition': 'no_mask',
                  'input_wh': [192, 256], 'flip_test': True, 'bbox_padding': 1.25,
                  'device': 'cpu', 'torch_threads': 4, 'split': 'development_only',
                  'code_hashes': {n: digest(p) for n, p in code.items()},
                  'packages': {d.metadata['Name']: d.version for d in importlib.metadata.distributions()}}
    checkpoint, pending = pending_frames(args.output, provenance)
    verify_outputs(args.output, checkpoint)
    snapshots = {**code, 'boxes_snapshot.json': args.boxes}
    for name, path in snapshots.items():
        target = args.output / name
        if target.exists():
            if digest(target) != digest(path):
                raise ValueError('Snapshot changed: ' + name)
        elif checkpoint['completed']:
            raise ValueError('Missing snapshot: ' + name)
        else:
            shutil.copyfile(path, target)
    if checkpoint['status'] == 'complete':
        if pending:
            raise ValueError('Premature complete status')
        print('Complete outputs verified; no model loaded or inference repeated.')
        return
    if pending:
        sys.path.insert(0, str(args.vendor.resolve()))
        from mmpose.apis import inference_topdown
        model = load_model(args.vendor, args.model)
        model.cfg.test_dataloader.dataset.pipeline = [p for p in model.cfg.test_dataloader.dataset.pipeline if p['type'] != 'MaskBackground']
        captured = []
        hook = model.data_preprocessor.register_forward_hook(
            lambda module, inputs, output: captured.append(output['inputs'].detach().cpu().numpy().copy()))
        try:
            for index in pending[:args.max_samples]:
                task, (path, sample) = tasks[index], images[index]
                bgr = cv2.imread(str(path))
                if bgr is None or bgr.shape[:2] != (sample['height'], sample['width']):
                    raise ValueError('Decode mismatch')
                boxes = validate_task(task, sample['width'], sample['height'])
                captured.clear()
                start = time.perf_counter()
                predictions = inference_topdown(model, bgr, bboxes=boxes, masks=None)
                elapsed = time.perf_counter() - start
                xy = np.stack([p.pred_instances.keypoints[0] for p in predictions])
                scores = np.stack([p.pred_instances.keypoint_scores[0] for p in predictions])
                athletes = body_candidates(xy, scores, sample['width'], sample['height'])
                if len(captured) != 1 or captured[0].shape != (2, 3, 256, 192):
                    raise ValueError('Actual input capture failed')
                actual = np.clip(captured[0].transpose(0, 2, 3, 1) * np.array([58.395, 57.12, 57.375]) + np.array([123.675, 116.28, 103.53]), 0, 255).round().astype(np.uint8)
                files = {}
                for slot, target in enumerate(('A', 'B')):
                    name = f'input_{index:05d}_{target}.png'
                    Image.fromarray(actual[slot]).save(args.output / name)
                    files[name] = digest(args.output / name)
                preview = args.output / f'frame_{index:05d}.jpg'
                overlay(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), boxes, xy, scores,
                        f"{task['video_id']} frame {task['frame']}").save(preview, quality=95)
                files[preview.name] = digest(preview)
                row = {'task_index': index, 'video_id': task['video_id'], 'source_frame_index': task['frame'],
                       'pts_s': sample['pts_s'], 'raw_image_sha256': sample['sha256'],
                       'boxes_xyxy': boxes.tolist(), 'xy': xy.tolist(), 'scores': scores.tolist(),
                       'athletes': athletes, 'inference_seconds': elapsed, 'not_ground_truth': True,
                       'automatic_tracking': False, 'accuracy': None, 'files': files,
                       'preview_sha256': files[preview.name]}
                path = args.output / f'frame_{index:05d}.json'
                atomic_json(path, row)
                checkpoint['completed'][str(index)] = digest(path)
                atomic_json(args.output / 'checkpoint.json', checkpoint)
                print(f"Saved task {index}: {task['video_id']} frame {task['frame']}", flush=True)
        finally:
            hook.remove()
    if len(checkpoint['completed']) == len(tasks):
        summary = {'frames': len(tasks), 'pose_outputs': 2*len(tasks), 'videos': list(receipts),
                   'condition': 'no_mask', 'box_assisted': True, 'automatic_tracking': False,
                   'identity_verified': False, 'accuracy': None, 'injury_risk': None,
                   'foot_landmarks_available': False, 'training_steps': 0, 'split': 'development_only'}
        atomic_json(args.output / 'summary.json', summary)
        checkpoint['artifacts'] = {'summary.json': digest(args.output / 'summary.json')}
        checkpoint['status'] = 'complete'
        atomic_json(args.output / 'checkpoint.json', checkpoint)
    print(f"Status {checkpoint['status']}: {len(checkpoint['completed'])}/{len(tasks)} frames", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=Path, default=Path('data/derived/video_batch_v1'))
    parser.add_argument('--boxes', type=Path, default=Path('config/cross_video_boxes_v1.json'))
    parser.add_argument('--vendor', type=Path, default=Path('data/derived/two_athlete/vendor/BBoxMaskPose'))
    parser.add_argument('--model', type=Path, default=Path('data/derived/two_athlete/models/MaskPose-s-1.1.0.pth'))
    parser.add_argument('--output', type=Path, default=Path('data/derived/two_athlete/cross_video_pose_v1'))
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
