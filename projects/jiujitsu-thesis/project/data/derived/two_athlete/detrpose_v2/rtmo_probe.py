"""One-stage RTMO development probe: full frame versus shared pair ROI, no athlete IDs."""
import argparse
import importlib.metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageDraw

from recovery_probe import atomic_json, digest, pending_frames, read


ARCHIVE_HASH = '17b361174d759d974879f9fb46d564ae658d004bfa070e6f1c9ad275d3fd6b87'
VENDOR_COMMIT = '03a1693e59e4f7cd84582c0fb30459b3bf18ad42'
URL = 'https://download.openmmlab.com/mmpose/v1/projects/rtmo/onnx_sdk/rtmo-l_16xb16-600e_body7-640x640-b37118ce_20231211.zip'
SETTINGS = {'input_wh': [640, 640], 'score_threshold': .3, 'external_nms_iou': .65,
            'preview_joint_score': .3, 'pair_margin_px': 30, 'color': 'BGR',
            'identity_assignment': 'none', 'views': ['full', 'pair_roi']}
EDGES = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12),
         (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


def setup_model(root):
    folder = root / 'data/derived/two_athlete/models'
    archive = folder / 'rtmo_l_body7_640.zip'
    if digest(archive) != ARCHIVE_HASH:
        raise ValueError('Official model archive differs from reviewed download')
    output = folder / 'rtmo_l_body7_640'
    output.mkdir(exist_ok=True)
    names = {'deploy.json', 'detail.json', 'pipeline.json', 'end2end.onnx'}
    with zipfile.ZipFile(archive) as zipped:
        if set(zipped.namelist()) != names or len(zipped.infolist()) != len(names):
            raise ValueError('Unexpected archive members')
        for name in sorted(names):
            path = output / name
            data = zipped.read(name)
            if path.exists():
                if path.read_bytes() != data:
                    raise ValueError('Model extraction changed: ' + name)
            else:
                temporary = output / (name + '.part')
                with temporary.open('wb') as stream:
                    stream.write(data)
                os.replace(temporary, path)
    receipt = {'url': URL, 'archive_sha256': ARCHIVE_HASH,
               'files': {n: digest(output / n) for n in sorted(names)},
               'model': 'RTMO-L body7 640x640', 'trained_on_bjj_here': False}
    path = output / 'receipt.json'
    if path.exists() and read(path) != receipt:
        raise ValueError('Model receipt changed')
    if not path.exists():
        atomic_json(path, receipt)
    return output, receipt


def pair_roi(boxes, width, height):
    boxes = np.asarray(boxes, dtype=float)
    if boxes.shape != (2, 4) or not np.isfinite(boxes).all():
        raise ValueError('Two finite developer boxes required')
    for x1, y1, x2, y2 in boxes:
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError('Developer box outside image')
    margin = SETTINGS['pair_margin_px']
    return [max(0, int(np.floor(boxes[:, 0].min())) - margin),
            max(0, int(np.floor(boxes[:, 1].min())) - margin),
            min(width, int(np.ceil(boxes[:, 2].max())) + margin),
            min(height, int(np.ceil(boxes[:, 3].max())) + margin)]


def tasks(root):
    packet = root / 'data/derived/two_athlete/pose_reacquisition_v1/raw_review'
    manifest = read(packet / 'manifest.json')
    pilot = read(root / 'tools/two_athlete/topdown_boxes_v1.json')
    if pilot.get('not_ground_truth') is not True or pilot['source_sha256'] != manifest['source_sha256']:
        raise ValueError('Pilot provenance differs')
    result = []
    for frame in pilot['frames']:
        index = frame['source_frame_index']
        ref = next(r for r in manifest['images'] if r['source_frame_index'] == index)
        result.append({'video_id': 'hC6CdluNUy8', 'source_frame_index': index,
                       'pts_s': ref['decoded_pts_s'], 'source_sha256': manifest['source_sha256'],
                       'image': str(packet / f'frames/{index:05d}.png'), 'image_sha256': ref['sha256'],
                       'width': ref['width'], 'height': ref['height'],
                       'roi': pair_roi([a['box_xyxy'] for a in frame['athletes']], ref['width'], ref['height'])})
    cross = read(root / 'config/cross_video_boxes_v1.json')
    if cross.get('not_ground_truth') is not True:
        raise ValueError('Expected developer ROI source')
    for task in cross['tasks']:
        folder = root / 'data/derived/video_batch_v1' / task['video_id']
        receipt = read(folder / 'receipt.json')
        if receipt['source_sha256'] != cross['videos'][task['video_id']]['source_sha256']:
            raise ValueError('Cross-video source differs')
        ref = next(r for r in receipt['samples'] if r['source_frame_index'] == task['frame'])
        result.append({'video_id': task['video_id'], 'source_frame_index': task['frame'],
                       'pts_s': ref['pts_s'], 'source_sha256': receipt['source_sha256'],
                       'image': str(folder / ref['file']), 'image_sha256': ref['sha256'],
                       'width': ref['width'], 'height': ref['height'],
                       'roi': pair_roi(task['boxes'], ref['width'], ref['height'])})
    if len(result) != 9 or len({(r['video_id'], r['source_frame_index']) for r in result}) != 9:
        raise ValueError('Expected fixed nine development samples')
    for task in result:
        if digest(Path(task['image'])) != task['image_sha256']:
            raise ValueError('Original frame changed')
    return result


def decode(outputs, ratio, offset, nms):
    if not np.isfinite(ratio) or ratio <= 0:
        raise ValueError('Invalid resize ratio')
    if len(outputs) != 2:
        raise ValueError('Expected RTMO dets/keypoints outputs')
    dets, poses = (np.asarray(v) for v in outputs)
    if (dets.ndim != 3 or dets.shape[0] != 1 or dets.shape[2] != 5
            or poses.shape != (1, dets.shape[1], 17, 3)
            or not np.isfinite(dets).all() or not np.isfinite(poses).all()):
        raise ValueError('Invalid RTMO output shapes or nonfinite values')
    boxes = dets[0, :, :4].copy() / ratio
    boxes += np.asarray([offset[0], offset[1], offset[0], offset[1]])
    xy = poses[0, :, :, :2].copy() / ratio + np.asarray(offset)
    scores = poses[0, :, :, 2]
    if not len(boxes):
        return []
    _, keep = nms(boxes, dets[0, :, 4:5].copy(),
                  nms_thr=SETTINGS['external_nms_iou'], score_thr=SETTINGS['score_threshold'])
    if keep is None:
        return []
    return [{'candidate_id': int(k), 'athlete_id': None, 'identity_verified': False,
             'detection_score': float(dets[0, k, 4]), 'box_xyxy': boxes[k].tolist(),
             'raw_xy': xy[k].tolist(), 'raw_keypoint_scores': scores[k].tolist(),
             'joint_measurements': None} for k in keep]


def preview(image, task, variants):
    roi = task['roi']
    sheet = Image.new('RGB', (1800, 620), 'white')
    draw = ImageDraw.Draw(sheet)
    draw.text((10, 8), f"RTMO-L | {task['video_id']} frame {task['source_frame_index']} | UNVERIFIED, no A/B assignment", fill='black')
    panels = [('Original pair area', [])] + [(v['view'] + f" | retained={len(v['candidates'])} (whole input)", v['candidates']) for v in variants]
    for slot, (label, candidates) in enumerate(panels):
        canvas = image.copy()
        for person in candidates:
            points, scores = np.asarray(person['raw_xy']), np.asarray(person['raw_keypoint_scores'])
            valid = (scores >= SETTINGS['preview_joint_score']) & (points[:, 0] >= 0) & (points[:, 0] < image.shape[1]) & (points[:, 1] >= 0) & (points[:, 1] < image.shape[0])
            color = [(0, 220, 255), (255, 100, 0), (180, 0, 230), (0, 200, 80)][person['candidate_id'] % 4]
            for a, b in EDGES:
                if valid[a] and valid[b]:
                    cv2.line(canvas, tuple(np.rint(points[a]).astype(int)), tuple(np.rint(points[b]).astype(int)), color, 2)
            for j in np.flatnonzero(valid):
                pos = tuple(np.rint(points[j]).astype(int))
                cv2.circle(canvas, pos, 4, color, -1)
                if j >= 11:
                    cv2.putText(canvas, str(j), pos, cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1)
            if valid.any():
                pos = tuple(np.rint(points[np.flatnonzero(valid)[0]]).astype(int))
                cv2.putText(canvas, 'D' + str(person['candidate_id']), pos, cv2.FONT_HERSHEY_SIMPLEX, .7, color, 2)
        crop = canvas[roi[1]:roi[3], roi[0]:roi[2]]
        tile = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        tile.thumbnail((590, 520))
        sheet.paste(tile, (slot * 600 + (600 - tile.width) // 2, 66 + (520 - tile.height) // 2))
        draw.text((slot * 600 + 10, 35), label, fill='black')
    draw.text((10, 597), 'Display crop is shared; full input still includes audience. D labels are per-image detections, NOT persistent athlete IDs.', fill='black')
    return sheet


def verify_outputs(directory, checkpoint):
    for name, expected in checkpoint['provenance']['code_hashes'].items():
        path = directory / name
        if not path.exists() or digest(path) != expected:
            raise ValueError('Missing or changed code snapshot: ' + name)
    for index in checkpoint['completed']:
        row = read(directory / f'frame_{int(index):05d}.json')
        for name, expected in row['files'].items():
            if Path(name).name != name or digest(directory / name) != expected:
                raise ValueError('Generated artifact changed')
    for name, expected in checkpoint.get('artifacts', {}).items():
        if digest(directory / name) != expected:
            raise ValueError('Summary changed')


def run(args):
    root = args.root.resolve()
    model_dir, receipt = setup_model(root)
    if args.setup_only:
        print(receipt)
        return
    vendor = root / 'data/derived/two_athlete/vendor/rtmlib'
    git = lambda *parts: subprocess.check_output(['git', '-C', str(vendor), *parts], text=True).strip()
    if git('rev-parse', 'HEAD') != VENDOR_COMMIT or git('status', '--porcelain', '--untracked-files=no'):
        raise ValueError('Pinned rtmlib vendor changed')
    plan = tasks(root)
    code = {name: Path(__file__).with_name(name) for name in ('rtmo_probe.py', 'recovery_probe.py')}
    provenance = {'planned_frames': list(range(len(plan))), 'tasks': plan, 'settings': SETTINGS,
                  'model_receipt': receipt, 'vendor_commit': VENDOR_COMMIT,
                  'code_hashes': {name: digest(path) for name, path in code.items()},
                  'packages': {n: importlib.metadata.version(n) for n in ('numpy', 'opencv-python', 'onnxruntime', 'Pillow')}}
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint, pending = pending_frames(args.output, provenance)
    for name, path in code.items():
        target = args.output / name
        if not target.exists() and not checkpoint['completed']:
            shutil.copyfile(path, target)
    verify_outputs(args.output, checkpoint)
    if checkpoint['status'] == 'complete':
        print('Complete RTMO probe verified without inference.')
        return
    sys.path.insert(0, str(vendor))
    from rtmlib import RTMO
    from rtmlib.tools.object_detection.post_processings import multiclass_nms
    model = RTMO(str(model_dir / 'end2end.onnx'), model_input_size=(640, 640), backend='onnxruntime', device='cpu')
    if model.session.get_inputs()[0].shape[1:] != [3, 640, 640]:
        raise ValueError('Unexpected ONNX model input')
    for index in pending[:args.max_samples]:
        task = plan[index]
        im = cv2.imread(task['image'])
        if im is None or im.shape != (task['height'], task['width'], 3):
            raise ValueError('Image decode mismatch')
        variants, files = [], {}
        arrays = {}
        for view in SETTINGS['views']:
            roi = [0, 0, task['width'], task['height']] if view == 'full' else task['roi']
            crop = im[roi[1]:roi[3], roi[0]:roi[2]].copy()
            actual, ratio = model.preprocess(crop)
            start = time.perf_counter()
            outputs = model.inference(actual)
            elapsed = time.perf_counter() - start
            candidates = decode(outputs, ratio, roi[:2], multiclass_nms)
            arrays[view + '_dets'], arrays[view + '_poses'] = outputs
            path = args.output / f'input_{index:05d}_{view}.png'
            if not cv2.imwrite(str(path), actual):
                raise OSError('Cannot save actual model input')
            files[path.name] = digest(path)
            variants.append({'view': view, 'crop_xyxy': roi, 'resize_ratio': ratio,
                             'inference_seconds': elapsed, 'candidates': candidates})
        array_path = args.output / f'frame_{index:05d}.npz'
        temp = array_path.with_suffix('.tmp.npz')
        np.savez_compressed(temp, **arrays)
        os.replace(temp, array_path)
        files[array_path.name] = digest(array_path)
        preview_path = args.output / f'frame_{index:05d}.jpg'
        preview(im, task, variants).save(preview_path, quality=95)
        files[preview_path.name] = digest(preview_path)
        path = args.output / f'frame_{index:05d}.json'
        atomic_json(path, {'task': task, 'variants': variants, 'files': files, 'preview_sha256': files[preview_path.name],
                           'accuracy': None, 'verified_athlete_ids': 0, 'bjj_optimizer_steps': 0})
        checkpoint['completed'][str(index)] = digest(path)
        atomic_json(args.output / 'checkpoint.json', checkpoint)
        print(f"Saved {index}: {task['video_id']}:{task['source_frame_index']} detections(full/pair)={[len(v['candidates']) for v in variants]}", flush=True)
    if len(checkpoint['completed']) == len(plan):
        summary = {'status': 'complete', 'frames': len(plan), 'image_inferences': len(plan) * 2,
                   'accuracy': None, 'verified_athlete_ids': 0, 'bjj_optimizer_steps': 0,
                   'samples': [{'task': read(args.output / f'frame_{i:05d}.json')['task'],
                                'counts': {v['view']: len(v['candidates']) for v in read(args.output / f'frame_{i:05d}.json')['variants']}} for i in range(len(plan))]}
        atomic_json(args.output / 'summary.json', summary)
        checkpoint.update(status='complete', artifacts={'summary.json': digest(args.output / 'summary.json')})
        atomic_json(args.output / 'checkpoint.json', checkpoint)
    print(f"Checkpoint {len(checkpoint['completed'])}/{len(plan)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--output', type=Path, default=Path('data/derived/two_athlete/rtmo_v1'))
    parser.add_argument('--max-samples', type=int, default=3)
    parser.add_argument('--setup-only', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.max_samples <= 9:
        parser.error('--max-samples must be 1..9')
    args.output.mkdir(parents=True, exist_ok=True)
    lock = args.output / '.running.lock'
    with lock.open('x', encoding='ascii') as stream:
        stream.write(str(os.getpid()))
    try:
        run(args)
    finally:
        lock.unlink()


if __name__ == '__main__':
    main()
