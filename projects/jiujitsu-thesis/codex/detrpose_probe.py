"""Pinned DETRPose-L development inference, without persistent athlete IDs."""
import argparse
from copy import deepcopy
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
from rtmo_probe import tasks, EDGES, verify_outputs


COMMIT = 'da12e0cd29864b1d3a289c562c34d423371a4157'
WEIGHT_HASH = 'b5c2acd3dde633114ae6fbc9b2e7ef16e01735d0d34928c55e87cefc0566432c'
HF_REVISION = '650309c6ecd23c495be4461ce2d2cebfae27220a'
SETTINGS = {'model': 'detrpose_hgnetv2_l', 'input_hw': [640, 640],
            'pose_score_threshold': .5, 'comparison': 'strictly_greater',
            'views': ['full', 'pair_roi'], 'device': 'cuda', 'dtype': 'float32',
            'resize': 'torchvision_PIL_bilinear_stretch', 'normalization': 'RGB/255',
            'nms': None, 'temporal_context': False, 'joint_scores': None,
            'class_filter': None, 'num_classes_in_official_config': 2}


def decode(scores, labels, keypoints, offset):
    scores, labels, keypoints = map(np.asarray, (scores, labels, keypoints))
    offset = np.asarray(offset, dtype=float)
    if (scores.ndim != 1 or labels.shape != scores.shape
            or keypoints.shape != (len(scores), 17, 2) or offset.shape != (2,)
            or not all(np.isfinite(v).all() for v in (scores, labels, keypoints, offset))
            or np.any((scores < 0) | (scores > 1)) or not np.isin(labels, [0, 1]).all()):
        raise ValueError('Invalid COCO17 two-logit postprocessor output')
    return [{'candidate_id': int(i), 'athlete_id': None, 'identity_verified': False,
             'detection_score': float(scores[i]),
             'class_label': int(labels[i]),
             'raw_xy': (keypoints[i].copy() + offset).tolist(),
             'raw_keypoint_scores': None, 'joint_measurements': None}
            for i in np.flatnonzero(scores > SETTINGS['pose_score_threshold'])]


def preview(im, task, variants):
    sheet = Image.new('RGB', (1800, 620), 'white')
    draw = ImageDraw.Draw(sheet)
    draw.text((10, 8), f"DETRPose-L | {task['video_id']}:{task['source_frame_index']} | UNVERIFIED, no A/B IDs", fill='black')
    panels = [('Original pair area', [])] + [(v['view'] + f" | retained={len(v['candidates'])} (whole input)", v['candidates']) for v in variants]
    for slot, (label, candidates) in enumerate(panels):
        canvas = im.copy()
        for person in candidates:
            xy = np.asarray(person['raw_xy'])
            inside = (xy[:, 0] >= 0) & (xy[:, 0] < im.shape[1]) & (xy[:, 1] >= 0) & (xy[:, 1] < im.shape[0])
            color = [(0, 220, 255), (255, 100, 0), (180, 0, 230), (0, 200, 80)][person['candidate_id'] % 4]
            for a, b in EDGES:
                if inside[a] and inside[b]:
                    cv2.line(canvas, tuple(np.rint(xy[a]).astype(int)), tuple(np.rint(xy[b]).astype(int)), color, 2)
            for j in np.flatnonzero(inside):
                pos = tuple(np.rint(xy[j]).astype(int))
                cv2.circle(canvas, pos, 3, color, -1)
                if j >= 11:
                    cv2.putText(canvas, str(j), pos, cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1)
            if inside.any():
                pos = tuple(np.rint(xy[np.flatnonzero(inside)[0]]).astype(int))
                cv2.putText(canvas, f"D{person['candidate_id']}", pos, cv2.FONT_HERSHEY_SIMPLEX, .7, color, 2)
        x1, y1, x2, y2 = task['roi']
        tile = Image.fromarray(cv2.cvtColor(canvas[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))
        tile.thumbnail((590, 520))
        sheet.paste(tile, (slot * 600 + (600 - tile.width) // 2, 66 + (520 - tile.height) // 2))
        draw.text((slot * 600 + 10, 35), label, fill='black')
    draw.text((10, 597), 'All in-bounds joints drawn: NO per-joint confidence or visibility output. D labels are per-image candidates, NOT athlete IDs.', fill='black')
    return sheet


def runtime_paths(root):
    runtime = root / 'data/derived/two_athlete/runtime/detrpose_v1'
    paths = [runtime, runtime / 'win32', runtime / 'win32/lib', runtime / 'pywin32_system32',
             root / 'data/derived/two_athlete/vendor/DETRPose']
    sys.path[:0] = [str(p) for p in paths]
    return runtime, paths[-1]


def load_model(vendor, folder):
    import torch
    from omegaconf import OmegaConf
    from detrpose.core import LazyConfig
    from detrpose.core.lazy import _visit_dict_config
    from detrpose.core.utils import _convert_target_to_string
    from detrpose.engine.hf_model import HFModel

    cfg = deepcopy(LazyConfig.load(str(vendor / 'detrpose/configs/detrpose/detrpose_hgnetv2_l.py')))
    def convert(item):
        if '_target_' in item and callable(item._target_):
            item._target_ = _convert_target_to_string(item._target_)
    _visit_dict_config(cfg, convert)
    config = {k: OmegaConf.to_container(cfg[k], resolve=True) for k in ('model', 'postprocessor')}
    # Instantiate only reviewed local classes, never remote config targets.
    model = HFModel.from_pretrained(str(folder), config=config, local_files_only=True, strict=True)
    model = model.deploy().eval().to('cuda')
    if model.model.transformer.num_keypoints != 17:
        raise ValueError('Expected COCO17 model')
    return model, config


def run(args):
    root = args.root.resolve()
    _, vendor = runtime_paths(root)
    git = lambda *p: subprocess.check_output(['git', '-C', str(vendor), *p], text=True).strip()
    if git('rev-parse', 'HEAD') != COMMIT or git('status', '--porcelain'):
        raise ValueError('Official DETRPose vendor changed')
    folder = root / 'data/derived/two_athlete/models/detrpose_l_coco'
    if digest(folder / 'model.safetensors') != WEIGHT_HASH:
        raise ValueError('Weights differ from official HF LFS SHA256')
    plan = tasks(root)
    code = {n: Path(__file__).with_name(n) for n in ('detrpose_probe.py', 'rtmo_probe.py', 'recovery_probe.py')}
    provenance = {'planned_frames': list(range(len(plan))), 'tasks': plan, 'settings': SETTINGS,
                  'vendor_commit': COMMIT, 'weights_sha256': WEIGHT_HASH, 'hf_revision': HF_REVISION,
                  'hf_repo': 'SebasJanampa/DETRPose_L_COCO',
                  'download_config_sha256': digest(folder / 'config.json'),
                  'code_hashes': {n: digest(p) for n, p in code.items()},
                  'packages': {n: importlib.metadata.version(n) for n in
                               ('torch', 'torchvision', 'numpy', 'opencv-python', 'Pillow', 'omegaconf',
                                'safetensors', 'huggingface-hub', 'scipy', 'iopath', 'loguru', 'portalocker')}}
    checkpoint, pending = pending_frames(args.output, provenance)
    for name, path in code.items():
        target = args.output / name
        if not target.exists() and not checkpoint['completed']:
            shutil.copyfile(path, target)
    verify_outputs(args.output, checkpoint)
    if checkpoint['status'] == 'complete':
        print('Complete DETRPose probe verified without inference.')
        return
    import torch
    import torchvision.transforms as T
    if not torch.cuda.is_available():
        raise RuntimeError('Fixed experiment requires CUDA')
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    model, config = load_model(vendor, folder)
    print('Strict official weight load OK; GPU=' + torch.cuda.get_device_name(), flush=True)
    resize = T.Resize((640, 640))
    to_tensor = T.ToTensor()
    for index in pending[:args.max_samples]:
        task = plan[index]
        im = cv2.imread(task['image'])
        if im is None or im.shape != (task['height'], task['width'], 3):
            raise ValueError('Image decode mismatch')
        variants, arrays, files = [], {}, {}
        for view in SETTINGS['views']:
            roi = [0, 0, task['width'], task['height']] if view == 'full' else task['roi']
            x1, y1, x2, y2 = roi
            rgb = Image.fromarray(cv2.cvtColor(im[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))
            actual = resize(rgb)
            path = args.output / f'input_{index:05d}_{view}.png'
            actual.save(path)
            files[path.name] = digest(path)
            inputs = to_tensor(actual).unsqueeze(0).to('cuda')
            size = torch.tensor([[x2 - x1, y2 - y1]], device='cuda')
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start = time.perf_counter()
            with torch.inference_mode():
                raw = model.model(inputs)
                for name in ('pred_logits', 'pred_keypoints'):
                    arrays[f'{view}_{name}'] = raw[name].detach().cpu().numpy().copy()
                scores, labels, xy = model.postprocessor(raw, size)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            scores, labels, xy = [v[0].detach().cpu().numpy().copy() for v in (scores, labels, xy)]
            for name, value in (('scores', scores), ('labels', labels), ('xy', xy)):
                arrays[f'{view}_{name}'] = value
            variants.append({'view': view, 'crop_xyxy': roi, 'input_hw': [640, 640],
                             'inference_and_raw_copy_seconds': elapsed,
                             'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                             'candidates': decode(scores, labels, xy, roi[:2])})
        path = args.output / f'frame_{index:05d}.npz'
        temporary = path.with_suffix('.tmp.npz')
        np.savez_compressed(temporary, **arrays)
        os.replace(temporary, path)
        files[path.name] = digest(path)
        path = args.output / f'frame_{index:05d}.jpg'
        preview(im, task, variants).save(path, quality=95)
        files[path.name] = digest(path)
        result = args.output / f'frame_{index:05d}.json'
        atomic_json(result, {'task': task, 'variants': variants, 'files': files,
                             'preview_sha256': files[path.name], 'accuracy': None,
                             'verified_athlete_ids': 0, 'bjj_optimizer_steps': 0})
        checkpoint['completed'][str(index)] = digest(result)
        atomic_json(args.output / 'checkpoint.json', checkpoint)
        print(f"Saved {index}: {task['video_id']}:{task['source_frame_index']} counts={[len(v['candidates']) for v in variants]}", flush=True)
    if len(checkpoint['completed']) == len(plan):
        rows = [read(args.output / f'frame_{i:05d}.json') for i in range(len(plan))]
        summary = {'status': 'complete', 'frames': len(plan), 'image_inferences': 2 * len(plan),
                   'accuracy': None, 'verified_athlete_ids': 0, 'bjj_optimizer_steps': 0,
                   'local_model_config': config, 'gpu': torch.cuda.get_device_name(),
                   'samples': [{'task': r['task'], 'counts': {v['view']: len(v['candidates']) for v in r['variants']}} for r in rows]}
        atomic_json(args.output / 'summary.json', summary)
        checkpoint.update(status='complete', artifacts={'summary.json': digest(args.output / 'summary.json')})
        atomic_json(args.output / 'checkpoint.json', checkpoint)
    print(f"Checkpoint {len(checkpoint['completed'])}/{len(plan)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--output', type=Path, default=Path('data/derived/two_athlete/detrpose_v2'))
    parser.add_argument('--max-samples', type=int, default=3)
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
