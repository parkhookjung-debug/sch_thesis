"""Frozen RGB feature extraction for the separate YouTube weak-training pilot."""
import argparse
import functools
import json
import os
from pathlib import Path
import time
import numpy as np
from heel_setup_geometry_probe_v1 import read, sha, write
from heel_hook_rgb_probe_v1 import save_array
from heel_hook_regions_probe_v1 import letterbox
from heel_hook_rgb_tiles_v1 import TILES, pooled_features


def run(inputs, output):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    from PIL import Image
    from torchvision.models.video import r3d_18, R3D_18_Weights
    import torchvision
    plan = read(inputs / 'plan.json')
    for relative, digest in read(inputs / 'receipt.json')['files'].items():
        if sha(inputs / relative) != digest:
            raise ValueError('Prepared weak inputs changed')
    weights_file = Path('D:/Assign/JIUJITSU/data/derived/two_athlete/models/r3d18_kinetics400_v1/r3d_18-b3b3357e.pth')
    if sha(weights_file) != plan['cnn_model_sha256']:
        raise ValueError('Frozen encoder changed')
    torch.manual_seed(20261005)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    output.mkdir(parents=True, exist_ok=True)
    (output / 'cache').mkdir(exist_ok=True)
    frozen = dict(input_receipt_sha256=sha(inputs / 'receipt.json'), model_sha256=sha(weights_file),
                  classifier_removed=True, torch=torch.__version__, torchvision=torchvision.__version__,
                  device=device, device_name=torch.cuda.get_device_name() if device == 'cuda' else 'CPU',
                  views=['full_scene', *[f'T{i}' for i in range(6)]], label_fitting=False,
                  code_hashes={n: sha(Path(__file__).with_name(n)) for n in
                               ('youtube_event_features_v1.py', 'heel_hook_regions_probe_v1.py', 'heel_hook_rgb_tiles_v1.py')})
    write(output / 'plan.json', frozen)
    plan_sha = sha(output / 'plan.json')
    windows = read(inputs / 'windows.json')
    indexes = {s['clip']: read(inputs / s['clip'] / 'rgb_index.json') for s in plan['sources']}

    @functools.lru_cache(maxsize=64)
    def frame(clip, index):
        row = indexes[clip][str(index)]
        path = inputs / clip / row['file']
        if sha(path) != row['sha256']:
            raise ValueError('RGB frame changed')
        with Image.open(path) as image:
            array = np.asarray(image.convert('RGB')).copy()
        if array.shape != (360, 640, 3):
            raise ValueError('Native-aspect padded shape differs')
        return array

    def batch(window):
        raw = torch.from_numpy(np.stack([frame(window['clip'], i) for i in window['native_indices']])).permute(0, 3, 1, 2)
        weights = R3D_18_Weights.KINETICS400_V1
        return torch.stack([letterbox(raw, weights), *[letterbox(raw[:, :, y1:y2, x1:x2], weights) for x1, y1, x2, y2 in TILES]])

    model = None
    examples = 0
    arrays, manifest, timings = [], [], []
    begin = time.perf_counter()
    for ordinal, window in enumerate(windows):
        path = output / 'cache' / (window['key'] + '.npz')
        if not path.exists():
            if model is None:
                model = r3d_18(weights=None)
                state = torch.load(weights_file, map_location='cpu', weights_only=True)
                model.load_state_dict(state, strict=True)
                del state
                model.fc = torch.nn.Identity()
                model.eval().requires_grad_(False).to(device)
            actual = batch(window).to(device)
            if device == 'cuda':
                torch.cuda.synchronize()
            start = time.perf_counter()
            with torch.inference_mode():
                encoded = model(actual).cpu().numpy()
            if device == 'cuda':
                torch.cuda.synchronize()
            if encoded.shape != (7, 512) or not np.isfinite(encoded).all() or np.any(np.linalg.norm(encoded, axis=1) <= 0):
                raise ValueError('RGB feature contract')
            metadata = dict(window=window, plan_sha256=plan_sha, inference_s=time.perf_counter() - start)
            partial = path.with_suffix('.partial')
            with partial.open('wb') as file:
                np.savez_compressed(file, features=encoded, metadata=np.array(json.dumps(metadata, sort_keys=True)))
                file.flush()
                os.fsync(file.fileno())
            os.replace(partial, path)
            examples += 7
        with np.load(path, allow_pickle=False) as cached:
            encoded = cached['features']
            metadata = json.loads(str(cached['metadata']))
        if metadata['window'] != window or metadata['plan_sha256'] != plan_sha:
            raise ValueError('Frozen cache differs')
        arrays.append(encoded)
        timings.append(metadata['inference_s'])
        manifest.append(dict(key=window['key'], sha256=sha(path)))
        if (ordinal + 1) % 16 == 0:
            print(f'New RGB windows {ordinal + 1}/{len(windows)}; new examples {examples}', flush=True)
    raw = np.stack(arrays)
    global_rgb = raw[:, 0] / np.linalg.norm(raw[:, 0], axis=1, keepdims=True)
    dense = np.stack([pooled_features(features[1:], [1 / 6] * 6) for features in raw])
    matrices = dict(global_rgb=global_rgb, global_dense=np.concatenate((global_rgb, dense), axis=1), raw_seven_views=raw)
    for name, array in matrices.items():
        save_array(output / (name + '.npy'), array.astype(np.float32))
    repeat = None
    if model is not None:
        with torch.inference_mode():
            repeated = model(batch(windows[0]).to(device)).cpu().numpy()
        repeat = float(np.max(np.abs(repeated - raw[0])))
        examples += 7
        if repeat > 1e-5:
            raise ValueError('Same-input feature repeat differs')
    target = output / 'receipt.json'
    record = dict(plan_sha256=plan_sha, cache=manifest,
                  files={name + '.npy': sha(output / (name + '.npy')) for name in matrices},
                  windows=len(windows), original_model_examples=examples, repeat_max_abs_error=repeat,
                  feature_wall_s=time.perf_counter() - begin, gpu_batch_sum_s=sum(timings),
                  timing_scope='RGB model/decode/transform; excluding acquisition, native preparation and event training',
                  encoder_training_steps=0, independent_event_accuracy=None)
    if target.exists():
        old = read(target)
        if old['cache'] != manifest or old['files'] != record['files']:
            raise ValueError('Completed encoder output changed')
    else:
        write(target, record)
    for p, digest in plan['protected_before'].items():
        if sha(Path(p)) != digest:
            raise ValueError('Prior annotations/weights changed')
    print(dict(windows=len(windows), new_encoder_examples_this_run=examples, encoder_training_steps=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    lock = args.output / '.running.lock'
    with lock.open('x') as file:
        file.write(str(os.getpid()))
    try:
        run(args.inputs, args.output)
    finally:
        lock.unlink()
