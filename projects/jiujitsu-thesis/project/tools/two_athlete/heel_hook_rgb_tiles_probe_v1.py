"""Encode all RGB tiles without pose inputs, reusing verified global features."""
import argparse
import functools
import json
import os
from pathlib import Path
import shutil
import time
import numpy as np
from heel_hook_rgb_tiles_v1 import TILES, SETTINGS, rgb_schedule
from heel_hook_regions_probe_v1 import letterbox, unique_views
from heel_hook_rgb_probe_v1 import save_array
from heel_setup_geometry_probe_v1 import read, sha, write


def run(inputs, output, model_path):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import cv2
    import torch
    import torchvision
    from torchvision.models.video import r3d_18, R3D_18_Weights
    source = read(inputs / 'input_plan.json')
    for relative, digest in read(inputs / 'input_receipt.json')['files'].items():
        path = (inputs / relative).resolve()
        if not path.is_relative_to(inputs.resolve()) or sha(path) != digest:
            raise ValueError('Input changed')
    if any('pose_cache' in str(p) for p in inputs.rglob('*')):
        raise ValueError('RGB-only input isolation failed')
    for name, digest in source['protected_before'].items():
        if sha(Path(name)) != digest:
            raise ValueError('Prior answer/model changed')
    baseline_path = Path(source['baseline_full_scene_path'])
    if sha(baseline_path) != source['baseline_full_scene_sha256']:
        raise ValueError('Previous global RGB features changed')
    windows = read(inputs / 'windows.json')
    previous = baseline_path.parent.parent
    prior_windows = read(previous / 'inputs/windows.json')
    if [{k: w[k] for k in rgb_schedule(p)} for w, p in zip(windows, prior_windows)] != [rgb_schedule(p) for p in prior_windows]:
        raise ValueError('Baseline schedule differs')
    prior_plan = read(baseline_path.parent / 'inference_plan.json')
    if sha(model_path) != prior_plan['model_sha256']:
        raise ValueError('Different encoder than reused global baseline')
    baseline = np.load(baseline_path, allow_pickle=False)
    if baseline.shape != (len(windows), 4, 512):
        raise ValueError('Incomplete global baseline')
    torch.manual_seed(20261005)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    output.mkdir(parents=True, exist_ok=True)
    (output / 'cache').mkdir(exist_ok=True)
    codes = ('heel_hook_rgb_tiles_v1.py', 'heel_hook_rgb_tiles_probe_v1.py',
             'heel_hook_regions_probe_v1.py', 'heel_hook_rgb_probe_v1.py')
    frozen = dict(input_receipt_sha256=sha(inputs / 'input_receipt.json'), settings=SETTINGS,
                  model_sha256=sha(model_path), torch=torch.__version__, torchvision=torchvision.__version__,
                  numpy=np.__version__, opencv=cv2.__version__, device=device,
                  device_name=torch.cuda.get_device_name() if device == 'cuda' else 'CPU',
                  code_hashes={name: sha(Path(__file__).with_name(name)) for name in codes},
                  global_features_reused=True, global_baseline_sha256=sha(baseline_path),
                  global_receipt_sha256=sha(baseline_path.parent / 'inference_receipt.json'),
                  raw_rgb_only_inputs=True, new_person_detection=False, physical_identity_verified=False,
                  training_steps=0, event_model_trained=False, semantic_event_detections=0)
    write(output / 'inference_plan.json', frozen)
    plan_sha = sha(output / 'inference_plan.json')
    (output / 'code').mkdir(exist_ok=True)
    for name in codes:
        source_path = Path(__file__).with_name(name)
        target = output / 'code' / name
        if target.exists() and sha(target) != sha(source_path):
            raise ValueError('Frozen code changed')
        if not target.exists():
            shutil.copyfile(source_path, target)
    indexes = {c['name']: read(inputs / c['name'] / 'rgb_index.json') for c in source['clips']}

    @functools.lru_cache(maxsize=64)
    def image(clip, index):
        row = indexes[clip][str(index)]
        path = inputs / clip / row['rgb_file']
        if sha(path) != row['rgb_sha256']:
            raise ValueError('RGB frame changed')
        bgr = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape != (360, 640, 3):
            raise ValueError('RGB contract')
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def batch(window):
        raw = torch.from_numpy(np.stack([image(window['clip'], i) for i in window['native_indices']])).permute(0, 3, 1, 2)
        return torch.stack([letterbox(raw[:, :, y1:y2, x1:x2], R3D_18_Weights.KINETICS400_V1)
                            for x1, y1, x2, y2 in TILES])

    model = None
    arrays, manifest, metadata = [], [], []
    new_examples = 0
    start_wall = time.perf_counter()
    for ordinal, window in enumerate(windows):
        path = output / 'cache' / (window['key'] + '.npz')
        if not path.exists():
            if model is None:
                model = r3d_18(weights=None)
                state = torch.load(model_path, map_location='cpu', weights_only=True)
                model.load_state_dict(state, strict=True)
                del state
                model.fc = torch.nn.Identity()
                model.eval().requires_grad_(False).to(device)
                if device == 'cuda':
                    torch.cuda.reset_peak_memory_stats()
            unique, mapping = unique_views(batch(window))
            unique = unique.to(device)
            if device == 'cuda':
                torch.cuda.synchronize()
            start = time.perf_counter()
            with torch.inference_mode():
                encoded = model(unique).cpu().numpy()[mapping]
            if device == 'cuda':
                torch.cuda.synchronize()
            info = dict(window=window, plan_sha256=plan_sha, model_examples=len(unique),
                        mapping=mapping, inference_batch_s=time.perf_counter() - start)
            if encoded.shape != (6, 512) or not np.isfinite(encoded).all() or np.any(np.linalg.norm(encoded, axis=1) <= 0):
                raise ValueError('Tile feature contract')
            partial = path.with_suffix('.partial')
            with partial.open('wb') as file:
                np.savez_compressed(file, features=encoded, metadata=np.array(json.dumps(info, sort_keys=True)))
                file.flush()
                os.fsync(file.fileno())
            os.replace(partial, path)
            new_examples += len(unique)
        with np.load(path, allow_pickle=False) as cache:
            array = cache['features']
            info = json.loads(str(cache['metadata']))
        if info['window'] != window or info['plan_sha256'] != plan_sha or array.shape != (6, 512) or not np.isfinite(array).all():
            raise ValueError('Cache differs')
        arrays.append(array)
        metadata.append(info)
        manifest.append(dict(key=window['key'], sha256=sha(path)))
        if (ordinal + 1) % 15 == 0:
            print(f'Tile windows {ordinal + 1}/{len(windows)}; new examples {new_examples}', flush=True)
    save_array(output / 'tile_features.npy', np.stack(arrays))
    save_array(output / 'global_features.npy', baseline[:, 1])
    repeat_error, repeat_count = None, 0
    if model is not None:
        unique, mapping = unique_views(batch(windows[0]))
        with torch.inference_mode():
            repeated = model(unique.to(device)).cpu().numpy()[mapping]
        repeat_error = float(np.max(np.abs(repeated - arrays[0])))
        repeat_count = len(unique)
        new_examples += repeat_count
        if repeat_error > 1e-5:
            raise ValueError('Same input repeat failed')
    receipt = dict(plan_sha256=plan_sha, cache=manifest, windows=len(windows),
                   arrays={name: sha(output / name) for name in ('tile_features.npy', 'global_features.npy')},
                   nominal_tile_examples=len(windows) * 6, distinct_feature_examples=sum(m['model_examples'] for m in metadata),
                   verification_examples=repeat_count, actual_model_examples=new_examples,
                   repeat_max_abs_error=repeat_error, reused_global_examples=len(windows),
                   inference_batch_total_s=sum(m['inference_batch_s'] for m in metadata),
                   extraction_wall_s=time.perf_counter() - start_wall,
                   timing_scope='tile decode/transform/model setup/forward/cache; excludes flow preparation/global baseline/input preflight; not event latency',
                   peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated() if device == 'cuda' and model is not None else None,
                   pose_inputs=0, training_steps=0, semantic_event_detections=0)
    target = output / 'inference_receipt.json'
    if target.exists():
        old = read(target)
        if old['cache'] != manifest or old['arrays'] != receipt['arrays']:
            raise ValueError('Completed result changed')
    else:
        write(target, receipt)
    for name, digest in source['protected_before'].items():
        if sha(Path(name)) != digest:
            raise ValueError('Prior labels/model changed')
    print(dict(windows=len(windows), new_model_examples_this_run=new_examples, semantic_events=0, training_steps=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', type=Path, default=Path('D:/Assign/JIUJITSU/data/derived/two_athlete/models/r3d18_kinetics400_v1/r3d_18-b3b3357e.pth'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    lock = args.output / '.running.lock'
    with lock.open('x') as file:
        file.write(str(os.getpid()))
    try:
        run(args.inputs, args.output, args.model)
    finally:
        lock.unlink()
