"""Frozen four-view RGB comparison with exact-input computation reuse."""
import argparse
import functools
import inspect
import json
import os
from pathlib import Path
import shutil
import time
import numpy as np
from heel_setup_geometry_probe_v1 import read, sha, write
from heel_hook_rgb_probe_v1 import save_array, preprocessor
from heel_hook_regions_v1 import SETTINGS, FRAME

ARMS = ('official_center', 'full_scene', 'pair_context', 'wrist_ankle_context')


def letterbox(frames, weights):
    import torch
    from torchvision.transforms import functional as F, InterpolationMode
    h, w = frames.shape[-2:]
    scale = 112 / max(h, w)
    resized_h, resized_w = round(h * scale), round(w * scale)
    image = F.resize(frames, [resized_h, resized_w], interpolation=InterpolationMode.BILINEAR, antialias=False)
    transform = weights.transforms()
    image = F.normalize(F.convert_image_dtype(image, torch.float32), transform.mean, transform.std)
    left, top = (112 - resized_w) // 2, (112 - resized_h) // 2
    return torch.nn.functional.pad(image, (left, 112 - resized_w - left, top, 112 - resized_h - top), value=0).permute(1, 0, 2, 3)


def views(tensor, window, weights):
    import torch
    full = letterbox(tensor, weights)
    result = [weights.transforms()(tensor), full]
    for bounds in (window['regions']['pair_bounds'], window['regions']['contact_bounds']):
        if bounds == FRAME:
            result.append(full)
        else:
            x1, y1, x2, y2 = bounds
            result.append(letterbox(tensor[:, :, y1:y2, x1:x2], weights))
    result = torch.stack(result)
    if result.shape != (4, 3, 16, 112, 112) or not torch.isfinite(result).all():
        raise ValueError('Four-view tensor contract failed')
    return result


def unique_views(batch):
    import torch
    unique, mapping = [], []
    for view in batch:
        matched = next((i for i, previous in enumerate(unique) if torch.equal(view, previous)), None)
        if matched is None:
            matched = len(unique)
            unique.append(view)
        mapping.append(matched)
    return torch.stack(unique), mapping


def run(inputs, model_path, output):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import cv2
    import torch
    import torchvision
    from torchvision.models.video import r3d_18, R3D_18_Weights
    source = read(inputs / 'input_plan.json')
    for name, digest in read(inputs / 'input_receipt.json')['files'].items():
        path = (inputs / name).resolve()
        if not path.is_relative_to(inputs.resolve()) or sha(path) != digest:
            raise ValueError('Changed native input: ' + name)
    if sha(model_path) != source['protected_before'][str(model_path)]:
        raise ValueError('Frozen model changed')
    torch.manual_seed(20261005)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    output.mkdir(parents=True, exist_ok=True)
    (output / 'cache').mkdir(exist_ok=True)
    codes = ('heel_hook_regions_probe_v1.py', 'heel_hook_regions_v1.py',
             'heel_hook_rgb_probe_v1.py', 'heel_hook_rgb_features_v1.py', 'upper_duplicate_v1.py')
    plan = dict(input_receipt_sha256=sha(inputs / 'input_receipt.json'), arms=list(ARMS),
                settings=SETTINGS, torch=torch.__version__, torchvision=torchvision.__version__,
                opencv=cv2.__version__, numpy=np.__version__, device=device,
                device_name=torch.cuda.get_device_name() if device == 'cuda' else 'CPU',
                model_sha256=sha(model_path), model_url=R3D_18_Weights.KINETICS400_V1.url,
                model_source_sha256=sha(Path(inspect.getsourcefile(r3d_18))),
                code_hashes={n: sha(Path(__file__).with_name(n)) for n in codes},
                protected_before=source['protected_before'], classifier_removed=True,
                exact_input_reuse=True, region_policy_frozen_before_features=True,
                development_only=True, event_model_trained=False, training_steps=0,
                semantic_event_detections=0)
    if any(sha(Path(p)) != h for p, h in plan['protected_before'].items()):
        raise ValueError('Protected state changed')
    write(output / 'inference_plan.json', plan)
    plan_digest = sha(output / 'inference_plan.json')
    (output / 'code').mkdir(exist_ok=True)
    for name in codes:
        target = output / 'code' / name
        source_path = Path(__file__).with_name(name)
        if target.exists() and sha(target) != sha(source_path):
            raise ValueError('Code snapshot changed')
        if not target.exists():
            shutil.copyfile(source_path, target)
    windows = read(inputs / 'windows.json')
    indexes = {c['name']: read(inputs / c['name'] / 'rgb_index.json') for c in source['clips']}

    @functools.lru_cache(maxsize=64)
    def image(clip, index):
        row = indexes[clip][index]
        path = inputs / clip / row['rgb_file']
        if sha(path) != row['rgb_sha256']:
            raise ValueError('RGB changed')
        frame = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
        if frame is None or frame.shape != (360, 640, 3):
            raise ValueError('Frame contract')
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def tensor(window):
        return torch.from_numpy(np.stack([image(window['clip'], i) for i in window['native_indices']])).permute(0, 3, 1, 2)

    model = None
    arrays, manifest, timing = [], [], []
    new_examples = 0
    begin_wall = time.perf_counter()
    for ordinal, window in enumerate(windows):
        target = output / 'cache' / (window['key'] + '.npz')
        if not target.exists():
            if model is None:
                model = r3d_18(weights=None)
                state = torch.load(model_path, map_location='cpu', weights_only=True)
                model.load_state_dict(state, strict=True)
                del state
                model.fc = torch.nn.Identity()
                model.eval().requires_grad_(False).to(device)
                if device == 'cuda':
                    torch.cuda.reset_peak_memory_stats()
            raw = tensor(window)
            batch = views(raw, window, R3D_18_Weights.KINETICS400_V1)
            if ordinal == 0 and not torch.equal(batch[1], preprocessor(raw, R3D_18_Weights.KINETICS400_V1)[1]):
                raise ValueError('Global branch changed compared with prior phase')
            unique, mapping = unique_views(batch)
            unique = unique.to(device)
            if device == 'cuda':
                torch.cuda.synchronize()
            start = time.perf_counter()
            with torch.inference_mode():
                encoded = model(unique).cpu().numpy()
            if device == 'cuda':
                torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            array = encoded[mapping]
            if array.shape != (4, 512) or not np.isfinite(array).all() or np.any(np.linalg.norm(array, axis=1) <= 0):
                raise ValueError('RGB feature contract')
            info = dict(window=window, plan_sha256=plan_digest, unique_input_mapping=mapping,
                        model_examples=len(unique), inference_batch_s=seconds)
            partial = target.with_suffix('.partial')
            with partial.open('wb') as f:
                np.savez_compressed(f, features=array, metadata=np.array(json.dumps(info, sort_keys=True)))
                f.flush()
                os.fsync(f.fileno())
            os.replace(partial, target)
            new_examples += len(unique)
        with np.load(target, allow_pickle=False) as cached:
            array = cached['features']
            info = json.loads(str(cached['metadata']))
        if info['window'] != window or info['plan_sha256'] != plan_digest or array.shape != (4, 512) or not np.isfinite(array).all():
            raise ValueError('Cache provenance changed')
        for arm, kind in ((2, 'pair_status'), (3, 'contact_status')):
            if window['regions'][kind] == 'full_scene_fallback' and not np.array_equal(array[arm], array[1]):
                raise ValueError('Fallback branch differs')
        arrays.append(array)
        manifest.append(dict(key=window['key'], sha256=sha(target)))
        timing.append(info)
        if (ordinal + 1) % 15 == 0:
            print(f'Windows {ordinal + 1}/{len(windows)}; new distinct model examples {new_examples}', flush=True)
    save_array(output / 'rgb_features.npy', np.stack(arrays))
    repeat_error, repeat_examples = None, 0
    if model is not None:
        unique, mapping = unique_views(views(tensor(windows[0]), windows[0], R3D_18_Weights.KINETICS400_V1))
        with torch.inference_mode():
            repeated = model(unique.to(device)).cpu().numpy()[mapping]
        repeat_error = float(np.max(np.abs(repeated - arrays[0])))
        repeat_examples = len(unique)
        new_examples += repeat_examples
        if repeat_error > 1e-5:
            raise ValueError('Identical input repeat failed')
    for name, digest in plan['protected_before'].items():
        if sha(Path(name)) != digest:
            raise ValueError('Protected state changed')
    target = output / 'inference_receipt.json'
    receipt = dict(plan_sha256=plan_digest, cache=manifest,
                   rgb_features_sha256=sha(output / 'rgb_features.npy'), windows=len(windows),
                   nominal_four_view_examples=4 * len(windows),
                   distinct_feature_examples=sum(t['model_examples'] for t in timing),
                   duplicate_view_examples_saved=sum(4 - t['model_examples'] for t in timing),
                   verification_examples=repeat_examples, actual_model_examples=new_examples,
                   repeat_max_abs_error=repeat_error, inference_batch_total_s=sum(t['inference_batch_s'] for t in timing),
                   extraction_wall_s=time.perf_counter() - begin_wall,
                   timing_scope='includes model setup/decode/crop/transform/cache; excludes download and input preflight; not event latency',
                   cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated() if device == 'cuda' and model is not None else None,
                   new_pose_calls=0, training_steps=0, semantic_event_detections=0)
    if target.exists():
        old = read(target)
        if old['cache'] != manifest or old['rgb_features_sha256'] != receipt['rgb_features_sha256']:
            raise ValueError('Completed result changed')
    else:
        write(target, receipt)
    print(dict(windows=len(windows), new_model_examples_this_run=new_examples, training_steps=0, semantic_events=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--model', type=Path, default=Path('D:/Assign/JIUJITSU/data/derived/two_athlete/models/r3d18_kinetics400_v1/r3d_18-b3b3357e.pth'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    lock = args.output / '.running.lock'
    with lock.open('x') as file:
        file.write(str(os.getpid()))
    try:
        run(args.inputs, args.model, args.output)
    finally:
        lock.unlink()
