"""Cached frozen RGB encoding of small overlapping regions; no labels fit here."""
import argparse
import functools
import json
import os
from pathlib import Path
import time
import numpy as np
from PIL import Image
from heel_setup_geometry_probe_v1 import read, sha, write
from heel_hook_rgb_probe_v1 import save_array
from heel_hook_regions_probe_v1 import letterbox
from youtube_event_spatial_v3 import FINE_TILES, fine_coverage

ROOT = Path('D:/Assign/JIUJITSU/data/derived/two_athlete')


def source_contract(dataset):
    if dataset == 'tutorial':
        inputs = ROOT / 'youtube_event_diversity_v2/inputs'
        receipt = 'receipt.json'
    elif dataset == 'competition':
        inputs = ROOT / 'heel_hook_rgb_tiles_v1/inputs_ready'
        receipt = 'input_receipt.json'
    else:
        raise ValueError('Known development dataset required')
    original = read(inputs / receipt)
    for name, digest in original['files'].items():
        path = (inputs / name).resolve()
        if not path.is_relative_to(inputs.resolve()) or sha(path) != digest:
            raise ValueError('Source native input changed: ' + name)
    windows = read(inputs / 'windows.json')
    keys = ('key', 'clip', 'native_indices', 'rgb_sample_ages_s')
    windows = [{k: w[k] for k in keys} for w in windows]
    indexes = {clip: read(inputs / clip / 'rgb_index.json') for clip in {w['clip'] for w in windows}}
    return inputs, receipt, windows, indexes


def run(dataset, output):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    import torchvision
    from torchvision.models.video import r3d_18, R3D_18_Weights
    torch.manual_seed(20261005)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    inputs, receipt_name, windows, indexes = source_contract(dataset)
    if not (fine_coverage() >= 1).all():
        raise ValueError('Incomplete crop coverage')
    model_path = ROOT / 'models/r3d18_kinetics400_v1/r3d_18-b3b3357e.pth'
    expected = 'b3b3357ead25631ec9c57362ff2128a92d0427e01e2cd184951a44380c3f2e9d'
    if sha(model_path) != expected:
        raise ValueError('Frozen RGB encoder changed')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    output.mkdir(parents=True, exist_ok=True)
    (output / 'cache').mkdir(exist_ok=True)
    plan = dict(dataset=dataset, input_receipt_sha256=sha(inputs / receipt_name),
                input_directory=str(inputs), model_sha256=sha(model_path),
                tiles=[list(b) for b in FINE_TILES], batch_regions=5,
                windows_sha256=sha(inputs / 'windows.json'), torch=torch.__version__, torchvision=torchvision.__version__,
                device=device, code_hashes={n: sha(Path(__file__).with_name(n)) for n in
                  ('youtube_event_fine_features_v3.py', 'youtube_event_spatial_v3.py', 'heel_hook_regions_probe_v1.py')},
                classifier_removed=True, encoder_frozen=True, new_labels=0,
                independent_accuracy=None, training_eligible=dataset == 'tutorial')
    write(output / 'plan.json', plan)
    plan_sha = sha(output / 'plan.json')

    @functools.lru_cache(maxsize=64)
    def frame(clip, index):
        row = indexes[clip][str(index)]
        file_key, hash_key = ('file', 'sha256') if dataset == 'tutorial' else ('rgb_file', 'rgb_sha256')
        path = (inputs / clip / row[file_key]).resolve()
        if not path.is_relative_to((inputs / clip).resolve()) or sha(path) != row[hash_key]:
            raise ValueError('Native RGB changed')
        with Image.open(path) as image:
            pixels = np.asarray(image.convert('RGB')).copy()
        if pixels.shape != (360, 640, 3):
            raise ValueError('Native aspect-preserving frame shape differs')
        return pixels

    def views(window):
        frames = torch.from_numpy(np.stack([frame(window['clip'], i) for i in window['native_indices']])).permute(0, 3, 1, 2)
        return [letterbox(frames[:, :, y1:y2, x1:x2], R3D_18_Weights.KINETICS400_V1) for x1, y1, x2, y2 in FINE_TILES]

    model = None
    arrays, manifest, timings = [], [], []
    new_examples = 0
    started = time.perf_counter()
    for ordinal, window in enumerate(windows):
        path = output / 'cache' / (window['key'] + '.npz')
        if not path.exists():
            if model is None:
                model = r3d_18(weights=None)
                model.load_state_dict(torch.load(model_path, map_location='cpu', weights_only=True), strict=True)
                model.fc = torch.nn.Identity()
                model.eval().requires_grad_(False).to(device)
            crops = views(window)
            if device == 'cuda':
                torch.cuda.synchronize()
            start = time.perf_counter()
            results = []
            for offset in range(0, len(crops), 5):
                with torch.inference_mode():
                    results.append(model(torch.stack(crops[offset:offset + 5]).to(device)).cpu().numpy())
            encoded = np.concatenate(results)
            if device == 'cuda':
                torch.cuda.synchronize()
            if encoded.shape != (20, 512) or not np.isfinite(encoded).all() or np.any(np.linalg.norm(encoded, axis=1) <= 0):
                raise ValueError('Small-region feature contract differs')
            metadata = dict(window=window, plan_sha256=plan_sha, inference_s=time.perf_counter() - start)
            partial = path.with_suffix('.partial')
            with partial.open('wb') as file:
                np.savez_compressed(file, features=encoded, metadata=np.array(json.dumps(metadata, sort_keys=True)))
                file.flush()
                os.fsync(file.fileno())
            os.replace(partial, path)
            new_examples += 20
        with np.load(path, allow_pickle=False) as cached:
            encoded, metadata = cached['features'], json.loads(str(cached['metadata']))
        if metadata['window'] != window or metadata['plan_sha256'] != plan_sha:
            raise ValueError('Region cache provenance differs')
        arrays.append(encoded)
        timings.append(metadata['inference_s'])
        manifest.append(dict(key=window['key'], sha256=sha(path)))
        if (ordinal + 1) % 32 == 0:
            print(f'{dataset}: {ordinal + 1}/{len(windows)}, new region examples {new_examples}', flush=True)
    raw = np.stack(arrays).astype(np.float32)
    save_array(output / 'fine_raw.npy', raw)
    repeat = None
    if model is not None:
        crops = views(windows[0])
        with torch.inference_mode():
            repeated = np.concatenate([model(torch.stack(crops[i:i + 5]).to(device)).cpu().numpy() for i in range(0, 20, 5)])
        repeat = float(np.max(np.abs(repeated - raw[0])))
        new_examples += 20
        if repeat > 1e-5:
            raise ValueError('Repeated native input features differ')
    result = dict(plan_sha256=plan_sha, cache=manifest, files={'fine_raw.npy': sha(output / 'fine_raw.npy')},
                  windows=len(windows), original_model_examples=new_examples, repeat_max_abs_error=repeat,
                  feature_wall_s=time.perf_counter() - started, gpu_batch_sum_s=sum(timings),
                  timing_scope='cached native RGB loading/transform/encoder; no acquisition/training',
                  encoder_training_steps=0, independent_accuracy=None)
    target = output / 'receipt.json'
    if target.exists():
        old = read(target)
        if old['cache'] != manifest or old['files'] != result['files']:
            raise ValueError('Completed feature output changed')
    else:
        write(target, result)
    print(dict(dataset=dataset, windows=len(windows), new_encoder_examples_this_run=new_examples, encoder_training_steps=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=('tutorial', 'competition'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    lock = args.output / '.running.lock'
    with lock.open('x') as file:
        file.write('frozen fine-region extraction')
    try:
        run(args.dataset, args.output)
    finally:
        lock.unlink()
