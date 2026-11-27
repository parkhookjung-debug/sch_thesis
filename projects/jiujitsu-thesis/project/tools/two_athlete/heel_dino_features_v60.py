"""Pinned frozen DINOv2 CLS and contextual spatial features, with native-frame reuse."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
import urllib.request

import numpy as np
from PIL import Image
from heel_hook_rgb_probe_v1 import save_array
from heel_setup_geometry_probe_v1 import read, sha, write

REPO = 'facebook/dinov2-base'
REVISION = 'f9e44c814b77203eaa57a6bdbbd535f21ede1415'
MODEL_SHA = 'd73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841'
MODEL_BYTES = 346345912
METHOD = dict(schema='heel-dino-features-v60', repo=REPO, revision=REVISION,
    native_size=[640, 360], inputs=[224, 448], model_input=[448, 448], scene_resize=[252, 448], pad_top_bottom=98,
    patches=[32, 32], patch_size=14, scene_patch_rows=[7, 25], tiles=[3, 4], tile_count=12,
    feature_dimension=768, temporal_frames=16, temporal_order_sensitive=False,
    encoder_updates=0, label_inputs=False, clinical_predictions=0, joint_owner_validated=False,
    feature='unit CLS and unit 6x8-patch means; window mean of units then normalize again',
    spatial_features='contextual patches; excludes new vertical padding from pooling, not from encoder attention',
    input='full-scene letterbox448, no pose crop, native source pixels unchanged',
    native_black_bars_and_titles_removed=False, official_benchmark_reproduction=False,
    offline_future_context=True)


def verify(protected):
    if any(sha(Path(p)) != h for p, h in protected.items()): raise ValueError('Protected input changed')


def normalize(x):
    x = np.asarray(x, np.float32)
    if x.ndim < 2 or not np.isfinite(x).all(): raise ValueError('Finite feature vectors required')
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if (norm <= 0).any(): raise ValueError('Nonzero vectors required')
    return (x/norm).astype(np.float32)


def rename_weights(state):
    projections = {'attention.attention.query': 'attention.q_proj', 'attention.attention.key': 'attention.k_proj',
        'attention.attention.value': 'attention.v_proj', 'attention.output.dense': 'attention.o_proj'}
    result = {}; mapping = {}
    for name, value in state.items():
        target = name
        for old, new in projections.items():
            match = re.fullmatch(r'encoder\.layer\.(\d+)\.'+re.escape(old)+r'\.(weight|bias)', name)
            if match:
                target = 'encoder.layer.'+match[1]+'.'+new+'.'+match[2]; mapping[name] = target
        if target in result: raise ValueError('Checkpoint key collision')
        result[target] = value
    expected = {f'encoder.layer.{i}.{p}.{s}' for i in range(12) for p in projections for s in ('weight', 'bias')}
    if set(mapping) != expected: raise ValueError('Exact published 96 projection renames required')
    return result, mapping


def pool_tokens(hidden):
    if hidden.ndim != 3 or tuple(hidden.shape[1:]) != (1025, 768): raise ValueError('32x32 spatial grid plus CLS required')
    patch = hidden[:, 1:].reshape(len(hidden), 32, 32, 768)[:, 7:25]
    tiles = patch.reshape(len(hidden), 3, 6, 4, 8, 768).mean(dim=(2, 4)).reshape(len(hidden), 12, 768)
    return hidden[:, 0], tiles


def frame_tasks(tasks):
    frames = []; mapping = {}; sources = {}; windows = []
    for i, task in enumerate(tasks):
        if task['index'] != i or len(task['frames']) != 16: raise ValueError('Ordered native 16-frame mapping required')
        indices = []
        for f in task['frames']:
            path = str(Path(f['image']).resolve()); digest = f['image_sha256']
            if path in sources and sources[path] != digest: raise ValueError('Conflicting native frame hash')
            sources[path] = digest; key = (path, digest)
            if key not in mapping:
                mapping[key] = len(frames); frames.append(dict(index=len(frames), image=path, image_sha256=digest))
            indices.append(mapping[key])
        windows.append(dict(index=i, key=task['key'], source_group=task['source_group'], frames=indices))
    if len({w['key'] for w in windows}) != len(windows): raise ValueError('Unique window keys required')
    return frames, windows


def window_features(cls, tiles, windows):
    cls, tiles = np.asarray(cls, np.float32), np.asarray(tiles, np.float32)
    if cls.ndim != 2 or cls.shape[1] != 768 or tiles.shape != (len(cls), 12, 768): raise ValueError('Matched CLS/tile bank required')
    rows = np.asarray([w['frames'] for w in windows], np.int64)
    if rows.shape != (len(windows), 16) or rows.min() < 0 or rows.max() >= len(cls): raise ValueError('Valid complete native indices required')
    mean_cls = normalize(cls[rows].mean(1)); mean_tiles = normalize(tiles[rows].mean(1))
    return dict(dino_center=cls[rows[:, 8]].copy(), dino_window=mean_cls,
        dino_patch_mean=normalize(mean_tiles.mean(1)), tiles=mean_tiles)


def download(out):
    folder = out/'model'; folder.mkdir(parents=True, exist_ok=True)
    meta = json.load(urllib.request.urlopen(f'https://huggingface.co/api/models/{REPO}/revision/{REVISION}?blobs=true', timeout=60))
    if meta['sha'] != REVISION or meta.get('gated') or meta.get('cardData', {}).get('license') != 'apache-2.0':
        raise ValueError('Pinned public repository/license differs')
    files = {s['rfilename']: s for s in meta['siblings']}
    if files['model.safetensors']['lfs']['sha256'] != MODEL_SHA or files['model.safetensors']['size'] != MODEL_BYTES:
        raise ValueError('Published weight identity differs')
    for name in ('config.json', 'preprocessor_config.json', 'README.md', 'model.safetensors'):
        p = folder/name
        if not p.exists():
            partial = folder/(name+'.partial')
            if partial.exists(): raise ValueError('Preserve partial download before separate retry')
            with urllib.request.urlopen(f'https://huggingface.co/{REPO}/resolve/{REVISION}/{name}', timeout=180) as src, partial.open('xb') as dst:
                while True:
                    chunk = src.read(1024*1024)
                    if not chunk: break
                    dst.write(chunk)
                    if dst.tell() > files[name]['size']: raise ValueError('Oversized download')
            if partial.stat().st_size != files[name]['size']: raise ValueError('Incomplete download')
            if name == 'model.safetensors' and sha(partial) != MODEL_SHA: raise ValueError('Weight SHA differs')
            partial.rename(p)
        if p.stat().st_size != files[name]['size']: raise ValueError('Retained size differs')
        if name != 'model.safetensors':
            blob = p.read_bytes()
            if hashlib.sha1(b'blob '+str(len(blob)).encode('ascii')+b'\0'+blob).hexdigest() != files[name]['blobId']:
                raise ValueError('Published metadata blob differs')
        print(dict(model_file=name, verified=True), flush=True)
    if sha(folder/'model.safetensors') != MODEL_SHA: raise ValueError('Retained weights changed')
    write(folder/'metadata.json', meta)
    write(folder/'receipt.json', dict(repo=REPO, revision=REVISION, license='apache-2.0', gated=False,
        published_weight_sha256=MODEL_SHA, bytes=MODEL_BYTES,
        file_sha256={n: sha(folder/n) for n in ('config.json', 'preprocessor_config.json', 'README.md', 'model.safetensors', 'metadata.json')},
        BJJ_specific=False, clinical_model=False, video_rights_verified=False))


def prepare(root, out):
    from heel_dino_compare_v60 import PROTOCOL
    previous = root/'data/derived/two_athlete/heel_videomae_v54/features'
    old = read(previous/'method_plan.json'); frames, windows = frame_tasks(old['tasks'])
    if len(windows) != 566: raise ValueError('Same complete window scope required')
    protected = dict(old['protected']); protected[str(previous/'method_plan.json')] = sha(previous/'method_plan.json')
    for n, h in read(out/'model/receipt.json')['file_sha256'].items(): protected[str((out/'model'/n).resolve())] = h
    verify(protected)
    runtime = Path(old['runtime'])
    write(out/'comparison_protocol.json', PROTOCOL)
    write(out/'method_plan.json', dict(method=METHOD, frames=frames, windows=windows, protected=protected,
        runtime=str(runtime), runtime_code_sha256=sha(runtime/'transformers/models/dinov2/modeling_dinov2.py'),
        conversion_registry_sha256=sha(runtime/'transformers/conversion_mapping.py'),
        model_receipt_sha256=sha(out/'model/receipt.json'), comparison_protocol_sha256=sha(out/'comparison_protocol.json'),
        code_sha256={n: sha(Path(__file__).with_name(n)) for n in ('heel_dino_features_v60.py', 'heel_dino_compare_v60.py')},
        unique_native_frames=len(frames), input_occurrences=566*16, expected_repeat_examples=2*min(8, len(frames))))
    print(dict(prepared=True, windows=566, unique_frames=len(frames), input_occurrences=9056, label_inputs=False), flush=True)


def tensor(frame, mean, std, size):
    import torch
    from torchvision.transforms import functional as F, InterpolationMode
    if sha(Path(frame['image'])) != frame['image_sha256']: raise ValueError('Native frame changed')
    with Image.open(frame['image']) as im:
        if im.size != (640, 360): raise ValueError('Native shape differs')
        pixels = np.asarray(im.convert('RGB')).copy()
    if size not in (224, 448): raise ValueError('Fixed input size required')
    height = size*9//16; pad = (size-height)//2
    x = F.resize(torch.from_numpy(pixels).permute(2, 0, 1), [height, size], interpolation=InterpolationMode.BILINEAR, antialias=True)
    x = F.normalize(F.convert_image_dtype(x, torch.float32), mean, std)
    return torch.nn.functional.pad(x, (0, 0, pad, pad), value=0)


def infer(out):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('HF_HUB_OFFLINE', '1'); os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    import torch, torchvision
    plan = read(out/'method_plan.json')
    if plan['method'] != METHOD or sha(out/'comparison_protocol.json') != plan['comparison_protocol_sha256']:
        raise ValueError('Sealed method changed')
    verify(plan['protected'])
    for n, h in plan['code_sha256'].items():
        if sha(Path(__file__).with_name(n)) != h: raise ValueError('Sealed feature/comparison code changed')
    runtime = Path(plan['runtime'])
    if sha(runtime/'transformers/models/dinov2/modeling_dinov2.py') != plan['runtime_code_sha256'] or sha(runtime/'transformers/conversion_mapping.py') != plan['conversion_registry_sha256']:
        raise ValueError('Existing model implementation changed')
    if sha(out/'model/receipt.json') != plan['model_receipt_sha256']: raise ValueError('Model receipt changed')
    for n, h in read(out/'model/receipt.json')['file_sha256'].items():
        if sha(out/'model'/n) != h: raise ValueError('Local model artifact changed')
    sys.path.insert(0, str(runtime))
    import transformers
    from transformers import Dinov2Config, Dinov2Model
    from safetensors.torch import load_file
    if not torch.cuda.is_available(): raise ValueError('Configured GPU runtime required')
    torch.set_num_threads(4); torch.manual_seed(2700); torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False; torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    config = Dinov2Config.from_json_file(out/'model/config.json'); config._attn_implementation = 'sdpa'
    if (config.hidden_size, config.num_hidden_layers, config.patch_size) != (768, 12, 14) or config.use_swiglu_ffn:
        raise ValueError('Published base architecture differs')
    model = Dinov2Model(config); state, mapping = rename_weights(load_file(out/'model/model.safetensors', device='cpu'))
    model.load_state_dict(state, strict=True); model.eval().requires_grad_(False).cuda()
    processor = read(out/'model/preprocessor_config.json'); mean, std = processor['image_mean'], processor['image_std']
    write(out/'inference_plan.json', dict(method_sha256=sha(out/'method_plan.json'), torch=torch.__version__, torchvision=torchvision.__version__,
        transformers=transformers.__version__, numpy=np.__version__, device=torch.cuda.get_device_name(), batch_size=8,
        fp32=True, tf32=False, attention='torch sdpa', positional_interpolation='installed native bicubic spatial interpolation',
        checkpoint_strictly_loaded=True, value_preserving_projection_renames=mapping, mean=mean, std=std,
        encoder_updates=0, label_inputs=False))
    cache = out/'cache'; cache.mkdir(exist_ok=True); manifests = {}; new = 0; bank = {}; firsts = []
    def encode(batch, size):
        with torch.inference_mode():
            hidden = model(pixel_values=batch).last_hidden_state
            if size == 448:
                cls, tiles = pool_tokens(hidden)
                return dict(cls=normalize(cls.cpu().numpy()), tiles=normalize(tiles.cpu().numpy()))
            if tuple(hidden.shape[1:]) != (257, 768): raise ValueError('224px token shape differs')
            return dict(cls=normalize(hidden[:, 0].cpu().numpy()))
    for size in (224, 448):
        names = ('cls',) if size == 224 else ('cls', 'tiles'); parts = {n: [] for n in names}; manifest = []
        for start in range(0, len(plan['frames']), 8):
            frames = plan['frames'][start:start+8]; folder = cache/str(size)/str(start).zfill(5); folder.mkdir(parents=True, exist_ok=True)
            if not (folder/'receipt.json').exists():
                begin = time.perf_counter(); batch = torch.stack([tensor(f, mean, std, size) for f in frames]).cuda()
                torch.cuda.synchronize(); inference_start = time.perf_counter(); values = encode(batch, size); torch.cuda.synchronize()
                elapsed = time.perf_counter()-inference_start; pipeline = time.perf_counter()-begin; new += len(frames); error = None
                if start == 0:
                    repeated = encode(batch, size); new += len(frames)
                    error = max(float(np.abs(repeated[n]-values[n]).max()) for n in names)
                    if error > 1e-5: raise ValueError('Repeated GPU feature extraction differs')
                for n in names: save_array(folder/(n+'.npy'), values[n])
                write(folder/'receipt.json', dict(inference_plan_sha256=sha(out/'inference_plan.json'), frames=frames, size=size,
                    arrays={n+'.npy': sha(folder/(n+'.npy')) for n in names}, forward_s=elapsed, pipeline_s=pipeline,
                    verification_examples=len(frames) if start == 0 else 0, repeat_max_abs_error=error))
            r = read(folder/'receipt.json')
            if r['inference_plan_sha256'] != sha(out/'inference_plan.json') or r['frames'] != frames or r['size'] != size or any(sha(folder/n) != h for n, h in r['arrays'].items()):
                raise ValueError('Native-frame cache identity differs')
            for n in names:
                a = np.load(folder/(n+'.npy'), allow_pickle=False); expected = (len(frames), 768) if n == 'cls' else (len(frames), 12, 768)
                if a.shape != expected or not np.isfinite(a).all() or not np.allclose(np.linalg.norm(a, axis=-1), 1., atol=1e-5):
                    raise ValueError('Cached feature shape/norm differs')
                parts[n].append(a)
            manifest.append(dict(folder=str(folder.relative_to(cache)), receipt_sha256=sha(folder/'receipt.json')))
            if start % 128 == 0 or start+len(frames) == len(plan['frames']):
                print(dict(size=size, frames=start+len(frames), total=len(plan['frames']), encoder_examples_this_run=new), flush=True)
        bank[size] = {n: np.concatenate(p) for n, p in parts.items()}; manifests[str(size)] = manifest
        firsts.append(read(cache/str(size)/'00000/receipt.json'))
    values = window_features(bank[448]['cls'], bank[448]['tiles'], plan['windows'])
    indices = np.asarray([w['frames'] for w in plan['windows']], np.int64)
    values['dino_224_window'] = normalize(bank[224]['cls'][indices].mean(1))
    for name, a in values.items(): save_array(out/(name+'.npy'), a)
    verify(plan['protected'])
    write(out/'feature_receipt.json', dict(inference_plan_sha256=sha(out/'inference_plan.json'), cache=manifests,
        arrays={n+'.npy': sha(out/(n+'.npy')) for n in values},
        original_encoder_examples=2*len(plan['frames']), verification_encoder_examples=sum(f['verification_examples'] for f in firsts),
        repeat_max_abs_error=max(f['repeat_max_abs_error'] for f in firsts), input_occurrences=9056, encoder_updates=0, optimizer_steps=0, label_inputs=False))
    print(dict(complete=True, encoder_examples_this_run=new, encoder_updates=0), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--root', type=Path, default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--output', type=Path, required=True); p.add_argument('--action', choices=('download', 'prepare', 'infer'), required=True)
    a = p.parse_args(); {'download': lambda: download(a.output), 'prepare': lambda: prepare(a.root, a.output), 'infer': lambda: infer(a.output)}[a.action]()
