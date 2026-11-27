"""Fixed overlapping local video views; no pose or label-dependent crop choice."""
import argparse
import inspect
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
from heel_hook_rgb_probe_v1 import save_array
from heel_setup_geometry_probe_v1 import read, sha, write
from heel_videomae_checkpoint_v54 import bias_names
from heel_videomae_prepare_v54 import MODEL_SHA

VIEWS = ('left', 'center', 'right')
BOXES = ((0, 0, 360, 360), (140, 0, 500, 360), (280, 0, 640, 360))
METHOD = dict(schema='heel-local-views-v57', views=list(VIEWS), boxes=[list(b) for b in BOXES],
    native_frame_size=[640, 360], input_size=[224, 224], frames=16, dimension=768,
    local_linear_scale_vs_full_scene=224/126, selection='fixed for every clip; no pose, labels, tracking, or held answers',
    overlap=True, vertical_crop=False, resize='bilinear antialias, official image mean/std, no padding',
    temporal_sampling='same native v54 16-frame schedule, offline future context',
    encoder='same frozen SSv2 VideoMAE and fc_norm; unit-normalized 768D features',
    inference_examples=1698, repeat_examples=6, encoder_updates=0, label_inputs=False,
    not_new_source_pixels=True, athlete_owner_validated=False, clinical_predictions=0,
    inspiration='https://github.com/MCG-NJU/VideoMAE/blob/main/FINETUNE.md',
    official_reproduction=False)


def verify(protected):
    if any(sha(Path(p)) != digest for p, digest in protected.items()):
        raise ValueError('Protected native input or model changed')


def crop_pixels(pixels, view):
    if view not in VIEWS or pixels.shape != (360, 640, 3):
        raise ValueError('Known local view and native RGB shape required')
    x0, y0, x1, y1 = BOXES[VIEWS.index(view)]
    return pixels[y0:y1, x0:x1].copy()


def normalize_rows(x):
    x = np.asarray(x, np.float32)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError('Finite two-dimensional features required')
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if (norm <= 0).any():
        raise ValueError('Nonzero feature norm required')
    return (x/norm).astype(np.float32)


def representations(global_features, local):
    g = np.asarray(global_features, np.float32); local = np.asarray(local, np.float32)
    if g.ndim != 2 or g.shape[1] != 768 or local.shape != (len(g), 3, 768):
        raise ValueError('Matched 768D global and three-view features required')
    if not np.isfinite(local).all() or not np.allclose(np.linalg.norm(local, axis=-1), 1, atol=1e-5) or not np.allclose(np.linalg.norm(g, axis=-1), 1, atol=1e-5):
        raise ValueError('Finite unit-normalized inputs required')
    mean = normalize_rows(local.mean(1))
    return dict(global_baseline=g.copy(), center_only=local[:, 1].copy(),
        three_view_mean=mean, global_plus_local=normalize_rows(g+mean))


def prepare(root, out):
    from heel_local_compare_v57 import PROTOCOL
    source = root/'data/derived/two_athlete/heel_videomae_v54/features'
    previous = read(source/'method_plan.json')
    if len(previous['tasks']) != 566:
        raise ValueError('Complete frozen sample scope required')
    protected = dict(previous['protected'])
    for p in (source/'method_plan.json', source/'model/receipt.json'):
        protected[str(p)] = sha(p)
    for name, digest in read(source/'model/receipt.json')['file_sha256'].items():
        protected[str(source/'model'/name)] = digest
    verify(protected)
    out.mkdir(parents=True, exist_ok=True)
    write(out/'comparison_protocol.json', PROTOCOL)
    write(out/'method_plan.json', dict(method=METHOD, tasks=previous['tasks'], protected=protected,
        runtime=previous['runtime'], runtime_video_code_sha256=previous['runtime_video_code_sha256'],
        model_folder=str(source/'model'), model_sha256=MODEL_SHA,
        comparison_protocol_sha256=sha(out/'comparison_protocol.json'),
        code_sha256={n: sha(Path(__file__).with_name(n)) for n in ('heel_local_views_v57.py', 'heel_local_compare_v57.py', 'heel_videomae_checkpoint_v54.py')}))
    print(dict(prepared=True, windows=566, views=3, encoder_examples_expected=1704, label_inputs=False), flush=True)


def tensor(task, view, mean, std):
    import torch
    from torchvision.transforms import functional as F, InterpolationMode
    frames = []
    for f in task['frames']:
        if sha(Path(f['image'])) != f['image_sha256']:
            raise ValueError('Native RGB changed')
        with Image.open(f['image']) as im:
            pixels = np.asarray(im.convert('RGB')).copy()
        x = torch.from_numpy(crop_pixels(pixels, view)).permute(2, 0, 1)
        x = F.resize(x, [224, 224], interpolation=InterpolationMode.BILINEAR, antialias=True)
        frames.append(F.normalize(F.convert_image_dtype(x, torch.float32), mean, std))
    result = torch.stack(frames)
    if result.shape != (16, 3, 224, 224) or not torch.isfinite(result).all():
        raise ValueError('Local video input contract differs')
    return result


def infer(out):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('HF_HUB_OFFLINE', '1'); os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    import torch, torchvision
    plan = read(out/'method_plan.json')
    if plan['method'] != METHOD:
        raise ValueError('Frozen view method changed')
    if sha(out/'comparison_protocol.json') != plan['comparison_protocol_sha256']:
        raise ValueError('Pre-feature comparison protocol changed')
    verify(plan['protected'])
    for name, digest in plan['code_sha256'].items():
        if sha(Path(__file__).with_name(name)) != digest:
            raise ValueError('Sealed feature code changed')
    runtime = Path(plan['runtime'])
    if sha(runtime/'transformers/models/videomae/modeling_videomae.py') != plan['runtime_video_code_sha256']:
        raise ValueError('Model implementation changed')
    folder = Path(plan['model_folder'])
    if sha(folder/'pytorch_model.bin') != MODEL_SHA:
        raise ValueError('Pinned model changed')
    sys.path.insert(0, str(runtime))
    import transformers
    from transformers import VideoMAEConfig, VideoMAEForVideoClassification
    if not torch.cuda.is_available():
        raise ValueError('Configured GPU runtime required')
    torch.set_num_threads(4); torch.manual_seed(2700); torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    config = VideoMAEConfig.from_json_file(folder/'config.json'); config._attn_implementation = 'sdpa'
    if (config.hidden_size, config.num_frames, config.num_labels) != (768, 16, 174) or not config.use_mean_pooling:
        raise ValueError('Pinned SSv2 architecture differs')
    model = VideoMAEForVideoClassification(config)
    state, mapping = bias_names(torch.load(folder/'pytorch_model.bin', map_location='cpu', weights_only=True))
    model.load_state_dict(state, strict=True); model.eval().requires_grad_(False).cuda()
    processor = read(folder/'preprocessor_config.json')
    mean, std = processor['image_mean'], processor['image_std']
    write(out/'inference_plan.json', dict(method_sha256=sha(out/'method_plan.json'), torch=torch.__version__,
        torchvision=torchvision.__version__, transformers=transformers.__version__, numpy=np.__version__,
        device=torch.cuda.get_device_name(), batch_size=2, fp32=True, tf32=False, attention='torch sdpa',
        model_module_sha256=sha(Path(inspect.getmodule(VideoMAEForVideoClassification).__file__)),
        value_preserving_bias_rename=mapping, checkpoint_strictly_loaded=True, mean=mean, std=std,
        encoder_updates=0, label_inputs=False))
    cache = out/'cache'; cache.mkdir(exist_ok=True)
    def encode(batch):
        with torch.inference_mode():
            hidden = model.videomae(pixel_values=batch).last_hidden_state
            return normalize_rows(model.fc_norm(hidden.mean(1)).cpu().numpy())
    new = 0; records = {}; all_views = []
    for view in VIEWS:
        parts = []; manifest = []
        for start in range(0, len(plan['tasks']), 2):
            tasks = plan['tasks'][start:start+2]
            path = cache/(view+'_'+str(start).zfill(4)+'.npy'); meta_path = path.with_suffix('.json')
            if not meta_path.exists():
                begin = time.perf_counter()
                batch = torch.stack([tensor(t, view, mean, std) for t in tasks]).cuda()
                torch.cuda.synchronize(); forward_start = time.perf_counter()
                features = encode(batch); torch.cuda.synchronize()
                elapsed = time.perf_counter()-forward_start; pipeline = time.perf_counter()-begin
                new += len(tasks); error = None
                if start == 0:
                    repeated = encode(batch); new += len(tasks)
                    error = float(np.abs(repeated-features).max())
                    if error > 1e-5: raise ValueError('Repeated GPU forward differs')
                save_array(path, features)
                write(meta_path, dict(inference_plan_sha256=sha(out/'inference_plan.json'), view=view,
                    indices=[t['index'] for t in tasks], keys=[t['key'] for t in tasks], array_sha256=sha(path),
                    forward_s=elapsed, pipeline_s=pipeline, verification_examples=len(tasks) if start == 0 else 0,
                    repeat_max_abs_error=error))
            meta = read(meta_path)
            if meta['inference_plan_sha256'] != sha(out/'inference_plan.json') or meta['view'] != view or meta['indices'] != [t['index'] for t in tasks] or meta['keys'] != [t['key'] for t in tasks] or sha(path) != meta['array_sha256']:
                raise ValueError('Cache row identity differs')
            a = np.load(path, allow_pickle=False)
            if a.shape != (len(tasks), 768) or not np.isfinite(a).all() or not np.allclose(np.linalg.norm(a, axis=1), 1, atol=1e-5):
                raise ValueError('Cached feature shape or norm differs')
            parts.append(a); manifest.append(dict(array=path.name, sha256=sha(path), metadata_sha256=sha(meta_path)))
            if start % 64 == 0 or start+len(tasks) == len(plan['tasks']):
                print(dict(view=view, windows=start+len(tasks), encoder_examples_this_run=new), flush=True)
        features = np.concatenate(parts); save_array(out/(view+'.npy'), features); all_views.append(features)
        first = read(cache/(view+'_0000.json'))
        records[view] = dict(array_sha256=sha(out/(view+'.npy')), cache=manifest,
            repeat_max_abs_error=first['repeat_max_abs_error'], verification_examples=first['verification_examples'])
    save_array(out/'local.npy', np.stack(all_views, axis=1))
    verify(plan['protected'])
    write(out/'feature_receipt.json', dict(inference_plan_sha256=sha(out/'inference_plan.json'),
        views=records, array_sha256=sha(out/'local.npy'), original_encoder_examples=1698,
        verification_encoder_examples=6, total_encoder_examples=1704, encoder_updates=0,
        label_inputs=False, optimizer_steps=0, clinical_predictions=0))
    print(dict(complete=True, encoder_examples_this_run=new, encoder_updates=0), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--root', type=Path, default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--output', type=Path, required=True); p.add_argument('--action', choices=('prepare', 'infer'), required=True)
    a = p.parse_args(); prepare(a.root, a.output) if a.action == 'prepare' else infer(a.output)
