"""Frozen VideoMAE on geometry-gated local video; exact fallback to existing global."""
import argparse
import os
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image
from heel_contact_views_v64 import check_plan
from heel_setup_geometry_probe_v1 import read, sha, write
from heel_hook_rgb_probe_v1 import save_array
from heel_videomae_checkpoint_v54 import bias_names
from heel_videomae_prepare_v54 import MODEL_SHA


def tensor(task, box, mean, std):
    import torch
    from torchvision.transforms import functional as F, InterpolationMode
    x0, y0, x1, y1 = box
    if not all(type(v) is int for v in box) or not 0 <= x0 < x1 <= 640 or not 0 <= y0 < y1 <= 360 or x1-x0 != y1-y0:
        raise ValueError('Native square ROI required')
    frames = []
    for f in task['frames']:
        if sha(Path(f['image'])) != f['image_sha256']: raise ValueError('Crop source changed')
        with Image.open(f['image']) as im:
            if im.size != (640, 360): raise ValueError('Native input shape differs')
            pixels = np.asarray(im.convert('RGB')).copy()
        x = torch.from_numpy(pixels[y0:y1, x0:x1].copy()).permute(2, 0, 1)
        x = F.resize(x, [224, 224], interpolation=InterpolationMode.BILINEAR, antialias=True)
        frames.append(F.normalize(F.convert_image_dtype(x, torch.float32), mean, std))
    result = torch.stack(frames)
    if result.shape != (16, 3, 224, 224) or not torch.isfinite(result).all(): raise ValueError('Crop tensor differs')
    return result


def representations(global_features, crop, mask):
    g = np.asarray(global_features, np.float32); c = np.asarray(crop, np.float32); mask = np.asarray(mask)
    if g.shape != (566, 768) or c.shape != g.shape or mask.shape != (566,) or mask.dtype != bool or not np.isfinite(c).all() or not np.isfinite(g).all():
        raise ValueError('Complete finite gated representations required')
    if not np.allclose(np.linalg.norm(g, axis=1), 1, atol=1e-5) or not np.allclose(np.linalg.norm(c, axis=1), 1, atol=1e-5): raise ValueError('Unit feature norms required')
    if not np.array_equal(c[~mask], g[~mask]): raise ValueError('Fallback crop must exactly equal global')
    fused = g.copy(); z = g[mask]+c[mask]
    norm = np.linalg.norm(z, axis=1, keepdims=True)
    if (norm <= 0).any(): raise ValueError('Nonzero fusion norm required')
    fused[mask] = z/norm
    return dict(global_baseline=g.copy(), contact_roi=c.copy(), global_plus_contact=fused)


def infer(out):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8'); os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    import torch, torchvision
    plan = check_plan(out); regions = read(out/'regions.json'); pose = read(out/'pose_receipt.json')
    if sha(out/'regions.json') != pose['regions_sha256'] or len(regions) != 566: raise ValueError('Sealed geometry differs')
    if sha(Path(plan['global_features'])) != plan['global_sha256']: raise ValueError('Global features changed')
    global_features = np.load(plan['global_features'], allow_pickle=False)
    crop = global_features.copy(); mask = np.asarray([r['available'] for r in regions], bool)
    selected = [r['index'] for r in regions if r['available']]
    if any(r['index'] != i or r['key'] != plan['tasks'][i]['key'] for i, r in enumerate(regions)): raise ValueError('Geometry window mapping differs')
    runtime = Path(plan['runtime']); folder = Path(plan['model_folder'])
    if sha(runtime/'transformers/models/videomae/modeling_videomae.py') != plan['runtime_video_code_sha256'] or sha(folder/'pytorch_model.bin') != MODEL_SHA:
        raise ValueError('Frozen VideoMAE changed')
    sys.path.insert(0, str(runtime))
    from transformers import VideoMAEConfig, VideoMAEForVideoClassification
    import transformers
    torch.set_num_threads(4); torch.manual_seed(2700); torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False; torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available(): raise ValueError('Configured GPU runtime required')
    processor = read(folder/'preprocessor_config.json'); mean = processor['image_mean']; std = processor['image_std']
    write(out/'inference_plan.json', dict(method_sha256=sha(out/'method_plan.json'), regions_sha256=sha(out/'regions.json'),
        torch=torch.__version__, torchvision=torchvision.__version__, transformers=transformers.__version__, numpy=np.__version__,
        device=torch.cuda.get_device_name(), batch_size=2, fp32=True, tf32=False, selected=selected,
        runtime_video_code_sha256=plan['runtime_video_code_sha256'], encoder_updates=0, label_inputs=False))
    cache = out/'crop_cache'; cache.mkdir(exist_ok=True); model = None; new = 0; repeat_error = 0.; repeats = 0
    for start in range(0, len(selected), 2):
        indices = selected[start:start+2]; path = cache/(f'{start:04d}.npy'); metadata = path.with_suffix('.json')
        if not metadata.exists():
            if model is None:
                config = VideoMAEConfig.from_json_file(folder/'config.json'); config._attn_implementation = 'sdpa'
                if (config.hidden_size, config.num_frames, config.num_labels) != (768, 16, 174) or not config.use_mean_pooling: raise ValueError('Expected SSv2 architecture differs')
                model = VideoMAEForVideoClassification(config)
                state, _ = bias_names(torch.load(folder/'pytorch_model.bin', map_location='cpu', weights_only=True))
                model.load_state_dict(state, strict=True); model.eval().requires_grad_(False).cuda()
            batch = torch.stack([tensor(plan['tasks'][i], regions[i]['bounds'], mean, std) for i in indices]).cuda()
            def encode():
                with torch.inference_mode():
                    raw = model.fc_norm(model.videomae(pixel_values=batch).last_hidden_state.mean(1)).cpu().numpy()
                norm = np.linalg.norm(raw, axis=1, keepdims=True)
                if not np.isfinite(raw).all() or (norm <= 0).any(): raise ValueError('Finite nonzero crop vectors required')
                return (raw/norm).astype(np.float32)
            torch.cuda.synchronize(); began = time.perf_counter(); values = encode(); torch.cuda.synchronize(); elapsed = time.perf_counter()-began
            new += len(indices); error = None; verification = 0
            if start == 0:
                repeated = encode(); new += len(indices); verification = len(indices); error = float(np.abs(values-repeated).max())
                if error > 1e-5: raise ValueError('Repeated crop forward differs')
            save_array(path, values)
            write(metadata, dict(inference_plan_sha256=sha(out/'inference_plan.json'), indices=indices, array_sha256=sha(path),
                forward_s=elapsed, verification_examples=verification, repeat_max_abs_error=error))
        r = read(metadata)
        if r['inference_plan_sha256'] != sha(out/'inference_plan.json') or r['indices'] != indices or r['array_sha256'] != sha(path): raise ValueError('Crop cache identity differs')
        values = np.load(path, allow_pickle=False)
        if values.shape != (len(indices), 768) or not np.isfinite(values).all(): raise ValueError('Crop feature shape differs')
        crop[indices] = values
        if start == 0: repeat_error = r['repeat_max_abs_error']; repeats = r['verification_examples']
        if start%32 == 0: print(dict(encoded_windows=start+len(indices), encoder_examples_this_run=new), flush=True)
    representations(global_features, crop, mask)
    save_array(out/'crop.npy', crop); save_array(out/'mask.npy', mask)
    write(out/'feature_receipt.json', dict(inference_plan_sha256=sha(out/'inference_plan.json'),
        crop_sha256=sha(out/'crop.npy'), mask_sha256=sha(out/'mask.npy'), regions_sha256=sha(out/'regions.json'),
        original_encoder_examples=len(selected), verification_examples=repeats, repeat_max_abs_error=repeat_error,
        total_encoder_examples=len(selected)+repeats, encoder_updates=0, contact_accuracy=None, ownership_accuracy=None,
        crop_cache={p.name: sha(p) for p in cache.iterdir() if p.is_file()}))
    print(dict(complete=True, encoder_examples_this_run=new, available_windows=len(selected), encoder_updates=0), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--output', type=Path, required=True); a = p.parse_args(); infer(a.output)
