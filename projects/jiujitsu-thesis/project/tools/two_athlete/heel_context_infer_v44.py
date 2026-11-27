"""Frozen RGB encoding of geometry crops; preserve exact global fallbacks."""
import argparse
from pathlib import Path
import os

import numpy as np
from PIL import Image

from heel_context_prepare_v44 import crop_key,valid_box
from heel_frame_infer_v27 import frame_transform
from heel_hook_rgb_probe_v1 import save_array
from heel_setup_geometry_probe_v1 import read,sha,write


def run(out):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    import torch,torchvision
    from torchvision.models import resnet18,ResNet18_Weights
    plan=read(out/'method_plan.json');pose=read(out/'pose_receipt.json');regions=read(out/'regions.json')
    if pose['method_plan_sha256']!=sha(out/'method_plan.json') or pose['regions_sha256']!=sha(out/'regions.json'):
        raise ValueError('Sealed geometry differs')
    for name,h in plan['code_sha256'].items():
        if sha(Path(__file__).with_name(name))!=h:raise ValueError('Sealed code differs')
    if any(sha(Path(p))!=h for p,h in plan['protected'].items()):raise ValueError('Protected native input differs')
    if sha(Path(plan['encoder_model']))!=plan['encoder_sha256']:raise ValueError('Frozen encoder differs')
    weights=ResNet18_Weights.IMAGENET1K_V1
    if read(Path(plan['encoder_model']).parent/'receipt.json')['url']!=weights.url:
        raise ValueError('Official encoder provenance differs')
    jobs={};unit_keys={}
    for task,r in zip(plan['tasks'],regions):
        if r['index']!=task['index'] or r['key']!=task['key'] or sha(out/r['pose_file'])!=r['pose_sha256']:
            raise ValueError('Exact unit/region mapping required')
        if not r['effective_crop']:continue
        keys=[]
        for row in task['frames']:
            key=crop_key(row['image_sha256'],r['bounds']);keys.append(key)
            jobs.setdefault(key,dict(key=key,image=row['image'],image_sha256=row['image_sha256'],bounds=r['bounds']))
        unit_keys[str(task['index'])]=keys
    ordered=list(jobs.values())
    torch.manual_seed(2700);torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    device='cuda' if torch.cuda.is_available() else 'cpu'
    frozen=dict(method_sha256=sha(out/'method_plan.json'),regions_sha256=sha(out/'regions.json'),
        encoder_sha256=plan['encoder_sha256'],torch=torch.__version__,torchvision=torchvision.__version__,
        numpy=np.__version__,device=device,jobs=ordered,unit_crop_keys=unit_keys,batch_size=32,
        encoder_frozen=True,training_steps=0,label_inputs=False,
        transform='exact integer native crop -> v27 letterbox224 official mean/std, NOT official center crop')
    write(out/'crop_inference_plan.json',frozen)
    cache=out/'crop_feature_cache';cache.mkdir(exist_ok=True)
    model=None;parts=[];manifest=[];new=0;first_batch=None;repeat=None
    for start in range(0,len(ordered),32):
        rows=ordered[start:start+32];path=cache/(str(start).zfill(5)+'.npy')
        meta_path=cache/(str(start).zfill(5)+'.json')
        if not meta_path.exists():
            if model is None:
                model=resnet18(weights=None);model.load_state_dict(torch.load(plan['encoder_model'],map_location='cpu',weights_only=True),strict=True)
                model.fc=torch.nn.Identity();model.eval().requires_grad_(False).to(device)
            pixels=[]
            for row in rows:
                if sha(Path(row['image']))!=row['image_sha256']:raise ValueError('Native crop source differs')
                with Image.open(row['image']) as im:
                    if im.size!=(640,360):raise ValueError('Source dimensions differ')
                    a=np.asarray(im.convert('RGB').crop(valid_box(row['bounds']))).copy()
                pixels.append(frame_transform(torch.from_numpy(a).permute(2,0,1),weights))
            batch=torch.stack(pixels).to(device)
            with torch.inference_mode():raw=model(batch).cpu().numpy()
            if raw.shape!=(len(rows),512) or not np.isfinite(raw).all() or np.any(np.linalg.norm(raw,axis=1)==0):
                raise ValueError('Crop encoder contract differs')
            features=(raw/np.linalg.norm(raw,axis=1,keepdims=True)).astype(np.float32)
            save_array(path,features)
            write(meta_path,dict(plan_sha256=sha(out/'crop_inference_plan.json'),keys=[r['key'] for r in rows],array_sha256=sha(path)))
            new+=len(rows)
            if start==0:first_batch=batch;first_raw=raw
        metadata=read(meta_path)
        if metadata['plan_sha256']!=sha(out/'crop_inference_plan.json') or metadata['keys']!=[r['key'] for r in rows] or metadata['array_sha256']!=sha(path):
            raise ValueError('Crop checkpoint differs')
        parts.append(np.load(path,allow_pickle=False));manifest.append(dict(array=str(path.relative_to(out)),sha256=sha(path),metadata_sha256=sha(meta_path)))
        if start%128==0 or start+len(rows)==len(ordered):print(dict(encoded_crops=start+len(rows),new_encoder_examples=new),flush=True)
    lookup={r['key']:i for i,r in enumerate(ordered)}
    all_features=np.concatenate(parts) if parts else np.empty((0,512),dtype=np.float32)
    single=np.zeros((len(regions),512),dtype=np.float32);temporal=np.zeros_like(single)
    mask=np.zeros(len(regions),dtype=bool)
    for j,r in enumerate(regions):
        if not r['effective_crop']:continue
        rows=[lookup[k] for k in unit_keys[str(r['index'])]]
        single[j]=all_features[rows[8]];temporal[j]=all_features[rows].mean(axis=0);mask[j]=True
    for name,a in [('crop_single.npy',single),('crop_temporal.npy',temporal),('crop_mask.npy',mask)]:save_array(out/name,a)
    verification=0
    if first_batch is not None:
        with torch.inference_mode():check=model(first_batch).cpu().numpy()
        repeat=float(np.max(np.abs(check-first_raw)));verification=len(first_batch)
        if repeat>1e-5:raise ValueError('Same-batch encoder replay differs')
    path=out/'crop_feature_receipt.json'
    receipt=dict(plan_sha256=sha(out/'crop_inference_plan.json'),regions_sha256=sha(out/'regions.json'),
        unique_crops=len(ordered),effective_crop_units=int(mask.sum()),cache=manifest,
        arrays={n:sha(out/n) for n in ('crop_single.npy','crop_temporal.npy','crop_mask.npy')},
        actual_encoder_examples=new+verification,verification_examples=verification,repeat_max_abs_error=repeat,
        encoder_updates=0,optimizer_steps=0,semantic_predictions=0)
    if path.exists():
        old=read(path)
        if old['cache']!=manifest or old['arrays']!=receipt['arrays']:raise ValueError('Frozen feature receipt differs')
    else:write(path,receipt)
    print(dict(complete=True,new_encoder_examples_this_run=new+verification,crop_units=int(mask.sum())),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.output)
