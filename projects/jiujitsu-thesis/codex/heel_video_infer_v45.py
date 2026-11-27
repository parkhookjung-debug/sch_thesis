"""Resumable frozen full-scene 3D CNN and multiscale video Transformer inference."""
import argparse
import inspect
from pathlib import Path
import os
import time

import numpy as np
from PIL import Image

from heel_hook_rgb_probe_v1 import save_array
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_video_prepare_v45 import frame_order


def clip_tensor(task,variant,weights,side):
    import torch
    from torchvision.transforms import functional as F,InterpolationMode
    unique={}
    for index in sorted(set(frame_order(variant))):
        row=task['frames'][index]
        if sha(Path(row['image']))!=row['image_sha256']:raise ValueError('Native RGB differs')
        with Image.open(row['image']) as im:
            if im.size!=(640,360):raise ValueError('Native scene dimensions differ')
            pixels=np.asarray(im.convert('RGB')).copy()
        frame=torch.from_numpy(pixels).permute(2,0,1)
        h,w=frame.shape[-2:];scale=side/max(h,w);nh,nw=round(h*scale),round(w*scale)
        frame=F.resize(frame,[nh,nw],interpolation=InterpolationMode.BILINEAR,antialias=True)
        transform=weights.transforms()
        frame=F.normalize(F.convert_image_dtype(frame,torch.float32),transform.mean,transform.std)
        left,top=(side-nw)//2,(side-nh)//2
        unique[index]=torch.nn.functional.pad(frame,(left,side-nw-left,top,side-nh-top),value=0)
    result=torch.stack([unique[i] for i in frame_order(variant)],dim=1)
    if result.shape!=(3,16,side,side) or not torch.isfinite(result).all():raise ValueError('Video tensor contract differs')
    return result


def infer(out):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    import torch,torchvision
    from torchvision.models.video import r3d_18,mvit_v2_s,R3D_18_Weights,MViT_V2_S_Weights
    plan=read(out/'method_plan.json')
    for p,h in plan['protected'].items():
        if sha(Path(p))!=h:raise ValueError('Prior input changed')
    for n,h in plan['code_sha256'].items():
        if sha(Path(__file__).with_name(n))!=h:raise ValueError('Sealed video code differs')
    if sha(out/plan['mvit_model'])!=plan['mvit_sha256'] or sha(Path(plan['r3d_model']))!=plan['r3d_sha256']:
        raise ValueError('Pretrained model changed')
    torch.manual_seed(2700);torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if device!='cuda':raise ValueError('Use the configured GPU video environment')
    variants=('r3d_ordered','mvit_ordered','mvit_reversed','mvit_static_center')
    frozen=dict(method_sha256=sha(out/'method_plan.json'),torch=torch.__version__,torchvision=torchvision.__version__,
        numpy=np.__version__,device=device,device_name=torch.cuda.get_device_name(),batch_size=2,fp32=True,
        encoder_frozen=True,training_steps=0,label_inputs=False,variants=list(variants),
        encoder_source_sha256={name:sha(Path(inspect.getmodule(builder).__file__))
            for name,builder in [('r3d_18',r3d_18),('mvit_v2_s',mvit_v2_s)]},
        transform=plan['settings']['transform'])
    write(out/'inference_plan.json',frozen)
    model=None;current=None;receipts={};new=0
    cache=out/'video_feature_cache';cache.mkdir(exist_ok=True)
    for variant in variants:
        kind='r3d' if variant=='r3d_ordered' else 'mvit'
        dim,side=(512,112) if kind=='r3d' else (768,224)
        weights=R3D_18_Weights.KINETICS400_V1 if kind=='r3d' else MViT_V2_S_Weights.KINETICS400_V1
        parts=[];manifest=[];repeat_error=None;verification=0;first=None
        for start in range(0,len(plan['tasks']),2):
            tasks=plan['tasks'][start:start+2];path=cache/(variant+'_'+str(start).zfill(4)+'.npy');meta_path=path.with_suffix('.json')
            if not meta_path.exists():
                if current!=kind:
                    if model is not None:del model;torch.cuda.empty_cache()
                    model=r3d_18(weights=None) if kind=='r3d' else mvit_v2_s(weights=None)
                    model.load_state_dict(torch.load(plan['r3d_model'] if kind=='r3d' else out/plan['mvit_model'],map_location='cpu',weights_only=True),strict=True)
                    if kind=='r3d':model.fc=torch.nn.Identity()
                    else:model.head=torch.nn.Identity()
                    model.eval().requires_grad_(False).to(device);current=kind
                batch=torch.stack([clip_tensor(t,variant,weights,side) for t in tasks]).to(device)
                torch.cuda.synchronize();begin=time.perf_counter()
                with torch.inference_mode():raw=model(batch).cpu().numpy()
                torch.cuda.synchronize();elapsed=time.perf_counter()-begin
                if raw.shape!=(len(tasks),dim) or not np.isfinite(raw).all() or np.any(np.linalg.norm(raw,axis=1)==0):
                    raise ValueError('Frozen video feature contract differs')
                normalized=(raw/np.linalg.norm(raw,axis=1,keepdims=True)).astype(np.float32)
                save_array(path,normalized)
                write(meta_path,dict(plan_sha256=sha(out/'inference_plan.json'),variant=variant,
                    indices=[t['index'] for t in tasks],keys=[t['key'] for t in tasks],array_sha256=sha(path),forward_s=elapsed))
                new+=len(tasks)
                if start==0:first=(batch,raw)
            metadata=read(meta_path)
            if metadata['plan_sha256']!=sha(out/'inference_plan.json') or metadata['variant']!=variant or metadata['keys']!=[t['key'] for t in tasks] or metadata['array_sha256']!=sha(path):
                raise ValueError('Video checkpoint identity differs')
            a=np.load(path,allow_pickle=False)
            if a.shape!=(len(tasks),dim):raise ValueError('Video cache shape differs')
            parts.append(a);manifest.append(dict(array=path.name,sha256=sha(path),metadata_sha256=sha(meta_path)))
            if start%32==0 or start+len(tasks)==len(plan['tasks']):
                print(dict(variant=variant,clips=start+len(tasks),new_encoder_examples=new),flush=True)
        save_array(out/(variant+'.npy'),np.concatenate(parts))
        if first is not None:
            with torch.inference_mode():check=model(first[0]).cpu().numpy()
            repeat_error=float(np.max(np.abs(check-first[1])));verification=len(first[0]);new+=verification
            if repeat_error>1e-5:raise ValueError('Same-batch video replay differs')
        receipts[variant]=dict(clips=len(plan['tasks']),feature_dim=dim,cache=manifest,array_sha256=sha(out/(variant+'.npy')),
            verification_examples=verification,repeat_max_abs_error=repeat_error)
    record=dict(inference_plan_sha256=sha(out/'inference_plan.json'),variants=receipts,
        original_encoder_examples=864,actual_encoder_examples=new,encoder_updates=0,optimizer_steps=0,
        label_inputs=False,semantic_predictions=0)
    path=out/'feature_receipt.json'
    if path.exists():
        old=read(path)
        if any(old['variants'][v]['cache']!=receipts[v]['cache'] or old['variants'][v]['array_sha256']!=receipts[v]['array_sha256'] for v in variants):
            raise ValueError('Frozen video receipt differs')
    else:write(path,record)
    print(dict(complete=True,encoder_examples_this_run=new,encoder_updates=0),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();infer(a.output)
