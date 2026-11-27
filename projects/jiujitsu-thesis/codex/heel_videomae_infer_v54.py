"""Frozen public VideoMAE inference with resumable batch identities."""
import argparse
import inspect
import os
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_hook_rgb_probe_v1 import save_array
from heel_videomae_prepare_v54 import order,VARIANTS,MODEL_SHA
from heel_videomae_checkpoint_v54 import bias_names


def tensor(task,variant,mean,std):
    import torch
    from torchvision.transforms import functional as F,InterpolationMode
    selected={}
    for i in sorted(set(order(variant))):
        f=task['frames'][i]
        if sha(Path(f['image']))!=f['image_sha256']:raise ValueError('Native RGB changed')
        with Image.open(f['image']) as im:
            if im.size!=(640,360):raise ValueError('Native letterboxed scene shape differs')
            pixels=np.asarray(im.convert('RGB')).copy()
        x=torch.from_numpy(pixels).permute(2,0,1)
        x=F.resize(x,[126,224],interpolation=InterpolationMode.BILINEAR,antialias=True)
        x=F.normalize(F.convert_image_dtype(x,torch.float32),mean,std)
        selected[i]=torch.nn.functional.pad(x,(0,0,49,49),value=0)
    result=torch.stack([selected[i] for i in order(variant)])
    if result.shape!=(16,3,224,224) or not torch.isfinite(result).all():raise ValueError('Video input contract differs')
    return result


def infer(out):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
    import torch,torchvision
    plan=read(out/'method_plan.json')
    for p,h in plan['protected'].items():
        if sha(Path(p))!=h:raise ValueError('Protected native input changed')
    for n,h in plan['code_sha256'].items():
        if sha(Path(__file__).with_name(n))!=h:raise ValueError('Sealed inference code changed')
    runtime=Path(plan['runtime'])
    if sha(runtime/'transformers/models/videomae/modeling_videomae.py')!=plan['runtime_video_code_sha256']:raise ValueError('Existing model implementation changed')
    if sha(out/plan['model'])!=MODEL_SHA or sha(out/'model/receipt.json')!=plan['model_receipt_sha256']:raise ValueError('Public model changed')
    for n,h in read(out/'model/receipt.json')['file_sha256'].items():
        if sha(out/'model'/n)!=h:raise ValueError('Model metadata changed')
    sys.path.insert(0,str(runtime))
    import transformers
    from transformers import VideoMAEConfig,VideoMAEForVideoClassification
    torch.set_num_threads(4);torch.manual_seed(2700);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if not torch.cuda.is_available():raise ValueError('Configured GPU runtime required')
    config=VideoMAEConfig.from_json_file(out/'model/config.json');config._attn_implementation='sdpa'
    if (config.hidden_size,config.num_frames,config.num_labels)!=(768,16,174) or not config.use_mean_pooling:
        raise ValueError('Expected official SSv2 architecture differs')
    model=VideoMAEForVideoClassification(config)
    state,mapping=bias_names(torch.load(out/plan['model'],map_location='cpu',weights_only=True))
    model.load_state_dict(state,strict=True)
    model.eval().requires_grad_(False).cuda()
    processor=read(out/'model/preprocessor_config.json');mean=processor['image_mean'];std=processor['image_std']
    identity=dict(method_sha256=sha(out/'method_plan.json'),torch=torch.__version__,torchvision=torchvision.__version__,
        transformers=transformers.__version__,numpy=np.__version__,device=torch.cuda.get_device_name(),batch_size=2,fp32=True,
        model_module_sha256=sha(Path(inspect.getmodule(VideoMAEForVideoClassification).__file__)),mean=mean,std=std,
        encoder_updates=0,semantic_predictions=0,label_inputs=False,attention='torch sdpa',tf32=False,
        value_preserving_bias_rename=mapping,checkpoint_strictly_loaded=True)
    write(out/'inference_plan.json',identity);cache=out/'cache';cache.mkdir(exist_ok=True)
    def encode(batch):
        with torch.inference_mode():
            hidden=model.videomae(pixel_values=batch).last_hidden_state
            pooled=model.fc_norm(hidden.mean(1))
            raw=pooled.cpu().numpy()
        if raw.shape!=(len(batch),768) or not np.isfinite(raw).all() or (np.linalg.norm(raw,axis=1)==0).any():raise ValueError('Feature shape/norm differs')
        return (raw/np.linalg.norm(raw,axis=1,keepdims=True)).astype(np.float32)
    new=0;records={}
    for variant in VARIANTS:
        parts=[];manifest=[];repeat_error=None;verified=0
        for start in range(0,len(plan['tasks']),2):
            tasks=plan['tasks'][start:start+2];path=cache/(variant+'_'+str(start).zfill(4)+'.npy');meta_path=path.with_suffix('.json')
            if not meta_path.exists():
                batch=torch.stack([tensor(t,variant,mean,std) for t in tasks]).cuda()
                torch.cuda.synchronize();begin=time.perf_counter();features=encode(batch);torch.cuda.synchronize()
                elapsed=time.perf_counter()-begin;new+=len(tasks)
                if start==0:
                    repeated=encode(batch);new+=len(tasks);verified=len(tasks);repeat_error=float(np.abs(repeated-features).max())
                    if repeat_error>1e-5:raise ValueError('Repeated GPU forward changed')
                save_array(path,features)
                write(meta_path,dict(inference_plan_sha256=sha(out/'inference_plan.json'),variant=variant,indices=[t['index'] for t in tasks],
                    keys=[t['key'] for t in tasks],array_sha256=sha(path),forward_s=elapsed,
                    verification_examples=verified if start==0 else 0,repeat_max_abs_error=repeat_error if start==0 else None))
            meta=read(meta_path)
            if meta['inference_plan_sha256']!=sha(out/'inference_plan.json') or meta['variant']!=variant or meta['keys']!=[t['key'] for t in tasks] or meta['indices']!=[t['index'] for t in tasks] or sha(path)!=meta['array_sha256']:
                raise ValueError('Cache identity changed')
            part=np.load(path,allow_pickle=False)
            if part.shape!=(len(tasks),768) or not np.isfinite(part).all():raise ValueError('Cache shape differs')
            parts.append(part);manifest.append(dict(array=path.name,sha256=sha(path),metadata_sha256=sha(meta_path)))
            if start==0:repeat_error=meta['repeat_max_abs_error'];verified=meta['verification_examples']
            if start%32==0 or start+len(tasks)==len(plan['tasks']):
                print(dict(variant=variant,windows=start+len(tasks),new_encoder_examples=new),flush=True)
        save_array(out/(variant+'.npy'),np.concatenate(parts))
        records[variant]=dict(array_sha256=sha(out/(variant+'.npy')),cache=manifest,windows=566,dimension=768,
            verification_examples=verified,repeat_max_abs_error=repeat_error)
    write(out/'feature_receipt.json',dict(inference_plan_sha256=sha(out/'inference_plan.json'),variants=records,
        original_encoder_examples=1132,verification_encoder_examples=4,total_encoder_examples=1136,
        encoder_updates=0,optimizer_steps=0,label_inputs=False,clinical_predictions=0))
    print(dict(complete=True,encoder_examples_this_run=new,encoder_updates=0),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();infer(a.output)
