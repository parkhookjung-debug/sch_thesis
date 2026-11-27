"""One frozen 2D encoder pass per distinct sampled RGB frame; no labels."""
import argparse
import functools
import inspect
import json
import os
from pathlib import Path
import time
import numpy as np
from PIL import Image
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_hook_rgb_probe_v1 import save_array


def frame_transform(frame,weights):
    import torch
    from torchvision.transforms import functional as F,InterpolationMode
    h,w=frame.shape[-2:];scale=224/max(h,w);nh,nw=round(h*scale),round(w*scale)
    x=F.resize(frame,[nh,nw],interpolation=InterpolationMode.BILINEAR,antialias=True)
    transform=weights.transforms()
    x=F.normalize(F.convert_image_dtype(x,torch.float32),transform.mean,transform.std)
    left,top=(224-nw)//2,(224-nh)//2
    return torch.nn.functional.pad(x,(left,224-nw-left,top,224-nh-top),value=0)


def infer(output):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    import torch,torchvision
    from torchvision.models import resnet18,ResNet18_Weights
    plan=read(output/'data_plan.json');weights=ResNet18_Weights.IMAGENET1K_V1
    model_path=output/plan['model_path']
    if sha(model_path)!=plan['model_sha256'] or read(model_path.parent/'receipt.json')['url']!=weights.url:raise ValueError('Official frame model changed')
    for path,h in plan['protected'].items():
        if sha(Path(path))!=h:raise ValueError('Original input metadata changed')
    for row in plan['frames']:
        if sha(Path(row['image']))!=row['image_sha256']:raise ValueError('Original RGB changed')
    torch.manual_seed(2700);torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    device='cuda' if torch.cuda.is_available() else 'cpu'
    frozen=dict(data_plan_sha256=sha(output/'data_plan.json'),model_sha256=sha(model_path),
        torch=torch.__version__,torchvision=torchvision.__version__,numpy=np.__version__,device=device,
        device_name=torch.cuda.get_device_name() if device=='cuda' else 'CPU',fp32=True,encoder_frozen=True,
        encoder_source_sha256=sha(Path(inspect.getsourcefile(resnet18))),code_sha256=sha(Path(__file__)),
        transform='full RGB frame letterbox224x224, official mean/std, antialias=True; NOT official center-crop preprocessing',
        batch_size=32,label_inputs=False,training_steps=0)
    write(output/'inference_plan.json',frozen);digest=sha(output/'inference_plan.json')
    cache=output/'feature_cache';cache.mkdir(exist_ok=True);rows=plan['frames'];model=None;new=0;parts=[];manifest=[]
    @functools.lru_cache(maxsize=64)
    def pixels(index):
        r=rows[index];path=Path(r['image'])
        if sha(path)!=r['image_sha256']:raise ValueError('Sampled native RGB changed')
        with Image.open(path) as image:a=np.asarray(image.convert('RGB')).copy()
        if a.shape!=(360,640,3):raise ValueError('Full source frame dimensions differ')
        return torch.from_numpy(a).permute(2,0,1)
    first_batch=None
    for start in range(0,len(rows),32):
        indices=list(range(start,min(start+32,len(rows))));path=cache/(str(start).zfill(5)+'.npz')
        if not path.exists():
            if model is None:
                model=resnet18(weights=None);state=torch.load(model_path,map_location='cpu',weights_only=True)
                model.load_state_dict(state,strict=True);model.fc=torch.nn.Identity();model.eval().requires_grad_(False).to(device)
            batch=torch.stack([frame_transform(pixels(i),weights) for i in indices]).to(device)
            if device=='cuda':torch.cuda.synchronize()
            begin=time.perf_counter()
            with torch.inference_mode():features=model(batch).cpu().numpy()
            if device=='cuda':torch.cuda.synchronize()
            if features.shape!=(len(indices),512) or not np.isfinite(features).all() or np.any(np.linalg.norm(features,axis=1)==0):raise ValueError('Frame feature contract')
            meta=dict(indices=indices,frame_hashes=[rows[i]['image_sha256'] for i in indices],
                plan_sha256=digest,model_examples=len(indices),forward_s=time.perf_counter()-begin)
            partial=path.with_suffix('.partial')
            with partial.open('wb') as f:np.savez_compressed(f,features=features,metadata=np.array(json.dumps(meta,sort_keys=True)));f.flush();os.fsync(f.fileno())
            os.replace(partial,path);new+=len(indices)
            if start==0:first_batch=batch
        with np.load(path,allow_pickle=False) as data:features=data['features'];meta=json.loads(str(data['metadata']))
        if meta['plan_sha256']!=digest or meta['indices']!=indices or meta['frame_hashes']!=[rows[i]['image_sha256'] for i in indices] or features.shape!=(len(indices),512):raise ValueError('Cache contract differs')
        parts.append(features);manifest.append(dict(file='feature_cache/'+path.name,sha256=sha(path),examples=len(indices)))
        print(dict(encoded_frames=start+len(indices),new_encoder_examples=new),flush=True)
    raw=np.concatenate(parts);unit=raw/np.linalg.norm(raw,axis=1,keepdims=True)
    save_array(output/'frame_features_raw.npy',raw.astype(np.float32));save_array(output/'frame_features.npy',unit.astype(np.float32))
    repeat_error=None;repeat_examples=0
    if model is not None and first_batch is not None:
        with torch.inference_mode():repeat=model(first_batch).cpu().numpy()
        repeat_error=float(np.max(np.abs(repeat-parts[0])));repeat_examples=len(first_batch);new+=repeat_examples
        if repeat_error>1e-5:raise ValueError('Identical frame batch replay differs')
    receipt=output/'feature_receipt.json'
    record=dict(plan_sha256=digest,frames=len(rows),feature_dim=512,cache=manifest,
        arrays={n:sha(output/n) for n in ('frame_features.npy','frame_features_raw.npy')},
        original_encoder_examples=sum(m['examples'] for m in manifest),verification_examples=repeat_examples,
        actual_encoder_examples=new,repeat_max_abs_error=repeat_error,new_semantic_predictions=0,
        encoder_training_steps=0,real_head_optimizer_steps=0,clinical_results=None)
    if receipt.exists():
        old=read(receipt)
        if old['cache']!=manifest or old['arrays']!=record['arrays']:raise ValueError('Completed feature cache changed')
    else:write(receipt,record)
    print(dict(new_encoder_examples_this_run=new,feature_frames=len(rows),real_training_steps=0))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    lock=a.output/'.inference.lock'
    with lock.open('x') as f:f.write(str(os.getpid()))
    try:infer(a.output)
    finally:lock.unlink(missing_ok=True)
