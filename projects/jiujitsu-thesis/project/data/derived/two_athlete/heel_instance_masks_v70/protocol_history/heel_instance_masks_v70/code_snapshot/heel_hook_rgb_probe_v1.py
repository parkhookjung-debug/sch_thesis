"""Frozen R3D-18 RGB views/order control and masked pose input preparation."""
import argparse
import functools
import inspect
import json
import os
from pathlib import Path
import shutil
import time
import numpy as np
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_hook_rgb_features_v1 import ARMS,SETTINGS,selected_indices,permutation,pose_window


def save_array(path,array):
    if path.exists():
        previous=np.load(path,allow_pickle=False)
        if previous.dtype!=array.dtype or not np.array_equal(previous,array):raise ValueError('Frozen array differs')
        return
    with path.open('xb') as f:np.save(f,array,allow_pickle=False)


def source_inputs(inputs,root):
    receipt=read(inputs/'receipt.json')
    for name,digest in receipt['files'].items():
        file=(inputs/name).resolve()
        if not file.is_relative_to(inputs.resolve()) or sha(file)!=digest:raise ValueError('Changed input '+name)
    rows=read(inputs/'rgb_index.json');windows=read(inputs/'windows.json')
    pose_cache={p['key']:read(inputs/'pose_cache'/f"{p['key']}.json") for p in read(inputs/'pose_index.json')}
    comparison=root/'data/derived/two_athlete/heel_setup_pair_expansion_v1/heel_setup_pair_comparison_v1'
    old_receipt=read(comparison/'receipt.json')
    if sha(comparison/'samples.json')!=old_receipt['artifacts']['samples.json']:raise ValueError('Changed associations')
    if sha(comparison/'receipt.json')!=receipt['prior_comparison_receipt_sha256']:raise ValueError('Different associations')
    associations={r['task']['key']:r['variant'] for r in read(comparison/'samples.json') if r['clip']=='tonon_reviewed'}
    return rows,windows,pose_cache,associations


def preprocessor(frames,weights):
    import torch
    from torchvision.transforms import functional as F,InterpolationMode
    official=weights.transforms()(frames)
    height,width=frames.shape[-2:];scale=112/max(height,width)
    h,w=round(height*scale),round(width*scale)
    full=F.resize(frames,[h,w],interpolation=InterpolationMode.BILINEAR,antialias=False)
    full=F.normalize(F.convert_image_dtype(full,torch.float32),weights.transforms().mean,weights.transforms().std)
    left,top=(112-w)//2,(112-h)//2
    full=torch.nn.functional.pad(full,(left,112-w-left,top,112-h-top),value=0).permute(1,0,2,3)
    shuffled=full[:,permutation()]
    batch=torch.stack((official,full,shuffled))
    if batch.shape!=(3,3,16,112,112) or not torch.isfinite(batch).all():raise ValueError('RGB transform contract')
    return batch


def run(args):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    import cv2
    import torch
    import torchvision
    from torchvision.models.video import r3d_18,R3D_18_Weights
    from torchvision.transforms import _presets,functional
    rows,windows,cache,associations=source_inputs(args.inputs,args.root)
    metadata=read(args.model/'receipt.json');model_path=args.model/'r3d_18-b3b3357e.pth'
    if metadata['url']!=R3D_18_Weights.KINETICS400_V1.url or sha(model_path)!=metadata['sha256'] or not metadata['sha256'].startswith('b3b3357e'):
        raise ValueError('Unverified model')
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(20261005);torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    output=args.output;output.mkdir(parents=True,exist_ok=True);(output/'cache').mkdir(exist_ok=True)
    files={n:Path(__file__).with_name(n) for n in ('heel_hook_rgb_probe_v1.py','heel_hook_rgb_features_v1.py','upper_duplicate_v1.py')}
    prior=read(args.inputs/'deployment_receipt.json')['prior_heads_and_weights_unchanged']
    protected={p:sha(Path(p)) for p in prior}
    frozen=dict(input_receipt_sha256=sha(args.inputs/'receipt.json'),source_packet_id=read(args.inputs/'receipt.json')['source_packet_id'],
         model_sha256=metadata['sha256'],model_url=metadata['url'],settings=SETTINGS,arms=list(ARMS),
         feature_kind='512D avgpool before classifier; classifier removed',
         torch=torch.__version__,torchvision=torchvision.__version__,numpy=np.__version__,opencv=cv2.__version__,
         device=device,device_name=torch.cuda.get_device_name() if device=='cuda' else 'CPU',fp32=True,
         official_transform=repr(R3D_18_Weights.KINETICS400_V1.transforms()),
         experimental_transform='aspect-preserving resize into 112x112; normalized zero padding; same official mean/std',
         model_source_hashes={str(p):sha(Path(p)) for p in (inspect.getsourcefile(r3d_18),inspect.getsourcefile(_presets.VideoClassification),inspect.getsourcefile(functional.center_crop))},
         code_hashes={n:sha(p) for n,p in files.items()},protected_before=protected,
         selection_before_new_rgb_outputs=True,development_only=True,source_permission=read(args.inputs/'summary.json')['permission'],
         training_steps=0,event_model_trained=False)
    write(output/'inference_plan.json',frozen);plan_digest=sha(output/'inference_plan.json')
    (output/'code').mkdir(exist_ok=True)
    for name,path in files.items():
        target=output/'code'/name
        if target.exists() and sha(target)!=sha(path):raise ValueError('Code snapshot changed')
        if not target.exists():shutil.copyfile(path,target)
    model=None;new_examples=0;timings=[];features=[];quality=[];pose_sequences=[];pose_masks=[];pose_vectors=[];manifest=[]
    start_wall=time.perf_counter()
    @functools.lru_cache(maxsize=64)
    def image(index):
        path=args.inputs/rows[index]['rgb_file']
        if sha(path)!=rows[index]['rgb_sha256']:raise ValueError('RGB frame changed')
        frame=cv2.imdecode(np.fromfile(str(path),np.uint8),cv2.IMREAD_COLOR)
        if frame is None or frame.shape!=(360,640,3):raise ValueError('RGB image contract')
        return cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    for ordinal,window in enumerate(windows):
        indices=selected_indices(window);path=output/'cache'/f"{window['key']}.npz"
        if not path.exists():
            if model is None:
                model=r3d_18(weights=None)
                state=torch.load(model_path,map_location='cpu',weights_only=True)
                model.load_state_dict(state,strict=True);del state
                model.fc=torch.nn.Identity();model.eval().requires_grad_(False);model.to(device)
                if device=='cuda':torch.cuda.reset_peak_memory_stats()
            begin=time.perf_counter()
            tensor=torch.from_numpy(np.stack([image(i) for i in indices])).permute(0,3,1,2)
            batch=preprocessor(tensor,R3D_18_Weights.KINETICS400_V1).to(device)
            if device=='cuda':torch.cuda.synchronize()
            inference_start=time.perf_counter()
            with torch.inference_mode():array=model(batch).detach().cpu().numpy()
            if device=='cuda':torch.cuda.synchronize()
            end=time.perf_counter()
            if array.shape!=(3,512) or not np.isfinite(array).all() or np.any(np.linalg.norm(array,axis=1)<=0):raise ValueError('Feature contract')
            info=dict(key=window['key'],window=window,selected_native_indices=indices,plan_sha256=plan_digest,
                 model_examples=3,inference_batch_s=end-inference_start,decode_preprocess_and_inference_s=end-begin)
            temporary=path.with_suffix('.partial')
            with temporary.open('wb') as f:
                np.savez_compressed(f,features=array,metadata=np.array(json.dumps(info,sort_keys=True)));f.flush();os.fsync(f.fileno())
            os.replace(temporary,path);new_examples+=3
        with np.load(path,allow_pickle=False) as cached:
            array=cached['features'];info=json.loads(str(cached['metadata']))
        if info['plan_sha256']!=plan_digest or info['window']!=window or info['selected_native_indices']!=indices or array.shape!=(3,512) or not np.isfinite(array).all():
            raise ValueError('Cache provenance differs')
        p=pose_window(window,rows,cache,associations)
        features.append(array);quality.append(dict(key=window['key'],**p['quality']))
        pose_sequences.append(p['sequence']);pose_masks.append(p['mask']);pose_vectors.append(p['vector'])
        timings.append(info);manifest.append(dict(key=window['key'],sha256=sha(path)))
        if (ordinal+1)%10==0:print(f'RGB windows {ordinal+1}/{len(windows)}; new model examples {new_examples}',flush=True)
    arrays={'rgb_features.npy':np.stack(features),'pose_sequences.npy':np.stack(pose_sequences),
            'pose_masks.npy':np.stack(pose_masks),'pose_vectors.npy':np.stack(pose_vectors)}
    for name,array in arrays.items():save_array(output/name,array)
    write(output/'pose_quality.json',quality);write(output/'window_index.json',windows)
    verified_repeat=None
    if model is not None:
        first=selected_indices(windows[0]);batch=preprocessor(torch.from_numpy(np.stack([image(i) for i in first])).permute(0,3,1,2),R3D_18_Weights.KINETICS400_V1).to(device)
        with torch.inference_mode():repeat=model(batch).cpu().numpy()
        verified_repeat=float(np.max(np.abs(repeat-features[0])))
        if verified_repeat>1e-5:raise ValueError('Same input repeat differs beyond frozen tolerance')
        new_examples+=3
    for p,digest in protected.items():
        if sha(Path(p))!=digest:raise ValueError('Protected head or model changed')
    if not (output/'inference_receipt.json').exists():
        write(output/'inference_receipt.json',dict(plan_sha256=plan_digest,cache=manifest,windows=len(windows),
          feature_examples=len(windows)*3,verification_examples=3,new_model_examples=new_examples,
          repeat_max_abs_error=verified_repeat,inference_batch_total_s=sum(t['inference_batch_s'] for t in timings),
          timing_includes_first_batch=True,extraction_wall_s=time.perf_counter()-start_wall,
          timing_scope='feature extraction/decode/preprocess/model setup, excluding download and input preflight; not end-to-end event latency',
          cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated() if device=='cuda' and model is not None else None,
          arrays={n:sha(output/n) for n in arrays},pose_quality_sha256=sha(output/'pose_quality.json'),
          window_index_sha256=sha(output/'window_index.json'),training_steps=0,semantic_event_detections=0,protected_unchanged=protected))
    else:
        previous=read(output/'inference_receipt.json')
        if previous['cache']!=manifest or previous['arrays']!={n:sha(output/n) for n in arrays}:raise ValueError('Completed result changed')
    print(dict(windows=len(windows),new_model_examples_this_run=new_examples,semantic_events=0,training_steps=0))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--inputs',type=Path,required=True);p.add_argument('--model',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);lock=a.output/'.running.lock'
    with lock.open('x') as f:f.write(str(os.getpid()))
    try:run(a)
    finally:lock.unlink()
