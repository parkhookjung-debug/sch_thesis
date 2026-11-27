"""Frozen Torchvision RAFT-Small bidirectional flow on sampled single-camera pairs."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import time

import cv2
import numpy as np
import torch
import torchvision
from torchvision.models.optical_flow import raft_small, Raft_Small_Weights
from torchvision.utils import flow_to_image
from PIL import Image, ImageDraw

from recovery_probe import read, digest, atomic_json
from environment_pose_probe import read_image

URL='https://download.pytorch.org/models/raft_small_C_T_V2-01064c6d.pth'


def run(a):
    common=a.root/'data/derived/two_athlete'
    planpath=common/'upper_sequence_frames_v1/sequence_plan.json'
    plan=read(planpath);review=read(a.review)
    if not torch.cuda.is_available():raise ValueError('CUDA required for this fixed experiment')
    modelpath=common/'models/raft_small_ct_v2/raft_small_C_T_V2-01064c6d.pth'
    modelpath.parent.mkdir(parents=True,exist_ok=True)
    if not modelpath.exists():
        temporary=modelpath.with_suffix('.download')
        torch.hub.download_url_to_file(URL,str(temporary),hash_prefix='01064c6d',progress=False)
        temporary.replace(modelpath)
    modelhash=digest(modelpath)
    if not modelhash.startswith('01064c6d'):raise ValueError('Official model hash prefix mismatch')
    pairs=[]
    for clip in plan['clips']:
        cuts=review['clips'][clip['name']]['cut_before_frames']
        for index in range(1,len(clip['observations'])):
            old,new=[clip['observations'][i]['task'] for i in (index-1,index)]
            if any(old['frame']<cut<=new['frame'] for cut in cuts):continue
            pairs.append(dict(key=f'{clip["name"]}_{index:02d}',clip=clip['name'],from_index=index-1,to_index=index,
                              previous=old,current=new))
    code_names=('raft_flow_probe.py','raft_flow_prior.py','environment_pose_probe.py','recovery_probe.py')
    contract=dict(plan_sha256=digest(planpath),review_sha256=digest(a.review),model_sha256=modelhash,
                  model_url=URL,weights='Raft_Small_Weights.C_T_V2',input='RGB uint8 -> official [-1,1] transforms; original 640x360, no resize',
                  torch_version=torch.__version__,torchvision_version=torchvision.__version__,opencv_version=cv2.__version__,
                  numpy_version=np.__version__,model_source_sha256=digest(Path(torchvision.__file__).parent/'models/optical_flow/raft.py'),
                  device=torch.cuda.get_device_name(0),precision='float32',flow_updates=12,directions='forward/backward batch2',
                  code={n:digest(Path(__file__).parent/n) for n in code_names},pairs=pairs)
    a.output.mkdir(parents=True,exist_ok=True);cp=a.output/'checkpoint.json'
    if cp.exists():
        state=read(cp)
        if state['contract']!=contract:raise ValueError('Changed flow contract')
        for name,sha in state['files'].items():
            if digest(a.output/name)!=sha:raise ValueError('Changed flow artifact')
        if state['status']=='complete':print('Completed RAFT cache verified; no inference.');return
    else:
        if any(a.output.iterdir()):raise ValueError('Nonempty output without checkpoint')
        state=dict(contract=contract,completed={},files={},status='in_progress')
        for n in code_names:
            shutil.copyfile(Path(__file__).parent/n,a.output/n);state['files'][n]=digest(a.output/n)
        atomic_json(cp,state)
    model=raft_small(weights=None).eval().to('cuda')
    model.load_state_dict(torch.load(modelpath,map_location='cpu',weights_only=True),strict=True)
    transforms=Raft_Small_Weights.C_T_V2.transforms()
    for task in {t['image']:t for p in pairs for t in (p['previous'],p['current'])}.values():
        if digest(Path(task['image']))!=task['image_sha256']:raise ValueError('Changed input image')
    def infer(previous,current):
        tensors=[torch.from_numpy(np.ascontiguousarray(cv2.cvtColor(f,cv2.COLOR_BGR2RGB))).permute(2,0,1) for f in (previous,current)]
        if tensors[0].shape!=tensors[1].shape or tensors[0].shape[1]%8 or tensors[0].shape[2]%8:raise ValueError('Invalid RAFT input')
        first,second=transforms(torch.stack(tensors),torch.stack(tensors[::-1]))
        return model(first.to('cuda'),second.to('cuda'),num_flow_updates=12)[-1]
    first=pairs[0];old=read_image(first['previous']['image']);new=read_image(first['current']['image'])
    with torch.inference_mode():
        for _ in range(3):infer(old,new)
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        for p in pairs:
            if p['key'] in state['completed']:continue
            previous=read_image(p['previous']['image']);current=read_image(p['current']['image'])
            torch.cuda.synchronize();start=time.perf_counter()
            result=infer(previous,current).cpu();torch.cuda.synchronize()
            elapsed=(time.perf_counter()-start)*1000
            fields=result.permute(0,2,3,1).numpy()
            if not np.isfinite(fields).all():raise ValueError('Nonfinite flow')
            name=p['key']+'.npz';temporary=a.output/(name+'.tmp')
            with temporary.open('wb') as handle:
                np.savez_compressed(handle,forward=fields[0],backward=fields[1]);handle.flush();os.fsync(handle.fileno())
            temporary.replace(a.output/name)
            record=dict(clip=p['clip'],from_index=p['from_index'],to_index=p['to_index'],file=name,sha256=digest(a.output/name),
                        from_frame=p['previous']['frame'],to_frame=p['current']['frame'],elapsed_ms=elapsed,
                        from_gray_sha256=hashlib.sha256(cv2.cvtColor(previous,cv2.COLOR_BGR2GRAY).tobytes()).hexdigest(),
                        to_gray_sha256=hashlib.sha256(cv2.cvtColor(current,cv2.COLOR_BGR2GRAY).tobytes()).hexdigest())
            state['completed'][p['key']]=record;state['files'][name]=record['sha256']
            if p['to_index']==10:
                panel=Image.new('RGB',(1280,410),'white')
                panel.paste(Image.fromarray(cv2.cvtColor(current,cv2.COLOR_BGR2RGB)),(0,40))
                panel.paste(Image.fromarray(flow_to_image(result[0]).permute(1,2,0).numpy()),(640,40))
                d=ImageDraw.Draw(panel);d.text((8,5),f'RAFT-Small | {p["clip"]} f{record["from_frame"]} -> f{record["to_frame"]}',fill='black')
                d.text((8,23),'RGB frame / forward flow (colors = displacement, NOT person identity or visibility)',fill='black')
                panel.save(a.output/(p['clip']+'_example.png'));state['files'][p['clip']+'_example.png']=digest(a.output/(p['clip']+'_example.png'))
            atomic_json(cp,state)
            if p['to_index']%5==0:print(p['clip'],p['to_index'],f'{elapsed:.1f}ms batch2',flush=True)
    timings=[r['elapsed_ms'] for r in state['completed'].values()]
    atomic_json(a.output/'summary.json',dict(pairs=len(pairs),direction_examples=len(pairs)*2,
                 model_calls=len(pairs),warmup_calls_per_process=3,median_batch_ms=float(np.median(timings)),
                 p95_batch_ms=float(np.percentile(timings,95)),torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                 accuracy=None,visibility_estimated=False,training_steps=0,
                 scope='Bidirectional GPU flow batch incl preprocessing/transfer/copy; excludes pose/tracking/render/save/camera'))
    state['files']['summary.json']=digest(a.output/'summary.json');state['status']='complete';atomic_json(cp,state)
    print(read(a.output/'summary.json'),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','review','output'):p.add_argument('--'+name,type=Path,required=True)
    run(p.parse_args())
