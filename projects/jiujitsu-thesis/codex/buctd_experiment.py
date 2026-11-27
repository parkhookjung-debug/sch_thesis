"""Resumable official CTD architecture comparison on two-only fixed current crops."""
import argparse
import hashlib
import importlib.metadata
import os
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from recovery_probe import atomic_json, digest, read
from two_only_refine import load_packet, validate_dependency, image
from buctd_core import (COMMIT, WEIGHTS, BASE_ARMS, SETTINGS, verify_weight,
    vendor_api, condition_points, prepare_inputs, infer)

CODE = ('buctd_core.py', 'buctd_experiment.py', 'two_only_refine.py', 'recovery_probe.py')
EDGES = [(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),
         (11,13),(13,15),(12,14),(14,16)]


def source_contract(args):
    packet = load_packet(args.source, args.root)
    baseline_sha = validate_dependency(args.source/'baseline')
    if (args.vendor/'.git').exists():
        git = lambda *p:subprocess.check_output(['git', '-c', 'safe.directory='+str(args.vendor.resolve()), '-C', str(args.vendor), *p], text=True).strip()
        if git('rev-parse', 'HEAD') != COMMIT or git('status', '--porcelain', '--untracked-files=no'):
            raise ValueError('Changed official vendor')
        tracked = git('ls-files').splitlines()
        manifest = dict(commit=COMMIT, files={n:digest(args.vendor/n) for n in tracked})
    else:
        manifest = read(args.vendor/'vendor_manifest.json')
        if manifest['commit'] != COMMIT:
            raise ValueError('Changed vendor commit manifest')
        for n, sha in manifest['files'].items():
            if digest(args.vendor/n) != sha:
                raise ValueError('Changed installed vendor source')
    return packet, dict(packet_sha256=digest(args.source/'packet.json'), baseline_sha256=baseline_sha,
                        vendor=manifest, settings=SETTINGS,
                        code={n:digest(Path(__file__).with_name(n)) for n in CODE})


def checkpoint(folder, provenance):
    p = folder/'checkpoint.json'
    cp = read(p) if p.exists() else dict(provenance=provenance, completed=[], files={}, status='in_progress')
    if cp['provenance'] != provenance or cp['completed'] != list(range(len(cp['completed']))):
        raise ValueError('Changed run contract; use new output')
    for n, sha in cp['files'].items():
        if digest(folder/n) != sha:
            raise ValueError('Changed result')
    atomic_json(p, cp)
    return cp


def save(folder, cp, index, row, files):
    if index != len(cp['completed']):
        raise ValueError('Result not next prefix frame')
    name = f'frame_{index:03d}.json'
    atomic_json(folder/name, row)
    cp['files'].update({n:digest(folder/n) for n in [name, *files]})
    cp['completed'].append(index)
    cp['status'] = 'complete' if len(cp['completed']) == 42 else 'in_progress'
    atomic_json(folder/'checkpoint.json', cp)


def diagnosis(prediction, task):
    xy = np.asarray(prediction['xy'])
    inside = (xy[...,0] >= 0)&(xy[...,0] < 640)&(xy[...,1] >= 0)&(xy[...,1] < 360)
    upper = np.stack([np.asarray(s['current_rtmo']['xy'])[[0,5,6]] for s in task['slots']])
    own = np.linalg.norm(xy[:,[0,5,6]]-upper, axis=2).mean(1)
    rival = np.linalg.norm(xy[:,[0,5,6]]-upper[::-1], axis=2).mean(1)
    # This flags only gross anatomical inconsistency; it does not supply GT joints.
    near_head = sum(np.linalg.norm(xy[r,j]-xy[r,0]) < 20 for r in range(2) for j in (13,14))
    return dict(in_image_lower=int(inside[:,13:17].sum()),
        near_same_named_lower=int(((np.linalg.norm(xy[0,13:17]-xy[1,13:17],axis=1)<6)&inside[0,13:17]&inside[1,13:17]).sum()),
        knee_within_20px_predicted_head=int(near_head),
        upper_own_px=own.tolist(), upper_rival_px=rival.tolist(),
        own_upper_preference=int((own < rival).sum()), independent_accuracy=None)


def picture(rgb, row, pmpose, arch):
    arms = ('pmpose_no_mask', *row['conditions'])
    sheet = Image.new('RGB', (640*len(arms), 812), 'white')
    d = ImageDraw.Draw(sheet)
    for col, arm in enumerate(arms):
        pred = pmpose if arm == 'pmpose_no_mask' else row['conditions'][arm]
        xy = np.asarray(pred['xy'])
        for r in range(2):
            canvas = rgb.copy()
            color = (20,180,255) if r == 0 else (255,50,40)
            for a,b in EDGES:
                if all(0<=xy[r,j,0]<640 and 0<=xy[r,j,1]<360 for j in (a,b)):
                    cv2.line(canvas, tuple(xy[r,a].round().astype(int)), tuple(xy[r,b].round().astype(int)), color,2)
            for j in range(11,17):
                if 0<=xy[r,j,0]<640 and 0<=xy[r,j,1]<360:
                    cv2.circle(canvas, tuple(xy[r,j].round().astype(int)),4,(255,240,0),-1)
                    cv2.putText(canvas,str(j),tuple(xy[r,j].round().astype(int)),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1)
            y=r*406
            d.text((col*640+8,y+6),f"{row['clip']} f{row['frame']} T{row['track_ids'][r]} {arch}/{arm}",fill='black')
            d.text((col*640+8,y+20),'Model candidates only; not GT or risk-approved',fill='black')
            sheet.paste(Image.fromarray(canvas),(col*640,y+40))
    return sheet


def run(args):
    packet, source = source_contract(args)
    if args.stage == 'prepare':
        p=args.output/'source_contract.json'
        if p.exists() and read(p)!=source:
            raise ValueError('Changed source contract')
        atomic_json(p,source)
        print('Prepared 42 two-only observations; no model loaded',flush=True)
        return
    if read(args.output/'source_contract.json')!=source:
        raise ValueError('Changed prepared source')
    if args.stage=='report':
        report(args,packet)
        return
    model_path=args.models/WEIGHTS[args.architecture][0]
    sha=verify_weight(model_path,args.architecture)
    provenance=dict(source=source,architecture=args.architecture,model_sha256=sha,
        packages={n:importlib.metadata.version(n) for n in ('torch','torchvision','numpy','opencv-python','matplotlib','Pillow')},
        runtime_python={str(p.relative_to(args.runtime)):digest(p) for p in sorted(args.runtime.rglob('*.py'))},
        model_input_channels=6,
        precision='float32, TF32 off; cuDNN deterministic',
        modern_torchvision_resize_antialias=True,
        arms=list(BASE_ARMS)+(['rtmo_iter3'] if args.architecture=='coam' else []))
    folder=args.output/args.architecture
    cp=checkpoint(folder,provenance)
    if cp['status']=='complete':
        print('Verified complete; zero new model loads/forwards',flush=True)
        return
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    import torch
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    api=vendor_api(args.vendor,args.runtime,args.architecture)
    model=api[4].get_pose_net(api[0],is_train=False)
    weights=torch.load(model_path,map_location='cpu',weights_only=True)
    if not isinstance(weights,dict) or not weights or not all(isinstance(v,torch.Tensor) for v in weights.values()):
        raise ValueError('Expected official tensor-only state dictionary')
    model.load_state_dict(weights,strict=True)
    model=model.cuda().eval()
    count=[0]
    def count_forward(m,i,o):
        count[0]+=1
    hook=model.register_forward_hook(count_forward)
    limit=min(42,args.limit or 42)
    for i in range(len(cp['completed']),limit):
        task=packet['tasks'][i]
        row=dict(index=i,clip=task['clip'],frame=task['frame'],image_sha256=task['image_sha256'],
            boxes=[s['detector_box'] for s in task['slots']],track_ids=[s['track_id'] for s in task['slots']],
            conditions={},identity_verified=False,measurement_eligible=False,independent_accuracy=None,risk_warning=None)
        files=[]
        if not task['slots']:
            row['status']='no_current_pair_withheld'
        else:
            frame_start_count=count[0]
            pmpose=read(args.source/'baseline'/f'frame_{i:03d}.json')['conditions']['no_mask']
            rgb=cv2.cvtColor(image(task),cv2.COLOR_BGR2RGB)
            for arm in BASE_ARMS:
                xy,valid=condition_points(task,arm,pmpose)
                inp=prepare_inputs(rgb,np.asarray(row['boxes']),xy,valid,api,args.architecture)
                before=count[0]
                pred=infer(model,inp,api)
                if count[0]-before!=pred['model_forwards']:
                    raise ValueError('Forward count mismatch')
                pred.update(condition_xy=xy.tolist(),condition_valid=valid.tolist(),
                    condition_tensor_sha256=[hashlib.sha256(x[3:].tobytes()).hexdigest() for x in inp[0]],
                    rgb_tensor_sha256=[hashlib.sha256(x[:3].tobytes()).hexdigest() for x in inp[0]])
                pred['diagnostics']=diagnosis(pred,task)
                row['conditions'][arm]=pred
            if args.architecture=='coam':
                previous=row['conditions']['rtmo_all']
                iterations=[]
                for step in (2,3):
                    xy=np.asarray(previous['xy'])
                    peaks=np.asarray(previous['heatmap_peak'])
                    valid=(peaks>0)&(xy[...,0]>=0)&(xy[...,0]<640)&(xy[...,1]>=0)&(xy[...,1]<360)
                    inp=prepare_inputs(rgb,np.asarray(row['boxes']),xy,valid,api,args.architecture)
                    before=count[0]
                    pred=infer(model,inp,api)
                    if count[0]-before!=2:
                        raise ValueError('Iteration forward budget exceeded')
                    pred.update(condition_xy=xy.tolist(),condition_valid=valid.tolist(),
                        condition_tensor_sha256=[hashlib.sha256(x[3:].tobytes()).hexdigest() for x in inp[0]],
                        rgb_tensor_sha256=[hashlib.sha256(x[:3].tobytes()).hexdigest() for x in inp[0]])
                    pred['diagnostics']=diagnosis(pred,task)
                    iterations.append(pred)
                    previous=pred
                row['conditions']['rtmo_iter3']=dict(previous,iterations=iterations,
                    total_model_forwards=6,total_model_seconds=row['conditions']['rtmo_all']['model_seconds']+sum(p['model_seconds'] for p in iterations))
            if i%21 in (2,10,18):
                n=f'compare_{i:03d}.jpg'
                picture(rgb,row,pmpose,args.architecture).save(folder/n,quality=95)
                files.append(n)
            row['actual_model_forwards']=count[0]-frame_start_count
        save(folder,cp,i,row,files)
        print(f"{args.architecture} {i+1}/42 {task['clip']} f{task['frame']}",flush=True)
    hook.remove()


def report(args,packet):
    summary=dict(independent_accuracy=None,training_updates=0,risk_warning=None,models={})
    for arch in WEIGHTS:
        folder=args.output/arch
        cp=read(folder/'checkpoint.json')
        checkpoint(folder,cp['provenance'])
        if cp['status']!='complete':
            raise ValueError('Incomplete architecture')
        model_summary={}
        for clip in ('gym_seated','gym_inverted'):
            rows=[read(folder/f'frame_{t["index"]:03d}.json') for t in packet['tasks'] if t['clip']==clip]
            model_summary[clip]={}
            for arm in cp['provenance']['arms']:
                values=[r['conditions'][arm] for r in rows if r['conditions']]
                model_summary[clip][arm]=dict(target_slots=2*len(values),
                    in_image_lower=sum(v['diagnostics']['in_image_lower'] for v in values),
                    near_same_named_lower=sum(v['diagnostics']['near_same_named_lower'] for v in values),
                    knee_near_head=sum(v['diagnostics']['knee_within_20px_predicted_head'] for v in values),
                    median_own_upper_px=float(np.median([x for v in values for x in v['diagnostics']['upper_own_px']])),
                    own_upper_preference=sum(v['diagnostics']['own_upper_preference'] for v in values),
                    median_gpu_model_seconds=float(np.median([v.get('total_model_seconds',v['model_seconds']) for v in values])))
        summary['models'][arch]=dict(conditions=model_summary,checkpoint_sha256=digest(folder/'checkpoint.json'),
            actual_model_forwards=sum(read(folder/f'frame_{i:03d}.json').get('actual_model_forwards',0) for i in range(42)))
    atomic_json(args.output/'summary.json',summary)
    print(summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['prepare','infer','report'],required=True)
    p.add_argument('--architecture',choices=list(WEIGHTS),default='coam')
    p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--source',type=Path,default=Path('D:/Assign/JIUJITSU/data/derived/two_athlete/two_only_refine_v1'))
    p.add_argument('--vendor',type=Path,default=Path('output/vendor_buctd_v1'))
    p.add_argument('--runtime',type=Path,default=Path('output/runtime_buctd_v1'))
    p.add_argument('--models',type=Path,default=Path('output/models_buctd_v1'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--limit',type=int)
    args=p.parse_args()
    if args.limit is not None and not 1<=args.limit<=42:
        p.error('limit must be 1..42')
    folder=args.output/args.architecture if args.stage=='infer' else args.output
    folder.mkdir(parents=True,exist_ok=True)
    lock=folder/'.running.lock'
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    try:
        os.close(fd)
        run(args)
    finally:
        lock.unlink()
