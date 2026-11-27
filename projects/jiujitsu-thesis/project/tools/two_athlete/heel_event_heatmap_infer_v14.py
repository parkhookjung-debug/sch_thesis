"""Capture full official own-torso maps; immutable resumable receipt pairs."""
import argparse
import os
from pathlib import Path
import numpy as np
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_event_condition_infer_v13 import BASE,VENDOR,RUNTIME
from heel_event_condition_v13 import conditions,ARCHITECTURES
from heel_event_heatmap_v14 import SETTINGS
from buctd_core import vendor_api,prepare_inputs,infer,FLIP_PAIRS

SOURCE = BASE/'heel_event_condition_v13'
CODE = ('heel_event_heatmap_v14.py','heel_event_heatmap_infer_v14.py')


def prepare(phase):
    phase.mkdir(parents=True,exist_ok=True)
    prior=read(SOURCE/'inference/plan.json')
    protected=dict(prior['protected'])
    for p in sorted(SOURCE.rglob('*')):
        if p.is_file():protected[str(p)]=sha(p)
    write(phase/'plan.json',dict(tasks=prior['tasks'],models=prior['models'],protected=protected,
        settings=SETTINGS,architectures=list(ARCHITECTURES),condition='own_torso',
        code_sha256={n:sha(Path(__file__).parent/n) for n in CODE},
        prior_plan_sha256=sha(SOURCE/'inference/plan.json'),
        frame_selection='all 61 prior selected frames; no result-driven subset',
        independent_accuracy=None,training_steps=0,measurements_enabled=False,production_alerts=0))


def capture(phase):
    prepare(phase)
    plan=read(phase/'plan.json')
    for p,h in plan['protected'].items():
        if sha(Path(p))!=h:raise ValueError('Protected prior artifact changed')
    for n,h in plan['code_sha256'].items():
        if sha(Path(__file__).parent/n)!=h:raise ValueError('Sealed extraction code changed')
    total=0;receipt=[]
    pending=any(not (phase/'maps'/a/(e['task']['key']+'.json')).exists()
                for a in ARCHITECTURES for e in plan['tasks'])
    if pending:
        os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
        import torch
        import cv2
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        torch.manual_seed(1317)
        write(phase/'runtime.json',dict(torch=torch.__version__,numpy=np.__version__,opencv=cv2.__version__,
              device=torch.cuda.get_device_name(0),tf32=False,dtype='float32',training_steps=0))
    for arch in ARCHITECTURES:
        folder=phase/'maps'/arch;folder.mkdir(parents=True,exist_ok=True)
        model=api=None
        for i,e in enumerate(plan['tasks']):
            t=e['task'];path=folder/(t['key']+'.json');npz=folder/(t['key']+'.npz')
            if not path.exists():
                if npz.exists():raise ValueError('Incomplete map capture; preserve and inspect, do not infer twice silently')
                if model is None:
                    api=vendor_api(VENDOR,RUNTIME,arch)
                    model=api[4].get_pose_net(api[0],is_train=False)
                    state=torch.load(plan['models'][arch]['path'],map_location='cpu',weights_only=True)
                    if not isinstance(state,dict) or not all(isinstance(v,torch.Tensor) for v in state.values()):
                        raise ValueError('Original tensor-only checkpoint required')
                    model.load_state_dict(state,strict=True);model=model.cuda().eval()
                if sha(Path(t['image']))!=t['image_sha256']:raise ValueError('Image changed')
                bgr=cv2.imdecode(np.fromfile(t['image'],np.uint8),cv2.IMREAD_COLOR)
                if bgr is None or bgr.shape!=(360,640,3):raise ValueError('Source RGB contract')
                xy,valid=conditions(e['people'],'own_torso')
                inputs=prepare_inputs(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),np.array([e['shared_box']]*2),xy,valid,api,arch)
                raw=[]
                hook=model.register_forward_hook(lambda m,inp,out:raw.append(out.detach().cpu().numpy().copy()))
                try:prediction=infer(model,inputs,api)
                finally:hook.remove()
                if len(raw)!=2 or any(r.shape!=(2,17,96,72) for r in raw):raise ValueError('Actual paired forwards')
                flipped=api[2].flip_back(raw[1].copy(),FLIP_PAIRS).copy()
                flipped[:,:,:,1:]=flipped[:,:,:,0:-1].copy()
                averaged=(raw[0]+flipped)*np.float32(.5)
                affines=np.array([api[2].get_affine_transform(c,s,0,[72,96],inv=1) for c,s in zip(inputs[1],inputs[2])])
                decoded,_=api[3](api[0],averaged.copy(),inputs[1],inputs[2])
                if not np.array_equal(decoded,np.asarray(prediction['xy'])):raise ValueError('Saved map official decode mismatch')
                old=read(SOURCE/'inference/cache'/arch/(t['key']+'_own_torso.json'))
                if prediction['input_sha256']!=old['prediction']['input_sha256']:raise ValueError('Prior inputs changed')
                np.savez_compressed(npz,averaged=averaged,affines=affines,centers=inputs[1],scales=inputs[2])
                write(path,dict(task=t,architecture=arch,arm='own_torso',prediction=prediction,
                    npz_sha256=sha(npz),plan_sha256=sha(phase/'plan.json'),new_model_forwards=len(raw),
                    prior_coordinate_repeat_exact=prediction['xy']==old['prediction']['xy'],
                    prior_max_coordinate_delta_px=float(np.abs(decoded-np.asarray(old['prediction']['xy'])).max()),
                    original_input_repeat_exact=True,official_saved_map_decode_exact=True,training_steps=0))
                total+=len(raw)
            r=read(path)
            if r['task']!=t or r['architecture']!=arch or r['plan_sha256']!=sha(phase/'plan.json') or sha(npz)!=r['npz_sha256']:
                raise ValueError('Map receipt mismatch')
            receipt.append(dict(architecture=arch,key=t['key'],json_sha256=sha(path),npz_sha256=sha(npz)))
            if (i+1)%10==0 or i+1==len(plan['tasks']):print(f'{arch}: {i+1}/61; new paired forwards {total}',flush=True)
        if model is not None:
            del model;torch.cuda.empty_cache()
    write(phase/'capture_receipt.json',dict(maps=receipt,actual_original_forwards=len(receipt)*2,
          actual_original_person_examples=len(receipt)*4,training_steps=0,plan_sha256=sha(phase/'plan.json')))
    print(dict(new_paired_model_forwards_this_run=total,full_maps=len(receipt)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',type=Path,required=True);p.add_argument('--prepare-only',action='store_true')
    args=p.parse_args()
    if args.prepare_only:prepare(args.phase)
    else:
        args.phase.mkdir(parents=True,exist_ok=True);lock=args.phase/'.running.lock'
        with lock.open('x') as f:f.write('full-map capture')
        try:capture(args.phase)
        finally:lock.unlink()
