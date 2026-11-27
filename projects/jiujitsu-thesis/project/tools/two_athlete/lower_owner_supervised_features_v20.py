"""Fresh frozen RGB encoder inputs never contain human point coordinates."""
import argparse
from pathlib import Path
import os
import hashlib
import numpy as np
import cv2
import torch
from heel_setup_geometry_probe_v1 import read,sha,write
from lower_owner_supervised_prepare_v20 import verify,PARTIAL
from lower_owner_supervised_v20 import ARMS,evidence
from heel_event_condition_v13 import conditions,shared_box
from buctd_core import vendor_api,prepare_inputs
from bjj_head_train import save_state


def extract(phase):
    plan=verify(phase);folder=phase/'features';folder.mkdir(exist_ok=True);api=model=None;new=0;records=[]
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';torch.set_num_threads(4);cv2.setNumThreads(1)
    for r in plan['records']:
        path=folder/(r['key']+'.pt');metadata=folder/(r['key']+'.json')
        if not metadata.exists():
            if path.exists():raise ValueError('Unregistered feature tensor; inspect before replacing')
            if model is None:
                if not torch.cuda.is_available():raise RuntimeError('Frozen RGB feature extraction requires local GPU')
                torch.manual_seed(10031);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
                torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
                api=vendor_api(Path(plan['vendor']),Path(plan['runtime']),'prenet')
                model=api[4].get_pose_net(api[0],is_train=False)
                model.load_state_dict(torch.load(plan['model_path'],map_location='cpu',weights_only=True),strict=True)
                model=model.eval().cuda()
                for p in model.parameters():p.requires_grad_(False)
                write(phase/'runtime.json',dict(torch=str(torch.__version__),numpy=np.__version__,opencv=cv2.__version__,
                    gpu=torch.cuda.get_device_name(0),tf32=False,frozen_backbone=True,frozen_batchnorm=True))
            if sha(Path(r['image']))!=r['frame']['image_sha256']:raise ValueError('Raw RGB changed')
            bgr=cv2.imdecode(np.fromfile(r['image'],np.uint8),cv2.IMREAD_COLOR);rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
            xy,valid=conditions(r['people'],'own_torso');boxes=np.asarray([shared_box(r['people'])]*2)
            inputs=prepare_inputs(rgb,boxes,xy,valid,api,'prenet')
            if not np.array_equal(inputs[0][0,:3],inputs[0][1,:3]) or inputs[3][:,13:].any() or inputs[4][:,13:].any():
                raise ValueError('Shared RGB/withheld knee-ankle prompt contract')
            found={}
            def capture(module,args):found['value']=args[0].detach().cpu().clone()
            hook=model.final_layer.register_forward_pre_hook(capture)
            try:
                with torch.inference_mode():model(torch.from_numpy(inputs[0]).cuda())
                torch.cuda.synchronize();new+=1
            finally:hook.remove()
            features=found['value']
            if features.shape!=(2,48,96,72) or not torch.isfinite(features).all():raise ValueError('Encoder feature contract')
            affines=[api[2].get_affine_transform(c,s,0,[288,384]).tolist() for c,s in zip(inputs[1],inputs[2])]
            shoulders=[xy[i,5:7].mean(0).tolist() if valid[i,5:7].all() else None for i in (0,1)]
            save_state(path,dict(features=features,affines=affines,shoulders=shoulders,frame=r['frame'],plan_sha256=sha(phase/'plan.json')))
            write(metadata,dict(feature_file_sha256=sha(path),feature_tensor_sha256=hashlib.sha256(features.numpy().tobytes()).hexdigest(),
                plan_sha256=sha(phase/'plan.json'),rgb_sha256=[hashlib.sha256(x[:3].tobytes()).hexdigest() for x in inputs[0]],
                condition_sha256=[hashlib.sha256(x[3:].tobytes()).hexdigest() for x in inputs[0]],
                paired_forward_calls=1,human_coordinates_in_encoder_inputs=False,knee_ankle_conditions=0,
                frozen_model_sha256=plan['model_sha256']))
            print(dict(frame=r['key'],paired_rgb_forward=1,backbone_trainable_parameters=0),flush=True)
        meta=read(metadata)
        if sha(path)!=meta['feature_file_sha256'] or meta['plan_sha256']!=sha(phase/'plan.json'):raise ValueError('Changed feature cache')
        records.append(dict(frame=r['key'],feature_sha256=sha(path),metadata_sha256=sha(metadata)))
    verify(phase);write(phase/'feature_receipt.json',dict(records=records,original_paired_rgb_forwards=len(records),
        original_person_rgb_examples=len(records)*2,model_sha256=plan['model_sha256'],plan_sha256=sha(phase/'plan.json'),new_backbone_training_steps=0))
    print(dict(new_paired_rgb_forwards_this_run=new,backbone_training_steps=0),flush=True)


def samples(phase):
    plan=verify(phase);receipt=read(phase/'feature_receipt.json');output=phase/'samples.pt'
    if (phase/'samples_receipt.json').exists():
        if sha(output)!=read(phase/'samples_receipt.json')['samples_sha256']:raise ValueError('Samples changed')
        return
    gt=[];candidates=[];prior={r['frame']['key']:r for r in read(PARTIAL/'analysis/frames.json')}
    for r in plan['records']:
        path=phase/'features'/(r['key']+'.pt');entry=next(x for x in receipt['records'] if x['frame']==r['key'])
        if sha(path)!=entry['feature_sha256']:raise ValueError('Feature tensor changed')
        data=torch.load(path,map_location='cpu',weights_only=True)
        inverse={v:int(k) for k,v in r['fixed_input_owner_mapping'].items()}
        def vectors(xy):return {arm:evidence(data['features'],data['affines'],data['shoulders'],xy,arm) for arm in ARMS}
        for i,p in enumerate(r['reference']['points']):
            gt.append(dict(frame=r['key'],source_group=r['source_group'],reference_index=i,point=p,
                owner_target=inverse[p['owner']],kind_target=0 if p['kind']=='knee' else 1,x=vectors(p['xy']),
                query_role='human_visible_positive_location_not_nonjoint_negative'))
        for i,p in enumerate(prior[r['key']]['methods']['partial_rtmw']['predictions']):
            candidates.append(dict(frame=r['key'],source_group=r['source_group'],candidate_index=i,point=p,x=vectors(p['xy']),
                query_role='current_rtmw_candidate_without_target_owner'))
    save_state(output,dict(gt=gt,candidates=candidates,plan_sha256=sha(phase/'plan.json')))
    supported=lambda rows:sum(all(r['x'][a] is not None for a in ARMS) for r in rows)
    write(phase/'samples_receipt.json',dict(samples_sha256=sha(output),feature_receipt_sha256=sha(phase/'feature_receipt.json'),
        visible_gt=10,shared_supported_gt=supported(gt),current_candidates=len(candidates),shared_supported_candidates=supported(candidates),
        feature_fitting_steps=0,nonjoint_negative_labels=0,hidden_negative_labels=0,
        source_support={g:sum(r['source_group']==g and all(r['x'][a] is not None for a in ARMS) for r in gt) for g in sorted({r['source_group'] for r in gt})}))
    print(read(phase/'samples_receipt.json'),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',type=Path,required=True);p.add_argument('--samples-only',action='store_true');a=p.parse_args()
    if a.samples_only:samples(a.phase)
    else:
        lock=a.phase/'.features.lock'
        with lock.open('x') as f:f.write('frozen RGB features')
        try:extract(a.phase);samples(a.phase)
        finally:lock.unlink()
