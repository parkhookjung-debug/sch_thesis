"""LK and learned CoTracker3 forward/return tracks on a <=1s prefix only."""
import argparse
from pathlib import Path
from functools import partial
import sys
import time
import numpy as np
import cv2
from heel_setup_geometry_probe_v1 import read,sha,write
from lower_owner_temporal_prepare_v19 import verify,image
from lower_owner_temporal_v19 import lk_tracks,SETTINGS,validate_queries
from environment_pose_probe import verify_vendor


def learned(predictor,frames,queries):
    import torch
    validate_queries(queries,len(frames));n=len(queries)
    video=torch.from_numpy(np.stack([cv2.cvtColor(f,cv2.COLOR_BGR2RGB) for f in frames])).permute(0,3,1,2)[None].float().cuda()
    prompts=torch.tensor([[q['start'],*q['xy']] for q in queries],dtype=torch.float32,device='cuda')[None]
    raw={};original=predictor.model.forward
    def capture(*args,**kwargs):
        out=original(*args,**kwargs)
        raw['visibility']=out[1][0,:,:n].detach().cpu().numpy().copy()
        raw['confidence']=out[2][0,:,:n].detach().cpu().numpy().copy()
        return out
    predictor.model.forward=capture
    try:
        with torch.inference_mode():tracks,visible=predictor(video,queries=prompts)
        target=tracks[0,-1].detach().cpu().numpy();forward_visibility=raw['visibility'][-1].copy();confidence=raw['confidence'][-1].copy()
        if target.shape!=(n,2) or not np.isfinite(target).all():raise ValueError('Learned track contract')
        if not np.array_equal(visible[0,-1].cpu().numpy(),forward_visibility>.9):raise ValueError('Target visibility overwrite')
        reverse_prompt=torch.cat([torch.zeros((1,n,1),device='cuda'),tracks[:,-1]],dim=2)
        with torch.inference_mode():back,back_visible=predictor(video.flip(1),queries=reverse_prompt)
        back=back[0].detach().cpu().numpy();return_vis=raw['visibility'];return_conf=raw['confidence']
        valid=[];fb=[]
        for i,q in enumerate(queries):
            step=len(frames)-1-q['start'];err=float(np.linalg.norm(back[step,i]-q['xy']));fb.append(err)
            valid.append(bool(forward_visibility[i]>.9 and confidence[i]>=SETTINGS['cotracker_confidence_min'] and
                return_vis[step,i]>.9 and return_conf[step,i]>=SETTINGS['cotracker_confidence_min'] and
                np.isfinite(err) and err<=SETTINGS['track_fb_max_px'] and
                6<=target[i,0]<634 and 6<=target[i,1]<354))
        torch.cuda.synchronize()
        return dict(xy=target.tolist(),valid=valid,status='eligible_prefix',model_calls=2,lk_calls=0,
            forward_visibility=forward_visibility.tolist(),forward_confidence=confidence.tolist(),return_error_px=fb,
            query_frame_identity_verified=False,anatomical_visibility_verified=False,future_frames=0)
    finally:predictor.model.forward=original


def infer(phase):
    plan=verify(phase);folder=phase/'tracks';folder.mkdir(exist_ok=True);predictor=None;new=0;records=[];new_lk=0
    for t in plan['tasks']:
        key=t['frame']['key'];path=folder/(key+'.json')
        if not path.exists():
            started=time.perf_counter();lk=ct=None
            if t['status']=='eligible_prefix':
                frames=[image(Path(f['path'])) for f in t['prefix']];times=[f['time_s'] for f in t['prefix']]
                cv2.setNumThreads(1);lk=lk_tracks(frames,times,t['queries']);new_lk+=lk['lk_calls']
                if predictor is None:
                    import torch
                    torch.set_num_threads(4);torch.manual_seed(0)
                    if not torch.cuda.is_available():raise RuntimeError('CoTracker comparison requires local CUDA')
                    verify_vendor(Path(plan['vendor']),plan['vendor_commit']);sys.path.insert(0,plan['vendor'])
                    from cotracker.predictor import CoTrackerPredictor
                    predictor=CoTrackerPredictor(checkpoint=plan['model_path'],offline=True,v2=False).eval().cuda()
                    predictor.model.forward=partial(predictor.model.forward,fmaps_chunk_size=8)
                    write(phase/'runtime.json',dict(torch=torch.__version__,numpy=np.__version__,opencv=cv2.__version__,
                        device=torch.cuda.get_device_name(0),model_input_hw=list(predictor.interp_shape),mode='offline_prefix_only',
                        support_grid_excluded_from_metrics=True,query_frame_overwrites_not_accuracy=True))
                ct=learned(predictor,frames,t['queries']);new+=ct['model_calls']
            write(path,dict(frame=t['frame'],task=t['task'],status=t['status'],plan_sha256=sha(phase/'plan.json'),
                lk=lk,cotracker=ct,seconds=time.perf_counter()-started,training_steps=0,notifications=[]))
            print(dict(frame=key,status=t['status'],lower_queries=sum(q['kind']!='upper' for q in t['queries']),
                       lk_valid=sum(lk['valid']) if lk else 0,ct_valid=sum(ct['valid']) if ct else 0),flush=True)
        r=read(path)
        if r['frame']!=t['frame'] or r['task']!=t['task'] or r['plan_sha256']!=sha(phase/'plan.json'):raise ValueError('Track cache changed')
        records.append(dict(key=key,sha256=sha(path),model_calls=r['cotracker']['model_calls'] if r['cotracker'] else 0,
                            lk_calls=r['lk']['lk_calls'] if r['lk'] else 0))
    verify(phase)
    write(phase/'inference_receipt.json',dict(records=records,plan_sha256=sha(phase/'plan.json'),
        actual_original_model_calls=sum(r['model_calls'] for r in records),actual_original_lk_calls=sum(r['lk_calls'] for r in records),
        future_frames=0,training_steps=0,original_pose_model_calls=0))
    print(dict(new_model_calls_this_run=new,new_lk_calls_this_run=new_lk,training_steps=0),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',type=Path,required=True);a=p.parse_args()
    lock=a.phase/'.running.lock'
    with lock.open('x') as f:f.write('prefix point tracking')
    try:infer(a.phase)
    finally:lock.unlink()
