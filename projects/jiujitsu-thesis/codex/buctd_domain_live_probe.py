"""Assemble the learned head into the real preNet and check one fresh RGB inference."""
import argparse
from pathlib import Path
import cv2
import numpy as np
import torch
from recovery_probe import read,digest,atomic_json
from buctd_core import vendor_api,verify_weight,WEIGHTS,condition_points,prepare_inputs,infer
from buctd_domain import source,verify,seed
from buctd_domain_model import DomainHead
from two_only_refine import image


def run(args):
    packet,_=source(args)
    folder=args.output/'weak_ownership'
    cp=verify(folder)
    if cp['status']!='complete' or cp['step']!=120:
        raise ValueError('Completed learned ownership head required')
    model_path=args.models/WEIGHTS['prenet'][0]
    sha=verify_weight(model_path,'prenet')
    if sha!=verify(args.output/'cache')['provenance']['model_sha256']:
        raise ValueError('Changed base weights')
    seed()
    api=vendor_api(args.vendor,args.runtime,'prenet')
    model=api[4].get_pose_net(api[0],is_train=False)
    model.load_state_dict(torch.load(model_path,map_location='cpu',weights_only=True),strict=True)
    trained=DomainHead(model.final_layer)
    trained.load_state_dict(torch.load(folder/cp['state_file'],map_location='cpu',weights_only=True)['head'],strict=True)
    model.final_layer=trained
    model=model.cuda().eval()
    task=packet['tasks'][2]
    xy,valid=condition_points(task,'rtmo_upper',None)
    inputs=prepare_inputs(cv2.cvtColor(image(task),cv2.COLOR_BGR2RGB),
        np.asarray([s['detector_box'] for s in task['slots']]),xy,valid,api,'prenet')
    calls=[0]
    def count(m,i,o):
        calls[0]+=1
    hook=model.register_forward_hook(count)
    result=infer(model,inputs,api)
    hook.remove()
    expected=read(args.output/'evaluation_002.json')['conditions']['weak_ownership']
    delta=float(np.abs(np.asarray(result['xy'])-np.asarray(expected['xy'])).max())
    peaks=float(np.abs(np.asarray(result['heatmap_peak'])-np.asarray(expected['heatmap_peak'])).max())
    if delta>1e-4 or peaks>1e-5 or calls[0]!=2:
        raise ValueError('Actual assembled model differs from cached-head inference')
    args.probe_output.mkdir(parents=True,exist_ok=True)
    atomic_json(args.probe_output/'probe.json',dict(assembled_trained_model=True,
        actual_additional_full_model_forwards=calls[0],frame=task['frame'],max_coordinate_delta_px=delta,
        max_heatmap_peak_delta=peaks,original_model_sha256=sha,
        trained_checkpoint_sha256=digest(folder/cp['state_file']),probe_code_sha256=digest(Path(__file__)),
        independent_accuracy=None,risk_warning=None,automatic_deployment=False))
    print(f'Assembled trained model passed: 2 fresh full-model forwards, coordinate delta {delta}, peak delta {peaks}',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    common=Path('D:/Assign/JIUJITSU/data/derived/two_athlete')
    p.add_argument('--source',type=Path,default=common/'two_only_refine_v1')
    p.add_argument('--compare',type=Path,default=common/'buctd_compare_v2')
    p.add_argument('--vendor',type=Path,default=common/'vendor/BUCTD')
    p.add_argument('--runtime',type=Path,default=common/'runtime/buctd_v1')
    p.add_argument('--models',type=Path,default=common/'models/buctd_v1')
    p.add_argument('--output',type=Path,default=Path('output/buctd_domain_v2'))
    p.add_argument('--probe-output',type=Path,default=Path('output/buctd_domain_live_probe_v1'))
    run(p.parse_args())
