"""One fixed preNet/PMPose case re-inference, distinct from ground-truth evaluation."""
import argparse
import os
from pathlib import Path

import cv2
import numpy as np
from recovery_probe import atomic_json, digest, read
from two_only_refine import image
from buctd_core import condition_points, prepare_inputs, vendor_api, verify_weight, WEIGHTS, infer
from buctd_experiment import source_contract


def run(args):
    packet,source=source_contract(args)
    if source!=read(args.compare/'source_contract.json'):
        raise ValueError('Changed replay source')
    task=packet['tasks'][2]
    expected=read(args.compare/'prenet/frame_002.json')['conditions']['pmpose_all']
    cp=read(args.compare/'prenet/checkpoint.json')
    if digest(args.compare/'prenet/frame_002.json')!=cp['files']['frame_002.json']:
        raise ValueError('Changed expected result')
    path=args.models/WEIGHTS['prenet'][0]
    if verify_weight(path,'prenet')!=cp['provenance']['model_sha256']:
        raise ValueError('Changed replay weight')
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    import torch
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    api=vendor_api(args.vendor,args.runtime,'prenet')
    model=api[4].get_pose_net(api[0],is_train=False)
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
    model=model.cuda().eval()
    pmpose=read(args.source/'baseline/frame_002.json')['conditions']['no_mask']
    xy,valid=condition_points(task,'pmpose_all',pmpose)
    inp=prepare_inputs(cv2.cvtColor(image(task),cv2.COLOR_BGR2RGB),
        np.asarray([s['detector_box'] for s in task['slots']]),xy,valid,api,'prenet')
    calls=[0]
    def count(m,i,o):
        calls[0]+=1
    hook=model.register_forward_hook(count)
    pred=infer(model,inp,api)
    hook.remove()
    delta=float(np.max(np.abs(np.asarray(pred['xy'])-np.asarray(expected['xy']))))
    peak_delta=float(np.max(np.abs(np.asarray(pred['heatmap_peak'])-np.asarray(expected['heatmap_peak']))))
    if calls[0]!=2 or pred['input_sha256']!=expected['input_sha256'] or delta>1e-4 or peak_delta>1e-5:
        raise ValueError('Replay differs from recorded inference')
    args.output.mkdir(parents=True,exist_ok=True)
    atomic_json(args.output/'replay.json',dict(index=2,frame=task['frame'],architecture='prenet',arm='pmpose_all',
        actual_batch_forwards=calls[0],max_coordinate_delta_px=delta,max_peak_delta=peak_delta,
        input_sha256=pred['input_sha256'],code_sha256=digest(Path(__file__)),
        expected_checkpoint_sha256=digest(args.compare/'prenet/checkpoint.json'),
        independent_accuracy=None,training_updates=0,risk_warning=None))
    print(f'Replay passed: 2 additional forwards; coordinate delta {delta}; peak delta {peak_delta}',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--source',type=Path,default=Path('D:/Assign/JIUJITSU/data/derived/two_athlete/two_only_refine_v1'))
    p.add_argument('--compare',type=Path,default=Path('output/buctd_compare_v2'))
    p.add_argument('--vendor',type=Path,default=Path('output/vendor_buctd_v1'))
    p.add_argument('--runtime',type=Path,default=Path('output/runtime_buctd_v1'))
    p.add_argument('--models',type=Path,default=Path('output/models_buctd_v1'))
    p.add_argument('--output',type=Path,default=Path('output/buctd_replay_v1'))
    run(p.parse_args())
