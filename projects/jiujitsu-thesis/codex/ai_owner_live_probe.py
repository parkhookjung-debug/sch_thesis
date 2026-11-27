"""Verify a fresh full preNet with the learned side-free head assembled in memory."""
import copy
from pathlib import Path
import hashlib
import torch
import cv2
import numpy as np

from ai_owner_train import defaults,contract,prepared,new_head,merged
from buctd_domain import seed,verify
from buctd_core import vendor_api,prepare_inputs,condition_points,WEIGHTS
from ai_owner_model import candidate_peaks
from two_only_refine import image
from recovery_probe import read,digest,atomic_json


def run(args):
    packet,_,prov=contract(args);prepared(args,prov);cp=verify(args.rank_output)
    if cp['status']!='complete':raise ValueError('Rank-only experiment not complete')
    seed();api=vendor_api(args.vendor,args.runtime,'prenet')
    model=api[4].get_pose_net(api[0],is_train=False)
    model.load_state_dict(torch.load(args.models/WEIGHTS['prenet'][0],map_location='cpu',weights_only=True),strict=True)
    head=new_head(args).eval();head.load_state_dict(torch.load(args.rank_output/cp['state_file'],weights_only=True)['head'],strict=True)
    model.final_layer=head;model=model.cuda().eval()
    for p in model.parameters():p.requires_grad_(False)
    task=next(t for t in packet['tasks'] if t['index']==2)
    rgb=cv2.cvtColor(image(task),cv2.COLOR_BGR2RGB);xy,valid=condition_points(task,'rtmo_upper',None)
    boxes=np.asarray([s['detector_box'] for s in task['slots']]);inp=prepare_inputs(rgb,boxes,xy,valid,api,'prenet')
    cached=torch.load(args.domain/'cache/eval_002.pt',weights_only=True)
    if [hashlib.sha256(t.tobytes()).hexdigest() for t in inp[0]]!=cached['input_sha256']:
        raise ValueError('Fresh RGB/upper prompt input differs')
    x=torch.from_numpy(inp[0]).cuda()
    with torch.inference_mode():
        hm=model(x)
        cond=api[2].flip_hm(x[:,3:],api[1],torch.from_numpy(inp[3]),torch.from_numpy(inp[4])).cuda()
        flipped=model(torch.cat([x[:,:3].flip(3),cond],1))
        ref=head(cached['features'].cuda());ref_flip=head(cached['flipped_features'].cuda())
    delta=max(float((hm-ref).abs().max()),float((flipped-ref_flip).abs().max()))
    if delta!=0:raise ValueError('Fresh assembled model differs from learned cached head')
    points=candidate_peaks(merged(hm,flipped),inp[1],inp[2],api[2])
    if points!=read(args.rank_output/'external_002.json')['candidates']:
        raise ValueError('Fresh candidate decoding differs')
    if args.probe_output.exists():raise ValueError('Fresh probe output required')
    args.probe_output.parent.mkdir(parents=True,exist_ok=True)
    atomic_json(args.probe_output,dict(task_index=2,fresh_full_model_forwards=2,
        additional_cached_head_calls=2,maximum_map_delta=delta,candidates_equal=True,
        model_assembled_in_memory_only=True,original_weights_modified=False,
        independent_accuracy=None,risk_warning=None,anatomical_sides_known=False))
    print('Fresh assembled RGB+upper-condition model 2 forwards; evidence/candidates delta=0',flush=True)


if __name__=='__main__':
    p=defaults();p.add_argument('--rank-output',type=Path,required=True);p.add_argument('--probe-output',type=Path,required=True)
    run(p.parse_args())
