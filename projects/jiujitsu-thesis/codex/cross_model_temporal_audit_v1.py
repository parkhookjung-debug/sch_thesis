"""Artifact and replay audit; model replay uses a small fixed development subset."""
import argparse
from pathlib import Path
import os
import shutil
import sys
from types import SimpleNamespace
import cv2
import numpy as np
from recovery_probe import read,digest,atomic_json
import cross_model_temporal_experiment_v1 as experiment

NEW_KEYS=('new_002','new_010','new_018')


def validate(root,folder):
    plan=read(folder/'plan.json')
    for t in plan['tasks']:experiment.checked_image(t)
    for n,sha in plan['protected'].items():
        if digest(root/n)!=sha:raise ValueError('Protected data changed')
    for n,sha in plan['code'].items():
        if digest(Path(__file__).with_name(n))!=sha:raise ValueError('Code changed')
    checked=0
    for stage in ('rtmo','pmpose','flow','buctd','report'):
        cp=read(folder/stage/'checkpoint.json')
        if cp['status']!='complete' or cp['plan_sha256']!=digest(folder/'plan.json'):
            raise ValueError('Incomplete/mismatched stage')
        for n,sha in cp['files'].items():
            if digest(folder/stage/n)!=sha:raise ValueError('Changed artifact')
            checked+=1
    if digest(Path(plan['intake']['source_path']))!=plan['intake']['source_sha256']:
        raise ValueError('Original new video changed')
    return plan,checked


def receipts(a):
    from upper_duplicate_v1 import suppress
    outputs={}
    for name in ('cross_model_temporal_v1','cross_model_temporal_dedup_v1'):
        source=a.root/'data/derived/two_athlete'/name
        plan,checked=validate(a.root,source)
        replay=a.output/name;replay.mkdir(parents=True,exist_ok=False)
        for n in ('plan.json','preregistration.json','raw_screen_review.json'):
            shutil.copyfile(source/n,replay/n)
        for stage in ('rtmo','pmpose','flow','buctd'):
            cp=read(source/stage/'checkpoint.json');target=replay/stage;target.mkdir()
            for n in cp['files']:
                os.link(source/stage/n,target/n)
            # Independent checkpoint file; inference artifacts are immutable hardlinks.
            atomic_json(target/'checkpoint.json',cp)
        experiment.report(SimpleNamespace(root=a.root,output=replay))
        original=read(source/'report/checkpoint.json');actual=read(replay/'report/checkpoint.json')
        if actual['files']!=original['files']:raise ValueError('Report JSON or JPEG replay differs')
        outputs[name]=dict(verified_registered_files=checked,report_all_files_exact=True,
            replayed_frames=63,summary_sha256=digest(source/'report/summary.json'),new_model_calls=0)
    base=a.root/'data/derived/two_athlete/cross_model_temporal_v1'
    dedup=a.root/'data/derived/two_athlete/cross_model_temporal_dedup_v1'
    same_old=True
    for key in read(base/'buctd/checkpoint.json')['completed']:
        if key.startswith('old_'):
            if read(base/'buctd'/(key+'.json'))!=read(dedup/'buctd'/(key+'.json')):same_old=False
    if not same_old:raise ValueError('Reused old predictions changed')
    for key in ('old_002','old_010','old_018','old_023','old_031','old_039'):
        if digest(base/'report'/(key+'.jpg'))!=digest(dedup/'report'/(key+'.jpg')):
            raise ValueError('Old comparison changed')
    for key in read(dedup/'rtmo/checkpoint.json')['completed']:
        parent=read(base/'rtmo'/(key+'.json'));row=read(dedup/'rtmo'/(key+'.json'))
        expected=suppress(parent['candidates'])
        if expected!=row['upper_duplicate_diagnostics'] or expected['candidates']!=row['candidates']:
            raise ValueError('Duplicate replay differs')
    for p in (base/'expert_raw',dedup/'expert_raw'):
        for reviewer in ('reviewer_1','reviewer_2'):
            doc=read(p/(reviewer+'_blank.json'))
            if doc['submitted'] or any(row['x'] is not None or row['y'] is not None for row in doc['labels']):
                raise ValueError('AI populated expert labels')
    atomic_json(a.output/'receipts.json',dict(outputs=outputs,duplicate_replay_frames=21,
        old_predictions_unchanged=True,blank_expert_templates_verified=True,
        protected_unchanged=True,optimizer_updates=0,independent_accuracy=None))


def selected(a):
    source=a.root/'data/derived/two_athlete/cross_model_temporal_dedup_v1'
    plan,_=validate(a.root,source)
    tasks=[next(t for t in plan['tasks'] if t['key']==key) for key in NEW_KEYS]
    return source,plan,tasks


def rtmo(a):
    from rtmo_probe import decode,VENDOR_COMMIT
    from environment_pose_probe import RTMO_SHA,verify_vendor
    from upper_duplicate_v1 import suppress
    source,plan,tasks=selected(a);base=a.root/'data/derived/two_athlete'
    vendor=base/'vendor/rtmlib';path=base/'models/rtmo_l_body7_640/end2end.onnx'
    verify_vendor(vendor,VENDOR_COMMIT)
    if digest(path)!=RTMO_SHA:raise ValueError('Model SHA changed')
    sys.path.insert(0,str(vendor));from rtmlib import RTMO
    from rtmlib.tools.object_detection.post_processings import multiclass_nms
    model=RTMO(str(path),model_input_size=(640,640),backend='onnxruntime',device='cpu')
    errors=[]
    for t in tasks:
        actual,ratio=model.preprocess(experiment.checked_image(t));raw=model.inference(actual)
        row=read(source/'rtmo'/(t['key']+'.json'))
        pred=decode(raw,ratio,[0,0],multiclass_nms)
        people=[dict(xy=p['raw_xy'],scores=p['raw_keypoint_scores'],box=p['box_xyxy'],detector_score=p['detection_score']) for p in pred]
        if people!=row['original_candidates'] or suppress(people)['candidates']!=row['candidates']:
            raise ValueError('RTMO decode differs')
        with np.load(source/'rtmo'/(t['key']+'.npz'),allow_pickle=False) as cached:
            for k,value in (('dets',raw[0]),('poses',raw[1]),('actual_input',actual)):
                if not np.array_equal(cached[k],value):raise ValueError('Fresh RTMO arrays differ')
        errors.append(0.)
    atomic_json(a.output/'rtmo.json',dict(fresh_full_RGB_calls=3,keys=NEW_KEYS,all_arrays_candidates_exact=True,errors=errors))


def pmpose(a):
    import torch
    from pmpose_probe import load_pmpose,extract_predictions
    from maskpose_probe import COMMIT
    from environment_pose_probe import verify_vendor
    source,plan,tasks=selected(a);base=a.root/'data/derived/two_athlete';vendor=base/'vendor/BBoxMaskPose'
    verify_vendor(vendor,COMMIT);sys.path.insert(0,str(vendor));from mmpose.apis import inference_topdown
    model=load_pmpose(vendor,base/'models/PMPose-s-1.0.0.pth')
    model.cfg.test_dataloader.dataset.pipeline=[p for p in model.cfg.test_dataloader.dataset.pipeline if p['type']!='MaskBackground']
    calls=[0];hook=model.backbone.register_forward_hook(lambda m,i,o:calls.__setitem__(0,calls[0]+1))
    try:
        for t in tasks:
            people=experiment.candidates(SimpleNamespace(output=source),t)
            boxes=np.asarray([p['box'] for p in people],np.float32)
            with torch.inference_mode():pred=inference_topdown(model,experiment.checked_image(t),bboxes=boxes,masks=None)
            xy,fields=extract_predictions(pred);cached=read(source/'pmpose'/(t['key']+'.json'))
            if not np.array_equal(xy,np.asarray(cached['xy'])):raise ValueError('Fresh PMPose coords differ')
            for k,v in fields.items():
                if not np.array_equal(v,np.asarray(cached['fields'][k])):raise ValueError('Fresh PMPose field differs')
    finally:hook.remove()
    if calls[0]!=6:raise ValueError('Wrong PMPose forward budget')
    atomic_json(a.output/'pmpose.json',dict(fresh_full_RGB_calls=calls[0],keys=NEW_KEYS,all_fields_coords_exact=True))


def buctd(a):
    source,plan,tasks=selected(a)
    tasks=[next(t for t in plan['tasks'] if t['key']==key) for key in ('old_002','old_023')]+tasks
    mini=a.output/'buctd_fresh';mini.mkdir(parents=True,exist_ok=False)
    plan=dict(plan,tasks=tasks,audit_subset_only=True,parent_plan_sha256=digest(source/'plan.json'))
    atomic_json(mini/'plan.json',plan);sha=digest(mini/'plan.json')
    approval=read(source/'raw_screen_review.json');approval['plan_sha256']=sha
    atomic_json(mini/'raw_screen_review.json',approval)
    target=mini/'rtmo';target.mkdir()
    cp=dict(plan_sha256=sha,status='complete',files={},completed=[],model_calls=0,
        verified_reference_subset=True,parent_checkpoint_sha256=digest(source/'rtmo/checkpoint.json'))
    for t in tasks:
        if t['key'] not in NEW_KEYS:continue
        name=t['key']+'.json';shutil.copyfile(source/'rtmo'/name,target/name)
        cp['files'][name]=digest(target/name);cp['completed'].append(t['key'])
    atomic_json(target/'checkpoint.json',cp)
    experiment.buctd(SimpleNamespace(root=a.root,output=mini))
    for t in tasks:
        old=read(source/'buctd'/(t['key']+'.json'));new=read(mini/'buctd'/(t['key']+'.json'))
        if old['points']!=new['points'] or old['input_sha256']!=new['input_sha256']:
            raise ValueError('Fresh BUCTD input/candidate differs')
        with np.load(source/'buctd'/(t['key']+'.npz'),allow_pickle=False) as previous, np.load(mini/'buctd'/(t['key']+'.npz'),allow_pickle=False) as actual:
            if any(not np.array_equal(previous[k],actual[k]) for k in previous.files):
                raise ValueError('BUCTD maps or geometry differ')
    count=read(mini/'buctd/checkpoint.json')['model_calls']
    if count!=10:raise ValueError('Wrong BUCTD fresh budget')
    atomic_json(a.output/'buctd.json',dict(fresh_full_RGB_calls=count,keys=[t['key'] for t in tasks],
        all_inputs_geometry_maps_candidates_exact=True,not_full_59_frame_replay=True))


def flow(a):
    import torch
    from torchvision.models.optical_flow import raft_small,Raft_Small_Weights
    from buctd_domain import seed
    source,plan,tasks=selected(a);torch.set_num_threads(4);seed()
    path=a.root/'data/derived/two_athlete/models/raft_small_ct_v2/raft_small_C_T_V2-01064c6d.pth'
    if digest(path)!='01064c6dba73b0fc9fc8edf772248560a00a3acfd62ac6677e9eeebad9680e27':raise ValueError('Flow SHA changed')
    model=raft_small(weights=None).cuda().eval();model.load_state_dict(torch.load(path,weights_only=True),strict=True)
    transform=Raft_Small_Weights.C_T_V2.transforms()
    for t in tasks:
        old=next(q for q in plan['tasks'] if q['clip']==t['clip'] and q['sequence_index']==t['sequence_index']-1)
        rgb=[torch.from_numpy(np.ascontiguousarray(cv2.cvtColor(experiment.checked_image(q),cv2.COLOR_BGR2RGB))).permute(2,0,1) for q in (old,t)]
        first,second=transform(torch.stack(rgb),torch.stack(rgb[::-1]))
        with torch.inference_mode():fields=model(first.cuda(),second.cuda(),num_flow_updates=12)[-1].cpu().permute(0,2,3,1).numpy()
        with np.load(source/'flow'/(t['key']+'.npz'),allow_pickle=False) as previous:
            if not np.array_equal(previous['forward'],fields[0]) or not np.array_equal(previous['backward'],fields[1]):
                raise ValueError('Fresh RAFT arrays differ')
    atomic_json(a.output/'flow.json',dict(fresh_full_RGB_bidirectional_batch_calls=3,keys=NEW_KEYS,all_arrays_exact=True))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('receipts','rtmo','pmpose','buctd','flow'))
    p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'));p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output=a.output.resolve();a.output.mkdir(parents=True,exist_ok=True)
    globals()[a.mode](a);print(a.mode,'audit passed',flush=True)
