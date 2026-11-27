"""Bounded new-source and cached-development inference, with resumable receipts."""
import argparse
import copy
import hashlib
from pathlib import Path
import shutil
import sys
import time
import cv2
import numpy as np
from PIL import Image, ImageDraw
from recovery_probe import read, digest, atomic_json

CODE = ('cross_model_temporal_v1.py', 'cross_model_temporal_experiment_v1.py',
        'test_cross_model_temporal_v1.py')


def checked_image(task):
    p = Path(task['image'])
    if digest(p) != task['image_sha256']: raise ValueError('Changed image')
    bgr = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    if bgr is None or bgr.shape != (360, 640, 3): raise ValueError('Invalid analysis image')
    return bgr


def prepare(a):
    from cross_model_temporal_v1 import SETTINGS
    from two_only_refine import load_packet, validate_dependency
    from video_batch_prepare import verify_receipt
    olddir = a.root/'data/derived/two_athlete/two_only_refine_v1'
    old = load_packet(olddir, a.root)
    dependency = validate_dependency(olddir/'baseline')
    receipt = read(a.intake/'receipt.json'); verify_receipt(a.intake, receipt)
    if receipt['video_id'] != '-j_IZ7OVQGM' or receipt['training_eligible']:
        raise ValueError('Unexpected new source')
    if digest(Path(receipt['source_path'])) != receipt['source_sha256']:
        raise ValueError('Changed video')
    if (a.output/'plan.json').exists(): raise ValueError('Use a fresh output for prepare')
    frames = a.output/'frames'; frames.mkdir(parents=True,exist_ok=True)
    source = a.output/'intake'; source.mkdir(exist_ok=True)
    for name in ('source.mp4','receipt.json','metadata.json','probe.json','timestamps.json','contact_sheet.jpg'):
        shutil.copyfile(a.intake/name,source/name)
    anchor = receipt['samples'][1]['source_frame_index']
    selected = list(range(anchor, anchor+81, 4))
    pts = read(source/'timestamps.json')['frames']
    cap = cv2.VideoCapture(str(source/'source.mp4'))
    tasks = [dict(t, key=f'old_{t["index"]:03d}', cohort='reused_development',
                  sequence_index=t['index']%21, baseline=str(olddir/'baseline'/f'frame_{t["index"]:03d}.json'),
                  baseline_sha256=digest(olddir/'baseline'/f'frame_{t["index"]:03d}.json')) for t in old['tasks']]
    writer = cv2.VideoWriter(str(a.output/'raw_context.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),
                            receipt['average_fps'],(640,360))
    if not writer.isOpened(): raise ValueError('Context encoder unavailable')
    native_deltas=[]; previous=None; count=0
    try:
        while count <= selected[-1]:
            ok, bgr = cap.read()
            if not ok: raise ValueError('Incomplete source decode')
            if count >= anchor:
                small=cv2.resize(bgr,(640,360),interpolation=cv2.INTER_AREA)
                writer.write(small)
                if previous is not None:
                    native_deltas.append(float(np.abs(small.astype(float)-previous.astype(float)).mean()))
                previous=small
                if count in selected:
                    local=selected.index(count); path=frames/f'new_{local:03d}.png'
                    ok, enc=cv2.imencode('.png',small)
                    if not ok: raise ValueError('PNG encoding failed')
                    enc.tofile(str(path))
                    tasks.append(dict(index=len(tasks),key=f'new_{local:03d}',sequence_index=local,
                        cohort='new_source_development',video_id=receipt['video_id'],clip='glick_heel_hook',
                        shot=0,frame=count,pts_s=pts[count]['pts_s'],image=str(path.resolve()),
                        image_sha256=digest(path),width=640,height=360,slots=[],
                        source_video_sha256=receipt['source_sha256']))
            count+=1
    finally:cap.release();writer.release()
    if len(tasks)!=63: raise ValueError('Expected 42 reused + 21 new observations')
    for page in range(3):
        sheet=Image.new('RGB',(1280,4*392),'white');draw=ImageDraw.Draw(sheet)
        for k,t in enumerate(tasks[42+page*7:42+(page+1)*7]):
            x,y=(k%2)*640,(k//2)*392
            sheet.paste(Image.open(t['image']), (x,y+32))
            draw.text((x+8,y+8),f"{t['key']} f{t['frame']} {t['pts_s']:.3f}s RAW / NOT GT",fill='black')
        sheet.save(a.output/f'raw_screen_{page}.jpg',quality=95)
    prereg=dict(settings=SETTINGS, selection='first overlapping raw fraction sample (25%), +80 native frames, stride4; before outputs',
        comparison=['BUCTD_independent80','RTMO','PMPose_no_mask','cross_model','cross_model_temporal'],
        expert_frame_keys=['new_002','new_010','new_018'],optimizer_updates=0,
        expert_labels=0,certified_independent_test=False,permission=receipt['usage_permission'],
        participant_overlap_unresolved=True, clinical_warning=None,operating_pipeline_changed=False)
    atomic_json(a.output/'preregistration.json',prereg)
    plan=dict(tasks=tasks, settings=SETTINGS,protected=old['protected'],
        old_baseline_checkpoint_sha256=dependency,old_packet_sha256=digest(olddir/'packet.json'),
        native_window=dict(first=anchor,last=selected[-1],decoded_frames=81,
            mean_absolute_RGB_change_max=max(native_deltas),automatic_cut_detector_not_ground_truth=True),
        intake=dict(source_sha256=receipt['source_sha256'],source_path=str((source/'source.mp4').resolve()),
            original_receipt_sha256=digest(source/'receipt.json'),original_receipt_path_refers_to_staging=True),
        split='development_only',training_eligible=False,
        code={n:digest(Path(__file__).with_name(n)) for n in CODE})
    atomic_json(a.output/'plan.json',plan)
    expert=a.output/'expert_raw';expert.mkdir(exist_ok=True)
    rows=[]
    for key in prereg['expert_frame_keys']:
        task=next(t for t in tasks if t['key']==key)
        shutil.copyfile(task['image'],expert/(key+'.png'))
        for owner in ('A','B'):
            for kind in ('left_knee','right_knee','left_ankle','right_ankle'):
                rows.append(dict(frame_key=key,athlete=owner,joint=kind,x=None,y=None,
                    visibility='unreviewed',identity='unreviewed',unverifiable_reason=None))
    for reviewer in ('reviewer_1','reviewer_2'):
        atomic_json(expert/(reviewer+'_blank.json'),dict(reviewer=reviewer,submitted=False,
            no_prediction_hints=True,labels=rows,define_A_B_from_raw_upper_body=True,
            context='../raw_context.mp4',ground_truth_established=False))
    print('Prepared 63 tasks; raw screening approval required; 3 expert frames fixed before predictions',flush=True)


def state(a,stage):
    plan=read(a.output/'plan.json')
    approval=read(a.output/'raw_screen_review.json')
    if approval['plan_sha256']!=digest(a.output/'plan.json') or approval['approved'] is not True:
        raise ValueError('Raw screening not approved')
    for n,sha in plan['protected'].items():
        if digest(a.root/n)!=sha:raise ValueError('Protected input changed')
    for n,sha in plan['code'].items():
        if digest(Path(__file__).with_name(n))!=sha:raise ValueError('Experiment source changed')
    folder=a.output/stage;folder.mkdir(exist_ok=True); cp=folder/'checkpoint.json'
    if cp.exists():
        s=read(cp)
        if s['plan_sha256']!=digest(a.output/'plan.json'):raise ValueError('Changed plan')
        for n,sha in s['files'].items():
            if digest(folder/n)!=sha:raise ValueError('Changed output')
    else:s=dict(plan_sha256=digest(a.output/'plan.json'),files={},completed=[],status='in_progress',model_calls=0)
    return plan,folder,cp,s


def save(folder,cp,s,key,row,arrays=None):
    if arrays is not None:
        np.savez_compressed(folder/(key+'.npz'),**arrays)
        s['files'][key+'.npz']=digest(folder/(key+'.npz'))
    atomic_json(folder/(key+'.json'),row);s['files'][key+'.json']=digest(folder/(key+'.json'))
    s['completed'].append(key);atomic_json(cp,s)


def rtmo(a):
    from rtmo_probe import decode,VENDOR_COMMIT
    from environment_pose_probe import RTMO_SHA,verify_vendor
    plan,folder,cp,s=state(a,'rtmo')
    if s['status']=='complete':print('RTMO cache verified, zero new inference');return
    base=a.root/'data/derived/two_athlete';vendor=base/'vendor/rtmlib';path=base/'models/rtmo_l_body7_640/end2end.onnx'
    verify_vendor(vendor,VENDOR_COMMIT)
    if digest(path)!=RTMO_SHA:raise ValueError('RTMO model changed')
    sys.path.insert(0,str(vendor));from rtmlib import RTMO
    from rtmlib.tools.object_detection.post_processings import multiclass_nms
    model=RTMO(str(path),model_input_size=(640,640),backend='onnxruntime',device='cpu')
    s['model_sha256']=digest(path)
    for t in plan['tasks'][42:]:
        if t['key'] in s['completed']:continue
        bgr=checked_image(t);start=time.perf_counter()
        actual,ratio=model.preprocess(bgr);raw=model.inference(actual)
        pred=decode(raw,ratio,[0,0],multiclass_nms)
        persons=[dict(xy=p['raw_xy'],scores=p['raw_keypoint_scores'],box=p['box_xyxy'],detector_score=p['detection_score']) for p in pred]
        s['model_calls']+=1
        save(folder,cp,s,t['key'],dict(task=t,candidates=persons,seconds=time.perf_counter()-start,
            identity_verified=False,accuracy=None),dict(dets=raw[0],poses=raw[1],actual_input=actual,ratio=ratio))
        print(t['key'],len(persons),'detector candidates',flush=True)
    s['status']='complete';atomic_json(cp,s)


def candidates(a,t):
    if t['cohort']=='reused_development':return [s['current_rtmo'] for s in t['slots']]
    return read(a.output/'rtmo'/(t['key']+'.json'))['candidates']


def pmpose(a):
    import torch
    from pmpose_probe import load_pmpose,extract_predictions,MODEL_HASH
    from maskpose_probe import COMMIT
    from environment_pose_probe import verify_vendor
    plan,folder,cp,s=state(a,'pmpose')
    if s['status']=='complete':print('PMPose cache verified, zero new inference');return
    base=a.root/'data/derived/two_athlete';vendor=base/'vendor/BBoxMaskPose';path=base/'models/PMPose-s-1.0.0.pth'
    verify_vendor(vendor,COMMIT);sys.path.insert(0,str(vendor))
    from mmpose.apis import inference_topdown
    model=load_pmpose(vendor,path)
    model.cfg.test_dataloader.dataset.pipeline=[copy.deepcopy(p) for p in model.cfg.test_dataloader.dataset.pipeline if p['type']!='MaskBackground']
    calls=[0];hook=model.backbone.register_forward_hook(lambda m,i,o:calls.__setitem__(0,calls[0]+1))
    s['model_sha256']=MODEL_HASH
    try:
        for t in plan['tasks'][42:]:
            if t['key'] in s['completed']:continue
            people=candidates(a,t);row=dict(task=t,xy=None,fields=None,identity_verified=False,accuracy=None)
            if len(people)==2:
                boxes=np.asarray([p['box'] for p in people],np.float32)
                before=calls[0];start=time.perf_counter()
                with torch.inference_mode():pred=inference_topdown(model,checked_image(t),bboxes=boxes,masks=None)
                xy,fields=extract_predictions(pred)
                row.update(xy=xy.tolist(),fields={k:v.tolist() for k,v in fields.items()},
                    seconds=time.perf_counter()-start,backbone_forwards=calls[0]-before)
                s['model_calls']+=row['backbone_forwards']
            else:row['status']='not_exactly_two_detector_candidates_withheld'
            save(folder,cp,s,t['key'],row)
            print('PMPose',t['key'],flush=True)
    finally:hook.remove()
    s['status']='complete';atomic_json(cp,s)


def flow(a):
    import torch
    from torchvision.models.optical_flow import raft_small,Raft_Small_Weights
    from buctd_domain import seed
    torch.set_num_threads(4);seed()
    plan,folder,cp,s=state(a,'flow')
    if s['status']=='complete':print('Flow cache verified, zero new inference');return
    path=a.root/'data/derived/two_athlete/models/raft_small_ct_v2/raft_small_C_T_V2-01064c6d.pth'
    expected='01064c6dba73b0fc9fc8edf772248560a00a3acfd62ac6677e9eeebad9680e27'
    if digest(path)!=expected:raise ValueError('Flow model changed')
    model=raft_small(weights=None).cuda().eval();model.load_state_dict(torch.load(path,weights_only=True),strict=True)
    transform=Raft_Small_Weights.C_T_V2.transforms();s['model_sha256']=expected
    for old,new in zip(plan['tasks'][42:],plan['tasks'][43:]):
        if new['key'] in s['completed']:continue
        rgb=[torch.from_numpy(np.ascontiguousarray(cv2.cvtColor(checked_image(t),cv2.COLOR_BGR2RGB))).permute(2,0,1) for t in (old,new)]
        first,second=transform(torch.stack(rgb),torch.stack(rgb[::-1]));start=time.perf_counter()
        with torch.inference_mode():fields=model(first.cuda(),second.cuda(),num_flow_updates=12)[-1].cpu().permute(0,2,3,1).numpy()
        if not np.isfinite(fields).all():raise ValueError('Nonfinite flow')
        s['model_calls']+=1
        save(folder,cp,s,new['key'],dict(previous=old['key'],current=new['key'],
             previous_image_sha256=old['image_sha256'],current_image_sha256=new['image_sha256'],
             seconds=time.perf_counter()-start),dict(forward=fields[0],backward=fields[1]))
        print('Flow',new['key'],flush=True)
    s['status']='complete';atomic_json(cp,s)


def buctd(a):
    import torch
    import paired_decoder_experiment_v1 as pair
    from paired_decoder_v1 import RuntimeHead,image_geometry
    from buctd_core import condition_points,prepare_inputs
    from buctd_domain import seed,verify
    from bjj_head_train import fingerprint
    from ai_owner_train import merged
    from ai_owner_model import candidate_peaks
    torch.set_num_threads(4);seed()
    plan,folder,cp,s=state(a,'buctd')
    if s['status']=='complete':print('BUCTD cache verified, zero new inference');return
    args=pair.defaults().parse_args(['--stage','report']);args.pair_output=a.root/'data/derived/two_athlete/paired_decoder_v1'
    prov,_,_=pair.contract(args)
    model,api=pair.prior.loaded(args,'fusion_robust',prov['prior'])
    decoder=pair.decoder(args,'independent').eval()
    dec_cp=verify(args.pair_output/'independent',pair.training_contract(args,prov,'independent'))
    weights=args.pair_output/'independent'/dec_cp['state_file']
    decoder.load_state_dict(torch.load(weights,weights_only=True)['learned'],strict=True)
    base=model.final_layer.base
    model.final_layer=RuntimeHead(base,decoder,np.stack([np.eye(3),np.eye(3)])).cuda().eval()
    for p in model.parameters():p.requires_grad_(False)
    before=fingerprint(model.state_dict());s['decoder_sha256']=digest(weights)
    for t in plan['tasks']:
        if t['key'] in s['completed']:continue
        people=candidates(a,t);row=dict(task=t,points=[],identity_verified=False,accuracy=None)
        if len(people)!=2:
            row['status']='not_exactly_two_current_candidates_withheld';save(folder,cp,s,t['key'],row);continue
        slots=[dict(current_rtmo=p,detector_box=p['box']) for p in people]
        xy,valid=condition_points(dict(slots=slots),'rtmo_upper',None)
        if min(valid.sum(1))<2:
            row['status']='insufficient_upper_support';save(folder,cp,s,t['key'],row);continue
        bgr=checked_image(t);rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        boxes=np.asarray([p['box'] for p in people],float)
        boxes[:,[0,2]]=np.clip(boxes[:,[0,2]],0,640);boxes[:,[1,3]]=np.clip(boxes[:,[1,3]],0,360)
        inp=prepare_inputs(rgb,boxes,xy,valid,api,'prenet')
        tensor=torch.from_numpy(inp[0]);cond=api[2].flip_hm(tensor[:,3:].clone(),api[1],torch.from_numpy(inp[3]).clone(),torch.from_numpy(inp[4]).clone())
        inputs=[tensor,torch.cat((tensor[:,:3].flip(3),cond),1)]
        predictions=[];start=time.perf_counter()
        with torch.inference_mode():
            for flip,x in enumerate(inputs):
                model.final_layer.geometry=image_geometry(inp[1],inp[2],api[2],bool(flip))
                predictions.append(model(x.cuda()).cpu().clone());s['model_calls']+=1
            maps=merged(*predictions)
        row.update(points=candidate_peaks(maps,inp[1],inp[2],api[2]),seconds=time.perf_counter()-start,
            input_sha256=[[hashlib.sha256(x.tobytes()).hexdigest() for x in tensor.numpy()] for tensor in inputs])
        save(folder,cp,s,t['key'],row,dict(maps=maps.numpy(),centers=inp[1],scales=inp[2]))
        print('BUCTD',t['key'],flush=True)
    if before!=fingerprint(model.state_dict()):raise ValueError('Frozen model changed')
    s.update(status='complete',frozen_fingerprint=before);atomic_json(cp,s)


def report(a):
    from collections import Counter
    from cross_model_temporal_v1 import SETTINGS,poses,raw_lower,cross,temporal
    from rotation_occlusion_review_v1 import render
    plan,folder,cp,s=state(a,'report')
    if s['status']=='complete':print('Report verified, zero inference');return
    if read(a.output/'preregistration.json')['settings']!=SETTINGS:raise ValueError('Post-hoc threshold change')
    for stage in ('rtmo','pmpose','flow','buctd'):
        _,_,_,check=state(a,stage)
        if check['status']!='complete':raise ValueError('Incomplete inference '+stage)
    oldflow=a.root/'data/derived/two_athlete/raft_flow_v1';flow_cp=read(oldflow/'checkpoint.json')
    if flow_cp['status']!='complete':raise ValueError('Old flow incomplete')
    previous=None;totals={};reasons=Counter();examples=[]
    for t in plan['tasks']:
        people=candidates(a,t)
        if t['cohort']=='reused_development':
            if digest(Path(t['baseline']))!=t['baseline_sha256']:raise ValueError('Changed baseline')
            pm=read(Path(t['baseline']))['conditions'].get('no_mask')
        else:pm=read(a.output/'pmpose'/(t['key']+'.json'))
        bp=read(a.output/'buctd'/(t['key']+'.json'))['points']
        row=dict(task=t,conditions=dict(BUCTD_independent80=bp,RTMO=[],PMPose_no_mask=[],cross_model=[],cross_model_temporal=[]),
            detector_candidates=len(people),independent_accuracy=None,global_identity_verified=False,clinical_warning=None)
        cx=None
        if len(people)==2 and pm and pm.get('xy') is not None:
            rxy,pxy,rv,pv=poses(people,pm)
            row['conditions']['RTMO']=raw_lower(rxy,rv,'RTMO')
            row['conditions']['PMPose_no_mask']=raw_lower(pxy,pv,'PMPose_no_mask')
            cx=cross(people,pm);row['cross_diagnostics']=cx
            row['conditions']['cross_model']=cx['points']
            if previous is not None and previous['task']['clip']==t['clip']:
                old=previous['task'];cache=None
                if t['cohort']=='reused_development':
                    rec=flow_cp['completed'].get(f"{t['clip']}_{t['sequence_index']:02d}")
                    if rec and rec['from_frame']==old['frame'] and rec['to_frame']==t['frame']:
                        cache=oldflow/rec['file']
                        if digest(cache)!=rec['sha256']:raise ValueError('Changed cached flow')
                        for key,task in (('from_gray_sha256',old),('to_gray_sha256',t)):
                            gray=cv2.cvtColor(checked_image(task),cv2.COLOR_BGR2GRAY)
                            if hashlib.sha256(gray.tobytes()).hexdigest()!=rec[key]:raise ValueError('Flow/RGB pair mismatch')
                else:
                    meta=read(a.output/'flow'/(t['key']+'.json'))
                    if meta['previous']==old['key'] and meta['previous_image_sha256']==old['image_sha256'] and meta['current_image_sha256']==t['image_sha256']:
                        cache=a.output/'flow'/(t['key']+'.npz')
                if cache is not None and previous['cross'] is not None:
                    with np.load(cache,allow_pickle=False) as fields:
                        tm=temporal(old,t,previous['people'],people,previous['cross']['points'],cx['points'],fields['forward'],fields['backward'])
                    row['temporal_diagnostics']=tm;row['conditions']['cross_model_temporal']=tm['points']
            for d in cx['decisions']:reasons.update(d['reasons'])
        previous=dict(task=t,people=people,cross=cx) if cx is not None else None
        cohort=t['cohort'];stats=totals.setdefault(cohort,dict(frames=0,exactly_two_detector_frames=0,upper_matches=0,
            candidate_counts={arm:0 for arm in row['conditions']},candidate_frame_counts={arm:0 for arm in row['conditions']}))
        stats['frames']+=1;stats['exactly_two_detector_frames']+=int(len(people)==2)
        stats['upper_matches']+=int(cx is not None and cx['association']['mapping'] is not None)
        for arm,points in row['conditions'].items():
            stats['candidate_counts'][arm]+=len(points);stats['candidate_frame_counts'][arm]+=int(bool(points))
        save(folder,cp,s,t['key'],row)
        if t['sequence_index'] in (2,10,18):
            name=t['key']+'.jpg';render(Image.open(t['image']).convert('RGB'),
                {'original RGB':[],**row['conditions']},columns=3).save(folder/name,quality=95)
            s['files'][name]=digest(folder/name);examples.append(name)
    summary=dict(settings=SETTINGS,cohorts=totals,withholding_reasons=dict(reasons),
        all_observations=63,fresh_full_RGB_forwards={stage:read(a.output/stage/'checkpoint.json')['model_calls'] for stage in ('rtmo','pmpose','flow','buctd')},
        optimizer_updates=0,new_human_labels=0,independent_accuracy=None,identity_switches=None,
        clinical_warning=None,operating_pipeline_changed=False,examples=examples,
        interpretation='Counts measure candidate coverage only, not recall, precision, athlete recognition or correctness.',
        automatic_agreement_is_not_ground_truth=True,source_participant_overlap_unresolved=True,
        no_future_frame_support=True,flow_only_filled_points=0)
    atomic_json(folder/'summary.json',summary);s['files']['summary.json']=digest(folder/'summary.json')
    s['status']='complete';atomic_json(cp,s);print(summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('prepare','rtmo','pmpose','flow','buctd','report'))
    p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--intake',type=Path)
    a=p.parse_args();a.output=a.output.resolve();a.output.mkdir(parents=True,exist_ok=True)
    lock=a.output/'.running.lock'
    with lock.open('x') as f:f.write(str(__import__('os').getpid()))
    try:globals()[a.stage](a)
    finally:lock.unlink()
