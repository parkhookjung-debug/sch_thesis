"""Same-input checkpoint comparison on new public development sources."""
import argparse
import copy
import os
from pathlib import Path
import shutil
import sys
import time

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

from contact_pose_learning import verified, setup_train, CODE as TRAIN_CODE
from prompt_feature_adapter import gaussian_prompts, decode_original
from prompt_feature_experiment import meta_values
from environment_pose_probe import RTMO_SHA, verify_vendor
from rtmo_probe import decode, VENDOR_COMMIT
from recovery_probe import atomic_json, digest, read
from upper_hypothesis_groups import group_candidates, observation, UPPER
from video_batch_prepare import verify_receipt

MODEL_ARMS = ('base', 'easy_clean', 'contact_clean', 'contact_occlusion')
CODE = tuple(sorted(set(TRAIN_CODE+('contact_pose_probe.py','upper_hypothesis_groups.py',
                    'environment_pose_probe.py','rtmo_probe.py','video_batch_prepare.py'))))


def automatic_pair(candidates, width, height):
    grouped = group_candidates(candidates,width,height)
    eligible = [g for g in grouped['groups'] if g['upper_group_eligible']]
    # Development proposal only: shoulder size is not athlete/referee identification.
    eligible.sort(key=lambda g:(-observation(candidates[g['representative']],width,height)['scale'],
                                g['representative']))
    if len(eligible) < 2:
        return None, grouped
    pair = [candidates[g['representative']] for g in eligible[:2]]
    anchors = [[p['xy'][j] for j in UPPER if observation(p,width,height)['valid'][j]] for p in pair]
    boxes = np.array([p['box'] for p in pair])
    if boxes.shape!=(2,4) or not np.isfinite(boxes).all():
        raise ValueError('Finite current detector boxes required')
    box = np.r_[boxes[:,:2].min(0), boxes[:,2:].max(0)]
    box[:2] = np.maximum(box[:2],0); box[2:] = np.minimum(box[2:],[width,height])
    if (box[2:]<=box[:2]).any():
        return None, grouped
    return dict(box=box.tolist(),anchors=anchors,
        representatives=[g['representative'] for g in eligible[:2]],
        selection='two_largest_current_shoulder_spans_not_verified_athletes'), grouped


def comparison(image, record):
    sheet = Image.new('RGB',(1600,520),'white')
    draw = ImageDraw.Draw(sheet)
    draw.text((8,5),f"{record['video_id']} f{record['frame']} | AUTO UPPER PAIR / NOT GT / NO RISK WARNING",fill='black')
    for col,arm in enumerate(MODEL_ARMS):
        canvas = image.copy()
        for person,pred in enumerate(record['predictions'].get(arm,[])):
            xy = np.asarray(pred['xy']); scores = np.asarray(pred['scores'])
            good = (scores>=.3)&np.isfinite(xy).all(1)&(xy[:,0]>=0)&(xy[:,0]<canvas.shape[1])&(xy[:,1]>=0)&(xy[:,1]<canvas.shape[0])
            color = ((0,210,255),(255,40,170))[person]
            for a,b in ((5,6),(5,11),(6,12),(11,13),(13,15),(12,14),(14,16)):
                if good[a] and good[b]:
                    cv2.line(canvas,tuple(np.rint(xy[a]).astype(int)),tuple(np.rint(xy[b]).astype(int)),color,3)
            for j in (5,6,11,12,13,14,15,16):
                if good[j]:
                    p=tuple(np.rint(xy[j]).astype(int)); cv2.circle(canvas,p,4,color,-1)
                    cv2.putText(canvas,str(j),p,cv2.FONT_HERSHEY_SIMPLEX,.35,(255,255,255),1)
        tile = Image.fromarray(cv2.cvtColor(canvas,cv2.COLOR_BGR2RGB)); tile.thumbnail((390,440))
        sheet.paste(tile,(col*400+(400-tile.width)//2,45+(440-tile.height)//2))
        extra = ' + spatial' if record['spatial_loss_weights'].get(arm,0) else ''
        draw.text((col*400+6,25),arm+extra+' | '+record['status'],fill='black')
    return sheet


def run(args):
    if args.ort_runtime:
        sys.path.insert(0,str(args.ort_runtime.resolve()))
    intake = read(args.sources/'checkpoint.json')
    if intake['status'] != 'complete':
        raise ValueError('Prepared sources required')
    tasks = []
    for vid,sha in intake['receipts'].items():
        folder=args.sources/vid; receipt=read(folder/'receipt.json')
        if digest(folder/'receipt.json')!=sha:
            raise ValueError('Receipt changed')
        verify_receipt(folder,receipt)
        for row in receipt['samples']:
            tasks.append(dict(video_id=vid,frame=row['source_frame_index'],pts_s=row['pts_s'],
                image=str(folder/row['file']),image_sha256=row['sha256']))
    learned = [args.easy,args.clean,args.occlusion]
    cps = [verified(p) for p in learned]
    for cp,arm in zip(cps,MODEL_ARMS[1:]):
        if cp['step']!=96 or cp['provenance']['arm']!=arm:
            raise ValueError('Wrong training condition')
    if len({c['provenance']['cache_sha256'] for c in cps})!=1:
        raise ValueError('Different training cache')
    provenance=dict(sources_sha256=digest(args.sources/'checkpoint.json'),
        checkpoint_sha256=[digest(p/'step_00096.pt') for p in learned],
        spatial_loss_weights={arm:c['provenance'].get('spatial_loss_weight',0.) for arm,c in zip(MODEL_ARMS[1:],cps)},
        code={n:digest(Path(__file__).with_name(n)) for n in CODE},
        automatic_pair_policy='two_largest_current_shoulder_spans',score_threshold=.3,
        ort_runtime=str(args.ort_runtime.resolve()) if args.ort_runtime else None,
        independent_ground_truth=False,split='development_only',training_eligible=False)
    path=args.output/'progress.json'
    if path.exists():
        cp=read(path)
        for name,sha in cp['files'].items():
            if Path(name).name!=name or digest(args.output/name)!=sha:
                raise ValueError('Probe artifact changed')
        if cp['provenance']!=provenance:
            raise ValueError('Probe provenance changed')
        if cp['completed'] != list(range(len(cp['completed']))) or len(cp['completed'])>len(tasks):
            raise ValueError('Invalid probe cursor')
        if cp['status']=='complete':
            if len(cp['completed'])!=len(tasks): raise ValueError('Premature completion')
            print('Completed new-source comparison verified without inference'); return
    else:
        if any(p.name!='.running.lock' for p in args.output.iterdir()): raise ValueError('Use new output')
        cp=dict(provenance=provenance,files={},completed=[],status='in_progress')
        for name in CODE:
            shutil.copyfile(Path(__file__).with_name(name),args.output/name)
            cp['files'][name]=digest(args.output/name)
        atomic_json(args.output/'plan.json',dict(tasks=tasks,selection_before_model_outputs=True,
            accuracy=None,technique_labels=None,identity_verified=False))
        cp['files']['plan.json']=digest(args.output/'plan.json'); atomic_json(path,cp)
    common=args.root/'data/derived/two_athlete'
    rt_weights=common/'models/rtmo_l_body7_640/end2end.onnx'
    vendor=common/'vendor/rtmlib'
    if digest(rt_weights)!=RTMO_SHA: raise ValueError('RTMO weights changed')
    verify_vendor(vendor,VENDOR_COMMIT); sys.path.insert(0,str(vendor))
    from rtmlib import RTMO
    from rtmlib.tools.object_detection.post_processings import multiclass_nms
    rtmo=RTMO(str(rt_weights),model_input_size=(640,640),backend='onnxruntime',device='cpu')
    model,_,_=setup_train(args.root)
    heads,adapters=[],[]
    for folder in learned:
        _,head,adapter=setup_train(args.root)
        saved=torch.load(folder/'step_00096.pt',weights_only=True)
        head.load_state_dict(saved['head'],strict=True); adapter.load_state_dict(saved['adapter'],strict=True)
        heads.append(head.eval()); adapters.append(adapter.eval())
    from mmengine.dataset import Compose, pseudo_collate
    pipeline=Compose([dict(type='LoadImage'),dict(type='GetBBoxCenterScale'),
        dict(type='TopdownAffine',input_size=(192,256),use_udp=True),dict(type='PackPoseInputs')])
    for index in range(len(cp['completed']),len(tasks)):
        task=tasks[index]; imagepath=Path(task['image'])
        if digest(imagepath)!=task['image_sha256']: raise ValueError('Frame changed')
        image=cv2.imdecode(np.fromfile(str(imagepath),np.uint8),cv2.IMREAD_COLOR)
        height,width=image.shape[:2]; start=time.perf_counter()
        actual,ratio=rtmo.preprocess(image); raw=rtmo.inference(actual)
        detected=decode(raw,ratio,[0,0],multiclass_nms)
        candidates=[dict(xy=c['raw_xy'],scores=c['raw_keypoint_scores'],box=c['box_xyxy']) for c in detected]
        rt_ms=1000*(time.perf_counter()-start)
        proposed,groups=automatic_pair(candidates,width,height)
        record=dict(task,index=index,raw_candidates=candidates,upper_groups=groups,proposal=proposed,
            spatial_loss_weights=provenance['spatial_loss_weights'],
            predictions={},status='withheld_insufficient_upper',rtmo_ms=rt_ms,
            identity_verified=False,measurement_eligible=False,accuracy=None,risk_warning=None)
        arrays=dict(rtmo_dets=raw[0],rtmo_poses=raw[1],rtmo_actual_input=actual,ratio=ratio)
        if proposed:
            info=copy.deepcopy(model.dataset_meta)
            info.update(img=image.copy(),bbox=np.asarray([proposed['box']],np.float32),bbox_score=np.ones(1,np.float32))
            data=model.data_preprocessor(pseudo_collate([pipeline(info)]),training=False)
            meta=meta_values(data['data_samples'][0]); start=time.perf_counter()
            with torch.no_grad():
                feat=model.extract_feat(data['inputs'])[0]
                maps,counts=gaussian_prompts(proposed['anchors'],meta['input_center'],meta['input_scale'],tuple(feat.shape[-2:]))
                prompts=torch.from_numpy(maps); repeated=feat.expand(2,-1,-1,-1)
                outputs=[model.head((repeated,))]+[h((a(repeated,prompts),)) for h,a in zip(heads,adapters)]
                swapped=heads[2]((adapters[2](repeated,prompts.flip(0)),))
            if not torch.equal(swapped,outputs[-1].flip(0)): raise ValueError('Prompt swap failed')
            arrays.update(actual_maskpose_input=data['inputs'].numpy(),features=feat.numpy(),
                prompts=maps,heatmaps=torch.stack(outputs).numpy(),swapped=swapped.numpy())
            record.update(status='predicted_unverified',prompt_counts=counts,
                comparison_forward_ms=1000*(time.perf_counter()-start),metadata=meta,swap_exact=True)
            for arm,output in zip(MODEL_ARMS,outputs):
                record['predictions'][arm]=decode_original(model,output,meta)
        name=f'case_{index:03d}.json'; pic=f'compare_{index:03d}.jpg'; rawname=f'raw_{index:03d}.npz'
        atomic_json(args.output/name,record); comparison(image,record).save(args.output/pic,quality=95)
        np.savez_compressed(args.output/rawname,**arrays)
        for n in (name,pic,rawname):cp['files'][n]=digest(args.output/n)
        cp['completed'].append(index); atomic_json(path,cp)
        print(f'New-source comparison {index+1}/{len(tasks)}: {record["status"]}',flush=True)
    rows=[read(args.output/f'case_{i:03d}.json') for i in range(len(tasks))]
    summary=dict(frames=len(tasks),new_videos=len(intake['receipts']),rtmo_forwards=len(tasks),
        maskpose_backbone_forwards=sum(r['proposal'] is not None for r in rows),
        head_batch2_forwards=5*sum(r['proposal'] is not None for r in rows),
        predicted_upper_pairs=sum(r['proposal'] is not None for r in rows),
        withheld_frames=sum(r['proposal'] is None for r in rows),accuracy=None,
        athlete_pair_accuracy=None,independent_ground_truth=False,automatic_deployment=False)
    atomic_json(args.output/'summary.json',summary);cp['files']['summary.json']=digest(args.output/'summary.json')
    cp['status']='complete';atomic_json(path,cp)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    parser.add_argument('--ort-runtime',type=Path)
    for name in ('sources','easy','clean','occlusion','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();torch.set_num_threads(4)
    args.output.mkdir(parents=True,exist_ok=True)
    lock=args.output/'.running.lock'
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    try:
        os.write(fd,str(os.getpid()).encode('ascii'));os.close(fd)
        run(args)
    finally:
        lock.unlink()
