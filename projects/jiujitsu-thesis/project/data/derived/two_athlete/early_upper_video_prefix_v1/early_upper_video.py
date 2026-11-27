"""Frozen early/late video comparison with cached detector proposals and new sources."""
import argparse
import copy
import os
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np
import torch
from PIL import Image,ImageDraw

from early_upper_experiment import CODE as TRAIN_CODE,setup
from early_upper_conditioning import capture_prefix
from bjj_head_train import save_state
from contact_pose_learning import verified,model_setup,meta_values
from contact_pose_probe import automatic_pair
from environment_pose_probe import RTMO_SHA,verify_vendor
from rtmo_probe import decode,VENDOR_COMMIT
from video_batch_prepare import verify_receipt
from prompt_feature_adapter import gaussian_prompts,decode_original
from recovery_probe import atomic_json,digest,read

ARMS=('base','late_prompt','early_zero','early_prompt')
CODE=tuple(sorted(set(TRAIN_CODE+('early_upper_video.py','contact_pose_probe.py',
    'environment_pose_probe.py','rtmo_probe.py','upper_hypothesis_groups.py','video_batch_prepare.py'))))
TAIL_FRACTIONS=(.90,.94,.98)


def image_path(record,folder):
    if record.get('local_image'):
        path=(folder/record['local_image']).resolve()
        if not path.is_relative_to(folder.resolve()):raise ValueError('Unsafe local frame')
        return path
    return Path(record['image'])


def state_for(args,provenance):
    path=args.output/'progress.json'
    if path.exists():
        cp=read(path)
        for name,sha in cp['files'].items():
            if Path(name).name!=name or digest(args.output/name)!=sha:raise ValueError('Changed video artifact')
        if cp['provenance']!=provenance:raise ValueError('Changed video contract')
        return cp
    if any(p.name!='.running.lock' for p in args.output.iterdir()):raise ValueError('Use new output')
    cp=dict(provenance=provenance,files={},entries=[],status='in_progress')
    for n in CODE:
        shutil.copyfile(Path(__file__).with_name(n),args.output/n);cp['files'][n]=digest(args.output/n)
    atomic_json(path,cp);return cp


def register(folder,cp,names):
    for n in names:cp['files'][n]=digest(folder/n)
    atomic_json(folder/'progress.json',cp)


def make_plan(args,cp):
    tasks=[]
    for i in range(12):
        r=read(args.reference/f'case_{i:03d}.json')
        tasks.append({k:r[k] for k in ('video_id','frame','pts_s','image','image_sha256')})
        tasks[-1].update(reference_index=i,cohort='previous_development')
    intake=read(args.sources/'checkpoint.json')
    for vid,sha in intake['receipts'].items():
        folder=args.sources/vid;receipt=read(folder/'receipt.json')
        if digest(folder/'receipt.json')!=sha:raise ValueError('Source receipt changed')
        verify_receipt(folder,receipt)
        for r in receipt['samples']:
            tasks.append(dict(video_id=vid,frame=r['source_frame_index'],pts_s=r['pts_s'],
                image=str(folder/r['file']),image_sha256=r['sha256'],reference_index=None,cohort='new_fixed_fractions'))
        timestamps=read(folder/'timestamps.json');frames=timestamps['frames']
        indices=[int(f*(len(frames)-1)) for f in TAIL_FRACTIONS]
        cap=cv2.VideoCapture(str(Path(receipt['source_path'])))
        try:
            index=0;found=0
            while index<=max(indices):
                ok,frame=cap.read()
                if not ok:raise ValueError('Tail decode failed')
                if index in indices:
                    name=f'tail_{vid}_{index:05d}.png'
                    ok,encoded=cv2.imencode('.png',frame)
                    if not ok:raise ValueError('Tail encode failed')
                    encoded.tofile(str(args.output/name));cp['files'][name]=digest(args.output/name)
                    tasks.append(dict(video_id=vid,frame=index,pts_s=frames[index]['pts_s'],
                        image=str((args.output/name).resolve()),local_image=name,
                        image_sha256=cp['files'][name],reference_index=None,cohort='targeted_tail_not_random'))
                    found+=1
                index+=1
            if found!=3:raise ValueError('Missing tail samples')
        finally:cap.release()
    if len(tasks)!=21 or len({(r['video_id'],r['frame']) for r in tasks})!=21:
        raise ValueError('Expected twelve old and nine new distinct frames')
    atomic_json(args.output/'plan.json',dict(tasks=tasks,tail_fractions=list(TAIL_FRACTIONS),
        tail_selection='late fight candidates after raw six-sample visual review, before trained model outputs',
        split='development_only',independent_ground_truth=False,training_eligible=False))
    register(args.output,cp,['plan.json']);return tasks


def prepare(args):
    reference_cp=verified(args.reference)
    if reference_cp['completed']!=list(range(12)):raise ValueError('Previous probe incomplete')
    intake=read(args.sources/'checkpoint.json')
    if intake['status']!='complete' or len(intake['receipts'])!=1:raise ValueError('One new prepared source required')
    provenance=dict(reference_sha256=digest(args.reference/'progress.json'),
        sources_sha256=digest(args.sources/'checkpoint.json'),tail_fractions=list(TAIL_FRACTIONS),
        ort_runtime=str(args.ort_runtime.resolve()),code={n:digest(Path(__file__).with_name(n)) for n in CODE})
    cp=state_for(args,provenance)
    if cp['status']=='complete':print('Video prefix cache verified without inference');return
    tasks=read(args.output/'plan.json')['tasks'] if 'plan.json' in cp['files'] else make_plan(args,cp)
    sys.path.insert(0,str(args.ort_runtime.resolve()))
    common=args.root/'data/derived/two_athlete';vendor=common/'vendor/rtmlib'
    weight=common/'models/rtmo_l_body7_640/end2end.onnx'
    if digest(weight)!=RTMO_SHA:raise ValueError('RTMO weights changed')
    verify_vendor(vendor,VENDOR_COMMIT);sys.path.insert(0,str(vendor))
    from rtmlib import RTMO
    from rtmlib.tools.object_detection.post_processings import multiclass_nms
    rtmo=RTMO(str(weight),model_input_size=(640,640),backend='onnxruntime',device='cpu')
    model=model_setup(args.root)
    from mmengine.dataset import Compose,pseudo_collate
    pipeline=Compose([dict(type='LoadImage'),dict(type='GetBBoxCenterScale'),
        dict(type='TopdownAffine',input_size=(192,256),use_udp=True),dict(type='PackPoseInputs')])
    for i in range(len(cp['entries']),len(tasks)):
        task=tasks[i];path=image_path(task,args.output)
        if digest(path)!=task['image_sha256']:raise ValueError('Frame changed')
        image=cv2.imdecode(np.fromfile(str(path),np.uint8),cv2.IMREAD_COLOR);h,w=image.shape[:2]
        reused=task['reference_index'] is not None
        if reused:
            previous=read(args.reference/f"case_{task['reference_index']:03d}.json")
            candidates=previous['raw_candidates']
        else:
            actual,ratio=rtmo.preprocess(image);raw=rtmo.inference(actual)
            candidates=[dict(xy=c['raw_xy'],scores=c['raw_keypoint_scores'],box=c['box_xyxy'])
                for c in decode(raw,ratio,[0,0],multiclass_nms)]
        pair,groups=automatic_pair(candidates,w,h)
        if reused and (pair!=previous['proposal'] or groups!=previous['upper_groups']):
            raise ValueError('Earlier automatic pair changed')
        record=dict(task,index=i,raw_candidates=candidates,proposal=pair,upper_groups=groups,
            rtmo_cache_reused=reused,status='withheld_insufficient_upper',
            identity_verified=False,measurement_eligible=False,risk_warning=None)
        entry=dict(eligible=pair is not None)
        if pair:
            info=copy.deepcopy(model.dataset_meta)
            info.update(img=image.copy(),bbox=np.asarray([pair['box']],np.float32),bbox_score=np.ones(1,np.float32))
            data=model.data_preprocessor(pseudo_collate([pipeline(info)]),training=False)
            meta=meta_values(data['data_samples'][0]);tokens,features=capture_prefix(model,data['inputs'])
            maps,counts=gaussian_prompts(pair['anchors'],meta['input_center'],meta['input_scale'])
            if reused:
                with np.load(args.reference/f"raw_{task['reference_index']:03d}.npz") as arrays:
                    if not np.array_equal(features.numpy(),arrays['features']) or not np.array_equal(maps,arrays['prompts']) or not np.array_equal(data['inputs'].numpy(),arrays['actual_maskpose_input']):
                        raise ValueError('Earlier same-box/input/features changed')
            entry.update(tokens=tokens,features=features,prompts=torch.from_numpy(maps),actual_input=data['inputs'])
            record.update(status='predicted_unverified',metadata=meta,prompt_counts=counts,
                exact_suffix_replay=True,exact_previous_features=True if reused else None)
        if not reused:
            entry.update(rtmo_dets=torch.from_numpy(raw[0]),rtmo_poses=torch.from_numpy(raw[1]),
                         rtmo_actual_input=torch.from_numpy(actual),rtmo_ratio=float(ratio))
        name=f'entry_{i:03d}.pt';recordname=f'case_{i:03d}.json'
        save_state(args.output/name,entry);atomic_json(args.output/recordname,record)
        cp['entries'].append(dict(index=i,eligible=entry['eligible'],reused_detector=reused))
        register(args.output,cp,[name,recordname]);print(f'Video prefix {i+1}/21; eligible={entry["eligible"]}',flush=True)
    cp['status']='complete';atomic_json(args.output/'progress.json',cp)


def render(image,record):
    sheet=Image.new('RGB',(1600,820),'white');draw=ImageDraw.Draw(sheet)
    draw.text((8,5),f"{record['video_id']} f{record['frame']} | A/B HYPOTHESES, NOT VERIFIED ATHLETES",fill='black')
    edges=((5,6),(5,11),(6,12),(11,13),(13,15),(12,14),(14,16))
    for col,arm in enumerate(ARMS):
        for row in range(2):
            canvas=image.copy();predictions=record['predictions'].get(arm)
            if predictions:
                pred=predictions[row];xy=np.asarray(pred['xy']);scores=np.asarray(pred['scores'])
                good=(scores>=.3)&np.isfinite(xy).all(1)&(xy[:,0]>=0)&(xy[:,0]<canvas.shape[1])&(xy[:,1]>=0)&(xy[:,1]<canvas.shape[0])
                color=((0,210,255),(255,40,170))[row]
                for a,b in edges:
                    if good[a] and good[b]:cv2.line(canvas,tuple(np.rint(xy[a]).astype(int)),tuple(np.rint(xy[b]).astype(int)),color,3)
                for j in (5,6,11,12,13,14,15,16):
                    if good[j]:
                        p=tuple(np.rint(xy[j]).astype(int));cv2.circle(canvas,p,4,color,-1)
                        cv2.putText(canvas,str(j),p,cv2.FONT_HERSHEY_SIMPLEX,.35,(255,255,255),1)
            tile=Image.fromarray(cv2.cvtColor(canvas,cv2.COLOR_BGR2RGB));tile.thumbnail((390,350))
            sheet.paste(tile,(400*col+(400-tile.width)//2,55+row*385+(350-tile.height)//2))
            draw.text((400*col+7,30+row*385),arm+' / '+str(row)+' / '+record['status'],fill='black')
    return sheet


def evaluate(args):
    cache_cp=verified(args.cache)
    folders=(args.late,args.zero,args.early);modes=ARMS[1:]
    cps=[verified(folder) for folder in folders]
    if any(cp['step']!=96 or cp['provenance']['mode']!=mode for cp,mode in zip(cps,modes)):
        raise ValueError('Wrong completed model conditions')
    provenance=dict(cache_sha256=digest(args.cache/'progress.json'),
        checkpoint_sha256={mode:digest(folder/'step_00096.pt') for mode,folder in zip(modes,folders)},
        code={n:digest(Path(__file__).with_name(n)) for n in CODE},score_threshold=.3,
        independent_ground_truth=False,automatic_deployment=False)
    cp=state_for(args,provenance)
    if cp['status']=='complete':print('Early video comparison verified without inference');return
    model,_,_=setup(args.root);heads=[];bridges=[]
    for folder in folders:
        _,head,bridge=setup(args.root);saved=torch.load(folder/'step_00096.pt',weights_only=True)
        head.load_state_dict(saved['head'],strict=True);bridge.adapter.load_state_dict(saved['adapter'],strict=True)
        heads.append(head.eval());bridges.append(bridge.eval())
    for i in range(len(cp['entries']),21):
        source=read(args.cache/f'case_{i:03d}.json');entry=torch.load(args.cache/f'entry_{i:03d}.pt',weights_only=True)
        record=dict(source,predictions={},accuracy=None,coordinate_kind='model_predicted_unverified')
        if entry['eligible']:
            with torch.no_grad():
                features=entry['features'].expand(2,-1,-1,-1)
                outputs=[model.head((features,))]
                for mode,head,bridge in zip(modes,heads,bridges):
                    outputs.append(head((bridge(model.backbone,entry['tokens'],entry['features'],entry['prompts'],mode),)))
                swapped=heads[-1]((bridges[-1](model.backbone,entry['tokens'],entry['features'],entry['prompts'].flip(0),'early_prompt'),))
            if not torch.equal(outputs[0][0],outputs[0][1]) or not torch.equal(outputs[2][0],outputs[2][1]) or not torch.equal(swapped,outputs[3].flip(0)):
                raise ValueError('Base/zero equality or prompt exchange failed')
            for arm,out in zip(ARMS,outputs):record['predictions'][arm]=decode_original(model,out,source['metadata'])
            rawname=f'raw_{i:03d}.npz';np.savez_compressed(args.output/rawname,heatmaps=torch.stack(outputs).numpy(),swapped=swapped.numpy())
            cp['files'][rawname]=digest(args.output/rawname);record.update(base_exact=True,zero_exact=True,swap_exact=True)
        path=image_path(source,args.cache)
        if digest(path)!=source['image_sha256']:raise ValueError('Evaluation image changed')
        image=cv2.imdecode(np.fromfile(str(path),np.uint8),cv2.IMREAD_COLOR)
        name=f'case_{i:03d}.json';pic=f'compare_{i:03d}.jpg'
        atomic_json(args.output/name,record);render(image,record).save(args.output/pic,quality=95)
        cp['entries'].append(dict(index=i,eligible=entry['eligible']));register(args.output,cp,[name,pic])
        print(f'Early video comparison {i+1}/21; {record["status"]}',flush=True)
    summary=dict(frames=21,old_frames=12,new_frames=9,new_videos=1,
        predicted_upper_pairs=sum(e['eligible'] for e in cp['entries']),
        identity_verified=False,accuracy=None,athlete_pair_accuracy=None,automatic_deployment=False)
    atomic_json(args.output/'summary.json',summary);cp['status']='complete';register(args.output,cp,['summary.json'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','evaluate'));parser.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    parser.add_argument('--output',type=Path,required=True)
    for name in ('reference','sources','ort-runtime','cache','late','zero','early'):parser.add_argument('--'+name,type=Path)
    args=parser.parse_args();required=('reference','sources','ort_runtime') if args.stage=='prepare' else ('cache','late','zero','early')
    if any(getattr(args,k) is None for k in required):parser.error('Missing stage inputs')
    torch.set_num_threads(4);args.output.mkdir(parents=True,exist_ok=True)
    lock=args.output/'.running.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    try:
        os.write(fd,str(os.getpid()).encode('ascii'));os.close(fd)
        (prepare if args.stage=='prepare' else evaluate)(args)
    finally:lock.unlink()
