"""Same-box feature adapter comparison on cached video, with automatic upper prompts."""
import argparse
import copy
import os
from pathlib import Path
import shutil

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

import tracked_pose_refine as refine
from prompt_feature_adapter import PromptFeatureAdapter, gaussian_prompts, decode_original
from prompt_feature_experiment import model_setup, meta_values, input_picture, check_files, CODE as TRAIN_CODE
from maskpose_probe import EDGES
from recovery_probe import atomic_json, digest, read
from torso_temporal import validate_progress, save_case, finish

ARMS = ('base_same_box','feature_only','upper_conditioned')
CODE = tuple(sorted(set(TRAIN_CODE+refine.CODE+('prompt_feature_video.py',))))


def union_mask_boxes(record, source_index):
    if record['index'] != source_index:
        raise ValueError('Mask box observation mismatch')
    boxes = np.asarray([b for b in record['mask_boxes'] if b is not None], dtype=float)
    if (boxes.ndim != 2 or boxes.shape[1] != 4 or not np.isfinite(boxes).all()
            or not (boxes[:, 2:] > boxes[:, :2]).all()):
        raise ValueError('No valid current mask region')
    return np.r_[boxes[:, :2].min(0), boxes[:, 2:].max(0)].tolist()


def load_adapter(folder):
    cp=read(folder/'progress.json')
    check_files(folder,cp)
    if cp['status']!='complete' or cp['step']!=96:
        raise ValueError('Completed adapter required')
    adapter=PromptFeatureAdapter().eval()
    state=torch.load(folder/'step_00096.pt',map_location='cpu',weights_only=True)
    if state['provenance']!=cp['provenance']:
        raise ValueError('Checkpoint mismatch')
    adapter.load_state_dict(state['adapter'],strict=True)
    return adapter


def picture(rgb, record):
    sheet=Image.new('RGB',(1500,1050),'white')
    box=record['box']
    x0,y0,x1,y1=map(int,box)
    for col,arm in enumerate(ARMS):
        for row in range(2):
            canvas=rgb.copy()
            pred=record['predictions'][arm][row]
            if pred['xy'] is not None:
                xy=np.asarray(pred['xy'])
                color=(0,195,220) if row==0 else (240,65,65)
                visible=(np.isfinite(xy).all(axis=1)&(xy[:,0]>=0)&(xy[:,0]<canvas.shape[1])&
                         (xy[:,1]>=0)&(xy[:,1]<canvas.shape[0]))
                for a,b in EDGES:
                    if visible[a] and visible[b]:
                        cv2.line(canvas,tuple(np.rint(xy[a]).astype(int)),tuple(np.rint(xy[b]).astype(int)),color,3)
                for j in range(5,17):
                    if visible[j]:
                        point=tuple(np.rint(xy[j]).astype(int))
                        cv2.circle(canvas,point,4,color,-1)
                        cv2.putText(canvas,str(j),point,cv2.FONT_HERSHEY_SIMPLEX,.35,(255,255,255),1)
            for p in record['anchors'][row]:
                cv2.drawMarker(canvas,tuple(np.rint(p).astype(int)),(255,230,0),cv2.MARKER_CROSS,16,2)
            tile=Image.fromarray(canvas[y0:y1,x0:x1])
            tile.thumbnail((485,440))
            sheet.paste(tile,(col*500+(500-tile.width)//2,65+row*490))
            ImageDraw.Draw(sheet).text((col*500+7,42+row*490),arm+' / '+ 'AB'[row]+' / '+pred['status'],fill='black')
    ImageDraw.Draw(sheet).text((8,8),f"{record['video']} frame {record['frame']} | same RGB/crop; different target upper prompts | NOT verified",fill='black')
    ImageDraw.Draw(sheet).text((8,1025),'5/6 shoulder, 7/8 elbow, 9/10 wrist, 11/12 hip, 13/14 knee, 15/16 ankle. Yellow crosses: automatic upper prompts.',fill='black')
    return sheet


def run(args):
    common=args.root/'data/derived/two_athlete'
    obs_dir=common/'torso_temporal_observations_v1'
    tracks_dir=common/'learned_identity_selective_v1'
    boxes_dir=common/'tracked_pose_refine_v1/pose'
    sam_dir=common/'tracked_pose_refine_v1/sam'
    plan=refine.PLAN if args.crop_mode=='current_mask_union' else list(range(42))
    expected=len(plan)
    for path, count in ((obs_dir,42),(tracks_dir,42),(boxes_dir,12),(sam_dir,12)):
        cp=read(path/'progress.json')
        validate_progress(path,cp,count)
        if cp['status']!='complete':
            raise ValueError('Incomplete source')
    for folder,arm in ((args.control,'zero_control'),(args.conditioned,'conditioned')):
        cp=read(folder/'progress.json')
        check_files(folder,cp)
        if cp['status']!='complete' or cp['provenance']['arm']!=arm:
            raise ValueError('Wrong adapter condition')
    provenance=dict(observations=digest(obs_dir/'progress.json'),tracks=digest(tracks_dir/'progress.json'),
                    boxes=digest(boxes_dir/'progress.json'),sam=digest(sam_dir/'progress.json'),control=digest(args.control/'progress.json'),
                    conditioned=digest(args.conditioned/'progress.json'),
                    code={n:digest(Path(__file__).with_name(n)) for n in CODE},
                    upper_ids_openpose=[0,5,2],minimum_current_anchors=2,flip_test=False,
                    crop_mode=args.crop_mode,observation_indices=plan,
                    automatic_deployment=False)
    path=args.output/'progress.json'
    if path.exists():
        cp=read(path)
        validate_progress(args.output,cp,expected)
        if cp['provenance']!=provenance:
            raise ValueError('Changed video comparison')
        if cp['status']=='complete':
            print('Video comparison complete; verified without inference')
            return
    else:
        if any(p.name!='.running.lock' for p in args.output.iterdir()):
            raise ValueError('Nonempty comparison folder')
        cp=dict(provenance=provenance,completed=[],files={},status='in_progress')
        for n in CODE:
            shutil.copyfile(Path(__file__).with_name(n),args.output/n)
            cp['files'][n]=digest(args.output/n)
        atomic_json(path,cp)
    model=model_setup(args.root)
    control,conditioned=load_adapter(args.control),load_adapter(args.conditioned)
    from mmengine.dataset import Compose, pseudo_collate
    pipeline=Compose([dict(type='LoadImage'),dict(type='GetBBoxCenterScale'),
                      dict(type='TopdownAffine',input_size=(192,256),use_udp=True),dict(type='PackPoseInputs')])
    for i in range(len(cp['completed']),min(expected,len(cp['completed'])+args.batch_size)):
        source_index=plan[i]
        obs=read(obs_dir/f'frame_{source_index:03d}.json')
        tracks=read(tracks_dir/f'frame_{source_index:03d}.json')['states']['selective_recovery']
        bgr=cv2.imread(str(obs_dir/obs['image']))
        anchors=[]
        for state in tracks:
            validated=refine.track_prompts(state,obs['candidates'],bgr.shape)
            upper=state.get('observed_upper',{}) if validated['xy'] else {}
            anchors.append([upper[str(j)] for j in (0,5,2) if str(j) in upper])
        box=read(boxes_dir/f"frame_{0 if obs['clip']==0 else 4:03d}.json")['pair_box']
        if args.crop_mode=='current_mask_union':
            prior=read(sam_dir/f'frame_{i:03d}.json')
            box=union_mask_boxes(prior,source_index)
        info=copy.deepcopy(model.dataset_meta)
        info.update(img=bgr.copy(),bbox=np.asarray([box],np.float32),bbox_score=np.ones(1,np.float32))
        data=model.data_preprocessor(pseudo_collate([pipeline(info)]),training=False)
        meta=meta_values(data['data_samples'][0])
        with torch.no_grad():
            features=model.extract_feat(data['inputs'])[0]
            maps,counts=gaussian_prompts(anchors,meta['input_center'],meta['input_scale'],tuple(features.shape[-2:]))
            prompts=torch.from_numpy(maps)
            repeated=features.expand(2,-1,-1,-1)
            heatmaps=[model.head((repeated,)),model.head((control(repeated,torch.zeros_like(prompts)),)),
                      model.head((conditioned(repeated,prompts),))]
            swapped=model.head((conditioned(repeated,prompts.flip(0)),))
            if not torch.equal(swapped,heatmaps[2].flip(0)):
                raise ValueError('Prompt swap did not exchange outputs exactly')
            if not all(torch.equal(h[0],h[1]) for h in heatmaps[:2]):
                raise ValueError('Same-input unconditioned control differed')
        predictions={}
        for arm,heatmap in zip(ARMS,heatmaps):
            predictions[arm]=decode_original(model,heatmap,meta)
            for row,pred in enumerate(predictions[arm]):
                pred.update(status='predicted_unverified' if counts[row]>=2 else 'withheld_missing_upper')
                if counts[row]<2:
                    pred.update(xy=None,scores=None)
        entry=dict(video=obs['video'],frame=obs['frame'],clip=obs['clip'],pts_s=obs['pts_s'],box=box,
                   source_index=source_index,crop_mode=args.crop_mode,
                   anchors=anchors,prompt_counts=counts,predictions=predictions,swap_exact=True,
                   same_input_controls_exact=True,
                   heatmap_condition_effect_max=float((heatmaps[2][0]-heatmaps[2][1]).abs().max()),
                   metadata=meta,identity_verified=False,measurement_eligible=False,accuracy=None)
        name=f'compare_{i:03d}.jpg'
        picture(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),entry).save(args.output/name,quality=95)
        inp=f'input_{i:03d}.png'
        input_picture(data,maps,f"{obs['video']} {obs['frame']}").save(args.output/inp)
        raw=f'raw_{i:03d}.npz'
        np.savez_compressed(args.output/raw,features=features.numpy(),prompts=maps,
                            heatmaps=torch.stack(heatmaps).numpy(),swapped=swapped.numpy())
        save_case(args.output,cp,i,entry,[name,inp,raw])
        print(f'Feature comparison {i+1}/{expected}; current upper anchors {counts}',flush=True)
    if len(cp['completed'])==expected:
        rows=[read(args.output/f'frame_{i:03d}.json') for i in range(expected)]
        finish(args.output,cp,dict(frames=expected,backbone_inputs=expected,head_predictions_including_swap=expected*8,
                                  eligible_athlete_times=sum(n>=2 for r in rows for n in r['prompt_counts']),
                                  swapped_outputs_exact=True,unconditioned_duplicates_exact=True,
                                  accuracy=None,automatic_deployment=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    for arg in ('control','conditioned','output'):
        parser.add_argument('--'+arg,type=Path,required=True)
    parser.add_argument('--batch-size',type=int,default=14,choices=range(1,43))
    parser.add_argument('--crop-mode',choices=('fixed_seed','current_mask_union'),default='fixed_seed')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    lock=args.output/'.running.lock'
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    try:
        os.write(fd,str(os.getpid()).encode('ascii'))
        os.close(fd)
        run(args)
    finally:
        lock.unlink()
