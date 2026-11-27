"""Checkpointed same-heatmap shank assignment ablation, not injury detection."""
import argparse
from collections import defaultdict
import copy
import os
from pathlib import Path
import shutil
import time

import cv2
import numpy as np
from PIL import Image,ImageDraw
import torch

from early_upper_experiment import CODE as OLD_CODE,setup,predict
from early_upper_video import image_path
from contact_pose_learning import verified
from joint_shank_decoder import SETTINGS,ARMS,options,solve,weak_counts,to_image,same_shank
from recovery_probe import atomic_json,digest,read

CODE=tuple(sorted(set(OLD_CODE+('joint_shank_decoder.py','joint_shank_experiment.py',
    'early_upper_video.py','contact_pose_probe.py','upper_hypothesis_groups.py',
    'environment_pose_probe.py','rtmo_probe.py','video_batch_prepare.py'))))


def start(output,provenance):
    path=output/'progress.json'
    if path.exists():
        cp=read(path)
        if cp['provenance']!=provenance:raise ValueError('Experiment contract changed')
        for n,sha in cp['files'].items():
            if Path(n).name!=n or digest(output/n)!=sha:raise ValueError('Changed artifact')
        if cp['completed']!=list(range(len(cp['completed']))):raise ValueError('Broken cursor')
        return cp
    if any(p.name!='.running.lock' for p in output.iterdir()):raise ValueError('Use fresh output')
    cp=dict(provenance=provenance,status='in_progress',completed=[],files={})
    for name in CODE:
        shutil.copyfile(Path(__file__).with_name(name),output/name);cp['files'][name]=digest(output/name)
    atomic_json(path,cp);return cp


def commit(folder,cp,names):
    for n in names:cp['files'][n]=digest(folder/n)
    atomic_json(folder/'progress.json',cp)


def weak_cache(args):
    cache=verified(args.cache);trained=verified(args.trained)
    if len(cache['entries'])!=32 or trained['step']!=96 or trained['provenance']['mode']!='early_prompt':
        raise ValueError('Wrong completed early experiment')
    provenance=dict(cache_sha256=digest(args.cache/'progress.json'),trained_sha256=digest(args.trained/'progress.json'),
        code={n:digest(Path(__file__).with_name(n)) for n in CODE},optimization=False)
    cp=start(args.output,provenance)
    if cp['status']=='complete':print('Weak heatmap cache verified; no inference');return
    model,head,bridge=setup(args.root)
    state=torch.load(args.trained/'step_00096.pt',weights_only=True)
    head.load_state_dict(state['head'],strict=True);bridge.adapter.load_state_dict(state['adapter'],strict=True)
    activation=model.head.decoder.amap_size.tolist()
    for task in range(len(cp['completed']),min(64,len(cp['completed'])+args.max_tasks)):
        index=task//2;occluded=bool(task%2)
        entry=torch.load(args.cache/f'entry_{index:03d}.pt',weights_only=True)
        if entry['independent_ground_truth'] is not False:raise ValueError('Not a weak development entry')
        with torch.no_grad():out=predict(model,head,bridge,entry,'early_prompt',occluded).numpy()
        name=f'raw_{task:03d}.npz';np.savez_compressed(args.output/name,heatmaps=out,targets=entry['targets'].numpy(),weights=entry['weights'].numpy())
        record=dict(index=task,image_id=entry['image_id'],flip=entry['flip'],hard=entry['hard'],split=entry['split'],
            synthetic_occlusion=occluded,metadata=entry['metadata'],activation_size=activation,
            source_entry_sha256=digest(args.cache/f'entry_{index:03d}.pt'),
            independent_ground_truth=False,identity_verified=False,measurement_eligible=False)
        meta=f'case_{task:03d}.json';atomic_json(args.output/meta,record)
        cp['completed'].append(task);commit(args.output,cp,[name,meta])
        if (task+1)%8==0:print(f'Weak heatmaps {task+1}/64',flush=True)
    if len(cp['completed'])==64:cp['status']='complete';atomic_json(args.output/'progress.json',cp)


def run_decoder(heatmaps,meta,activation,image_size=None):
    pools,counts=options(heatmaps)
    if image_size:
        w,h=image_size
        for i,pool in enumerate(pools):
            retained=[]
            for c in pool:
                xy=np.asarray(to_image(c['xy'],meta,activation))
                if ((xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)).all():retained.append(c)
            counts[i]['outside_image']=len(pool)-len(retained);pools[i]=retained
    return dict(options=pools,pool_counts=counts,arms={arm:solve(pools,arm) for arm in ARMS})


def picture(image,source,result,activation):
    sheet=Image.new('RGB',(1440,820),'white');draw=ImageDraw.Draw(sheet)
    draw.text((8,6),f"{source['video_id']} f{source['frame']} | current predicted shanks / NOT verified anatomy or ID",fill='black')
    for col,arm in enumerate(('original_early',*ARMS)):
        for person in (0,1):
            canvas=image.copy();color=((0,220,240),(255,70,170))[person]
            chains=[]
            if arm=='original_early' and source['predictions']:
                p=source['predictions']['early_prompt'][person]
                for k,a in ((13,15),(14,16)):
                    if min(p['scores'][k],p['scores'][a])>=.3:chains.append([p['xy'][k],p['xy'][a]])
            elif arm!='original_early' and result:
                chains=[to_image(d['xy'],source['metadata'],activation) for d in result['arms'][arm]['decisions'] if d['person']==person and d['xy'] is not None]
            for chain in chains:
                xy=np.asarray(chain);h,w=image.shape[:2]
                if not np.isfinite(xy).all() or not ((xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)).all():continue
                a,b=[tuple(np.rint(p).astype(int)) for p in xy]
                cv2.line(canvas,a,b,color,3)
                for p in (a,b):cv2.circle(canvas,p,4,color,-1)
            tile=Image.fromarray(cv2.cvtColor(canvas,cv2.COLOR_BGR2RGB));tile.thumbnail((350,340))
            sheet.paste(tile,(360*col+(360-tile.width)//2,58+person*370+(340-tile.height)//2))
            count=len(chains);draw.text((360*col+8,32+person*370),f'{arm} / {"AB"[person]} / {count} shanks',fill='black')
    draw.text((8,795),source['status']+' | no hip filling; no angles or safety warning',fill='black')
    return sheet


def aggregate(output):
    weak=defaultdict(lambda:dict(weak_points=0,emitted_weak_points=0,within4_including_withheld_as_miss=0,distances=[]))
    video={arm:dict(accepted_shanks=0,frames_with_two_people=0,duplicate_pairs=0,ambiguous_slots=0) for arm in ARMS}
    timings=[]
    for index in range(85):
        r=read(output/f'case_{index:03d}.json')
        if r['decoded'] is None:continue
        timings.append(r['decoder_ms'])
        if r['kind']=='weak':
            group=('holdout_not_subject_independent' if r['source']['split']!='weak_train' else 'hard_train' if r['source']['hard'] else 'easy_train')
            group+='_'+('synthetic' if r['source']['synthetic_occlusion'] else 'clean')
            for arm in ARMS:
                tally=weak[group+'/'+arm];counts=r['weak_counts'][arm]
                for k in ('weak_points','emitted_weak_points','within4_including_withheld_as_miss'):tally[k]+=counts[k]
                tally['distances']+=counts['distances']
        else:
            for arm in ARMS:
                d=r['decoded']['arms'][arm];tally=video[arm];tally['accepted_shanks']+=d['accepted']
                chosen=[x for x in d['decisions'] if x['xy'] is not None]
                tally['frames_with_two_people']+=int({x['person'] for x in chosen}=={0,1})
                tally['ambiguous_slots']+=sum(x['reason']=='ambiguous' for x in d['decisions'])
                tally['duplicate_pairs']+=sum(same_shank(a['candidate'],b['candidate']) for i,a in enumerate(chosen) for b in chosen[:i])
    for tally in weak.values():
        distances=tally.pop('distances');tally['emitted_distance_median']=float(np.median(distances)) if distances else None
        tally['weak_within4_miss_inclusive_fraction']=tally['within4_including_withheld_as_miss']/tally['weak_points'] if tally['weak_points'] else None
        tally['independent_accuracy']=None
    return dict(weak=dict(weak),video=video,decoder_median_ms=float(np.median(timings)),
        timing_scope='CPU cached heatmap candidate extraction and three decoders; excludes pose, camera, render and IO',
        independent_accuracy=None,tracking_accuracy=None,risk_warning_validation=None,
        new_training_updates=0,new_videos=0,video_frames=21,weak_frame_views=64,
        fresh_full_backbone_forwards=0,fresh_suffix_batch2_forwards=64,fresh_head_batch2_forwards=64,
        automatic_deployment=False)


def compare(args):
    weak=verified(args.weak);video=verified(args.video);prefix=verified(args.video_prefix)
    if weak['completed']!=list(range(64)) or len(video['entries'])!=21 or len(prefix['entries'])!=21:raise ValueError('Incomplete source')
    provenance=dict(settings=SETTINGS,weak_sha256=digest(args.weak/'progress.json'),
        video_sha256=digest(args.video/'progress.json'),video_prefix_sha256=digest(args.video_prefix/'progress.json'),
        code={n:digest(Path(__file__).with_name(n)) for n in CODE})
    cp=start(args.output,provenance)
    if cp['status']=='complete':print('Joint shank comparison verified; no decoding or inference');return
    for task in range(len(cp['completed']),min(85,len(cp['completed'])+args.max_tasks)):
        result=None;names=[];counts=None;elapsed=None
        if task<64:
            kind='weak';source=read(args.weak/f'case_{task:03d}.json');activation=source['activation_size']
            with np.load(args.weak/f'raw_{task:03d}.npz',allow_pickle=False) as arrays:
                start_time=time.perf_counter();result=run_decoder(arrays['heatmaps'],source['metadata'],activation);elapsed=(time.perf_counter()-start_time)*1000
                counts={arm:weak_counts(result['arms'][arm],arrays['targets'],arrays['weights']) for arm in ARMS}
        else:
            kind='video';i=task-64;source=read(args.video/f'case_{i:03d}.json')
            sourcepath=image_path(source,args.video_prefix)
            if digest(sourcepath)!=source['image_sha256']:raise ValueError('Changed video frame')
            image=cv2.imdecode(np.fromfile(str(sourcepath),np.uint8),cv2.IMREAD_COLOR)
            activation=read(args.weak/'case_000.json')['activation_size']
            if source['proposal'] is not None:
                with np.load(args.video/f'raw_{i:03d}.npz',allow_pickle=False) as arrays:
                    start_time=time.perf_counter();result=run_decoder(arrays['heatmaps'][3],source['metadata'],activation,(image.shape[1],image.shape[0]));elapsed=(time.perf_counter()-start_time)*1000
            pic=f'compare_{i:03d}.jpg';picture(image,source,result,activation).save(args.output/pic,quality=95);names.append(pic)
        record=dict(index=task,kind=kind,source=source,decoded=result,weak_counts=counts,decoder_ms=elapsed,
            identity_verified=False,measurement_eligible=False,accuracy=None,risk_warning=None)
        name=f'case_{task:03d}.json';atomic_json(args.output/name,record);names.append(name)
        cp['completed'].append(task);commit(args.output,cp,names)
        if (task+1)%8==0 or task==84:print(f'Joint shank comparison {task+1}/85',flush=True)
    if len(cp['completed'])==85:
        atomic_json(args.output/'summary.json',aggregate(args.output));cp['status']='complete';commit(args.output,cp,['summary.json'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('weak','compare'))
    p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'));p.add_argument('--output',type=Path,required=True)
    for name in ('cache','trained','weak','video','video-prefix'):p.add_argument('--'+name,type=Path)
    p.add_argument('--max-tasks',type=int,default=8);args=p.parse_args()
    needed=('cache','trained') if args.stage=='weak' else ('weak','video','video_prefix')
    if args.max_tasks<1 or args.max_tasks>85 or any(getattr(args,n) is None for n in needed):p.error('Invalid stage inputs')
    torch.set_num_threads(4);args.output.mkdir(parents=True,exist_ok=True)
    lock=args.output/'.running.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    try:
        os.write(fd,str(os.getpid()).encode('ascii'));os.close(fd)
        (weak_cache if args.stage=='weak' else compare)(args)
    finally:lock.unlink()
