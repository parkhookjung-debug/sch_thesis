"""Cached 84-frame causal leg memory ablation, not independent tracking accuracy."""
import argparse
import os
from collections import Counter
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image,ImageDraw

from causal_leg_memory import ARMS,SETTINGS,PairSelector,LegMemory,candidates
from upper_hypothesis_groups import group_candidates
from upper_sequence_tracker import UpperTracker
from upper_sequence_experiment import verify_files
from raft_flow_prior import DenseFlowPrior
from recovery_probe import read,digest,atomic_json

CODE=('causal_leg_memory.py','causal_leg_experiment.py','upper_hypothesis_groups.py',
    'upper_sequence_tracker.py','raft_flow_prior.py','recovery_probe.py')


def check_sources(root,review):
    b=root/'data/derived/two_athlete';frames=b/'upper_sequence_frames_v1';raw=b/'upper_sequence_rtmo_v1';baseline=b/'upper_sequence_analysis_v1';flow=b/'raft_flow_v1'
    plan=read(frames/'sequence_plan.json');verify_files(frames,plan['files'])
    for folder in (raw,baseline):
        cp=read(folder/'checkpoint.json')
        if cp['status']!='complete':raise ValueError('Incomplete source')
        verify_files(folder,cp['files'])
    cp=read(flow/'checkpoint.json')
    if cp['status']!='complete' or cp['contract']['plan_sha256']!=digest(frames/'sequence_plan.json') or cp['contract']['review_sha256']!=digest(review):raise ValueError('Flow contract mismatch')
    for r in cp['completed'].values():
        if digest(flow/r['file'])!=r['sha256']:raise ValueError('Changed flow')
    from shank_quality_experiment import protected
    return plan,dict(plan_sha256=digest(frames/'sequence_plan.json'),review_sha256=digest(review),
        raw_sha256=digest(raw/'checkpoint.json'),baseline_sha256=digest(baseline/'checkpoint.json'),flow_sha256=digest(flow/'checkpoint.json'),
        protected=protected(root),settings=SETTINGS,numpy=np.__version__,opencv=cv2.__version__,
        code={n:digest(Path(__file__).with_name(n)) for n in CODE})


def render(image,record):
    panel=Image.new('RGB',(1920,416),'white');draw=ImageDraw.Draw(panel)
    for col,arm in enumerate(ARMS):
        canvas=image.copy();result=record['conditions'][arm];pair=result['pair_ids'] or []
        for d in result['decisions']:
            if d['xy'] is None:continue
            color=((0,220,240),(255,70,170))[pair.index(d['track_id'])]
            xy=[tuple(np.rint(p).astype(int)) for p in d['xy']];cv2.line(canvas,*xy,color,3)
            for p in xy:cv2.circle(canvas,p,4,color,-1)
            if d['candidate']['proposed_hip'] is not None:
                hip=tuple(np.rint(d['candidate']['proposed_hip']).astype(int));cv2.line(canvas,hip,xy[0],(180,180,180),1)
            cv2.putText(canvas,f'T{d["track_id"]}{d["side"][0]}',xy[1],cv2.FONT_HERSHEY_SIMPLEX,.4,color,1)
        panel.paste(Image.fromarray(cv2.cvtColor(canvas,cv2.COLOR_BGR2RGB)),(640*col,40))
        count=sum(d['xy'] is not None for d in result['decisions'])
        draw.text((640*col+5,3),f'{arm} | {record["clip"]} f{record["frame"]}',fill='black')
        draw.text((640*col+5,19),f'pair={pair} | {count} current shanks / unverified athlete ID',fill='black')
        draw.text((640*col+5,401),'No flow-only/held/interpolated joints; no angles or risk warnings',fill='black')
    return panel


def process(root,clip,review,limit=None):
    b=root/'data/derived/two_athlete';raw=b/'upper_sequence_rtmo_v1';baseline=read(b/'upper_sequence_analysis_v1'/(clip['name']+'.json'))['records']
    upper=UpperTracker();pair_selector=PairSelector();flow=DenseFlowPrior(clip,b/'raft_flow_v1')
    memories={a:LegMemory(a,flow) for a in ARMS};records=[];panels=[]
    observations=clip['observations'] if limit is None else clip['observations'][:limit]
    for index,o in enumerate(observations):
        t=o['task'];path=Path(o['result']) if o['reused'] else raw/f'case_{o["result_index"]:03d}.json'
        if o['reused'] and digest(path)!=o['result_sha256']:raise ValueError('Changed reused raw pose')
        source=read(path)
        if any(source['task'][k]!=t[k] for k in ('video_id','frame','pts_s','width','height')):raise ValueError('Raw task mismatch')
        imagepath=Path(t['image'])
        if digest(imagepath)!=t['image_sha256']:raise ValueError('Changed image')
        image=cv2.imdecode(np.fromfile(str(imagepath),np.uint8),cv2.IMREAD_COLOR)
        if image.shape!=(360,640,3):raise ValueError('Pinned current RGB dimensions required')
        people=source['candidates'];groups=group_candidates(people,640,360)['groups']
        shot=sum(t['frame']>=cut for cut in review['clips'][clip['name']]['cut_before_frames'])
        parent=upper.step(groups,640,360,t['pts_s'],shot)
        if parent!=baseline[index]['conditions']['grouped']:raise ValueError('Old upper baseline changed')
        pair=pair_selector.step(groups,parent,640,360,shot);pool=candidates(people,image)
        results={a:m.step(pool,groups,parent,pair,image,t['pts_s'],shot) for a,m in memories.items()}
        record=dict(clip=clip['name'],frame=t['frame'],pts_s=t['pts_s'],shot=shot,
            source_result_sha256=digest(path),image_sha256=t['image_sha256'],
            current_pool=pool,upper_result=parent,conditions=results,
            identity_verified=False,measurement_eligible=False,risk_warning=None)
        for result in results.values():
            for d in result['decisions']:
                if d['history_pts'] is not None and not d['history_pts']<t['pts_s']:raise ValueError('Noncausal memory')
                if d['candidate'] is not None and d['candidate'] not in pool:raise ValueError('Not a current source candidate')
                if d['xy'] is not None and d['xy']!=d['candidate']['xy']:raise ValueError('Changed observed model coordinates')
        records.append(record);panels.append(render(image,record))
    return records,panels


def summarize(records):
    out={a:Counter() for a in ARMS}
    for r in records:
        for a,value in r['conditions'].items():
            tally=out[a];tally['frames']+=1;tally['frames_with_pair']+=value['pair_ids'] is not None
            chosen=[d for d in value['decisions'] if d['xy'] is not None]
            tally['current_shanks']+=len(chosen);tally['both_pair_members_output_frames']+=len({d['track_id'] for d in chosen})==2
            for d in value['decisions']:
                tally['status_'+d['status']]+=1
                if d['xy'] is not None and d['history_pts'] is not None:tally['output_with_past_prior']+=1
    return {a:dict(v) for a,v in out.items()}


def run(args):
    plan,contract=check_sources(args.root,args.review);review=read(args.review);cp_path=args.output/'checkpoint.json'
    if cp_path.exists():
        cp=read(cp_path)
        if cp['contract']!=contract:raise ValueError('Changed contract')
        verify_files(args.output,cp['files'])
        if cp['status']=='complete':print('Causal leg comparison verified; additional processing/inference 0');return
    else:
        if any(p.name!='.running.lock' for p in args.output.iterdir()):raise ValueError('Use fresh output')
        cp=dict(contract=contract,files={},completed=[],status='in_progress')
        for n in CODE:shutil.copyfile(Path(__file__).with_name(n),args.output/n);cp['files'][n]=digest(args.output/n)
        atomic_json(cp_path,cp)
    processed=0
    for clip in plan['clips']:
        name=clip['name']
        if name in cp['completed']:continue
        if processed>=args.max_clips:break
        records,panels=process(args.root,clip,review)
        name_json=name+'.json';atomic_json(args.output/name_json,dict(records=records,summary=summarize(records),independent_accuracy=None))
        panels[10].save(args.output/(name+'_example.png'))
        panels[0].save(args.output/(name+'.gif'),save_all=True,append_images=panels[1:],duration=100,loop=0)
        for page in range(3):
            sheet=Image.new('RGB',(1920,2912),'white')
            for i,p in enumerate(panels[page*7:(page+1)*7]):sheet.paste(p,(0,i*416))
            sheet.save(args.output/f'{name}_{page}.jpg',quality=94)
        for n in [name_json,name+'_example.png',name+'.gif']+[f'{name}_{i}.jpg' for i in range(3)]:cp['files'][n]=digest(args.output/n)
        cp['completed'].append(name);atomic_json(cp_path,cp);processed+=1;print(name,summarize(records),flush=True)
    if len(cp['completed'])==len(plan['clips']):
        summary=dict(clips={c['name']:read(args.output/(c['name']+'.json'))['summary'] for c in plan['clips']},
            pose_forwards=0,flow_forwards=0,training_updates=0,new_videos=0,new_human_labels=0,
            independent_accuracy=None,IDSW=None,risk_validation=None,automatic_deployment=False)
        atomic_json(args.output/'summary.json',summary);cp['files']['summary.json']=digest(args.output/'summary.json');cp['status']='complete';atomic_json(cp_path,cp)


def audit(args):
    plan,contract=check_sources(args.root,args.review);review=read(args.review);cp=read(args.comparison/'checkpoint.json')
    if cp['status']!='complete' or cp['contract']!=contract:raise ValueError('Comparison contract mismatch')
    verify_files(args.comparison,cp['files']);summaries={}
    for clip in plan['clips']:
        full,_=process(args.root,clip,review);prefix,_=process(args.root,clip,review,11)
        if full[:11]!=prefix:raise ValueError('Prefix depends on future input')
        saved=read(args.comparison/(clip['name']+'.json'))
        if full!=saved['records'] or summarize(full)!=saved['summary']:raise ValueError('Replay differs')
        summaries[clip['name']]=summarize(full);print('Audited',clip['name'],flush=True)
    if summaries!=read(args.comparison/'summary.json')['clips']:raise ValueError('Aggregate differs')
    report=dict(replayed_frames=84,prefix_invariance_frames=44,old_upper_baseline_exact=True,
        current_coordinates_only=True,protected_files_sha256=contract['protected'],summaries=summaries,
        input_sha256=digest(args.comparison/'checkpoint.json'),independent_accuracy=None,new_inference=0,new_training=0)
    atomic_json(args.output/'audit.json',report);print('Causal memory audit passed; this is not identity correctness verification')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('compare','audit'))
    p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'));p.add_argument('--review',type=Path,default=Path('D:/Assign/JIUJITSU/configs/upper_sequence_review.json'));p.add_argument('--output',type=Path,required=True);p.add_argument('--comparison',type=Path);p.add_argument('--max-clips',type=int,default=1)
    args=p.parse_args()
    if not 1<=args.max_clips<=4 or args.stage=='audit' and args.comparison is None:p.error('Invalid stage inputs')
    args.output.mkdir(parents=True,exist_ok=True);lock=args.output/'.running.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    try:
        os.write(fd,str(os.getpid()).encode('ascii'));os.close(fd)
        (run if args.stage=='compare' else audit)(args)
    finally:lock.unlink()
