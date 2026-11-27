"""Fixed-input limb association ablation; cached poses, no model training/inference."""
import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import shutil
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from recovery_probe import read, digest, atomic_json
from environment_pose_probe import read_image
from upper_hypothesis_groups import group_candidates, observation
from upper_sequence_tracker import UpperTracker
from upper_sequence_experiment import verify_files, draw_panel, COLORS
from limb_hypothesis_tracker import LimbHypothesisTracker, LimbSettings, SIDES
from raft_flow_prior import DenseFlowPrior, FB_MAX_PX


def draw_limb_panel(frame, groups, upper, result, people, title):
    image=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
    d=ImageDraw.Draw(image)
    for group,parent,row in zip(groups,upper['rows'],result['rows']):
        obs=observation(dict(xy=group['representative_xy'],scores=group['representative_scores']),image.width,image.height)
        tid=parent['track_id'];color=COLORS[(tid-1)%len(COLORS)] if tid else (150,150,150)
        for a,b in ((0,5),(0,6),(5,6)):
            if obs['valid'][a] and obs['valid'][b]:
                d.line([tuple(obs['xy'][a]),tuple(obs['xy'][b])],fill=color,width=2)
        if obs['valid'][0]:d.text(tuple(obs['xy'][0]),f'T{tid}' if tid else '?',fill=color,stroke_width=1,stroke_fill='black')
        for limb in row['limbs']:
            if not limb['points']:continue
            points={p['joint']:p['xy'] for p in limb['points']}
            indices=SIDES[limb['side']]
            for a,b in zip(indices,indices[1:]):
                if a in points and b in points:
                    d.line([tuple(points[a]),tuple(points[b])],fill=color,width=3)
            hip=indices[0];shoulder=5 if limb['side']=='left' else 6
            source=observation(people[limb['selected_source_index']],image.width,image.height)
            if hip in points and source['valid'][shoulder]:
                d.line([tuple(source['xy'][shoulder]),tuple(points[hip])],fill=color,width=1)
            for p in points.values():
                x,y=p;d.ellipse((x-3,y-3,x+3,y+3),fill=color,outline='black')
            ankle=points[indices[2]]
            d.text((ankle[0]+4,ankle[1]),f'{limb["side"][0].upper()} s{limb["selected_source_index"]}',fill=color,stroke_width=1,stroke_fill='black')
    panel=Image.new('RGB',(640,416),'white');panel.paste(image,(0,40))
    d=ImageDraw.Draw(panel)
    n=sum(bool(l['points']) for r in result['rows'] for l in r['limbs'])
    d.text((6,4),title,fill='black')
    d.text((6,19),f'{n} current candidate chains | T = provisional ALL-PERSON ID',fill='black')
    d.text((6,401),'Colors/links are hypotheses. No verified athlete / joint / injury score.',fill='black')
    return panel


def summarize(records, mode):
    c=Counter()
    for record in records:
        upper=record['conditions']['baseline']
        if mode=='baseline':
            for row in upper['rows']:
                c['limb_opportunities']+=2
                for side,indices in SIDES.items():
                    points={p['joint']:p['xy'] for p in row['lower']}
                    complete=all(points[j] is not None for j in indices)
                    shank=all(points[j] is not None for j in indices[1:])
                    c['full_candidate_chains']+=complete
                    c['partial_candidate_chains']+=shank and not complete
                    c['withheld_chains']+=not shank
            continue
        for parent,row in zip(upper['rows'],record['conditions'][mode]['rows']):
            before={p['joint']:p['xy'] for p in parent['lower']}
            for limb in row['limbs']:
                c['limb_opportunities']+=1;c['status_'+limb['status']]+=1
                if not limb['points']:
                    c['withheld_chains']+=1
                    continue
                c['partial_candidate_chains' if limb['partial'] else 'full_candidate_chains']+=1
                c['nonrepresentative_sources']+=limb['selected_source_index'] != record['representatives'][row['group_index']]
                c['gained_current_chain_when_baseline_incomplete']+=any(before[p['joint']] is None for p in limb['points'])
    for key in ('full_candidate_chains','partial_candidate_chains','withheld_chains'):
        c.setdefault(key,0)
    return dict(c)


def run(a):
    common=a.root/'data/derived/two_athlete'
    frames=common/'upper_sequence_frames_v1';raw=common/'upper_sequence_rtmo_v1'
    baseline=common/'upper_sequence_analysis_v1'
    plan=read(frames/'sequence_plan.json');review=read(a.review)
    verify_files(frames,plan['files'])
    raw_cp=read(raw/'checkpoint.json');base_cp=read(baseline/'checkpoint.json')
    if raw_cp['status']!='complete' or base_cp['status']!='complete':raise ValueError('Incomplete source')
    verify_files(raw,raw_cp['files']);verify_files(baseline,base_cp['files'])
    names=('limb_hypothesis_experiment.py','limb_hypothesis_tracker.py','temporal_flow_probe.py','raft_flow_prior.py',
           'upper_hypothesis_groups.py','upper_sequence_tracker.py','upper_sequence_experiment.py',
           'environment_pose_probe.py','recovery_probe.py')
    code={n:Path(__file__).parent/n for n in names}
    flow_mode='raft_chain' if a.flow_cache else 'image_chain'
    cfg={m:LimbSettings(image_motion=m!='temporal_chain') for m in ('temporal_chain',flow_mode)}
    if a.flow_cache:
        flow_cp=read(a.flow_cache/'checkpoint.json')
        if (flow_cp['status']!='complete' or flow_cp['contract']['plan_sha256']!=digest(frames/'sequence_plan.json')
                or flow_cp['contract']['review_sha256']!=digest(a.review)):
            raise ValueError('Flow cache does not match observations/shots')
    contract=dict(plan_sha256=digest(frames/'sequence_plan.json'),raw_checkpoint_sha256=digest(raw/'checkpoint.json'),
                  baseline_checkpoint_sha256=digest(baseline/'checkpoint.json'),review_sha256=digest(a.review),
                  code={n:digest(p) for n,p in code.items()},settings={m:asdict(s) for m,s in cfg.items()},
                  cv2_version=cv2.__version__,numpy_version=np.__version__,dataset_role='development_only',
                  optical_flow='cached RAFT-Small FB gate' if a.flow_cache else 'existing sparse LK FB/photometric gates',
                  dense_fb_max_px=FB_MAX_PX if a.flow_cache else None,
                  flow_checkpoint_sha256=digest(a.flow_cache/'checkpoint.json') if a.flow_cache else None)
    a.output.mkdir(parents=True,exist_ok=True);cp=a.output/'checkpoint.json'
    if cp.exists():
        state=read(cp)
        if state['contract']!=contract:raise ValueError('Changed experiment contract; use a new output folder')
        verify_files(a.output,state['files'])
        if state['status']=='complete':print('Completed limb experiment verified; no model inference.');return
    else:
        if any(a.output.iterdir()):raise ValueError('Nonempty output without checkpoint')
        state=dict(contract=contract,files={},completed=[],status='in_progress')
        for n,p in code.items():shutil.copyfile(p,a.output/n);state['files'][n]=digest(a.output/n)
        shutil.copyfile(a.review,a.output/'review_snapshot.json');state['files']['review_snapshot.json']=digest(a.output/'review_snapshot.json')
        atomic_json(cp,state)
    for clip in plan['clips']:
        name=clip['name']
        if name in state['completed']:continue
        upper=UpperTracker()
        provider=DenseFlowPrior(clip,a.flow_cache) if a.flow_cache else None
        trackers={m:LimbHypothesisTracker(s,flow_provider=provider if m=='raft_chain' else None) for m,s in cfg.items()}
        records=[];panels=[];latencies={m:[] for m in trackers}
        expected=read(baseline/(name+'.json'))['records']
        for index,obs in enumerate(clip['observations']):
            task=obs['task'];path=Path(obs['result']) if obs['reused'] else raw/f'case_{obs["result_index"]:03d}.json'
            if obs['reused'] and digest(path)!=obs['result_sha256']:raise ValueError('Changed reused pose')
            model=read(path)
            if any(model['task'][k]!=task[k] for k in ('video_id','frame','pts_s','width','height')):raise ValueError('Mismatched pose task')
            if digest(Path(task['image']))!=task['image_sha256']:raise ValueError('Changed source image')
            frame=read_image(task['image']);gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
            people=model['candidates'];groups=group_candidates(people,task['width'],task['height'])['groups']
            shot=sum(task['frame']>=cut for cut in review['clips'][name]['cut_before_frames'])
            parent=upper.step(groups,task['width'],task['height'],task['pts_s'],shot)
            if parent!=expected[index]['conditions']['grouped']:raise ValueError('Baseline no longer reproduces')
            record=dict(frame=task['frame'],pts_s=task['pts_s'],shot=shot,source_result_sha256=digest(path),
                        representatives=[g['representative'] for g in groups],conditions={'baseline':parent})
            panel=Image.new('RGB',(1920,416),'white')
            panel.paste(draw_panel(frame,groups,parent,f'baseline | {name} | f{task["frame"]}'),(0,0))
            for column,(mode,tracker) in enumerate(trackers.items(),1):
                start=time.perf_counter()
                result=tracker.step(people,groups,parent,gray,task['pts_s'],shot)
                latencies[mode].append((time.perf_counter()-start)*1000)
                record['conditions'][mode]=result
                panel.paste(draw_limb_panel(frame,groups,parent,result,people,f'{mode} | {name} | f{task["frame"]}'),(column*640,0))
            records.append(record);panels.append(panel)
        stats={m:summarize(records,m) for m in ('baseline',*trackers)}
        timing={m:dict(median_ms=float(np.median(v)),p95_ms=float(np.percentile(v,95))) for m,v in latencies.items()}
        atomic_json(a.output/(name+'.json'),dict(records=records,summary=stats,postprocess_timing=timing,
                    accuracy=None,identity_verified=False,independent_reference_available=False))
        panels[10].save(a.output/(name+'_example.png'))
        panels[0].save(a.output/(name+'.gif'),save_all=True,append_images=panels[1:],duration=150,loop=0)
        for page in range(3):
            sheet=Image.new('RGB',(1920,416*7),'white')
            for i,panel in enumerate(panels[page*7:(page+1)*7]):sheet.paste(panel,(0,i*416))
            sheet.save(a.output/f'{name}_{page+1}.jpg',quality=94)
        for filename in [name+'.json',name+'.gif',name+'_example.png']+[f'{name}_{i}.jpg' for i in range(1,4)]:
            state['files'][filename]=digest(a.output/filename)
        state['completed'].append(name);atomic_json(cp,state)
        print(name,stats,timing,flush=True)
    atomic_json(a.output/'summary.json',dict(clips={c['name']:read(a.output/(c['name']+'.json'))['summary'] for c in plan['clips']},
                new_model_forwards=0,training_steps=0,new_human_labels=0,independent_reference_available=False,
                accuracy=None,note='Current candidate coverage and consistency only. Model errors and referee identities can persist.'))
    state['files']['summary.json']=digest(a.output/'summary.json');state['status']='complete';atomic_json(cp,state)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','review','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--flow-cache',type=Path)
    run(p.parse_args())
