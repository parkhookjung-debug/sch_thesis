"""Video-paced one-slot replay of cached single-camera observations; no live camera access."""
import argparse
import gc
from bisect import bisect_right
from dataclasses import asdict
from pathlib import Path
import shutil
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw
from recovery_probe import read, digest, atomic_json
from environment_pose_probe import read_image, RTMO_SHA, verify_vendor
from rtmo_probe import decode, VENDOR_COMMIT
from upper_hypothesis_groups import group_candidates
from upper_sequence_tracker import UpperTracker
from extension_warning import ExtensionWarning, WarningConfig, projected_knee_angle


def run(a):
    sys.path.insert(0,str(a.runtime.resolve()))
    import onnxruntime as ort
    common=a.root/'data/derived/two_athlete'
    plan=read(common/'upper_sequence_frames_v1/sequence_plan.json')
    review=read(a.review)
    vendor=common/'vendor/rtmlib';verify_vendor(vendor,VENDOR_COMMIT)
    modelpath=common/'models/rtmo_l_body7_640/end2end.onnx'
    if digest(modelpath)!=RTMO_SHA:raise ValueError('Model changed')
    sys.path.insert(0,str(vendor))
    from rtmlib import RTMO
    from rtmlib.tools.object_detection.post_processings import multiclass_nms
    code_names=('extension_realtime_replay.py','extension_warning.py','upper_sequence_tracker.py','upper_hypothesis_groups.py')
    contract=dict(code={n:digest(Path(__file__).parent/n) for n in code_names},model_sha256=RTMO_SHA,
                  plan_sha256=digest(common/'upper_sequence_frames_v1/sequence_plan.json'),review_sha256=digest(a.review),
                  runtime_version=ort.__version__,runtime_path=str(a.runtime.resolve()),
                  numpy_version=np.__version__,opencv_version=cv2.__version__,
                  session=dict(provider='DmlExecutionProvider',device_id=0,intra_op_threads=1,
                               intra_op_spinning=False,mem_pattern=False,execution='sequential'),
                  warning_settings=asdict(WarningConfig()),
                  queue='latest-only; single worker',capture='predecoded sampled images, video-paced by original PTS')
    a.output.mkdir(parents=True,exist_ok=True)
    cp=a.output/'checkpoint.json'
    if cp.exists():
        state=read(cp)
        if state['contract']!=contract:raise ValueError('Changed replay contract')
        for n,h in state['files'].items():
            if digest(a.output/n)!=h:raise ValueError('Changed replay artifact')
        if state['status']=='complete':print('Completed replay verified; no inference.');return
    else:
        if any(a.output.iterdir()):raise ValueError('Nonempty output')
        state=dict(contract=contract,status='in_progress',completed=[],files={})
        for n in code_names:
            shutil.copyfile(Path(__file__).parent/n,a.output/n);state['files'][n]=digest(a.output/n)
        atomic_json(cp,state)
    model=RTMO(str(modelpath),model_input_size=(640,640),backend='onnxruntime',device='cpu')
    options=ort.SessionOptions();options.enable_mem_pattern=False;options.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
    options.intra_op_num_threads=1
    options.add_session_config_entry('session.intra_op.allow_spinning','0')
    del model.session
    gc.collect()
    model.session=ort.InferenceSession(str(modelpath),sess_options=options,providers=[('DmlExecutionProvider',{'device_id':'0'}),'CPUExecutionProvider'])
    if model.session.get_providers()[0]!='DmlExecutionProvider':raise ValueError('DML unavailable')
    first=read_image(plan['clips'][0]['observations'][0]['task']['image'])
    for _ in range(3):x,_=model.preprocess(first);model.inference(x)
    for clip in plan['clips']:
        name=clip['name']
        if name in state['completed']:continue
        tasks=[o['task'] for o in clip['observations']]
        for t in tasks:
            if digest(Path(t['image']))!=t['image_sha256']:raise ValueError('Frame changed')
        images=[read_image(t['image']) for t in tasks]
        offsets=[t['pts_s']-tasks[0]['pts_s'] for t in tasks]
        tracker=UpperTracker();engines={};records=[];dropped=[];next_i=0
        clock=time.perf_counter()
        while next_i<len(tasks):
            remaining=clock+offsets[next_i]-time.perf_counter()
            if remaining>0:time.sleep(remaining)
            i=max(next_i,bisect_right(offsets,time.perf_counter()-clock)-1)
            dropped.extend(range(next_i,i));next_i=i+1
            t=tasks[i];start=time.perf_counter();x,ratio=model.preprocess(images[i]);after_pre=time.perf_counter()
            raw=model.inference(x);after_inference=time.perf_counter()
            decoded=decode(raw,ratio,[0,0],multiclass_nms)
            after_decode=time.perf_counter()
            people=[dict(xy=c['raw_xy'],scores=c['raw_keypoint_scores']) for c in decoded]
            groups=group_candidates(people,t['width'],t['height'])['groups']
            after_group=time.perf_counter()
            shot=sum(t['frame']>=f for f in review['clips'][name]['cut_before_frames'])
            tracked=tracker.step(groups,t['width'],t['height'],t['pts_s'],shot)
            after_track=time.perf_counter()
            rows=[]
            for g,r in zip(groups,tracked['rows']):
                for side,joints in [('left',(11,13,15)),('right',(12,14,16))]:
                    angle=projected_knee_angle(g['representative_xy'],g['representative_scores'],side,t['width'],t['height'])
                    identity=r['track_id'] if r['track_id'] is not None else f'u{g["group_index"]}'
                    key=(shot,identity,side)
                    if key not in engines:engines[key]=ExtensionWarning()
                    leg=[p for p in r['lower'] if p['joint'] in joints]
                    quality=r['state']=='continued' and all(p['status']=='continuous_unverified' for p in leg)
                    age=time.perf_counter()-clock-offsets[i]
                    cue=engines[key].step(time_s=t['pts_s'],angle_deg=angle,key=key,eligible=quality,frame_age_s=age)
                    rows.append(dict(engine_key=key,track=r['track_id'],side=side,angle_deg=angle,quality_pass=quality,shadow=cue,
                                     operational_state='unknown',operational_reason='athlete_role_projection_and_joint_ownership_unverified'))
            end=time.perf_counter();age=end-clock-offsets[i]
            for row in rows:
                row['shadow']['emitted_time_s']=t['pts_s']+age
                row['shadow']['frame_age_s']=age
                if age>WarningConfig().max_age_s:
                    row['shadow'].update(state='unknown',event=False,reasons=['stale_at_pipeline_exit'])
                    engines[row['engine_key']].clear()
                del row['engine_key']
            records.append(dict(index=i,frame=t['frame'],pts_s=t['pts_s'],pipeline_ms=(end-start)*1000,
                                output_age_ms=age*1000,rows=rows,stage_ms=dict(
                                    preprocess=(after_pre-start)*1000,inference=(after_inference-after_pre)*1000,
                                    decode=(after_decode-after_inference)*1000,group=(after_group-after_decode)*1000,
                                    tracking=(after_track-after_group)*1000,warning=(end-after_track)*1000)))
        # Rendering is deliberately outside the latency experiment.
        rendered=[]
        for r in records:
            panel=Image.new('RGB',(640,450),'white')
            panel.paste(Image.fromarray(cv2.cvtColor(images[r['index']],cv2.COLOR_BGR2RGB)),(0,70))
            d=ImageDraw.Draw(panel)
            cue_count=sum(x['shadow']['state']=='extension_review_cue' for x in r['rows'])
            d.text((8,5),f'{name} f{r["frame"]} | pipeline {r["pipeline_ms"]:.1f}ms | age {r["output_age_ms"]:.1f}ms',fill='black')
            d.text((8,24),f'RESEARCH SHADOW CUES: {cue_count} | NOT injury detection',fill='black')
            d.text((8,44),'OPERATIONAL WARNING: UNAVAILABLE (unverified person/joint ownership)',fill='red')
            d.text((8,433),'Video-paced sampled replay; not a live camera safety system.',fill='black')
            rendered.append(panel)
        rendered[0].save(a.output/(name+'.gif'),save_all=True,append_images=rendered[1:],duration=120,loop=0)
        rendered[0].save(a.output/(name+'.png'))
        times=[r['pipeline_ms'] for r in records];ages=[r['output_age_ms'] for r in records]
        stats=dict(processed=len(records),dropped=len(dropped),pipeline_median_ms=float(np.median(times)),
                   pipeline_p95_ms=float(np.percentile(times,95)),age_p95_ms=float(np.percentile(ages,95)),
                   shadow_events=sum(x['shadow']['event'] for r in records for x in r['rows']),operational_events=0,
                   stage_mean_ms={k:float(np.mean([r['stage_ms'][k] for r in records])) for k in records[0]['stage_ms']})
        atomic_json(a.output/(name+'.json'),dict(records=records,dropped_indices=dropped,stats=stats))
        for suffix in ('.gif','.json','.png'):state['files'][name+suffix]=digest(a.output/(name+suffix))
        state['completed'].append(name);atomic_json(cp,state)
        print(name,stats,flush=True)
    atomic_json(a.output/'summary.json',dict(clips={c['name']:read(a.output/(c['name']+'.json'))['stats'] for c in plan['clips']},
                scope='Predecoded video-paced samples; preprocess/inference/group/tracking/shadow-warning included. Camera/decode/render/audio excluded.',
                live_camera_tested=False,accuracy=None))
    state['files']['summary.json']=digest(a.output/'summary.json');state['status']='complete';atomic_json(cp,state)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('root','runtime','review','output'):p.add_argument('--'+n,type=Path,required=True)
    run(p.parse_args())
