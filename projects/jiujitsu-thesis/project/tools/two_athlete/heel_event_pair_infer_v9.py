"""Reuse all RTMO detections, rank interaction pairs, infer only additional selected crops."""
import argparse
from pathlib import Path
import sys
import time
import numpy as np
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_event_pair_v9 import select_pair,SETTINGS
from environment_pose_probe import verify_vendor
from rtmo_probe import VENDOR_COMMIT

ROOT=Path('D:/Assign/JIUJITSU');BASE=ROOT/'data/derived/two_athlete';OLD=BASE/'heel_event_body_v8'


def prepare(output):
    old_plan=read(OLD/'inference/plan.json');old_receipt=read(OLD/'inference/receipt.json')
    protected=dict(old_plan['protected'])
    for path in sorted(OLD.rglob('*')):
        if path.is_file() and path.suffix in ('.json','.md','.png'):protected[str(path)]=sha(path)
    for r in old_receipt['cache']:
        if sha(OLD/'inference/cache'/(r['key']+'.json'))!=r['sha256']:raise ValueError('Original RTMO/RTMW changed')
    tasks=[]
    for task in old_plan['tasks']:
        path=OLD/'inference/cache'/(task['key']+'.json');record=read(path)
        decision=select_pair(record['retained_people'])
        tasks.append(dict(task=task,selection=decision,source_cache_sha256=sha(path)))
    output.mkdir(parents=True,exist_ok=True)
    write(output/'plan.json',dict(tasks=tasks,protected=protected,settings=SETTINGS,
          model=old_plan['models']['rtmw'],backend='onnxruntime_cpu',threads=4,
          automatic_pair_selection=True,force_two=False,manual_boxes=0,new_rtmo_calls=0,
          development_selection_designed_after_v8=True,source_event_scores_unchanged=True,
          code_sha256={n:sha(Path(__file__).with_name(n)) for n in ('heel_event_pair_v9.py','heel_event_pair_infer_v9.py')},
          pose_model=old_plan['models']['rtmw'],vendor_commit=VENDOR_COMMIT))
    return read(output/'plan.json')


def infer(output):
    import cv2
    import onnxruntime as ort
    plan=prepare(output);model=None;new_crops=0;reused_crops=0;manifest=[]
    cache=output/'cache';cache.mkdir(exist_ok=True)
    for path,digest in plan['protected'].items():
        if sha(Path(path))!=digest:raise ValueError('Prior artifact changed')
    verify_vendor(BASE/'vendor/rtmlib',VENDOR_COMMIT);sys.path.insert(0,str(BASE/'vendor/rtmlib'))
    from rtmlib import RTMPose
    options=ort.SessionOptions();options.intra_op_num_threads=4;options.inter_op_num_threads=1;options.log_severity_level=3
    for i,entry in enumerate(plan['tasks']):
        task=entry['task'];path=cache/(task['key']+'.json')
        if not path.exists():
            source=read(OLD/'inference/cache'/(task['key']+'.json'));selection=entry['selection'];chosen=selection['selected_indices']
            people=[] if chosen is None else [source['retained_people'][n] for n in chosen]
            whole=None;scope='no_pair';elapsed=0.
            if chosen is not None and source['wholebody'] is not None:
                whole=[source['wholebody'][n] for n in chosen];scope='reused_v8_crops';reused_crops+=2
            elif chosen is not None:
                if sha(Path(task['image']))!=task['image_sha256']:raise ValueError('Native RGB changed')
                bgr=cv2.imdecode(np.fromfile(task['image'],np.uint8),cv2.IMREAD_COLOR)
                if bgr is None or bgr.shape!=(360,640,3):raise ValueError('Native shape mismatch')
                boxes=[]
                for p in people:
                    x1,y1,x2,y2=p['box_xyxy'];box=[max(0,x1),max(0,y1),min(640,x2),min(360,y2)]
                    if box[0]>=box[2] or box[1]>=box[3]:raise ValueError('Invalid automatic box')
                    boxes.append(box)
                if model is None:
                    if sha(Path(plan['model']['path']))!=plan['model']['sha256']:raise ValueError('RTMW changed')
                    ort.set_default_logger_severity(3)
                    model=RTMPose(plan['model']['path'],model_input_size=(288,384),to_openpose=False,backend='onnxruntime',device='cpu')
                    model.session=ort.InferenceSession(plan['model']['path'],sess_options=options,providers=['CPUExecutionProvider'])
                start=time.perf_counter();xy,scores=model(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),bboxes=boxes);elapsed=time.perf_counter()-start
                if xy.shape!=(2,133,2) or scores.shape!=(2,133) or not np.isfinite(xy).all() or not np.isfinite(scores).all():raise ValueError('RTMW contract')
                whole=[dict(xy=x.tolist(),scores=s.tolist(),box_xyxy=b) for x,s,b in zip(xy,scores,boxes)]
                scope='new_selected_pair_crops';new_crops+=2
            write(path,dict(task=task,selection=selection,selected_people=people,wholebody=whole,
                  crop_scope=scope,elapsed_s=elapsed,source_retained_count=len(source['retained_people']),
                  plan_sha256=sha(output/'plan.json'),verified_physical_ids=0,training_steps=0))
        record=read(path)
        if record['task']!=task or record['selection']!=entry['selection'] or record['plan_sha256']!=sha(output/'plan.json'):
            raise ValueError('Cached pair prediction changed')
        manifest.append(dict(key=task['key'],sha256=sha(path)))
        if (i+1)%16==0:print(f'Pair frames{i+1}/112; new RTMWcrops{new_crops}; reused crops this run{reused_crops}',flush=True)
    records=[read(cache/(r['key']+'.json')) for r in manifest]
    write(output/'receipt.json',dict(cache=manifest,plan_sha256=sha(output/'plan.json'),frames=112,
          selected_pair_frames=sum(len(r['selected_people'])==2 for r in records),
          selected_from_more_than_two_frames=sum(r['source_retained_count']>2 and len(r['selected_people'])==2 for r in records),
          original_new_wholebody_person_crops=sum(r['crop_scope']=='new_selected_pair_crops' for r in records)*2,
          reused_prior_wholebody_person_crops=sum(r['crop_scope']=='reused_v8_crops' for r in records)*2,
          new_rtmo_calls=0,training_steps=0,independent_accuracy=None,force_two=False))
    for path,digest in plan['protected'].items():
        if sha(Path(path))!=digest:raise ValueError('Prior model/review modified')
    print(dict(new_wholebody_person_crops_this_run=new_crops,reused_prior_crops_this_run=reused_crops,
               new_rtmo_calls=0,training_steps=0))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True);lock=args.output/'.running.lock'
    with lock.open('x') as file:file.write('conditional pair crops')
    try:infer(args.output)
    finally:lock.unlink()
