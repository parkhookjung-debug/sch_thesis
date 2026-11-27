"""Automatic RTMO boxes -> RTMW133; no manual boxes, forced pair, or identity approval."""
import argparse
from pathlib import Path
import sys
import time
import numpy as np
from heel_setup_geometry_probe_v1 import read,sha,write
from rtmo_probe import decode,VENDOR_COMMIT
from environment_pose_probe import RTMO_SHA,verify_vendor
from wholebody_rotation_probe import MODEL_HASH as RTMW_SHA
from upper_duplicate_v1 import suppress

ROOT=Path('D:/Assign/JIUJITSU')
BASE=ROOT/'data/derived/two_athlete'
REFERENCE=BASE/'heel_event_reference_v4'


def prepare(output):
    prior=BASE/'heel_event_temporal_v7'
    protected=dict(read(prior/'plan.json')['protected'])
    for path in sorted(prior.glob('*.json')):protected[str(path)]=sha(path)
    models=dict(rtmo=ROOT/'data/derived/two_athlete/models/rtmo_l_body7_640/end2end.onnx',
                rtmw=ROOT/'data/derived/two_athlete/models/rtmw_dw_x_l_384x288/end2end.onnx')
    if sha(models['rtmo'])!=RTMO_SHA or sha(models['rtmw'])!=RTMW_SHA:raise ValueError('Official local model changed')
    for path in models.values():protected[str(path)]=sha(path)
    tasks=[]
    for w in read(REFERENCE/'inputs/windows.json'):
        index=read(REFERENCE/'inputs'/w['clip']/'rgb_index.json')[str(w['native_indices'][-1])]
        source_end=w['source_center_s']+(w['end_s']-w['start_s'])/2
        if index['source_local_s']>source_end+1e-6:raise ValueError('Future pose frame')
        tasks.append(dict(key=w['key'],case=w['clip'],native_index=index['native_index'],
             source_frame_index=index['source_frame_index'],source_time_s=index['source_local_s'],
             frame_time_s=w['end_s']-(source_end-index['source_local_s']),available_s=w['end_s'],
             geometry_age_s=source_end-index['source_local_s'],image=str(REFERENCE/'inputs'/w['clip']/index['file']),
             image_sha256=index['sha256']))
    if len(tasks)!=112 or len({t['key'] for t in tasks})!=112:raise ValueError('112 unique windows required')
    output.mkdir(parents=True,exist_ok=True)
    write(output/'plan.json',dict(tasks=tasks,models={k:dict(path=str(p),sha256=sha(p)) for k,p in models.items()},
          protected=protected,backend='onnxruntime_cpu',threads=4,vendor_commit=VENDOR_COMMIT,
          rtmo_color='BGR',rtmw_color='RGB',rtmw_input_wh=[288,384],rtmw_output_keypoints=133,
          automatic_boxes=True,manual_prompts=0,force_two=False,rtmw_requires_exactly_two_retained_candidates=True,
          scene_event_scores_unchanged=True,training_steps=0,independent_accuracy=None,
          code_sha256={n:sha(Path(__file__).with_name(n)) for n in ('heel_event_body_infer_v8.py','upper_duplicate_v1.py','rtmo_probe.py')}))
    return read(output/'plan.json')


def infer(output):
    import cv2
    import onnxruntime as ort
    plan=prepare(output)
    for path,digest in plan['protected'].items():
        if sha(Path(path))!=digest:raise ValueError('Prior artifact changed')
    vendor=BASE/'vendor/rtmlib';verify_vendor(vendor,VENDOR_COMMIT);sys.path.insert(0,str(vendor))
    from rtmlib import RTMO,RTMPose
    from rtmlib.tools.object_detection.post_processings import multiclass_nms
    cache=output/'cache';cache.mkdir(exist_ok=True)
    detector=None;pose=None;new_detector=0;new_poses=0;records=[]
    options=ort.SessionOptions();options.intra_op_num_threads=4;options.inter_op_num_threads=1
    for i,task in enumerate(plan['tasks']):
        path=cache/(task['key']+'.json')
        if not path.exists():
            if sha(Path(task['image']))!=task['image_sha256']:raise ValueError('Native RGB changed')
            bgr=cv2.imdecode(np.fromfile(task['image'],np.uint8),cv2.IMREAD_COLOR)
            if bgr is None or bgr.shape!=(360,640,3):raise ValueError('640x360 native RGB required')
            if detector is None:
                detector=RTMO(plan['models']['rtmo']['path'],model_input_size=(640,640),backend='onnxruntime',device='cpu')
                detector.session=ort.InferenceSession(plan['models']['rtmo']['path'],sess_options=options,providers=['CPUExecutionProvider'])
            start=time.perf_counter();actual,ratio=detector.preprocess(bgr)
            raw=decode(detector.inference(actual),ratio,[0,0],multiclass_nms)
            people=[dict(xy=p['raw_xy'],scores=p['raw_keypoint_scores'],box_xyxy=p['box_xyxy'],detector_score=p['detection_score']) for p in raw]
            deduplicated=suppress(people);kept=deduplicated['candidates'];detector_s=time.perf_counter()-start;new_detector+=1
            whole=None;pose_s=0.;boxes=[]
            if len(kept)==2:
                for person in kept:
                    x1,y1,x2,y2=person['box_xyxy'];box=[max(0.,x1),max(0.,y1),min(640.,x2),min(360.,y2)]
                    if box[0]>=box[2] or box[1]>=box[3]:raise ValueError('Invalid automatic crop')
                    boxes.append(box)
                if pose is None:
                    pose=RTMPose(plan['models']['rtmw']['path'],model_input_size=(288,384),to_openpose=False,backend='onnxruntime',device='cpu')
                    pose.session=ort.InferenceSession(plan['models']['rtmw']['path'],sess_options=options,providers=['CPUExecutionProvider'])
                    if pose.session.get_inputs()[0].shape[1:]!=[3,384,288]:raise ValueError('RTMW graph shape')
                start=time.perf_counter();xy,scores=pose(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),bboxes=boxes);pose_s=time.perf_counter()-start
                if xy.shape!=(2,133,2) or scores.shape!=(2,133) or not np.isfinite(xy).all() or not np.isfinite(scores).all():raise ValueError('RTMW133 contract')
                whole=[dict(xy=x.tolist(),scores=s.tolist(),box_xyxy=b) for x,s,b in zip(xy,scores,boxes)];new_poses+=2
            write(path,dict(task=task,plan_sha256=sha(output/'plan.json'),raw_people=people,
                  retained_people=kept,duplicate_diagnostic=deduplicated['removed'],wholebody=whole,
                  rtmo_elapsed_s=detector_s,rtmw_elapsed_s=pose_s,verified_identities=0,training_steps=0))
        record=read(path)
        if record['task']!=task or record['plan_sha256']!=sha(output/'plan.json'):raise ValueError('Wrong pose cache')
        records.append(dict(key=task['key'],sha256=sha(path)))
        if (i+1)%8==0:print(f'Body frames{i+1}/112; new RTMO{new_detector},RTMW person-crops{new_poses}',flush=True)
    summary=dict(plan_sha256=sha(output/'plan.json'),cache=records,frames=112,
                 original_detector_calls=sum(1 for _ in records),
                 original_wholebody_person_crops=sum(len(read(cache/(r['key']+'.json'))['wholebody'] or []) for r in records),
                 training_steps=0,manual_boxes=0,verified_identities=0,independent_accuracy=None,
                 runtime_onnxruntime=ort.__version__,backend='CPUExecutionProvider')
    write(output/'receipt.json',summary)
    for path,digest in plan['protected'].items():
        if sha(Path(path))!=digest:raise ValueError('Previous artifact modified')
    print(dict(new_detector_calls_this_run=new_detector,new_wholebody_person_crops_this_run=new_poses,training_steps=0,accuracy=None))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True);lock=args.output/'.running.lock'
    with lock.open('x') as file:file.write('automatic body/wholebody inference')
    try:infer(args.output)
    finally:lock.unlink()
