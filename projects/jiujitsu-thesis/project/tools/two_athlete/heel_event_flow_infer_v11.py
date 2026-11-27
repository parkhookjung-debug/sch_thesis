"""Frozen native detections + causal image-flow search and optional current-image ROI inference."""
import argparse
from pathlib import Path
import sys
import time
import numpy as np
from heel_setup_geometry_probe_v1 import read, sha, write
from heel_event_flow_v11 import ARMS, SETTINGS, TemporalQueries, transport, match_queries, search_box, fingerprint, body_context
from heel_event_rotation_infer_v10 import BASE, OLD, PAIR
from heel_event_rotation_v10 import bounded_box
from environment_pose_probe import verify_vendor
from rtmo_probe import VENDOR_COMMIT, decode
from upper_duplicate_v1 import suppress

REFERENCE = BASE/'heel_event_reference_v4/inputs'


def prepare(output):
    previous = BASE/'heel_event_rotation_v10'
    old_plan = read(OLD/'inference/plan.json')
    protected = dict(read(previous/'inference/plan.json')['protected'])
    for p in sorted(previous.rglob('*')):
        if p.is_file():
            protected[str(p)] = sha(p)
    indexes = {}
    for case in sorted({t['case'] for t in old_plan['tasks']}):
        path = REFERENCE/case/'rgb_index.json'
        protected[str(path)] = sha(path)
        indexes[case] = read(path)
        for index in indexes[case].values():
            image = REFERENCE/case/index['file']
            if sha(image) != index['sha256']:
                raise ValueError('Native optical-flow frame changed')
            protected[str(image)] = index['sha256']
    output.mkdir(parents=True,exist_ok=True)
    write(output/'plan.json',dict(tasks=old_plan['tasks'], indexes=indexes, settings=SETTINGS, protected=protected,
          models=old_plan['models'], backend='CPUExecutionProvider', source_frames=112,
          arms=list(ARMS), current_native_detections_shared=True, transported_lower_measurements=0,
          no_manual_boxes=True, fixed_before_new_outputs=True, development_only=True,
          independent_test=False, query_is_not_visibility=True,
          code_sha256={n:sha(Path(__file__).with_name(n)) for n in
                       ('heel_event_flow_v11.py','heel_event_flow_infer_v11.py','heel_event_pair_v9.py',
                        'heel_event_body_v8.py','upper_duplicate_v1.py','rtmo_probe.py')}))
    return read(output/'plan.json')


def infer(output):
    import cv2
    import onnxruntime as ort
    plan = prepare(output)
    for path,digest in plan['protected'].items():
        if sha(Path(path)) != digest:
            raise ValueError('Previous artifact modified')
    verify_vendor(BASE/'vendor/rtmlib',VENDOR_COMMIT)
    sys.path.insert(0,str(BASE/'vendor/rtmlib'))
    from rtmlib import RTMO,RTMPose
    from rtmlib.tools.object_detection.post_processings import multiclass_nms
    ort.set_default_logger_severity(3)
    cv2.setNumThreads(1)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    detector = pose_model = None
    new_rtmo = new_rtmw = new_lk = 0
    plan_hash = sha(output/'plan.json')
    for name in ('streams','roi_cache','crop_cache'):
        (output/name).mkdir(exist_ok=True)
    manifest = []

    def detect_roi(task,bgr,box):
        nonlocal detector,new_rtmo
        params = dict(image_sha256=task['image_sha256'],box=box,model_sha256=plan['models']['rtmo']['sha256'])
        path = output/'roi_cache'/(fingerprint(params)+'.json')
        if not path.exists():
            if detector is None:
                model = plan['models']['rtmo']
                if sha(Path(model['path']))!=model['sha256']:
                    raise ValueError('RTMO model changed')
                detector = RTMO(model['path'],model_input_size=(640,640),backend='onnxruntime',device='cpu')
                detector.session = ort.InferenceSession(model['path'],sess_options=options,providers=['CPUExecutionProvider'])
            x1,y1,x2,y2 = box
            start = time.perf_counter()
            inputs,ratio = detector.preprocess(np.ascontiguousarray(bgr[y1:y2,x1:x2]))
            raw = decode(detector.inference(inputs),ratio,[x1,y1],multiclass_nms)
            people = [dict(xy=p['raw_xy'],scores=p['raw_keypoint_scores'],box_xyxy=p['box_xyxy'],
                           detector_score=p['detection_score']) for p in raw]
            dedup = suppress(people)
            write(path,dict(params=params,people=dedup['candidates'],raw_people=people,
                           duplicate_diagnostic=dedup['removed'],elapsed_s=time.perf_counter()-start,
                           plan_sha256=plan_hash,current_image_inference=True))
            new_rtmo += 1
        record = read(path)
        if record['params']!=params or record['plan_sha256']!=plan_hash:
            raise ValueError('ROI cache contract changed')
        return record['people'],dict(file=path.name,sha256=sha(path),box=box)

    def wholebody(task,bgr,person,origin,native,prior):
        nonlocal pose_model,new_rtmw
        if origin['scope']=='native':
            j = origin['index']
            if native['wholebody'] is not None:
                return native['wholebody'][j],dict(scope='v8_native_reuse')
            indices = prior['selection']['selected_indices']
            if indices is not None and j in indices:
                return prior['wholebody'][indices.index(j)],dict(scope='v9_native_reuse')
        box = bounded_box(person['box_xyxy'],640,360)
        params = dict(image_sha256=task['image_sha256'],box=box,model_sha256=plan['models']['rtmw']['sha256'],color='RGB')
        path = output/'crop_cache'/(fingerprint(params)+'.json')
        if not path.exists():
            if pose_model is None:
                model = plan['models']['rtmw']
                if sha(Path(model['path']))!=model['sha256']:
                    raise ValueError('RTMW model changed')
                pose_model = RTMPose(model['path'],model_input_size=(288,384),to_openpose=False,
                                     backend='onnxruntime',device='cpu')
                pose_model.session = ort.InferenceSession(model['path'],sess_options=options,providers=['CPUExecutionProvider'])
            start = time.perf_counter()
            xy,scores = pose_model(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),bboxes=[box])
            if xy.shape!=(1,133,2) or scores.shape!=(1,133) or not np.isfinite(xy).all() or not np.isfinite(scores).all():
                raise ValueError('RTMW output contract')
            write(path,dict(params=params,wholebody=dict(xy=xy[0].tolist(),scores=scores[0].tolist(),box_xyxy=box),
                           elapsed_s=time.perf_counter()-start,plan_sha256=plan_hash))
            new_rtmw += 1
        record = read(path)
        if record['params']!=params or record['plan_sha256']!=plan_hash:
            raise ValueError('RTMW crop cache changed')
        return record['wholebody'],dict(scope='current_crop_cache',file=path.name,sha256=sha(path))

    for case in sorted(plan['indexes']):
        tasks = sorted((t for t in plan['tasks'] if t['case']==case),key=lambda t:t['frame_time_s'])
        gray_frames = {}

        def load_frame(index):
            if index not in gray_frames:
                entry = plan['indexes'][case][str(index)]
                path = REFERENCE/case/entry['file']
                if sha(path)!=entry['sha256']:
                    raise ValueError('Optical-flow source changed')
                bgr = cv2.imdecode(np.fromfile(str(path),np.uint8),cv2.IMREAD_COLOR)
                if bgr is None or bgr.shape!=(360,640,3):
                    raise ValueError('Native BGR shape')
                gray_frames[index] = dict(gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY),time_s=entry['source_local_s'],native_index=index)
            return gray_frames[index]

        for arm in ARMS:
            tracker = TemporalQueries(arm)
            folder = output/'streams'/arm
            folder.mkdir(exist_ok=True)
            previous_index = None
            for task in tasks:
                path = folder/(task['key']+'.json')
                before = fingerprint(tracker.state)
                if path.exists():
                    record = read(path)
                    if record['task']!=task or record['arm']!=arm or record['before_state_sha256']!=before or record['plan_sha256']!=plan_hash:
                        raise ValueError('Cached causal stream differs')
                    tracker.restore(record['tracking']['state'])
                else:
                    native = read(OLD/'inference/cache'/(task['key']+'.json'))
                    prior = read(PAIR/'inference/cache'/(task['key']+'.json'))
                    if sha(Path(task['image']))!=task['image_sha256']:
                        raise ValueError('Current RGB changed')
                    bgr = cv2.imdecode(np.fromfile(task['image'],np.uint8),cv2.IMREAD_COLOR)
                    sequence = []
                    if previous_index is not None:
                        ids = sorted(int(i) for i in plan['indexes'][case] if previous_index<=int(i)<=task['native_index'])
                        if not ids or ids[0]!=previous_index or ids[-1]!=task['native_index']:
                            raise ValueError('Causal flow sequence endpoint missing')
                        sequence = [load_frame(index) for index in ids]
                        if sequence[-1]['time_s']>task['source_time_s']+1e-8:
                            raise ValueError('Future image-flow frame')
                    predicted = tracker.begin(task['frame_time_s'],lambda q:transport(q,sequence))
                    new_lk += sum(d['lk_calls'] for d in predicted['flow'])
                    roi_people = [[],[]]
                    roi_refs = []
                    if arm=='flow_roi' and predicted['queries'] is not None:
                        native_match = match_queries(predicted['queries'],native['retained_people'])
                        for slot in (0,1):
                            if native_match['indices'][slot] is None:
                                box = search_box(predicted['queries'][slot])
                                if box is not None:
                                    roi_people[slot],reference = detect_roi(task,bgr,box)
                                    roi_refs.append(dict(slot=slot,**reference))
                    tracking = tracker.finish(native['retained_people'],task['frame_time_s'],roi_people)
                    whole = []
                    crop_refs = []
                    for slot,p in enumerate(tracking['pair_people']):
                        w,ref = wholebody(task,bgr,p,tracking['origins'][slot],native,prior)
                        whole.append(w)
                        crop_refs.append(ref)
                    record = dict(task=task,arm=arm,before_state_sha256=before,tracking=tracking,
                         query_prediction=predicted,wholebody=whole or None,crop_refs=crop_refs,roi_refs=roi_refs,
                         body=body_context(tracking,task['frame_time_s']),source_retained_count=len(native['retained_people']),
                         previous_native_index=previous_index,plan_sha256=plan_hash,verified_physical_ids=0,
                         transported_measurements=0,training_steps=0)
                    write(path,record)
                manifest.append(dict(arm=arm,key=task['key'],sha256=sha(path)))
                previous_index = task['native_index']
            print(f'{case} {arm} completed; new ROI RTMO {new_rtmo}, RTMW crops {new_rtmw}, LK calls {new_lk}',flush=True)
    records = [read(output/'streams'/r['arm']/(r['key']+'.json')) for r in manifest]
    write(output/'receipt.json',dict(streams=manifest,stream_frames=len(records),source_frames=112,
         plan_sha256=plan_hash,original_new_rtmo_roi_calls=len(list((output/'roi_cache').glob('*.json'))),
         original_new_rtmw_person_crops=len(list((output/'crop_cache').glob('*.json'))),
         original_lk_calls=sum(d['lk_calls'] for r in records for d in r['query_prediction']['flow']),
         roi_cache={p.name:sha(p) for p in sorted((output/'roi_cache').glob('*.json'))},
         crop_cache={p.name:sha(p) for p in sorted((output/'crop_cache').glob('*.json'))},
         native_predictions_reused=112,independent_accuracy=None,training_steps=0,production_alerts=0,
         opencv_version=cv2.__version__,onnxruntime_version=ort.__version__))
    for p,h in plan['protected'].items():
        if sha(Path(p))!=h:
            raise ValueError('Prior artifact modified')
    print(dict(new_rtmo_roi_calls_this_run=new_rtmo,new_rtmw_crops_this_run=new_rtmw,new_lk_calls_this_run=new_lk))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    lock = args.output/'.running.lock'
    with lock.open('x') as stream:
        stream.write('causal flow queries with current image detection')
    try:
        infer(args.output)
    finally:
        lock.unlink()
