"""One RTMW crop per eligible native single, no label-derived search or box."""
import argparse
from pathlib import Path
import sys
import time
import numpy as np
from heel_setup_geometry_probe_v1 import read,sha,write
from lower_owner_partial_v17 import choose,SETTINGS
from heel_event_rotation_v10 import bounded_box
from environment_pose_probe import verify_vendor
from rtmo_probe import VENDOR_COMMIT
from wholebody_rotation_probe import MODEL_HASH

ROOT=Path('D:/Assign/JIUJITSU');BASE=ROOT/'data/derived/two_athlete';SOURCE=BASE/'lower_owner_compare_v16'
CODE=('lower_owner_partial_v17.py','lower_owner_partial_infer_v17.py')


def prepare(phase):
    if (phase/'plan.json').exists():return
    phase.mkdir(parents=True,exist_ok=True);prior=read(SOURCE/'plan.json');protected=dict(prior['protected'])
    for p in SOURCE.rglob('*'):
        if p.is_file():protected[str(p)]=sha(p)
    model=BASE/'models/rtmw_dw_x_l_384x288/end2end.onnx'
    if sha(model)!=MODEL_HASH:raise ValueError('Original RTMW model changed')
    protected[str(model)]=MODEL_HASH
    tasks=[]
    for entry in prior['frames']:
        f=entry['frame'];pair_path=Path(entry['sources']['pair']);pair=read(pair_path)
        native_path=BASE/'heel_event_body_v8/inference/cache'/(f['source_task_key']+'.json');native=read(native_path)
        protected[str(native_path)]=sha(native_path);selection=choose(pair,native)
        p=selection['person'];box=bounded_box(p['box_xyxy'],640,360) if p else None
        tasks.append(dict(frame=f,task=pair['task'],pair_path=str(pair_path),native_path=str(native_path),
            selection=selection,box=box,image=entry['image'],raw_count=len(native['raw_people']),
            retained_count=len(native['retained_people']),previous_scope=pair['scope']))
    write(phase/'plan.json',dict(tasks=tasks,protected=protected,settings=SETTINGS,model_path=str(model),
        model_sha256=MODEL_HASH,vendor=str(BASE/'vendor/rtmlib'),vendor_commit=VENDOR_COMMIT,
        code_sha256={n:sha(Path(__file__).parent/n) for n in CODE},
        inference_inputs_contain_human_points=False,roi_from_ground_truth=False,
        chosen_without_reference_visibility_filter=True,protocol_after_v16_results=True,
        runtime='CPUExecutionProvider',model_input_wh=[288,384],color='RGB',training_steps=0))


def infer(phase):
    prepare(phase);plan=read(phase/'plan.json');folder=phase/'inference';folder.mkdir(exist_ok=True)
    for p,h in plan['protected'].items():
        if sha(Path(p))!=h:raise ValueError('Frozen prior changed')
    for n,h in plan['code_sha256'].items():
        if sha(Path(__file__).parent/n)!=h:raise ValueError('Sealed inference changed')
    pending=[t for t in plan['tasks'] if t['selection']['person'] is not None and not (folder/(t['frame']['key']+'.json')).exists()]
    model=None;new=0;records=[]
    if pending:
        import cv2
        import onnxruntime as ort
        verify_vendor(Path(plan['vendor']),plan['vendor_commit']);sys.path.insert(0,plan['vendor'])
        from rtmlib import RTMPose
        opts=ort.SessionOptions();opts.intra_op_num_threads=4;opts.inter_op_num_threads=1;opts.log_severity_level=3
        cv2.setNumThreads(1)
        model=RTMPose(plan['model_path'],model_input_size=(288,384),to_openpose=False,backend='onnxruntime',device='cpu')
        model.session=ort.InferenceSession(plan['model_path'],sess_options=opts,providers=['CPUExecutionProvider'])
        if model.session.get_inputs()[0].shape[1:]!=[3,384,288]:raise ValueError('Original graph shape mismatch')
        write(phase/'runtime.json',dict(onnxruntime=ort.__version__,numpy=np.__version__,opencv=cv2.__version__,
            providers=model.session.get_providers(),threads=4,training_steps=0))
    for t in plan['tasks']:
        if t['selection']['person'] is None:continue
        path=folder/(t['frame']['key']+'.json')
        if not path.exists():
            if sha(Path(t['image']))!=t['frame']['image_sha256']:raise ValueError('Raw image changed')
            bgr=cv2.imdecode(np.fromfile(t['image'],np.uint8),cv2.IMREAD_COLOR)
            if bgr is None or bgr.shape!=(360,640,3):raise ValueError('Image contract')
            started=time.perf_counter();xy,scores=model(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),bboxes=[t['box']])
            if xy.shape!=(1,133,2) or scores.shape!=(1,133) or not np.isfinite(xy).all() or not np.isfinite(scores).all():raise ValueError('Single RTMW output contract')
            new+=1
            write(path,dict(frame=t['frame'],task=t['task'],box=t['box'],plan_sha256=sha(phase/'plan.json'),
                model_sha256=plan['model_sha256'],wholebody=dict(xy=xy[0].tolist(),scores=scores[0].tolist(),box_xyxy=t['box']),
                model_seconds=time.perf_counter()-started,actual_model_calls=1,manual_prompts=0,training_steps=0,
                physical_athlete_identity=None,measurement_eligible=False,notifications=[]))
        r=read(path)
        if r['frame']!=t['frame'] or r['task']!=t['task'] or r['box']!=t['box'] or r['plan_sha256']!=sha(phase/'plan.json'):
            raise ValueError('Current crop cache mismatch')
        records.append(dict(key=t['frame']['key'],sha256=sha(path)))
    write(phase/'inference_receipt.json',dict(records=records,actual_original_rtmw_calls=len(records),
        new_rtmo_calls=0,new_training_steps=0,plan_sha256=sha(phase/'plan.json'),new_images=0))
    if any(sha(Path(p))!=h for p,h in plan['protected'].items()):raise ValueError('Prior changed during inference')
    print(dict(new_rtmw_calls_this_run=new,original_rtmw_calls=len(records),training_steps=0))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',type=Path,required=True);p.add_argument('--prepare-only',action='store_true');a=p.parse_args()
    if a.prepare_only:prepare(a.phase)
    else:
        a.phase.mkdir(parents=True,exist_ok=True);lock=a.phase/'.running.lock'
        with lock.open('x') as f:f.write('single current pose crop')
        try:infer(a.phase)
        finally:lock.unlink()
