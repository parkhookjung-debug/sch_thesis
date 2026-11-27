"""Resumable full-frame inference; geometry diagnostics are NOT setup labels."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,data):
    raw=json.dumps(data,sort_keys=True,allow_nan=False,ensure_ascii=False).encode('utf-8')
    if p.exists():
        if p.read_bytes()!=raw:raise ValueError('Refusing to replace a frozen artifact: '+str(p))
    else:p.write_bytes(raw)


def infer(a):
    import cv2
    import numpy as np
    sys.path.insert(0,str(a.root/'tools/two_athlete'))
    from environment_pose_probe import RTMO_SHA,verify_vendor
    from rtmo_probe import VENDOR_COMMIT,decode
    import onnxruntime
    vendor=a.root/'data/derived/two_athlete/vendor/rtmlib'
    verify_vendor(vendor,VENDOR_COMMIT);sys.path.insert(0,str(vendor))
    from rtmlib import RTMO
    from rtmlib.tools.object_detection.post_processings import multiclass_nms
    plan=read(a.packet/'plan.json');packet=read(a.packet/'packet.json')
    screen=read(a.packet/'raw_screen_review.json')
    if plan['packet_id']!=packet['packet_id'] or screen['packet_id']!=packet['packet_id']:raise ValueError('Packet mismatch')
    modelpath=a.root/'data/derived/two_athlete/models/rtmo_l_body7_640/end2end.onnx'
    if sha(modelpath)!=RTMO_SHA:raise ValueError('Model changed')
    a.output.mkdir(parents=True,exist_ok=True);(a.output/'cache').mkdir(exist_ok=True)
    frozen=dict(packet_id=packet['packet_id'],plan_sha256=sha(a.packet/'plan.json'),model_sha256=RTMO_SHA,
        vendor_commit=VENDOR_COMMIT,script_sha256=sha(Path(__file__)),backend='onnxruntime',device='cpu',
        training_steps=0,manual_prompts=False,source_permission=packet['permission'])
    write(a.output/'inference_plan.json',frozen)
    model=RTMO(str(modelpath),model_input_size=(640,640),backend='onnxruntime',device='cpu')
    manifest=[]
    for i,t in enumerate(plan['tasks']):
        path=a.packet/'analysis_frames'/f"{t['key']}.png";out=a.output/'cache'/f"{t['key']}.json"
        if sha(path)!=t['image_sha256']:raise ValueError('Raw frame changed')
        if not out.exists():
            image=cv2.imdecode(np.fromfile(str(path),np.uint8),cv2.IMREAD_COLOR)
            if image is None or image.shape!=(360,640,3):raise ValueError('Image contract')
            start=time.perf_counter();actual,ratio=model.preprocess(image)
            people=decode(model.inference(actual),ratio,[0,0],multiclass_nms)
            elapsed=time.perf_counter()-start
            write(out,dict(task=t,elapsed_s=elapsed,people=[dict(xy=p['raw_xy'],scores=p['raw_keypoint_scores'],
                detector_score=p['detection_score'],box=p['box_xyxy']) for p in people]))
        cached=read(out)
        if cached['task']!=t:raise ValueError('Cache task mismatch')
        manifest.append(dict(key=t['key'],sha256=sha(out)))
        if (i+1)%10==0:print(f'{i+1}/{len(plan["tasks"])}',flush=True)
    write(a.output/'inference_receipt.json',dict(**frozen,cache=manifest,onnxruntime=onnxruntime.__version__,
        available_providers=onnxruntime.get_available_providers(),samples=len(manifest)))


def analyze(a):
    sys.path.insert(0,str(a.root/'tools/two_athlete'))
    from upper_duplicate_v1 import suppress
    from heel_setup_video_v1 import InteractionCandidates,SETTINGS
    plan=read(a.packet/'plan.json');receipt=read(a.output/'inference_receipt.json')
    if receipt['plan_sha256']!=sha(a.packet/'plan.json') or receipt['packet_id']!=plan['packet_id']:raise ValueError('Plan changed')
    tracker=InteractionCandidates();rows=[];times=[];rawcounts=Counter();keptcounts=Counter()
    if len(receipt['cache'])!=len(plan['tasks']):raise ValueError('Incomplete cache')
    for t,ref in zip(plan['tasks'],receipt['cache']):
        path=a.output/'cache'/f"{t['key']}.json"
        if ref['key']!=t['key'] or sha(path)!=ref['sha256']:raise ValueError('Cache integrity failure')
        cached=read(path)
        if cached['task']!=t:raise ValueError('Cache order changed')
        result=suppress(cached['people']);rawcounts[len(cached['people'])]+=1;keptcounts[len(result['candidates'])]+=1
        row=tracker.step(result['candidates'],t['time_s']);row['key']=t['key'];row['suppression']=result['removed'];rows.append(row);times.append(cached['elapsed_s'])
    summary=dict(packet_id=plan['packet_id'],samples=len(rows),raw_candidate_count=dict(rawcounts),kept_candidate_count=dict(keptcounts),
        statuses=dict(Counter(r['status'] for r in rows)),settings=SETTINGS,
        proxy_flags={mode:dict(true=sum(x[mode] is True for r in rows for x in r['rows']),
            false=sum(x[mode] is False for r in rows for x in r['rows']),
            unknown=sum(x[mode] is None for r in rows for x in r['rows'])+4*sum(not r['rows'] for r in rows)) for mode in SETTINGS['baseline_modes']},
        inference_total_s=sum(times),inference_mean_s=sum(times)/len(times),timing_scope='CPU preprocess/forward/decode only; not end-to-end realtime latency',
        expert_interval_count=0,setup_accuracy=None,injury_probability=None,training_steps=0,
        limitations=['Development source previously adapted; no independent test','Proximity does not prove heel grip or leg restraint',
            'Joint ownership/side and local track IDs unverified','No event references; counts are not accuracy',
            'Raw contact sheet screening does not guarantee every native frame is cut-free'])
    write(a.output/'geometry_samples.json',rows);write(a.output/'summary.json',summary);print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--packet',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--stage',choices=['infer','analyze'],required=True);a=p.parse_args()
    (infer if a.stage=='infer' else analyze)(a)
