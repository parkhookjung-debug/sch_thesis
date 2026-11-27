"""Cached native-center RTMO geometry; no person IDs or semantic labels."""
import argparse
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from heel_context_prepare_v44 import valid_box
from heel_interaction_roi_v41 import region
from heel_setup_geometry_probe_v1 import read,sha,write


def run(root,out):
    plan=read(out/'method_plan.json')
    if any(sha(Path(p))!=h for p,h in plan['protected'].items()): raise ValueError('Protected input differs')
    for name,h in plan['code_sha256'].items():
        if sha(Path(__file__).with_name(name))!=h:raise ValueError('Sealed method code differs')
    from environment_pose_probe import verify_vendor
    from rtmo_probe import VENDOR_COMMIT,decode
    vendor=root/'data/derived/two_athlete/vendor/rtmlib';verify_vendor(vendor,VENDOR_COMMIT)
    sys.path.insert(0,str(vendor))
    from rtmlib import RTMO
    from rtmlib.tools.object_detection.post_processings import multiclass_nms
    cache=out/'pose_cache';cache.mkdir(parents=True,exist_ok=True)
    model=None;records=[];new=0
    for ordinal,task in enumerate(plan['tasks']):
        path=cache/(task['center']['image_sha256']+'.json')
        if not path.exists():
            if model is None:
                model=RTMO(plan['pose_model'],model_input_size=(640,640),backend='onnxruntime',device='cpu')
            image=cv2.imdecode(np.fromfile(task['center']['image'],np.uint8),cv2.IMREAD_COLOR)
            if image is None or image.shape!=(360,640,3):raise ValueError('Native RGB shape differs')
            started=time.perf_counter();actual,ratio=model.preprocess(image)
            raw=decode(model.inference(actual),ratio,[0,0],multiclass_nms)
            people=[dict(xy=p['raw_xy'],scores=p['raw_keypoint_scores'],detector_score=p['detection_score']) for p in raw]
            write(path,dict(image_sha256=task['center']['image_sha256'],people=people,
                model_sha256=plan['protected'][plan['pose_model']],region=region(people),elapsed_s=time.perf_counter()-started))
            new+=1
        record=read(path)
        if record['image_sha256']!=task['center']['image_sha256'] or record['region']!=region(record['people']):
            raise ValueError('Pose geometry replay differs')
        if record['model_sha256']!=plan['protected'][plan['pose_model']]:raise ValueError('Pose model identity differs')
        box=valid_box(record['region']['bounds'])
        effective=record['region']['status']=='interaction_context_hypothesis' and box!=[0,0,640,360]
        records.append(dict(index=task['index'],key=task['key'],clip=task['clip'],reference_set=task['reference_set'],
            pose_file=str(path.relative_to(out)),pose_sha256=sha(path),bounds=box,
            geometry=record['region'],effective_crop=effective))
        if ordinal%12==0 or ordinal+1==len(plan['tasks']):
            print(dict(centers=ordinal+1,new_pose_frames=new,effective_crops=sum(r['effective_crop'] for r in records)),flush=True)
    write(out/'regions.json',records)
    write(out/'pose_receipt.json',dict(method_plan_sha256=sha(out/'method_plan.json'),centers=len(records),
        geometric_hypotheses=sum(r['geometry']['status']=='interaction_context_hypothesis' for r in records),
        effective_crops=sum(r['effective_crop'] for r in records),full_scene_fallbacks=sum(not r['effective_crop'] for r in records),
        cache={p.name:sha(p) for p in cache.glob('*.json')},regions_sha256=sha(out/'regions.json'),
        pose_model_sha256=plan['protected'][plan['pose_model']],optimizer_steps=0,
        contact_accuracy=None,ownership_accuracy=None,physical_tracking=False))
    print(dict(complete=True,new_pose_frames_this_run=new,effective_crops=sum(r['effective_crop'] for r in records)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.root,a.output)
