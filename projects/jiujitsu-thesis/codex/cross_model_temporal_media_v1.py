"""All new frames in a comparison video, including withheld/incorrect candidates."""
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from recovery_probe import read,digest,atomic_json
from rotation_occlusion_review_v1 import render
root=Path('D:/Assign/JIUJITSU/data/derived/two_athlete')
source=root/'cross_model_temporal_dedup_v1'
plan=read(source/'plan.json');tasks=plan['tasks'][42:]
fps=(len(tasks)-1)/(tasks[-1]['pts_s']-tasks[0]['pts_s'])
path=source/'comparison_all_new.mp4'
if path.exists():raise ValueError('Preserve previous media; use a fresh target')
writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),fps,(1280,828))
if not writer.isOpened():raise ValueError('Video encoder unavailable')
try:
    for t in tasks:
        row=read(source/'report'/(t['key']+'.json'))
        panel=render(Image.open(t['image']).convert('RGB'),{
            f"Raw {t['frame']} / local rows, NOT persistent verified IDs":[],
            'Current BUCTD independent80':row['conditions']['BUCTD_independent80'],
            'Cross-model current PMPose + RTMO':row['conditions']['cross_model'],
            'Cross-model + past-to-current flow':row['conditions']['cross_model_temporal']},columns=2)
        writer.write(cv2.cvtColor(np.asarray(panel),cv2.COLOR_RGB2BGR))
finally:writer.release()
cap=cv2.VideoCapture(str(path));decoded=0;nonblank=True
try:
    while True:
        ok,frame=cap.read()
        if not ok:break
        decoded+=1;nonblank &= frame.shape==(828,1280,3) and float(frame.std())>10
finally:cap.release()
if decoded!=21 or not nonblank:raise ValueError('Comparison video verification failed')
atomic_json(source/'comparison_media_receipt.json',dict(file=path.name,sha256=digest(path),
    decoded_frames=decoded,fps=fps,dimensions=[1280,828],nonblank=True,
    all_new_sampled_frames_included=True,audio=False,public_redistribution_permission=False,
    medical_warning=False,identity_verified=False,accuracy=None))
print('All 21 frames comparison video verified',flush=True)
