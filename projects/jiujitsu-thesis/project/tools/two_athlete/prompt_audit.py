import argparse
import json
from pathlib import Path
import cv2
from PIL import Image
from ultralytics import SAM

p=argparse.ArgumentParser()
for k in ('source','model','prompts','output'): p.add_argument('--'+k,required=True,type=Path)
a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=False)
config=json.loads(a.prompts.read_text())
model=SAM(str(a.model))
cap=cv2.VideoCapture(str(a.source))
images=[]
for correction in config['corrections']:
    i=correction['source_frame_index']
    cap.set(cv2.CAP_PROP_POS_FRAMES,i)
    ok,frame=cap.read()
    if not ok: raise RuntimeError(i)
    points=[x['points'] for x in correction['athletes']]
    labels=[x['labels'] for x in correction['athletes']]
    r=model(frame,points=points,labels=labels,device=0,quantize=16,verbose=False)[0]
    out=r.plot(boxes=False,labels=False)
    for slot,athlete in enumerate(correction['athletes']):
        color=(255,80,240) if slot==0 else (30,230,230)
        for point,label in zip(athlete['points'],athlete['labels']):
            cv2.drawMarker(out,tuple(point),color,cv2.MARKER_CROSS if label==0 else cv2.MARKER_STAR,16,2)
    cv2.putText(out,f'frame {i}: manual reset preview',(10,30),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)
    im=Image.fromarray(cv2.cvtColor(out,cv2.COLOR_BGR2RGB))
    im.save(a.output/f'{i}.jpg',quality=94)
    im.thumbnail((640,360))
    images.append(im)
cap.release()
sheet=Image.new('RGB',(1280,((len(images)+1)//2)*360))
for i,im in enumerate(images): sheet.paste(im,((i%2)*640,(i//2)*360))
sheet.save(a.output/'sheet.jpg',quality=94)
