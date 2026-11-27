import argparse
from pathlib import Path
import cv2
from PIL import Image

p=argparse.ArgumentParser()
p.add_argument('--source',required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=False)
cap=cv2.VideoCapture(a.source)
images=[]
for index in [480,599,719,959,1199,1439,1798,2098]:
    cap.set(cv2.CAP_PROP_POS_FRAMES,index)
    ok,frame=cap.read()
    if not ok: raise RuntimeError(index)
    cv2.putText(frame,str(index),(10,30),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,255,255),2)
    im=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
    im.save(a.output/f'{index}.jpg',quality=95)
    im.thumbnail((640,360))
    images.append(im)
cap.release()
sheet=Image.new('RGB',(1280,1440))
for i,im in enumerate(images): sheet.paste(im,((i%2)*640,(i//2)*360))
sheet.save(a.output/'sheet.jpg',quality=95)
