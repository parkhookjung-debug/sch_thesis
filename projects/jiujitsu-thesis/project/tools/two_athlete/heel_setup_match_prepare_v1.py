"""Screen cached competition footage, then prepare a separately reviewed raw packet."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import cv2
import numpy as np
from PIL import Image,ImageDraw
from heel_setup_video_v1 import canonical,packet_id,SETTINGS


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def frame_png(path,bgr):
    ok,png=cv2.imencode('.png',bgr)
    if not ok:raise ValueError('PNG encode failed')
    png.tofile(str(path))


def prepare(a):
    receipt=read(a.intake/'receipt.json');timing=read(a.intake/'timestamps.json');meta=read(a.intake/'metadata.json');source=a.intake/'source.mp4'
    if receipt['status']!='prepared' or timing['status']!='ok' or sha(source)!=receipt['source_sha256'] or sha(source)!=timing['sha256'] or meta['id']!=receipt['video_id']:raise ValueError('Source provenance mismatch')
    native=[r for r in timing['frames'] if a.start<=r['pts_s']<a.end]
    if not native or a.start<0 or a.end>timing['frames'][-1]['pts_s']:raise ValueError('Invalid bounded source range')
    if a.output.exists():raise ValueError('Use a new output; reviews must never be overwritten')
    a.output.mkdir(parents=True);(a.output/'frames').mkdir();rows=[];cap=cv2.VideoCapture(str(source))
    stride=max(1,round(meta['fps']*a.stride_s));indices=range(native[0]['frame_index'],native[-1]['frame_index']+1,stride)
    try:
        for index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES,index);ok,bgr=cap.read()
            if not ok:raise ValueError('Raw decode failed')
            if bgr.shape[:2]!=(360,640):bgr=cv2.resize(bgr,(640,360),interpolation=cv2.INTER_AREA)
            key=f'raw_{index}';path=a.output/'frames'/f'{key}.png';frame_png(path,bgr)
            rows.append(dict(key=key,time_s=timing['frames'][index]['pts_s']-native[0]['pts_s'],source_pts_s=timing['frames'][index]['pts_s'],width=640,height=360,image_sha256=sha(path)))
    finally:cap.release()
    sheet=Image.new('RGB',(1280,390*((len(rows)+1)//2)),'white');draw=ImageDraw.Draw(sheet)
    for i,r in enumerate(rows):
        x,y=i%2*640,i//2*390;sheet.paste(Image.open(a.output/'frames'/f"{r['key']}.png"),(x,y+28));draw.text((x+8,y+8),f"SOURCE {r['source_pts_s']:.3f}s / RAW / NOT GT",fill='black')
    sheet.save(a.output/'raw_screen.jpg',quality=92)
    for part,offset in enumerate(range(0,len(rows),8),1):
        count=min(8,len(rows)-offset)
        sheet.crop((0,offset//2*390,1280,(offset+count+1)//2*390)).save(a.output/f'raw_screen_{part:02d}.jpg',quality=92)
    selection=dict(video_id=meta['id'],source_title=meta['title'],source_url=receipt['url'],source_sha256=sha(source),
        source_range=[a.start,a.end],native_first_frame=native[0]['frame_index'],native_last_frame=native[-1]['frame_index'],
        frames=rows,selection_before_model_output=True,expert_labels=0,model_calls=0,
        training_eligible=False,permission=meta['usage_permission'],leakage_group=receipt['leakage_group'],
        ground_truth_approved=False,source_previously_used_for_development=True)
    (a.output/'selection.json').write_bytes(canonical(selection))
    if a.packet:
        if not a.identity:raise ValueError('Explicit identity protocol required')
        first,last=native[0]['frame_index'],native[-1]['frame_index'];origin=native[0]['pts_s'];duration=timing['frames'][last+1]['pts_s']-origin
        subprocess.run([str(a.root/'tools/ffmpeg/bin/ffmpeg.exe'),'-v','error','-nostdin','-i',str(source),'-vf',
            f'trim=start_frame={first}:end_frame={last+1},setpts=PTS-STARTPTS','-an','-c:v','libx264','-pix_fmt','yuv420p',
            '-fps_mode','passthrough','-movflags','+faststart',str(a.output/'context.mp4')],check=True)
        packet=dict(schema=1,duration_s=duration,source_first_frame=first,source_last_frame=last,source_start_s=origin,
            source_end_s=origin+duration,source_sha256=sha(source),context_sha256=sha(a.output/'context.mp4'),
            source_url=receipt['url'],source_title=meta['title'],frames=rows,settings=SETTINGS,
            average_fps=meta['fps'],identity_protocol=a.identity,identity_label=a.identity_label,
            scope='competition development candidate; not independent test or validated event labels',
            permission=meta['usage_permission'],task='visible heel-hook setup, NOT injury or force estimation',
            selection=f'Raw-screened native source PTS [{a.start},{a.end}); no model output or GT used',
            leakage_group=receipt['leakage_group'],source_previously_used_for_development=True)
        packet['packet_id']=packet_id(packet);(a.output/'packet.json').write_bytes(canonical(packet))
    print(dict(video_id=meta['id'],frames=len(rows),packet=a.packet,source_range=[a.start,a.end]))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'));p.add_argument('--intake',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--start',type=float,required=True);p.add_argument('--end',type=float,required=True)
    p.add_argument('--stride-s',type=float,default=2.);p.add_argument('--packet',action='store_true');p.add_argument('--identity');p.add_argument('--identity-label',default='')
    a=p.parse_args()
    if not 0<a.stride_s<=5 or not 0<a.end-a.start<=90:p.error('Bounded raw screening only')
    prepare(a)
