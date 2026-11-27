"""Prepare a native-PTS raw clip before interaction-model outputs or event labels."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import cv2
import numpy as np
from PIL import Image,ImageDraw
from small_expert_review_app.server import read,sha
from heel_setup_video_v1 import SETTINGS,canonical,packet_id


def prepare(root,output,start=70.,end=84.):
    intake=root/'data/derived/two_athlete/cross_model_temporal_v1/intake'
    source=intake/'source.mp4';timing=read(intake/'timestamps.json')
    if sha(source)!=timing['sha256'] or timing['status']!='ok':raise ValueError('Source provenance mismatch')
    if output.exists():raise ValueError('Refusing to overwrite prepared clip')
    if not 0<=start<end<timing['frames'][-1]['pts_s']:raise ValueError('Invalid source interval')
    native=[r for r in timing['frames'] if start<=r['pts_s']<end]
    first,last=native[0]['frame_index'],native[-1]['frame_index'];origin=native[0]['pts_s']
    duration=timing['frames'][last+1]['pts_s']-origin
    output.mkdir(parents=True);(output/'frames').mkdir();(output/'analysis_frames').mkdir()
    ffmpeg=root/'tools/ffmpeg/bin/ffmpeg.exe'
    subprocess.run([str(ffmpeg),'-v','error','-nostdin','-i',str(source),'-vf',
        f'trim=start_frame={first}:end_frame={last+1},setpts=PTS-STARTPTS',
        '-an','-c:v','libx264','-pix_fmt','yuv420p','-fps_mode','passthrough','-movflags','+faststart',str(output/'context.mp4')],check=True)
    cap=cv2.VideoCapture(str(source));cap.set(cv2.CAP_PROP_POS_FRAMES,first)
    selected=set(range(first,last+1,6));tasks=[];screens=[];screen_indices=set(range(first,last+1,48));previous=None;deltas=[]
    try:
        for index in range(first,last+1):
            ok,bgr=cap.read()
            if not ok:raise ValueError('Incomplete clip decode')
            small=cv2.resize(bgr,(640,360),interpolation=cv2.INTER_AREA)
            if previous is not None:deltas.append(float(np.abs(small.astype(float)-previous).mean()))
            previous=small.astype(float)
            if index in selected:
                key=f'f_{index}';path=output/'analysis_frames'/f'{key}.png'
                ok,png=cv2.imencode('.png',small)
                if not ok:raise ValueError('PNG encode failed')
                png.tofile(str(path));tasks.append(dict(key=key,frame=index,time_s=timing['frames'][index]['pts_s']-origin,image_sha256=sha(path)))
            if index in screen_indices:
                key=f'raw_{index}';path=output/'frames'/f'{key}.png'
                ok,png=cv2.imencode('.png',small);png.tofile(str(path))
                screens.append(dict(key=key,time_s=timing['frames'][index]['pts_s']-origin,width=640,height=360,image_sha256=sha(path)))
    finally:cap.release()
    sheet=Image.new('RGB',(1280,392*((len(screens)+1)//2)),'white');draw=ImageDraw.Draw(sheet)
    for i,r in enumerate(screens):
        x,y=i%2*640,i//2*392;sheet.paste(Image.open(output/'frames'/f"{r['key']}.png"),(x,y+30));draw.text((x+8,y+8),f"RAW {r['time_s']:.3f}s / no event label",fill='black')
    sheet.save(output/'raw_screen.jpg',quality=92)
    packet=dict(schema=1,duration_s=duration,source_first_frame=first,source_last_frame=last,
        source_start_s=origin,source_end_s=origin+duration,source_sha256=sha(source),
        source_url='https://www.youtube.com/watch?v=-j_IZ7OVQGM',source_title='The Small Change That Will Transform Your Heel Hook',
        context_sha256=sha(output/'context.mp4'),frames=screens,settings=SETTINGS,
        identity_protocol='A: initially left purple-top athlete; B: initially right black-top athlete. Retain physical identity, use unknown when unclear.',
        scope='one previously adapted development source; not an independent test',
        permission='local development inference/review only; training and redistribution permission unverified',
        task='visible heel-hook setup, NOT injury or force estimation',
        selection=f'raw-only screened source PTS [{start},{end}) before interaction output/interval reviews')
    packet['packet_id']=packet_id(packet);(output/'packet.json').write_bytes(canonical(packet))
    plan=dict(packet_id=packet['packet_id'],stride_native_frames=6,tasks=tasks,settings=SETTINGS,
        maximum_native_mean_rgb_change=max(deltas),cut_review_required=True,raw_screen_reviewed=False,
        expert_interval_count=0,training_steps=0)
    (output/'plan.json').write_bytes(canonical(plan));print(dict(duration_s=duration,samples=len(tasks),screen_images=len(screens)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'));p.add_argument('--output',type=Path,required=True)
    p.add_argument('--start',type=float,default=70.);p.add_argument('--end',type=float,default=84.)
    a=p.parse_args();prepare(a.root,a.output,a.start,a.end)
