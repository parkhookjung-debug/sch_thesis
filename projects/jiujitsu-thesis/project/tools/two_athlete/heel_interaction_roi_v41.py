"""Unordered cross-person wrist/ankle region proposals, never grip or owner truth."""
import argparse
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from heel_hook_regions_v1 import enclosing_crop
from heel_setup_geometry_probe_v1 import read,sha,write
from upper_duplicate_v1 import suppress,upper

SETTINGS=dict(joint_confidence=.5,max_wrist_ankle_distance_px=80.,margin_px=36,
    hypotheses='all reliable cross-person elbow-wrist / knee-ankle pairs inside proximity gate',
    include_upper_context=True,force_two=False,semantic_contact_verified=False,
    physical_identity_verified=False,temporal_tracking=False,training_steps=0,
    scope='24 deterministic sampled frames, feasibility only; no model performance conclusion')


def region(people):
    result=dict(bounds=[0,0,640,360],status='full_scene_fallback',reason='not_exactly_two_candidates',
                hypotheses=[],physical_identity_verified=False,semantic_contact_verified=False)
    candidates=suppress(people)['candidates']
    if len(candidates)!=2: return result
    prepared=[]
    for p in candidates:
        xy,valid=upper(p); valid &= np.asarray(p['scores'])>=SETTINGS['joint_confidence']
        prepared.append((xy,valid))
    points=[]; hypotheses=[]
    for a,b in ((0,1),(1,0)):
        xy,valid=prepared[a]; other,other_valid=prepared[b]
        for elbow,wrist in ((7,9),(8,10)):
            for knee,ankle in ((13,15),(14,16)):
                if not (valid[elbow] and valid[wrist] and other_valid[knee] and other_valid[ankle]): continue
                distance=float(np.linalg.norm(xy[wrist]-other[ankle]))
                if distance>SETTINGS['max_wrist_ankle_distance_px']: continue
                points.extend([xy[elbow],xy[wrist],other[knee],other[ankle]])
                # Upper anchors preserve the body context without assigning an attacker role.
                points.extend(xy[i] for i in (5,6,11,12) if valid[i])
                points.extend(other[i] for i in (11,12) if other_valid[i])
                hypotheses.append(dict(detection_a=a,detection_b=b,elbow=elbow,wrist=wrist,
                                       knee=knee,ankle=ankle,distance_px=distance))
    if not hypotheses:
        result['reason']='no_reliable_cross_person_wrist_ankle_context'; return result
    result.update(bounds=enclosing_crop(points,SETTINGS['margin_px']),status='interaction_context_hypothesis',
                  reason='geometry_only_not_grip_or_ownership',hypotheses=hypotheses)
    return result


def run(root,out):
    from environment_pose_probe import RTMO_SHA,verify_vendor
    from rtmo_probe import VENDOR_COMMIT,decode
    vendor=root/'data/derived/two_athlete/vendor/rtmlib'; verify_vendor(vendor,VENDOR_COMMIT)
    sys.path.insert(0,str(vendor))
    from rtmlib import RTMO
    from rtmlib.tools.object_detection.post_processings import multiclass_nms
    model_path=root/'data/derived/two_athlete/models/rtmo_l_body7_640/end2end.onnx'
    if sha(model_path)!=RTMO_SHA: raise ValueError('Retained official pose model differs')
    tasks=[]
    for version in ('heel_binary_comparison_v36','heel_new_review_v38'):
        folder=root/'data/derived/two_athlete'/version; plan=read(folder/'data_plan.json'); units=read(folder/'units.json')
        for ident in sorted({u['clip'] for u in units}):
            selected=[u for u in units if u['clip']==ident]
            positions=np.linspace(0,len(selected)-1,4).astype(int)
            for ordinal,j in enumerate(positions):
                u=selected[j]; row=plan['frames'][u['center_frame_row']]
                if sha(Path(row['image']))!=row['image_sha256']: raise ValueError('Native sample changed')
                tasks.append(dict(key=ident+'_'+str(ordinal),image=row['image'],image_sha256=row['image_sha256'],
                    clip=ident,reference_time_s=u['reference_time_s']))
    out.mkdir(parents=True,exist_ok=True); cache=out/'cache'; cache.mkdir(exist_ok=True)
    write(out/'plan.json',dict(settings=SETTINGS,tasks=tasks,model_sha256=RTMO_SHA,vendor_commit=VENDOR_COMMIT,
                              code_sha256=sha(Path(__file__)),human_label_inputs=False))
    model=None; records=[]; new=0
    for task in tasks:
        path=cache/(task['key']+'.json')
        if not path.exists():
            if model is None: model=RTMO(str(model_path),model_input_size=(640,640),backend='onnxruntime',device='cpu')
            image=cv2.imdecode(np.fromfile(task['image'],np.uint8),cv2.IMREAD_COLOR)
            if image is None or image.shape!=(360,640,3): raise ValueError('Full frame contract differs')
            start=time.perf_counter(); actual,ratio=model.preprocess(image)
            raw=decode(model.inference(actual),ratio,[0,0],multiclass_nms)
            people=[dict(xy=p['raw_xy'],scores=p['raw_keypoint_scores'],detector_score=p['detection_score']) for p in raw]
            write(path,dict(task=task,people=people,region=region(people),elapsed_s=time.perf_counter()-start)); new+=1
        record=read(path)
        if record['task']!=task or record['region']!=region(record['people']): raise ValueError('Region replay differs')
        records.append(record); print(dict(frame=task['key'],region=record['region']['status']),flush=True)
    font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',17)
    for clip in sorted({r['task']['clip'] for r in records}):
        rows=[r for r in records if r['task']['clip']==clip]
        sheet=Image.new('RGB',(960,4*290),'white'); draw=ImageDraw.Draw(sheet)
        for i,r in enumerate(rows):
            y=i*290; box=r['region']['bounds']
            with Image.open(r['task']['image']) as im:
                full=im.convert('RGB'); marked=full.copy(); ImageDraw.Draw(marked).rectangle(box,outline='#00a6a6',width=4)
                zoom=full.crop(box); zoom.thumbnail((480,250))
                sheet.paste(marked.resize((480,270)),(0,y+20)); sheet.paste(zoom,(480+(480-zoom.width)//2,y+25))
            draw.text((5,y),clip+f" {r['task']['reference_time_s']:.2f}s | "+r['region']['status'],font=font,fill='black')
        path=out/(clip+'.png')
        if path.exists():
            with Image.open(path) as im:
                if not np.array_equal(np.array(im),np.array(sheet)): raise ValueError('Frozen preview differs')
        else: sheet.save(path)
    available=sum(r['region']['status']=='interaction_context_hypothesis' for r in records)
    write(out/'receipt.json',dict(samples=len(records),available_region_hypotheses=available,
        full_scene_fallbacks=len(records)-available,accuracy=None,ownership_accuracy=None,
        semantic_grip_accuracy=None,optimizer_steps=0,model_sha256=RTMO_SHA,
        cache={p.name:sha(p) for p in cache.glob('*.json')},
        previews={p.name:sha(p) for p in out.glob('*.png')},code_sha256=sha(Path(__file__))))
    print(dict(samples=len(records),new_pose_frames_this_run=new,available_hypotheses=available,
               semantic_accuracy=None,optimizer_steps=0),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--output',type=Path,required=True); a=p.parse_args(); run(a.root,a.output)
