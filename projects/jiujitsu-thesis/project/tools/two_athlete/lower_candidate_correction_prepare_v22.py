"""Model-first drafts from cached pose and RGB upper-body appearance; no human GT."""
import argparse
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

from heel_setup_geometry_probe_v1 import read, sha, write
from lower_candidate_review_v21 import packet_id


def appearance(image, person):
    xy=np.asarray(person['xy'],float);scores=np.asarray(person['scores'],float)
    upper=[5,6,11,12]
    if not np.isfinite(xy[upper]).all() or min(scores[upper])<.3:
        return None
    shoulder=xy[[5,6]].mean(0);hip=xy[[11,12]].mean(0)
    radius=max(3,min(10,int(np.linalg.norm(hip-shoulder)*.10)))
    patches=[]
    for fraction in (.2,.35,.5,.65):
        x,y=np.rint(shoulder+(hip-shoulder)*fraction).astype(int)
        if not radius<=x<image.shape[1]-radius or not radius<=y<image.shape[0]-radius:
            return None
        patches.append(image[y-radius:y+radius+1,x-radius:x+radius+1].reshape(-1,3))
    rgb=np.concatenate(patches).astype(float)/255.
    hist=np.histogramdd(rgb,bins=(6,6,6),range=((0,1),(0,1),(0,1)))[0].ravel()
    hist=np.sqrt(hist/max(1,hist.sum()))
    return dict(feature=hist,torso=((shoulder+hip)/2).tolist())


def assign(feature, reference, max_distance=.85, min_margin=.08):
    if feature is None:return dict(owner='unknown',distance=None,margin=None)
    costs={a:float(np.linalg.norm(feature-reference[a]))/np.sqrt(2) for a in ('A','B')}
    owner=min(costs,key=costs.get);margin=costs['B' if owner=='A' else 'A']-costs[owner]
    return dict(owner=owner if costs[owner]<=max_distance and margin>=min_margin else 'unknown',
                distance=costs[owner],margin=margin)


def prepare(source,output):
    old=read(source/'packet/packet.json');output.mkdir(parents=True,exist_ok=True)
    reference={};reference_anchors={};frames=[];media={};protected={}
    for f in old['frames']:
        path=source/'inference'/(f['key']+'.json');record=read(path)
        image_path=source/'packet/frames'/(f['key']+'.png')
        if sha(image_path)!=f['image_sha256']:raise ValueError('RGB source changed')
        image=np.asarray(Image.open(image_path).convert('RGB'))
        people=record['retained_people'];features=[appearance(image,p) for p in people]
        if f['case'] not in reference:
            valid=[a for a in features if a is not None]
            if len(valid)!=2:raise ValueError('Reference needs exactly two model upper observations')
            valid.sort(key=lambda a:a['torso'][0])
            reference[f['case']]={name:a['feature'] for name,a in zip(('A','B'),valid)}
            reference_anchors[f['case']]=dict(frame_key=f['key'],anchors={name:a['torso'] for name,a in zip(('A','B'),valid)},
                descriptors=dict(A='첫 화면 왼쪽 상체의 선수',B='첫 화면 오른쪽 상체의 선수'),
                association='AI RGB upper-appearance draft, not verified physical ID')
        assignments=[assign(a['feature'] if a else None,reference[f['case']]) for a in features]
        # Keep the primary RTMW proposal when present; avoid forcing users to annotate
        # auxiliary disagreement and scheduled background points as anatomical labels.
        model='RTMW' if record['wholebody'] else 'RTMO'
        proposals=[]
        for p in f['proposals']:
            if p['model']!=model:continue
            n=p['model_slot'];q=dict(p)
            q['auto_draft']=dict(kind=p['suggested_kind'],owner=assignments[n]['owner'],xy=p['xy'],
                source='cached_pose_and_current_rgb_upper_appearance',verified=False)
            proposals.append(q)
        anchors=[dict(slot=i,xy=a['torso'],**assignments[i]) for i,a in enumerate(features) if a is not None]
        new={k:v for k,v in f.items() if k!='proposals'}|dict(proposals=proposals,auto_anchors=anchors)
        frames.append(new)
        dest=output/'frames'/(f['key']+'.png');dest.parent.mkdir(exist_ok=True);shutil.copy2(image_path,dest)
        m=old['media'][f['key']];dest_video=output/m['video'];dest_video.parent.mkdir(exist_ok=True)
        shutil.copy2(source/'packet'/m['video'],dest_video);media[f['key']]=m
        protected[str(path.resolve())]=sha(path);protected[str(image_path.resolve())]=sha(image_path)
    packet={k:v for k,v in old.items() if k not in ('frames','media','packet_id')}
    packet.update(frames=frames,media=media,workflow='model_first_correction_v22',owner_reference=reference_anchors,
        draft_confirmed_by_human=False,source_packet_id=old['packet_id'],auto_owner_verified=False)
    packet['packet_id']=packet_id(packet);write(output/'packet.json',packet)
    write(output/'preparation_receipt.json',dict(protected=protected,original_packet_sha256=sha(source/'packet/packet.json'),
        packet_sha256=sha(output/'packet.json'),frames=len(frames),proposals=sum(len(f['proposals']) for f in frames),
        model_calls=0,training_steps=0,new_human_answers=0,source_core_sha256=sha(Path(__file__)),
        removed_auxiliary_points_are_not_negatives=True,owner_appearance_thresholds=dict(max_distance=.85,min_margin=.08)))
    print(dict(frames=len(frames),draft_points=sum(len(f['proposals']) for f in frames),model_calls=0,human_answers=0))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();prepare(a.source,a.output)
