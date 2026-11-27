"""Bounded single-view sample of a new contact domain, never independent BJJ GT."""
import argparse
import io
import os
from pathlib import Path
import re
import shutil
import zipfile
import zlib

import numpy as np
from PIL import Image, ImageDraw

from harmony_subset import adapt, load_publisher_npy, preview
from public_bjj_prepare import RangeFile, HARMONY_REVISION
from recovery_probe import atomic_json, digest, read

URL = f'https://huggingface.co/datasets/Jyun-Ting/Harmony4D/resolve/{HARMONY_REVISION}/train/02_grappling.zip'
SIZE = 44070674836
LFS_SHA = 'fc112c64c07c76d9a71a3d6af97efc46fb0bf9c2ab5de267dd3f42eae5f6a00c'
BUDGET = 192 * 1024 * 1024
CODE = ('harmony_contact_packet.py','harmony_subset.py','harmony_index.py','public_bjj_prepare.py','recovery_probe.py')
BODY_MAP = ((16,5),(17,6),(18,7),(19,8),(20,9),(21,10),(1,11),(2,12),(4,13),(5,14),(7,15),(8,16))


def select(index):
    names={r['name'] for r in index}
    if len(names)!=len(index):
        raise ValueError('Duplicate archive members')
    groups={}
    for name in sorted(names):
        match=re.fullmatch(r'02_grappling/(\d{3}_grappling)/exo/cam01/images/(\d{5})\.jpg',name)
        if not match:
            continue
        sequence,frame=match.groups()
        prefix=f'02_grappling/{sequence}/processed_data'
        poses=f'{prefix}/poses2d/cam01/{frame}.npy'
        boxes=f'{prefix}/bbox/cam01/{frame}.npy'
        if poses in names and boxes in names:
            groups.setdefault(sequence,[]).append(dict(sequence=sequence,camera='cam01',frame=int(frame),
                                                       image=name,poses=poses,boxes=boxes))
    keys=sorted(k for k in groups if len(groups[k])>=10)
    if not keys:
        raise ValueError('No matching single-view sequence with ten frames')
    selected=[keys[i] for i in np.linspace(0,len(keys)-1,min(8,len(keys)),dtype=int)]
    plan=[groups[k][int((len(groups[k])-1)*q)] for k in selected for q in (.1,.5,.9)]
    return plan,dict(available_sequences=len(keys),selected_sequences=selected,
                     matched_frames={k:len(groups[k]) for k in selected})


def training_candidate(subject,width,height):
    xy=np.asarray(subject['smpl45_xy'])
    if xy.shape!=(45,2) or not np.isfinite(xy).all():
        raise ValueError('Invalid SMPL45 coordinates')
    points=[None]*17
    for source,target in BODY_MAP:
        x,y=map(float,xy[source])
        points[target]=dict(xy=[x,y],source_index=source,visibility=None,confidence=None,
                            in_image=0<=x<width and 0<=y<height,
                            origin='publisher_smpl_projection_not_manual_landmark')
    return dict(publisher_instance_id=subject['publisher_instance_id'],keypoints=points,
                training_loss_weights=[0]*17,training_eligible=False,identity_verified=False,
                blockers=['projection_quality_unreviewed','visibility_unknown','usage_scope_pending'],
                global_athlete_id=None)


def verify(output,cp):
    for name,sha in cp['files'].items():
        if Path(name).name!=name or digest(output/name)!=sha:
            raise ValueError('Changed packet file: '+name)
    plan=cp.get('plan',[])
    if cp['completed']!=list(range(len(cp['completed']))) or len(cp['completed'])>len(plan):
        raise ValueError('Invalid progress')
    for i in cp['completed']:
        r=read(output/f'sample_{i:02d}.json')
        if r['source']!=plan[i] or r['training_eligible'] or r['identity_verified']:
            raise ValueError('Changed sample source or approval')
    if cp['status']=='complete' and len(cp['completed'])!=len(plan):
        raise ValueError('Premature completion')


def read_member(archive,info,output,name,limit):
    if (info.file_size<=0 or max(info.file_size,info.compress_size)>limit
            or info.flag_bits&1 or info.compress_type not in (zipfile.ZIP_STORED,zipfile.ZIP_DEFLATED)):
        raise ValueError('Unsupported or oversized member')
    path=output/name
    data=path.read_bytes() if path.exists() else archive.read(info)
    if len(data)!=info.file_size or zlib.crc32(data)!=info.CRC:
        raise ValueError('Member CRC or size mismatch')
    if not path.exists():
        part=path.with_suffix(path.suffix+'.part')
        part.write_bytes(data)
        os.replace(part,path)
    return data


def finish(output,cp):
    rows=[read(output/f'sample_{i:02d}.json') for i in cp['completed']]
    for start in range(0,len(rows),6):
        canvas=Image.new('RGB',(1500,1200),'white')
        for slot,row in enumerate(rows[start:start+6]):
            with Image.open(output/row['image_file']) as image:
                image=image.convert('RGB')
                image.thumbnail((740,345))
                x,y=(slot%2)*750,(slot//2)*400
                canvas.paste(image,(x+(750-image.width)//2,y+40))
                ImageDraw.Draw(canvas).text((x+8,y+8),f"{start+slot:02d} | {row['source']['sequence']} | frame {row['source']['frame']}",fill='black')
        name=f'sheet_{start//6:02d}.jpg'
        canvas.save(output/name,quality=95)
        cp['files'][name]=digest(output/name)
    candidates=dict(dataset_kind='publisher_contact_projection_candidates',camera='cam01',
                    independent_ground_truth=False,training_eligible=False,rows=rows)
    atomic_json(output/'candidates.json',candidates)
    cp['files']['candidates.json']=digest(output/'candidates.json')
    summary=dict(images=len(rows),publisher_person_samples=2*len(rows),
                 mapped_body_candidates=24*len(rows),mapped_lower_candidates=12*len(rows),
                 trainable_points=0,optimizer_updates=0,accuracy=None,
                 screening='pending_visual_review',single_view_inputs=True,labels_multiview_derived=True,
                 successful_range_payload_bytes=sum(t['bytes'] for t in cp['transfers']),
                 full_archive_downloaded=False)
    atomic_json(output/'summary.json',summary)
    cp['files']['summary.json']=digest(output/'summary.json')
    cp['status']='complete'
    atomic_json(output/'checkpoint.json',cp)
    print(summary,flush=True)


def run(args,remote_factory=RangeFile):
    output=args.output
    output.mkdir(parents=True,exist_ok=True)
    path=output/'checkpoint.json'
    provenance=dict(url=URL,archive_bytes=SIZE,revision=HARMONY_REVISION,
                    whole_file_sha256_not_verified=LFS_SHA,budget=BUDGET,
                    selection='up_to_8_evenly_spaced_sequences_cam01_10_50_90_percent',
                    code={n:digest(Path(__file__).with_name(n)) for n in CODE})
    if path.exists():
        cp=read(path)
        if cp['provenance']!=provenance:
            raise ValueError('Changed inputs/code; use packet snapshot or new output')
        verify(output,cp)
        if cp['status']=='complete':
            print('Verified complete contact packet offline; no network',flush=True)
            return cp
    else:
        if any(p.name!='.running.lock' for p in output.iterdir()):
            raise ValueError('Nonempty output without checkpoint')
        cp=dict(provenance=provenance,files={},completed=[],transfers=[],status='in_progress')
        for name,sha in provenance['code'].items():
            shutil.copyfile(Path(__file__).with_name(name),output/name)
            cp['files'][name]=sha
        atomic_json(path,cp)
    remaining=BUDGET-sum(t['bytes'] for t in cp['transfers'])
    if remaining<=0:
        raise ValueError('Cumulative successful-payload budget exhausted')
    remote=remote_factory(URL,budget=remaining)
    transfer=dict(bytes=0,finished=False)
    cp['transfers'].append(transfer)
    try:
        if remote.size!=SIZE or (cp.get('etag') and cp['etag']!=remote.etag):
            raise ValueError('Archive identity changed')
        cp['etag']=remote.etag
        with zipfile.ZipFile(remote) as archive:
            if 'plan' not in cp:
                index=[dict(name=i.filename,size=i.file_size,compressed_size=i.compress_size,
                            crc32=i.CRC,header_offset=i.header_offset,method=i.compress_type) for i in archive.infolist()]
                plan,info=select(index)
                atomic_json(output/'index.json',index)
                cp['files']['index.json']=digest(output/'index.json')
                cp.update(plan=plan,selection_info=info)
                transfer['bytes']=remote.transferred
                atomic_json(path,cp)
                print('Selected',info,'samples',len(plan),'index payload',remote.transferred,flush=True)
            for i in range(len(cp['completed']),min(len(cp['plan']),len(cp['completed'])+args.max_samples)):
                task=cp['plan'][i]
                local={}
                for key in ('image','poses','boxes'):
                    name=f'{i:02d}_{key}'+Path(task[key]).suffix
                    data=read_member(archive,archive.getinfo(task[key]),output,name,4*1024*1024 if key=='image' else 128*1024)
                    local[key]=(name,data)
                    cp['files'][name]=digest(output/name)
                with Image.open(io.BytesIO(local['image'][1])) as image:
                    if image.width*image.height>20_000_000:
                        raise ValueError('Oversized image')
                    image=image.convert('RGB')
                    subjects=adapt(load_publisher_npy(local['poses'][1]),load_publisher_npy(local['boxes'][1]),image.width,image.height)
                    name=f'preview_{i:02d}.jpg'
                    preview(image,task,subjects,output/name)
                    cp['files'][name]=digest(output/name)
                    row=dict(source=task,image_file=local['image'][0],width=image.width,height=image.height,
                             subjects=subjects,body_candidates=[training_candidate(s,image.width,image.height) for s in subjects],
                             label_origin='publisher_multi_view_model_derived',identity_verified=False,
                             training_eligible=False,split='development_quarantine',
                             all_camera_group='Harmony4D:02_grappling:'+task['sequence'],
                             conservative_subject_pool_group='Harmony4D:02_grappling:unresolved_subject_pool')
                name=f'sample_{i:02d}.json'
                atomic_json(output/name,row)
                cp['files'][name]=digest(output/name)
                cp['completed'].append(i)
                transfer['bytes']=remote.transferred
                atomic_json(path,cp)
                print(f"Prepared {i+1}/{len(cp['plan'])}: {task['sequence']}:{task['frame']}",flush=True)
        transfer['finished']=True
    finally:
        transfer['bytes']=remote.transferred
        atomic_json(path,cp)
        remote.close()
    if len(cp['completed'])==len(cp['plan']):
        finish(output,cp)
    return cp


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--max-samples',type=int,default=24,choices=range(1,25))
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    lock=args.output/'.running.lock'
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    try:
        os.write(fd,str(os.getpid()).encode('ascii'))
        os.close(fd)
        run(args)
    finally:
        lock.unlink()
