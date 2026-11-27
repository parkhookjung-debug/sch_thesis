"""Six additional licensed open-guard frames; no confidence-based selection."""
import argparse
import io
from pathlib import Path, PurePosixPath
import zipfile
import numpy as np
from PIL import Image, ImageDraw
from public_bjj_prepare import RangeFile, IMAGES_URL
from recovery_probe import read, digest, atomic_json
from buctd_domain_data import letterbox


def select(rows, excluded):
    chosen=[]
    for prefix in ('00','01','02'):
        for position in ('open_guard1','open_guard2'):
            old=[*excluded,*[r['image'] for r in chosen]]
            pool=sorted((r for r in rows if r['image'][:2]==prefix and
                r['position']==position and 'pose1' in r and 'pose2' in r and
                not any(k[:2]==prefix and abs(int(k[2:])-int(r['image'][2:]))<=90 for k in old)),key=lambda r:r['image'])
            if not pool:raise ValueError('Empty open-guard stratum')
            chosen.append(pool[len(pool)//2])
    return chosen


def run(a):
    annotation=a.root/'data/external/vicos_bjj_v1/annotations.json'
    excluded=set()
    for folder in ('subset_v1','expansion_v1'):
        excluded.update(p.stem for p in (annotation.parent/folder/'images').glob('*'))
    old=a.root/'data/derived/two_athlete/hard_contact_intake_v1/intake.json'
    excluded.update(r['image'] for r in read(old)['rows'])
    rows=select(read(annotation),excluded)
    contract=dict(annotation_sha256=digest(annotation),runner_sha256=digest(Path(__file__)),
        excluded=sorted(excluded),selection='median open_guard1 and open_guard2 in each sequence 00..02; exclude prior +/-90 frames; no pose-score selection',
        license='CC BY-NC-SA 4.0',source='https://www2.vicos.si/resources/jiujitsu/',
        independent_ground_truth=False,local_noncommercial_only=True)
    a.output.mkdir(parents=True,exist_ok=True)
    if (a.output/'intake.json').exists():
        doc=read(a.output/'intake.json')
        if doc['contract']!=contract or doc['rows']!=rows:raise ValueError('Changed intake contract')
        for name,sha in doc['files'].items():
            if digest(a.output/name)!=sha:raise ValueError('Changed raw frame')
        print('Offline verified; zero downloads');return
    (a.output/'images').mkdir(exist_ok=True);(a.output/'inspect').mkdir(exist_ok=True)
    remote=RangeFile(IMAGES_URL,budget=16*1024*1024);files={}
    with zipfile.ZipFile(remote) as archive:
        members={}
        for info in archive.infolist():
            path=PurePosixPath(info.filename)
            if path.suffix.lower() in ('.jpg','.jpeg','.png'):
                if path.stem in members:raise ValueError('Duplicate archive image')
                members[path.stem]=info
        for row in rows:
            key=row['image'];info=members[key]
            if max(info.compress_size,info.file_size)>4*1024*1024:raise ValueError('Oversized member')
            data=archive.read(info);raw=Image.open(io.BytesIO(data)).convert('RGB');raw.load()
            path=a.output/'images'/f'{key}.jpg';path.write_bytes(data);files[f'images/{key}.jpg']=digest(path)
            rgb,factor,offset=letterbox(np.asarray(raw));im=Image.fromarray(rgb)
            im.save(a.output/'inspect'/f'{key}_raw.png')
            upper=im.copy();d=ImageDraw.Draw(upper)
            for owner,field in enumerate(('pose1','pose2')):
                for j,(x,y,c) in enumerate(row[field][:11]):
                    if c<.7:continue
                    x,y=(np.array([x,y])+.5)*factor-.5+offset
                    color='#007d91' if owner==0 else '#c45500'
                    d.ellipse((x-3,y-3,x+3,y+3),outline=color,width=2);d.text((x+3,y),f'{owner}:{j}',fill=color)
            upper.save(a.output/'inspect'/f'{key}_upper.png')
            for kind in ('raw','upper'):
                name=f'inspect/{key}_{kind}.png';files[name]=digest(a.output/name)
            print('acquired',key,raw.size,flush=True)
    atomic_json(a.output/'intake.json',dict(contract=contract,rows=rows,files=files,
        transfer_bytes=remote.transferred,archive_identity=dict(size=remote.size,etag=remote.etag),
        training_authorized=False,screening_pending=True,no_multicamera_fusion=True))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--output',type=Path,default=Path('output/open_guard_intake_v1'));run(p.parse_args())
