"""Position-stratified licensed intake; no pose confidence selection."""
import argparse
import io
from pathlib import Path, PurePosixPath
import zipfile
from PIL import Image, ImageDraw
from public_bjj_prepare import RangeFile, IMAGES_URL
from recovery_probe import atomic_json, digest, read
from buctd_domain_data import letterbox
import numpy as np


def select(rows, old):
    chosen=[]
    for prefix in ('00','01','02','03','04','05'):
        positions=('closed_guard1','closed_guard2') if prefix in ('00','01','02') else ('5050_guard',)
        pool=sorted((r for r in rows if r['image'][:2]==prefix and
            r['position'] in positions and 'pose1' in r and 'pose2' in r and
            not any(o[:2]==prefix and abs(int(o[2:])-int(r['image'][2:]))<=90 for o in old)),
            key=lambda r:r['image'])
        if not pool:raise ValueError('Empty acquisition stratum')
        chosen.append(pool[len(pool)//2])
    return chosen


def run(args):
    root=args.root;out=args.output;out.mkdir(parents=True,exist_ok=True)
    ann=root/'data/external/vicos_bjj_v1/annotations.json'
    old=set()
    for folder in ('subset_v1','expansion_v1'):
        old.update(p.stem for p in (ann.parent/folder/'images').glob('*'))
    rows=select(read(ann),old)
    contract=dict(annotation_sha256=digest(ann),runner_sha256=digest(Path(__file__)),
        excluded=sorted(old),selection='median frame per sequence; 00..02 closed_guard, 03..05 5050_guard; no pose score or leg-chain gate',
        license='CC BY-NC-SA 4.0',source='https://www2.vicos.si/resources/jiujitsu/',
        independent_ground_truth=False,local_noncommercial_only=True)
    path=out/'intake.json'
    if path.exists():
        doc=read(path)
        if doc['contract']!=contract or doc['rows']!=rows:raise ValueError('Changed intake')
        for name,sha in doc['files'].items():
            if digest(out/name)!=sha:raise ValueError('Changed acquired file')
        print('Intake verified offline; zero download');return
    (out/'images').mkdir(exist_ok=True);(out/'inspect').mkdir(exist_ok=True)
    remote=RangeFile(IMAGES_URL,budget=16*1024*1024)
    files={}
    with zipfile.ZipFile(remote) as zipped:
        members={}
        for i in zipped.infolist():
            n=PurePosixPath(i.filename)
            if n.suffix.lower() in ('.jpg','.jpeg','.png'):
                if n.stem in members:raise ValueError('Duplicate archive stem')
                members[n.stem]=i
        for r in rows:
            key=r['image'];info=members[key]
            if max(info.file_size,info.compress_size)>4*1024*1024:raise ValueError('Oversized member')
            data=zipped.read(info);im=Image.open(io.BytesIO(data)).convert('RGB');im.load()
            name='images/'+key+'.jpg';(out/name).write_bytes(data);files[name]=digest(out/name)
            rgb,scale,offset=letterbox(np.asarray(im))
            raw=Image.fromarray(rgb);raw.save(out/'inspect'/f'{key}_raw.png')
            upper=raw.copy();d=ImageDraw.Draw(upper)
            for owner,field in enumerate(('pose1','pose2')):
                color='#007d91' if owner==0 else '#c45500'
                for j,(x,y,c) in enumerate(r[field][:11]):
                    if c<.7:continue
                    x,y=(np.array([x,y])+.5)*scale-.5+offset
                    d.ellipse((x-3,y-3,x+3,y+3),outline=color,width=2)
                    d.text((x+3,y),f'{owner}:{j}',fill=color)
            upper.save(out/'inspect'/f'{key}_upper.png')
            for kind in ('raw','upper'):
                n=f'inspect/{key}_{kind}.png';files[n]=digest(out/n)
            print('acquired',key,im.size,flush=True)
    atomic_json(path,dict(contract=contract,rows=rows,files=files,transfer_bytes=remote.transferred,
        archive_identity=dict(size=remote.size,etag=remote.etag),training_authorized=False,
        screening_pending=True,no_multicamera_fusion=True))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--output',type=Path,required=True);run(p.parse_args())
