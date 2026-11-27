"""Audit cached temporal runs, frozen references, and split/direct replay equality."""
import argparse
from collections import Counter
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image, ImageDraw
from recovery_probe import atomic_json, digest, read
from torso_temporal import ARMS, torso_mask, validate_progress


def run(args):
    root,output=args.root.resolve(),args.output.resolve()
    base=root/'data/derived/two_athlete'
    names=('torso_temporal_observations_v1','torso_temporal_v1','torso_temporal_recovery_v1','torso_temporal_recovery_direct_v1')
    paths={name:base/name for name in names}
    for path in paths.values():
        state=read(path/'progress.json')
        validate_progress(path,state)
        if state['status']!='complete':
            raise ValueError('Incomplete packet')
    sources={name:digest(path/'progress.json') for name,path in paths.items()}
    done=output/'audit.json'
    code_hashes={n:digest(Path(__file__).with_name(n)) for n in
                 ('torso_temporal_audit.py','torso_temporal.py','torso_paf_probe.py','temporal_flow_probe.py','recovery_probe.py')}
    if done.exists():
        a=read(done)
        if a['sources']!=sources or a['code_hashes']!=code_hashes:
            raise ValueError('Audit source changed')
        for name,sha in {**a['files'],**code_hashes}.items():
            if digest(output/name)!=sha:
                raise ValueError('Changed audit output')
        print('Completed temporal audit verified offline.')
        return
    if any(output.iterdir()):
        raise ValueError('Nonempty audit output')
    observation=paths[names[0]]
    first=paths[names[1]]
    recovery=paths[names[2]]
    direct=paths[names[3]]
    reasons={}
    for path in (first,recovery,direct):
        counts=Counter()
        for i in range(42):
            r=read(path/f'frame_{i:03d}.json')
            seed=read(path/f'frame_{i//21*21:03d}.json')
            for arm in ARMS:
                for j,state in enumerate(r['states'][arm]):
                    if state['reference']!=seed['states'][arm][j]['reference']:
                        raise ValueError('Appearance reference was updated')
                    if state['identity_verified'] or state['measurement_eligible']:
                        raise ValueError('Unverified candidate promoted to measurement')
                indices=[s['candidate_index'] for s in r['states'][arm] if s['candidate_index'] is not None]
                if len(indices)!=len(set(indices)):
                    raise ValueError('Two athletes assigned same candidate')
                for row in r['diagnostics'].get(arm,[]):
                    counts.update(arm+':'+d['reason'] for d in row)
            if i%21 and r['pts_s']<=read(path/f'frame_{i-1:03d}.json')['pts_s']:
                raise ValueError('Non-increasing timestamps')
        reasons[path.name]=dict(counts)
    for i in range(42):
        for ext in ('json','jpg'):
            name=f'frame_{i:03d}.{ext}'
            if digest(recovery/name)!=digest(direct/name):
                raise ValueError('Split/direct replay differs')
    if read(recovery/'summary.json')!=read(direct/'summary.json'):
        raise ValueError('Replay summary differs')
    files={}
    for page in range(7):
        sheet=Image.new('RGB',(1200,1095),'white')
        for k in range(6):
            i=page*6+k
            tile=Image.open(recovery/f'frame_{i:03d}.jpg').resize((600,365))
            sheet.paste(tile,((k%2)*600,(k//2)*365))
        name=f'review_{page:02d}.jpg'
        sheet.save(output/name,quality=95)
        files[name]=digest(output/name)
    sheet=Image.new('RGB',(1200,1080),'white')
    # Same target at selected early/later observations exposes color-mask drift.
    for row,i in enumerate((0,4,8,21)):
        obs=read(observation/f'frame_{i:03d}.json')
        tracked=read(recovery/f'frame_{i:03d}.json')
        frame=cv2.imread(str(observation/obs['image']))
        for col in range(2):
            if obs['observation']==0:
                candidate=obs['seeds'][col]
                mask=cv2.imread(str(recovery/f'seed_{obs["clip"]}_{col}.png'),cv2.IMREAD_GRAYSCALE)
            else:
                index=tracked['states']['motion'][col]['candidate_index']
                if index is None:
                    ImageDraw.Draw(sheet).text((col*600+8,row*270+8),f"frame {obs['frame']} {'AB'[col]}: no motion candidate",fill='black')
                    continue
                candidate=obs['candidates'][index]
                mask=torso_mask(candidate['xy_openpose18'],frame.shape)
            ys,xs=np.nonzero(mask)
            if not len(xs):
                continue
            x1,x2=max(0,int(xs.min())-8),min(frame.shape[1],int(xs.max())+9)
            y1,y2=max(0,int(ys.min())-8),min(frame.shape[0],int(ys.max())+9)
            rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
            masked=rgb.copy()
            masked[mask==0]=220
            for part,array in enumerate((rgb,masked)):
                tile=Image.fromarray(array[y1:y2,x1:x2])
                tile.thumbnail((280,220))
                sheet.paste(tile,(col*600+part*300+(300-tile.width)//2,row*270+35))
            ImageDraw.Draw(sheet).text((col*600+8,row*270+8),f"{obs['video']} {obs['frame']} {'AB'[col]}: local crop | appearance mask",fill='black')
    sheet.save(output/'appearance_patches.jpg',quality=95)
    files['appearance_patches.jpg']=digest(output/'appearance_patches.jpg')
    for name in code_hashes:
        shutil.copyfile(Path(__file__).with_name(name),output/name)
    audit=dict(sources=sources,code_hashes=code_hashes,files=files,
               split_direct_json_and_preview_exact=42,frozen_reference_records_checked=126,
               reference_updates=0,identity_promotions=0,new_inferences=0,
               gate_diagnostic_counts=reasons,accuracy=None)
    atomic_json(done,audit)
    print('42/42 replay JSON and previews identical; frozen references and guards verified.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path.cwd())
    parser.add_argument('--output',type=Path,default=Path('data/derived/two_athlete/torso_temporal_audit_v1'))
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    run(args)
