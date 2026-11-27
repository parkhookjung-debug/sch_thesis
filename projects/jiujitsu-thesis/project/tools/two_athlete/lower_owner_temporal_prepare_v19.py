"""Seal a bounded past-only prefix without consulting human point visibility."""
import argparse
from pathlib import Path
from heel_setup_geometry_probe_v1 import read,sha,write
from lower_owner_temporal_v19 import seed_queries,valid_sequence,validate_queries,SETTINGS,METHODS
import cv2
import numpy as np
from cotracker_probe import COMMIT,WEIGHT_HASH

ROOT=Path('D:/Assign/JIUJITSU');BASE=ROOT/'data/derived/two_athlete'
SOURCE=BASE/'lower_owner_partial_v17';REFERENCE=BASE/'lower_owner_compare_v16'
CODE=('lower_owner_temporal_v19.py','lower_owner_temporal_prepare_v19.py','lower_owner_temporal_infer_v19.py')


def image(path):
    out=cv2.imdecode(np.fromfile(str(path),np.uint8),cv2.IMREAD_COLOR)
    if out is None or out.shape!=(360,640,3):raise ValueError('Image decode contract')
    return out


def verify(phase):
    plan=read(phase/'plan.json')
    if plan['settings']!=SETTINGS or plan['methods']!=list(METHODS):raise ValueError('Sealed settings changed')
    if any(sha(Path(p))!=h for p,h in plan['protected'].items()):raise ValueError('Protected source changed')
    if any(sha(Path(__file__).parent/n)!=h for n,h in plan['code_sha256'].items()):raise ValueError('Sealed code changed')
    return plan


def prepare(phase):
    if (phase/'plan.json').exists():verify(phase);return
    phase.mkdir(parents=True,exist_ok=True);prior=read(SOURCE/'plan.json');protected=dict(prior['protected'])
    for folder in (SOURCE,REFERENCE,BASE/'lower_owner_reassociate_v18'):
        for p in folder.rglob('*'):
            if p.is_file():protected[str(p)]=sha(p)
    for p in (ROOT/'data/annotations').rglob('head.json'):protected[str(p)]=sha(p)
    model=BASE/'models/cotracker3_scaled_offline.pth'
    if sha(model)!=WEIGHT_HASH:raise ValueError('CoTracker checkpoint changed')
    protected[str(model)]=WEIGHT_HASH
    pool=[]
    for p in sorted((BASE/'heel_event_fallback_v12/inference/cache').glob('*.json')):
        r=read(p);pool.append((p,r));protected[str(p)]=sha(p)
    tasks=[]
    for target in prior['tasks']:
        t=target['task'];key=target['frame']['key'];current=read(Path(target['pair_path']))
        ipath=BASE/'heel_event_reference_v4/inputs'/t['case']/'rgb_index.json'
        protected[str(ipath)]=sha(ipath);index=read(ipath)
        past=[(p,r) for p,r in pool if r['task']['case']==t['case'] and
              0<t['source_time_s']-r['task']['source_time_s']<=SETTINGS['prefix_max_s']+1e-8 and len(r['selected_people'])==2]
        past=sorted(past,key=lambda pr:pr[1]['task']['source_time_s'])[-SETTINGS['seed_observations']:]
        frame_list=[];queries=[];status='no_current_pair' if not current['selected_people'] else 'no_past_pair'
        if len(current['selected_people'])==2 and past:
            first=past[0][1]['task']['native_index']
            for native in sorted(int(i) for i in index if first<=int(i)<=t['native_index']):
                e=index[str(native)];path=ipath.parent/e['file'];protected[str(path)]=e['sha256']
                if sha(path)!=e['sha256']:raise ValueError('Native image changed')
                frame_list.append(dict(native_index=native,path=str(path),sha256=e['sha256'],time_s=e['source_pts_s']))
            if frame_list[0]['native_index']!=first or frame_list[-1]['native_index']!=t['native_index']:raise ValueError('Prefix endpoints missing')
            if frame_list[-1]['sha256']!=t['image_sha256'] or frame_list[-1]['time_s']>t['source_time_s']+1e-8:raise ValueError('Current/future mismatch')
            images=[image(Path(f['path'])) for f in frame_list];times=[f['time_s'] for f in frame_list]
            _,status=valid_sequence(images,times)
            for _,r in past:
                offset=next(i for i,f in enumerate(frame_list) if f['native_index']==r['task']['native_index'])
                queries.extend(seed_queries(r,images[offset],offset))
            validate_queries(queries,len(images))
            if status=='eligible_prefix' and not any(q['kind']!='upper' for q in queries):status='no_lower_seeds'
        tasks.append(dict(frame=target['frame'],task=t,pair_path=target['pair_path'],image=target['image'],
            prefix=frame_list,queries=queries,status=status,past_pair_keys=[r['task']['key'] for _,r in past],
            reference_used_for_seeding=False))
    write(phase/'plan.json',dict(tasks=tasks,settings=SETTINGS,methods=list(METHODS),protected=protected,
        code_sha256={n:sha(Path(__file__).parent/n) for n in CODE},model_path=str(model),model_sha256=WEIGHT_HASH,
        vendor=str(BASE/'vendor/co-tracker'),vendor_commit=COMMIT,independent_test=False,
        protocol_after_development_results=True,reference_used_for_seeding=False,
        model_target='pixel tracking not anatomy/owner prediction',training_steps=0,future_frames=0))
    print(dict(tasks=len(tasks),eligible=sum(t['status']=='eligible_prefix' for t in tasks),
               lower_seeds={t['frame']['key']:sum(q['kind']!='upper' for q in t['queries']) for t in tasks}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',type=Path,required=True);prepare(p.parse_args().phase)
