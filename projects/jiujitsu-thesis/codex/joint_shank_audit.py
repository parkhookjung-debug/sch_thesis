"""Replay assignment and diagnose candidate ceilings without modifying model outputs."""
import argparse
from collections import defaultdict
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import torch

from contact_pose_learning import verified
from joint_shank_experiment import run_decoder,aggregate
from joint_shank_decoder import ARMS,SLOTS,same_shank,weak_counts
from recovery_probe import atomic_json,digest,read


def pool_ceiling(decoded,targets,weights):
    ref=np.asarray(targets).reshape(2,23,-1).argmax(-1)
    ref=np.stack((ref%48,ref//48),-1);weight=np.asarray(weights)
    out=dict(weak_points=0,accessible_points_within4=0,weak_complete_shanks=0,
        accessible_complete_shanks_within4=0)
    for pool,(person,side,knee,ankle) in zip(decoded['options'],SLOTS):
        for offset,j in enumerate((knee,ankle)):
            if not weight[person,j]:continue
            out['weak_points']+=1
            out['accessible_points_within4']+=int(any(np.linalg.norm(np.asarray(c['xy'][offset])-ref[person,j])<=4 for c in pool))
        if weight[person,knee] and weight[person,ankle]:
            out['weak_complete_shanks']+=1
            out['accessible_complete_shanks_within4']+=int(any(np.max(np.linalg.norm(np.asarray(c['xy'])-ref[person,[knee,ankle]],axis=1))<=4 for c in pool))
    return out


def invariants(heatmaps,decoded):
    for slot,pool in enumerate(decoded['options']):
        for c in pool:
            for point,score,j in zip(c['xy'],c['scores'],c['joints']):
                x,y=point
                if heatmaps[SLOTS[slot][0],j,y,x]!=score:raise ValueError('Not an unchanged current predicted peak')
    for arm in ARMS:
        accepted=[]
        for slot,d in enumerate(decoded['arms'][arm]['decisions']):
            if d['identity_verified'] or d['measurement_eligible'] or d['risk_warning'] is not None or d['hip'] is not None:raise ValueError('False anatomical claim')
            if d['candidate'] is not None and d['candidate'] not in decoded['options'][slot]:raise ValueError('Not in own candidate pool')
            if d['xy'] is not None:
                if d['xy']!=d['candidate']['xy'] or d['margin']<.05-1e-9:raise ValueError('Changed point or unsupported margin')
                accepted.append(d['candidate'])
        if arm!='independent' and any(same_shank(a,b) for i,a in enumerate(accepted) for b in accepted[:i]):
            raise ValueError('Exclusivity violated')


def run(args):
    cp=verified(args.comparison);wc=verified(args.weak);verified(args.video);verified(args.prefix)
    if cp['completed']!=list(range(85)) or wc['completed']!=list(range(64)):raise ValueError('Incomplete experiments')
    ceilings=defaultdict(lambda:dict(weak_points=0,accessible_points_within4=0,weak_complete_shanks=0,accessible_complete_shanks_within4=0))
    original_distance=defaultdict(list);video_diagnostics=[];decoded_count=0
    for i in range(85):
        r=read(args.comparison/f'case_{i:03d}.json');s=r['source'];result=None
        if i<64:
            old=read(args.weak/f'case_{i:03d}.json')
            if old!=s:raise ValueError('Source weak metadata changed')
            entry_path=args.training_cache/f'entry_{i//2:03d}.pt'
            if digest(entry_path)!=s['source_entry_sha256']:raise ValueError('Weak source entry changed')
            entry=torch.load(entry_path,weights_only=True)
            with np.load(args.weak/f'raw_{i:03d}.npz',allow_pickle=False) as a:
                if not np.array_equal(a['targets'],entry['targets'].numpy()) or not np.array_equal(a['weights'],entry['weights'].numpy()):raise ValueError('Weak labels modified')
                heatmaps=a['heatmaps'];result=run_decoder(heatmaps,s['metadata'],s['activation_size'])
                counts={arm:weak_counts(result['arms'][arm],a['targets'],a['weights']) for arm in ARMS}
                if counts!=r['weak_counts']:raise ValueError('Weak assessment changed')
                group=('holdout_not_subject_independent' if s['split']!='weak_train' else 'hard_train' if s['hard'] else 'easy_train')+'_'+('synthetic' if s['synthetic_occlusion'] else 'clean')
                ceiling=pool_ceiling(result,a['targets'],a['weights'])
                for key,value in ceiling.items():ceilings[group][key]+=value
                pred=heatmaps.reshape(2,23,-1).argmax(-1);ref=a['targets'].reshape(2,23,-1).argmax(-1)
                xy=np.stack((pred%48,pred//48),-1);rx=np.stack((ref%48,ref//48),-1)
                distance=np.linalg.norm(xy-rx,axis=-1)
                original_distance[group]+=distance[:,11:17][a['weights'][:,11:17]>0].tolist()
        else:
            j=i-64;old=read(args.video/f'case_{j:03d}.json')
            if old!=s:raise ValueError('Source video metadata changed')
            from early_upper_video import image_path
            path=image_path(s,args.prefix)
            if digest(path)!=s['image_sha256']:raise ValueError('Frame changed')
            with Image.open(path) as image:w,h=image.size
            if s['proposal'] is not None:
                with np.load(args.video/f'raw_{j:03d}.npz',allow_pickle=False) as a:
                    heatmaps=a['heatmaps'][3];activation=read(args.weak/'case_000.json')['activation_size']
                    result=run_decoder(heatmaps,s['metadata'],activation,(w,h))
                video_diagnostics.append(dict(index=j,video_id=s['video_id'],frame=s['frame'],
                    candidate_slots=sum(bool(p) for p in result['options']),
                    people_with_any_candidate=len({SLOTS[k][0] for k,p in enumerate(result['options']) if p}),
                    retained_candidates=sum(len(p) for p in result['options']),
                    outside_image_candidates=sum(p.get('outside_image',0) for p in result['pool_counts']),
                    arms={arm:dict(accepted=result['arms'][arm]['accepted'],
                        null_slots=sum(d['reason']=='null' for d in result['arms'][arm]['decisions']),
                        ambiguous_slots=sum(d['reason']=='ambiguous' for d in result['arms'][arm]['decisions'])) for arm in ARMS}))
        if result!=r['decoded']:raise ValueError('Replay differs')
        if result:
            invariants(heatmaps,result);decoded_count+=1
        if r['identity_verified'] or r['measurement_eligible'] or r['accuracy'] is not None or r['risk_warning'] is not None:raise ValueError('False output claim')
    summary=aggregate(args.comparison)
    if summary!=read(args.comparison/'summary.json'):raise ValueError('Aggregation differs')
    trained=read(args.trained/'summary.json')
    baseline={}
    for key,distances in original_distance.items():
        prior_key=key.replace('hard_train','contact_train').replace('holdout_not_subject_independent','old_image_holdout_not_subject_independent').replace('_synthetic','_synthetic_occluded')
        distance=float(np.median(distances));baseline[key]=distance
        if not np.isclose(distance,trained['final'][prior_key]['lower_weak_peak_distance_heatmap_median'],atol=1e-5):raise ValueError('Original trained peak metrics changed')
    protected=read(args.root/'data/derived/two_athlete/early_upper_audit_v2/audit.json')['protected_files_sha256']
    for name,sha in protected.items():
        if digest(args.root/name)!=sha:raise ValueError('Protected model or review changed')
    for page in range(7):
        sheet=Image.new('RGB',(1080,1845),'white')
        for slot in range(3):
            with Image.open(args.comparison/f'compare_{page*3+slot:03d}.jpg') as tile:sheet.paste(tile.resize((1080,615)),(0,615*slot))
        sheet.save(args.output/f'sheet_{page}.jpg',quality=95)
    shutil.copyfile(Path(__file__),args.output/Path(__file__).name)
    report=dict(replayed_records=85,replayed_decoders=3*decoded_count,original_labels_exact=64,
        original_early_peak_metrics_reproduced=baseline,weak_candidate_ceilings=dict(ceilings),
        video_candidate_diagnostics=video_diagnostics,summary=summary,
        protected_files_sha256=protected,independent_accuracy=None,automatic_deployment=False,
        provenance=dict(comparison_sha256=digest(args.comparison/'progress.json'),weak_sha256=digest(args.weak/'progress.json'),
            audit_code_sha256=digest(Path(__file__))),
        evidence_files_sha256={p.name:digest(p) for p in args.output.iterdir() if p.suffix in ('.jpg','.py')})
    atomic_json(args.output/'audit.json',report)
    print('Audit passed: 85 records, unchanged weak labels, exact replay; no demonstrated two-athlete recovery')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('comparison','weak','video','prefix','training-cache','trained','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True);run(args)
