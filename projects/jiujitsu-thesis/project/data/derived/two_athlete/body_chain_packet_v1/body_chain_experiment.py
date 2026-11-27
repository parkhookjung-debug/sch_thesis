"""Bounded weak body-chain ablation; old pose caches and review answers stay fixed."""
import argparse
from collections import defaultdict
import copy
import os
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np
from PIL import Image,ImageDraw
import torch

from recovery_probe import atomic_json,digest,read
from joint_shank_decoder import weak_counts,to_image,same_shank
from shank_quality import probability,choose_threshold
from shank_quality_experiment import (checked,commit,protected,frame_path,
    packet_for as original_packet,training_rows,fit_one)
from body_chain import (SETTINGS,FEATURE_NAMES,NODE_NAMES,ARMS,
    extend,weak_chain_labels,ceiling,decode,chain_counts,conflict)

CODE=('body_chain.py','body_chain_experiment.py','shank_quality.py',
    'shank_quality_experiment.py','joint_shank_decoder.py','recovery_probe.py')


def start(folder,contract):
    path=folder/'progress.json'
    if path.exists():
        cp=read(path)
        if cp['contract']!=contract or cp['completed']!=list(range(len(cp['completed']))):raise ValueError('Changed contract/cursor')
        for name,sha in cp['files'].items():
            if Path(name).name!=name or digest(folder/name)!=sha:raise ValueError('Changed output')
        return cp
    if any(p.name!='.running.lock' for p in folder.iterdir()):raise ValueError('Use fresh output')
    cp=dict(contract=contract,completed=[],status='in_progress',files={})
    for name in CODE:
        shutil.copyfile(Path(__file__).with_name(name),folder/name);cp['files'][name]=digest(folder/name)
    atomic_json(path,cp);return cp


def packet_for(root,index):
    base=root/'data/derived/two_athlete';old=original_packet(root,index)
    reference=base/'shank_quality_packet_v1'/f'case_{index:03d}.json'
    if old!=read(reference):raise ValueError('Previous packet replay changed')
    pools=[[],[],[],[]];rows=np.empty((0,len(FEATURE_NAMES)));refs=[];labels=[];upper_bound=None
    if old['eligible']:
        weak=index<64;i=index if weak else index-64
        entrypath=base/('early_upper_prefix_v1' if weak else 'early_upper_video_prefix_v1')/f'entry_{index//2 if weak else i:03d}.pt'
        entry=torch.load(entrypath,weights_only=True)
        rawpath=base/('joint_shank_weak_heatmaps_v1' if weak else 'early_upper_video_compare_v1')/f'raw_{i:03d}.npz'
        with np.load(rawpath,allow_pickle=False) as raw:
            h=raw['heatmaps'] if weak else raw['heatmaps'][3]
            feature=entry['occluded_features' if weak and old['source']['synthetic_occlusion'] else 'features'].numpy()
            pools,rows,refs=extend(old['pools'],old['rows'],h,feature,entry['prompts'].numpy(),
                old['source']['metadata'],old['activation_size'],old['image_size'])
            if weak:
                labels=weak_chain_labels(pools,raw['targets'],raw['weights']).tolist()
                upper_bound=ceiling(pools,raw['targets'],raw['weights'])
            else:labels=[-1]*len(rows)
    r=copy.deepcopy(old);r.update(pools=pools,rows=rows.tolist(),refs=refs,weak_labels=labels,
        weak_candidate_ceiling=upper_bound,base_packet_sha256=digest(reference),
        source='unchanged_current_joint_heatmaps_and_frozen_features')
    # Source metadata is retained separately; preserve old training split without model output hints.
    r['source']=old['source'];return r


def prepare(args):
    base=args.root/'data/derived/two_athlete'
    sources={n:digest(base/n/'progress.json') for n in ('shank_quality_packet_v1','shank_quality_fit_v1','shank_quality_compare_v1')}
    for n in sources:checked(base/n)
    cp=start(args.output,dict(settings=SETTINGS,sources=sources,protected=protected(args.root),code={n:digest(Path(__file__).with_name(n)) for n in CODE}))
    if cp['status']=='complete':print('Body packets verified; no new feature/model computation');return
    for i in range(len(cp['completed']),min(85,len(cp['completed'])+args.max_tasks)):
        name=f'case_{i:03d}.json';atomic_json(args.output/name,packet_for(args.root,i));cp['completed'].append(i);commit(args.output,cp,[name])
        if (i+1)%8==0 or i==84:print(f'Body packets {i+1}/85',flush=True)
    if len(cp['completed'])==85:cp['status']='complete';atomic_json(args.output/'progress.json',cp)


def fit(args):
    checked(args.packet);sys.path.insert(0,str(args.runtime.resolve()))
    import sklearn,scipy
    from sklearn.model_selection import LeaveOneGroupOut
    from shank_quality import SETTINGS as TRAIN_SETTINGS
    if sklearn.__version__!='1.5.2':raise ValueError('Pinned sklearn 1.5.2 required')
    x,y,g,keys=training_rows(args.packet);groups=sorted(set(g));folds=list(LeaveOneGroupOut().split(x,y,g))
    if len(groups)!=14:raise ValueError('Changed training images')
    cp=start(args.output,dict(packet_sha256=digest(args.packet/'progress.json'),settings=SETTINGS,
        training_settings=TRAIN_SETTINGS,sklearn=sklearn.__version__,scipy=scipy.__version__,numpy=np.__version__,
        image_ids=groups,weak_rows=len(y),weak_positives=int(y.sum()),pose_training_images_shared=True,
        code={n:digest(Path(__file__).with_name(n)) for n in CODE}))
    if cp['status']=='complete':print('Body scorer fits verified; additional fitting 0');return
    for task in range(len(cp['completed']),min(30,len(cp['completed'])+args.max_tasks)):
        arm=('hip_nodes','chain_edges')[task//15];fold=task%15
        train,test=folds[fold] if fold<14 else (np.arange(len(y)),np.array([],int))
        n=len(NODE_NAMES) if arm=='hip_nodes' else len(FEATURE_NAMES)
        model=fit_one(x[train],y[train],g[train],n);model['feature_names']=list(FEATURE_NAMES[:n])
        record=dict(arm=arm,fold=fold,train_ids=sorted(set(g[train])),test_ids=sorted(set(g[test])),
            model=model,oof_keys=[keys[i] for i in test],oof_labels=y[test].tolist(),oof_scores=probability(model,x[test]).tolist())
        name=f'fit_{task:02d}.json';atomic_json(args.output/name,record);cp['completed'].append(task);commit(args.output,cp,[name]);print(f'Body fit {task+1}/30',flush=True)
    if len(cp['completed'])==30:
        models={};tables={}
        for offset,arm in ((0,'hip_nodes'),(15,'chain_edges')):
            yy=[];ss=[];seen=[]
            for i in range(offset,offset+14):
                r=read(args.output/f'fit_{i:02d}.json');yy+=r['oof_labels'];ss+=r['oof_scores'];seen+=r['oof_keys']
            if sorted(seen)!=sorted(keys):raise ValueError('Scorer OOF coverage changed')
            table=choose_threshold(yy,ss);table['weak_oof_brier']=float(np.mean((np.asarray(ss)-yy)**2));tables[arm]=table
            model=read(args.output/f'fit_{offset+14:02d}.json')['model'];model['threshold']=table['threshold'];models[arm]=model
        atomic_json(args.output/'models.json',models);atomic_json(args.output/'thresholds.json',tables)
        cp['status']='complete';commit(args.output,cp,['models.json','thresholds.json'])


def evaluate(root,packet,models):
    base=root/'data/derived/two_athlete';i=packet['index']
    old=read(base/'shank_quality_compare_v1'/f'case_{i:03d}.json')
    result=None;counts=None;full_counts=None
    if packet['eligible']:
        result=decode(packet['pools'],packet['rows'],packet['refs'],models)
        result['old_torso']=copy.deepcopy(old['decoded']['torso_score']);result['old_torso']['arm']='old_torso'
    if i<64:
        with np.load(base/'joint_shank_weak_heatmaps_v1'/f'raw_{i:03d}.npz',allow_pickle=False) as raw:
            counts={a:weak_counts(result[a],raw['targets'],raw['weights']) for a in ARMS}
            full_counts={a:chain_counts(result[a],raw['targets'],raw['weights']) for a in ARMS if a!='old_torso'}
    return dict(index=i,decoded=result,weak_counts=counts,weak_full_chain_counts=full_counts,
        identity_verified=False,measurement_eligible=False,risk_warning=None,independent_accuracy=None)


def picture(root,packet,result):
    source=packet['source'];base=root/'data/derived/two_athlete'
    path=frame_path(source,base/'early_upper_video_prefix_v1');image=cv2.imdecode(np.fromfile(str(path),np.uint8),cv2.IMREAD_COLOR)
    sheet=Image.new('RGB',(1440,820),'white');draw=ImageDraw.Draw(sheet)
    draw.text((8,6),f"{source['video_id']} f{source['frame']} | current hypotheses / NOT verified body connections or athlete ID",fill='black')
    for col,arm in enumerate(ARMS):
        for p in (0,1):
            canvas=image.copy();chosen=[] if result is None else [d for d in result[arm]['decisions'] if d['person']==p and d['xy'] is not None]
            for d in chosen:
                c=d['candidate'];xy=np.asarray(to_image(d['xy'],source['metadata'],packet['activation_size']));points=[tuple(np.rint(v).astype(int)) for v in xy]
                color=((0,220,240),(255,70,170))[p];cv2.line(canvas,*points,color,3)
                for point in points:cv2.circle(canvas,point,4,color,-1)
                if d.get('proposed_hip') is not None:
                    extra=to_image([c['upper_reference'],d['proposed_hip']],source['metadata'],packet['activation_size']);upper,hip=[tuple(np.rint(v).astype(int)) for v in extra]
                    cv2.line(canvas,hip,points[0],(200,200,200),1);cv2.circle(canvas,hip,4,(200,200,200),1)
                    cv2.line(canvas,upper,hip,(200,200,200),1);cv2.drawMarker(canvas,upper,(60,220,60),cv2.MARKER_CROSS,8,1)
            tile=Image.fromarray(cv2.cvtColor(canvas,cv2.COLOR_BGR2RGB));tile.thumbnail((350,340))
            sheet.paste(tile,(360*col+(360-tile.width)//2,58+p*370+(340-tile.height)//2))
            draw.text((360*col+8,32+p*370),f'{arm} / {"AB"[p]} / {len(chosen)} shanks',fill='black')
    draw.text((8,795),'Gray = proposed hip links; green = upper-map reference (not anatomical joint); no angles/warnings',fill='black')
    return sheet


def aggregate(packet,comparison):
    weak=defaultdict(lambda:dict(weak_points=0,emitted_weak_points=0,within4_including_withheld_as_miss=0))
    chains=defaultdict(lambda:dict(known_weak_full_chains=0,emitted_proposed_full_chains=0,within4_full_chain_miss_inclusive=0))
    ceilings=defaultdict(lambda:dict(known_weak_full_chains=0,accessible_weak_full_chains=0))
    video={a:dict(shanks=0,both_conditional_people_frames=0,proposed_hips=0,duplicate_coordinate_pairs=0) for a in ARMS}
    for i in range(85):
        p=read(packet/f'case_{i:03d}.json');r=read(comparison/f'case_{i:03d}.json')
        if i<64:
            s=p['source'];group=('holdout_same_athletes' if s['split']!='weak_train' else 'hard_train' if s['hard'] else 'easy_train')+'_'+('synthetic' if s['synthetic_occlusion'] else 'clean')
            for k,v in p['weak_candidate_ceiling'].items():ceilings[group][k]+=v
            for a in ARMS:
                for k in weak[group+'/'+a]:weak[group+'/'+a][k]+=r['weak_counts'][a][k]
                if a!='old_torso':
                    for k in chains[group+'/'+a]:chains[group+'/'+a][k]+=r['weak_full_chain_counts'][a][k]
        elif r['decoded']:
            for a in ARMS:
                selected=[d for d in r['decoded'][a]['decisions'] if d['xy'] is not None];t=video[a]
                t['shanks']+=len(selected);t['both_conditional_people_frames']+=int({d['person'] for d in selected}=={0,1})
                t['proposed_hips']+=sum(d.get('proposed_hip') is not None for d in selected)
                t['duplicate_coordinate_pairs']+=sum(same_shank(x['candidate'],y['candidate']) for j,x in enumerate(selected) for y in selected[:j])
    return dict(weak=dict(weak),chains=dict(chains),candidate_ceilings=dict(ceilings),video=video,
        new_pose_forwards=0,new_pose_updates=0,new_small_scorer_fits=30,new_videos=0,
        independent_accuracy=None,risk_validation=None,automatic_deployment=False,
        scope='Weak image groups shared with fixed pose training; old 2-image same-athlete holdout; 21 development video frames')


def compare(args):
    checked(args.packet);checked(args.fitted);models=read(args.fitted/'models.json')
    cp=start(args.output,dict(packet_sha256=digest(args.packet/'progress.json'),fit_sha256=digest(args.fitted/'progress.json'),code={n:digest(Path(__file__).with_name(n)) for n in CODE}))
    if cp['status']=='complete':print('Body comparison verified; extra decoding/fitting 0');return
    for i in range(len(cp['completed']),min(85,len(cp['completed'])+args.max_tasks)):
        packet=read(args.packet/f'case_{i:03d}.json');r=evaluate(args.root,packet,models);name=f'case_{i:03d}.json';atomic_json(args.output/name,r);names=[name]
        if i>=64:
            name=f'compare_{i-64:03d}.jpg';picture(args.root,packet,r['decoded']).save(args.output/name,quality=95);names.append(name)
        cp['completed'].append(i);commit(args.output,cp,names)
        if (i+1)%8==0 or i==84:print(f'Body comparison {i+1}/85',flush=True)
    if len(cp['completed'])==85:
        names=['summary.json'];atomic_json(args.output/'summary.json',aggregate(args.packet,args.output))
        for page in range(7):
            sheet=Image.new('RGB',(1080,1845),'white')
            for slot in range(3):
                with Image.open(args.output/f'compare_{page*3+slot:03d}.jpg') as tile:sheet.paste(tile.resize((1080,615)),(0,615*slot))
            name=f'sheet_{page}.jpg';sheet.save(args.output/name,quality=95);names.append(name)
        cp['status']='complete';commit(args.output,cp,names)


def audit(args):
    for folder in (args.packet,args.fitted,args.comparison):checked(folder)
    models=read(args.fitted/'models.json');x,y,g,keys=training_rows(args.packet);lookup={tuple(k):j for j,k in enumerate(keys)}
    for offset,arm in ((0,'hip_nodes'),(15,'chain_edges')):
        yy=[];ss=[];seen=[]
        for i in range(offset,offset+14):
            r=read(args.fitted/f'fit_{i:02d}.json');train=set(r['train_ids']);test=set(r['test_ids'])
            if train&test or train|test!=set(g):raise ValueError('Scorer fold leakage')
            expected=[key for key,group in zip(keys,g) if group in test]
            ix=[lookup[tuple(k)] for k in expected]
            if expected!=r['oof_keys'] or y[ix].tolist()!=r['oof_labels'] or probability(r['model'],x[ix]).tolist()!=r['oof_scores']:raise ValueError('OOF replay differs')
            yy+=r['oof_labels'];ss+=r['oof_scores'];seen+=expected
        if sorted(seen)!=sorted(keys):raise ValueError('OOF rows missing')
        table=choose_threshold(yy,ss);table['weak_oof_brier']=float(np.mean((np.asarray(ss)-yy)**2))
        if table!=read(args.fitted/'thresholds.json')[arm]:raise ValueError('Threshold selection differs')
        final=read(args.fitted/f'fit_{offset+14:02d}.json')
        if set(final['train_ids'])!=set(g) or final['test_ids']:raise ValueError('Final fit split changed')
        final['model']['threshold']=table['threshold']
        if final['model']!=models[arm]:raise ValueError('Model export changed')
    for i in range(85):
        p=read(args.packet/f'case_{i:03d}.json')
        if p!=packet_for(args.root,i):raise ValueError('Source/feature/weak label differs')
        r=evaluate(args.root,p,models)
        if r!=read(args.comparison/f'case_{i:03d}.json'):raise ValueError('Decoder differs')
        if r['decoded']:
            for a in ARMS:
                selected=[]
                for d in r['decoded'][a]['decisions']:
                    if d['identity_verified'] or d['measurement_eligible'] or d['risk_warning'] is not None or d['hip'] is not None:raise ValueError('False measurement claim')
                    if d['xy'] is not None:
                        if d['xy']!=d['candidate']['xy']:raise ValueError('Moved knee/ankle')
                        selected.append(d['candidate'])
                        if a!='old_torso' and d.get('proposed_hip') is not None and d['candidate']['hip_ambiguous']:raise ValueError('Ambiguous hip promoted')
                if any(same_shank(x,y) for j,x in enumerate(selected) for y in selected[:j]):raise ValueError('Coordinate duplication')
                if a=='chain_graph' and any(conflict(x,y) for j,x in enumerate(selected) for y in selected[:j]):raise ValueError('Thigh conflict')
        if (i+1)%16==0:print(f'Body audit {i+1}/85',flush=True)
    summary=aggregate(args.packet,args.comparison)
    if summary!=read(args.comparison/'summary.json'):raise ValueError('Aggregate replay differs')
    report=dict(replayed_packets=85,unchanged_weak_targets=64,replayed_folds=30,
        protected_files_sha256=protected(args.root),summary=summary,independent_accuracy=None,
        new_fits_during_audit=0,new_pose_forwards=0,
        input_sha256={str(p/'progress.json'):digest(p/'progress.json') for p in (args.packet,args.fitted,args.comparison)},audit_code_sha256=digest(Path(__file__)))
    atomic_json(args.output/'audit.json',report);print('Body audit passed: source, weak labels, features, splits, exports, graph, protected files')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('packet','fit','compare','audit'));p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'));p.add_argument('--output',type=Path,required=True)
    for n in ('packet','fitted','comparison','runtime'):p.add_argument('--'+n,type=Path)
    p.add_argument('--max-tasks',type=int,default=8);args=p.parse_args()
    required=dict(packet=(),fit=('packet','runtime'),compare=('packet','fitted'),audit=('packet','fitted','comparison'))[args.stage]
    if not 1<=args.max_tasks<=85 or any(getattr(args,n) is None for n in required):p.error('Missing or invalid stage inputs')
    torch.set_num_threads(4);args.output.mkdir(parents=True,exist_ok=True);lock=args.output/'.running.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    try:
        os.write(fd,str(os.getpid()).encode('ascii'));os.close(fd)
        dict(packet=prepare,fit=fit,compare=compare,audit=audit)[args.stage](args)
    finally:lock.unlink()
