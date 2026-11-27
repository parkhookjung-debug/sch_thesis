"""Resumable weak-only scorer ablation on immutable pose and feature caches."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import shutil
import sys
import time

import cv2
import numpy as np
from PIL import Image,ImageDraw
import torch

from recovery_probe import atomic_json,digest,read
from joint_shank_decoder import weak_counts,to_image,same_shank
from shank_quality import (SETTINGS,QUALITY_NAMES,TORSO_NAMES,ARMS,candidate_pools,
    features_for,weak_labels,probability,choose_threshold,decode_scores)

CODE=('shank_quality.py','shank_quality_experiment.py','joint_shank_decoder.py','recovery_probe.py')
SOURCE_FOLDERS=('joint_shank_weak_heatmaps_v1','early_upper_prefix_v1',
    'early_upper_video_compare_v1','early_upper_video_prefix_v1','joint_shank_compare_v1')


def checked(folder):
    cp=read(folder/'progress.json')
    if cp['status']!='complete':raise ValueError('Incomplete source: '+str(folder))
    for name,sha in cp['files'].items():
        if Path(name).name!=name or digest(folder/name)!=sha:raise ValueError('Changed source: '+name)
    return cp


def start(folder,contract):
    path=folder/'progress.json'
    if path.exists():
        cp=read(path)
        if cp['contract']!=contract or cp['completed']!=list(range(len(cp['completed']))):raise ValueError('Changed contract or cursor')
        for name,sha in cp['files'].items():
            if Path(name).name!=name or digest(folder/name)!=sha:raise ValueError('Changed checkpoint artifact')
        return cp
    if any(p.name!='.running.lock' for p in folder.iterdir()):raise ValueError('Fresh output required')
    cp=dict(contract=contract,completed=[],files={},status='in_progress')
    for name in CODE:
        shutil.copyfile(Path(__file__).with_name(name),folder/name);cp['files'][name]=digest(folder/name)
    atomic_json(path,cp);return cp


def commit(folder,cp,names):
    for name in names:cp['files'][name]=digest(folder/name)
    atomic_json(folder/'progress.json',cp)


def protected(root):
    saved=read(root/'data/derived/two_athlete/joint_shank_audit_v1/audit.json')['protected_files_sha256']
    for name,sha in saved.items():
        if digest(root/name)!=sha:raise ValueError('Protected model/review changed: '+name)
    return saved


def frame_path(source,prefix):
    if source.get('local_image'):
        path=(prefix/source['local_image']).resolve()
        if not path.is_relative_to(prefix.resolve()):raise ValueError('Unsafe local frame path')
        return path
    return Path(source['image'])


def packet_for(root,index):
    base=root/'data/derived/two_athlete';source_files={};image_size=None
    if index<64:
        kind='weak';folder=base/'joint_shank_weak_heatmaps_v1'
        case=folder/f'case_{index:03d}.json';source=read(case)
        entrypath=base/'early_upper_prefix_v1'/f'entry_{index//2:03d}.pt'
        rawpath=folder/f'raw_{index:03d}.npz';entry=torch.load(entrypath,weights_only=True)
        if digest(entrypath)!=source['source_entry_sha256']:raise ValueError('Weak source entry changed')
        with np.load(rawpath,allow_pickle=False) as raw:
            heatmaps=raw['heatmaps'].copy();target=raw['targets'].copy();weight=raw['weights'].copy()
        if not np.array_equal(target,entry['targets'].numpy()) or not np.array_equal(weight,entry['weights'].numpy()):
            raise ValueError('Original weak targets changed')
        feature=entry['occluded_features' if source['synthetic_occlusion'] else 'features'].numpy()
        activation=source['activation_size'];eligible=True
    else:
        kind='video';i=index-64;folder=base/'early_upper_video_compare_v1'
        case=folder/f'case_{i:03d}.json';source=read(case)
        prefix=base/'early_upper_video_prefix_v1';entrypath=prefix/f'entry_{i:03d}.pt'
        entry=torch.load(entrypath,weights_only=True);eligible=source['proposal'] is not None
        path=frame_path(source,prefix)
        if digest(path)!=source['image_sha256']:raise ValueError('Changed video pixels')
        with Image.open(path) as im:image_size=list(im.size)
        source_files[str(path)]=digest(path)
        activation=read(base/'joint_shank_weak_heatmaps_v1/case_000.json')['activation_size']
        rawpath=folder/f'raw_{i:03d}.npz'
        if eligible:
            if not entry['eligible']:raise ValueError('Eligibility mismatch')
            with np.load(rawpath,allow_pickle=False) as raw:heatmaps=raw['heatmaps'][3].copy()
            feature=entry['features'].numpy()
        else:
            if entry['eligible']:raise ValueError('Eligibility mismatch')
    for path in (case,entrypath):source_files[str(path)]=digest(path)
    pools=[[],[],[],[]];rows=np.empty((0,len(QUALITY_NAMES)+len(TORSO_NAMES)));refs=[];labels=[]
    if eligible:
        source_files[str(rawpath)]=digest(rawpath)
        pools=candidate_pools(heatmaps,source['metadata'],activation,image_size)
        rows,refs=features_for(pools,heatmaps,feature,entry['prompts'].numpy())
        labels=weak_labels(pools,target,weight).tolist() if kind=='weak' else [-1]*len(rows)
    return dict(index=index,kind=kind,source=source,source_files_sha256=source_files,
        eligible=eligible,pools=pools,rows=rows.tolist(),refs=refs,weak_labels=labels,
        activation_size=activation,image_size=image_size,independent_ground_truth=False,
        identity_verified=False,measurement_eligible=False,risk_warning=None)


def prepare(args):
    base=args.root/'data/derived/two_athlete';sources={}
    for name in SOURCE_FOLDERS:
        checked(base/name);sources[name]=digest(base/name/'progress.json')
    contract=dict(settings=SETTINGS,sources=sources,protected=protected(args.root),
        code={n:digest(Path(__file__).with_name(n)) for n in CODE})
    cp=start(args.output,contract)
    if cp['status']=='complete':print('Packets verified; no pose or features inferred');return
    for i in range(len(cp['completed']),min(85,len(cp['completed'])+args.max_tasks)):
        r=packet_for(args.root,i);name=f'case_{i:03d}.json';atomic_json(args.output/name,r)
        cp['completed'].append(i);commit(args.output,cp,[name])
        if (i+1)%8==0 or i==84:print(f'Packets {i+1}/85',flush=True)
    if len(cp['completed'])==85:
        cp['status']='complete';atomic_json(args.output/'progress.json',cp)


def training_rows(packet):
    rows=[];labels=[];groups=[];keys=[]
    for i in range(64):
        r=read(packet/f'case_{i:03d}.json')
        if r['source']['split']!='weak_train':continue
        for j,label in enumerate(r['weak_labels']):
            if label<0:continue
            rows.append(r['rows'][j]);labels.append(label);groups.append(r['source']['image_id']);keys.append([i,j])
    return np.asarray(rows,float),np.asarray(labels,int),np.asarray(groups),keys


def fit_one(x,y,groups,n):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.exceptions import ConvergenceWarning
    import warnings
    if len(np.unique(y))!=2:raise ValueError('Both weak classes needed')
    counts={g:int((groups==g).sum()) for g in set(groups)}
    w=np.array([1/counts[g] for g in groups],float);w*=len(w)/w.sum()
    scaler=StandardScaler().fit(x[:,:n],sample_weight=w)
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning)
        clf=LogisticRegression(C=SETTINGS['logistic_C'],max_iter=SETTINGS['max_iter'],
            random_state=SETTINGS['seed'],solver='lbfgs').fit(scaler.transform(x[:,:n]),y,sample_weight=w)
    model=dict(n_features=n,mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),
        coef=clf.coef_[0].tolist(),intercept=float(clf.intercept_[0]),iterations=int(clf.n_iter_[0]),
        feature_names=list((QUALITY_NAMES+TORSO_NAMES)[:n]),safe_json_only=True,
        independently_calibrated=False,identity_verified=False)
    expected=clf.predict_proba(scaler.transform(x[:,:n]))[:,1]
    if not np.allclose(expected,probability(model,x),atol=1e-12,rtol=0):raise ValueError('Export differs from sklearn')
    model['export_max_error']=float(np.max(np.abs(expected-probability(model,x))))
    return model


def fit(args):
    checked(args.packet)
    sys.path.insert(0,str(args.runtime.resolve()))
    import sklearn,scipy
    from sklearn.model_selection import LeaveOneGroupOut
    if sklearn.__version__!='1.5.2':raise ValueError('Pinned sklearn 1.5.2 required')
    x,y,groups,keys=training_rows(args.packet);unique=sorted(set(groups));folds=list(LeaveOneGroupOut().split(x,y,groups))
    if len(unique)!=14 or len(folds)!=14:raise ValueError('Expected unchanged 14 training images')
    plan=[(arm,fold) for arm in ('quality_score','torso_score') for fold in range(15)]
    contract=dict(packet_sha256=digest(args.packet/'progress.json'),settings=SETTINGS,
        sklearn=sklearn.__version__,scipy=scipy.__version__,numpy=np.__version__,
        code={n:digest(Path(__file__).with_name(n)) for n in CODE},training_image_ids=unique,
        weak_rows=len(y),weak_positive=int(y.sum()),pose_training_images_shared=True)
    cp=start(args.output,contract)
    if cp['status']=='complete':print('30 scorer fits verified; no additional fitting');return
    for task in range(len(cp['completed']),min(30,len(cp['completed'])+args.max_tasks)):
        arm,fold=plan[task];n=len(QUALITY_NAMES) if arm=='quality_score' else len(QUALITY_NAMES)+len(TORSO_NAMES)
        train,test=folds[fold] if fold<14 else (np.arange(len(y)),np.array([],int))
        train_ids=sorted(set(groups[train]));test_ids=sorted(set(groups[test]))
        if set(train_ids)&set(test_ids):raise ValueError('Scorer fold leakage')
        before=time.perf_counter();model=fit_one(x[train],y[train],groups[train],n)
        record=dict(task=task,arm=arm,fold=fold,train_image_ids=train_ids,test_image_ids=test_ids,
            train_rows=len(train),test_rows=len(test),model=model,
            oof_keys=[keys[i] for i in test],oof_labels=y[test].tolist(),
            oof_scores=probability(model,x[test]).tolist(),fit_ms=(time.perf_counter()-before)*1000)
        name=f'fit_{task:02d}.json';atomic_json(args.output/name,record)
        cp['completed'].append(task);commit(args.output,cp,[name]);print(f'Scorer fit {task+1}/30',flush=True)
    if len(cp['completed'])==30:
        package={};thresholds={}
        for offset,arm in ((0,'quality_score'),(15,'torso_score')):
            yy=[];ss=[];seen=[]
            for i in range(offset,offset+14):
                r=read(args.output/f'fit_{i:02d}.json');yy+=r['oof_labels'];ss+=r['oof_scores'];seen+=r['oof_keys']
            if sorted(seen)!=sorted(keys):raise ValueError('OOF coverage wrong')
            chosen=choose_threshold(yy,ss);thresholds[arm]=chosen
            model=read(args.output/f'fit_{offset+14:02d}.json')['model'];model['threshold']=chosen['threshold'];package[arm]=model
            chosen['weak_oof_brier']=float(np.mean((np.asarray(ss)-yy)**2))
        atomic_json(args.output/'models.json',package);atomic_json(args.output/'thresholds.json',thresholds)
        cp['status']='complete';commit(args.output,cp,['models.json','thresholds.json'])


def evaluate(root,packet,models):
    rows=np.asarray(packet['rows'],float).reshape(-1,len(QUALITY_NAMES)+len(TORSO_NAMES))
    result=decode_scores(packet['pools'],rows,packet['refs'],models) if packet['eligible'] else None
    counts=None
    if packet['kind']=='weak':
        path=root/'data/derived/two_athlete/joint_shank_weak_heatmaps_v1'/f"raw_{packet['index']:03d}.npz"
        with np.load(path,allow_pickle=False) as raw:
            counts={arm:weak_counts(result[arm],raw['targets'],raw['weights']) for arm in ARMS}
    return dict(index=packet['index'],decoded=result,weak_counts=counts,
        identity_verified=False,measurement_eligible=False,risk_warning=None,independent_accuracy=None)


def picture(root,packet,result):
    source=packet['source'];prefix=root/'data/derived/two_athlete/early_upper_video_prefix_v1'
    image=cv2.imdecode(np.fromfile(str(frame_path(source,prefix)),np.uint8),cv2.IMREAD_COLOR)
    sheet=Image.new('RGB',(1440,820),'white');draw=ImageDraw.Draw(sheet)
    draw.text((8,6),f"{source['video_id']} f{source['frame']} | weak-trained current predictions, NOT verified ID/anatomy",fill='black')
    old=read(root/'data/derived/two_athlete/joint_shank_compare_v1'/f"case_{packet['index']:03d}.json")
    arms={'old_ownership':old['decoded']['arms']['ownership'] if old['decoded'] else None}
    arms.update({a:result[a] if result else None for a in ARMS})
    for col,(arm,value) in enumerate(arms.items()):
        for person in (0,1):
            canvas=image.copy();chosen=[] if value is None else [d for d in value['decisions'] if d['person']==person and d['xy'] is not None]
            for d in chosen:
                xy=np.asarray(to_image(d['xy'],source['metadata'],packet['activation_size']));pts=[tuple(np.rint(p).astype(int)) for p in xy]
                color=((0,220,240),(255,70,170))[person];cv2.line(canvas,*pts,color,3)
                for p in pts:cv2.circle(canvas,p,4,color,-1)
            tile=Image.fromarray(cv2.cvtColor(canvas,cv2.COLOR_BGR2RGB));tile.thumbnail((350,340))
            sheet.paste(tile,(360*col+(360-tile.width)//2,58+person*370+(340-tile.height)//2))
            draw.text((360*col+8,32+person*370),f'{arm} / {"AB"[person]} / {len(chosen)}',fill='black')
    draw.text((8,795),'No hip filling / no hidden-joint certification / no safety warning',fill='black')
    return sheet


def aggregate(packet,comparison):
    weak=defaultdict(lambda:dict(weak_points=0,emitted_weak_points=0,within4_including_withheld_as_miss=0))
    video={arm:dict(accepted_shanks=0,frames_with_two_conditional_people=0,duplicate_pairs=0) for arm in ARMS}
    for i in range(85):
        p=read(packet/f'case_{i:03d}.json');r=read(comparison/f'case_{i:03d}.json')
        if r['decoded'] is None:continue
        for arm in ARMS:
            if i<64:
                s=p['source'];group=('holdout_same_athletes' if s['split']!='weak_train' else 'hard_train' if s['hard'] else 'easy_train')+'_'+('synthetic' if s['synthetic_occlusion'] else 'clean')
                for k in weak[group+'/'+arm]:weak[group+'/'+arm][k]+=r['weak_counts'][arm][k]
            else:
                d=r['decoded'][arm];accepted=[x for x in d['decisions'] if x['xy'] is not None]
                tally=video[arm];tally['accepted_shanks']+=d['accepted']
                tally['frames_with_two_conditional_people']+=int({x['person'] for x in accepted}=={0,1})
                tally['duplicate_pairs']+=sum(same_shank(a['candidate'],b['candidate']) for j,a in enumerate(accepted) for b in accepted[:j])
    return dict(weak=dict(weak),video=video,independent_accuracy=None,risk_validation=None,
        new_pose_forwards=0,new_pose_training_updates=0,new_small_scorer_fits=30,new_videos=0,
        video_frames=21,weak_views=64,automatic_deployment=False,
        scope='Fixed pose-training weak images and 2 same-athlete holdout images; YouTube evaluation only')


def compare(args):
    checked(args.packet);checked(args.fitted);models=read(args.fitted/'models.json')
    cp=start(args.output,dict(packet_sha256=digest(args.packet/'progress.json'),
        fit_sha256=digest(args.fitted/'progress.json'),code={n:digest(Path(__file__).with_name(n)) for n in CODE}))
    if cp['status']=='complete':print('Comparison verified; no decoding or fitting');return
    for i in range(len(cp['completed']),min(85,len(cp['completed'])+args.max_tasks)):
        packet=read(args.packet/f'case_{i:03d}.json');result=evaluate(args.root,packet,models)
        name=f'case_{i:03d}.json';atomic_json(args.output/name,result);names=[name]
        if i>=64:
            name=f'compare_{i-64:03d}.jpg';picture(args.root,packet,result['decoded']).save(args.output/name,quality=95);names.append(name)
        cp['completed'].append(i);commit(args.output,cp,names)
        if (i+1)%8==0 or i==84:print(f'Comparison {i+1}/85',flush=True)
    if len(cp['completed'])==85:
        for page in range(7):
            sheet=Image.new('RGB',(1080,1845),'white')
            for slot in range(3):
                with Image.open(args.output/f'compare_{page*3+slot:03d}.jpg') as tile:sheet.paste(tile.resize((1080,615)),(0,615*slot))
            sheet.save(args.output/f'sheet_{page}.jpg',quality=95)
        atomic_json(args.output/'summary.json',aggregate(args.packet,args.output));cp['status']='complete'
        commit(args.output,cp,['summary.json']+[f'sheet_{p}.jpg' for p in range(7)])


def audit(args):
    for folder in (args.packet,args.fitted,args.comparison):checked(folder)
    models=read(args.fitted/'models.json');x,y,g,keys=training_rows(args.packet)
    if sorted(set(g))!=read(args.fitted/'progress.json')['contract']['training_image_ids']:raise ValueError('Train split changed')
    for i in range(30):
        r=read(args.fitted/f'fit_{i:02d}.json');test=r['test_image_ids'];train=r['train_image_ids']
        if set(train)&set(test) or set(train)|set(test)!=set(g):raise ValueError('Fold split wrong')
        expected=[key for key,group in zip(keys,g) if group in test]
        if expected!=r['oof_keys']:raise ValueError('OOF keys changed')
        lookup={tuple(k):j for j,k in enumerate(keys)};ix=[lookup[tuple(k)] for k in expected]
        if y[ix].tolist()!=r['oof_labels'] or probability(r['model'],x[ix]).tolist()!=r['oof_scores']:raise ValueError('OOF replay differs')
    for offset,arm in ((0,'quality_score'),(15,'torso_score')):
        yy=[];ss=[]
        for i in range(offset,offset+14):
            r=read(args.fitted/f'fit_{i:02d}.json');yy+=r['oof_labels'];ss+=r['oof_scores']
        threshold=choose_threshold(yy,ss)
        if threshold['threshold']!=models[arm]['threshold']:raise ValueError('Threshold changed')
        final=read(args.fitted/f'fit_{offset+14:02d}.json')['model'];final['threshold']=threshold['threshold']
        if final!=models[arm]:raise ValueError('Final model changed')
    for i in range(85):
        packet=read(args.packet/f'case_{i:03d}.json')
        if packet!=packet_for(args.root,i):raise ValueError('Feature/label/source replay differs')
        result=evaluate(args.root,packet,models)
        if result!=read(args.comparison/f'case_{i:03d}.json'):raise ValueError('Decoder replay differs')
        if result['decoded']:
            for arm in ARMS:
                selected=[d for d in result['decoded'][arm]['decisions'] if d['xy'] is not None]
                if any(same_shank(a['candidate'],b['candidate']) for j,a in enumerate(selected) for b in selected[:j]):raise ValueError('Duplicate shank')
                for d in result['decoded'][arm]['decisions']:
                    if d['identity_verified'] or d['measurement_eligible'] or d['hip'] is not None or d['risk_warning'] is not None:raise ValueError('False measurement claim')
        if (i+1)%16==0:print(f'Audit replay {i+1}/85',flush=True)
    summary=aggregate(args.packet,args.comparison)
    if summary!=read(args.comparison/'summary.json'):raise ValueError('Summary replay differs')
    report=dict(replayed_packets=85,original_weak_targets_exact=64,replayed_folds=30,
        protected_files_sha256=protected(args.root),summary=summary,independent_accuracy=None,
        fresh_fits_during_audit=0,fresh_pose_forwards=0,
        input_sha256={str(p/'progress.json'):digest(p/'progress.json') for p in (args.packet,args.fitted,args.comparison)},
        audit_code_sha256=digest(Path(__file__)))
    atomic_json(args.output/'audit.json',report);print('Audit passed: fixed sources, weak labels, folds, exports, decisions, protected reviews')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=('packet','fit','compare','audit'))
    parser.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'));parser.add_argument('--output',type=Path,required=True)
    for n in ('packet','fitted','comparison','runtime'):parser.add_argument('--'+n,type=Path)
    parser.add_argument('--max-tasks',type=int,default=8);args=parser.parse_args()
    needed=dict(packet=(),fit=('packet','runtime'),compare=('packet','fitted'),audit=('packet','fitted','comparison'))[args.stage]
    if not 1<=args.max_tasks<=85 or any(getattr(args,n) is None for n in needed):parser.error('Missing or invalid stage inputs')
    torch.set_num_threads(4);args.output.mkdir(parents=True,exist_ok=True)
    lock=args.output/'.running.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    try:
        os.write(fd,str(os.getpid()).encode('ascii'));os.close(fd)
        dict(packet=prepare,fit=fit,compare=compare,audit=audit)[args.stage](args)
    finally:lock.unlink()
