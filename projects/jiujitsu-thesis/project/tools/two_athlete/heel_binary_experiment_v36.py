"""Bounded CC-basis development pilot, not an override of the sealed v30 study."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

from heel_binary_core_v36 import PROTOCOL, ARMS, targets, folds, fit, metrics, features_for_arms, interval_metrics, aggregate_duration, window_schedule
from heel_hook_rgb_probe_v1 import save_array
from heel_semantic_v34 import validate
from heel_setup_geometry_probe_v1 import read, sha, write
from small_expert_review_install_v1 import copy_checked
from youtube_event_decode_v2 import decode

REVISION='9462582f9f0db871ff7dd440151fafda312b2a304153b1f4d58310b57fa3ab88'
IDS=('edu01','edu02')


def verify_inputs(root,output):
    base=root/'data/derived/two_athlete'; prepared=base/'heel_semantic_v34'
    packet=read(prepared/'packet/packet.json'); store=root/'data/annotations/heel_semantic_v34'
    access=read(store/'access.json'); head=store/'reviewer_1/head.json'
    path=head.parent/'revisions'/(REVISION+'.json')
    if access['qa'] is not False or access['packet_id']!=packet['packet_id'] or sha(path)!=REVISION or read(head)['revision']!=REVISION:
        raise ValueError('Unchanged submitted real review required')
    review=read(path)['review'];validate(review,packet,'1',False)
    if not review['submitted']: raise ValueError('Review not submitted')
    output.mkdir(parents=True,exist_ok=True)
    write(output/'protocol.json',PROTOCOL)
    protected={str(p):sha(p) for p in (head,path,prepared/'packet/packet.json',prepared/'sources.json')}
    return base,packet,review,protected


def prepare(root,output,model_folder):
    base,packet,review,protected=verify_inputs(root,output)
    intake=base/'youtube_event_diversity_v2/intake'; sources=read(base/'heel_semantic_v34/sources.json')
    frames=[]; units=[]; usage=[]
    for ident in IDS:
        source=next(s for s in sources if s['id']==ident); vid=source['source_url'].split('v=')[1]
        folder=intake/vid; cached=read(folder/'metadata.json'); receipt=read(folder/'receipt.json')
        if sha(folder/'source.mp4')!=source['source_sha256'] or sha(folder/'metadata.json')!=receipt['metadata_sha256']:
            raise ValueError('Retained original intake changed')
        audit=output/('metadata_'+vid+'.json')
        if not audit.exists():
            command=[str(root/'.venv/Scripts/python.exe'),'-B','-m','yt_dlp','--ignore-config','--no-playlist',
                '--skip-download','--no-progress','--socket-timeout','20','--retries','1',
                '--js-runtimes','node:D:/node.exe','--dump-single-json',source['source_url']]
            result=subprocess.run(command,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=120)
            if result.returncode: raise ValueError('Metadata-only audit failed: '+result.stderr[-500:])
            fresh=json.loads(result.stdout)
            write(audit,{k:fresh.get(k) for k in ('id','title','channel','channel_id','license','webpage_url')})
        fresh=read(audit)
        if fresh['id']!=vid or fresh['channel_id']!=cached['channel_id'] or fresh['channel']!=cached['channel'] or fresh['license']!=cached['license'] or 'creative commons' not in fresh['license'].lower():
            raise ValueError('Fresh publisher or CC license signal differs')
        for p in (folder/'source.mp4',folder/'metadata.json',folder/'receipt.json',audit): protected[str(p)]=sha(p)
        usage.append(dict(clip=ident,source_group=source['source_group'],source_sha256=source['source_sha256'],
            title=fresh['title'],author=fresh['channel'],url=source['source_url'],license_signal=fresh['license'],
            basis='publisher public CC Attribution signal rechecked for local attributed pilot',
            audit_date='2026-10-07',audit_actor='automated metadata audit, not rights-owner signature',
            copyright_chain_certified=False,original_republication=False,model_republication=False,
            transforms='native-frame extraction, full-scene resize/letterbox, frozen features, small local classifier',
            human_source_approval_fabricated=False,old_v30_approval_gate_modified=False,
            basis_document='https://support.google.com/youtube/answer/2797468'))
        timing_path=base/'youtube_event_diversity_v2/screen'/vid/'timestamps.json'
        timing=read(timing_path)
        if timing['sha256']!=source['source_sha256']: raise ValueError('Native timestamp source differs')
        protected[str(timing_path)]=sha(timing_path)
        c=next(c for c in packet['clips'] if c['id']==ident)
        windows=window_schedule(c['frame_times_s'],c['duration_s'])
        native_start=source['native_start_index']; wanted=sorted({native_start+i for w in windows for i in w['native_indices']})
        pixels=decode(folder/'source.mp4',wanted); tokens={}; image_folder=output/'frames'/ident;image_folder.mkdir(parents=True,exist_ok=True)
        for native in wanted:
            image_path=image_folder/(str(native)+'.png')
            if image_path.exists():
                with Image.open(image_path) as img:
                    if not np.array_equal(np.array(img.convert('RGB')),pixels[native]): raise ValueError('Frame replay differs')
            else: Image.fromarray(pixels[native]).save(image_path)
            tokens[native]=len(frames)
            frames.append(dict(clip=ident,native_index=native-native_start,source_frame_index=native,
                source_local_s=timing['frames'][native]['source_local_s'],image=str(image_path.resolve()),image_sha256=sha(image_path)))
        for w in windows:
            rows=[tokens[native_start+i] for i in w['native_indices']]
            units.append(dict(key=ident+'_'+w['key'],clip=ident,source_group=source['source_group'],
                source_sha256=source['source_sha256'],start_s=w['start_s'],end_s=w['end_s'],
                frame_rows=rows,center_frame_row=rows[8],
                reference_time_s=c['frame_times_s'][w['native_indices'][8]]))
    for p in (model_folder/'resnet18-f37072fd.pth',model_folder/'receipt.json'): protected[str(p.resolve())]=sha(p)
    if read(model_folder/'receipt.json')['sha256']!=sha(model_folder/'resnet18-f37072fd.pth'): raise ValueError('Frozen model differs')
    copy_checked(model_folder/'resnet18-f37072fd.pth',output/'model/resnet18-f37072fd.pth')
    copy_checked(model_folder/'receipt.json',output/'model/receipt.json')
    write(output/'usage_basis.json',dict(schema='heel-CC-basis-audit-v36',sources=usage,
        intended_use='local development experiment on publisher CC signals with attribution',
        legal_certification=False,independent_test=False,no_login=True,no_source_download=True))
    plan=dict(schema='heel-frame-data-v36',model_path='model/resnet18-f37072fd.pth',
        model_sha256=sha(output/'model/resnet18-f37072fd.pth'),protected=protected,frames=frames,
        windows=units,code_sha256=sha(Path(__file__)),core_sha256=sha(Path(__file__).with_name('heel_binary_core_v36.py')),revision=REVISION)
    y=targets(packet,review,units);group_folds=folds(units,y)
    write(output/'data_plan.json',plan);write(output/'units.json',units)
    write(output/'human_snapshot.json',dict(packet=packet,review=review));save_array(output/'targets.npy',y)
    write(output/'data_readiness.json',dict(known_centers=int((y>=0).sum()),target_centers=int((y==1).sum()),
        non_target_centers=int((y==0).sum()),folds=group_folds,selected_clips=list(IDS),
        excluded_clips=[c['id'] for c in packet['clips'] if c['id'] not in IDS],
        class_mapping_explicit=PROTOCOL['mapping'],independent_test=False,optimizer_steps=0))
    if any(sha(Path(p))!=h for p,h in protected.items()): raise ValueError('Input changed during preparation')
    print(dict(prepared=True,frames=len(frames),windows=len(units),groups=len(group_folds)),flush=True)


def run(output):
    if read(output/'protocol.json')!=PROTOCOL: raise ValueError('Fixed protocol differs')
    plan=read(output/'data_plan.json')
    if plan['code_sha256']!=sha(Path(__file__)): raise ValueError('Prepared runner changed')
    if plan['core_sha256']!=sha(Path(__file__).with_name('heel_binary_core_v36.py')): raise ValueError('Prepared core changed')
    if any(sha(Path(p))!=h for p,h in plan['protected'].items()): raise ValueError('Human/source inputs changed')
    feature_receipt=read(output/'feature_receipt.json')
    if sha(output/'frame_features.npy')!=feature_receipt['arrays']['frame_features.npy']: raise ValueError('Feature identity differs')
    units=read(output/'units.json');y=np.load(output/'targets.npy',allow_pickle=False)
    if units!=plan['windows']:raise ValueError('Prepared frame schedule differs')
    snapshot=read(output/'human_snapshot.json');packet,review=snapshot['packet'],snapshot['review']
    if not np.array_equal(y,targets(packet,review,units)): raise ValueError('Human target replay differs')
    input_identity={n:sha(output/n) for n in ('protocol.json','units.json','targets.npy','human_snapshot.json',
        'usage_basis.json','frame_features.npy','data_plan.json','feature_receipt.json')}
    schedule=folds(units,y);x=features_for_arms(np.load(output/'frame_features.npy',allow_pickle=False),units)
    summaries=[];updates=0
    for seed in PROTOCOL['seeds']:
        init_by_group={}
        for arm in ARMS:
            clips=[];zero=[];majority=[];all_y=[];all_p=[];zero_p=[];majority_p=[]
            for ordinal,fold in enumerate(schedule):
                train,held=fold['train'],fold['held'];job=output/'jobs'/str(seed)/arm/str(ordinal);job.mkdir(parents=True,exist_ok=True)
                record_path=job/'receipt.json'
                if record_path.exists():
                    record=read(record_path)
                    if record['input_identity']!=input_identity or record['train_indices']!=train or record['held_indices']!=held or record['seed']!=seed or record['arm']!=arm:
                        raise ValueError('Cached experiment inputs differ')
                    if any(sha(job/n)!=h for n,h in record['arrays'].items()): raise ValueError('Cached head differs')
                    p=np.load(job/'predictions.npy',allow_pickle=False);z=np.load(job/'initial_predictions.npy',allow_pickle=False)
                else:
                    fitted=fit(x[arm][train],y[train],x[arm][held],seed)
                    arrays={n:fitted[n[:-4]] for n in ('weight.npy','bias.npy','logits.npy','predictions.npy','initial_predictions.npy')}
                    for n,a in arrays.items():save_array(job/n,a)
                    record=dict(seed=seed,arm=arm,group=fold['group'],train_indices=train,held_indices=held,
                        input_identity=input_identity,
                        initial_sha256=fitted['initial_sha256'],initial_loss=fitted['initial_loss'],final_loss=fitted['final_loss'],
                        optimizer_steps=fitted['optimizer_steps'],parameters=fitted['parameters'],
                        arrays={n:sha(job/n) for n in arrays},human_revision=REVISION)
                    write(record_path,record);p=fitted['predictions'];z=fitted['initial_predictions'];updates+=fitted['optimizer_steps']
                if arm==ARMS[0]:init_by_group[fold['group']]=record['initial_sha256']
                elif init_by_group[fold['group']]!=record['initial_sha256']:raise ValueError('Paired initial weights differ')
                counts=np.bincount(y[train],minlength=2);m=np.full(len(held),int(counts.argmax()),np.int64)
                all_y.extend(y[held].tolist());all_p.extend(p.tolist());zero_p.extend(z.tolist());majority_p.extend(m.tolist())
                for vector,destination in ((p,clips),(z,zero),(m,majority)):
                    ids=sorted({units[i]['clip'] for i in held})
                    for ident in ids:
                        selected=[j for j,i in enumerate(held) if units[i]['clip']==ident]
                        c=next(c for c in packet['clips'] if c['id']==ident)
                        destination.append(interval_metrics(c,review,[units[held[j]] for j in selected],vector[selected]))
            summaries.append(dict(seed=seed,arm=arm,windows=metrics(all_y,all_p),aggregate=aggregate_duration(clips),clips=clips,
                zero_update_windows=metrics(all_y,zero_p),zero_update_aggregate=aggregate_duration(zero),
                train_majority_windows=metrics(all_y,majority_p),train_majority_aggregate=aggregate_duration(majority)))
    write(output/'comparison.json',dict(schema='heel-binary-results-v36',protocol=PROTOCOL,summaries=summaries,
        revision=REVISION,original_groups=2,selected_clips=list(IDS),independent_test=False,
        scope='two-source instructional development holdout; not new independent sources',
        optimizer_steps_total=sum(read(p)['optimizer_steps'] for p in (output/'jobs').rglob('receipt.json')),
        labels_changed=False,other_foot_contrast_evaluated=False,clinical_results=None))
    if any(sha(Path(p))!=h for p,h in plan['protected'].items()): raise ValueError('Original inputs changed after training')
    print(dict(complete=True,new_optimizer_steps=updates,jobs=12,independent_test=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--action',choices=('prepare','run'),required=True)
    p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'));p.add_argument('--output',type=Path,required=True)
    p.add_argument('--model-folder',type=Path);a=p.parse_args()
    if a.action=='prepare':
        if a.model_folder is None:p.error('--model-folder required')
        prepare(a.root,a.output,a.model_folder)
    else:run(a.output)
