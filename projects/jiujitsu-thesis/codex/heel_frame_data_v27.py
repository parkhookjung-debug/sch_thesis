"""Common frozen frame schedule and human-only targets for temporal comparisons."""
import argparse
from pathlib import Path
import urllib.request

import numpy as np

from heel_setup_geometry_probe_v1 import read,sha,write
from heel_interval_v26 import packet_id,validate

ROOT=Path('D:/Assign/JIUJITSU')
BASE=ROOT/'data/derived/two_athlete'
OLD=BASE/'heel_event_reference_v4'
PACKET=BASE/'heel_interval_task_v26/packet/packet.json'
ANSWERS=ROOT/'data/annotations/heel_interval_v26'
MODEL_URL='https://download.pytorch.org/models/resnet18-f37072fd.pth'
CLASS_NAMES=('entanglement','heel_control_visible','other_or_none')
SETTINGS=dict(schema='heel-frame-protocol-v27',encoder='torchvision ResNet18 IMAGENET1K_V1 frozen',
    input_size=224,aspect_preserving=True,center_crop=False,feature_dim=512,
    arms=['single_frame','temporal_mean','temporal_gru'],frame_positions=16,center_position=8,
    known_classes=list(CLASS_NAMES),unknown_target=-100,head_steps=100,seeds=[2701,2702,2703],
    learning_rate=.01,weight_decay=.01,gru_hidden_size=32,
    temporal_mean_order_sensitive=False,comparison_mode='stored_video_offline',
    same_encoder=True,clinical_warning=False,independent_test=False,
    primary_comparison='single_frame vs temporal_mean: identical classifier parameters; extra temporal context, not motion-order isolation',
    supplemental='GRU adds order-sensitive architecture and parameters; not a capacity-matched comparison')


def download_model(folder):
    folder.mkdir(parents=True,exist_ok=True);path=folder/'resnet18-f37072fd.pth';receipt=folder/'receipt.json'
    if receipt.exists():
        r=read(receipt)
        if r['url']!=MODEL_URL or sha(path)!=r['sha256']:raise ValueError('Frozen frame model changed')
        return path
    if path.exists():raise ValueError('Model without validated download receipt')
    with urllib.request.urlopen(MODEL_URL,timeout=90) as response:
        data=response.read(64*1024*1024+1)
    if len(data)>64*1024*1024:raise ValueError('Model exceeds bounded download')
    import hashlib
    digest=hashlib.sha256(data).hexdigest()
    if not digest.startswith('f37072fd'):raise ValueError('Published model filename hash prefix mismatch')
    path.write_bytes(data)
    write(receipt,dict(url=MODEL_URL,sha256=digest,bytes=len(data),published_prefix='f37072fd',
        full_digest_status='locally calculated; publisher filename provides prefix only',
        pretrained_on='ImageNet1K, not BJJ heel control',classifier_removed=True))
    return path


def prepare(output):
    output.mkdir(parents=True,exist_ok=True)
    packet=read(PACKET);raw=dict(packet);ident=raw.pop('packet_id')
    if packet_id(raw)!=ident:raise ValueError('Interval packet changed')
    windows=read(OLD/'inputs/windows.json');provenance=read(BASE/'heel_interval_task_v26/provenance.json')
    sources={c['id']:c for c in provenance['source_clips']};clips={c['id']:c for c in packet['clips']}
    if set(sources)!=set(clips):raise ValueError('Original group mapping differs')
    frames=[];tokens={};protected={str(PACKET):sha(PACKET),str(OLD/'inputs/windows.json'):sha(OLD/'inputs/windows.json'),
        str(BASE/'heel_interval_task_v26/provenance.json'):sha(BASE/'heel_interval_task_v26/provenance.json')}
    for key in sorted(clips):
        path=OLD/'inputs'/key/'rgb_index.json';protected[str(path)]=sha(path);index=read(path)
        for n,row in sorted(index.items(),key=lambda item:int(item[0])):
            image=(path.parent/row['file']).resolve()
            if not image.is_relative_to(path.parent.resolve()) or sha(image)!=row['sha256']:raise ValueError('Raw frame changed')
            tokens[(key,int(n))]=len(frames)
            frames.append(dict(clip=key,native_index=int(n),source_frame_index=row['source_frame_index'],
                source_local_s=row['source_local_s'],image=str(image),image_sha256=row['sha256']))
    rows=[]
    for w in windows:
        if w['clip'] not in clips or len(w['native_indices'])!=16:raise ValueError('Window schema differs')
        c=clips[w['clip']];source=sources[c['id']];indices=[tokens[(c['id'],n)] for n in w['native_indices']]
        center=(w['start_s']+w['end_s'])/2
        if not 0<=w['start_s']<center<w['end_s']<=c['duration_s']+.000001:raise ValueError('Window timing outside clip')
        rows.append(dict(key=w['key'],clip=c['id'],source_group=source['source_group'],source_sha256=source['source_sha256'],
            start_s=w['start_s'],end_s=w['end_s'],center_s=center,frame_rows=indices,
            center_frame_row=indices[8],available_at_s=w['end_s'],split='development_unassigned'))
    model=download_model(output/'model')
    plan=dict(schema='heel-frame-data-v27',settings=SETTINGS,frames=frames,windows=rows,
        interval_packet_id=ident,model_path='model/'+model.name,model_sha256=sha(model),
        protected=protected,groups=sorted({w['source_group'] for w in rows}),
        group_identity_certified=False,optimizer_approved=False,new_videos=0,
        label_inputs_to_encoder=False,training_steps=0,code_sha256=sha(Path(__file__)))
    write(output/'data_plan.json',plan)
    print(dict(frames=len(frames),windows=len(rows),groups=len(plan['groups']),labels_used_for_frame_selection=0))


def aligned_targets(plan,packet,review):
    validate(review,packet,review['reviewer_slot'],False)
    if review['qa_fixture'] or review['annotation_source']!='human_model_assisted':raise ValueError('Real human development review required')
    if plan['interval_packet_id']!=packet['packet_id']:raise ValueError('Annotation packet differs')
    target=np.full(len(plan['windows']),-100,np.int64)
    if not review['submitted']:return target
    for i,w in enumerate(plan['windows']):
        clip=review['clips'][w['clip']]
        if clip['scene']!='two_target_athletes':continue
        row=next(s for s in clip['segments'] if s['start_s']<=w['center_s']<s['end_s'])
        if row['reviewed'] and row['label'] in CLASS_NAMES:target[i]=CLASS_NAMES.index(row['label'])
    return target


def group_folds(rows,targets):
    folds=[]
    for group in sorted({r['source_group'] for r in rows}):
        train=[i for i,r in enumerate(rows) if r['source_group']!=group and targets[i]>=0]
        held=[i for i,r in enumerate(rows) if r['source_group']==group and targets[i]>=0]
        blockers=[]
        if not train:blockers.append('no_human_training_targets')
        if not held:blockers.append('no_human_held_group_targets')
        if len({int(targets[i]) for i in train})<2:blockers.append('fewer_than_two_training_classes')
        folds.append(dict(held_group=group,train=train,held=held,blockers=blockers,
            independent_test=False,role='original_source_group_development_comparison'))
    return folds


def readiness(output):
    plan=read(output/'data_plan.json');packet=read(PACKET);head=ANSWERS/'reviewer_1/head.json'
    before=sha(head);rev=read(head)['revision'];path=ANSWERS/'reviewer_1/revisions'/(rev+'.json')
    if sha(path)!=rev:raise ValueError('Human revision hash mismatch')
    review=read(path)['review'];targets=aligned_targets(plan,packet,review)
    if sha(head)!=before:raise ValueError('Human answers changed while snapshotting')
    output=output/'readiness'/rev;output.mkdir(parents=True,exist_ok=True)
    status=validate(review,packet,'1');blockers=[]
    if not review['submitted']:blockers.append('human_interval_review_not_submitted')
    if not np.any(targets>=0):blockers.append('no_confirmed_center_targets')
    blockers.append('source_usage_and_optimizer_approval_not_granted')
    result=dict(schema='heel-frame-readiness-v27',revision=rev,head_sha256=before,review_status=status,
        target_counts={name:int(np.sum(targets==i)) for i,name in enumerate(CLASS_NAMES)},
        ignored_centers=int(np.sum(targets<0)),folds=group_folds(plan['windows'],targets),
        blockers=blockers,optimizer_approved=False,real_optimizer_steps=0,
        independent_accuracy=None,clinical_results=None,annotation_modified=False)
    write(output/'snapshot.json',dict(packet=packet,review=review));write(output/'readiness.json',result)
    from heel_hook_rgb_probe_v1 import save_array
    save_array(output/'targets.npy',targets)
    print(dict(readiness=result['blockers'],human_targets=int(np.sum(targets>=0)),ignored_centers=result['ignored_centers']))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--action',choices=('prepare','readiness'),default='prepare')
    a=p.parse_args();prepare(a.output) if a.action=='prepare' else readiness(a.output)
