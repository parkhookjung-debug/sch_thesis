"""Pre-review amendment for colliding native centers, preserving frozen raw features."""
import argparse
from pathlib import Path

import numpy as np

from heel_binary_core_v36 import features_for_arms
from heel_new_review_v38 import drafts_from_model
from heel_semantic_v34 import blank,validate,packet_id
from heel_setup_geometry_probe_v1 import read,sha,write


def unique_centers(units,predictions):
    if len(units)!=len(predictions):raise ValueError('Matching center outputs required')
    selected={}; collisions=[]
    for i,u in enumerate(units):
        t=u['reference_time_s']
        if not np.isfinite(t):raise ValueError('Finite native center required')
        if t in selected:
            previous=selected[t]
            keep=max((previous,i),key=lambda j:(units[j]['end_s'],units[j]['start_s'],j))
            removed=i if keep==previous else previous
            collisions.append(dict(native_center_s=t,retained_key=units[keep]['key'],removed_key=units[removed]['key']))
            selected[t]=keep
        else:selected[t]=i
    indices=[selected[t] for t in sorted(selected)]
    return [units[i] for i in indices],np.asarray(predictions)[indices],collisions


def run(out):
    plan=read(out/'data_plan.json')
    if any(sha(Path(p))!=h for p,h in plan['protected'].items()):raise ValueError('Protected input changed')
    receipt=read(out/'feature_receipt.json')
    if sha(out/'frame_features.npy')!=receipt['arrays']['frame_features.npy']:raise ValueError('Frozen frame features differ')
    units=read(out/'units.json'); x=features_for_arms(np.load(out/'frame_features.npy',allow_pickle=False),units)['temporal_mean']
    head=Path(plan['proposal_head']);r=read(head/'receipt.json')
    for name in ('weight.npy','bias.npy'):
        if sha(head/name)!=r['arrays'][name]:raise ValueError('Frozen proposal head differs')
    logits=x@np.load(head/'weight.npy',allow_pickle=False).T+np.load(head/'bias.npy',allow_pickle=False)
    if not np.array_equal(logits,np.load(out/'draft_logits.npy',allow_pickle=False)):
        raise ValueError('Previous failed proposal outputs changed')
    predictions=np.load(out/'draft_predictions.npy',allow_pickle=False)
    if not np.array_equal(predictions,logits.argmax(1)):raise ValueError('Prediction replay differs')
    draft=read(out/'packet_draft.json');aliases=[]
    for c in draft['clips']:
        selected=[i for i,u in enumerate(units) if u['clip']==c['id']]
        clean,pred,collisions=unique_centers([units[i] for i in selected],predictions[selected])
        aliases.extend(dict(clip=c['id'],**r) for r in collisions)
        c['draft_segments']=drafts_from_model(clean,pred,c['duration_s'])
    amendment=dict(reason='grid and end-anchor can share a native center on 8.008s clips',
        rule='for exact duplicate native center retain greatest end_s, then greatest start_s',
        collisions=aliases,raw_units_unchanged=True,raw_features_unchanged=True,
        after_failed_preparation_before_human_review=True,optimizer_steps=0,
        code_sha256=sha(Path(__file__)))
    write(out/'center_amendment.json',amendment)
    packet=dict(draft,schema='heel-semantic-packet-v34',purpose='development_annotation_not_independent_evaluation',
        model_assisted=True,independent_test=False,optimizer_approved=False,source_domains_separate=True,
        proposal_model=dict(role='v38 frozen editable proposal only; v40 rejected constant-output models not used',
                            calibrated=False,optimizer_steps=0,clinical_warning=False),
        native_center_amendment=amendment)
    packet['packet_id']=packet_id(packet);status=validate(blank(packet,'1'),packet,'1',False)
    write(out/'packet/packet.json',packet)
    write(out/'preparation_receipt.json',dict(clips=len(packet['clips']),seconds=sum(c['duration_s'] for c in packet['clips']),
        draft_segments=status['pending_segments'],human_confirmed_segments=0,optimizer_steps=0,encoder_updates=0,
        packet_sha256=sha(out/'packet/packet.json'),feature_sha256=sha(out/'frame_features.npy'),
        source_sha256=sha(out/'sources.json'),center_collisions=len(aliases),
        independent_test=False,title_is_ground_truth=False))
    print(read(out/'preparation_receipt.json'),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.output)
