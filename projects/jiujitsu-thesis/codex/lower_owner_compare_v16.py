"""Seal a human revision and compare existing frozen outputs on identical frames."""
import argparse
from pathlib import Path
from collections import Counter
from heel_setup_geometry_probe_v1 import read,sha,write
from small_expert_review_install_v1 import copy_checked
from lower_owner_reference_v15 import validate,packet_id
from lower_owner_evaluate_v16 import SETTINGS,METHODS,reference,owner_map,candidates,conditional,gated,evaluate

ROOT=Path('D:/Assign/JIUJITSU');BASE=ROOT/'data/derived/two_athlete'
CODE=('lower_owner_evaluate_v16.py','lower_owner_compare_v16.py')


def prepare(phase):
    if (phase/'plan.json').exists():return
    phase.mkdir(parents=True,exist_ok=True);private=phase/'private';private.mkdir(exist_ok=True)
    packet_path=BASE/'lower_owner_packet_v15/packet.json';packet=read(packet_path)
    source=ROOT/'data/annotations/lower_owner_v15/reviewer_1';head=read(source/'head.json')
    revision=source/'revisions'/(head['revision']+'.json')
    if sha(revision)!=head['revision']:raise ValueError('Human revision hash mismatch')
    review=read(revision)['review'];status=validate(review,packet,'1')
    if not status['submitted']:raise ValueError('Human review not submitted')
    copy_checked(revision,private/'reviewer1_revision.json');copy_checked(packet_path,private/'packet.json')
    protected={str(revision):sha(revision),str(packet_path):sha(packet_path)}
    records=[]
    for f in packet['frames']:
        image=BASE/'lower_owner_packet_v15/frames'/(f['key']+'.png')
        if sha(image)!=f['image_sha256']:raise ValueError('Reference image changed')
        protected[str(image)]=sha(image)
        pair=BASE/'heel_event_fallback_v12/inference/cache'/(f['source_task_key']+'.json');data=read(pair)
        if data['task']['image_sha256']!=f['image_sha256'] or data['task']['source_frame_index']!=f['source_frame_index']:
            raise ValueError('Prediction/native reference frame mismatch')
        paths={'pair':str(pair)};protected[str(pair)]=sha(pair)
        for arch in ('prenet','coam'):
            p=BASE/'heel_event_condition_v13/inference/cache'/arch/(f['source_task_key']+'_own_torso.json')
            if p.exists():paths[arch]=str(p);protected[str(p)]=sha(p)
        records.append(dict(frame=f,image=str(image),sources=paths))
    diagnostic=BASE/'heel_event_heatmap_v14/analysis/samples.json';protected[str(diagnostic)]=sha(diagnostic)
    write(phase/'plan.json',dict(frames=records,protected=protected,review_revision=head['revision'],
        reviewer_slot='1',settings=SETTINGS,methods=list(METHODS),diagnostic_path=str(diagnostic),
        code_sha256={n:sha(Path(__file__).parent/n) for n in CODE},
        settings_sealed_before_comparison=True,labels_seen_before_protocol=True,
        reference_status='single_review_development_not_adjudicated',new_model_forwards=0,new_training_steps=0,
        independent_test=False,expert_status='self_reported_not_independently_verified'))


def compare(phase):
    prepare(phase);plan=read(phase/'plan.json')
    for p,h in plan['protected'].items():
        if sha(Path(p))!=h:raise ValueError('Frozen source changed')
    for n,h in plan['code_sha256'].items():
        if sha(Path(__file__).parent/n)!=h:raise ValueError('Sealed comparison code changed')
    review=read(phase/'private/reviewer1_revision.json')['review'];packet=read(phase/'private/packet.json')
    validate(review,packet,'1')
    diagnostic={(r['architecture'],r['task']['key']):r['lower'] for r in read(Path(plan['diagnostic_path']))}
    rows=[];totals={m:Counter() for m in METHODS};sensitivity={str(limit):{m:Counter() for m in METHODS} for limit in (40.,60.,80.)}
    for entry in plan['frames']:
        f=entry['frame'];ref=reference(review['frames'][f['key']]);pair=read(Path(entry['sources']['pair']))
        people=pair['selected_people'];methods={'rtmo_selected':candidates(people),'rtmw_selected':candidates(pair['wholebody'] or [])}
        for arch in ('prenet','coam'):
            if arch in entry['sources']:
                cache=read(Path(entry['sources'][arch]))
                if cache['task']!=pair['task']:raise ValueError('Conditioned frame mismatch')
                raw=conditional(cache['prediction']);modes=diagnostic.get((arch,f['source_task_key']))
                if modes is None:raise ValueError('Missing exact-frame mode diagnostic')
                # Every gate keeps the frozen official coordinate, not the region representative.
                for p in raw:
                    d=next(d for d in modes if d['slot']==p['slot'] and d['joint']==p['joint'])
                    if d['official_argmax_image_xy']!=p['xy']:raise ValueError('Original coordinate differs from gated source')
                methods[arch+'_raw']=raw;methods[arch+'_mode_gate']=gated(raw,modes)
            else:methods[arch+'_raw']=[];methods[arch+'_mode_gate']=[]
        mappings={str(limit):owner_map(people,ref['anchors'],limit) for limit in (40.,60.,80.)}
        mapping=mappings['60.0']['mapping'];result={}
        for m,pred in methods.items():
            geometry=evaluate(ref['points'],pred,None,10.,False)
            owner=evaluate(ref['points'],pred,mapping,10.,True) if ref['owner_reference_eligible'] else None
            owner20=evaluate(ref['points'],pred,mapping,20.,True) if ref['owner_reference_eligible'] else None
            totals[m].update(dict(reference_points=geometry['reference_points'],geometry_hits_10px=geometry['hits'],
                owner_reference_points=len(ref['points']) if owner is not None else 0,
                owner_hits_10px=owner['hits'] if owner is not None else 0,owner_hits_20px=owner20['hits'] if owner20 is not None else 0,
                owner_unmapped_reference_points=len(ref['points']) if owner is not None and mapping is None else 0,
                predicted_lower_candidates=len(pred),owner_eligible_frames=int(ref['owner_reference_eligible']),
                no_pair_frames=int(not people)))
            for limit in (40.,60.,80.):
                if ref['owner_reference_eligible']:
                    r=evaluate(ref['points'],pred,mappings[str(limit)]['mapping'],10.,True)
                    sensitivity[str(limit)][m].update(dict(reference_points=len(ref['points']),hits=r['hits'],
                        unmapped_reference_points=len(ref['points']) if mappings[str(limit)]['mapping'] is None else 0))
            result[m]=dict(predictions=pred,geometry=geometry,owner=owner,owner_at20=owner20)
        rows.append(dict(frame=f,reference=ref,pair_scope=pair['scope'],owner_association=mappings,methods=result))
    summary=dict(methods={m:dict(v) for m,v in totals.items()},owner_anchor_sensitivity={limit:{m:dict(v) for m,v in mm.items()} for limit,mm in sensitivity.items()},
        frames=len(rows),visible_lower_points=sum(len(r['reference']['points']) for r in rows),
        owner_reference_frames=sum(r['reference']['owner_reference_eligible'] for r in rows),
        owner_reference_points=sum(len(r['reference']['points']) for r in rows if r['reference']['owner_reference_eligible']),
        unevaluable_owner_reference_points=sum(len(r['reference']['points']) for r in rows if not r['reference']['owner_reference_eligible']),
        settings=SETTINGS,review_revision=plan['review_revision'],reviewers=1,independent_test=False,
        new_model_forwards=0,new_training_steps=0,primary_model_promoted=False,clinical_warning=None,
        precision=None,false_positive_rate=None,classification_training_completed=False,
        interpretation='side-free kind/position and input-slot-owner provisional evaluation, not final accuracy')
    folder=phase/'analysis';folder.mkdir(exist_ok=True)
    write(folder/'frames.json',rows);write(folder/'summary.json',summary)
    write(folder/'receipt.json',dict(files={n:sha(folder/n) for n in ('frames.json','summary.json')},plan_sha256=sha(phase/'plan.json')))
    print(dict(visible_lower_points=summary['visible_lower_points'],owner_reference_points=summary['owner_reference_points'],
        owner_reference_frames=summary['owner_reference_frames'],methods=summary['methods']))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',type=Path,required=True);compare(p.parse_args().phase)
