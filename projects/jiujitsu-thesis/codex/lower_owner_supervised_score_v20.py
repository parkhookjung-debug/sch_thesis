"""Oracle-point classification is separate from unchanged automatic-candidate scoring."""
import argparse
from copy import deepcopy
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.optimize import linear_sum_assignment
from heel_setup_geometry_probe_v1 import read,sha,write
from lower_owner_supervised_prepare_v20 import verify,PARTIAL
from lower_owner_evaluate_v16 import candidates,evaluate

POLICY=dict(primary_radius_px=10.,secondary_radius_px=20.,capacity_per_owner_kind=2,
    current_kind_preserved=True,current_coordinates_preserved=True,
    owner_decoder='minimum negative-log-score one-to-one assignment to two slots per owner per kind',
    decoder_is_not_calibrated_probability=True,unsupported_kind_group='retain baseline slots',
    conditional_baseline='nearest RTMO lower candidate at given human location, without human kind/owner',
    independent_test=False)
METHODS=('input_slot','local','upper_route')


def decode(points,logits):
    if len(points)!=len(logits):raise ValueError('Candidate score count')
    result=deepcopy(points)
    for p in result:p['input_slot']=p['slot'];p['identity_verified']=False;p['measurement_eligible']=False
    for kind in ('knee','ankle'):
        ids=[i for i,p in enumerate(points) if p['kind']==kind]
        if len(ids)>4:raise ValueError('Candidate capacity changed')
        if not ids:continue
        values=[logits[i] for i in ids]
        if any(x is None for x in values):
            for i in ids:result[i]['ownership_basis']='unsupported_kind_baseline'
            continue
        if not np.isfinite(values).all():raise ValueError('Finite owner logits required')
        v=np.asarray(values,float);cost=np.column_stack([np.logaddexp(0,v)]*2+[np.logaddexp(0,-v)]*2)
        rows,cols=linear_sum_assignment(cost)
        for row,col in zip(rows,cols):
            result[ids[row]]['slot']=int(col)//2;result[ids[row]]['ownership_basis']='source_held_out_supervised_head'
    return result


def score(phase):
    plan=verify(phase);folder=phase/'analysis';folder.mkdir(exist_ok=True)
    sealed=phase/'score_plan.json'
    write(sealed,dict(policy=POLICY,scorer_sha256=sha(Path(__file__)),training_completed_before_protocol=True,
        held_out_scores_not_consulted_for_decoder=True,original_development_results_seen=True))
    prediction=read(phase/'predictions/receipt.json')
    for n,h in prediction['files'].items():
        if sha(phase/'predictions'/n)!=h:raise ValueError('Prediction changed')
    rows=read(phase/'predictions/rows.json');prior={r['frame']['key']:r for r in read(PARTIAL/'analysis/frames.json')}
    oracle={m:Counter() for m in ('nearest_rtmo',*METHODS[1:])};by_source={};seed_stats={};frames=[];totals={m:Counter() for m in METHODS};classification=[]
    for r in plan['records']:
        key=r['key'];ref=r['reference'];mapping={int(k):v for k,v in r['fixed_input_owner_mapping'].items()}
        original=prior[key]['methods']['partial_rtmw']['predictions'];raw=candidates(r['people']);class_rows=[]
        for index,g in enumerate(ref['points']):
            near=min(raw,key=lambda p:np.linalg.norm(np.asarray(p['xy'])-g['xy'])) if raw else None
            inv={v:k for k,v in mapping.items()};owner=inv[g['owner']];kind=0 if g['kind']=='knee' else 1
            choices={'nearest_rtmo':dict(owner=near['slot'] if near else None,kind=0 if near and near['kind']=='knee' else 1 if near else None)}
            for arm in METHODS[1:]:
                row=next(x for x in rows if x['frame']==key and x['arm']==arm and x['role']=='gt' and x['index']==index)
                if row['owner_target']!=owner or row['kind_target']!=kind:raise ValueError('Classification label changed')
                choices[arm]=dict(owner=int(row['owner_logit']>0) if row['supported'] else None,
                                  kind=int(np.argmax(row['kind_logits'])) if row['supported'] else None)
                for v in row['seed_logits']:
                    stat=seed_stats.setdefault(arm,{}).setdefault(str(v['seed']),Counter())
                    stat.update(dict(points=1,owner_correct=int((v['owner_logit']>0)==bool(owner)),kind_correct=int(np.argmax(v['kind_logits'])==kind)))
            for m,choice in choices.items():
                counts=dict(points=1,owner_correct=int(choice['owner']==owner),kind_correct=int(choice['kind']==kind),
                            owner_kind_correct=int(choice['owner']==owner and choice['kind']==kind))
                oracle[m].update(counts);by_source.setdefault(r['source_group'],{}).setdefault(m,Counter()).update(counts)
            class_rows.append(dict(reference_index=index,point=g,conditional_at_human_location=True,choices=choices))
        methods={}
        for m in METHODS:
            logits=None
            if m=='input_slot':pred=original
            else:
                scored=sorted([x for x in rows if x['frame']==key and x['arm']==m and x['role']=='candidates'],key=lambda x:x['index'])
                if [x['point'] for x in scored]!=original:raise ValueError('Automatic candidate provenance mismatch')
                logits=[x['owner_logit'] for x in scored];pred=decode(original,logits)
            if [(p['xy'],p['kind'],p['raw_response']) for p in pred]!=[(p['xy'],p['kind'],p['raw_response']) for p in original]:raise ValueError('Candidate changed')
            geometry=evaluate(ref['points'],pred,None,10.,False);owned=evaluate(ref['points'],pred,mapping,10.,True);owned20=evaluate(ref['points'],pred,mapping,20.,True)
            if geometry!=prior[key]['methods']['partial_rtmw']['geometry']:raise ValueError('Spatial matches changed')
            totals[m].update(dict(reference_points=len(ref['points']),spatial_hits=geometry['hits'],owner_hits=owned['hits'],owner_hits_20px=owned20['hits'],
                candidates=len(pred),reassigned=sum(p['slot']!=p.get('input_slot',p['slot']) for p in pred)))
            methods[m]=dict(predictions=pred,owner=owned,owner20=owned20,geometry=geometry,owner_logits=logits)
        frames.append(dict(frame=r['frame'],image=r['image'],source_group=r['source_group'],reference=ref,fixed_input_owner_mapping=mapping,
            methods=methods,classification=class_rows))
    if totals['input_slot']['owner_hits']!=3 or totals['input_slot']['reference_points']!=10:raise ValueError('Frozen baseline changed')
    summary=dict(conditional_oracle_point_classification={m:dict(s) for m,s in oracle.items()},
        conditional_by_source={g:{m:dict(s) for m,s in mm.items()} for g,mm in by_source.items()},
        conditional_fixed_seed_results={m:{k:dict(v) for k,v in ss.items()} for m,ss in seed_stats.items()},
        automatic_candidate_owner_evaluation={m:dict(s) for m,s in totals.items()},
        original_primary_gt=10,head_inference_frames=4,head_inference_candidates=32,
        other_frames_not_reclassified=8,position_baseline_all_frames_hits=19,position_baseline_all_frames_gt=26,
        conditional_query_is_human_location_not_detection=True,independent_test=False,
        final_paper_accuracy_established=False,original_labels_changed=False,trained_backbone=False,
        nonjoint_classifier_trained=False,clinical_alerts=0,model_promoted=False,
        actual_supervised_optimizer_updates=prediction['supervised_optimizer_updates'],actual_feature_paired_forwards=4,
        precision=None,false_positive_rate=None)
    write(folder/'frames.json',frames);write(folder/'summary.json',summary)
    write(folder/'receipt.json',dict(files={n:sha(folder/n) for n in ('frames.json','summary.json')},score_plan_sha256=sha(sealed)))
    print(dict(conditional=summary['conditional_oracle_point_classification'],automatic=summary['automatic_candidate_owner_evaluation'],seeds=summary['conditional_fixed_seed_results']))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',type=Path,required=True);score(p.parse_args().phase)
