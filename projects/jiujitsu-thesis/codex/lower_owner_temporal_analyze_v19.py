"""Same reference/candidate budget for all pixel-track ownership ablations."""
import argparse
from pathlib import Path
from collections import Counter
from heel_setup_geometry_probe_v1 import read,sha,write
from lower_owner_temporal_prepare_v19 import verify,image,SOURCE,REFERENCE
from lower_owner_temporal_v19 import proposals,apply_proposal,METHODS


def analyze(phase):
    plan=verify(phase);receipt=read(phase/'inference_receipt.json')
    if receipt['plan_sha256']!=sha(phase/'plan.json'):raise ValueError('Receipt plan mismatch')
    # Only scoring imports SciPy; neither query preparation nor GPU inference reads GT.
    from lower_owner_evaluate_v16 import evaluate
    previous={r['frame']['key']:r for r in read(SOURCE/'analysis/frames.json')}
    reference={r['frame']['key']:r for r in read(REFERENCE/'analysis/frames.json')}
    stats={m:Counter() for m in METHODS};rows=[];transition={m:[] for m in METHODS};coverage=[]
    for t in plan['tasks']:
        key=t['frame']['key'];r=read(phase/'tracks'/(key+'.json'))
        recorded=next(x for x in receipt['records'] if x['key']==key)
        if sha(phase/'tracks'/(key+'.json'))!=recorded['sha256']:raise ValueError('Track cache changed')
        pair=read(Path(t['pair_path']));points=previous[key]['methods']['partial_rtmw']['predictions']
        proposals_by_arm={}
        if t['status']=='eligible_prefix':
            bgr=image(Path(t['image']))
            for method in ('lk_motion','lk_rgb','cotracker_rgb'):
                track=r['lk'] if method.startswith('lk') else r['cotracker']
                proposals_by_arm[method]=proposals(pair['selected_people'],points,t['queries'],track,bgr,method!='lk_motion')
        predictions={}
        for m in METHODS:
            if m=='input_slot' or not pair['selected_people']:pred=points
            else:
                base='cotracker_rgb' if m=='cotracker_selective' else m
                slots=proposals_by_arm.get(base,dict(slots=[None]*len(points)))['slots']
                pred=apply_proposal(points,slots,m=='cotracker_selective')
            predictions[m]=pred
        ref=reference[key]['reference'];mapping=reference[key]['owner_association']['60.0']['mapping']
        mapping={int(k):v for k,v in mapping.items()} if mapping is not None else None
        results={}
        for m,pred in predictions.items():
            if [(p['joint'],p['kind'],p['xy'],p['raw_response']) for p in pred]!=[(p['joint'],p['kind'],p['xy'],p['raw_response']) for p in points]:
                raise ValueError('Current lower candidates changed')
            geometry=evaluate(ref['points'],pred,None,10.,False)
            owned=evaluate(ref['points'],pred,mapping,10.,True) if ref['owner_reference_eligible'] else None
            owned20=evaluate(ref['points'],pred,mapping,20.,True) if ref['owner_reference_eligible'] else None
            old=previous[key]['methods']['partial_rtmw']
            if geometry!=old['geometry']:raise ValueError('Geometry changed')
            if m=='input_slot' and owned!=old['owner']:raise ValueError('Baseline ownership changed')
            stats[m].update(dict(reference_points=len(ref['points']),geometry_hits_10px=geometry['hits'],
                owner_reference_points=len(ref['points']) if owned is not None else 0,
                owner_hits_10px=owned['hits'] if owned else 0,owner_hits_20px=owned20['hits'] if owned20 else 0,
                candidates=len(pred),reassigned=sum(isinstance(p['slot'],int) and p['slot']!=p.get('input_slot',p['slot']) for p in pred),
                withheld=sum(p['slot'] is None for p in pred)))
            results[m]=dict(predictions=pred,geometry=geometry,owner=owned,owner20=owned20)
        for m in METHODS:
            if ref['owner_reference_eligible']:
                before={x['reference'] for x in results['input_slot']['owner']['matches']}
                after={x['reference'] for x in results[m]['owner']['matches']}
                transition[m].append(dict(frame=key,gained=sorted(after-before),lost=sorted(before-after)))
        coverage.append(dict(frame=key,status=t['status'],lower_queries=sum(q['kind']!='upper' for q in t['queries']),
            lk_surviving_lower=sum(q['kind']!='upper' and v for q,v in zip(t['queries'],r['lk']['valid'])) if r['lk'] else 0,
            cotracker_surviving_lower=sum(q['kind']!='upper' and v for q,v in zip(t['queries'],r['cotracker']['valid'])) if r['cotracker'] else 0,
            usable_queries={m:p['usable_lower_queries'] for m,p in proposals_by_arm.items()},
            supported_current_points={m:sum(s is not None for s in p['slots']) for m,p in proposals_by_arm.items()}))
        rows.append(dict(frame=t['frame'],image=t['image'],reference=ref,fixed_input_owner_mapping=mapping,
            status=t['status'],past_pair_keys=t['past_pair_keys'],proposals=proposals_by_arm,methods=results))
    summary=dict(methods={m:dict(s) for m,s in stats.items()},coverage=coverage,owner_transitions=transition,
        seed_source=plan.get('seed_source','rtmo_rtmw_lower_agreement'),review_revision=read(SOURCE/'analysis/summary.json')['source_review_revision'],
        original_model_calls=receipt['actual_original_model_calls'],original_lk_calls=receipt['actual_original_lk_calls'],
        new_training_steps=0,current_pose_coordinates_changed=0,auxiliary_owner_assignments=0,
        future_frames=0,independent_test=False,precision=None,false_positive_rate=None,production_alerts=0,model_promoted=False)
    folder=phase/'analysis';folder.mkdir(exist_ok=True);write(folder/'frames.json',rows);write(folder/'summary.json',summary)
    write(folder/'receipt.json',dict(files={n:sha(folder/n) for n in ('frames.json','summary.json')},code_sha256=sha(Path(__file__))))
    print(dict(seed_source=summary['seed_source'],methods=summary['methods'],coverage=coverage))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',type=Path,required=True);analyze(p.parse_args().phase)
