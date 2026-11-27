"""Same single-review denominators; auxiliary location does not supply an owner."""
import argparse
from pathlib import Path
from collections import Counter
from heel_setup_geometry_probe_v1 import read,sha,write
from lower_owner_evaluate_v16 import evaluate
from lower_owner_partial_v17 import choose,lower,merge
from lower_owner_partial_infer_v17 import SOURCE

METHODS=('baseline_rtmw','partial_native','partial_rtmw')


def analyze(phase):
    plan=read(phase/'plan.json');receipt=read(phase/'inference_receipt.json')
    if receipt['plan_sha256']!=sha(phase/'plan.json'):raise ValueError('Inference plan changed')
    old=read(SOURCE/'analysis/frames.json');old_summary=read(SOURCE/'analysis/summary.json')
    source_rows={r['frame']['key']:r for r in old};rows=[];stats={m:Counter() for m in METHODS}
    paired_exact=0;classification_status=Counter();additional_hits={m:[] for m in METHODS};recovery=[]
    for task in plan['tasks']:
        key=task['frame']['key'];source=source_rows[key]
        pair=read(Path(task['pair_path']));native=read(Path(task['native_path']))
        if choose(pair,native)!=task['selection']:raise ValueError('Selection replay changed')
        primary=source['methods']['rtmw_selected']['predictions'];single_native=single_rtmw=[]
        if task['selection']['person'] is not None:
            path=phase/'inference'/(key+'.json');r=read(path)
            recorded=next(e for e in receipt['records'] if e['key']==key)
            if sha(path)!=recorded['sha256'] or r['frame']!=task['frame']:raise ValueError('Single inference changed')
            single_native=lower(task['selection']['person'],key);single_rtmw=lower(r['wholebody'],key)
            classification_status['unassigned_single_candidate']+=1
        else:classification_status[task['selection']['status']]+=1
        predictions={'baseline_rtmw':primary,
            'partial_native':merge(primary,single_native,task['previous_scope']),
            'partial_rtmw':merge(primary,single_rtmw,task['previous_scope'])}
        mapping=source['owner_association']['60.0']['mapping']
        mapping={int(k):v for k,v in mapping.items()} if mapping is not None else None
        ref=source['reference'];results={}
        for method,pred in predictions.items():
            geometry=evaluate(ref['points'],pred,None,10.,False)
            geometry20=evaluate(ref['points'],pred,None,20.,False)
            owner=evaluate(ref['points'],pred,mapping,10.,True) if ref['owner_reference_eligible'] else None
            stats[method].update(dict(reference_points=geometry['reference_points'],geometry_hits_10px=geometry['hits'],
                geometry_hits_20px=geometry20['hits'],owner_reference_points=len(ref['points']) if owner is not None else 0,
                owner_hits_10px=owner['hits'] if owner is not None else 0,predicted_lower_candidates=len(pred),
                pose_output_frames=int(bool(pred)),auxiliary_points=len(pred) if not primary else 0))
            results[method]=dict(predictions=pred,geometry=geometry,geometry20=geometry20,owner=owner)
            if primary and (pred!=primary or geometry!=source['methods']['rtmw_selected']['geometry'] or owner!=source['methods']['rtmw_selected']['owner']):
                raise ValueError('Existing paired output/metric changed')
        if primary:paired_exact+=1
        for method in METHODS:
            base_hits={m['reference'] for m in results['baseline_rtmw']['geometry']['matches']}
            new_hits={m['reference'] for m in results[method]['geometry']['matches']}
            if not base_hits<=new_hits:raise ValueError('Previously hit reference lost')
            additional_hits[method].extend(dict(frame=key,reference_index=i,source_kind=ref['points'][i]['kind']) for i in sorted(new_hits-base_hits))
        if task['selection']['person'] is not None:
            recovery.append(dict(key=key,source_task_key=task['task']['key'],raw_people=task['raw_count'],
                retained_people=task['retained_count'],visible_references=len(ref['points']),
                native_hits=results['partial_native']['geometry']['hits'],rtmw_hits=results['partial_rtmw']['geometry']['hits'],
                physical_pair_recovered=False,athlete_owner_assigned=False))
        rows.append(dict(frame=task['frame'],image=task['image'],reference=ref,previous_scope=task['previous_scope'],
            selection_status=task['selection']['status'],methods=results))
    if stats['baseline_rtmw']['geometry_hits_10px']!=old_summary['methods']['rtmw_selected']['geometry_hits_10px'] or stats['baseline_rtmw']['owner_hits_10px']!=old_summary['methods']['rtmw_selected']['owner_hits_10px']:
        raise ValueError('Frozen v16 baseline differs')
    folder=phase/'analysis';folder.mkdir(exist_ok=True)
    summary=dict(methods={m:dict(v) for m,v in stats.items()},additional_hits=additional_hits,
        singleton_recovery=recovery,source_review_revision=old_summary['review_revision'],
        paired_frames_preserved_exact=paired_exact,classification_status=dict(classification_status),
        new_rtmw_calls=receipt['actual_original_rtmw_calls'],new_rtmo_calls=0,new_training_steps=0,
        physical_two_athlete_recoveries=0,auxiliary_verified_owners=0,independent_test=False,
        precision=None,false_positive_rate=None,production_alerts=0,primary_pose_model_promoted=False)
    write(folder/'frames.json',rows);write(folder/'summary.json',summary)
    write(folder/'receipt.json',dict(files={n:sha(folder/n) for n in ('frames.json','summary.json')},
        analyze_code_sha256=sha(Path(__file__)),plan_sha256=sha(phase/'plan.json')))
    print(dict(methods=summary['methods'],singleton_recovery=recovery,paired_frames_preserved=paired_exact))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',type=Path,required=True);analyze(p.parse_args().phase)
