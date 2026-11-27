"""Seal cache-only association policies, then evaluate against unchanged v16 GT."""
import argparse
from pathlib import Path
from collections import Counter
from heel_setup_geometry_probe_v1 import read,sha,write
from lower_owner_evaluate_v16 import evaluate
from lower_owner_reassociate_v18 import reassociate,SETTINGS,METHODS

ROOT=Path('D:/Assign/JIUJITSU');BASE=ROOT/'data/derived/two_athlete'
SOURCE=BASE/'lower_owner_partial_v17';REFERENCE=BASE/'lower_owner_compare_v16'
CODE=('lower_owner_reassociate_v18.py','lower_owner_reassociate_run_v18.py')


def prepare(phase):
    if (phase/'plan.json').exists():return
    phase.mkdir(parents=True,exist_ok=True)
    prior=read(SOURCE/'plan.json');protected=dict(prior['protected'])
    for folder in (SOURCE,REFERENCE):
        for p in folder.rglob('*'):
            if p.is_file():protected[str(p)]=sha(p)
    for p in (ROOT/'data/annotations').rglob('head.json'):protected[str(p)]=sha(p)
    write(phase/'plan.json',dict(settings=SETTINGS,methods=list(METHODS),tasks=prior['tasks'],protected=protected,
        code_sha256={n:sha(Path(__file__).parent/n) for n in CODE},
        reference_revision=read(SOURCE/'analysis/summary.json')['source_review_revision'],
        protocol_after_development_baselines=True,independent_test=False,
        input_slot_mapping='unchanged v16 RTMO-to-human torso association, 60px',
        model_anchor_reassociation_uses_ground_truth=False,threshold_search=False,
        training_steps=0,new_model_calls=0,coordinate_changes=0,auxiliary_owner_assignment=False))


def analyze(phase):
    plan=read(phase/'plan.json')
    if plan['settings']!=SETTINGS or plan['methods']!=list(METHODS):raise ValueError('Sealed policies changed')
    if any(sha(Path(p))!=h for p,h in plan['protected'].items()):raise ValueError('Protected artifact changed')
    if any(sha(Path(__file__).parent/n)!=h for n,h in plan['code_sha256'].items()):raise ValueError('Sealed source changed')
    old={r['frame']['key']:r for r in read(SOURCE/'analysis/frames.json')}
    refs={r['frame']['key']:r for r in read(REFERENCE/'analysis/frames.json')}
    rows=[];stats={m:Counter() for m in METHODS};changes={m:[] for m in METHODS};whole_status=Counter()
    for t in plan['tasks']:
        key=t['frame']['key'];prior=old[key];ref=refs[key]['reference'];pair=read(Path(t['pair_path']))
        previous=prior['methods']['partial_rtmw'];points=previous['predictions']
        primary=points if pair['selected_people'] else [];auxiliary=points if not primary else []
        proposal=reassociate(pair['selected_people'],pair['wholebody'] or [],primary,auxiliary)
        whole_status[proposal['whole']['status']]+=1
        owner=refs[key]['owner_association']['60.0']['mapping']
        owner={int(k):v for k,v in owner.items()} if owner is not None else None
        results={}
        for m,pred in proposal['methods'].items():
            if [(p['joint'],p['kind'],p['xy'],p['raw_response']) for p in pred]!=[(p['joint'],p['kind'],p['xy'],p['raw_response']) for p in points]:
                raise ValueError('Lower candidates changed')
            geom=evaluate(ref['points'],pred,None,10.,False);geom20=evaluate(ref['points'],pred,None,20.,False)
            owned=evaluate(ref['points'],pred,owner,10.,True) if ref['owner_reference_eligible'] else None
            owned20=evaluate(ref['points'],pred,owner,20.,True) if ref['owner_reference_eligible'] else None
            if geom!=previous['geometry'] or geom20!=previous['geometry20']:raise ValueError('Location match changed')
            if m=='input_slot' and owned!=previous['owner']:raise ValueError('Owner baseline changed')
            reassigned=sum(isinstance(p['slot'],int) and p['slot']!=p.get('input_slot',p['slot']) for p in pred)
            withheld=sum(p['slot'] is None for p in pred)
            stats[m].update(dict(reference_points=len(ref['points']),geometry_hits_10px=geom['hits'],geometry_hits_20px=geom20['hits'],
                owner_reference_points=len(ref['points']) if owned is not None else 0,
                owner_hits_10px=owned['hits'] if owned is not None else 0,owner_hits_20px=owned20['hits'] if owned20 is not None else 0,
                lower_candidates=len(pred),reassigned_candidates=reassigned,withheld_candidates=withheld,
                assigned_primary_candidates=sum(isinstance(p['slot'],int) for p in pred)))
            results[m]=dict(predictions=pred,geometry=geom,geometry20=geom20,owner=owned,owner20=owned20)
        for m in METHODS:
            if not ref['owner_reference_eligible']:continue
            base={x['reference'] for x in results['input_slot']['owner']['matches']}
            now={x['reference'] for x in results[m]['owner']['matches']}
            changes[m].append(dict(frame=key,gained_reference_indices=sorted(now-base),lost_reference_indices=sorted(base-now)))
        rows.append(dict(frame=t['frame'],image=t['image'],reference=ref,model_proposal={k:v for k,v in proposal.items() if k!='methods'},
                         fixed_input_owner_mapping=owner,methods=results))
    summary=dict(methods={m:dict(s) for m,s in stats.items()},whole_status=dict(whole_status),owner_match_changes=changes,
        review_revision=plan['reference_revision'],new_model_calls=0,training_steps=0,coordinate_changes=0,
        auxiliary_verified_owners=0,independent_test=False,production_alerts=0,model_promoted=False,
        precision=None,false_positive_rate=None,threshold_search=False)
    folder=phase/'analysis';folder.mkdir(exist_ok=True)
    write(folder/'frames.json',rows);write(folder/'summary.json',summary)
    write(folder/'receipt.json',dict(plan_sha256=sha(phase/'plan.json'),files={n:sha(folder/n) for n in ('frames.json','summary.json')}))
    print(dict(methods=summary['methods'],whole_status=summary['whole_status']))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',type=Path,required=True);p.add_argument('--prepare-only',action='store_true');a=p.parse_args()
    if a.prepare_only:prepare(a.phase)
    else:analyze(a.phase)
