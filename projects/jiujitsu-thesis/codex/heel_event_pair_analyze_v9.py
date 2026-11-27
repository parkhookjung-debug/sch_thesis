"""Selection-only versus exclusive-leg withholding on identical cached predictions."""
import argparse
from collections import Counter
from pathlib import Path
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_setup_upper_pair_v1 import UpperPairCandidates
from heel_event_body_v8 import relations,derivative
from heel_event_pair_v9 import guard_ownership,SETTINGS

BASE=Path('D:/Assign/JIUJITSU/data/derived/two_athlete')


def analyze(phase):
    plan=read(phase/'inference/plan.json');receipt=read(phase/'inference/receipt.json')
    for row in receipt['cache']:
        if sha(phase/'inference/cache'/(row['key']+'.json'))!=row['sha256']:raise ValueError('Pair cache changed')
    old=BASE/'heel_event_body_v8/analysis/summary.json';scenes=BASE/'heel_event_temporal_v7/candidate_streams.json'
    scene=read(scenes);output=phase/'analysis';output.mkdir(exist_ok=True)
    write(output/'plan.json',dict(settings=SETTINGS,original_summary_sha256=sha(old),scene_stream_sha256=sha(scenes),
          inference_receipt_sha256=sha(phase/'inference/receipt.json'),same_predictions_for_two_new_arms=True,
          ownership_guard_has_no_reassignment=True,threshold_tuning=False,development_only=True,
          code_sha256={n:sha(Path(__file__).with_name(n)) for n in ('heel_event_pair_v9.py','heel_event_pair_analyze_v9.py','heel_event_body_v8.py','heel_setup_upper_pair_v1.py')}))
    samples=[];summaries=[]
    for case in sorted({e['task']['case'] for e in plan['tasks']}):
        tracker=UpperPairCandidates();previous={};rows=[]
        maps={}
        for arm in ('coarse_uniform','global_baseline'):
            record=scene[arm+'/'+case+'/confirm_hysteresis']
            maps[arm]={r['key']:state for r,state in zip(record['input_rows'],record['timeline'])}
        for e in sorted((e for e in plan['tasks'] if e['task']['case']==case),key=lambda e:e['task']['frame_time_s']):
            task=e['task'];cached=read(phase/'inference/cache'/(task['key']+'.json'))
            people=cached['selected_people'];whole=cached['wholebody'];body=tracker.step(people,task['frame_time_s'])
            fine=relations(body,people,whole,case)
            guarded=guard_ownership(fine['measurements'],people,whole,body['detection_order'],body['torso_scale_px']) if body['status']=='geometry_only_unverified' else dict(measurements=[],conflicts=[])
            available={(m['target_candidate_track'],m['side_unverified']):m for m in guarded['measurements']}
            post_rows=[]
            for r in fine['rows']:
                m=available.get((r['target_candidate_track'],r['side_unverified']))
                passed=m is not None and m['ownership_guard_passed']
                post_rows.append(dict(**r,ownership_guard_passed=passed,
                                      guarded_relation_proxy=r['hand_heel_static_proxy'] if passed else None,
                                      guarded_continued_proxy=r['hand_heel_continued_proxy'] if passed else None))
            now={}
            for m in guarded['measurements']:
                key=(m['target_candidate_track'],m['side_unverified'])
                m['projected_velocity']=derivative(previous.get(key),m,task['frame_time_s'])
                if m['usable']:now[key]=dict(m,time_s=task['frame_time_s'])
            previous=now
            links={}
            for arm in maps:
                state=maps[arm][task['key']]
                if state['available_s']!=task['available_s']:raise ValueError('Score/geometry time mismatch')
                links[arm]=dict(scene_candidate_active=state['candidate_active'],
                   selection_only_linked=state['candidate_active'] and any(r['hand_heel_continued_proxy'] is True for r in fine['rows']),
                   guarded_linked=state['candidate_active'] and any(r['guarded_continued_proxy'] is True for r in post_rows),
                   physical_identity_verified=False,physical_contact_verified=False,notifications=[])
            row=dict(task=task,selection=cached['selection'],source_retained_count=cached['source_retained_count'],
                     upper_pair=body,selection_only=fine,guarded=guarded,guarded_relation_rows=post_rows,
                     scene_links=links,verified_events=0)
            rows.append(row);samples.append(row)
        measures=[m for r in rows for m in r['guarded']['measurements']]
        summary=dict(case=case,frames=len(rows),pair_selection_statuses=dict(Counter(r['selection']['status'] for r in rows)),
              selected_pair_frames=sum(r['selection']['selected_indices'] is not None for r in rows),
              selected_from_more_than_two=sum(r['selection']['selected_indices'] is not None and r['source_retained_count']>2 for r in rows),
              upper_pair_statuses=dict(Counter(r['upper_pair']['status'] for r in rows)),
              upper_continued_frames=sum(r['upper_pair'].get('continued',False) for r in rows),
              selection_only_chain_samples=sum(m['usable'] for r in rows for m in r['selection_only']['measurements']),
              guarded_chain_samples=sum(m['usable'] for m in measures),
              ownership_withheld_reasons=dict(Counter(m['ownership_guard_reason'] for m in measures if m['pre_guard_chain_usable'] and not m['ownership_guard_passed'])),
              joint_conflict_frames=sum(bool(r['guarded']['conflicts']) for r in rows),
              guarded_velocity_samples=sum(m['projected_velocity'] is not None for m in measures),
              selection_only_relation_frames=sum(any(x['hand_heel_static_proxy'] is True for x in r['selection_only']['rows']) for r in rows),
              guarded_relation_frames=sum(any(x['guarded_relation_proxy'] is True for x in r['guarded_relation_rows']) for r in rows),
              scene_linked_frames={a:sum(r['scene_links'][a]['guarded_linked'] for r in rows) for a in maps},
              pair_selection_accuracy=None,limb_ownership_accuracy=None,event_accuracy=None)
        summaries.append(summary)
    write(output/'samples.json',samples)
    write(output/'summary.json',dict(cases=summaries,baseline_v8=read(old),frames=112,
          selected_pair_frames=sum(r['selected_pair_frames'] for r in summaries),
          selected_from_more_than_two=sum(r['selected_from_more_than_two'] for r in summaries),
          upper_continued_frames=sum(r['upper_continued_frames'] for r in summaries),
          selection_only_chain_samples=sum(r['selection_only_chain_samples'] for r in summaries),
          guarded_chain_samples=sum(r['guarded_chain_samples'] for r in summaries),
          joint_conflict_frames=sum(r['joint_conflict_frames'] for r in summaries),
          scene_linked_frames={a:sum(r['scene_linked_frames'][a] for r in summaries) for a in ('coarse_uniform','global_baseline')},
          physical_ids_verified=0,ownership_verified=0,independent_accuracy=None,training_steps=0,production_alerts=0))
    write(output/'receipt.json',dict(files={n:sha(output/n) for n in ('plan.json','samples.json','summary.json')},
          trained=False,physical_pair_or_limb_correctness_verified=False))
    for p,h in plan['protected'].items():
        if sha(Path(p))!=h:raise ValueError('Old artifact changed')
    print({k:v for k,v in read(output/'summary.json').items() if k not in ('cases','baseline_v8')})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--phase',type=Path,required=True);analyze(parser.parse_args().phase)
