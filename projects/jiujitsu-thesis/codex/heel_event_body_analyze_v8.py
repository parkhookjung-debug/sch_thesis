"""Join scene score candidates to provisional upper-body tracks and fine foot geometry."""
import argparse
from collections import Counter
from pathlib import Path
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_setup_upper_pair_v1 import UpperPairCandidates
from heel_event_body_v8 import SETTINGS,relations,derivative

BASE=Path('D:/Assign/JIUJITSU/data/derived/two_athlete')


def analyze(phase):
    inference=phase/'inference';plan=read(inference/'plan.json');receipt=read(inference/'receipt.json')
    for r in receipt['cache']:
        if sha(inference/'cache'/(r['key']+'.json'))!=r['sha256']:raise ValueError('Pose cache changed')
    scene_path=BASE/'heel_event_temporal_v7/candidate_streams.json';scene=read(scene_path)
    output=phase/'analysis';output.mkdir(exist_ok=True)
    write(output/'plan.json',dict(inference_receipt_sha256=sha(inference/'receipt.json'),
          scene_stream_sha256=sha(scene_path),settings=SETTINGS,
          code_sha256={n:sha(Path(__file__).with_name(n)) for n in ('heel_event_body_v8.py','heel_event_body_analyze_v8.py','heel_setup_upper_pair_v1.py')},
          thresholds_frozen_before_relation_results=True,inference_already_development_used=True,
          physical_identity_verified=False,no_new_training=True,source_geometry_available_at_or_before_score=True))
    records=[];summaries=[]
    for case in sorted({t['case'] for t in plan['tasks']}):
        tracker=UpperPairCandidates();previous={};case_rows=[]
        scene_maps={}
        for arm in ('coarse_uniform','global_baseline'):
            values=scene[arm+'/'+case+'/confirm_hysteresis']
            scene_maps[arm]={i['key']:t for i,t in zip(values['input_rows'],values['timeline'])}
        for task in sorted((t for t in plan['tasks'] if t['case']==case),key=lambda t:t['frame_time_s']):
            cached=read(inference/'cache'/(task['key']+'.json'))
            body=tracker.step(cached['retained_people'],task['frame_time_s'])
            fine=relations(body,cached['retained_people'],cached['wholebody'],case)
            now={}
            for m in fine['measurements']:
                key=(m['target_candidate_track'],m['side_unverified'])
                m['projected_velocity']=derivative(previous.get(key),m,task['frame_time_s'])
                if m['usable']:now[key]=dict(m,time_s=task['frame_time_s'])
            previous=now
            score_context={}
            for arm,mapping in scene_maps.items():
                state=mapping[task['key']]
                if state['available_s']!=task['available_s']:raise ValueError('Scene/geometry time mismatch')
                links=[dict(actor_candidate_track=r['actor_candidate_track'],target_candidate_track=r['target_candidate_track'],
                            side_unverified=r['side_unverified'],verified_event=False)
                       for r in fine['rows'] if state['candidate_active'] and r['hand_heel_continued_proxy'] is True]
                score_context[arm]=dict(scene_candidate_active=state['candidate_active'],linked_geometry_candidates=links,
                                       injury_probability=None,notifications=[])
            row=dict(task=task,retained_person_count=len(cached['retained_people']),
                     upper_pair=body,wholebody_relations=fine,score_context=score_context,
                     projected_quantities_not_true_joint_loads=True,verified_identities=0)
            records.append(row);case_rows.append(row)
        counts=Counter(r['upper_pair']['status'] for r in case_rows)
        relation_rows=[x for r in case_rows for x in r['wholebody_relations']['rows']]
        measures=[m for r in case_rows for m in r['wholebody_relations']['measurements']]
        summary=dict(case=case,frames=len(case_rows),retained_counts=dict(Counter(str(r['retained_person_count']) for r in case_rows)),
              upper_pair_statuses=dict(counts),upper_continued_frames=sum(r['upper_pair'].get('continued',False) for r in case_rows),
              baseline_wrist_ankle_proxy_frames=sum(any(x['hand_foot_only'] is True for x in r['upper_pair']['rows']) for r in case_rows),
              fine_hand_heel_proxy_frames=sum(any(x['hand_heel_static_proxy'] is True for x in r['wholebody_relations']['rows']) for r in case_rows),
              fine_relation_computable_rows=sum(r['hand_heel_distance_torso'] is not None for r in relation_rows),
              fine_relation_unknown_reasons=dict(Counter(r['reason'] for r in relation_rows if r['hand_heel_distance_torso'] is None)),
              projected_chain_samples=sum(m['usable'] for m in measures),
              projected_velocity_samples=sum(m['projected_velocity'] is not None for m in measures),
              linked_candidate_frames={a:sum(bool(r['score_context'][a]['linked_geometry_candidates']) for r in case_rows) for a in scene_maps},
              physical_identity_accuracy=None,contact_accuracy=None,joint_angle_accuracy=None,production_alerts=0)
        summaries.append(summary)
    write(output/'samples.json',records)
    write(output/'summary.json',dict(cases=summaries,total_frames=len(records),
          upper_continued_frames=sum(r['upper_continued_frames'] for r in summaries),
          fine_hand_heel_proxy_frames=sum(r['fine_hand_heel_proxy_frames'] for r in summaries),
          projected_chain_samples=sum(r['projected_chain_samples'] for r in summaries),
          projected_velocity_samples=sum(r['projected_velocity_samples'] for r in summaries),
          linked_candidate_frames={a:sum(r['linked_candidate_frames'][a] for r in summaries) for a in ('coarse_uniform','global_baseline')},
          independent_accuracy=None,verified_physical_ids=0,verified_contacts=0,verified_joint_measurements=0,
          training_steps=0,production_alerts=0))
    write(output/'receipt.json',dict(files={n:sha(output/n) for n in ('plan.json','samples.json','summary.json')},
          physical_ids_verified=False,scene_scores_changed=False,training_steps=0))
    for p,h in plan['protected'].items():
        if sha(Path(p))!=h:raise ValueError('Previous model/review changed')
    print(read(output/'summary.json'))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--phase',type=Path,required=True);analyze(parser.parse_args().phase)
