"""Compare current observed geometry across memory, flow and flow-seeded ROI arms."""
import argparse
from collections import Counter
from pathlib import Path
from heel_setup_geometry_probe_v1 import read, sha, write
from heel_event_flow_v11 import ARMS, fingerprint
from heel_event_body_v8 import relations, derivative
from heel_event_pair_v9 import guard_ownership
from heel_event_rotation_infer_v10 import BASE, OLD, PAIR


def analyze(phase):
    output = phase/'analysis'
    output.mkdir(exist_ok=True)
    plan = read(phase/'inference/plan.json')
    receipt = read(phase/'inference/receipt.json')
    for row in receipt['streams']:
        if sha(phase/'inference/streams'/row['arm']/(row['key']+'.json'))!=row['sha256']:
            raise ValueError('Temporal inference stream changed')
    for folder,name in (('roi_cache','roi_cache'),('crop_cache','crop_cache')):
        for file,digest in receipt[name].items():
            if sha(phase/'inference'/folder/file)!=digest:
                raise ValueError('Current-image inference cache changed')
    scene_path = BASE/'heel_event_temporal_v7/candidate_streams.json'
    scene = read(scene_path)
    write(output/'plan.json',dict(inference_receipt_sha256=sha(phase/'inference/receipt.json'),
          scene_stream_sha256=sha(scene_path),prior_summary_sha256=sha(PAIR/'analysis/summary.json'),
          lower_measurement_guard_settings_unchanged=True,transported_measurements=0,threshold_tuning=False,
          development_only=True,code_sha256={n:sha(Path(__file__).with_name(n)) for n in
               ('heel_event_flow_analyze_v11.py','heel_event_body_v8.py','heel_event_pair_v9.py')}))
    samples = []
    summaries = []
    evidence_checks = native_checks = roi_checks = snapshot_checks = future_checks = 0
    for arm in ARMS:
        for case in sorted(plan['indexes']):
            previous = {}
            rows = []
            state_before = None
            maps = {}
            for model in ('coarse_uniform','global_baseline'):
                record = scene[model+'/'+case+'/confirm_hysteresis']
                maps[model] = {r['key']:state for r,state in zip(record['input_rows'],record['timeline'])}
            tasks = sorted((t for t in plan['tasks'] if t['case']==case),key=lambda t:t['frame_time_s'])
            for task in tasks:
                cached = read(phase/'inference/streams'/arm/(task['key']+'.json'))
                if state_before is not None:
                    if fingerprint(state_before)!=cached['before_state_sha256']:
                        raise ValueError('Causal prefix state changed')
                    snapshot_checks += 1
                state_before = cached['tracking']['state']
                tracking = cached['tracking']
                native = read(OLD/'inference/cache'/(task['key']+'.json'))
                for slot,p in zip(tracking['observed_slots'],tracking['observed_people']):
                    origin = tracking['origins'][slot]
                    if origin['scope']=='native':
                        observed = native['retained_people'][origin['index']]
                        native_checks += 1
                    else:
                        reference = next(r for r in cached['roi_refs'] if r['slot']==origin['slot'])
                        observed = read(phase/'inference/roi_cache'/reference['file'])['people'][origin['index']]
                        roi_checks += 1
                    if p!=observed or p.get('search_only'):
                        raise ValueError('Transported or invented pose became an observation')
                    evidence_checks += 1
                for diagnostic in cached['query_prediction']['flow']:
                    for step in diagnostic['steps']:
                        if 'native_index' in step:
                            if step['native_index']>task['native_index']:
                                raise ValueError('Future optical-flow input')
                            future_checks += 1
                body = cached['body']
                people = tracking['pair_people']
                whole = cached['wholebody']
                fine = relations(body,people,whole,arm+'/'+case)
                guarded = guard_ownership(fine['measurements'],people,whole,[0,1],body['torso_scale_px']) if body['status']=='geometry_only_unverified' else dict(measurements=[],conflicts=[])
                available = {(m['target_candidate_track'],m['side_unverified']):m for m in guarded['measurements']}
                relations_after = []
                for r in fine['rows']:
                    m = available.get((r['target_candidate_track'],r['side_unverified']))
                    passed = m is not None and m['ownership_guard_passed']
                    relations_after.append(dict(**r,ownership_guard_passed=passed,
                         guarded_relation_proxy=r['hand_heel_static_proxy'] if passed else None,
                         guarded_continued_proxy=r['hand_heel_continued_proxy'] if passed else None))
                now = {}
                for m in guarded['measurements']:
                    key = (m['target_candidate_track'],m['side_unverified'])
                    m['projected_velocity'] = derivative(previous.get(key),m,task['frame_time_s'])
                    if m['usable']:
                        now[key] = dict(m,time_s=task['frame_time_s'])
                previous = now
                links = {}
                for model in maps:
                    state = maps[model][task['key']]
                    if state['available_s']!=task['available_s']:
                        raise ValueError('Scene/pose time mismatch')
                    links[model] = dict(scene_candidate_active=state['candidate_active'],
                        guarded_linked=state['candidate_active'] and any(r['guarded_continued_proxy'] is True for r in relations_after),
                        physical_contact_verified=False,physical_identity_verified=False,notifications=[])
                row = dict(task=task,arm=arm,tracking={k:v for k,v in tracking.items() if k!='state'},
                     body=body,selection_only=fine,guarded=guarded,guarded_relations=relations_after,
                     scene_links=links,query_prediction=cached['query_prediction'],
                     native_retained_count=cached['source_retained_count'],roi_calls_requested=len(cached['roi_refs']),
                     verified_events=0,transported_measurements=0)
                rows.append(row)
                samples.append(row)
            measurements = [m for r in rows for m in r['guarded']['measurements']]
            summaries.append(dict(arm=arm,case=case,frames=len(rows),
                pair_frames=sum(r['tracking']['complete_pair'] for r in rows),
                partial_observed_frames=sum(len(r['tracking']['observed_people'])==1 for r in rows),
                initialized_pairs=sum(r['tracking']['initialized'] for r in rows),
                continued_frames=sum(r['tracking']['continued'] for r in rows),
                pair_with_roi_frames=sum(r['tracking']['complete_pair'] and any(o is not None and o['scope']=='roi' for o in r['tracking']['origins']) for r in rows),
                single_native_recovery_frames=sum(r['tracking']['complete_pair'] and r['native_retained_count']==1 for r in rows),
                selection_only_chains=sum(m['usable'] for r in rows for m in r['selection_only']['measurements']),
                guarded_chains=sum(m['usable'] for m in measurements),
                withheld_reasons=dict(Counter(m['ownership_guard_reason'] for m in measurements if m['pre_guard_chain_usable'] and not m['usable'])),
                guarded_velocities=sum(m['projected_velocity'] is not None for m in measurements),
                guarded_relation_frames=sum(any(x['guarded_relation_proxy'] is True for x in r['guarded_relations']) for r in rows),
                scene_linked_frames={a:sum(r['scene_links'][a]['guarded_linked'] for r in rows) for a in maps},
                physical_id_accuracy=None,pose_accuracy=None,event_accuracy=None))
    totals = []
    for arm in ARMS:
        rows = [r for r in summaries if r['arm']==arm]
        names = ('frames','pair_frames','partial_observed_frames','initialized_pairs','continued_frames',
                 'pair_with_roi_frames','single_native_recovery_frames','selection_only_chains','guarded_chains',
                 'guarded_velocities','guarded_relation_frames')
        totals.append(dict(arm=arm,**{k:sum(r[k] for r in rows) for k in names},
                      scene_linked_frames={a:sum(r['scene_linked_frames'][a] for r in rows) for a in ('coarse_uniform','global_baseline')}))
    summary = dict(arms=totals,cases=summaries,baseline_v9=read(PAIR/'analysis/summary.json'),
          original_new_rtmo_roi_calls=receipt['original_new_rtmo_roi_calls'],
          original_new_rtmw_person_crops=receipt['original_new_rtmw_person_crops'],original_lk_calls=receipt['original_lk_calls'],
          source_frames=112,stream_frames=336,observed_pose_evidence_checks=evidence_checks,
          native_pose_evidence_checks=native_checks,roi_pose_evidence_checks=roi_checks,
          causal_prefix_state_checks=snapshot_checks,no_future_flow_step_checks=future_checks,
          transported_measurements=0,training_steps=0,production_alerts=0,
          physical_ids_verified=0,independent_accuracy=None,default_model_promoted=False)
    write(output/'samples.json',samples)
    write(output/'summary.json',summary)
    write(output/'receipt.json',dict(files={n:sha(output/n) for n in ('plan.json','samples.json','summary.json')},
                                   independent_accuracy=None,default_model_promoted=False))
    for p,h in plan['protected'].items():
        if sha(Path(p))!=h:
            raise ValueError('Previous artifacts changed')
    print(totals)
    print({k:v for k,v in summary.items() if k not in ('arms','cases','baseline_v9')})


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase',type=Path,required=True)
    analyze(parser.parse_args().phase)
