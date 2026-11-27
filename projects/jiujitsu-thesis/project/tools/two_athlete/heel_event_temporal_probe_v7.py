"""Replay frozen score streams at end-of-window availability, plus procedural stress tests."""
import argparse
import json
from pathlib import Path
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_event_temporal_v7 import CandidateStream,MODES,SETTINGS,process,toggles

ROOT=Path('D:/Assign/JIUJITSU/data/derived/two_athlete')
REFERENCE=ROOT/'heel_event_reference_v4'


def restart_exact(rows,mode,stream_id,expected):
    for cut in range(len(rows)+1):
        stream=CandidateStream(mode,stream_id)
        prefix=[stream.step(r['available_s'],r['score']) for r in rows[:cut]]
        stream=CandidateStream.restore(json.loads(json.dumps(stream.snapshot())),stream_id)
        actual=prefix+[stream.step(r['available_s'],r['score']) for r in rows[cut:]]
        if actual!=expected['timeline'] or stream.finish()!=expected['episodes']:
            raise ValueError('State restart differs')
    return len(rows)+1


def synthetic():
    values=dict(isolated_spikes=[.1]*4+[.9]+[.1]*4+[.9]+[.1]*4,
                sustained_high=[.1]*3+[.9]*6+[.1]*5,
                threshold_jitter=[.1]*3+[.49,.51]*6+[.1]*3,
                brief_high_segment=[.1]*3+[.9]*2+[.1]*5,
                missing_in_high=[.9]*6+[None]+[.9]*6)
    result={name:[dict(available_s=i*.32,score=p) for i,p in enumerate(v)] for name,v in values.items()}
    result['timestamp_gap']=[dict(available_s=i*.32+(2 if i>=6 else 0),score=.9) for i in range(12)]
    return result


def run(output):
    output.mkdir(parents=True,exist_ok=True)
    old=ROOT/'heel_event_consistency_v6'
    protected=dict(read(old/'inputs/plan.json')['protected'])
    for path in sorted(old.rglob('*')):
        if path.is_file() and path.suffix in ('.pt','.json','.md'):protected[str(path)]=sha(path)
    input_folder=(REFERENCE/'inputs').resolve()
    for name,digest in read(input_folder/'receipt.json')['files'].items():
        path=(input_folder/name).resolve()
        if not path.is_relative_to(input_folder) or sha(path)!=digest:raise ValueError('Reference input/index changed')
    windows=read(REFERENCE/'inputs/windows.json')
    public=read(REFERENCE/'packet/blind_packet.json')
    indexes={c['id']:read(REFERENCE/'inputs'/c['id']/'rgb_index.json') for c in public['clips']}
    plan=dict(settings=SETTINGS,modes=list(MODES),reference_windows_sha256=sha(REFERENCE/'inputs/windows.json'),
          source_score_sha256={a:sha(REFERENCE/'private_predictions'/(a+'_windows.json')) for a in ('coarse_uniform','global_baseline')},
          protected=protected,code_sha256={n:sha(Path(__file__).with_name(n)) for n in ('heel_event_temporal_v7.py','heel_event_temporal_probe_v7.py')},
          availability='window_end_not_center; conservative video timestamp, excludes decode/inference/wall latency',
          hyperparameter_search=False,new_encoder_examples=0,new_optimizer_steps=0,
          missing_or_gap_reset=True,synthetic_is_not_human_reference=True,
          paper='https://arxiv.org/abs/1903.01945',paper_role='oversegmentation problem motivation, not MS-TCN reproduction')
    write(output/'plan.json',plan)
    if any(sha(Path(p))!=h for p,h in protected.items()):raise ValueError('Previous artifact changed')
    results={};summary=[];restart_count=0;latest_input_checks=0
    for arm in ('coarse_uniform','global_baseline'):
        predictions={r['key']:r for r in read(REFERENCE/'private_predictions'/(arm+'_windows.json'))}
        if set(predictions)!={w['key'] for w in windows}:raise ValueError('Score/window mismatch')
        for case in public['clips']:
            selected=sorted((w for w in windows if w['clip']==case['id']),key=lambda w:w['end_s'])
            rows=[]
            for w in selected:
                source_end=w['source_center_s']+(w['end_s']-w['start_s'])/2
                latest=max(indexes[case['id']][str(i)]['source_local_s'] for i in w['native_indices'])
                if latest>source_end+1e-6 or w['end_s']>case['duration_s']+1e-6:
                    raise ValueError('A future frame or score time beyond clip was used')
                latest_input_checks+=1
                rows.append(dict(key=w['key'],available_s=w['end_s'],source_available_s=source_end,
                     latest_model_input_source_s=latest,score=predictions[w['key']]['weak_grip_score']))
            for mode in MODES:
                key=arm+'/'+case['id']+'/'+mode
                result=process(rows,mode,key);restart_count+=restart_exact(rows,mode,key,result)
                results[key]=dict(input_rows=rows,**result)
                delays=[e['confirmation_delay_s'] for e in result['episodes']]
                summary.append(dict(model=arm,case=case['id'],mode=mode,windows=len(rows),
                     active_score_samples=sum(r['candidate_active'] for r in result['timeline']),
                     candidate_episodes=len(result['episodes']),state_toggles=toggles(result['timeline']),
                     confirmation_delays_s=delays,event_accuracy=None,
                     actual_event_onset_latency=None,clinical_notifications=0))
    stress={}
    for name,rows in synthetic().items():
        stress[name]=dict(origin='procedural_score_fixture_not_BJJ_or_annotation',modes={})
        for mode in MODES:
            result=process(rows,mode,'synthetic/'+name+'/'+mode)
            restart_count+=restart_exact(rows,mode,'synthetic/'+name+'/'+mode,result)
            stress[name]['modes'][mode]=dict(candidate_episodes=len(result['episodes']),
                    state_toggles=toggles(result['timeline']),confirmation_delays_s=[e['confirmation_delay_s'] for e in result['episodes']],
                    timeline=result['timeline'],verified_events=0)
    if stress['isolated_spikes']['modes']['confirm_hysteresis']['candidate_episodes']!=0:
        raise ValueError('Isolated spike fixture unexpectedly confirms')
    write(output/'candidate_streams.json',results)
    write(output/'summary.json',summary)
    write(output/'procedural_stress.json',stress)
    write(output/'receipt.json',dict(files={n:sha(output/n) for n in ('plan.json','candidate_streams.json','summary.json','procedural_stress.json')},
          native_latest_input_before_available_checks=latest_input_checks,
          every_prefix_restart_exact=restart_count,source_clips=6,source_groups=5,source_windows=112,
          modes=3,models=2,new_encoder_examples=0,new_optimizer_steps=0,
          independent_accuracy=None,false_positive_reduction=None,production_alerts=0,
          untrained_tap=True,source_scores_and_review_unchanged=True))
    if any(sha(Path(p))!=h for p,h in protected.items()):raise ValueError('Previous artifact modified')
    print(dict(streams=len(results),source_windows=112,latest_input_checks=latest_input_checks,
               restart_prefixes_exact=restart_count,training_steps=0,independent_accuracy=None,alerts=0))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);run(parser.parse_args().output)
