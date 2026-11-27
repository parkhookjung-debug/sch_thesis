"""Convert frozen geometry signals to proposals, never event labels or tap guesses."""
import math


def finite(value):
    return type(value) in (int,float) and math.isfinite(value)


def proposals(samples, duration_s, max_gap_s=.35):
    if not finite(duration_s) or duration_s <= 0 or not finite(max_gap_s) or max_gap_s <= 0:
        raise ValueError('Invalid temporal bounds')
    times = [r['task']['time_s'] for r in samples]
    if any(not finite(t) or not 0 <= t < duration_s for t in times) or any(b <= a for a,b in zip(times,times[1:])):
        raise ValueError('Nonmonotone or out-of-range source PTS')
    active, result = {}, []
    for index,sample in enumerate(samples):
        t = times[index]
        end = min(duration_s,t+max_gap_s,times[index+1] if index+1<len(times) else duration_s)
        candidates = sample['variant']['rows']
        present = {}
        for row in candidates:
            flag = row['pair_relational_temporal']
            if flag is not None and type(flag) is not bool:raise ValueError('Invalid proxy flag')
            if flag is True:
                key = (row['actor_track'],row['target_track'],row['side_unverified'])
                if key in present:raise ValueError('Duplicate role/side hypothesis')
                present[key] = row
        for key in list(active):
            if key not in present or t > active[key]['end_s']+1e-8:
                result.append(active.pop(key))
        for key in present:
            if key not in active:
                active[key] = dict(start_s=t,end_s=end,actor_track_unverified=key[0],
                      target_track_unverified=key[1],side_unverified=key[2],support_samples=0,
                      signal='hand_ankle_leg_proximity',candidate_only=True,event_label=None,
                      confidence=None,clinical_warning=False,injury_probability=None,
                      boundary_kind='sampled_proxy_span_not_true_action_onset_or_offset')
            active[key]['end_s'] = end
            active[key]['support_samples'] += 1
    result.extend(active.values())
    return sorted(result,key=lambda r:(r['start_s'],r['actor_track_unverified'],r['side_unverified']))


def analysis_status(candidates, protocol):
    return dict(schema=2,task=protocol['task'],default_workflow=protocol['default_workflow'],
                candidates=candidates,detected_events=[],notifications=[],
                event_heads={name:'unavailable_bjj_event_model_not_trained' for name in protocol['events']},
                no_events_is_negative=False,needs_user_frame_labels=False,
                needs_independent_reference_for_paper=True,training_steps=0,
                event_accuracy=None,clinical_warning=None,injury_probability=None)
