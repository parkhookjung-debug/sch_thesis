"""Descriptive control/tap/release candidates, never an injury-risk predictor."""
import copy

from heel_interval_v26 import finite, reference_export, validate


def analyse(packet, review, provenance, alignment_tolerance_s=.1):
    if not finite(alignment_tolerance_s) or not 0 <= alignment_tolerance_s <= .5:
        raise ValueError('Invalid annotation alignment tolerance')
    status = validate(review, packet, review['reviewer_slot'], False)
    sources = provenance['source_clips']
    if len(sources) != len(packet['clips']) or len({s['id'] for s in sources}) != len(sources):
        raise ValueError('Invalid original-source mapping')
    by_id = {s['id']: s for s in sources}
    if set(by_id) != {c['id'] for c in packet['clips']}:
        raise ValueError('Source mapping differs from annotation packet')
    for source in sources:
        if not isinstance(source.get('source_group'), str) or not source['source_group']:
            raise ValueError('Original-source group required')
        bounds = source.get('source_range')
        if not isinstance(bounds, list) or len(bounds) != 2 or not all(finite(x) for x in bounds) or not 0 <= bounds[0] < bounds[1]:
            raise ValueError('Invalid original-source clock')
    exported = reference_export(packet, review) if review['submitted'] else None
    rows = {r['id']: r for r in exported['rows']} if exported else {}
    clips = []
    for clip in packet['clips']:
        key = clip['id']; human = review['clips'][key]; source = by_id[key]
        if abs(source['source_range'][1] - source['source_range'][0] - clip['duration_s']) > 1e-5:
            raise ValueError('Clip and original-source durations differ')
        seconds = {label: sum(s['end_s'] - s['start_s'] for s in human['segments'] if s['label'] == label)
                   for label in ('entanglement', 'heel_control_visible', 'other_or_none', 'unassessable', 'unreviewed')}
        item = dict(id=key, source_group=source['source_group'], source_url=source.get('source_url'),
                    duration_s=clip['duration_s'], state_seconds=seconds, scene=human['scene'],
                    events_status=human['events_status'], observed_events=copy.deepcopy(human['events']),
                    absent_event_labels_available=False, episodes=[], process_candidates=[],
                    unassociated_event_ids=[], blockers=[])
        if not review['submitted']:
            item['blockers'].append('review_not_submitted')
        elif human['scene'] != 'two_target_athletes':
            item['blockers'].append('scene_not_assessable_for_two_target_athletes')
        else:
            segments = rows[key]['segments']
            episodes = []
            for segment in segments:
                if segment['label'] != 'heel_control_visible':
                    continue
                episodes.append(dict(id=f'{key}/control_{len(episodes)}', start_s=segment['start_s'],
                    end_s=segment['end_s'], visible_control_duration_s=segment['end_s'] - segment['start_s'],
                    onset_observable=segment['onset_evaluable'], offset_observable=segment['offset_evaluable'],
                    clip_start_censored=segment['clip_start_censored'], clip_end_censored=segment['clip_end_censored'],
                    source_visible_start_s=source['source_range'][0] + segment['start_s'],
                    source_visible_end_s=source['source_range'][0] + segment['end_s'],
                    tap_candidate_ids=[], release_candidate_ids=[]))
            events = {event['id']: event for event in human['events']}
            associations = {}
            for event in human['events']:
                t = event['time_s']; matching = []
                for episode in episodes:
                    if event['type'] == 'tap_visible':
                        eligible = episode['start_s'] <= t < episode['end_s']
                    else:
                        # A release mark must agree with an observable control boundary.
                        eligible = episode['offset_observable'] and abs(t - episode['end_s']) <= alignment_tolerance_s + 1e-9
                        if eligible:
                            a, b = sorted((t, episode['end_s']))
                            eligible = not any(s['label'] == 'unassessable' and s['start_s'] < b and a < s['end_s'] for s in segments)
                    if eligible:
                        matching.append(episode['id'])
                associations[event['id']] = matching
                if len(matching) == 1:
                    episode = next(e for e in episodes if e['id'] == matching[0])
                    field = 'tap_candidate_ids' if event['type'] == 'tap_visible' else 'release_candidate_ids'
                    episode[field].append(event['id'])
                else:
                    item['unassociated_event_ids'].append(event['id'])
            for episode in episodes:
                for tap_id in episode['tap_candidate_ids']:
                    for release_id in episode['release_candidate_ids']:
                        tap, release = events[tap_id], events[release_id]
                        if release['time_s'] < tap['time_s']:
                            continue
                        item['process_candidates'].append(dict(control_id=episode['id'], tap_event_id=tap_id,
                            release_event_id=release_id,
                            candidate_control_onset_to_tap_s=tap['time_s'] - episode['start_s'] if episode['onset_observable'] else None,
                            candidate_tap_to_release_s=release['time_s'] - tap['time_s'],
                            same_attempt_and_actor_confirmed=False,
                            link_status='temporal_candidate_requires_human_confirmation',
                            clinical_interpretation=None))
            item['episodes'] = episodes
            item['event_episode_candidates'] = associations
            if human['events_status'] == 'not_reviewed':
                item['blockers'].append('events_not_reviewed')
            elif human['events_status'] == 'unassessable':
                item['blockers'].append('events_unassessable')
            if seconds['unassessable']:
                item['blockers'].append('unknown_intervals_are_not_negative_labels')
            if any(e['clip_start_censored'] or e['clip_end_censored'] for e in episodes):
                item['blockers'].append('control_episode_clipped_at_video_boundary')
        clips.append(item)
    return dict(schema='heel-prevention-process-v28', purpose='injury_prevention_support_research_not_clinical_validation',
        packet_id=packet['packet_id'], review_status=status, annotation_source=review['annotation_source'],
        prediction_exposure=True, independent_test=False, clips=clips,
        alignment_tolerance_s=alignment_tolerance_s,
        tolerance_meaning='annotation_clock_alignment_only_not_safety_or_injury_threshold',
        original_sources=len({s['source_group'] for s in sources}),
        visible_control_episodes=sum(len(c['episodes']) for c in clips),
        observed_event_annotations=sum(len(c['observed_events']) for c in clips),
        temporal_candidates=sum(len(c['process_candidates']) for c in clips),
        confirmed_same_attempt_process_links=0, clinical_injury_labels=None, injury_probability=None,
        injury_prevention_effect=None, automatic_tap_release_detections=0, optimizer_steps=0)
