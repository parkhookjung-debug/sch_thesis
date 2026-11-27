"""Offline replay and source-coordinate audit for the temporal development probe."""
import argparse
from collections import Counter
from pathlib import Path

from recovery_probe import read, digest, atomic_json
from upper_hypothesis_groups import group_candidates
from upper_sequence_experiment import raw_groups, verify_files
from upper_sequence_tracker import UpperTracker


def audit(frames, results, analysis, output):
    plan = read(frames/'sequence_plan.json')
    state = read(analysis/'checkpoint.json')
    if state['status'] != 'complete':
        raise ValueError('Analysis is incomplete')
    for folder, files in ((frames, plan['files']), (results, read(results/'checkpoint.json')['files']),
                          (analysis, state['files'])):
        verify_files(folder, files)
    for name, sha in state['provenance']['code_hashes'].items():
        if digest(Path(__file__).parent/name) != sha:
            raise ValueError('Audit code differs from experiment')
    if digest(frames/'sequence_plan.json') != state['provenance']['sequence_plan_sha256']:
        raise ValueError('Plan differs')
    review = read(analysis/'review_snapshot.json')
    totals = Counter()
    summaries = {}
    for clip in plan['clips']:
        if digest(Path(clip['source'])) != clip['source_sha256']:
            raise ValueError('Source video changed')
        name = clip['name']
        saved = read(analysis/(name+'.json'))
        if len(saved['records']) != len(clip['observations']):
            raise ValueError('Observation count mismatch')
        trackers = {m: UpperTracker() for m in ('raw', 'grouped')}
        counters = {m: Counter() for m in trackers}
        ids = {m: set() for m in trackers}
        previous_ids = {m: set() for m in trackers}
        for obs, row in zip(clip['observations'], saved['records']):
            t = obs['task']
            path = Path(obs['result']) if obs['reused'] else results/f'case_{obs["result_index"]:03d}.json'
            if digest(path) != row['source_result_sha256']:
                raise ValueError('Prediction changed')
            people = read(path)['candidates']
            groups = dict(raw=raw_groups(people, t['width'], t['height']),
                          grouped=group_candidates(people, t['width'], t['height'])['groups'])
            shot = sum(t['frame'] >= c for c in review['clips'][name]['cut_before_frames'])
            if (row['shot'], row['frame'], row['pts_s']) != (shot, t['frame'], t['pts_s']):
                raise ValueError('Temporal alignment changed')
            totals['observations'] += 1
            for mode, tracker in trackers.items():
                r = tracker.step(groups[mode], t['width'], t['height'], t['pts_s'], shot)
                if r != row['conditions'][mode]:
                    raise ValueError('Replay differs')
                assert r['selected_athlete_pair'] is None and not r['measurement_eligible']
                current_ids = [x['track_id'] for x in r['rows'] if x['track_id'] is not None]
                assert len(set(current_ids)) == len(current_ids)
                if r['shot_reset']:
                    assert not previous_ids[mode].intersection(current_ids)
                previous_ids[mode].update(current_ids)
                totals['replayed_conditions'] += 1
                c = counters[mode]
                c['candidate_groups'] += len(groups[mode])
                c['observations'] += 1
                c['shot_resets'] += int(r['shot_reset'])
                c['frames_exactly_two_groups'] += int(len(groups[mode]) == 2)
                c['frames_exactly_two_continued'] += int(sum(x['state'] == 'continued' for x in r['rows']) == 2)
                ids[mode].update(current_ids)
                for group, tracked in zip(groups[mode], r['rows']):
                    c[tracked['state']] += 1
                    assert not tracked['identity_verified'] and tracked['athlete_id'] is None
                    for joint in tracked['lower']:
                        totals['lower_slots'] += 1
                        c['lower_'+joint['status']] += 1
                        assert not joint['measurement_eligible']
                        if joint['xy'] is not None:
                            assert joint['status'] == 'continuous_unverified'
                            assert joint['xy'] == group['representative_xy'][joint['joint']]
                            assert any(joint['xy'] == people[i]['xy'][joint['joint']] for i in group['source_indices'])
                            totals['unchanged_source_coordinates'] += 1
        calculated = {m: dict(counters[m], unique_provisional_ids=len(ids[m])) for m in trackers}
        if calculated != saved['summary']:
            raise ValueError('Summary differs from replay')
        summaries[name] = calculated
    if summaries != read(analysis/'summary.json')['clips']:
        raise ValueError('Combined summary differs')
    atomic_json(output, dict(status='passed', counts=dict(totals), analysis_checkpoint_sha256=digest(analysis/'checkpoint.json'),
                             accuracy=None, annotation_changes=0, model_forwards=0,
                             note='Implementation/replay verification, NOT independent identity or landmark validation.'))
    print(dict(totals), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('frames', 'results', 'analysis', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args()
    audit(a.frames, a.results, a.analysis, a.output)
