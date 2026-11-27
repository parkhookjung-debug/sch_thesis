import copy
from pathlib import Path
import tempfile
import unittest

from heel_interval_metrics_v26 import measure
from heel_setup_geometry_probe_v1 import sha, write
from heel_sensitivity_v33 import ARMS, NEW_CANDIDATES, analyze, candidates, same_numbers, summarize


def fixture():
    sources = [dict(id='one', source_group='pair'), dict(id='two', source_group='pair'),
               dict(id='three', source_group='solo'), dict(id='unknown', source_group='unknown')]
    reference = [dict(start_s=0., end_s=1., label='other_or_none'),
                 dict(start_s=1., end_s=3., label='heel_control_visible', onset_evaluable=True)]
    predicted = [dict(start_s=0., end_s=1., label='other_or_none'),
                 dict(start_s=1., end_s=3., label='heel_control_visible')]
    other = [dict(start_s=0., end_s=3., label='other_or_none')]
    clips = [dict(clip='one', duration_s=3., metrics=measure(reference, other, 3.)),
             dict(clip='two', duration_s=3., metrics=measure(other, other, 3.)),
             dict(clip='three', duration_s=3., metrics=measure(reference, predicted, 3.))]
    methods = []
    for arm in ARMS:
        summary = summarize(clips); summary.pop('target_seconds')
        methods.append(dict(arm=arm, clips=copy.deepcopy(clips), **summary))
    result = dict(full_review_submitted=True, independent_test=False, review_revision='fixture',
                  included_clips=['one', 'two', 'three'], methods=methods,
                  excluded_clips=[dict(id='unknown', reasons=['scene_not_confirmed_for_two_athletes'])])
    return result, sources


class SensitivityTests(unittest.TestCase):
    def test_exact_baseline_replay_and_no_mutation(self):
        result, sources = fixture(); before = copy.deepcopy((result, sources))
        output = analyze(result, sources)
        self.assertEqual((result, sources), before)
        self.assertEqual(output['scenarios'][0]['methods'][0]['aggregate'], result['methods'][0]['aggregate'])
        self.assertEqual(output['analysis_kind'], 'post_result_source_removal_sensitivity')
        self.assertFalse(output['independent_test'])
        self.assertFalse(output['hyperparameter_selection'])

    def test_entire_group_removed(self):
        output = analyze(*fixture())
        removed = next(s for s in output['scenarios'] if s['removed_group'] == 'pair')
        self.assertEqual(removed['included_clips'], ['three'])
        self.assertEqual(removed['original_groups'], 1)

    def test_only_matching_group_removed(self):
        output = analyze(*fixture())
        removed = next(s for s in output['scenarios'] if s['removed_group'] == 'solo')
        metric = removed['methods'][0]
        self.assertEqual(metric['aggregate']['event_f1'], 0.)
        self.assertIsNone(metric['aggregate']['onset_mae_s'])
        self.assertEqual(metric['aggregate']['onset_evaluable_matches'], 0)

    def test_unknown_never_becomes_negative(self):
        result, sources = fixture(); output = analyze(result, sources)
        self.assertEqual(output['excluded_unknown_clips'], result['excluded_clips'])
        self.assertTrue(all('unknown' not in s['included_clips'] for s in output['scenarios']))

    def test_duplicate_sources_rejected(self):
        result, sources = fixture(); sources.append(copy.deepcopy(sources[0]))
        with self.assertRaisesRegex(ValueError, 'duplicated'): analyze(result, sources)

    def test_changed_aggregate_rejected(self):
        result, sources = fixture(); result['methods'][0]['aggregate']['event_f1'] = .9
        with self.assertRaisesRegex(ValueError, 'reproduce'): analyze(result, sources)

    def test_prediction_scope_mismatch_rejected(self):
        result, sources = fixture(); result['methods'][0]['clips'].pop()
        with self.assertRaisesRegex(ValueError, 'identity'): analyze(result, sources)

    def test_empty_positive_is_undefined_not_perfect(self):
        empty = summarize([])
        self.assertIsNone(empty['target_time_recall'])
        self.assertIsNone(empty['aggregate']['event_f1'])
        self.assertIsNone(empty['aggregate']['onset_mae_s'])

    def test_nonfinite_numbers_not_equal(self):
        self.assertFalse(same_numbers(float('nan'), float('nan')))

    def test_candidate_provenance_not_independent_truth(self):
        with tempfile.TemporaryDirectory() as tmp:
            intake = Path(tmp); labels = dict(label_origin='AI_not_GT', clips=[])
            for ident in NEW_CANDIDATES:
                folder = intake/ident; folder.mkdir()
                write(folder/'source.mp4', dict(fake='synthetic test bytes only'))
                write(folder/'metadata.json', dict(id=ident, license='Creative Commons Attribution',
                    title='fixture', channel='fixture', webpage_url='https://example.invalid/?v='+ident))
                write(folder/'receipt.json', dict(video_id=ident, source_license_signal='Creative Commons Attribution',
                    source_sha256=sha(folder/'source.mp4'), metadata_sha256=sha(folder/'metadata.json')))
                labels['clips'].append(dict(video_id=ident, group='same-session', role='weak_train', start_s=1., end_s=5.))
            source = [dict(id='old', source_group='same-session', source_url='https://example.invalid/?v=old')]
            inventory = candidates(intake, labels, source)
            for row in inventory['sources']:
                self.assertTrue(row['shares_current_source_group'])
                self.assertFalse(row['human_truth_ready'])
                self.assertFalse(row['optimization_approved'])
                self.assertFalse(row['fresh_independent_test_candidate'])
            (intake/NEW_CANDIDATES[0]/'metadata.json').write_bytes(b'{"tampered":true}')
            with self.assertRaisesRegex(ValueError, 'hash differs'): candidates(intake, labels, source)


if __name__ == '__main__': unittest.main()
