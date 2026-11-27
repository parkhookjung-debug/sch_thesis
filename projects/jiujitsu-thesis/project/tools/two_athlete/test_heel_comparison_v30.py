import copy
import unittest
import numpy as np

from heel_comparison_core_v30 import ARMS, features_for_arms, targets_for_units, folds_for_units, fit_head, window_metrics, prediction_intervals, aggregate_clips
from heel_interval_v26 import blank, packet_id
from heel_interval_metrics_v26 import measure


def units(n=3):
    return [dict(key=str(i), clip='case', source_group='g'+str(i), frame_rows=list(range(i*16, (i+1)*16)),
        center_frame_row=i*16+8, start_s=float(i), end_s=float(i+1), reference_time_s=i+.5) for i in range(n)]


def packet_review():
    p = dict(clips=[dict(id='case', duration_s=3., draft_segments=[dict(id='a', start_s=0., end_s=3.)])], frames=[], media={})
    p['packet_id'] = packet_id(p); r = blank(p, '1'); r.update(submitted=True, reviewer_name='UNIT_TEST_ONLY')
    r['clips']['case'] = dict(scene='two_target_athletes', events=[], events_status='not_reviewed', segments=[
        dict(id='a', start_s=0., end_s=1., label='entanglement', reviewed=True, evidence=[]),
        dict(id='b', start_s=1., end_s=2., label='heel_control_visible', reviewed=True, evidence=['heel_control', 'leg_control']),
        dict(id='c', start_s=2., end_s=3., label='unassessable', reviewed=True, evidence=[])])
    return p, r


class FeatureTests(unittest.TestCase):
    def test_same_feature_dimension_for_both_arms(self):
        a = features_for_arms(np.ones((48, 512), np.float32), units())
        self.assertEqual(a['single_frame'].shape, (3, 512)); self.assertEqual(a['temporal_mean'].shape, (3, 512))
    def test_mean_does_not_claim_order_sensitivity(self):
        rows = units(); x = np.arange(48*512, dtype=np.float32).reshape(48, 512)
        before = features_for_arms(x, rows); changed = copy.deepcopy(rows)
        for row in changed:
            row['frame_rows'].reverse(); row['center_frame_row'] = row['frame_rows'][8]
        after = features_for_arms(x, changed)
        np.testing.assert_allclose(before['temporal_mean'], after['temporal_mean'])
        self.assertFalse(np.array_equal(before['single_frame'], after['single_frame']))
    def test_center_not_in_shared_schedule_rejected(self):
        rows = units(); rows[0]['center_frame_row'] = 0
        with self.assertRaises(ValueError): features_for_arms(np.ones((48, 512)), rows)
    def test_nan_feature_rejected(self):
        x = np.ones((48, 512)); x[0, 0] = np.nan
        with self.assertRaises(ValueError): features_for_arms(x, units())
    def test_missing_frame_rejected(self):
        with self.assertRaises(ValueError): features_for_arms(np.ones((47, 512)), units())


class TargetTests(unittest.TestCase):
    def test_unknown_not_negative(self):
        p, r = packet_review(); np.testing.assert_array_equal(targets_for_units(p, r, units()), [0, 1, -100])
    def test_unsubmitted_review_ignored(self):
        p, r = packet_review(); r['submitted'] = False
        np.testing.assert_array_equal(targets_for_units(p, r, units()), [-100, -100, -100])
    def test_actual_frame_clock_used_not_nominal_window_center(self):
        p, r = packet_review(); rows = units(); rows[0]['reference_time_s'] = 1.01; rows[0]['center_s'] = .5
        self.assertEqual(targets_for_units(p, r, rows)[0], 1)
    def test_qa_provenance_rejected(self):
        p, r = packet_review(); r['qa_fixture'] = True
        with self.assertRaises(ValueError): targets_for_units(p, r, units())
    def test_group_split_has_no_original_source_overlap(self):
        rows = units(6)
        for i, row in enumerate(rows): row['source_group'] = 'g'+str(i//2)
        folds = folds_for_units(rows, np.array([0, 1, 0, 1, 0, 1]))
        for fold in folds:
            self.assertFalse(fold['blockers'])
            self.assertTrue(all(rows[i]['source_group'] != fold['group'] for i in fold['train']))
            self.assertTrue(all(rows[i]['source_group'] == fold['group'] for i in fold['held']))
    def test_missing_training_positives_explicitly_blocked(self):
        folds = folds_for_units(units(), np.array([0, 0, 0]))
        self.assertTrue(all('no_known_heel_control_training_examples' in f['blockers'] for f in folds))
    def test_unknown_held_group_not_silently_evaluated(self):
        folds = folds_for_units(units(), np.array([0, 1, -100]))
        self.assertIn('no_known_held_group_examples', folds[-1]['blockers'])


class HeadTests(unittest.TestCase):
    def data(self):
        x = np.zeros((6, 512), np.float32); y = np.array([0, 1, 2, 0, 1, 2])
        x[np.arange(6), y] = 1.; return x, y
    def test_real_optimizer_runs_only_on_synthetic_unit_fixture(self):
        x, y = self.data(); fit = fit_head(x, y, x, 2701, steps=10)
        self.assertEqual(fit['steps'], 10); self.assertEqual(fit['parameters'], 1539)
        self.assertLess(fit['final_loss'], fit['initial_loss'])
    def test_paired_initialization_and_equal_inputs_match(self):
        x, y = self.data(); a = fit_head(x, y, x, 2701, steps=2); b = fit_head(x, y, x, 2701, steps=2)
        self.assertEqual(a['initial_sha256'], b['initial_sha256']); np.testing.assert_array_equal(a['logits'], b['logits'])
    def test_unknown_targets_never_train_as_negative(self):
        x, y = self.data(); y[0] = -100
        with self.assertRaises(ValueError): fit_head(x, y, x, 2701, steps=1)
    def test_no_training_targets_rejected(self):
        with self.assertRaises(ValueError): fit_head(np.zeros((0, 512)), np.array([], dtype=np.int64), np.zeros((1, 512)), 1)
    def test_nonfinite_learning_rate_rejected(self):
        x, y = self.data()
        with self.assertRaises(ValueError): fit_head(x, y, x, 1, lr=np.nan)
    def test_nonfinite_weight_decay_rejected(self):
        x, y = self.data()
        with self.assertRaises(ValueError): fit_head(x, y, x, 1, weight_decay=np.nan)


class MetricTests(unittest.TestCase):
    def test_unknown_windows_not_counted_as_negatives(self):
        a = window_metrics(np.array([0, 1, -100]), np.array([0, 1, 2]))
        self.assertEqual(a['known_centers'], 2); self.assertEqual(a['ignored_centers'], 1)
        self.assertEqual(a['class_f1']['other_or_none'], None)
    def test_no_known_windows_not_perfect_accuracy(self):
        a = window_metrics(np.array([-100]), np.array([0])); self.assertIsNone(a['accuracy'])
    def test_adjacent_equal_predictions_merge(self):
        a = prediction_intervals(units(), [1, 1, 1], 3.)
        self.assertEqual(a, [dict(start_s=0., end_s=3., label='heel_control_visible')])
    def test_single_window_supported(self):
        a = prediction_intervals(units(1), [1], 1.); self.assertEqual(a[0]['end_s'], 1.)
    def test_duplicate_center_rejected(self):
        rows = units(); rows[1]['reference_time_s'] = .5
        with self.assertRaises(ValueError): prediction_intervals(rows, [0, 1, 2], 3.)
    def test_feature_gap_does_not_invent_prediction(self):
        rows = units(); rows[1]['start_s'] = 1.1
        with self.assertRaises(ValueError): prediction_intervals(rows, [0, 1, 2], 3.)
    def test_missed_positive_remains_in_event_denominator(self):
        gt = [dict(start_s=0., end_s=3., label='heel_control_visible')]
        a = measure(gt, prediction_intervals(units(), [0, 0, 0], 3.), 3.)
        self.assertEqual(a['events']['fn'], 1); self.assertEqual(a['events']['f1'], 0)
    def test_aggregate_does_not_report_no_events_as_perfect_f1(self):
        a = aggregate_clips([]); self.assertIsNone(a['event_f1']); self.assertIsNone(a['onset_mae_s'])
    def test_aggregate_false_positive_denominator_excludes_unknown_clips(self):
        known = measure([dict(start_s=0., end_s=3., label='other_or_none')],
            [dict(start_s=0., end_s=3., label='heel_control_visible')], 3.)
        unknown = measure([dict(start_s=0., end_s=3., label='unassessable')], [], 3.)
        a = aggregate_clips([dict(duration_s=3., metrics=known), dict(duration_s=3., metrics=unknown)])
        self.assertEqual(a['false_positive_events_per_minute'], 20.)
        self.assertEqual(a['excluded_incomplete_event_clips'], 1)


if __name__ == '__main__': unittest.main()
