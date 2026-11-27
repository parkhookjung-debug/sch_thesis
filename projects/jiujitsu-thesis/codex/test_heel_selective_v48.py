import unittest
import numpy as np
from heel_selective_v48 import (PROTOCOL, confidence, selective_metrics, gated,
    agreement, audit_split, choose_threshold)


class SelectiveTests(unittest.TestCase):
    def test_confidence_ties(self):
        np.testing.assert_array_equal(confidence([[1, 1], [0, 0]]), [.5, .5])

    def test_confidence_extreme_finite(self):
        np.testing.assert_array_equal(confidence([[0, 1000], [1000, 0]]), [1, 1])

    def test_bad_logits(self):
        for a in ([1, 2], [[0, 1, 2]], [[np.nan, 0]]):
            with self.assertRaises(ValueError): confidence(a)

    def test_all_abstain_error_not_zero(self):
        r = selective_metrics([0, 1], [-100, -100])
        self.assertIsNone(r['retained_error']); self.assertEqual(r['coverage'], 0)
        self.assertEqual(r['positive_abstentions'], 1)

    def test_unknown_human_not_negative(self):
        r = selective_metrics([-100, 0, 1], [0, 1, -100])
        self.assertEqual(r['known_centers'], 2); self.assertEqual(r['human_unknown_centers'], 1)
        self.assertEqual(r['retained_false_positive'], 1); self.assertEqual(r['coverage'], .5)

    def test_empty_scope(self):
        r = selective_metrics([], [])
        self.assertIsNone(r['coverage']); self.assertIsNone(r['retained_error'])

    def test_confusion_abstention_column(self):
        r = selective_metrics([0, 0, 0, 1, 1, 1], [0, 1, -100, 0, 1, -100])
        self.assertEqual(r['confusion_truth_rows_prediction_negative_positive_abstain'], [[1, 1, 1], [1, 1, 1]])
        self.assertEqual(r['total_positive_not_automatically_detected'], 2)

    def test_invalid_prediction_rejected(self):
        with self.assertRaises(ValueError): selective_metrics([0], [2])
        with self.assertRaises(ValueError): selective_metrics([0, 1], [0])

    def test_gate_never_changes_class(self):
        a = np.array([[0, 4], [4, 0], [0, .1]])
        p = gated(a, .9)
        np.testing.assert_array_equal(p, [1, 0, -100])

    def test_none_gate_rejects_everything(self):
        np.testing.assert_array_equal(gated([[0, 100]], None), [-100])

    def test_invalid_threshold(self):
        for t in (.2, 1.1, np.nan):
            with self.assertRaises(ValueError): gated([[0, 1]], t)

    def test_agreement_requires_both_and_teacher(self):
        base = np.array([[0, 2], [2, 0], [0, 2]])
        e = np.array([[[0, 2], [0, 2], [2, 0]], [[0, 2], [0, 2], [0, 2]]])
        np.testing.assert_array_equal(agreement(base, e), [1, -100, -100])

    def test_agreement_shape(self):
        with self.assertRaises(ValueError): agreement([[0, 1]], [[[0, 1]]])

    def test_source_split_valid(self):
        u = [dict(domain='BJJ', source_group=g) for g in ('a', 'b')]
        audit_split(u, [0], [1])

    def test_source_split_leakage(self):
        u = [dict(domain='BJJ', source_group='a') for _ in range(2)]
        with self.assertRaises(ValueError): audit_split(u, [0], [1])
        with self.assertRaises(ValueError): audit_split(u, [0], [0])

    def test_aux_split_rejected(self):
        u = [dict(domain='BJJ', source_group='a'), dict(domain='Sambo_auxiliary', source_group='b')]
        with self.assertRaises(ValueError): audit_split(u, [0], [1])

    def test_threshold_fallback_on_bad_inner_sources(self):
        c = [dict(group=g, y=np.zeros(20, dtype=int), logits=np.tile([0, 100], (20, 1))) for g in ('a', 'b')]
        r = choose_threshold(c)
        self.assertIsNone(r['threshold']); self.assertTrue(r['fallback_all_abstain'])

    def test_threshold_selection_uses_only_inner_labels(self):
        c = [dict(group=g, y=np.ones(20, dtype=int), logits=np.tile([0, 2], (20, 1))) for g in ('a', 'b')]
        r = choose_threshold(c)
        self.assertEqual(r['threshold'], .5); self.assertFalse(r['outer_labels_used'])
        self.assertFalse(r['reliability_guarantee'])

    def test_reject_duplicate_inner_sources(self):
        c = [dict(group='a', y=[1], logits=[[0, 1]])] * 2
        with self.assertRaises(ValueError): choose_threshold(c)

    def test_protocol_has_no_promotion(self):
        self.assertFalse(PROTOCOL['promoted_model']); self.assertFalse(PROTOCOL['independent_test'])
        self.assertIsNone(PROTOCOL['guarantee']); self.assertEqual(PROTOCOL['annotation_writes'], 0)


if __name__ == '__main__': unittest.main()
