import unittest
import numpy as np
from heel_hook_event_learning_v1 import targets, counts, validate_split, interval_iou, event_metrics, safe_notifications, blockers


def annotation(**extra):
    return dict(event='visual_tap', state='positive', start_s=.4, end_s=.8,
                label_origin='human_event_verified', adjudicated=True, **extra)


class LearningTests(unittest.TestCase):
    def test_all_unknown_not_negative(self):
        result = targets([.5, 1.5], 2, [])
        self.assertFalse(result['mask'].any())
        self.assertEqual(counts(result['values'], result['mask'])['visual_tap']['unknown'], 2)

    def test_positive_does_not_require_grip(self):
        result = targets([.5], 1, [annotation()])
        self.assertTrue(result['mask'][0, 2])
        self.assertFalse(result['mask'][0, 1])

    def test_negative_explicit(self):
        row = annotation()
        row['state'] = 'negative'
        result = targets([.5], 1, [row])
        self.assertEqual(result['values'][0, 2], 0)
        self.assertTrue(result['mask'][0, 2])

    def test_short_tap_not_sampled_reported(self):
        row = annotation()
        row['start_s'], row['end_s'] = .1, .2
        self.assertEqual(len(targets([.5], 1, [row])['unsampled_positive_events']), 1)

    def test_setup_is_not_grip(self):
        row = annotation()
        row['event'] = 'heel_hook_setup_visible'
        with self.assertRaises(ValueError):
            targets([.5], 1, [row])

    def test_pseudo_not_ground_truth(self):
        row = annotation()
        row['label_origin'] = 'AI_pseudo'
        with self.assertRaises(ValueError):
            targets([.5], 1, [row])

    def test_unadjudicated_not_ground_truth(self):
        row = annotation()
        row['adjudicated'] = False
        with self.assertRaises(ValueError):
            targets([.5], 1, [row])

    def test_unknown_never_supervises(self):
        row = annotation()
        row['state'] = 'unknown'
        self.assertFalse(targets([.5], 1, [row])['mask'].any())

    def test_overlapping_labels_rejected(self):
        with self.assertRaises(ValueError):
            targets([.5], 1, [annotation(), annotation()])

    def test_out_of_clip_rejected(self):
        with self.assertRaises(ValueError):
            targets([1.5], 1, [])

    def test_athlete_leakage(self):
        with self.assertRaises(ValueError):
            validate_split([dict(split='train', connected_groups=['athlete:A']),
                            dict(split='validation', connected_groups=['athlete:A'])])

    def test_developed_clip_cannot_be_test(self):
        with self.assertRaises(ValueError):
            validate_split([dict(split='test', connected_groups=['bout:A'], development_used=True)])

    def test_no_split_assigned_is_not_training(self):
        c = {e: dict(positive=0, negative=0, unknown=1) for e in
             ('heel_hook_entry', 'heel_hook_grip_visible', 'visual_tap', 'release_or_stoppage')}
        self.assertFalse(blockers([], c)['ready'])

    def test_iou(self):
        self.assertAlmostEqual(interval_iou([0, 2], [1, 3]), 1 / 3)

    def test_no_reference_no_accuracy(self):
        self.assertIsNone(event_metrics([], None, 1)['f1'])

    def test_duplicate_predictions_do_not_double_match(self):
        row = dict(event='visual_tap', start_s=0, end_s=1)
        result = event_metrics([row, row], [row], 1)
        self.assertEqual((result['tp'], result['fp'], result['fn']), (1, 1, 0))

    def test_no_ground_truth_positive_recall_undefined(self):
        self.assertIsNone(event_metrics([], [], 1)['recall'])

    def test_wrong_event_not_matched(self):
        result = event_metrics([dict(event='visual_tap', start_s=0, end_s=1)],
                               [dict(event='heel_hook_grip_visible', start_s=0, end_s=1)], 1)
        self.assertEqual(result['tp'], 0)

    def test_untrained_even_high_confidence_abstains(self):
        self.assertEqual(safe_notifications(np.ones((3, 4)))['notifications'], [])


if __name__ == '__main__':
    unittest.main()
