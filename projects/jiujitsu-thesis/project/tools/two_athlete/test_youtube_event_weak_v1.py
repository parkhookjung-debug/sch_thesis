import unittest
from pathlib import Path
import numpy as np
from heel_setup_geometry_probe_v1 import read
from youtube_event_weak_v1 import weak_targets, verify_groups


class WeakTests(unittest.TestCase):
    def setUp(self):
        self.labels = read(Path(__file__).with_name('youtube_event_weak_labels_v1.json'))

    def test_train_group_repetitions_kept_together(self):
        groups = verify_groups(self.labels['clips'])
        self.assertEqual(groups['strong_for_life_demo_OB5Z'], 'weak_train')

    def test_explicit_positive_negative_unknown(self):
        values, weights = weak_targets([8., 11.5, 13.5], self.labels['clips'][0], self.labels)
        self.assertEqual(values[:, 1].tolist(), [0, 0, 1])
        self.assertEqual((weights[:, 1] > 0).tolist(), [True, False, True])

    def test_tap_not_labeled(self):
        _, weights = weak_targets([8., 13.5], self.labels['clips'][0], self.labels)
        self.assertFalse(weights[:, 2].any())

    def test_probe_not_negative(self):
        _, weights = weak_targets([1., 2.], self.labels['clips'][2], self.labels)
        self.assertFalse(weights.any())

    def test_never_independent_ground_truth(self):
        self.labels['independent_ground_truth'] = True
        with self.assertRaises(ValueError):
            weak_targets([8.], self.labels['clips'][0], self.labels)

    def test_source_leakage(self):
        clips = [dict(group='a', role='weak_train'), dict(group='a', role='unlabeled_development_probe')]
        with self.assertRaises(ValueError):
            verify_groups(clips)

    def test_no_test_role(self):
        with self.assertRaises(ValueError):
            verify_groups([dict(group='a', role='test')])

    def test_weight_not_confidence(self):
        self.labels['weak_weight'] = 1
        with self.assertRaises(ValueError):
            weak_targets([8.], self.labels['clips'][0], self.labels)


if __name__ == '__main__':
    unittest.main()
