import unittest
from pathlib import Path
import numpy as np
from heel_setup_geometry_probe_v1 import read
from youtube_event_diversity_v2 import training_groups, folds, weak_diagnostic
from youtube_event_weak_v1 import weak_targets


class DiversityTests(unittest.TestCase):
    def setUp(self):
        self.labels = read(Path(__file__).with_name('youtube_event_weak_labels_v2.json'))

    def test_two_training_groups(self):
        self.assertEqual(len(training_groups(self.labels['clips'])), 2)

    def test_same_battle_session_fold(self):
        clips = [c for c in self.labels['clips'] if c['video_id'] in ('NltrDyH8PLQ', 'ezlxJG2AA4E')]
        self.assertEqual(len({c['group'] for c in clips}), 1)

    def test_no_fold_exposes_held_source(self):
        for fold in folds(self.labels['clips'])[:-1]:
            self.assertNotIn(fold['held_group'], fold['train_groups'])

    def test_video_cannot_be_separated(self):
        clips = [dict(c) for c in self.labels['clips']]
        clips[1]['group'] = 'other'
        with self.assertRaises(ValueError):
            training_groups(clips)

    def test_probes_remain_unknown(self):
        for clip in self.labels['clips']:
            if clip['role'] != 'weak_train':
                _, weights = weak_targets([clip['start_s'] + 1], clip, self.labels)
                self.assertFalse(weights.any())

    def test_no_tap_labels(self):
        for clip in self.labels['clips']:
            _, weights = weak_targets([clip['start_s'] + 1], clip, self.labels)
            self.assertFalse(weights[:, [0, 2, 3]].any())

    def test_unknown_not_negative_metric(self):
        result = weak_diagnostic([.99], [0], [0])
        self.assertIsNone(result['weak_label_BCE'])
        self.assertIsNone(result['independent_accuracy'])

    def test_weak_metric_is_named_not_accuracy(self):
        result = weak_diagnostic([.9, .1, .99], [1, 0, 0], [.35, .35, 0])
        self.assertAlmostEqual(result['weak_label_BCE'], -np.log(.9))
        self.assertEqual(result['observed_weak_windows'], 2)
        self.assertIsNone(result['independent_accuracy'])


if __name__ == '__main__':
    unittest.main()
