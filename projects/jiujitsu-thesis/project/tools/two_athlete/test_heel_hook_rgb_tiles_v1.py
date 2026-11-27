import unittest
import numpy as np
from heel_hook_rgb_tiles_v1 import TILES, coverage, select, motion_priority, pooled_features, rgb_schedule


class TileTests(unittest.TestCase):
    def test_schedule_ignores_pose_and_identity(self):
        row = dict(key='a', clip='a', source_group='a', start_s=0, end_s=1.28,
                   targets_s=list(np.arange(16) * .08), native_indices=list(range(16)),
                   rgb_sample_ages_s=[0] * 16, event_labels=None, regions={'pose': 'wrong'})
        original = rgb_schedule(row)
        row['regions'] = {'pose': 'absent', 'identity': 'swapped'}
        self.assertEqual(rgb_schedule(row), original)
        self.assertNotIn('regions', original)

    def test_schedule_rejects_labeled_input(self):
        with self.assertRaises(ValueError):
            rgb_schedule({'event_labels': 'heel_hook'})

    def test_schedule_rejects_duplicate_indices(self):
        with self.assertRaises(ValueError):
            rgb_schedule({'event_labels': None, 'native_indices': [0] * 16})

    def test_full_geometric_coverage(self):
        self.assertTrue(np.all(coverage() >= 1))

    def test_fixed_dimensions(self):
        self.assertEqual(len(TILES), 6)
        self.assertTrue(all((b[2] - b[0], b[3] - b[1]) == (320, 240) for b in TILES))

    def test_bad_bounds(self):
        with self.assertRaises(ValueError):
            coverage([[-1, 0, 20, 20]])

    def test_weak_motion_retains_all(self):
        result = select(np.zeros(6))
        self.assertEqual(result['selected'], list(range(6)))
        self.assertEqual(result['reason'], 'weak_motion')

    def test_flat_motion_retains_all(self):
        self.assertEqual(select([1] * 6)['reason'], 'spatial_priority_uninformative')

    def test_transition_retains_all(self):
        self.assertEqual(select([1, 2, 3, 4, 5, 6], 36)['selected'], list(range(6)))

    def test_top_two_no_labels(self):
        result = select([0, 1, 2, 3, 4, 5])
        self.assertEqual(result['selected'], [5, 4])
        self.assertAlmostEqual(sum(result['weights']), 1)
        self.assertIsNone(result['semantic_event'])
        self.assertFalse(result['identity_verified'])

    def test_tie_break(self):
        self.assertEqual(select([2, 2, 1, 0, 0, 0])['selected'], [0, 1])

    def test_invalid_scores(self):
        for scores in ([1], [1, 2, 3, 4, 5, float('nan')], [-1, 0, 0, 0, 0, 0]):
            with self.assertRaises(ValueError):
                select(scores)

    def test_invalid_change(self):
        with self.assertRaises(ValueError):
            select([1] * 6, float('inf'))

    def test_static_rgb(self):
        result = motion_priority(np.zeros((16, 360, 640, 3), np.uint8))
        self.assertEqual(result['status'], 'all_tile_fallback')
        self.assertFalse(result['pose_used'])
        self.assertFalse(result['semantic_grip'])

    def test_bad_rgb_shape(self):
        with self.assertRaises(ValueError):
            motion_priority(np.zeros((15, 360, 640, 3), np.uint8))

    def test_bad_rgb_dtype(self):
        with self.assertRaises(ValueError):
            motion_priority(np.zeros((16, 360, 640, 3), float))

    def test_motion_rgb_immutable(self):
        frames = np.zeros((16, 360, 640, 3), np.uint8)
        original = frames.copy()
        motion_priority(frames)
        np.testing.assert_array_equal(frames, original)

    def test_pool_normalized(self):
        features = np.ones((6, 512), np.float32)
        self.assertAlmostEqual(float(np.linalg.norm(pooled_features(features, [1 / 6] * 6))), 1, places=6)

    def test_pool_zero_weight_ignored(self):
        features = np.ones((6, 512), np.float32)
        a = pooled_features(features, [1, 0, 0, 0, 0, 0])
        features[1:] *= -1
        np.testing.assert_array_equal(a, pooled_features(features, [1, 0, 0, 0, 0, 0]))

    def test_bad_pool_weights(self):
        with self.assertRaises(ValueError):
            pooled_features(np.ones((6, 512)), [1] * 6)

    def test_bad_pool_features(self):
        with self.assertRaises(ValueError):
            pooled_features(np.zeros((6, 512)), [1 / 6] * 6)


if __name__ == '__main__':
    unittest.main()
