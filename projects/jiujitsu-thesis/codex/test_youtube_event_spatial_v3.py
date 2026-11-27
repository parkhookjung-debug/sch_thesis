import unittest
import numpy as np
from youtube_event_spatial_v3 import FINE_TILES, fine_coverage, priority


class SpatialTests(unittest.TestCase):
    def test_twenty_small_tiles(self):
        self.assertEqual(len(FINE_TILES), 20)
        self.assertTrue(all(x2 - x1 == 160 and y2 - y1 == 120 for x1, y1, x2, y2 in FINE_TILES))

    def test_coverage_and_overlap(self):
        coverage = fine_coverage()
        self.assertTrue((coverage >= 1).all())
        self.assertGreater(int(coverage.max()), 1)

    def test_uniform_not_localization(self):
        result = priority([1/20] * 20)
        self.assertFalse(result['priority_distinct'])
        self.assertFalse(result['hand_or_heel_localization_verified'])
        self.assertIsNone(result['semantic_grip'])

    def test_distinct_is_only_priority(self):
        result = priority([.3] + [.7/19] * 19)
        self.assertTrue(result['priority_distinct'])
        self.assertFalse(result['hand_or_heel_localization_verified'])

    def test_invalid_attention_refused(self):
        for weights in ([1/12]*12, [0]*20, [np.nan]*20, [-.1] + [1.1/19]*19):
            with self.assertRaises(ValueError):
                priority(weights)


if __name__ == '__main__':
    unittest.main()
