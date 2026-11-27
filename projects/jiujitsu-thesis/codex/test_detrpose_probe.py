import unittest
import numpy as np
from detrpose_probe import decode


class DecodeTests(unittest.TestCase):
    def arrays(self):
        return np.array([.8, .5, .2]), np.zeros(3), np.arange(102).reshape(3, 17, 2).astype(float)

    def test_threshold_is_strict(self):
        self.assertEqual([r['candidate_id'] for r in decode(*self.arrays(), [0, 0])], [0])

    def test_offset_and_no_mutation(self):
        scores, labels, xy = self.arrays()
        old = xy.copy()
        rows = decode(scores, labels, xy, [30, 40])
        np.testing.assert_equal(rows[0]['raw_xy'], old[0] + [30, 40])
        np.testing.assert_equal(xy, old)

    def test_empty(self):
        self.assertEqual(decode(np.zeros(0), np.zeros(0), np.zeros((0, 17, 2)), [0, 0]), [])

    def test_no_joint_confidence_or_identity_invention(self):
        row = decode(*self.arrays(), [0, 0])[0]
        self.assertIsNone(row['raw_keypoint_scores'])
        self.assertIsNone(row['athlete_id'])
        self.assertIsNone(row['joint_measurements'])
        self.assertFalse(row['identity_verified'])

    def test_reject_shape(self):
        s, l, xy = self.arrays()
        with self.assertRaises(ValueError):
            decode(s, l, xy[:, :14], [0, 0])

    def test_reject_nonfinite(self):
        s, l, xy = self.arrays()
        xy[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            decode(s, l, xy, [0, 0])

    def test_reject_wrong_class(self):
        s, l, xy = self.arrays()
        l[0] = 2
        with self.assertRaises(ValueError):
            decode(s, l, xy, [0, 0])

    def test_preserves_official_class_one(self):
        s, l, xy = self.arrays()
        l[0] = 1
        self.assertEqual(decode(s, l, xy, [0, 0])[0]['class_label'], 1)

    def test_reject_offset(self):
        with self.assertRaises(ValueError):
            decode(*self.arrays(), [0, 0, 0])

    def test_reject_nonprobability(self):
        s, l, xy = self.arrays()
        s[0] = 8
        with self.assertRaises(ValueError):
            decode(s, l, xy, [0, 0])


if __name__ == '__main__':
    unittest.main()
