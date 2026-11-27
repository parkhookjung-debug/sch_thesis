import copy
import unittest

import numpy as np

from maskpose_probe import body_candidates, label_masks, polygon_masks


class MaskPoseTests(unittest.TestCase):
    def setUp(self):
        self.frame = {"athletes": [{"target_athlete_id": t, "polygons": [[[1, 1], [6, 1], [6, 6], [1, 6]]]} for t in ("A", "B")]}

    def test_regions_binary_and_ordered(self):
        masks = polygon_masks(self.frame, 10, 8)
        self.assertEqual(masks.shape, (2, 8, 10))
        self.assertEqual(set(np.unique(masks)), {0, 1})
        self.assertEqual(int(masks[0].sum()), 36)

    def test_no_forced_nonoverlap(self):
        masks = polygon_masks(self.frame, 10, 8)
        self.assertTrue(np.array_equal(masks[0], masks[1]))

    def test_invalid_polygons_rejected(self):
        for polygon in ([[0, 0], [1, 1]], [[-1, 0], [4, 1], [4, 4]], [[0.2, 0], [4, 1], [4, 4]], [[0, 0], [10, 1], [4, 4]]):
            frame = copy.deepcopy(self.frame)
            frame["athletes"][0]["polygons"] = [polygon]
            with self.assertRaises(ValueError):
                polygon_masks(frame, 10, 8)

    def test_swapped_targets_rejected(self):
        self.frame["athletes"].reverse()
        with self.assertRaises(ValueError):
            polygon_masks(self.frame, 10, 8)

    def test_sam_labels_and_empty_mask(self):
        labels = np.zeros((10, 10), dtype=np.uint8)
        labels[:5, :5], labels[5:, 5:] = 1, 2
        masks = label_masks(labels, 10, 10)
        self.assertEqual([int(m.sum()) for m in masks], [25, 25])
        labels[labels == 2] = 0
        with self.assertRaisesRegex(ValueError, "Empty SAM"):
            label_masks(labels, 10, 10)

    def test_sam_unknown_labels_rejected(self):
        with self.assertRaises(ValueError):
            label_masks(np.full((10, 10), 3), 10, 10)

    def test_body23_is_not_wholebody23(self):
        rows = body_candidates(np.ones((2, 23, 2)), np.ones((2, 23)), 10, 10)
        for row in rows:
            self.assertIsNone(row["foot_candidates"])
            self.assertIsNone(row["joint_measurements"])
            self.assertIsNone(row["athlete_id"])
            self.assertFalse(row["identity_verified"])
            self.assertEqual(len(row["body_candidates"]), 6)

    def test_raw_score_and_outside_coordinates_preserved(self):
        rows = body_candidates(np.full((2, 23, 2), -2), np.full((2, 23), 1.8), 10, 10)
        point = rows[0]["body_candidates"]["left_knee"]
        self.assertEqual(point["raw_xy"], [-2., -2.])
        self.assertEqual(point["model_score"], 1.8)
        self.assertIsNone(point["candidate_xy"])

    def test_wrong_shape_and_nonfinite_rejected(self):
        for xy in (np.ones((2, 133, 2)), np.full((2, 23, 2), np.nan)):
            with self.assertRaises(ValueError):
                body_candidates(xy, np.ones((2, 23)), 10, 10)


if __name__ == "__main__":
    unittest.main()
