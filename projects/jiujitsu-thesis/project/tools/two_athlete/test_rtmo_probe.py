import unittest
import numpy as np

from rtmo_probe import decode, pair_roi


class RtmoProbeTests(unittest.TestCase):
    def fixture(self):
        dets = np.array([[[10, 20, 30, 40, .9], [50, 60, 70, 80, .8]]], dtype=np.float32)
        poses = np.zeros((1, 2, 17, 3), dtype=np.float32)
        poses[0, :, :, :2] = [10, 20]
        poses[0, :, :, 2] = .6
        return [dets, poses]

    def all_keep(self, boxes, scores, **kwargs):
        return None, np.arange(len(boxes))

    def test_pair_roi_clipped_and_shared(self):
        self.assertEqual(pair_roi([[0, 10, 30, 40], [40, 50, 100, 90]], 100, 100), [0, 0, 100, 100])

    def test_invalid_roi_rejected(self):
        for boxes in ([], [[0, 0, 0, 1], [0, 0, 1, 1]], [[0, 0, 200, 30], [0, 0, 1, 1]]):
            with self.subTest(boxes=boxes), self.assertRaises(ValueError):
                pair_roi(boxes, 100, 100)

    def test_coordinates_restored_and_input_unchanged(self):
        raw = self.fixture()
        original = [v.copy() for v in raw]
        result = decode(raw, .5, [100, 200], self.all_keep)
        self.assertEqual(result[0]['box_xyxy'], [120, 240, 160, 280])
        self.assertEqual(result[0]['raw_xy'][0], [120, 240])
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(raw, original)))

    def test_no_fake_pose_when_nms_empty(self):
        self.assertEqual(decode(self.fixture(), 1, [0, 0], lambda *a, **k: (None, None)), [])

    def test_empty_graph_output(self):
        self.assertEqual(decode([np.empty((1, 0, 5)), np.empty((1, 0, 17, 3))], 1, [0, 0], self.all_keep), [])

    def test_original_nms_index_kept(self):
        result = decode(self.fixture(), 1, [0, 0], lambda *a, **k: (None, [1]))
        self.assertEqual(result[0]['candidate_id'], 1)
        self.assertEqual(result[0]['box_xyxy'], [50, 60, 70, 80])

    def test_unverified_no_athlete_assignment(self):
        for row in decode(self.fixture(), 1, [0, 0], self.all_keep):
            self.assertIsNone(row['athlete_id'])
            self.assertFalse(row['identity_verified'])
            self.assertIsNone(row['joint_measurements'])

    def test_nonfinite_rejected(self):
        for slot in (0, 1):
            raw = self.fixture()
            raw[slot].flat[0] = np.nan
            with self.assertRaises(ValueError):
                decode(raw, 1, [0, 0], self.all_keep)

    def test_wrong_shapes_rejected(self):
        with self.assertRaises(ValueError):
            decode([np.zeros((1, 1, 5)), np.zeros((1, 2, 17, 3))], 1, [0, 0], self.all_keep)

    def test_ratio_rejected(self):
        for ratio in (0, -1, np.nan):
            with self.subTest(ratio=ratio), self.assertRaises(ValueError):
                decode(self.fixture(), ratio, [0, 0], self.all_keep)


if __name__ == '__main__':
    unittest.main()
