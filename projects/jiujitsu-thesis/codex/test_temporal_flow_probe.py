import json
import unittest

import cv2
import numpy as np

from temporal_flow_probe import propagate, seed_points


class FlowTests(unittest.TestCase):
    def fixture(self):
        rng = np.random.default_rng(8)
        frame = rng.integers(0, 256, (128, 192), dtype=np.uint8)
        labels = np.zeros_like(frame)
        labels[20:108, 20:85] = 1
        labels[20:108, 105:170] = 2
        return frame, labels

    def test_duplicates_do_not_create_new_points(self):
        frame, labels = self.fixture()
        tracks = seed_points(frame, labels)
        output, duplicate = propagate(frame, frame.copy(), tracks)
        self.assertTrue(duplicate)
        self.assertEqual(output, tracks)

    def test_small_translation_survives_without_relabeling(self):
        frame, labels = self.fixture()
        tracks = seed_points(frame, labels)
        shifted = cv2.warpAffine(frame, np.float32([[1, 0, 2], [0, 1, 1]]), (192,128))
        output, duplicate = propagate(frame, shifted, tracks)
        self.assertFalse(duplicate)
        self.assertGreater(len(output), 10)
        original = {p["point_id"]: p for p in tracks}
        for point in output:
            old = original[point["point_id"]]
            self.assertEqual(point["seed_athlete_id"], old["seed_athlete_id"])
            np.testing.assert_allclose(np.subtract(point["xy"], old["xy"]), [2,1], atol=.4)

    def test_serialized_resume_matches_direct_step(self):
        frame, labels = self.fixture()
        tracks = seed_points(frame, labels)
        second = cv2.warpAffine(frame, np.float32([[1,0,1],[0,1,1]]), (192,128))
        third = cv2.warpAffine(frame, np.float32([[1,0,2],[0,1,2]]), (192,128))
        first_result, _ = propagate(frame, second, tracks)
        direct, _ = propagate(second, third, first_result)
        resumed, _ = propagate(second, third, json.loads(json.dumps(first_result)))
        self.assertEqual(direct, resumed)

    def test_empty_tracks_never_reseed(self):
        frame, _ = self.fixture()
        output, _ = propagate(frame, np.zeros_like(frame), [])
        self.assertEqual(output, [])

    def test_mismatched_images_rejected(self):
        frame, _ = self.fixture()
        with self.assertRaises(ValueError): propagate(frame, frame[:20], [])


if __name__ == "__main__":
    unittest.main()
