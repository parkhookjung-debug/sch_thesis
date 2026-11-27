import tempfile
import unittest
from pathlib import Path

import numpy as np

from recovery_probe import atomic_json, digest
from wholebody_rotation_probe import candidates, restore_points, rotate_box, verify_run


class RotationTests(unittest.TestCase):
    def test_pixel_mapping_matches_np_rot90(self):
        original = np.arange(35).reshape(5, 7)
        for k in range(4):
            rotated = np.rot90(original, k)
            for y, x in np.ndindex(rotated.shape):
                ox, oy = restore_points(np.array([x, y]), k, 7, 5)
                self.assertEqual(rotated[y, x], original[oy, ox])

    def test_full_frame_boxes(self):
        for k in range(4):
            self.assertEqual(rotate_box([0, 0, 7, 5], k, 7, 5), [0, 0, 5, 7] if k % 2 else [0, 0, 7, 5])

    def test_box_mapping_matches_rotated_crop(self):
        mask = np.zeros((5, 7), dtype=bool)
        mask[1:4, 2:6] = True
        for k in range(4):
            x1, y1, x2, y2 = rotate_box([2, 1, 6, 4], k, 7, 5)
            rotated = np.rot90(mask, k)
            self.assertTrue(rotated[y1:y2, x1:x2].all())
            self.assertEqual((x2-x1)*(y2-y1), int(mask.sum()))

    def test_round_trip_continuous_points(self):
        points = np.array([[2.2, 1.7], [9.0, -1.2]])
        for k in range(4):
            w, h = (5, 7) if k % 2 else (7, 5)
            rotated = restore_points(points, (4-k) % 4, w, h)
            np.testing.assert_allclose(restore_points(rotated, k, 7, 5), points)

    def test_invalid_rotation_box_and_points(self):
        for k in (-1, 4, True):
            with self.assertRaises(ValueError):
                rotate_box([0, 0, 1, 1], k, 7, 5)
        with self.assertRaises(ValueError):
            rotate_box([0, 0, 8, 5], 0, 7, 5)
        for p in (np.ones((2, 3)), np.array([np.nan, 1])):
            with self.assertRaises(ValueError):
                restore_points(p, 0, 7, 5)

    def test_no_identity_or_measurement_approval(self):
        xy, scores = np.ones((2, 133, 2)), np.full((2, 133), 1.2)
        rows = candidates(xy, scores, 7, 5)
        for row in rows:
            self.assertIsNone(row["athlete_id"])
            self.assertIsNone(row["joint_measurements"])
            self.assertFalse(row["identity_verified"])
            self.assertEqual(row["lower_limb_candidates"]["left_knee"]["model_score"], 1.2)

    def test_labels_preserved_after_rotation(self):
        xy = np.zeros((2, 133, 2))
        xy[:, :, 0] = np.arange(133)
        rows = candidates(restore_points(xy, 2, 200, 100), np.ones((2, 133)), 200, 100)
        self.assertEqual(rows[0]["lower_limb_candidates"]["left_knee"]["raw_xy"], [186.0, 99.0])
        self.assertEqual(rows[0]["lower_limb_candidates"]["right_knee"]["raw_xy"], [185.0, 99.0])

    def test_out_of_frame_retained_but_not_candidate(self):
        rows = candidates(np.full((2, 133, 2), -4), np.ones((2, 133)), 7, 5)
        point = rows[0]["lower_limb_candidates"]["left_knee"]
        self.assertIsNone(point["candidate_xy"])
        self.assertEqual(point["raw_xy"], [-4.0, -4.0])

    def test_prediction_shape_rejected(self):
        with self.assertRaises(ValueError):
            candidates(np.zeros((1, 133, 2)), np.ones((1, 133)), 7, 5)

    def test_snapshot_and_output_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            atomic_json(root / "artifact.json", {})
            atomic_json(root / "frame_00030.json", {"files": {"artifact.json": digest(root / "artifact.json")}})
            checkpoint = {"completed": {"30": "unused"}, "provenance": {"code_hashes": {"wholebody_rotation_probe.py": "missing"}}}
            with self.assertRaisesRegex(ValueError, "Missing code snapshot"):
                verify_run(root, checkpoint)
            checkpoint["provenance"]["code_hashes"] = {}
            verify_run(root, checkpoint)
            atomic_json(root / "artifact.json", {"changed": True})
            with self.assertRaisesRegex(ValueError, "Generated file changed"):
                verify_run(root, checkpoint)


if __name__ == "__main__":
    unittest.main()
