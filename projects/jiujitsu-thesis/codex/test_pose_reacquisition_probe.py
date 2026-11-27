import tempfile
import unittest
from pathlib import Path

from pose_reacquisition_probe import candidate, map_point, validate_roi, validate_saved
from recovery_probe import atomic_json, digest, pending_frames


class PoseReacquisitionTests(unittest.TestCase):
    def test_offset_maps_to_original_pixels(self):
        point = map_point([10, 20, .9], [240, 0, 1180, 720], 1280, 720)
        self.assertEqual(point["xy"], [250, 20])
        self.assertFalse(point["measurement_eligible"])

    def test_invalid_points_are_not_clamped_or_offset_into_frame(self):
        for point in ([0, 0, 0], [-1, 20, .9], [940, 20, .9], [10, 720, .9]):
            self.assertIsNone(map_point(point, [240, 0, 1180, 720], 1280, 720)["xy"])

    def test_bad_roi_and_scores_rejected(self):
        with self.assertRaises(ValueError):
            validate_roi([0, 0, 1281, 720], 1280, 720)
        with self.assertRaises(ValueError):
            map_point([1, 2, float("nan")], [0, 0, 10, 10], 10, 10)
        with self.assertRaises(ValueError):
            map_point([1, 2, 1.1], [0, 0, 10, 10], 10, 10)

    def test_candidates_have_no_identity_or_foot_measurements(self):
        result = candidate([0, 0, 50, 80], .9, [[10, 20, .8]]*17,
                           [240, 0, 1180, 720], 1280, 720, "local0")
        self.assertEqual(result["box_xyxy"], [240, 0, 290, 80])
        self.assertIsNone(result["athlete_id"])
        self.assertIsNone(result["foot_landmarks"])
        self.assertIsNone(result["joint_measurements"])
        self.assertEqual(result["association_decision"], "abstain")

    def test_checkpoint_resume_and_changed_input_refusal(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            provenance = {"planned_frames": [0, 30], "code_hashes": {}}
            checkpoint, pending = pending_frames(directory, provenance)
            self.assertEqual(pending, [0, 30])
            atomic_json(directory / "frame_00000.json", {})
            checkpoint["completed"]["0"] = digest(directory / "frame_00000.json")
            atomic_json(directory / "checkpoint.json", checkpoint)
            self.assertEqual(pending_frames(directory, provenance)[1], [30])
            with self.assertRaises(ValueError):
                pending_frames(directory, {**provenance, "planned_frames": [0, 60]})

    def test_missing_complete_snapshot_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                validate_saved(Path(temp), {"completed": {}, "status": "complete",
                                           "provenance": {"code_hashes": {"pose_reacquisition_probe.py": "expected"}}})


if __name__ == "__main__":
    unittest.main()
