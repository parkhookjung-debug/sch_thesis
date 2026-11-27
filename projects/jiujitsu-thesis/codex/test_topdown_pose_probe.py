import copy
import unittest

import numpy as np

from topdown_pose_probe import (LANDMARKS, PLAN, lower_candidates, proximity_diagnostic,
                                validate_boxes, validate_predictions)


class TopdownPoseTests(unittest.TestCase):
    def test_wholebody_mapping_has_both_feet(self):
        self.assertEqual(len(LANDMARKS), 12)
        self.assertEqual(LANDMARKS[19], "left_heel")
        self.assertEqual(LANDMARKS[22], "right_heel")
        self.assertEqual(LANDMARKS[18], "left_small_toe")
        self.assertEqual(LANDMARKS[21], "right_small_toe")

    def test_output_shape_and_finite_values(self):
        xy, scores = np.zeros((2, 133, 2)), np.ones((2, 133))
        validate_predictions(xy, scores)
        with self.assertRaises(ValueError):
            validate_predictions(xy[:, :17], scores[:, :17])
        xy[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            validate_predictions(xy, scores)

    def test_raw_scores_not_assumed_probabilities(self):
        xy, scores = np.ones((133, 2)), np.ones(133)*1.2
        result = lower_candidates(xy, scores, 1280, 720)
        self.assertEqual(result["left_hip"]["model_score"], 1.2)
        self.assertFalse(result["left_hip"]["measurement_eligible"])
        self.assertFalse(result["left_hip"]["owner_verified"])

    def test_invalid_predictions_not_clamped(self):
        xy, scores = np.ones((133, 2)), np.ones(133)
        for x, y, score in ((-1, 1, 1), (1280, 1, 1), (1, 720, 1), (1, 1, 0)):
            xy[13], scores[13] = [x, y], score
            result = lower_candidates(xy, scores, 1280, 720)["left_knee"]
            self.assertIsNone(result["candidate_xy"])
            self.assertEqual(result["raw_xy"], [x, y])

    def test_close_predictions_are_only_a_diagnostic(self):
        xy, scores = np.ones((2, 133, 2))*100, np.ones((2, 133))
        result = proximity_diagnostic(xy, scores, 1280, 720)
        self.assertEqual(result["same_label_pairs_within_20px"], 12)
        self.assertIn("not accuracy", result["warning"])
        scores[:] = 0
        self.assertIsNone(proximity_diagnostic(xy, scores, 1280, 720)["median_same_label_distance_px"])

    def test_box_source_ownership_order_and_bounds(self):
        manifest = {"source_sha256": "test", "images": [{"source_frame_index": i, "width": 1280, "height": 720} for i in PLAN]}
        config = {"source_sha256": "test", "not_ground_truth": True,
                  "frames": [{"source_frame_index": i, "athletes": [
                      {"target_athlete_id": a, "box_xyxy": [0, 0, 100, 100]} for a in "AB"]} for i in PLAN]}
        validate_boxes(config, manifest)
        for change in ("source", "order", "box", "frames", "gt"):
            altered = copy.deepcopy(config)
            if change == "source":
                altered["source_sha256"] = "wrong"
            elif change == "order":
                altered["frames"][0]["athletes"].reverse()
            elif change == "box":
                altered["frames"][0]["athletes"][0]["box_xyxy"] = [0, 0, 1281, 100]
            elif change == "frames":
                altered["frames"].reverse()
            else:
                altered["not_ground_truth"] = False
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_boxes(altered, manifest)


if __name__ == "__main__":
    unittest.main()
