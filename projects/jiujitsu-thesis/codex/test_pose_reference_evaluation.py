"""Synthetic contract and metric tests, never real expert labels."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from bjj_review_export import BODY, encoded
from landmark_review import blank_landmark_frame
from pose_reference_evaluation import evaluate, prepare, reference_gate, review_queue, validate_spec


class PoseReferenceEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "packet/frames").mkdir(parents=True)
        image = self.root / "packet/frames/00030.png"
        cv2.imwrite(str(image), np.zeros((100, 100, 3), np.uint8))
        self.manifest = {"source_sha256": "1" * 64, "dataset_role": "development_only",
                         "images": [{"source_frame_index": 30, "decoded_pts_s": 1.001,
                                     "width": 100, "height": 100,
                                     "sha256": hashlib.sha256(image.read_bytes()).hexdigest()}]}
        manifest_hash = self.write(self.root / "packet/manifest.json", self.manifest)
        self.reviews = {}
        for slot in ("1", "2"):
            frame = blank_landmark_frame(self.manifest["images"][0])
            frame.update(review_status="complete", shot_or_replay_transition=False)
            for athlete in frame["athletes"]:
                athlete["identity_visibility"] = "identifiable"
                xy = [10, 20] if athlete["athlete_id"] == "A" else [80, 20]
                for point in athlete["keypoints"].values():
                    point.update(visibility="visible", xy=list(xy))
            self.reviews[slot] = {"source_sha256": "1" * 64, "not_ground_truth": True,
                                  "reviewer_id": f"synthetic_fixture_{slot}", "frames": [frame]}
            self.commit(slot)
        self.rows = {}
        for kind in ("topdown", "maskpose"):
            athletes = []
            for local in ("A", "B"):
                xy = [10, 20] if local == "A" else [80, 20]
                field = "lower_limb_candidates" if kind == "topdown" else "body_candidates"
                athletes.append({"target_athlete_id": local, field: {
                    j: {"raw_xy": list(xy), "model_score": .9, "candidate_xy": None} for j in BODY}})
            row = {"source_frame_index": 30, "decoded_pts_s": 1.001,
                   "raw_image_sha256": self.manifest["images"][0]["sha256"]}
            if kind == "topdown":
                row["athletes"] = athletes
            else:
                row["variants"] = [{"condition": "no_mask", "athletes": athletes}]
            self.rows[kind] = row
            record_hash = self.write(self.root / kind / "frame_00030.json", row)
            self.write(self.root / kind / "checkpoint.json", {
                "status": "complete", "completed": {"30": record_hash},
                "provenance": {"source_sha256": "1" * 64, "manifest_sha256": manifest_hash,
                               "model_sha256": "2" * 64, "box_sha256": "3" * 64}})
        self.spec = {"schema_version": 1, "packet_dir": "packet", "store_dir": "store",
                     "frames": [30], "radius_px": 20,
                     "methods": [{"method_id": "first", "format": "topdown", "run_dir": "topdown"},
                                 {"method_id": "second", "format": "maskpose", "run_dir": "maskpose", "condition": "no_mask"}]}

    def write(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        data = encoded(value)
        path.write_bytes(data)
        return hashlib.sha256(data).hexdigest()

    def commit(self, slot):
        data = {"review": self.reviews[slot], "saved_at": "synthetic_test_only"}
        revision = hashlib.sha256(encoded(data)).hexdigest()
        self.write(self.root / f"store/reviewer_{slot}/revisions/{revision}.json", data)
        self.write(self.root / f"store/reviewer_{slot}/head.json", {"revision": revision})

    def update_prediction(self, kind="topdown"):
        path = self.root / kind / "checkpoint.json"
        checkpoint = json.loads(path.read_bytes())
        checkpoint["completed"]["30"] = self.write(self.root / kind / "frame_00030.json", self.rows[kind])
        self.write(path, checkpoint)

    def results(self):
        return evaluate(prepare(self.spec, self.root), self.root)

    def first(self, report):
        return report["reference_metrics"]["1"]["models"][0]["overall"]

    def point(self):
        return self.rows["topdown"]["athletes"][0]["lower_limb_candidates"]["left_knee"]

    def test_perfect_raw_predictions_and_paired_comparison(self):
        report = self.results()
        self.assertEqual(report["status"], "reference_metrics_complete")
        overall = self.first(report)
        self.assertEqual(overall["visible_reference_points"], 12)
        self.assertEqual(overall["mean_error_px_available_only"], 0)
        self.assertEqual(overall["within_radius_rate_missing_is_failure"], 1)
        pair = report["reference_metrics"]["1"]["paired_comparisons"][0]
        self.assertEqual(pair["common_available_points"], 12)
        self.assertEqual(pair["mean_error_delta_second_minus_first_px"], 0)
        self.assertFalse(report["ground_truth_approved"])
        self.assertIsNone(report["id_switch_count"])

    def test_missing_predictions_stay_in_denominator(self):
        self.point()["raw_xy"] = None
        self.update_prediction()
        report = self.results()
        overall = self.first(report)
        self.assertEqual(overall["missing_predictions"], 1)
        self.assertEqual(overall["within_radius_rate_missing_is_failure"], 11 / 12)
        self.assertEqual(overall["mean_error_px_available_only"], 0)
        self.assertEqual(report["reference_metrics"]["1"]["paired_comparisons"][0]["common_available_points"], 11)

    def test_absent_landmark_is_missing(self):
        del self.rows["topdown"]["athletes"][0]["lower_limb_candidates"]["left_knee"]
        self.update_prediction()
        self.assertEqual(self.first(self.results())["missing_predictions"], 1)

    def test_outside_frame_not_silently_dropped(self):
        self.point()["raw_xy"] = [1010, 20]
        self.update_prediction()
        overall = self.first(self.results())
        self.assertEqual(overall["raw_predictions_available"], 12)
        self.assertEqual(overall["out_of_frame_predictions"], 1)
        self.assertAlmostEqual(overall["mean_error_px_available_only"], 1000 / 12)

    def test_raw_scores_and_candidate_filter_do_not_change_denominator(self):
        self.point()["model_score"] = -100
        self.update_prediction()
        self.assertEqual(self.first(self.results())["raw_predictions_available"], 12)

    def test_swapped_athletes_are_not_rematched(self):
        for athlete in self.rows["topdown"]["athletes"]:
            for point in athlete["lower_limb_candidates"].values():
                point["raw_xy"] = [80, 20] if athlete["target_athlete_id"] == "A" else [10, 20]
        self.update_prediction()
        overall = self.first(self.results())
        self.assertEqual(overall["mean_error_px_available_only"], 70)
        self.assertEqual(overall["opponent_closer_candidates"], 12)
        self.assertEqual(overall["within_radius_count"], 0)

    def test_equal_opponent_distance_is_not_flagged(self):
        self.point()["raw_xy"] = [45, 20]
        self.update_prediction()
        self.assertEqual(self.first(self.results())["opponent_closer_candidates"], 0)

    def test_hidden_reference_not_imputed_or_scored(self):
        self.reviews["1"]["frames"][0]["athletes"][0]["keypoints"]["left_knee"].update(visibility="occluded", xy=None)
        self.commit("1")
        report = self.results()
        self.assertEqual(self.first(report)["visible_reference_points"], 11)
        self.assertEqual(report["reference_metrics"]["2"]["models"][0]["overall"]["visible_reference_points"], 12)

    def test_no_visible_reference_blocks_metrics(self):
        for athlete in self.reviews["1"]["frames"][0]["athletes"]:
            for point in athlete["keypoints"].values():
                point.update(visibility="occluded", xy=None)
        self.commit("1")
        self.assertIsNone(self.results()["reference_metrics"])

    def test_pending_review_blocks_all_method_metrics(self):
        self.reviews["1"]["frames"][0]["review_status"] = "pending"
        self.commit("1")
        report = self.results()
        self.assertEqual(report["status"], "blocked")
        self.assertIsNone(report["reference_metrics"])

    def test_transition_blocks_metrics(self):
        self.reviews["1"]["frames"][0]["shot_or_replay_transition"] = True
        self.commit("1")
        self.assertIsNone(self.results()["reference_metrics"])

    def test_duplicate_reviewer_ids_block_metrics(self):
        self.reviews["1"]["reviewer_id"] = self.reviews["2"]["reviewer_id"]
        self.commit("1")
        self.assertIn("two_distinct_reviewers_required", self.results()["blockers"])

    def test_only_selected_frames_required(self):
        reviews = copy.deepcopy(self.reviews)
        for review in reviews.values():
            review["frames"].append({"source_frame_index": 0, "review_status": "pending"})
        self.assertEqual(reference_gate(reviews, [30])[0], [])

    def test_new_human_revision_can_score_fixed_model_plan(self):
        plan = prepare(self.spec, self.root)
        self.reviews["1"]["frames"][0]["athletes"][0]["keypoints"]["left_knee"]["xy"] = [11, 20]
        self.commit("1")
        report = evaluate(plan, self.root)
        self.assertNotEqual(report["review_revisions"]["1"], plan["initial_review_revisions"]["1"])
        self.assertAlmostEqual(self.first(report)["mean_error_px_available_only"], 1 / 12)

    def test_record_tamper_rejected(self):
        self.point()["raw_xy"] = [11, 20]
        self.write(self.root / "topdown/frame_00030.json", self.rows["topdown"])
        with self.assertRaisesRegex(ValueError, "checksum"):
            prepare(self.spec, self.root)

    def test_changed_model_records_after_lock_rejected(self):
        plan = prepare(self.spec, self.root)
        self.point()["raw_xy"] = [11, 20]
        self.update_prediction()
        with self.assertRaisesRegex(ValueError, "Locked evaluation input"):
            evaluate(plan, self.root)

    def test_normalized_predictions_cannot_be_edited(self):
        plan = prepare(self.spec, self.root)
        plan["models"][0]["records"][0]["points"]["left_knee"]["xy"] = [11, 20]
        with self.assertRaisesRegex(ValueError, "Locked evaluation input"):
            evaluate(plan, self.root)

    def test_wrong_frame_pts_or_image_rejected(self):
        original = copy.deepcopy(self.rows["topdown"])
        for key, value in (("source_frame_index", 0), ("decoded_pts_s", 0), ("raw_image_sha256", "4" * 64)):
            self.rows["topdown"] = copy.deepcopy(original)
            self.rows["topdown"][key] = value
            self.update_prediction()
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "frame/image/PTS"):
                prepare(self.spec, self.root)

    def test_duplicate_target_identity_rejected(self):
        self.rows["topdown"]["athletes"][1]["target_athlete_id"] = "A"
        self.update_prediction()
        with self.assertRaisesRegex(ValueError, "Exactly one target"):
            prepare(self.spec, self.root)

    def test_missing_condition_rejected(self):
        self.spec["methods"][1]["condition"] = "unknown"
        with self.assertRaisesRegex(ValueError, "mask condition"):
            prepare(self.spec, self.root)

    def test_malformed_coordinates_not_missing(self):
        for value in ([True, 20], [1], "10,20"):
            self.point()["raw_xy"] = value
            self.update_prediction()
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "Invalid raw coordinates"):
                prepare(self.spec, self.root)

    def test_no_raw_coordinate_field_rejected(self):
        del self.point()["raw_xy"]
        self.update_prediction()
        with self.assertRaisesRegex(ValueError, "Raw coordinates required"):
            prepare(self.spec, self.root)

    def test_spec_validation(self):
        for key, value in (("frames", [30, 30]), ("frames", [True]), ("radius_px", 0), ("radius_px", True), ("methods", [])):
            spec = copy.deepcopy(self.spec)
            spec[key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                validate_spec(spec)

    def test_duplicate_method_id_rejected(self):
        self.spec["methods"][1]["method_id"] = "first"
        with self.assertRaisesRegex(ValueError, "Duplicate method"):
            validate_spec(self.spec)

    def test_review_queue_contains_no_model_coordinates(self):
        plan = prepare(self.spec, self.root)
        queue = review_queue(plan)
        self.assertEqual(queue["points_per_reviewer"], 24)
        self.assertFalse(queue["prediction_overlay"])
        self.assertNotIn('"xy"', encoded(queue).decode())

    def test_prepare_and_evaluate_are_deterministic(self):
        first, second = prepare(self.spec, self.root), prepare(self.spec, self.root)
        self.assertEqual(first, second)
        self.assertEqual(evaluate(first, self.root), evaluate(second, self.root))


if __name__ == "__main__":
    unittest.main()
