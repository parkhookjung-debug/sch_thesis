import copy
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bjj_pilot.analysis import agreement, grouping
from bjj_pilot.media import extract_timestamps, number, probe_metadata, scan_directory
from bjj_pilot.storage import read_json, write_json
from bjj_pilot.validation import validate

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = read_json(ROOT / "config/research_protocol.json")


def fixture():
    inventory = {"sources": [{"source_id": "source_test_only", "metadata": {"width": 100, "height": 100},
                               "review": {"verified_source_end_s": 20}}]}
    dataset = {
        "schema_version": "1.0", "dataset_kind": "synthetic_unit_test_only",
        "clips": [{"clip_id": "c", "source_id": "source_test_only", "start_s": 2, "end_s": 12,
                   "shot_id": "s", "athlete_ids": ["local_A", "local_B"], "selection": "included",
                   "single_camera_verified": True, "left_censored": False, "right_censored": False}],
        "attempts": [{"attempt_id": "a", "clip_id": "c", "start_s": 0, "end_s": 10,
                      "attacker_id": "local_A", "defender_id": "local_B", "target_side": "left",
                      "subtype": "inside_heel_hook"}],
        "annotators": [{"annotator_id": name, "kind": "independent", "confirmed": True,
                        "expertise": "SYNTHETIC TEST ONLY"} for name in ("r1", "r2")],
        "intervals": [], "events": [], "keypoints": [],
    }
    return dataset, inventory


def interval(identity, reviewer, start, end, concern):
    return {"interval_id": identity, "attempt_id": "a", "annotator_id": reviewer,
            "start_s": start, "end_s": end, "phase": "heel_control", "concern": concern,
            "assessability": "unassessable" if concern == "indeterminate" else "assessable",
            "evidence": ["relative_motion_under_control"] if concern == "concern_present" else [],
            "rationale": "SYNTHETIC TEST ONLY"}


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.data, self.inventory = fixture()

    def result(self):
        return validate(self.data, self.inventory, PROTOCOL)

    def test_valid_fixture(self):
        self.assertTrue(self.result()["valid"])
        self.assertFalse(self.result()["phase2_complete"])

    def test_unknown_source(self):
        self.data["clips"][0]["source_id"] = "missing"
        self.assertFalse(self.result()["valid"])

    def test_duplicate_identity(self):
        self.data["clips"].append(copy.deepcopy(self.data["clips"][0]))
        self.assertFalse(self.result()["valid"])

    def test_clip_past_verified_end(self):
        self.data["clips"][0]["end_s"] = 21
        self.assertFalse(self.result()["valid"])

    def test_boolean_is_not_time(self):
        self.data["attempts"][0]["start_s"] = False
        self.assertFalse(self.result()["valid"])

    def test_nonfinite_time(self):
        self.data["clips"][0]["end_s"] = float("nan")
        self.assertFalse(self.result()["valid"])

    def test_same_attacker_defender(self):
        self.data["attempts"][0]["defender_id"] = "local_A"
        self.assertFalse(self.result()["valid"])

    def test_unassessable_negative_rejected(self):
        row = interval("i", "r1", 0, 1, "concern_absent")
        row["assessability"] = "unassessable"
        self.data["intervals"] = [row]
        self.assertFalse(self.result()["valid"])

    def test_positive_requires_evidence(self):
        row = interval("i", "r1", 0, 1, "concern_present")
        row["evidence"] = []
        self.data["intervals"] = [row]
        self.assertFalse(self.result()["valid"])

    def test_touching_intervals_allowed(self):
        self.data["intervals"] = [interval("i1", "r1", 0, 1, "concern_absent"),
                                  interval("i2", "r1", 1, 2, "concern_present")]
        self.assertTrue(self.result()["valid"])

    def test_overlap_same_reviewer_rejected(self):
        self.data["intervals"] = [interval("i1", "r1", 0, 2, "concern_absent"),
                                  interval("i2", "r1", 1, 3, "concern_present")]
        self.assertFalse(self.result()["valid"])

    def test_overlap_different_reviewers_allowed(self):
        self.data["intervals"] = [interval("i1", "r1", 0, 2, "concern_absent"),
                                  interval("i2", "r2", 0, 2, "concern_present")]
        self.assertTrue(self.result()["valid"])

    def test_malformed_type_reported(self):
        self.data["clips"][0]["athlete_ids"] = None
        self.assertFalse(self.result()["valid"])

    def point(self, visibility, localizable, x, y):
        return {"keypoint_id": "k", "clip_id": "c", "annotator_id": "r1", "athlete_id": "local_B",
                "frame_index": 0, "timestamp_s": 0, "side": "left", "landmark": "knee",
                "visibility": visibility, "localizable": localizable, "x": x, "y": y}

    def test_hidden_null_allowed(self):
        self.data["keypoints"] = [self.point("fully_occluded", False, None, None)]
        self.assertTrue(self.result()["valid"])

    def test_hidden_invented_coordinates_rejected(self):
        self.data["keypoints"] = [self.point("fully_occluded", False, 10, 20)]
        self.assertFalse(self.result()["valid"])

    def test_ambiguous_owner_cannot_be_localizable(self):
        self.data["keypoints"] = [self.point("ambiguous_owner", True, 10, 20)]
        self.assertFalse(self.result()["valid"])

    def test_coordinates_out_of_bounds(self):
        self.data["keypoints"] = [self.point("visible", True, 100, 0)]
        self.assertFalse(self.result()["valid"])

    def test_event_at_exclusive_end_rejected(self):
        self.data["events"] = [{"event_id": "e", "attempt_id": "a", "annotator_id": "r1",
                                "event": "tap_visible", "timestamp_s": 10}]
        self.assertFalse(self.result()["valid"])


class AgreementTests(unittest.TestCase):
    def setUp(self):
        self.data, _ = fixture()

    def test_exact_mixed_class_agreement(self):
        self.data["intervals"] = [interval(f"{r}n", r, 0, 2, "concern_absent") for r in ("r1", "r2")]
        self.data["intervals"] += [interval(f"{r}p", r, 2, 4, "concern_present") for r in ("r1", "r2")]
        result = agreement(self.data, "r1", "r2")
        self.assertEqual(result["duration_weighted_cohen_kappa"], 1)
        self.assertEqual(result["positive_agreement"], 1)

    def test_duration_weighting_and_uncertainty(self):
        self.data["intervals"] = [interval("1", "r1", 0, 4, "concern_present"),
                                  interval("2", "r2", 0, 1, "concern_present"),
                                  interval("3", "r2", 1, 3, "concern_absent"),
                                  interval("4", "r2", 3, 4, "indeterminate")]
        result = agreement(self.data, "r1", "r2")
        self.assertEqual(result["paired_duration_s"], 4)
        self.assertEqual(result["paired_determinate_duration_s"], 3)
        self.assertEqual(result["paired_indeterminate_fraction"], 0.25)
        self.assertEqual(result["positive_agreement"], 0.5)
        self.assertAlmostEqual(result["positive_time_iou_on_paired_determinate_support"], 1 / 3)

    def test_unpaired_time_not_counted_as_negative(self):
        self.data["intervals"] = [interval("1", "r1", 0, 4, "concern_present"),
                                  interval("2", "r2", 2, 4, "concern_present")]
        result = agreement(self.data, "r1", "r2")
        self.assertEqual(result["paired_coverage"], 0.5)
        self.assertEqual(result["positive_agreement"], 1)

    def test_empty_metrics_null(self):
        result = agreement(self.data, "r1", "r2")
        self.assertIsNone(result["duration_weighted_cohen_kappa"])
        self.assertIsNone(result["paired_coverage"])

    def test_one_class_kappa_undefined(self):
        self.data["intervals"] = [interval(r, r, 0, 2, "concern_absent") for r in ("r1", "r2")]
        result = agreement(self.data, "r1", "r2")
        self.assertIsNone(result["duration_weighted_cohen_kappa"])
        self.assertIsNone(result["positive_agreement"])

    def test_consensus_cannot_be_independent(self):
        self.data["annotators"][1]["kind"] = "consensus"
        with self.assertRaises(ValueError):
            agreement(self.data, "r1", "r2")


class MediaTests(unittest.TestCase):
    def test_fractional_fps(self):
        self.assertAlmostEqual(number("30000/1001"), 29.97002997)
        self.assertIsNone(number("0/0"))
        self.assertIsNone(number("N/A"))

    def test_hash_duplicate_and_preserve_human_review(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "one.mp4").write_bytes(b"synthetic-test-not-a-video")
            (root / "two.MP4").write_bytes(b"synthetic-test-not-a-video")
            inventory = scan_directory(root)
            self.assertEqual(len(inventory["sources"]), 1)
            self.assertEqual(len(inventory["sources"][0]["paths"]), 2)
            inventory["sources"][0]["review"]["notes"] = "keep this"
            again = scan_directory(root, inventory)
            self.assertEqual(again["sources"][0]["review"]["notes"], "keep this")
            self.assertEqual(again["sources"][0]["metadata"]["status"], "ffprobe_missing")

    def test_empty_scan_is_explicit(self):
        with tempfile.TemporaryDirectory() as folder:
            result = scan_directory(folder)
            self.assertEqual(result["last_scan"]["file_count"], 0)
            self.assertEqual(result["sources"], [])

    def test_changed_content_does_not_keep_stale_active_path(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "source.mp4"
            path.write_bytes(b"test-version-one")
            first = scan_directory(folder)
            original_id = first["sources"][0]["source_id"]
            path.write_bytes(b"test-version-two")
            second = scan_directory(folder, first)
            original = next(s for s in second["sources"] if s["source_id"] == original_id)
            self.assertEqual(original["paths"], [])
            self.assertEqual(original["historical_paths"], [str(path.resolve())])
            self.assertEqual(first["sources"][0]["paths"], [str(path.resolve())])

    def test_missing_input_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                scan_directory(Path(folder) / "missing")

    @patch("bjj_pilot.media.run_probe")
    def test_no_video_stream(self, run):
        run.return_value = {"streams": [{"codec_type": "audio"}]}
        self.assertEqual(probe_metadata("test", "ffprobe")["status"], "no_video_stream")

    @patch("bjj_pilot.media.run_probe")
    def test_probe_failure_explicit(self, run):
        run.side_effect = ValueError("bad file")
        self.assertEqual(probe_metadata("test", "ffprobe")["status"], "probe_error")

    @patch("bjj_pilot.media.hash_file", return_value=("test_digest", 1))
    @patch("bjj_pilot.media.run_probe")
    @patch("bjj_pilot.media.probe_metadata", return_value={"status": "ok", "stream_index": 2})
    def test_pts_missing_not_replaced_by_best_effort(self, meta, run, hashed):
        run.return_value = {"frames": [{"pts_time": "5.0"}, {"best_effort_timestamp_time": "5.1"},
                                       {"pts_time": "5.2", "duration_time": "0.1"}]}
        result = extract_timestamps("test", "ffprobe")
        self.assertEqual(result["status"], "needs_review")
        self.assertIsNone(result["frames"][1]["source_local_s"])
        self.assertAlmostEqual(result["source_end_s"], 0.3)

    @patch("bjj_pilot.media.hash_file", return_value=("test_digest", 1))
    @patch("bjj_pilot.media.run_probe")
    @patch("bjj_pilot.media.probe_metadata", return_value={"status": "ok", "stream_index": 0})
    def test_duplicate_pts_review(self, meta, run, hashed):
        run.return_value = {"frames": [{"pts_time": "0"}, {"pts_time": "0"}]}
        result = extract_timestamps("test", "ffprobe")
        self.assertEqual(result["nonincreasing_pts_count"], 1)
        self.assertEqual(result["status"], "needs_review")

    @patch("bjj_pilot.media.hash_file", return_value=("test_digest", 1))
    @patch("bjj_pilot.media.run_probe")
    @patch("bjj_pilot.media.probe_metadata", return_value={"status": "ok", "stream_index": 0})
    def test_pts_reversal_across_missing_frame(self, meta, run, hashed):
        run.return_value = {"frames": [{"pts_time": "5"}, {}, {"pts_time": "4"}]}
        result = extract_timestamps("test", "ffprobe")
        self.assertEqual(result["nonincreasing_pts_count"], 1)
        self.assertEqual(result["missing_pts_count"], 1)


class CliTests(unittest.TestCase):
    def run_cli(self, *args):
        import sys
        return subprocess.run([sys.executable, "-B", "-m", "bjj_pilot", *map(str, args)],
                              cwd=ROOT, capture_output=True, text=True, timeout=30)

    def test_empty_scan_cli(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            result = self.run_cli("scan", "--input", root, "--inventory", root / "sources.json")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["total_unique_sources"], 0)
            self.assertEqual(read_json(root / "sources.json")["sources"], [])

    def test_missing_ffprobe_cli(self):
        with tempfile.TemporaryDirectory() as folder:
            result = self.run_cli("doctor", "--ffprobe", Path(folder) / "missing.exe")
            self.assertEqual(result.returncode, 2)
            self.assertIn("error", json.loads(result.stdout))

    def test_report_cannot_overwrite_dataset(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dataset, inventory = fixture()
            write_json(root / "dataset.json", dataset)
            write_json(root / "inventory.json", inventory)
            result = self.run_cli("validate", "--dataset", root / "dataset.json",
                                  "--inventory", root / "inventory.json", "--protocol",
                                  ROOT / "config/research_protocol.json", "--output",
                                  root / "dataset.json", "--replace")
            self.assertEqual(result.returncode, 2)
            self.assertEqual(read_json(root / "dataset.json"), dataset)


class GroupStorageTests(unittest.TestCase):
    def test_transitive_athlete_groups(self):
        sources = [{"source_id": str(i), "review": {"bout_id": str(i), "athlete_ids": pair}}
                   for i, pair in enumerate((["A", "B"], ["B", "C"], ["X", "Y"]))]
        result = grouping({"sources": sources})
        self.assertEqual(len(result["groups"]), 2)
        self.assertIn(["0", "1"], [g["source_ids"] for g in result["groups"]])

    def test_unknown_does_not_merge_all_sources(self):
        result = grouping({"sources": [{"source_id": str(i), "review": {"bout_id": "unknown",
                              "athlete_ids": ["unknown"]}} for i in range(2)]})
        self.assertEqual(len(result["groups"]), 2)
        self.assertFalse(result["athlete_disjoint_claim_supported"])

    def test_output_requires_replace(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "report.json"
            write_json(path, {"a": 1})
            with self.assertRaises(FileExistsError):
                write_json(path, {"a": 2})
            self.assertEqual(read_json(path), {"a": 1})
            write_json(path, {"a": 2}, replace=True)
            self.assertEqual(read_json(path), {"a": 2})

    def test_nonfinite_json_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "invalid.json"
            path.write_text('{"value": NaN}', encoding="utf-8")
            with self.assertRaises(ValueError):
                read_json(path)


if __name__ == "__main__":
    unittest.main()
