"""Procedural contract fixtures only; these are not human-reviewed BJJ labels."""
import copy
import hashlib
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from bjj_review_export import BODY, build, comparison, encoded, prepare, save_new
from bjj_training_data import targets23, validate_manifest
from landmark_review import blank_landmark_frame


class ReviewExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.entries = []
        for i, split in enumerate(("train", "validation")):
            packet = self.root / f"packet{i}"
            store = self.root / f"store{i}"
            (packet / "frames").mkdir(parents=True)
            pixels = np.full((80, 100, 3), i * 50, np.uint8)
            image = packet / "frames/00030.png"
            cv2.imwrite(str(image), pixels)
            manifest = {"source_sha256": str(i + 1) * 64, "dataset_role": "development_only",
                        "images": [{"source_frame_index": 30, "decoded_pts_s": 1.0,
                                    "width": 100, "height": 80,
                                    "sha256": hashlib.sha256(image.read_bytes()).hexdigest()}]}
            (packet / "manifest.json").write_bytes(encoded(manifest))
            for slot in ("1", "2"):
                frame = blank_landmark_frame(manifest["images"][0])
                frame.update(review_status="complete", shot_or_replay_transition=False)
                for athlete in frame["athletes"]:
                    athlete["identity_visibility"] = "identifiable"
                    for j, point in enumerate(athlete["keypoints"].values()):
                        point.update(visibility="visible", xy=[10 + j * 2, 20 + j])
                review = {"source_sha256": manifest["source_sha256"], "not_ground_truth": True,
                          "reviewer_id": f"fixture_not_real_reviewer_{slot}", "frames": [frame]}
                self.commit(store, slot, review)
            plan = prepare(f"packet{i}", f"store{i}", self.root, f"fixture{i}")
            entry = plan["packets"][0]
            entry.update(split=split, usage_cleared=True, usage_reference="procedural_unit_test_only",
                         group_verified=True, group_ids=[f"fixture_bout{i}"],
                         athletes={"A": f"fixture_A{i}", "B": f"fixture_B{i}"})
            for decision in entry["samples"]:
                decision.update(selected_reviewer="1", labels_approved=True, bbox_reviewed=True,
                                bbox_xyxy=[0, 0, 100, 80], decision_by="fixture_only",
                                decision_reference="procedural_test_not_expert_annotation")
            self.entries.append(entry)
        self.plan = {"schema_version": 1, "dataset_kind": "review_export_plan", "packets": self.entries}

    def commit(self, store, slot, review):
        folder = store / f"reviewer_{slot}"
        (folder / "revisions").mkdir(parents=True, exist_ok=True)
        data = encoded({"review": review, "parent_revision": None, "saved_at": "unit-test"})
        revision = hashlib.sha256(data).hexdigest()
        (folder / "revisions" / f"{revision}.json").write_bytes(data)
        (folder / "head.json").write_bytes(encoded({"revision": revision}))
        return revision

    def change_review(self, change, slot="1", repin=True):
        import json
        entry = self.entries[0]
        path = self.root / "store0" / f"reviewer_{slot}" / "revisions" / f"{entry['revisions'][slot]}.json"
        review = json.loads(path.read_bytes())["review"]
        change(review)
        revision = self.commit(self.root / "store0", slot, review)
        if repin:
            entry["revisions"][slot] = revision

    def blocked(self, fragment):
        report, result = build(self.plan, self.root)
        self.assertFalse(report["export_ready"])
        self.assertIsNone(result)
        all_errors = report["global_blockers"] + [b for i in report["items"] for b in i["blockers"]]
        self.assertTrue(any(fragment in e for e in all_errors), all_errors)

    def test_end_to_end_manifest_and_channel_mapping(self):
        report, result = build(self.plan, self.root)
        self.assertTrue(report["export_ready"])
        self.assertEqual(report["samples"], 4)
        self.assertEqual(report["jointly_visible_comparisons"], 48)
        rows, images = validate_manifest(result, self.root)
        self.assertEqual(len(images), 4)
        xy, weights = targets23(rows[0]["keypoints"], 100, 80)
        self.assertEqual(weights.sum(), 6)
        self.assertFalse(weights[0, :11].any())
        self.assertFalse(weights[0, 17:].any())
        self.assertEqual(xy[0, BODY["right_knee"]].tolist(), [24.0, 27.0])
        self.assertIn("athlete:fixture_B0", rows[0]["group_ids"])
        self.assertEqual(rows[0]["local_athlete_id"], "A")

    def test_prepare_never_approves_or_selects(self):
        draft = prepare("packet0", "store0", self.root, "pilot")
        entry = draft["packets"][0]
        self.assertFalse(entry["usage_cleared"])
        self.assertIsNone(entry["split"])
        self.assertTrue(all(not d["labels_approved"] and d["selected_reviewer"] is None for d in entry["samples"]))
        report, result = build(draft, self.root)
        self.assertIsNone(result)
        self.assertFalse(report["labels_automatically_approved"])

    def test_revision_change_invalidates_decisions(self):
        self.change_review(lambda r: r.update(reviewer_id="another_fixture"), repin=False)
        with self.assertRaisesRegex(ValueError, "revision changed"):
            build(self.plan, self.root)

    def test_revision_tamper_rejected(self):
        entry = self.entries[0]
        path = self.root / "store0/reviewer_1/revisions" / f"{entry['revisions']['1']}.json"
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "checksum"):
            build(self.plan, self.root)

    def test_packet_change_rejected(self):
        path = self.root / "packet0/manifest.json"
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "manifest changed"):
            build(self.plan, self.root)

    def test_image_change_rejected(self):
        (self.root / "packet0/frames/00030.png").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "Frame checksum"):
            build(self.plan, self.root)

    def test_absolute_and_escaping_paths_rejected(self):
        for value in (str(self.root / "packet0"), ".."):
            self.entries[0]["packet_dir"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                build(self.plan, self.root)

    def test_duplicate_reviewer_blocked(self):
        self.change_review(lambda r: r.update(reviewer_id="fixture_not_real_reviewer_2"))
        self.blocked("two_distinct_reviewers")

    def test_incomplete_frame_blocked(self):
        self.change_review(lambda r: r["frames"][0].update(review_status="pending"))
        self.blocked("frame_incomplete")

    def test_transition_frame_blocked(self):
        self.change_review(lambda r: r["frames"][0].update(shot_or_replay_transition=True))
        self.blocked("transition_unresolved")

    def test_uncertain_owner_blocked(self):
        def change(review):
            athlete = review["frames"][0]["athletes"][0]
            athlete["identity_visibility"] = "uncertain"
            for point in athlete["keypoints"].values():
                point.update(visibility="uncertain", xy=None)
        self.change_review(change)
        self.blocked("owner_unresolved")

    def test_unreviewed_not_counted_as_agreement(self):
        def change(review):
            review["frames"][0]["review_status"] = "pending"
            for athlete in review["frames"][0]["athletes"]:
                for point in athlete["keypoints"].values():
                    point.update(visibility="unreviewed", xy=None)
        self.change_review(change)
        self.change_review(change, slot="2")
        report, _ = build(self.plan, self.root)
        self.assertEqual(report["unreviewed_comparisons"], 24)
        self.assertEqual(report["jointly_visible_comparisons"], 24)

    def test_disagreement_preserved_without_averaging(self):
        self.change_review(lambda r: r["frames"][0]["athletes"][0]["keypoints"]["left_knee"].update(xy=[19, 25]), slot="2")
        report, result = build(self.plan, self.root)
        point = next(p for p in report["items"][0]["comparison"] if p["joint"] == "left_knee")
        self.assertAlmostEqual(point["distance_px"], (7**2 + 4**2)**0.5)
        self.assertEqual(result["rows"][0]["keypoints"][13]["xy"], [12, 21])
        self.entries[0]["samples"][0]["selected_reviewer"] = "2"
        _, result = build(self.plan, self.root)
        self.assertEqual(result["rows"][0]["keypoints"][13]["xy"], [19, 25])

    def test_hidden_and_uncertain_not_imputed(self):
        def change(r):
            points = r["frames"][0]["athletes"][0]["keypoints"]
            points["left_knee"].update(visibility="occluded", xy=None)
            points["left_ankle"].update(visibility="uncertain", xy=None)
        self.change_review(change)
        _, result = build(self.plan, self.root)
        points = result["rows"][0]["keypoints"]
        self.assertEqual(points[13], {"visibility": "occluded", "xy": None})
        self.assertEqual(points[15], {"visibility": "unlabeled", "xy": None})
        self.assertEqual(targets23(points, 100, 80)[1].sum(), 4)

    def test_no_visible_targets_blocked(self):
        def change(r):
            for p in r["frames"][0]["athletes"][0]["keypoints"].values():
                p.update(visibility="occluded", xy=None)
        self.change_review(change)
        self.blocked("no_visible_body")

    def test_explicit_approvals_required(self):
        original = copy.deepcopy(self.plan)
        for field in ("labels_approved", "bbox_reviewed"):
            self.plan = copy.deepcopy(original)
            self.plan["packets"][0]["samples"][0][field] = "true"
            self.blocked(field)
        for field in ("usage_cleared", "group_verified"):
            self.plan = copy.deepcopy(original)
            self.plan["packets"][0][field] = "true"
            self.blocked(field)

    def test_crop_must_contain_targets(self):
        self.entries[0]["samples"][0]["bbox_xyxy"] = [0, 0, 5, 5]
        self.blocked("crop_invalid")

    def test_missing_adjudication_reference_blocked(self):
        self.entries[0]["samples"][0]["decision_reference"] = None
        self.blocked("decision_reference_required")

    def test_shared_group_leakage(self):
        self.entries[1]["group_ids"] = self.entries[0]["group_ids"]
        self.blocked("leakage")

    def test_global_athlete_leakage(self):
        self.entries[1]["athletes"]["B"] = self.entries[0]["athletes"]["A"]
        self.blocked("leakage")

    def test_automatic_source_group_leakage(self):
        self.entries[1] = copy.deepcopy(self.entries[0])
        self.entries[1].update(packet_id="different_name", split="validation", group_ids=["different_bout"],
                               athletes={"A": "other_A", "B": "other_B"})
        self.blocked("leakage")

    def test_development_packet_cannot_be_promoted_to_test(self):
        self.entries[0].update(split="test", heldout_confirmed=True)
        self.blocked("cannot_be_test")

    def test_missing_or_duplicate_decision_rejected(self):
        original = copy.deepcopy(self.plan)
        for missing in (True, False):
            self.plan = copy.deepcopy(original)
            samples = self.plan["packets"][0]["samples"]
            if missing:
                samples.pop()
            else:
                samples.append(copy.deepcopy(samples[0]))
            with self.subTest(missing=missing), self.assertRaises(ValueError):
                build(self.plan, self.root)

    def test_exclusion_is_explicit_and_retained(self):
        self.entries[0]["samples"][0]["include"] = False
        self.blocked("exclusion_reason_required")
        self.entries[0]["samples"][0]["exclusion_reason"] = "fixture excluded"
        report, result = build(self.plan, self.root)
        self.assertTrue(report["export_ready"])
        self.assertEqual(report["included"], 3)
        self.assertEqual(len(result["rows"]), 3)

    def test_immutable_output_and_idempotency(self):
        path = self.root / "artifact.json"
        save_new(path, {"a": 1})
        save_new(path, {"a": 1})
        with self.assertRaisesRegex(ValueError, "Output differs"):
            save_new(path, {"a": 2})


if __name__ == "__main__":
    unittest.main()
