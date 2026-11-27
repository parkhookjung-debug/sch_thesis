import copy
import tempfile
import unittest
from pathlib import Path

from public_bjj_prepare import RangeFile, adapt_pose, select_rows
from recovery_probe import atomic_json, digest
from training_readiness import readiness_blockers, validate_group_splits
from video_batch_prepare import sample_indices, verify_receipt


class PreparationTests(unittest.TestCase):
    def test_sampling_is_bounded_unique(self):
        self.assertEqual(sample_indices(1), [0])
        self.assertEqual(len(sample_indices(100)), 6)
        self.assertTrue(all(0 <= i < 5 for i in sample_indices(5)))

    def test_invalid_frame_count(self):
        for n in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                sample_indices(n)

    def test_scores_are_not_visibility(self):
        result = adapt_pose([[12, 20, 1.2]]*17)
        self.assertEqual(result["coco17_candidates"][0]["model_score"], 1.2)
        self.assertEqual(result["coco17_candidates"][0]["visibility"], "unreviewed")
        self.assertFalse(result["training_eligible"])

    def test_body17_to23_does_not_invent_feet(self):
        result = adapt_pose([[1, 2, .8]]*17)
        self.assertEqual(len(result["maskpose23_candidates"]), 23)
        self.assertEqual(result["maskpose23_candidates"][17:], [None]*6)
        self.assertIsNone(result["foot_landmarks"])

    def test_invalid_pose_rejected(self):
        for data in ([[1, 2, .5]]*16, [[1, float('nan'), .5]]*17, [[1, 2]]*17):
            with self.assertRaises(ValueError):
                adapt_pose(data)

    def test_stratified_selection_and_single_person_skip(self):
        rows = [{"image": f"{seq:02d}{f:05d}", "position": label, "frame": f, "pose1": [], "pose2": []}
                for seq in (0, 1) for label, f in (("standing", 1), ("5050_guard", 3))]
        rows.append({"image": "0200001", "position": "alone", "pose1": []})
        selected = select_rows(rows, 2)
        self.assertEqual(len(selected), 2)
        self.assertEqual({r["position"] for r in selected}, {"standing", "5050_guard"})
        self.assertEqual(len({r["image"][:2] for r in selected}), 2)

    def test_unreviewed_candidates_blocked(self):
        reasons = readiness_blockers({"task": "mask_conditioned_pose"})
        self.assertIn("labels_reviewed", reasons)
        self.assertIn("group_ids_missing", reasons)
        self.assertIn("mask_missing_or_unreviewed", reasons)

    def approved(self, split="train", groups=None):
        return {"usage_cleared": True, "image_verified": True, "labels_reviewed": True,
                "group_verified": True, "split": split, "task": "mask_conditioned_pose", "mask_verified": True,
                "group_ids": groups or ["bout1", "athlete1"]}

    def test_group_leakage_rejected(self):
        with self.assertRaisesRegex(ValueError, "leakage"):
            validate_group_splits([self.approved(), self.approved("test", ["bout2", "athlete1"])])

    def test_unreviewed_split_rejected(self):
        row = self.approved()
        row["labels_reviewed"] = False
        with self.assertRaisesRegex(ValueError, "Unreviewed"):
            validate_group_splits([row])

    def test_independent_groups_pass_metadata_gate_only(self):
        groups = validate_group_splits([self.approved(), self.approved("test", ["bout2", "athlete2"])])
        self.assertEqual(groups["bout2"], "test")

    def test_boolean_flags_must_be_explicit_true(self):
        row = self.approved()
        row["labels_reviewed"] = "true"
        self.assertIn("labels_reviewed", readiness_blockers(row))

    def test_receipt_hash_change_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            atomic_json(root / "a.json", {})
            receipt = {"status": "failed", "files": {"a.json": digest(root / "a.json")}}
            verify_receipt(root, receipt)
            atomic_json(root / "a.json", {"changed": True})
            with self.assertRaises(ValueError):
                verify_receipt(root, receipt)

    def test_remote_zip_budget_refuses_whole_archive(self):
        remote = RangeFile.__new__(RangeFile)
        remote.position, remote.size, remote.transferred, remote.budget = 0, 1000, 0, 10
        with self.assertRaisesRegex(ValueError, "budget"):
            remote.read(1000)

    def test_remote_zip_seek(self):
        remote = RangeFile.__new__(RangeFile)
        remote.position, remote.size = 0, 100
        self.assertEqual(remote.seek(-10, 2), 90)
        self.assertEqual(remote.seek(2, 1), 92)
        with self.assertRaises(ValueError):
            remote.seek(-1)


if __name__ == "__main__":
    unittest.main()
