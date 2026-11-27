import tempfile
from pathlib import Path
import unittest

import numpy as np

from recovery_probe import atomic_json, digest, estimate_candidate, pending_frames


class RecoveryTests(unittest.TestCase):
    def test_insufficient_points_abstain(self):
        result = estimate_candidate([], [])
        self.assertEqual(result["decision"], "abstain")
        self.assertFalse(result["automatic_reinitialization"])

    def test_translation_only_unverified(self):
        points = np.array([[0, 0], [20, 0], [0, 20], [20, 20], [40, 0], [40, 20]], dtype=np.float32)
        result = estimate_candidate(points, points + [100, 50])
        self.assertEqual(result["decision"], "candidate_unverified")
        self.assertFalse(result["identity_verified"])

    def test_checkpoint_skips_finished(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            provenance = {"planned_frames": [1, 2]}
            checkpoint, pending = pending_frames(path, provenance)
            self.assertEqual(pending, [1, 2])
            atomic_json(path / "frame_00001.json", {"decision": "abstain"})
            checkpoint["completed"]["1"] = digest(path / "frame_00001.json")
            atomic_json(path / "checkpoint.json", checkpoint)
            self.assertEqual(pending_frames(path, provenance)[1], [2])
            with self.assertRaises(ValueError): pending_frames(path, {"planned_frames": [1, 3]})

    def test_checkpoint_rejects_changed_result(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            provenance = {"planned_frames": [1]}
            checkpoint, _ = pending_frames(path, provenance)
            atomic_json(path / "frame_00001.json", {"x": 1})
            checkpoint["completed"]["1"] = digest(path / "frame_00001.json")
            atomic_json(path / "checkpoint.json", checkpoint)
            atomic_json(path / "frame_00001.json", {"x": 2})
            with self.assertRaises(ValueError): pending_frames(path, provenance)


if __name__ == "__main__":
    unittest.main()
