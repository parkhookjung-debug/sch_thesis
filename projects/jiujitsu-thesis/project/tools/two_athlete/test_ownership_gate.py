import unittest

import cv2
import numpy as np

from ownership_gate import GateConfig, OwnershipGate


def fixture(dark_b=False):
    hsv = np.zeros((80, 120, 3), dtype=np.uint8)
    hsv[:] = (0, 0, 25)
    masks = np.zeros((2, 80, 120), dtype=bool)
    masks[0, 10:60, 5:40] = True
    masks[1, 10:60, 75:110] = True
    hsv[masks[0]] = (170, 230, 220)
    hsv[masks[1]] = (0, 0, 45) if dark_b else (60, 230, 220)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), masks


class OwnershipGateTests(unittest.TestCase):
    def test_warmup_never_means_verified(self):
        frame, masks = fixture()
        gate = OwnershipGate(frame, masks)
        for i in range(3):
            result = gate.evaluate(frame, masks, i, i / 30, [[], []])
        self.assertEqual(result["pair_decision"], "appearance_consistent_unverified")
        self.assertFalse(result["usable_for_kinematics"])
        self.assertTrue(all(not a["identity_verified"] for a in result["athletes"]))

    def test_unavailable_dark_reference_abstains(self):
        frame, masks = fixture(dark_b=True)
        gate = OwnershipGate(frame, masks)
        result = gate.evaluate(frame, masks, 0, 0, [[], []])
        self.assertIn("appearance_reference_unavailable", result["athletes"][1]["reasons"])

    def test_swapped_masks_flag_both_without_relabeling(self):
        frame, masks = fixture()
        gate = OwnershipGate(frame, masks)
        result = gate.evaluate(frame, masks[::-1], 0, 0, [[], []])
        for athlete in result["athletes"]:
            self.assertIn("own_anchor_outside_mask", athlete["reasons"])
            self.assertIn("rival_anchor_inside_mask", athlete["reasons"])
        self.assertEqual([o["athlete_id"] for o in result["athletes"]], ["A", "B"])

    def test_merged_mask_flags_rival(self):
        frame, masks = fixture()
        gate = OwnershipGate(frame, masks)
        merged = np.stack([np.zeros_like(masks[0]), masks.any(axis=0)])
        result = gate.evaluate(frame, merged, 0, 0, [[], []])
        self.assertIn("rival_anchor_inside_mask", result["athletes"][1]["reasons"])

    def test_immediate_abstention_and_recovery_warmup(self):
        frame, masks = fixture()
        gate = OwnershipGate(frame, masks)
        for i in range(3):
            gate.evaluate(frame, masks, i, i, [[], []])
        result = gate.evaluate(frame, masks, 3, 3, [["abrupt_area_change"], []])
        self.assertEqual(result["athletes"][0]["decision"], "abstain")
        result = gate.evaluate(frame, masks, 4, 4, [[], []])
        self.assertIn("consistency_warmup", result["athletes"][0]["reasons"])

    def test_reference_not_adapted_to_drift(self):
        frame, masks = fixture()
        gate = OwnershipGate(frame, masks)
        before = [list(bins) for bins in gate.anchor_bins]
        gate.evaluate(frame, masks[::-1], 0, 0, [[], []])
        self.assertEqual(gate.anchor_bins, before)

    def test_global_anchor_absence_is_not_identity_error(self):
        frame, masks = fixture()
        gate = OwnershipGate(frame, masks)
        result = gate.evaluate(np.zeros_like(frame), masks, 0, 0, [[], []])
        self.assertIn("own_anchor_not_observable", result["athletes"][0]["reasons"])
        self.assertNotIn("own_anchor_outside_mask", result["athletes"][0]["reasons"])

    def test_invalid_shapes_overlap_order_pts(self):
        frame, masks = fixture()
        bad = masks.copy()
        bad[1] |= bad[0]
        with self.assertRaises(ValueError): OwnershipGate(frame, bad)
        gate = OwnershipGate(frame, masks)
        with self.assertRaises(ValueError): gate.evaluate(frame, masks, 1, 0, [[], []])
        with self.assertRaises(ValueError): gate.evaluate(frame, masks, 0, float('nan'), [[], []])
        with self.assertRaises(ValueError): gate.evaluate(frame[:, :-1], masks, 0, 0, [[], []])

    def test_config_rejects_invalid_thresholds(self):
        for kwargs in ({"hue_bin_width": 7}, {"consistent_frames": 0},
                       {"observation_min_fraction": float('nan')}, {"distinctiveness_ratio": 1}):
            with self.assertRaises(ValueError): GateConfig(**kwargs)


if __name__ == "__main__":
    unittest.main()
