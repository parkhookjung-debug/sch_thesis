"""Conservative, fixed-reference appearance contradictions; never identity proof."""
from dataclasses import asdict, dataclass
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class GateConfig:
    hue_bin_width: int = 6
    min_saturation: int = 90
    min_value: int = 50
    reference_min_pixels: int = 150
    reference_min_fraction: float = 0.01
    distinctiveness_ratio: float = 6.0
    observation_min_pixels: int = 80
    observation_min_fraction: float = 0.01
    consistent_frames: int = 3

    def __post_init__(self):
        for key in ("hue_bin_width", "min_saturation", "min_value", "reference_min_pixels",
                    "observation_min_pixels", "consistent_frames"):
            value = getattr(self, key)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{key} must be a positive integer")
        if 180 % self.hue_bin_width or max(self.min_saturation, self.min_value) > 255:
            raise ValueError("Invalid HSV configuration")
        for key in ("reference_min_fraction", "observation_min_fraction"):
            value = getattr(self, key)
            if type(value) not in (int, float) or not 0 < value <= 1:
                raise ValueError(f"Invalid {key}")
        if not math.isfinite(self.distinctiveness_ratio) or self.distinctiveness_ratio <= 1:
            raise ValueError("distinctiveness_ratio must exceed one")


def validate_inputs(frame, masks):
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Expected uint8 BGR frame")
    if masks.dtype != np.bool_ or masks.shape != (2, *frame.shape[:2]):
        raise ValueError("Expected two boolean masks in original frame coordinates")
    if (masks[0] & masks[1]).any():
        raise ValueError("Ownership gate expects disjoint final masks")


class OwnershipGate:
    def __init__(self, frame, masks, config=None):
        validate_inputs(frame, masks)
        self.config = config or GateConfig()
        self.shape = frame.shape
        self.previous_index = -1
        self.previous_pts = None
        self.streaks = [0, 0]
        self.anchor_bins = []
        bins, eligible = self._pixels(frame)
        regions = [masks[0], masks[1], ~(masks[0] | masks[1])]
        counts = [np.bincount(bins[eligible & region], minlength=180 // self.config.hue_bin_width)
                  for region in regions]
        areas = [int(region.sum()) for region in regions]
        density = [count / max(area, 1) for count, area in zip(counts, areas)]
        self.reference_stats = []
        for slot in range(2):
            # Freeze frame-zero evidence: no updates from potentially drifted predictions.
            competition = np.maximum(density[1-slot], density[2])
            selected = ((counts[slot] >= self.config.reference_min_pixels)
                        & (density[slot] >= self.config.reference_min_fraction)
                        & (density[slot] >= self.config.distinctiveness_ratio
                           * np.maximum(competition, 1 / max(areas[slot], 1))))
            chosen = np.flatnonzero(selected).tolist()
            self.anchor_bins.append(chosen)
            self.reference_stats.append({
                "athlete_id": "AB"[slot], "hue_bins": chosen,
                "reference_mask_area_px": areas[slot],
                "reference_anchor_pixels": int(counts[slot][selected].sum()),
            })

    def _pixels(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        bins = hsv[:, :, 0].astype(np.int16) // self.config.hue_bin_width
        eligible = ((hsv[:, :, 1] >= self.config.min_saturation)
                    & (hsv[:, :, 2] >= self.config.min_value))
        return bins, eligible

    def reference(self):
        return {"reference_frame": 0, "config": asdict(self.config),
                "athletes": self.reference_stats,
                "reference_type": "initial predicted masks, NOT independent human ground truth",
                "adaptation": "frozen; manual resets do not change appearance reference"}

    def evaluate(self, frame, masks, source_index, pts, legacy_flags):
        validate_inputs(frame, masks)
        if frame.shape != self.shape:
            raise ValueError("Frame dimensions changed")
        if source_index != self.previous_index + 1:
            raise ValueError("Gate requires every frame in source order")
        if not math.isfinite(pts) or (self.previous_pts is not None and pts <= self.previous_pts):
            raise ValueError("PTS must be finite and strictly increasing")
        if len(legacy_flags) != 2:
            raise ValueError("Expected two legacy flag lists")
        bins, eligible = self._pixels(frame)
        anchors = [eligible & np.isin(bins, chosen) for chosen in self.anchor_bins]
        global_counts = [int(anchor.sum()) for anchor in anchors]
        matrix = [[int((anchor & mask).sum()) for mask in masks] for anchor in anchors]
        objects = []
        for slot, mask in enumerate(masks):
            area = int(mask.sum())
            threshold = max(self.config.observation_min_pixels,
                            self.config.observation_min_fraction * area)
            reasons = [f"legacy:{flag}" for flag in legacy_flags[slot]]
            own = matrix[slot][slot]
            other = matrix[1-slot][slot]
            if not self.anchor_bins[slot]:
                reasons.append("appearance_reference_unavailable")
            elif own < threshold:
                reasons.append("own_anchor_outside_mask" if global_counts[slot] >= threshold
                               else "own_anchor_not_observable")
            if self.anchor_bins[1-slot] and other >= threshold:
                reasons.append("rival_anchor_inside_mask")
            if area < self.config.observation_min_pixels:
                reasons.append("insufficient_mask_area")
            self.streaks[slot] = 0 if reasons else self.streaks[slot] + 1
            if not reasons and self.streaks[slot] < self.config.consistent_frames:
                reasons.append("consistency_warmup")
            objects.append({
                "athlete_id": "AB"[slot],
                "decision": "abstain" if reasons else "appearance_consistent_unverified",
                "reasons": reasons, "identity_verified": False,
                "usable_for_kinematics": False,
                "own_anchor_pixels": own, "rival_anchor_pixels": other,
                "own_anchor_pixels_in_frame": global_counts[slot],
                "mask_area_px": area, "observation_threshold_px": threshold,
                "consistent_streak_frames": self.streaks[slot],
            })
        self.previous_index, self.previous_pts = source_index, pts
        return {"athletes": objects,
                "pair_decision": "abstain" if any(o["decision"] == "abstain" for o in objects)
                                 else "appearance_consistent_unverified",
                "usable_for_kinematics": False,
                "warning": "Color evidence can contradict masks but cannot establish identity or joint validity."}
