"""Validate independent visible-landmark reviews without approving ground truth."""
import argparse
import math
from pathlib import Path

from tracking_review import blank_frame, read


JOINTS = [f"{side}_{joint}" for side in ("left", "right")
          for joint in ("hip", "knee", "ankle", "heel", "big_toe", "small_toe")]
VISIBILITY = {"unreviewed", "visible", "occluded", "out_of_frame", "uncertain"}
IDENTITY = {"unreviewed", "identifiable", "uncertain", "not_visible"}


def blank_landmark_frame(record):
    frame = blank_frame(record)
    for athlete in frame["athletes"]:
        athlete["keypoints"] = {name: {"xy": None, "visibility": "unreviewed"}
                                for name in JOINTS}
    return frame


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate_review(review, manifest):
    if review.get("source_sha256") != manifest["source_sha256"]:
        raise ValueError("Source mismatch")
    if review.get("not_ground_truth") is not True:
        raise ValueError("This validator cannot approve ground truth")
    frames = review["frames"]
    expected = manifest["images"]
    if len(frames) != len(expected):
        raise ValueError("Frame count mismatch")
    seen, complete, visible, unreviewed = set(), 0, 0, 0
    for frame, reference in zip(frames, expected):
        index = frame["source_frame_index"]
        if type(index) is not int or index in seen or index != reference["source_frame_index"]:
            raise ValueError("Duplicate or unexpected frame")
        seen.add(index)
        if (not finite_number(frame["decoded_pts_s"])
                or frame["decoded_pts_s"] != reference["decoded_pts_s"]
                or frame["image"] != f"frames/{index:05d}.png"):
            raise ValueError("Frame provenance mismatch")
        status = frame["review_status"]
        if status not in {"pending", "complete", "needs_adjudication"}:
            raise ValueError("Unknown review status")
        transition = frame["shot_or_replay_transition"]
        if transition is not None and type(transition) is not bool:
            raise ValueError("Transition must be boolean or null")
        if status == "complete":
            if type(transition) is not bool or not isinstance(review.get("reviewer_id"), str) or not review["reviewer_id"].strip():
                raise ValueError("Complete review requires reviewer and transition decision")
            complete += 1
        athletes = frame["athletes"]
        if len(athletes) != 2 or {a["athlete_id"] for a in athletes} != {"A", "B"}:
            raise ValueError("Expected exactly A and B")
        for athlete in athletes:
            identity = athlete["identity_visibility"]
            if identity not in IDENTITY or (status == "complete" and identity == "unreviewed"):
                raise ValueError("Invalid or incomplete identity review")
            if set(athlete["keypoints"]) != set(JOINTS):
                raise ValueError("Expected all 12 lower-limb landmarks")
            for point in athlete["keypoints"].values():
                state, xy = point["visibility"], point["xy"]
                if state not in VISIBILITY or (status == "complete" and state == "unreviewed"):
                    raise ValueError("Invalid or incomplete landmark review")
                if state == "visible":
                    if (identity != "identifiable" or not isinstance(xy, list) or len(xy) != 2
                            or not all(finite_number(v) for v in xy)
                            or not 0 <= xy[0] < reference["width"]
                            or not 0 <= xy[1] < reference["height"]):
                        raise ValueError("Visible point requires known owner and in-frame coordinates")
                    visible += 1
                elif xy is not None:
                    raise ValueError("Hidden, uncertain and unreviewed coordinates must be null")
                unreviewed += state == "unreviewed"
    return {"frames": len(frames), "complete_frames": complete,
            "visible_landmarks": visible, "unreviewed_landmarks": unreviewed,
            "ground_truth_approved": False, "accuracy": None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    print(validate_review(read(args.review), read(args.manifest)))


if __name__ == "__main__":
    main()
