"""Verify local video/public preparation without approving training labels."""
import argparse
from collections import Counter
from pathlib import Path

from PIL import Image

from recovery_probe import atomic_json, digest, read
from training_readiness import readiness_blockers
from video_batch_prepare import IDS, verify_receipt


def run(args):
    batch = args.project / "data/derived/video_batch_v1"
    public = args.project / "data/external/vicos_bjj_v1/subset_v1"
    inventory, screening = read(batch / "inventory.json"), read(batch / "developer_screening.json")
    if {r["video_id"] for r in inventory["videos"]} != set(IDS):
        raise ValueError("Requested video inventory incomplete")
    screens = {r["video_id"]: r for r in screening["videos"]}
    counts, hashes, frames = Counter(), [], 0
    for row in inventory["videos"]:
        if row["status"] != "prepared":
            raise ValueError("Video preparation failed")
        verify_receipt(batch / row["video_id"], row)
        screen = screens[row["video_id"]]
        if screen["sample_frames"] != [s["source_frame_index"] for s in row["samples"]]:
            raise ValueError("Screening frame mismatch")
        if len(screen["screening"]) != len(row["samples"]):
            raise ValueError("Screening length mismatch")
        for s in screen["screening"]:
            if s not in screening["definitions"]:
                raise ValueError("Unknown screening label")
        counts.update(screen["screening"])
        hashes.append(row["source_sha256"])
        frames += row["frame_count"]
    manifest = read(public / "manifest.json")
    for name, expected in manifest["files"].items():
        if digest(public / name) != expected:
            raise ValueError("Public artifact changed")
    candidates = read(public / "candidates.json")["items"]
    points, inside, poses, ready = 0, 0, 0, 0
    blockers = Counter()
    for row in candidates:
        with Image.open(public / row["image_file"]) as image:
            if image.size != (row["width"], row["height"]):
                raise ValueError("Public image dimensions changed")
            image.verify()
        reasons = readiness_blockers(row)
        blockers.update(reasons)
        ready += not reasons
        for pose in row["poses"].values():
            poses += 1
            if len(pose["coco17_candidates"]) != 17 or pose["maskpose23_candidates"][17:] != [None]*6:
                raise ValueError("Keypoint mapping changed")
            for point in pose["coco17_candidates"]:
                x, y = point["xy"]
                points += 1
                inside += 0 <= x < row["width"] and 0 <= y < row["height"]
    result = {"videos_prepared": len(hashes), "distinct_video_file_hashes": len(set(hashes)),
              "decoded_frames": frames, "sampled_frames": sum(counts.values()),
              "developer_screening_counts": dict(counts), "source_independence_confirmed": False,
              "public_images": len(candidates), "public_pose_candidates": poses,
              "public_candidate_points": points, "public_points_in_image_bounds": inside,
              "public_samples_passing_readiness_flags": ready, "public_readiness_blockers": dict(blockers),
              "training_started": False, "accuracy_measured": False,
              "warning": "Bounds and metadata checks do not establish anatomical correctness. Screening is developer observation, not expert GT.",
              "inputs": {str(p.relative_to(args.project)): digest(p) for p in
                         (batch / "inventory.json", batch / "developer_screening.json", public / "manifest.json",
                          args.project / "config/adaptation_draft_v1.json")},
              "audit_code_sha256": digest(Path(__file__))}
    if args.output.exists() and read(args.output) != result:
        raise ValueError("Audit destination has different results; use new path")
    if not args.output.exists():
        atomic_json(args.output, result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
