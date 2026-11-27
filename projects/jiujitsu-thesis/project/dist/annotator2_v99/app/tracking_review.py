"""Prepare raw development annotations or summarize machine-flag intervals."""
import argparse
import hashlib
import json
from pathlib import Path


BLOCKS = [(165, 194), (644, 673), (1304, 1333), (2263, 2292)]
JOINTS = [f"{side}_{joint}" for side in ("left", "right")
          for joint in ("hip", "knee", "ankle", "heel", "big_toe")]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_records(records):
    if not records:
        raise ValueError("Empty records")
    previous = None
    for index, record in enumerate(records):
        if record["source_frame_index"] != index:
            raise ValueError("Expected contiguous source frames starting at zero")
        pts = record["decoded_pts_s"]
        if not isinstance(pts, (int, float)) or not float('-inf') < pts < float('inf'):
            raise ValueError("Invalid PTS")
        if previous is not None and pts <= previous:
            raise ValueError("PTS must increase")
        previous = pts


def blank_frame(record):
    index = record["source_frame_index"]
    return {
        "source_frame_index": index, "decoded_pts_s": record["decoded_pts_s"],
        "image": f"frames/{index:05d}.png", "review_status": "pending",
        "shot_or_replay_transition": None, "notes": "",
        "athletes": [{
            "athlete_id": athlete, "identity_visibility": "unreviewed",
            "visible_mask_path": None, "mask_review_status": "pending",
            "keypoints": {joint: {"xy": None, "visibility": "unreviewed"}
                          for joint in JOINTS},
        } for athlete in ("A", "B")],
    }


def flag_intervals(records):
    """Group each flag independently; no interpolation or human failure claims."""
    check_records(records)
    active, result = {}, []
    for record in records:
        keys = {(obj["athlete_id"], flag) for obj in record["athletes"]
                for flag in obj["review_flags"]}
        for key in list(active):
            if key not in keys:
                result.append(active.pop(key))
        for athlete, flag in sorted(keys):
            key = (athlete, flag)
            if key not in active:
                active[key] = {
                    "athlete_id": athlete, "machine_flag": flag,
                    "start_frame": record["source_frame_index"],
                    "start_pts_s": record["decoded_pts_s"], "frame_count": 0,
                    "human_verification": "pending",
                }
            item = active[key]
            item["end_frame_inclusive"] = record["source_frame_index"]
            item["end_pts_s"] = record["decoded_pts_s"]
            item["frame_count"] += 1
    result.extend(active.values())
    return sorted(result, key=lambda x: (x["start_frame"], x["athlete_id"], x["machine_flag"]))


def packet(args):
    import cv2
    records = read(args.run / "tracks.json")
    summary = read(args.run / "summary.json")
    check_records(records)
    source_hash = digest(args.source)
    if source_hash != summary["source_sha256"]:
        raise ValueError("Source hash mismatch")
    selected = {i for start, end in BLOCKS for i in range(start, end + 1)}
    if max(selected) >= len(records):
        raise ValueError("This development sampling scheme requires the full pilot clip")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "frames").mkdir()
    cap = cv2.VideoCapture(str(args.source))
    images = []
    try:
        for index in range(max(selected) + 1):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Decode failed at frame {index}")
            if index not in selected:
                continue
            path = args.output / "frames" / f"{index:05d}.png"
            if not cv2.imwrite(str(path), frame):
                raise RuntimeError(f"Cannot write {path}")
            images.append({"source_frame_index": index, "sha256": digest(path),
                           "width": frame.shape[1], "height": frame.shape[0]})
    finally:
        cap.release()
    template = {
        "schema_version": 1, "dataset_role": "development_only",
        "source_sha256": source_hash, "reviewer_id": None,
        "status": "pending_independent_human_annotation",
        "not_ground_truth": True,
        "frames": [blank_frame(records[i]) for i in sorted(selected)],
    }
    for reviewer in (1, 2):
        write(args.output / f"reviewer_{reviewer}.json", template)
    write(args.output / "manifest.json", {
        "source_sha256": source_hash, "source_path": str(args.source.resolve()),
        "records_sha256": digest(args.run / "tracks.json"),
        "generator_sha256": digest(Path(__file__)), "frame_count": len(images),
        "selection": "Four 30-frame development blocks selected around previously inspected 6/22/44/76 s; not random, not held out",
        "blocks_inclusive": BLOCKS, "images": images,
        "model_annotations_included": False, "research_permission": "unconfirmed",
    })
    print(f"Prepared {len(images)} raw frames and two BLANK reviewer files: {args.output}")


def compare(args):
    runs = []
    all_intervals = {}
    for run in args.runs:
        summary = read(run / "summary.json")
        records = read(run / "tracks.json")
        intervals = flag_intervals(records)
        runs.append({"run": run.name, "summary": summary,
                     "tracks_sha256": digest(run / "tracks.json"),
                     "flag_interval_count": len(intervals)})
        all_intervals[run.name] = intervals
    for field in ("source_sha256", "model_sha256", "precision", "frames", "packages"):
        if any(r["summary"][field] != runs[0]["summary"][field] for r in runs):
            raise ValueError(f"Run condition mismatch: {field}")
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / "comparison.json", {
        "warning": "Machine states and flags are NOT accuracy. No independent ground truth.",
        "runs": runs,
    })
    write(args.output / "machine_flag_intervals.json", {
        "warning": "Triage candidates only. Overlapping flags are not distinct errors. Inclusive frame endpoints, no inferred failure boundaries.",
        "runs": all_intervals,
    })
    print(json.dumps([{k: v for k, v in r.items() if k != "summary"} for r in runs], indent=2))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("packet")
    for name in ("source", "run", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p = sub.add_parser("compare")
    p.add_argument("--runs", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    {"packet": packet, "compare": compare}[args.command](args)


if __name__ == "__main__":
    main()
