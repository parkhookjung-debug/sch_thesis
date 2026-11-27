"""Checkpointed sparse point propagation; inherited seed owners are unverified."""
import argparse
import os
from pathlib import Path

import cv2
import numpy as np

from recovery_probe import atomic_json, digest, pending_frames, read, read_frame


CONFIG = {"max_corners_per_athlete": 80, "quality_level": 0.01, "min_distance": 8,
          "forward_backward_max_px": 1.5, "photometric_max": 20.0,
          "window_size": 21, "pyramid_levels": 3, "reference_erosion": 9}


def seed_points(gray, labels):
    if labels.shape != gray.shape or not set(np.unique(labels)) <= {0, 1, 2}:
        raise ValueError("Reference mask does not match frame")
    tracks = []
    for slot, athlete in enumerate("AB", 1):
        mask = cv2.erode((labels == slot).astype(np.uint8) * 255,
                         np.ones((CONFIG["reference_erosion"],)*2, dtype=np.uint8))
        points = cv2.goodFeaturesToTrack(gray, maxCorners=CONFIG["max_corners_per_athlete"],
                                        qualityLevel=CONFIG["quality_level"],
                                        minDistance=CONFIG["min_distance"], mask=mask, blockSize=7)
        if points is not None:
            for index, point in enumerate(points.reshape(-1, 2)):
                tracks.append({"point_id": f"{athlete}-{index:03d}",
                               "seed_athlete_id": athlete, "xy": point.tolist()})
    return tracks


def propagate(previous, current, tracks):
    if previous.shape != current.shape or previous.dtype != np.uint8 or current.dtype != np.uint8:
        raise ValueError("Expected matching uint8 grayscale frames")
    duplicate = bool(np.array_equal(previous, current))
    if duplicate or not tracks:
        return list(tracks), duplicate
    points = np.asarray([t["xy"] for t in tracks], dtype=np.float32).reshape(-1, 1, 2)
    options = {"winSize": (CONFIG["window_size"],)*2, "maxLevel": CONFIG["pyramid_levels"],
               "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)}
    forward, status, error = cv2.calcOpticalFlowPyrLK(previous, current, points, None, **options)
    if forward is None or status is None or error is None:
        return [], False
    height, width = current.shape
    xy = forward.reshape(-1, 2)
    valid = ((status.ravel() == 1) & np.isfinite(xy).all(axis=1) & np.isfinite(error.ravel())
             & (error.ravel() <= CONFIG["photometric_max"])
             & (xy[:, 0] >= 5) & (xy[:, 0] < width-5) & (xy[:, 1] >= 5) & (xy[:, 1] < height-5))
    indices = np.flatnonzero(valid)
    if not len(indices):
        return [], False
    backward, back_status, _ = cv2.calcOpticalFlowPyrLK(current, previous, forward[indices], None, **options)
    if backward is None or back_status is None:
        return [], False
    distance = np.linalg.norm(backward.reshape(-1, 2) - points[indices].reshape(-1, 2), axis=1)
    survivors = []
    for offset, index in enumerate(indices):
        if back_status[offset, 0] and np.isfinite(distance[offset]) and distance[offset] <= CONFIG["forward_backward_max_px"]:
            survivors.append({**tracks[index], "xy": xy[index].tolist()})
    return survivors, False


def run(args):
    if args.end_frame < 1 or args.batch_size < 1:
        raise ValueError("end-frame and batch-size must be positive")
    source_records = read(args.baseline / "tracks.json")
    summary = read(args.baseline / "summary.json")
    if digest(args.source) != summary["source_sha256"] or args.end_frame >= len(source_records):
        raise ValueError("Source/range mismatch")
    mask_path = args.baseline / "masks" / "000000.png"
    provenance = {"source_sha256": summary["source_sha256"], "mask_sha256": digest(mask_path),
                  "tracks_sha256": digest(args.baseline / "tracks.json"),
                  "code_sha256": digest(Path(__file__)),
                  "checkpoint_helper_sha256": digest(Path(__file__).with_name("recovery_probe.py")),
                  "opencv_version": cv2.__version__, "numpy_version": np.__version__,
                  "settings": CONFIG, "planned_frames": list(range(args.end_frame+1)),
                  "dataset_role": "development_only"}
    args.output.mkdir(parents=True, exist_ok=True)
    lock = args.output / ".running.lock"
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError("Run lock exists; check for a live process before removing a stale lock") from exc
    os.close(descriptor)
    cap = None
    try:
        checkpoint, pending = pending_frames(args.output, provenance)
        if not pending:
            print("All frames already complete; no recomputation.")
            return
        start = pending[0]
        if sorted(map(int, checkpoint["completed"])) != list(range(start)):
            raise ValueError("Temporal checkpoint must be a contiguous prefix")
        cap = cv2.VideoCapture(str(args.source))
        if start:
            previous = cv2.cvtColor(read_frame(cap, start-1), cv2.COLOR_BGR2GRAY)
            state = read(args.output / f"frame_{start-1:05d}.json")
            tracks = state["point_tracks"]
        else:
            previous, tracks = None, []
        for index in pending[:args.batch_size]:
            if index == 0:
                frame = read_frame(cap, 0)
            else:
                ok, frame = cap.read()
                if not ok or round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != index+1:
                    raise RuntimeError(f"Decode order mismatch: {index}")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if index == 0:
                tracks = seed_points(gray, cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE))
                duplicate, lost = False, []
            else:
                old_ids = {t["point_id"] for t in tracks}
                tracks, duplicate = propagate(previous, gray, tracks)
                lost = sorted(old_ids - {t["point_id"] for t in tracks})
            counts = {a: sum(t["seed_athlete_id"] == a for t in tracks) for a in "AB"}
            record = {"source_frame_index": index, "decoded_pts_s": source_records[index]["decoded_pts_s"],
                      "duplicate_gray_frame": duplicate, "point_tracks": tracks, "survivor_counts": counts,
                      "lost_point_ids": lost, "identity_verified": False, "joint_keypoints": None,
                      "reference_refresh": False,
                      "warning": "Surviving points may drift. Seed owner is NOT verified current ownership."}
            if index % 30 == 0 or index == args.end_frame:
                canvas = cv2.copyMakeBorder(frame, 80, 0, 0, 0, cv2.BORDER_CONSTANT)
                cv2.putText(canvas, f"frame {index} | surviving seed points A={counts['A']} B={counts['B']}",
                            (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .65, (255,255,255), 1, cv2.LINE_AA)
                cv2.putText(canvas, "Optical-flow candidates only | NO verified identity or joints", (12, 58),
                            cv2.FONT_HERSHEY_SIMPLEX, .6, (210,210,210), 1, cv2.LINE_AA)
                for point in tracks:
                    x, y = point["xy"]
                    color = (220,90,230) if point["seed_athlete_id"] == "A" else (30,220,230)
                    cv2.circle(canvas, (round(x), round(y)+80), 4, color, 2)
                preview = args.output / f"frame_{index:05d}.jpg"
                if not cv2.imwrite(str(preview), canvas):
                    raise RuntimeError("Cannot save preview")
                record["preview_sha256"] = digest(preview)
            output = args.output / f"frame_{index:05d}.json"
            atomic_json(output, record)
            checkpoint["completed"][str(index)] = digest(output)
            checkpoint["status"] = "complete" if index == args.end_frame else "in_progress"
            atomic_json(args.output / "checkpoint.json", checkpoint)
            previous = gray
        print(f"Checkpoint at frame {index}/{args.end_frame}; survivors={counts}; verified identity=False", flush=True)
    finally:
        if cap is not None:
            cap.release()
        lock.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "baseline", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--end-frame", type=int, default=180)
    parser.add_argument("--batch-size", type=int, default=60)
    run(parser.parse_args())
