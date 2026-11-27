"""Resumable local-texture recovery candidate experiment; no identity reassignment."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np


PLAN = [60, 180, 599, 1199, 2098, 2278]
SETTINGS = {"nfeatures": 3000, "ratio": 0.7, "min_inliers": 6,
            "min_inlier_fraction": 0.6, "ransac_px": 3.0, "min_span_px": 12.0}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def pending_frames(directory, provenance):
    path = directory / "checkpoint.json"
    if path.exists():
        checkpoint = read(path)
        if checkpoint["provenance"] != provenance:
            raise ValueError("Inputs/code/settings changed; use a NEW output directory")
        if not set(checkpoint["completed"]) <= {str(i) for i in provenance["planned_frames"]}:
            raise ValueError("Checkpoint contains unexpected frame indices")
        for index, expected in checkpoint["completed"].items():
            result = directory / f"frame_{int(index):05d}.json"
            if not result.exists() or digest(result) != expected:
                raise ValueError(f"Completed result missing or changed: {result}")
            payload = read(result)
            if "preview_sha256" in payload:
                preview = directory / f"frame_{int(index):05d}.jpg"
                if not preview.exists() or digest(preview) != payload["preview_sha256"]:
                    raise ValueError(f"Completed preview missing or changed: {preview}")
    else:
        if any(p.name != ".running.lock" for p in directory.iterdir()):
            raise ValueError("Output contains files but no checkpoint; use a new directory")
        checkpoint = {"provenance": provenance, "completed": {}, "status": "in_progress"}
        atomic_json(path, checkpoint)
    return checkpoint, [i for i in provenance["planned_frames"] if str(i) not in checkpoint["completed"]]


def ratio_pairs(rows):
    return {m.queryIdx: m.trainIdx for row in rows if len(row) == 2
            for m, n in [row] if m.distance < SETTINGS["ratio"] * n.distance}


def estimate_candidate(source_points, target_points):
    source = np.asarray(source_points, dtype=np.float32).reshape(-1, 2)
    target = np.asarray(target_points, dtype=np.float32).reshape(-1, 2)
    if len(source) != len(target):
        raise ValueError("Point count mismatch")
    result = {"decision": "abstain", "reason": "insufficient_matches",
              "mutual_matches": len(source), "inliers": 0,
              "candidate_point_xy": None, "inlier_target_points": [],
              "identity_verified": False, "automatic_reinitialization": False}
    if len(source) < SETTINGS["min_inliers"]:
        return result
    cv2.setRNGSeed(0)
    transform, mask = cv2.estimateAffinePartial2D(
        source, target, method=cv2.RANSAC, ransacReprojThreshold=SETTINGS["ransac_px"],
        maxIters=2000, confidence=0.99, refineIters=10)
    if transform is None or mask is None or not np.isfinite(transform).all():
        result["reason"] = "geometric_fit_failed"
        return result
    keep = mask.ravel().astype(bool)
    result["inliers"] = int(keep.sum())
    if keep.sum() < SETTINGS["min_inliers"] or keep.mean() < SETTINGS["min_inlier_fraction"]:
        result["reason"] = "insufficient_geometric_support"
        return result
    if any(np.linalg.norm(np.ptp(points[keep], axis=0)) < SETTINGS["min_span_px"]
           for points in (source, target)):
        result["reason"] = "degenerate_feature_cluster"
        return result
    result.update(decision="candidate_unverified", reason="local_texture_geometric_agreement",
                  candidate_point_xy=np.median(target[keep], axis=0).tolist(),
                  inlier_target_points=target[keep].tolist())
    return result


def read_frame(cap, index):
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    if not ok or round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != index + 1:
        raise RuntimeError(f"Frame decode/seek failed: {index}")
    return frame


def run(args):
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")
    summary = read(args.baseline / "summary.json")
    tracks = read(args.baseline / "tracks.json")
    source_hash = digest(args.source)
    if source_hash != summary["source_sha256"] or max(PLAN) >= len(tracks):
        raise ValueError("Source does not match this development experiment")
    reference_path = args.baseline / "masks" / "000000.png"
    provenance = {"source_sha256": source_hash, "reference_mask_sha256": digest(reference_path),
                  "tracks_sha256": digest(args.baseline / "tracks.json"),
                  "code_sha256": digest(Path(__file__)), "opencv_version": cv2.__version__,
                  "numpy_version": np.__version__, "settings": SETTINGS, "planned_frames": PLAN,
                  "reference_frame": 0, "dataset_role": "development_only"}
    args.output.mkdir(parents=True, exist_ok=True)
    lock = args.output / ".running.lock"
    try:
        handle = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError("Run lock exists. Confirm no probe process is alive before removing stale lock.") from exc
    os.close(handle)
    cap = None
    try:
        checkpoint, pending = pending_frames(args.output, provenance)
        if not pending:
            print("All planned frames already complete; nothing recomputed.")
            return
        cap = cv2.VideoCapture(str(args.source))
        first = read_frame(cap, 0)
        labels = cv2.imread(str(reference_path), cv2.IMREAD_GRAYSCALE)
        if labels is None or labels.shape != first.shape[:2] or not set(np.unique(labels)) <= {0, 1, 2}:
            raise ValueError("Invalid reference mask")
        sift = cv2.SIFT_create(nfeatures=SETTINGS["nfeatures"])
        reference_keys, reference_desc = sift.detectAndCompute(cv2.cvtColor(first, cv2.COLOR_BGR2GRAY), None)
        owners = np.zeros(len(reference_keys), dtype=int)
        for slot in (1, 2):
            interior = cv2.distanceTransform((labels == slot).astype(np.uint8), cv2.DIST_L2, 5)
            for i, key in enumerate(reference_keys):
                x, y = map(int, key.pt)
                if interior[y, x] >= max(3, key.size * 1.5):
                    owners[i] = slot
        matcher = cv2.BFMatcher(cv2.NORM_L2)
        for index in pending[:args.batch_size]:
            frame = read_frame(cap, index)
            target_keys, target_desc = sift.detectAndCompute(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None)
            pairs = {}
            if reference_desc is not None and target_desc is not None and min(len(reference_desc), len(target_desc)) >= 2:
                forward = ratio_pairs(matcher.knnMatch(reference_desc, target_desc, k=2))
                reverse = ratio_pairs(matcher.knnMatch(target_desc, reference_desc, k=2))
                pairs = {a: b for a, b in forward.items() if reverse.get(b) == a}
            athletes = []
            for slot in (1, 2):
                selected, used_source, used_target = [], set(), set()
                for a, b in sorted(pairs.items()):
                    source_cell = tuple(round(c / 2) for c in reference_keys[a].pt)
                    target_cell = tuple(round(c / 2) for c in target_keys[b].pt)
                    if owners[a] == slot and source_cell not in used_source and target_cell not in used_target:
                        selected.append((a, b))
                        used_source.add(source_cell)
                        used_target.add(target_cell)
                result = estimate_candidate([reference_keys[a].pt for a, _ in selected],
                                            [target_keys[b].pt for _, b in selected])
                result.update(athlete_id="AB"[slot-1], reference_features=int((owners == slot).sum()))
                athletes.append(result)
            output = {"source_frame_index": index, "decoded_pts_s": tracks[index]["decoded_pts_s"],
                      "athletes": athletes, "review_status": "pending_human_review",
                      "warning": "Candidate points are NOT joints, full-body masks, or confirmed identity."}
            canvas = cv2.copyMakeBorder(frame, 100, 0, 0, 0, cv2.BORDER_CONSTANT)
            for slot, athlete in enumerate(athletes):
                color = (210, 90, 230) if slot == 0 else (30, 220, 230)
                text = f"{athlete['athlete_id']}: {athlete['decision']} | matches={athlete['mutual_matches']} inliers={athlete['inliers']}"
                cv2.putText(canvas, text, (12, 25 + slot*25), cv2.FONT_HERSHEY_SIMPLEX, .6, color, 1, cv2.LINE_AA)
                for x, y in athlete["inlier_target_points"]:
                    cv2.circle(canvas, (round(x), round(y)+100), 5, color, 2)
            cv2.putText(canvas, f"frame {index} | candidate search only; NO automatic recovery", (12, 82),
                        cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1, cv2.LINE_AA)
            image_path = args.output / f"frame_{index:05d}.jpg"
            if not cv2.imwrite(str(image_path), canvas):
                raise RuntimeError("Preview write failed")
            output["preview_sha256"] = digest(image_path)
            result_path = args.output / f"frame_{index:05d}.json"
            atomic_json(result_path, output)
            checkpoint["completed"][str(index)] = digest(result_path)
            checkpoint["status"] = "complete" if len(checkpoint["completed"]) == len(PLAN) else "in_progress"
            atomic_json(args.output / "checkpoint.json", checkpoint)
            print(json.dumps({"frame": index, "athletes": athletes}), flush=True)
        print(f"Saved checkpoint: {len(checkpoint['completed'])}/{len(PLAN)} frames complete.")
    finally:
        if cap is not None:
            cap.release()
        lock.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "baseline", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    run(parser.parse_args())
