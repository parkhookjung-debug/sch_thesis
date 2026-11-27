"""Detector-free, developer-box-assisted whole-body pose feasibility probe."""
import argparse
import importlib.metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np

from recovery_probe import atomic_json, digest, pending_frames, read


COMMIT = "03a1693e59e4f7cd84582c0fb30459b3bf18ad42"
MODEL_HASH = "370c6d5777f4b496f718468ef718fe7d4d0f9acbeb7bc6757e0ba80dd692b2d1"
PLAN = [30, 120, 180]
LANDMARKS = {11: "left_hip", 12: "right_hip", 13: "left_knee", 14: "right_knee",
             15: "left_ankle", 16: "right_ankle", 17: "left_big_toe", 18: "left_small_toe",
             19: "left_heel", 20: "right_big_toe", 21: "right_small_toe", 22: "right_heel"}
DISPLAY_SCORE = .3


def validate_boxes(config, manifest):
    if config.get("not_ground_truth") is not True or config["source_sha256"] != manifest["source_sha256"]:
        raise ValueError("Box source/annotation status mismatch")
    if [f["source_frame_index"] for f in config["frames"]] != PLAN:
        raise ValueError("Expected this fixed three-frame development plan")
    images = {f["source_frame_index"]: f for f in manifest["images"]}
    for frame in config["frames"]:
        reference = images[frame["source_frame_index"]]
        if [a["target_athlete_id"] for a in frame["athletes"]] != ["A", "B"]:
            raise ValueError("Expected ordered A/B input boxes")
        for athlete in frame["athletes"]:
            box = athlete["box_xyxy"]
            if (len(box) != 4 or any(type(v) is not int for v in box)
                    or not 0 <= box[0] < box[2] <= reference["width"]
                    or not 0 <= box[1] < box[3] <= reference["height"]):
                raise ValueError("Invalid developer box")


def validate_predictions(xy, scores):
    if xy.shape != (2, 133, 2) or scores.shape != (2, 133):
        raise ValueError("Expected two COCO-WholeBody-133 predictions")
    if not np.isfinite(xy).all() or not np.isfinite(scores).all():
        raise ValueError("Nonfinite model output")


def lower_candidates(xy, scores, width, height):
    result = {}
    for index, name in LANDMARKS.items():
        x, y = map(float, xy[index])
        score = float(scores[index])
        usable = score > 0 and 0 <= x < width and 0 <= y < height
        result[name] = {"raw_xy": [x, y], "candidate_xy": [x, y] if usable else None,
                        "model_score": score, "measurement_eligible": False,
                        "visibility": "unverified", "owner_verified": False}
    return result


def proximity_diagnostic(xy, scores, width, height):
    indices = list(LANDMARKS)
    points = xy[:, indices]
    valid = ((scores[:, indices] > 0) & (points[:, :, 0] >= 0) & (points[:, :, 0] < width)
             & (points[:, :, 1] >= 0) & (points[:, :, 1] < height)).all(axis=0)
    distances = np.linalg.norm(points[0] - points[1], axis=1)[valid]
    return {"comparable_landmarks": int(valid.sum()),
            "median_same_label_distance_px": float(np.median(distances)) if distances.size else None,
            "same_label_pairs_within_20px": int((distances <= 20).sum()),
            "warning": "Proximity can reflect contact or duplicated ownership; not accuracy or an ID decision"}


def verify_generated(directory, checkpoint):
    for index in checkpoint["completed"]:
        row = read(directory / f"frame_{int(index):05d}.json")
        for name, expected in row["files"].items():
            if digest(directory / name) != expected:
                raise ValueError(f"Generated file changed: {name}")
    for name, expected in checkpoint.get("artifacts", {}).items():
        if digest(directory / name) != expected:
            raise ValueError(f"Artifact changed: {name}")
    for name, expected in checkpoint["provenance"]["code_hashes"].items():
        path = directory / ("runner_snapshot.py" if name == "topdown_pose_probe.py" else name)
        if path.exists() and digest(path) != expected:
            raise ValueError("Snapshot changed")
        if checkpoint["status"] == "complete" and not path.exists():
            raise ValueError("Missing snapshot")


def run(args):
    from PIL import Image, ImageDraw
    manifest, config = read(args.packet / "manifest.json"), read(args.boxes)
    validate_boxes(config, manifest)
    if digest(args.source) != config["source_sha256"] or digest(args.model) != MODEL_HASH:
        raise ValueError("Source/model hash mismatch")
    git = lambda *parts: subprocess.check_output(["git", "-C", str(args.vendor), *parts], text=True).strip()
    if git("rev-parse", "HEAD") != COMMIT or git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Vendor commit changed or tracked source modified")
    images = {r["source_frame_index"]: r for r in manifest["images"]}
    for index in PLAN:
        if digest(args.packet / f"frames/{index:05d}.png") != images[index]["sha256"]:
            raise ValueError("Source image hash mismatch")
    code = {"topdown_pose_probe.py": Path(__file__), "recovery_probe.py": Path(__file__).with_name("recovery_probe.py")}
    provenance = {"source_sha256": config["source_sha256"], "model_sha256": MODEL_HASH,
                  "box_sha256": digest(args.boxes), "manifest_sha256": digest(args.packet / "manifest.json"),
                  "vendor_commit": COMMIT, "planned_frames": PLAN, "model_input_wh": [192, 256],
                  "pipeline_sha256": digest(args.model.with_name("pipeline.json")),
                  "color_order": "BGR decoded image converted to RGB before library normalization; deployment to_rgb=true",
                  "backend": "onnxruntime", "device": "cpu", "display_score_only": DISPLAY_SCORE,
                  "to_openpose": False, "bbox_padding": 1.25,
                  "code_hashes": {name: digest(path) for name, path in code.items()},
                  "packages": {name: importlib.metadata.version(name) for name in
                               ("numpy", "opencv-python", "Pillow", "onnxruntime", "tqdm")}}
    checkpoint, pending = pending_frames(args.output, provenance)
    verify_generated(args.output, checkpoint)
    if checkpoint["status"] == "complete":
        print("Complete outputs verified; no model loaded or inference repeated.")
        return
    for name, path in code.items():
        target = args.output / ("runner_snapshot.py" if name == "topdown_pose_probe.py" else name)
        if not target.exists():
            shutil.copyfile(path, target)
    if pending:
        sys.path.insert(0, str(args.vendor.resolve()))
        from rtmlib import RTMPose
        model = RTMPose(str(args.model), model_input_size=(192, 256), to_openpose=False,
                        backend="onnxruntime", device="cpu")
        if model.session.get_inputs()[0].shape[1:] != [3, 256, 192]:
            raise ValueError("ONNX input dimensions mismatch")
        for index in pending[:args.max_samples]:
            original = cv2.imread(str(args.packet / f"frames/{index:05d}.png"))
            if original is None or original.shape[:2] != (images[index]["height"], images[index]["width"]):
                raise ValueError("Raw image decode/dimensions failed")
            rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
            box_frame = next(f for f in config["frames"] if f["source_frame_index"] == index)
            boxes = [a["box_xyxy"] for a in box_frame["athletes"]]
            start = time.perf_counter()
            xy, scores = model(rgb, bboxes=boxes)
            elapsed = time.perf_counter() - start
            validate_predictions(xy, scores)
            npz = args.output / f"frame_{index:05d}.npz"
            temporary = npz.with_suffix(".tmp.npz")
            np.savez_compressed(temporary, xy=xy, scores=scores)
            os.replace(temporary, npz)
            preview = Image.new("RGB", (1280, 700), "white")
            draw = ImageDraw.Draw(preview)
            athletes, files = [], {npz.name: digest(npz)}
            for slot, target in enumerate(box_frame["athletes"]):
                box = target["box_xyxy"]
                normalized, center, scale = model.preprocess(rgb, box)
                actual_input = np.clip(normalized*np.asarray(model.std)+np.asarray(model.mean), 0, 255).astype(np.uint8)
                input_path = args.output / f"input_{index:05d}_{target['target_athlete_id']}.png"
                Image.fromarray(actual_input).save(input_path)
                files[input_path.name] = digest(input_path)
                points = lower_candidates(xy[slot], scores[slot], original.shape[1], original.shape[0])
                canvas = original.copy()
                cv2.rectangle(canvas, tuple(box[:2]), tuple(box[2:]), (0, 220, 245), 2)
                shown = 0
                for k, name in LANDMARKS.items():
                    point = points[name]
                    if point["candidate_xy"] is not None and point["model_score"] >= DISPLAY_SCORE:
                        location = tuple(round(v) for v in point["candidate_xy"])
                        color = (230, 180, 0) if name.startswith("left") else (0, 80, 255)
                        cv2.circle(canvas, location, 6, color, -1)
                        cv2.putText(canvas, str(k), location, cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
                        shown += 1
                preview.paste(Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)).resize((640, 360)), (slot*640, 50))
                preview.paste(Image.fromarray(actual_input), (slot*640+20, 430))
                draw.text((slot*640+8, 8), f"frame {index} | INPUT target {target['target_athlete_id']} | shown={shown}/12", fill="black")
                draw.text((slot*640+8, 26), "Developer box, NOT verified output identity | score>=0.3 display only", fill="black")
                draw.text((slot*640+235, 450), "Actual RGB affine input: 192x256\nIncludes padding/context\n\n11/12 hip; 13/14 knee; 15/16 ankle\n17/20 big toe; 18/21 small toe\n19/22 heel\n\nAll landmarks remain unverified.", fill="black")
                athletes.append({"target_athlete_id": target["target_athlete_id"], "input_box_xyxy": box,
                                 "affine_center": np.asarray(center).tolist(), "affine_scale": np.asarray(scale).tolist(),
                                 "athlete_id": None, "identity_verified": False,
                                 "lower_limb_candidates": points, "shown_landmarks": shown,
                                 "joint_measurements": None, "association_decision": "abstain"})
            preview_path = args.output / f"frame_{index:05d}.jpg"
            preview.save(preview_path, quality=95)
            files[preview_path.name] = digest(preview_path)
            record = {"source_frame_index": index, "decoded_pts_s": images[index]["decoded_pts_s"],
                      "raw_image_sha256": images[index]["sha256"], "files": files,
                      "preview_sha256": files[preview_path.name], "athletes": athletes,
                      "inference_seconds_excluding_model_load": elapsed,
                      "proximity_diagnostic": proximity_diagnostic(xy, scores, original.shape[1], original.shape[0])}
            path = args.output / f"frame_{index:05d}.json"
            atomic_json(path, record)
            checkpoint["completed"][str(index)] = digest(path)
            atomic_json(args.output / "checkpoint.json", checkpoint)
            print(f"Saved {index}: shown A/B={[a['shown_landmarks'] for a in athletes]}, seconds={elapsed:.3f}", flush=True)
    if len(checkpoint["completed"]) == len(PLAN):
        rows = [read(args.output / f"frame_{i:05d}.json") for i in PLAN]
        summary = {"frames": 3, "developer_boxes": 6, "keypoints_per_box": 133,
                   "verified_identities": 0, "joint_measurements": 0, "accuracy": None,
                   "warning": "Top-down returns one pose per box, not proof of two separate athletes. New model versus previous YOLO, not a detector-only ablation.",
                   "samples": [{"frame": r["source_frame_index"], "shown": [a["shown_landmarks"] for a in r["athletes"]],
                                "proximity": r["proximity_diagnostic"]} for r in rows]}
        atomic_json(args.output / "summary.json", summary)
        checkpoint.update(status="complete", artifacts={"summary.json": digest(args.output / "summary.json")})
        atomic_json(args.output / "checkpoint.json", checkpoint)
        print(summary, flush=True)
    else:
        print(f"Checkpoint: {len(checkpoint['completed'])}/3 complete.")


def main():
    parser = argparse.ArgumentParser()
    for name in ("source", "packet", "boxes", "model", "vendor", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=1)
    args = parser.parse_args()
    if not 1 <= args.max_samples <= 3:
        parser.error("max-samples must be 1..3")
    args.output.mkdir(parents=True, exist_ok=True)
    lock = args.output / ".running.lock"
    with lock.open("x", encoding="ascii") as stream:
        stream.write(str(os.getpid()))
    try:
        run(args)
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
