"""Fixed-frame RTMW rotation diagnostic. No identity approval or pose fusion."""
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
from topdown_pose_probe import (COMMIT, DISPLAY_SCORE, LANDMARKS, PLAN,
                               lower_candidates, validate_boxes,
                               validate_predictions, verify_generated)

MODEL_HASH = "bd033156e5104c4f5d2edfe0453e02661e30a2f3da453ec93c8764d561b83054"
ROTATIONS = (0, 1, 2, 3)


def check_rotation(k, width, height):
    if type(k) is not int or k not in ROTATIONS or width < 1 or height < 1:
        raise ValueError("Invalid rotation or dimensions")


def rotate_box(box, k, width, height):
    check_rotation(k, width, height)
    x1, y1, x2, y2 = box
    if not 0 <= x1 < x2 <= width or not 0 <= y1 < y2 <= height:
        raise ValueError("Invalid original-image box")
    # Boxes use continuous edges; pixel centers below use width/height minus one.
    return ([x1, y1, x2, y2], [y1, width-x2, y2, width-x1],
            [width-x2, height-y2, width-x1, height-y1],
            [height-y2, x1, height-y1, x2])[k]


def restore_points(points, k, width, height):
    check_rotation(k, width, height)
    points = np.asarray(points)
    if points.ndim < 1 or points.shape[-1] != 2 or not np.isfinite(points).all():
        raise ValueError("Invalid point array")
    x, y = points[..., 0], points[..., 1]
    a, b = ((x, y), (width-1-y, x), (width-1-x, height-1-y), (y, height-1-x))[k]
    return np.stack((a, b), axis=-1)


def candidates(xy, scores, width, height):
    validate_predictions(xy, scores)
    return [{"target_athlete_id": target, "athlete_id": None, "identity_verified": False,
             "association_decision": "abstain", "joint_measurements": None,
             "lower_limb_candidates": lower_candidates(xy[i], scores[i], width, height)}
            for i, target in enumerate(("A", "B"))]


def overlay(rgb, boxes, xy, scores, label):
    from PIL import Image, ImageDraw
    sheet = Image.new("RGB", (1280, 408), "white")
    draw = ImageDraw.Draw(sheet)
    rows = candidates(xy, scores, rgb.shape[1], rgb.shape[0])
    for slot, row in enumerate(rows):
        canvas = rgb.copy()
        box = boxes[slot]
        cv2.rectangle(canvas, tuple(box[:2]), tuple(box[2:]), (245, 205, 0), 2)
        shown = 0
        for j, name in LANDMARKS.items():
            p = row["lower_limb_candidates"][name]
            if p["candidate_xy"] is not None and p["model_score"] >= DISPLAY_SCORE:
                location = tuple(round(v) for v in p["candidate_xy"])
                color = (0, 185, 225) if name.startswith("left") else (245, 65, 65)
                cv2.circle(canvas, location, 6, color, -1)
                cv2.putText(canvas, str(j), location, cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2)
                shown += 1
        row["shown_landmarks"] = shown
        sheet.paste(Image.fromarray(canvas).resize((640, 360)), (slot*640, 48))
        draw.text((slot*640+8, 5), f"{label} | INPUT target {row['target_athlete_id']} | shown {shown}/12", fill="black")
        draw.text((slot*640+8, 23), "UNVERIFIED identity/anatomy | cyan=left, red=right | score>=0.3 display only", fill="black")
    return sheet, rows


def verify_run(output, checkpoint):
    for index in checkpoint["completed"]:
        record = read(output / f"frame_{int(index):05d}.json")
        for name, expected in record["files"].items():
            if digest(output / name) != expected:
                raise ValueError(f"Generated file changed: {name}")
    for name, expected in checkpoint.get("artifacts", {}).items():
        if digest(output / name) != expected:
            raise ValueError(f"Artifact changed: {name}")
    for name, expected in checkpoint["provenance"]["code_hashes"].items():
        target = output / ("runner_snapshot.py" if name == "wholebody_rotation_probe.py" else name)
        if target.exists() and digest(target) != expected:
            raise ValueError("Code snapshot changed")
        if checkpoint["completed"] and not target.exists():
            raise ValueError("Missing code snapshot")


def run(args):
    from PIL import Image
    manifest, config = read(args.packet / "manifest.json"), read(args.boxes)
    validate_boxes(config, manifest)
    if digest(args.source) != config["source_sha256"] or digest(args.model) != MODEL_HASH:
        raise ValueError("Source/model hash mismatch")
    git = lambda *p: subprocess.check_output(["git", "-C", str(args.vendor), *p], text=True).strip()
    if git("rev-parse", "HEAD") != COMMIT or git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Vendor changed")
    old = read(args.baseline / "checkpoint.json")
    _, old_pending = pending_frames(args.baseline, old["provenance"])
    verify_generated(args.baseline, old)
    if old["status"] != "complete" or old_pending:
        raise ValueError("Baseline incomplete")
    for key, value in (("source_sha256", config["source_sha256"]), ("box_sha256", digest(args.boxes)),
                       ("manifest_sha256", digest(args.packet / "manifest.json"))):
        if old["provenance"][key] != value:
            raise ValueError("Baseline input mismatch")
    images = {r["source_frame_index"]: r for r in manifest["images"]}
    for index in PLAN:
        if digest(args.packet / f"frames/{index:05d}.png") != images[index]["sha256"]:
            raise ValueError("Raw image changed")
    code = {"wholebody_rotation_probe.py": Path(__file__),
            **{name: Path(__file__).with_name(name) for name in ("topdown_pose_probe.py", "recovery_probe.py")}}
    provenance = {"source_sha256": config["source_sha256"], "model_sha256": MODEL_HASH,
                  "box_sha256": digest(args.boxes), "manifest_sha256": digest(args.packet / "manifest.json"),
                  "baseline_checkpoint_sha256": digest(args.baseline / "checkpoint.json"),
                  "vendor_commit": COMMIT, "planned_frames": PLAN, "rotation_ccw_degrees": [0, 90, 180, 270],
                  "model_input_wh": [288, 384], "color_order": "RGB", "backend": "onnxruntime_cpu",
                  "metadata_warning": "Archive affine/input_shape says 192x256; actual ONNX graph and postprocess are 288x384. Graph checked at load.",
                  "pipeline_sha256": digest(args.model.with_name("pipeline.json")),
                  "display_score_only": DISPLAY_SCORE, "bbox_padding": 1.25,
                  "code_hashes": {name: digest(path) for name, path in code.items()},
                  "packages": {name: importlib.metadata.version(name) for name in
                               ("numpy", "opencv-python", "Pillow", "onnxruntime", "tqdm")}}
    checkpoint, pending = pending_frames(args.output, provenance)
    verify_run(args.output, checkpoint)
    if checkpoint["status"] == "complete":
        print("Complete outputs verified; no model loaded or inference repeated.")
        return
    for name, path in code.items():
        target = args.output / ("runner_snapshot.py" if name == "wholebody_rotation_probe.py" else name)
        if not target.exists():
            shutil.copyfile(path, target)
    if pending:
        sys.path.insert(0, str(args.vendor.resolve()))
        import onnxruntime as ort
        ort.set_default_logger_severity(3)
        from rtmlib import RTMPose
        model = RTMPose(str(args.model), model_input_size=(288, 384), to_openpose=False,
                        backend="onnxruntime", device="cpu")
        if model.session.get_inputs()[0].shape[1:] != [3, 384, 288]:
            raise ValueError("ONNX input dimensions mismatch")
        for index in pending[:args.max_samples]:
            bgr = cv2.imread(str(args.packet / f"frames/{index:05d}.png"))
            if bgr is None or bgr.shape[:2] != (images[index]["height"], images[index]["width"]):
                raise ValueError("Image decode/dimensions failed")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            height, width = rgb.shape[:2]
            boxes = [a["box_xyxy"] for f in config["frames"] if f["source_frame_index"] == index for a in f["athletes"]]
            sheets, variants, files, all_xy, all_raw, all_scores = [], [], {}, [], [], []
            with np.load(args.baseline / f"frame_{index:05d}.npz") as baseline:
                sheet, baseline_rows = overlay(rgb, boxes, baseline["xy"], baseline["scores"], "DWPose 256x192 | baseline")
            sheets.append(sheet)
            for k in ROTATIONS:
                rotated = np.ascontiguousarray(np.rot90(rgb, k))
                rotated_boxes = [rotate_box(b, k, width, height) for b in boxes]
                start = time.perf_counter()
                raw, scores = model(rotated, bboxes=rotated_boxes)
                elapsed = time.perf_counter() - start
                validate_predictions(raw, scores)
                xy = restore_points(raw, k, width, height)
                sheet, rows = overlay(rgb, boxes, xy, scores, f"RTMW 384x288 | CCW {k*90} | frame {index}")
                sheets.append(sheet)
                name = f"rotation_{index:05d}_{k*90:03d}.jpg"
                sheet.save(args.output / name, quality=95)
                files[name] = digest(args.output / name)
                variants.append({"ccw_degrees": k*90, "rotated_boxes": rotated_boxes, "athletes": rows,
                                 "inference_seconds": elapsed})
                all_xy.append(xy)
                all_raw.append(raw)
                all_scores.append(scores)
            npz = args.output / f"frame_{index:05d}.npz"
            temporary = npz.with_suffix(".tmp.npz")
            np.savez_compressed(temporary, xy=np.stack(all_xy), raw_rotated_xy=np.stack(all_raw), scores=np.stack(all_scores))
            os.replace(temporary, npz)
            files[npz.name] = digest(npz)
            contact = Image.new("RGB", (1280, 408*len(sheets)), "white")
            for i, sheet in enumerate(sheets):
                contact.paste(sheet, (0, 408*i))
            preview = args.output / f"frame_{index:05d}.jpg"
            contact.save(preview, quality=95)
            files[preview.name] = digest(preview)
            record = {"source_frame_index": index, "decoded_pts_s": images[index]["decoded_pts_s"],
                      "raw_image_sha256": images[index]["sha256"], "files": files,
                      "preview_sha256": files[preview.name], "variants": variants,
                      "baseline_shown": [r["shown_landmarks"] for r in baseline_rows],
                      "selected_rotation": None, "accuracy": None, "not_ground_truth": True}
            path = args.output / f"frame_{index:05d}.json"
            atomic_json(path, record)
            checkpoint["completed"][str(index)] = digest(path)
            atomic_json(args.output / "checkpoint.json", checkpoint)
            print(f"Saved {index}: " + str([[a["shown_landmarks"] for a in v["athletes"]] for v in variants]), flush=True)
    if len(checkpoint["completed"]) == len(PLAN):
        rows = [read(args.output / f"frame_{i:05d}.json") for i in PLAN]
        summary = {"frames": 3, "developer_boxes": 6, "rotations": 4, "predicted_poses": 24,
                   "verified_identities": 0, "joint_measurements": 0, "accuracy": None,
                   "warning": "Display counts are not accuracy. No winning rotation, pose fusion or automatic identity assignment. Model/training/resolution all differ from baseline.",
                   "samples": [{"frame": r["source_frame_index"], "baseline_shown": r["baseline_shown"],
                                "rotations": [{"degrees": v["ccw_degrees"], "shown": [a["shown_landmarks"] for a in v["athletes"]]} for v in r["variants"]]} for r in rows]}
        atomic_json(args.output / "summary.json", summary)
        checkpoint.update(status="complete", artifacts={"summary.json": digest(args.output / "summary.json")})
        atomic_json(args.output / "checkpoint.json", checkpoint)
    print(f"Checkpoint: {len(checkpoint['completed'])}/3 complete.", flush=True)


def main():
    parser = argparse.ArgumentParser()
    for name in ("source", "packet", "boxes", "model", "vendor", "baseline", "output"):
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
