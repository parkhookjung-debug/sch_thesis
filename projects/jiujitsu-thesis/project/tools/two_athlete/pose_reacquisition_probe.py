"""Bounded independent pose re-detection; candidates never imply athlete identity."""
import argparse
import importlib.metadata
import os
from pathlib import Path
import shutil
import time

from recovery_probe import atomic_json, digest, pending_frames, read
from tracking_review import check_records
from landmark_review import blank_landmark_frame, finite_number, validate_review


PLAN = [0, 30, 60, 90, 120, 150, 180]
PAIR_ROI = [240, 0, 1180, 720]
LOWER = {11: "left_hip", 12: "right_hip", 13: "left_knee", 14: "right_knee",
         15: "left_ankle", 16: "right_ankle"}
SETTINGS = {"imgsz": 960, "conf": .20, "iou": .60, "device": 0,
            "half": False, "max_det": 30, "verbose": False}


def validate_roi(roi, width, height):
    if (len(roi) != 4 or any(type(v) is not int for v in roi)
            or not 0 <= roi[0] < roi[2] <= width
            or not 0 <= roi[1] < roi[3] <= height):
        raise ValueError("ROI must be inside the original frame")


def map_point(point, roi, width, height):
    if len(point) != 3 or not all(finite_number(v) for v in point):
        raise ValueError("Invalid model keypoint")
    x, y, score = point
    if not 0 <= score <= 1:
        raise ValueError("Invalid keypoint confidence")
    crop_valid = 0 <= x < roi[2]-roi[0] and 0 <= y < roi[3]-roi[1]
    xy = [x + roi[0], y + roi[1]]
    valid = score > 0 and crop_valid and 0 <= xy[0] < width and 0 <= xy[1] < height
    return {"xy": xy if valid else None, "model_confidence": score,
            "in_frame": valid, "measurement_eligible": False}


def candidate(box, score, points, roi, width, height, candidate_id):
    if (len(box) != 4 or not all(finite_number(v) for v in box)
            or not box[0] < box[2] or not box[1] < box[3]
            or not finite_number(score) or not 0 <= score <= 1 or len(points) != 17):
        raise ValueError("Unexpected COCO-17 pose output")
    return {"candidate_id": candidate_id, "athlete_id": None, "identity_verified": False,
            "box_xyxy": [box[0]+roi[0], box[1]+roi[1], box[2]+roi[0], box[3]+roi[1]],
            "box_confidence": score, "raw_coco17_crop_xyc": points,
            "lower_limb_candidates": {name: map_point(points[i], roi, width, height)
                                      for i, name in LOWER.items()},
            "foot_landmarks": None, "foot_landmarks_reason": "not_supported_by_coco17",
            "association_decision": "abstain", "joint_measurements": None}


def validate_saved(directory, checkpoint):
    for key in checkpoint["completed"]:
        row = read(directory / f"frame_{int(key):05d}.json")
        path = directory / "raw_review" / "frames" / f"{int(key):05d}.png"
        if not path.is_file() or digest(path) != row["raw_image_sha256"]:
            raise ValueError("Raw review image changed")
    for name, expected in checkpoint.get("artifacts", {}).items():
        if digest(directory / name) != expected:
            raise ValueError(f"Generated artifact changed: {name}")
    for name, expected in checkpoint["provenance"]["code_hashes"].items():
        path = directory / ("runner_snapshot.py" if name == "pose_reacquisition_probe.py" else name)
        if path.exists() and digest(path) != expected:
            raise ValueError(f"Code snapshot changed: {name}")
        if checkpoint["status"] == "complete" and not path.exists():
            raise ValueError(f"Code snapshot missing: {name}")


def render_variant(frame, row):
    import cv2
    canvas = frame.copy()
    for obj in row["candidates"]:
        box = [round(v) for v in obj["box_xyxy"]]
        cv2.rectangle(canvas, tuple(box[:2]), tuple(box[2:]), (40, 190, 245), 2)
        cv2.putText(canvas, obj["candidate_id"], (max(0, box[0]), max(18, box[1])),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 4)
        cv2.putText(canvas, obj["candidate_id"], (max(0, box[0]), max(18, box[1])),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1)
        for name, point in obj["lower_limb_candidates"].items():
            if point["xy"] is not None and point["model_confidence"] >= .5:
                xy = tuple(round(v) for v in point["xy"])
                color = (255, 240, 40) if name.startswith("left") else (40, 100, 255)
                cv2.circle(canvas, xy, 5, color, -1)
                cv2.putText(canvas, name[0]+name.split("_")[1][0].upper(), xy,
                            cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1)
    return canvas


def finish(args, checkpoint):
    from PIL import Image, ImageDraw
    records = [read(args.output / f"frame_{i:05d}.json") for i in PLAN]
    manifest = {"schema_version": 2, "source_sha256": checkpoint["provenance"]["source_sha256"],
                "dataset_role": "development_only", "research_permission": "unconfirmed",
                "model_annotations_included": False,
                "selection": "Seven fixed samples from inspected first six seconds, not random or held out",
                "images": [{"source_frame_index": r["source_frame_index"],
                            "decoded_pts_s": r["decoded_pts_s"], "width": 1280, "height": 720,
                            "sha256": r["raw_image_sha256"]} for r in records]}
    template = {"schema_version": 2, "source_sha256": manifest["source_sha256"],
                "dataset_role": "development_only", "reviewer_id": None, "not_ground_truth": True,
                "status": "pending_independent_human_annotation",
                "frames": [blank_landmark_frame(r) for r in records]}
    validation = validate_review(template, manifest)
    atomic_json(args.output / "raw_review/manifest.json", manifest)
    atomic_json(args.output / "raw_review/review_template.json", template)
    # Independent working files are mutable and never replaced during finalization/resume.
    for n in (1, 2):
        path = args.output / f"raw_review/reviewer_{n}.json"
        if not path.exists():
            atomic_json(path, template)
    machine_review = {"not_independent_ground_truth": True, "reviewer_id": None,
                      "allowed_roles": ["A", "B", "background", "mixed", "uncertain"],
                      "frames": [{"source_frame_index": r["source_frame_index"],
                                  "candidates": [{"candidate_id": c["candidate_id"],
                                                  "review_status": "pending", "role": None,
                                                  "anatomical_assignment_correct": None}
                                                 for v in r["variants"] for c in v["candidates"]]}
                                 for r in records]}
    atomic_json(args.output / "candidate_review_template.json", machine_review)
    summary = {"frames": len(records), "variants_per_frame": 2,
               "automatic_identity_assignments": 0, "joint_measurements": 0,
               "independent_gt_frames": 0, "accuracy": None,
               "blank_review_validation": validation,
               "counts": [{"frame": r["source_frame_index"], **{v["name"]: len(v["candidates"])
                           for v in r["variants"]}} for r in records],
               "warning": "Detection counts are not athlete recall or pose accuracy. ROI is developer-assisted."}
    atomic_json(args.output / "summary.json", summary)
    sheet = Image.new("RGB", (1280, len(records)*400), "white")
    for row, record in enumerate(records):
        with Image.open(args.output / f"frame_{record['source_frame_index']:05d}.jpg") as im:
            sheet.paste(im, (0, row*400))
    sheet.save(args.output / "comparison_sheet.jpg", quality=94)
    names = ["raw_review/manifest.json", "raw_review/review_template.json",
             "candidate_review_template.json", "summary.json", "comparison_sheet.jpg"]
    checkpoint.update(status="complete", artifacts={name: digest(args.output / name) for name in names})
    atomic_json(args.output / "checkpoint.json", checkpoint)
    print(summary, flush=True)


def run(args):
    import cv2
    from PIL import Image, ImageDraw
    tracks = read(args.reference / "tracks.json")
    check_records(tracks)
    source_hash = digest(args.source)
    if source_hash != read(args.reference / "summary.json")["source_sha256"]:
        raise ValueError("PTS reference belongs to another source")
    if len(tracks) <= max(PLAN):
        raise ValueError("Missing reference frames")
    code_paths = {"pose_reacquisition_probe.py": Path(__file__),
                  **{name: Path(__file__).with_name(name) for name in
                     ("landmark_review.py", "tracking_review.py", "recovery_probe.py")}}
    provenance = {"source_sha256": source_hash, "model_sha256": digest(args.model),
                  "reference_tracks_sha256": digest(args.reference / "tracks.json"),
                  "planned_frames": PLAN, "pair_roi": PAIR_ROI, "settings": SETTINGS,
                  "roi_origin": "developer fixed pair ROI from inspected development clip; not automatic",
                  "code_hashes": {name: digest(path) for name, path in code_paths.items()},
                  "packages": {name: importlib.metadata.version(name) for name in
                               ("ultralytics", "torch", "numpy", "opencv-python", "Pillow")}}
    checkpoint, pending = pending_frames(args.output, provenance)
    validate_saved(args.output, checkpoint)
    if checkpoint["status"] == "complete":
        print("Complete outputs verified; no inference repeated.")
        return
    (args.output / "raw_review/frames").mkdir(parents=True, exist_ok=True)
    for name in provenance["code_hashes"]:
        target = args.output / ("runner_snapshot.py" if name == "pose_reacquisition_probe.py" else name)
        if not target.exists():
            shutil.copyfile(code_paths[name], target)
    chosen = pending[:args.max_samples]
    if chosen:
        from ultralytics import YOLO
        model = YOLO(str(args.model))
        cap = cv2.VideoCapture(str(args.source))
        try:
            for index in range(max(chosen)+1):
                ok, frame = cap.read()
                if not ok or frame.shape[:2] != (720, 1280):
                    raise RuntimeError(f"Decode/dimensions failed: {index}")
                if index not in chosen:
                    continue
                raw = args.output / f"raw_review/frames/{index:05d}.png"
                if not cv2.imwrite(str(raw), frame):
                    raise RuntimeError("Raw frame write failed")
                rows, panels = [], []
                for name, roi in (("full", [0, 0, 1280, 720]), ("pair_roi", PAIR_ROI)):
                    validate_roi(roi, 1280, 720)
                    start = time.perf_counter()
                    result = model.predict(frame[roi[1]:roi[3], roi[0]:roi[2]], **SETTINGS)[0]
                    boxes, scores = result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist()
                    keypoints = result.keypoints.data.cpu().tolist()
                    if not len(boxes) == len(scores) == len(keypoints):
                        raise ValueError("Detection array count mismatch")
                    row = {"name": name, "roi_xyxy": roi,
                           "predict_and_cpu_copy_seconds": time.perf_counter()-start,
                           "candidates": [candidate(box, score, points, roi, 1280, 720,
                                                     f"f{index:05d}_{name}_{j:02d}")
                                          for j, (box, score, points) in enumerate(zip(boxes, scores, keypoints))]}
                    rows.append(row)
                    panel = Image.fromarray(cv2.cvtColor(render_variant(frame, row), cv2.COLOR_BGR2RGB))
                    panel = panel.resize((640, 360))
                    panels.append(panel)
                preview = Image.new("RGB", (1280, 400), "white")
                draw = ImageDraw.Draw(preview)
                for j, (row, panel) in enumerate(zip(rows, panels)):
                    preview.paste(panel, (j*640, 40))
                    draw.text((j*640+8, 4), f"frame {index} | {row['name']} | candidates={len(row['candidates'])}", fill="black")
                    draw.text((j*640+8, 20), "NO athlete IDs | hip/knee/ankle >=0.5 shown | NO foot model", fill="black")
                preview_path = args.output / f"frame_{index:05d}.jpg"
                preview.save(preview_path, quality=95)
                record = {"source_frame_index": index, "decoded_pts_s": tracks[index]["decoded_pts_s"],
                          "raw_image_sha256": digest(raw), "preview_sha256": digest(preview_path),
                          "variants": rows, "identity_verified": False}
                record_path = args.output / f"frame_{index:05d}.json"
                atomic_json(record_path, record)
                checkpoint["completed"][str(index)] = digest(record_path)
                atomic_json(args.output / "checkpoint.json", checkpoint)
                print(f"Saved frame {index}: " + str({r['name']: len(r['candidates']) for r in rows}), flush=True)
        finally:
            cap.release()
    if len(checkpoint["completed"]) == len(PLAN):
        finish(args, checkpoint)
    else:
        print(f"Checkpoint saved: {len(checkpoint['completed'])}/{len(PLAN)} samples.", flush=True)


def main():
    parser = argparse.ArgumentParser()
    for name in ("source", "model", "reference", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.max_samples <= len(PLAN):
        parser.error("max-samples must be 1..7")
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
