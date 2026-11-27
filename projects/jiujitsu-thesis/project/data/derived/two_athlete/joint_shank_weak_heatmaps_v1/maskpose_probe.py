"""Official MaskPose-s fixed-frame conditioning probe; no identity approval."""
import argparse
import copy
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
from topdown_pose_probe import PLAN, validate_boxes

COMMIT = "49a070a6f8396147323b1c4959474077dbe2ce8e"
MODEL_HASH = "2ace4a217ca9182d88278c5e5dbd4e66688cac0c6a28030c0e2c9fd1ba804100"
CONDITIONS = ("no_mask", "sam2_unverified", "developer_coarse")
BODY = {11: "left_hip", 12: "right_hip", 13: "left_knee", 14: "right_knee",
        15: "left_ankle", 16: "right_ankle"}
EDGES = ((5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12),
         (11, 12), (11, 13), (13, 15), (12, 14), (14, 16))


def polygon_masks(frame, width, height):
    if [a["target_athlete_id"] for a in frame["athletes"]] != ["A", "B"]:
        raise ValueError("Expected ordered A/B regions")
    masks = np.zeros((2, height, width), dtype=np.uint8)
    for slot, athlete in enumerate(frame["athletes"]):
        if not athlete["polygons"]:
            raise ValueError("Missing polygons")
        for polygon in athlete["polygons"]:
            points = np.asarray(polygon)
            if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 3
                    or not np.issubdtype(points.dtype, np.integer)
                    or (points < 0).any() or (points[:, 0] >= width).any()
                    or (points[:, 1] >= height).any()):
                raise ValueError("Invalid polygon vertices")
            cv2.fillPoly(masks[slot], [points.astype(np.int32)], 1)
        if masks[slot].sum() < 16:
            raise ValueError("Degenerate region")
    return masks


def label_masks(labels, width, height):
    if labels.shape != (height, width) or not set(np.unique(labels)).issubset({0, 1, 2}):
        raise ValueError("Invalid SAM label mask")
    masks = np.stack((labels == 1, labels == 2)).astype(np.uint8)
    if any(m.sum() < 16 for m in masks):
        raise ValueError("Empty SAM region: do not silently use an unmasked input")
    return masks


def body_candidates(xy, scores, width, height):
    if xy.shape != (2, 23, 2) or scores.shape != (2, 23):
        raise ValueError("Expected two merged-body-23 predictions, not WholeBody")
    if not np.isfinite(xy).all() or not np.isfinite(scores).all():
        raise ValueError("Nonfinite output")
    athletes = []
    for slot, target in enumerate(("A", "B")):
        points = {}
        for j, name in BODY.items():
            x, y = map(float, xy[slot, j])
            score = float(scores[slot, j])
            points[name] = {"raw_xy": [x, y], "model_score": score,
                            "candidate_xy": [x, y] if score > 0 and 0 <= x < width and 0 <= y < height else None,
                            "owner_verified": False, "visibility": "unverified", "measurement_eligible": False}
        athletes.append({"target_athlete_id": target, "athlete_id": None, "identity_verified": False,
                         "body_candidates": points, "joint_measurements": None,
                         "foot_candidates": None, "foot_reason": "Model has no toe or heel landmarks",
                         "association_decision": "abstain"})
    return athletes


def draw_overlay(rgb, boxes, xy, scores, label):
    from PIL import Image, ImageDraw
    sheet = Image.new("RGB", (1280, 408), "white")
    draw = ImageDraw.Draw(sheet)
    for slot, target in enumerate(("A", "B")):
        canvas = rgb.copy()
        valid = ((scores[slot] > 0) & (xy[slot, :, 0] >= 0) & (xy[slot, :, 0] < rgb.shape[1])
                 & (xy[slot, :, 1] >= 0) & (xy[slot, :, 1] < rgb.shape[0]))
        for a, b in EDGES:
            if valid[a] and valid[b]:
                cv2.line(canvas, tuple(np.rint(xy[slot, a]).astype(int)), tuple(np.rint(xy[slot, b]).astype(int)), (210, 210, 210), 2)
        for j in range(5, 17):
            if valid[j]:
                pos = tuple(np.rint(xy[slot, j]).astype(int))
                cv2.circle(canvas, pos, 6, (0, 190, 225) if j % 2 else (245, 60, 60), -1)
                cv2.putText(canvas, str(j), pos, cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
        cv2.rectangle(canvas, tuple(boxes[slot][:2]), tuple(boxes[slot][2:]), (245, 205, 0), 2)
        sheet.paste(Image.fromarray(canvas).resize((640, 360)), (640*slot, 48))
        draw.text((640*slot+8, 5), f"{label} | INPUT {target} | output identity UNVERIFIED", fill="black")
        draw.text((640*slot+8, 23), "5/6 shoulder; 7/8 elbow; 9/10 wrist; 11/12 hip; 13/14 knee; 15/16 ankle", fill="black")
    return sheet


def verify_files(directory, checkpoint):
    for index in checkpoint["completed"]:
        row = read(directory / f"frame_{int(index):05d}.json")
        for name, expected in row["files"].items():
            if digest(directory / name) != expected:
                raise ValueError(f"Output changed: {name}")
    for name, expected in checkpoint.get("artifacts", {}).items():
        if digest(directory / name) != expected:
            raise ValueError(f"Artifact changed: {name}")
    for name, expected in checkpoint["provenance"]["code_hashes"].items():
        path = directory / ("runner_snapshot.py" if name == "maskpose_probe.py" else name)
        if path.exists() and digest(path) != expected:
            raise ValueError("Snapshot changed")
        if checkpoint["completed"] and not path.exists():
            raise ValueError("Missing snapshot")


def load_model(vendor, model_path):
    import torch
    from mmengine.config import Config
    from mmpose.apis import init_model
    cfg = Config.fromfile(vendor / "mmpose/configs/MaskPose/MaskPose-s-1.1.0.py")
    meta = vendor / "mmpose/configs/_base_/datasets/merged_COCO_AIC_MPII_mergable.py"
    for name in ("train_dataloader", "val_dataloader", "test_dataloader"):
        cfg[name].dataset.metainfo = dict(from_file=str(meta.resolve()))
    model = init_model(cfg, checkpoint=None, device="cpu")
    # Only the pinned, SHA256-verified official checkpoint may reach this loader.
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    if model.dataset_meta["num_keypoints"] != 23:
        raise ValueError("Unexpected dataset metadata")
    for j, name in BODY.items():
        if model.dataset_meta["keypoint_id2name"][j] != name:
            raise ValueError("Body joint mapping mismatch")
    torch.set_num_threads(4)
    return model


def run(args):
    from PIL import Image, ImageDraw
    manifest, boxes_cfg, regions = read(args.packet / "manifest.json"), read(args.boxes), read(args.regions)
    validate_boxes(boxes_cfg, manifest)
    if (regions.get("not_ground_truth") is not True or regions["source_sha256"] != manifest["source_sha256"]
            or [r["source_frame_index"] for r in regions["frames"]] != PLAN):
        raise ValueError("Region provenance mismatch")
    if digest(args.source) != manifest["source_sha256"] or digest(args.model) != MODEL_HASH:
        raise ValueError("Source/model changed")
    git = lambda *p: subprocess.check_output(["git", "-C", str(args.vendor), *p], text=True).strip()
    if git("rev-parse", "HEAD") != COMMIT or git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Vendor changed")
    sam_summary = read(args.sam / "summary.json")
    if sam_summary["source_sha256"] != manifest["source_sha256"]:
        raise ValueError("SAM source mismatch")
    images = {r["source_frame_index"]: r for r in manifest["images"]}
    for index in PLAN:
        if digest(args.packet / f"frames/{index:05d}.png") != images[index]["sha256"]:
            raise ValueError("Image hash mismatch")
    code = {"maskpose_probe.py": Path(__file__), **{n: Path(__file__).with_name(n) for n in ("recovery_probe.py", "topdown_pose_probe.py")}}
    provenance = {"source_sha256": manifest["source_sha256"], "model_sha256": MODEL_HASH,
                  "box_sha256": digest(args.boxes), "regions_sha256": digest(args.regions),
                  "manifest_sha256": digest(args.packet / "manifest.json"), "vendor_commit": COMMIT,
                  "sam_summary_sha256": digest(args.sam / "summary.json"),
                  "sam_masks_sha256": {str(i): digest(args.sam / f"masks/{i:06d}.png") for i in PLAN},
                  "planned_frames": PLAN, "conditions": list(CONDITIONS), "mask_alpha": .25,
                  "input_wh": [192, 256], "flip_test": True, "device": "cpu", "torch_threads": 4,
                  "visibility": "unverified", "config_overrides": "absolute metadata path; remove MaskBackground only in no_mask control",
                  "code_hashes": {n: digest(p) for n, p in code.items()},
                  "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()}}
    checkpoint, pending = pending_frames(args.output, provenance)
    verify_files(args.output, checkpoint)
    if checkpoint["status"] == "complete":
        if pending:
            raise ValueError("Incomplete checkpoint marked complete")
        print("Complete outputs verified; no model loaded or inference repeated.")
        return
    for name, path in code.items():
        target = args.output / ("runner_snapshot.py" if name == "maskpose_probe.py" else name)
        if not target.exists():
            shutil.copyfile(path, target)
    if pending:
        sys.path.insert(0, str(args.vendor.resolve()))
        from mmpose.apis import inference_topdown
        model = load_model(args.vendor, args.model)
        pipeline = copy.deepcopy(model.cfg.test_dataloader.dataset.pipeline)
        captured = []
        hook = model.data_preprocessor.register_forward_hook(lambda module, inputs, output: captured.append(output["inputs"].detach().cpu().numpy().copy()))
        try:
            for index in pending[:args.max_samples]:
                bgr = cv2.imread(str(args.packet / f"frames/{index:05d}.png"))
                height, width = images[index]["height"], images[index]["width"]
                if bgr is None or bgr.shape[:2] != (height, width):
                    raise ValueError("Image decode/dimensions mismatch")
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                boxes = next(f for f in boxes_cfg["frames"] if f["source_frame_index"] == index)["athletes"]
                boxes = [a["box_xyxy"] for a in boxes]
                developer = polygon_masks(next(f for f in regions["frames"] if f["source_frame_index"] == index), width, height)
                labels = cv2.imread(str(args.sam / f"masks/{index:06d}.png"), cv2.IMREAD_UNCHANGED)
                sam = label_masks(labels, width, height)
                masks = {"no_mask": np.ones_like(developer), "sam2_unverified": sam, "developer_coarse": developer}
                files, sheets, variants, all_xy, all_scores = {}, [], [], [], []
                for condition in CONDITIONS:
                    model.cfg.test_dataloader.dataset.pipeline = [p for p in pipeline if condition != "no_mask" or p["type"] != "MaskBackground"]
                    captured.clear()
                    start = time.perf_counter()
                    predictions = inference_topdown(model, bgr, bboxes=np.asarray(boxes, dtype=np.float32), masks=None if condition == "no_mask" else masks[condition])
                    elapsed = time.perf_counter() - start
                    xy = np.stack([p.pred_instances.keypoints[0] for p in predictions])
                    scores = np.stack([p.pred_instances.keypoint_scores[0] for p in predictions])
                    athletes = body_candidates(xy, scores, width, height)
                    if len(captured) != 1 or captured[0].shape != (2, 3, 256, 192):
                        raise ValueError("Actual preprocessed input capture failed")
                    actual = np.clip(captured[0].transpose(0, 2, 3, 1)*np.array([58.395, 57.12, 57.375])+np.array([123.675, 116.28, 103.53]), 0, 255).round().astype(np.uint8)
                    audit = Image.new("RGB", (1280, 310), "white")
                    draw = ImageDraw.Draw(audit)
                    for slot, target in enumerate(("A", "B")):
                        name = f"mask_{index:05d}_{condition}_{target}.png"
                        Image.fromarray(masks[condition][slot]*255).save(args.output / name)
                        files[name] = digest(args.output / name)
                        name = f"input_{index:05d}_{condition}_{target}.png"
                        Image.fromarray(actual[slot]).save(args.output / name)
                        files[name] = digest(args.output / name)
                        tint = rgb.copy()
                        mask = masks[condition][slot].astype(bool)
                        tint[mask] = (.65*tint[mask]+.35*np.array([0, 225, 150])).astype(np.uint8)
                        audit.paste(Image.fromarray(tint).resize((400, 225)), (slot*640, 48))
                        audit.paste(Image.fromarray(actual[slot]), (slot*640+430, 48))
                        draw.text((slot*640+8, 5), f"{condition} INPUT {target}: raw region (green); actual affine RGB (right)", fill="black")
                        draw.text((slot*640+8, 23), "Coarse/automatic regions are NOT ground truth; alpha=0.25 for masks", fill="black")
                    name = f"inputs_{index:05d}_{condition}.jpg"
                    audit.save(args.output / name, quality=95)
                    files[name] = digest(args.output / name)
                    sheet = draw_overlay(rgb, boxes, xy, scores, f"MaskPose-s | {condition} | {index}")
                    sheets.append(sheet)
                    name = f"pose_{index:05d}_{condition}.jpg"
                    sheet.save(args.output / name, quality=95)
                    files[name] = digest(args.output / name)
                    variants.append({"condition": condition, "athletes": athletes, "inference_seconds": elapsed,
                                     "raw_mask_area": [int(m.sum()) for m in masks[condition]]})
                    all_xy.append(xy)
                    all_scores.append(scores)
                path = args.output / f"frame_{index:05d}.npz"
                temporary = path.with_suffix(".tmp.npz")
                np.savez_compressed(temporary, xy=np.stack(all_xy), scores=np.stack(all_scores))
                os.replace(temporary, path)
                files[path.name] = digest(path)
                contact = Image.new("RGB", (1280, 408*len(sheets)), "white")
                for i, sheet in enumerate(sheets):
                    contact.paste(sheet, (0, 408*i))
                path = args.output / f"frame_{index:05d}.jpg"
                contact.save(path, quality=95)
                files[path.name] = digest(path)
                row = {"source_frame_index": index, "decoded_pts_s": images[index]["decoded_pts_s"],
                       "raw_image_sha256": images[index]["sha256"], "variants": variants,
                       "files": files, "preview_sha256": files[path.name], "not_ground_truth": True}
                path = args.output / f"frame_{index:05d}.json"
                atomic_json(path, row)
                checkpoint["completed"][str(index)] = digest(path)
                atomic_json(args.output / "checkpoint.json", checkpoint)
                print(f"Saved {index}: all three conditions; identity/visibility unverified.", flush=True)
        finally:
            hook.remove()
    if len(checkpoint["completed"]) == len(PLAN):
        summary = {"frames": 3, "conditions": list(CONDITIONS), "predicted_poses": 18,
                   "keypoints_per_pose": 23, "foot_landmarks_available": False,
                   "accuracy": None, "verified_identities": 0, "joint_measurements": 0,
                   "warning": "Coarse manual masks and previously failed automatic masks; not an oracle comparison or automatic identity recovery. No score-based success claim."}
        atomic_json(args.output / "summary.json", summary)
        checkpoint.update(status="complete", artifacts={"summary.json": digest(args.output / "summary.json")})
        atomic_json(args.output / "checkpoint.json", checkpoint)
    print(f"Checkpoint: {len(checkpoint['completed'])}/3 complete.")


def main():
    parser = argparse.ArgumentParser()
    for name in ("source", "packet", "boxes", "regions", "model", "vendor", "sam", "output"):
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
