"""Bounded CoTracker3 probe with stage checkpoints; no verified anatomy or identity."""
import argparse
from collections import Counter
from functools import partial
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np

from recovery_probe import atomic_json, digest, read


COMMIT = "82e02e8029753ad4ef13cf06be7f4fc5facdda4d"
WEIGHT_HASH = "2670d4562ed69326dda775a26e54883925cd11b6fc9b24cb7aa9f8078bce7834"
MAX_FRAMES = 181


def validate_frame_count(frames):
    if type(frames) is not int or not 2 <= frames <= MAX_FRAMES:
        raise ValueError(f"This bounded probe permits 2..{MAX_FRAMES} frames")


def select_queries(tracks, count=16):
    selected = []
    for athlete in "AB":
        candidates = [p for p in tracks if p["seed_athlete_id"] == athlete]
        if len(candidates) < count:
            raise ValueError("Not enough initial points for both athletes")
        xy = np.asarray([p["xy"] for p in candidates], dtype=float)
        indices = [0]
        while len(indices) < count:
            distance = np.min(((xy[:, None] - xy[indices][None])**2).sum(axis=2), axis=1)
            distance[indices] = -1
            indices.append(int(np.argmax(distance)))
        selected.extend(candidates[i] for i in indices)
    return selected


def scale_points(xy, source_wh, target_wh):
    if min(*source_wh, *target_wh) <= 1:
        raise ValueError("Dimensions must exceed one")
    return np.asarray(xy, dtype=np.float32) * ((np.asarray(target_wh)-1)/(np.asarray(source_wh)-1))


def validate_predictions(xy, visible, frames, points):
    if xy.shape != (frames, points, 2) or visible.shape != (frames, points):
        raise ValueError("Unexpected model output shape")
    if not np.isfinite(xy).all() or visible.dtype != np.bool_:
        raise ValueError("Invalid coordinates or visibility type")


def validate_raw_visibility(raw, visible):
    if raw.shape != visible.shape or not np.isfinite(raw).all() or np.any((raw < 0) | (raw > 1)):
        raise ValueError("Invalid raw visibility output")
    if not np.array_equal(raw[1:] > .9, visible[1:]):
        raise ValueError("Predictor visibility threshold contract changed")


def source_frames(source, count):
    cap = cv2.VideoCapture(str(source))
    try:
        for index in range(count):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Source decode failed at {index}")
            yield frame
    finally:
        cap.release()


def infer(args, selected, checkpoint):
    import torch
    import torch.nn.functional as functional
    sys.path.insert(0, str(args.vendor.resolve()))
    from cotracker.predictor import CoTrackerPredictor

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for this bounded experiment")
    torch.manual_seed(0)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    predictor = CoTrackerPredictor(checkpoint=str(args.model), offline=True, v2=False).eval().cuda()
    # Limit feature-encoder batching without modifying vendor files or model weights.
    model_forward = partial(predictor.model.forward, fmaps_chunk_size=8)
    raw_outputs = {}

    def capture_forward(*positional, **keywords):
        output = model_forward(*positional, **keywords)
        raw_outputs["raw_visibility"] = output[1][0, :, :len(selected)].detach().cpu().numpy().copy()
        raw_outputs["raw_confidence"] = output[2][0, :, :len(selected)].detach().cpu().numpy().copy()
        return output

    predictor.model.forward = capture_forward
    model_h, model_w = predictor.interp_shape
    video, original_wh = [], None
    for frame in source_frames(args.source, args.frames):
        original_wh = (frame.shape[1], frame.shape[0])
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1)[None].float()
        video.append(functional.interpolate(tensor, (model_h, model_w), mode="bilinear", align_corners=True)[0])
    queries_xy = scale_points([p["xy"] for p in selected], original_wh, (model_w, model_h))
    queries = np.column_stack([np.zeros(len(selected)), queries_xy]).astype(np.float32)
    with torch.inference_mode():
        tracks, visibility = predictor(torch.stack(video)[None].cuda(),
                                        queries=torch.from_numpy(queries)[None].cuda())
    torch.cuda.synchronize()
    xy = scale_points(tracks[0].cpu().numpy(), (model_w, model_h), original_wh).astype(np.float32)
    visible = visibility[0].cpu().numpy()
    validate_predictions(xy, visible, args.frames, len(selected))
    validate_raw_visibility(raw_outputs["raw_visibility"], visible)
    if not np.allclose(xy[0], [p["xy"] for p in selected], atol=.01):
        raise ValueError("Initial query coordinate mapping mismatch")
    temporary = args.output / "predictions.tmp.npz"
    np.savez_compressed(temporary, xy=xy, visible=visible, **raw_outputs)
    os.replace(temporary, args.output / "predictions.npz")
    checkpoint.update(stage="predicted", prediction_sha256=digest(args.output / "predictions.npz"),
                      inference_seconds=time.perf_counter()-start,
                      cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                      device=torch.cuda.get_device_name(0), model_input_hw=[model_h, model_w])
    atomic_json(args.output / "checkpoint.json", checkpoint)
    print("Prediction saved; rendering can resume without GPU inference.", flush=True)


def render(args, selected, checkpoint, base_records):
    from PIL import Image
    data = np.load(args.output / "predictions.npz", allow_pickle=False)
    xy, visible = data["xy"], data["visible"]
    validate_predictions(xy, visible, args.frames, len(selected))
    data.close()
    records, contacts = [], []
    encoder = None
    final_video = args.output / "point_tracking.mp4"
    temporary_video = args.output / "point_tracking.partial.mp4"
    chosen_frames = sorted({0, args.frames//4, args.frames//2, args.frames-1})
    fps = checkpoint["provenance"]["fps"]
    try:
        for index, frame in enumerate(source_frames(args.source, args.frames)):
            h, w = frame.shape[:2]
            if encoder is None:
                encoder = subprocess.Popen([str(args.ffmpeg), "-v", "error", "-y", "-f", "rawvideo",
                    "-pix_fmt", "bgr24", "-s", f"{w}x{h+80}", "-r", str(fps), "-i", "pipe:0",
                    "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "22", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(temporary_video)], stdin=subprocess.PIPE)
            lk = read(args.flow / f"frame_{index:05d}.json")
            alive = {p["point_id"] for p in lk["point_tracks"]}
            canvas = cv2.copyMakeBorder(frame, 80, 0, 0, 0, cv2.BORDER_CONSTANT)
            points, visible_counts, lk_counts = [], Counter(), Counter()
            for slot, seed in enumerate(selected):
                x, y = map(float, xy[index, slot])
                in_frame = 0 <= x < w and 0 <= y < h
                shown = bool(visible[index, slot]) and in_frame
                athlete = seed["seed_athlete_id"]
                visible_counts[athlete] += int(shown)
                lk_counts[athlete] += int(seed["point_id"] in alive)
                points.append({"point_id": seed["point_id"], "seed_athlete_id": athlete,
                               "xy": [x, y], "model_visible": bool(visible[index, slot]),
                               "in_frame": in_frame, "lk_survives": seed["point_id"] in alive,
                               "identity_verified": False})
                if in_frame:
                    color = ((220, 90, 230) if athlete == "A" else (30, 220, 230)) if shown else (120,120,120)
                    cv2.drawMarker(canvas, (round(x), round(y)+80), color,
                                   cv2.MARKER_CROSS if not shown else cv2.MARKER_DIAMOND, 9, 2)
            cv2.putText(canvas, f"frame {index} | CoTracker visible A={visible_counts['A']}/16 B={visible_counts['B']}/16 | NOT accuracy",
                        (12, 27), cv2.FONT_HERSHEY_SIMPLEX, .62, (255,255,255), 1, cv2.LINE_AA)
            cv2.putText(canvas, f"Same-query LK survivors A={lk_counts['A']} B={lk_counts['B']} | No verified identity or joints",
                        (12, 57), cv2.FONT_HERSHEY_SIMPLEX, .59, (220,220,220), 1, cv2.LINE_AA)
            encoder.stdin.write(canvas.tobytes())
            records.append({"source_frame_index": index, "decoded_pts_s": base_records[index]["decoded_pts_s"],
                            "points": points, "visible_in_frame_counts": dict(visible_counts),
                            "lk_same_query_survivors": dict(lk_counts), "joint_keypoints": None})
            if index in chosen_frames:
                im = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
                im.save(args.output / f"sample_{index:05d}.jpg", quality=94)
                im.thumbnail((640,400))
                contacts.append(im)
        encoder.stdin.close()
        if encoder.wait(timeout=60):
            raise RuntimeError("Video encode failed")
        os.replace(temporary_video, final_video)
    finally:
        if encoder is not None and encoder.poll() is None:
            encoder.kill()
            encoder.wait()
    sheet = Image.new("RGB", (1280,800))
    for i, im in enumerate(contacts):
        sheet.paste(im, ((i%2)*640,(i//2)*400))
    sheet.save(args.output / "contact_sheet.jpg", quality=94)
    atomic_json(args.output / "tracks.json", records)
    subprocess.run([str(args.ffmpeg), "-v", "error", "-i", str(final_video), "-f", "null", "-"], check=True)
    cap = cv2.VideoCapture(str(final_video))
    count = 0
    while cap.read()[0]:
        count += 1
    cap.release()
    if count != args.frames:
        raise ValueError("Output video frame count mismatch")
    checkpoint.update(stage="complete", rendered_frames=count,
                      artifacts={name: digest(args.output / name) for name in
                                 ("tracks.json", "point_tracking.mp4", "contact_sheet.jpg")})
    atomic_json(args.output / "checkpoint.json", checkpoint)
    print(json.dumps({"frames": count, "final_visible": records[-1]["visible_in_frame_counts"],
                      "final_lk_same_queries": records[-1]["lk_same_query_survivors"],
                      "inference_seconds": checkpoint["inference_seconds"],
                      "peak_cuda_bytes": checkpoint["cuda_peak_allocated_bytes"]}), flush=True)


def run(args):
    import torch
    validate_frame_count(args.frames)
    commit = subprocess.check_output(["git", "-C", str(args.vendor), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(args.vendor), "status", "--porcelain", "--untracked-files=no"], text=True)
    if commit != COMMIT or dirty.strip():
        raise ValueError("Vendor revision differs or tracked vendor files changed")
    if digest(args.model) != WEIGHT_HASH:
        raise ValueError("Weight hash mismatch")
    base_summary = read(args.baseline / "summary.json")
    base_records = read(args.baseline / "tracks.json")
    if digest(args.source) != base_summary["source_sha256"]:
        raise ValueError("Source hash mismatch")
    flow_checkpoint = read(args.flow / "checkpoint.json")
    if flow_checkpoint["provenance"]["source_sha256"] != base_summary["source_sha256"]:
        raise ValueError("Flow baseline source mismatch")
    for i in range(args.frames):
        file = args.flow / f"frame_{i:05d}.json"
        if digest(file) != flow_checkpoint["completed"].get(str(i)):
            raise ValueError("Flow baseline record differs")
    selected = select_queries(read(args.flow / "frame_00000.json")["point_tracks"])
    provenance = {"source_sha256": base_summary["source_sha256"], "vendor_commit": commit,
                  "model_sha256": WEIGHT_HASH, "frames": args.frames, "fps": base_summary["fps"],
                  "source_records_sha256": digest(args.baseline / "tracks.json"),
                  "flow_checkpoint_sha256": digest(args.flow / "checkpoint.json"),
                  "code_sha256": digest(Path(__file__)),
                  "helper_sha256": digest(Path(__file__).with_name("recovery_probe.py")),
                  "torch_version": torch.__version__, "opencv_version": cv2.__version__, "numpy_version": np.__version__,
                  "mode": "offline, full short clip lookahead, FP32", "fmaps_chunk_size": 8,
                  "visibility": "official predictor boolean threshold >0.9; query frame forced visible",
                  "raw_diagnostics": "visibility and auxiliary confidence heads captured; neither is calibrated identity accuracy",
                  "queries": selected, "license": "CC-BY-NC-4.0; local research experiment"}
    args.output.mkdir(parents=True, exist_ok=True)
    lock = args.output / ".running.lock"
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(descriptor)
    try:
        path = args.output / "checkpoint.json"
        if path.exists():
            checkpoint = read(path)
            if checkpoint["provenance"] != provenance:
                raise ValueError("Experiment changed; choose a new output directory")
        else:
            if any(p.name != ".running.lock" for p in args.output.iterdir()):
                raise ValueError("Nonempty output has no checkpoint")
            checkpoint = {"stage": "prepared", "provenance": provenance}
            atomic_json(path, checkpoint)
        if checkpoint["stage"] in ("predicted", "complete"):
            if digest(args.output / "predictions.npz") != checkpoint["prediction_sha256"]:
                raise ValueError("Saved prediction changed")
        if checkpoint["stage"] == "complete":
            for name, expected in checkpoint["artifacts"].items():
                if digest(args.output / name) != expected:
                    raise ValueError(f"Completed output changed: {name}")
            print("Complete outputs verified; no GPU inference or rendering repeated.")
            return
        if checkpoint["stage"] == "prepared":
            infer(args, selected, checkpoint)
        render(args, selected, checkpoint, base_records)
    finally:
        lock.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "baseline", "flow", "vendor", "model", "output", "ffmpeg"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--frames", type=int, default=61)
    run(parser.parse_args())
