"""Independent-frame pose feasibility check; no athlete IDs or injury labels."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import subprocess


MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"
EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
         (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
         (27, 29), (29, 31), (27, 31), (24, 26), (26, 28),
         (28, 30), (30, 32), (28, 32)]
LOWER = {23: "LH", 24: "RH", 25: "LK", 26: "RK", 27: "LA",
         28: "RA", 29: "LHeel", 30: "RHeel", 31: "LToe", 32: "RToe"}


def accepted(point, threshold=0.5):
    keys = ("x", "y", "visibility", "presence")
    if any(point.get(key) is None or not math.isfinite(point[key]) for key in keys):
        return False
    return (0 <= point["x"] <= 1 and 0 <= point["y"] <= 1
            and point["visibility"] >= threshold and point["presence"] >= threshold)


def validate_pts(frames):
    pts = [float(frame["best_effort_timestamp_time"]) for frame in frames]
    if not pts or any(not math.isfinite(t) for t in pts):
        raise ValueError("Missing or nonfinite decoded timestamps")
    if any(b <= a for a, b in zip(pts, pts[1:])):
        raise ValueError("Decoded timestamps must be strictly increasing")
    return pts


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(args):
    import cv2
    import mediapipe as mp
    import numpy as np
    from PIL import Image, ImageDraw

    if args.stride < 1:
        raise ValueError("stride must be positive")
    if not 0 <= args.threshold <= 1:
        raise ValueError("threshold must be in [0, 1]")
    if args.output.exists():
        raise FileExistsError("Use a new output directory; previous runs are preserved")
    for path in (args.source, args.model, args.ffprobe, args.ffmpeg):
        if not path.is_file():
            raise FileNotFoundError(path)
    probe = json.loads(subprocess.check_output([
        str(args.ffprobe), "-v", "error", "-select_streams", "v:0",
        "-show_streams", "-show_format", "-show_frames", "-show_entries",
        "frame=best_effort_timestamp_time:stream=width,height,avg_frame_rate:format=duration",
        "-of", "json", str(args.source)], text=True))
    pts = validate_pts(probe["frames"])
    stream = probe["streams"][0]
    width, height = stream["width"], stream["height"]
    rate_n, rate_d = map(int, stream["avg_frame_rate"].split("/"))
    output_rate = rate_n / rate_d / args.stride
    if output_rate <= 0:
        raise ValueError("Invalid frame rate")
    args.output.mkdir(parents=True)
    write_json(args.output / "probe.json", probe)
    capture = cv2.VideoCapture(str(args.source))
    if not capture.isOpened():
        raise RuntimeError("Cannot open source")
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.model)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_poses=4, min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5)
    sampled_indices = list(range(0, len(pts), args.stride))
    contact_times = [1, 4, 8, 12, 16, 20, 24, 32, 40, 48, 60, 70]
    contact_indices = {min(sampled_indices, key=lambda i: abs(pts[i] - pts[0] - t))
                       for t in contact_times}
    colors = [(50, 220, 80), (250, 170, 40), (210, 80, 220), (40, 210, 230)]
    counts, gate_counts = Counter(), Counter()
    results, contacts = [], []
    frame_index = 0
    encoder = None
    try:
        encoder = subprocess.Popen([
            str(args.ffmpeg), "-v", "error", "-n", "-f", "rawvideo",
            "-pix_fmt", "bgr24", "-s", f"{width}x{height + 64}",
            "-r", str(output_rate), "-i", "pipe:0", "-an", "-c:v", "libx264",
            "-preset", "fast", "-crf", "22", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(args.output / "overlay.mp4")], stdin=subprocess.PIPE)
        with mp.tasks.vision.PoseLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if frame_index >= len(pts):
                    raise RuntimeError("More decoded frames than ffprobe timestamps")
                if frame_index % args.stride:
                    frame_index += 1
                    continue
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                detected = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                poses = []
                canvas = np.zeros((height + 64, width, 3), dtype=np.uint8)
                canvas[64:] = frame
                t = pts[frame_index] - pts[0]
                for slot, landmarks in enumerate(detected.pose_landmarks):
                    points = [{"x": float(p.x), "y": float(p.y), "z_model": float(p.z),
                               "visibility": float(p.visibility), "presence": float(p.presence)}
                              for p in landmarks]
                    for point in points:
                        point["passes_score_gate"] = accepted(point, args.threshold)
                    poses.append({"detection_slot": slot, "athlete_id": None, "landmarks": points})
                    color = colors[slot % len(colors)]
                    def xy(index):
                        return (round(points[index]["x"] * (width - 1)),
                                round(points[index]["y"] * (height - 1)) + 64)
                    for a, b in EDGES:
                        if points[a]["passes_score_gate"] and points[b]["passes_score_gate"]:
                            cv2.line(canvas, xy(a), xy(b), color, 2, cv2.LINE_AA)
                    for index, point in enumerate(points):
                        if point["passes_score_gate"]:
                            cv2.circle(canvas, xy(index), 4 if index in LOWER else 2, color, -1)
                            if index in LOWER:
                                cv2.putText(canvas, LOWER[index], xy(index), cv2.FONT_HERSHEY_SIMPLEX,
                                            0.35, (255, 255, 255), 1, cv2.LINE_AA)
                    anchors = [i for i in (11, 12, 23, 24) if points[i]["passes_score_gate"]]
                    if anchors:
                        x, y = xy(anchors[0])
                        cv2.putText(canvas, f"D{slot + 1}", (x, max(82, y - 12)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    for index in LOWER:
                        if points[index]["passes_score_gate"]:
                            gate_counts[LOWER[index]] += 1
                counts[len(poses)] += 1
                cv2.putText(canvas, f"t={t:.3f}s | poses={len(poses)} | D = frame-local detection, NOT athlete ID",
                            (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(canvas, "POSE SMOKE TEST | score-gated estimates, not verified joints | NO injury score",
                            (12, 49), cv2.FONT_HERSHEY_SIMPLEX, 0.53, (200, 200, 200), 1, cv2.LINE_AA)
                encoder.stdin.write(canvas.tobytes())
                results.append({"source_frame_index": frame_index, "decoded_pts_s": pts[frame_index],
                                "relative_time_s": t, "poses": poses})
                if frame_index in contact_indices:
                    image = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
                    image.save(args.output / f"sample_{frame_index:05d}.jpg", quality=92)
                    image.thumbnail((640, 392))
                    contacts.append(image)
                if len(results) % 50 == 0:
                    print(f"Processed {len(results)} samples; source t={t:.1f}s", flush=True)
                frame_index += 1
        if frame_index != len(pts):
            raise RuntimeError(f"Frame/PTS mismatch: decoded {frame_index}, probed {len(pts)}")
        encoder.stdin.close()
        if encoder.wait(timeout=60) != 0:
            raise RuntimeError("Overlay encoding failed")
    finally:
        capture.release()
        if encoder is not None and encoder.poll() is None:
            encoder.kill()
            encoder.wait()
    write_json(args.output / "landmarks.json", results)
    sheet = Image.new("RGB", (1280, math.ceil(len(contacts) / 2) * 392), "#181818")
    for index, image in enumerate(contacts):
        sheet.paste(image, ((index % 2) * 640, (index // 2) * 392))
    sheet.save(args.output / "contact_sheet.jpg", quality=92)
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(), "status": "exploratory_only",
        "source": str(args.source.resolve()), "source_sha256": sha256(args.source),
        "model_url": MODEL_URL, "model_sha256": sha256(args.model),
        "packages": {p: importlib.metadata.version(p) for p in
                     ("mediapipe", "opencv-contrib-python", "numpy", "pillow", "yt-dlp")},
        "mode": "IMAGE: independent samples, no temporal ID association", "num_poses_limit": 4,
        "score_threshold": args.threshold, "source_frame_count": frame_index,
        "source_duration_s": float(probe["format"]["duration"]),
        "source_width": width, "source_height": height, "source_average_fps": rate_n / rate_d,
        "stride_frames": args.stride, "sampled_frames": len(results),
        "detection_count_histogram": dict(sorted(counts.items())),
        "total_detection_instances": sum(k * v for k, v in counts.items()),
        "lower_limb_score_gate_counts_over_detection_instances": dict(gate_counts),
        "overlay_fps": output_rate,
        "limitations": ["No ground truth: counts are not accuracy or athlete recall",
                        "Referee/spectators may be detected; slots are not athlete IDs",
                        "Score gates do not prove visibility, correct anatomy or association",
                        "2D/3D joint angles, angular velocity and injury labels not computed",
                        "Edited source speed/cuts/replays unverified; no derivative features",
                        "Overlay uses constant-rate sampled playback; JSON retains decoded timestamps",
                        "YouTube derivative, not camera original; research usage permission unconfirmed"]}
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "model", "ffprobe", "ffmpeg", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--stride", type=int, default=6)
    parser.add_argument("--threshold", type=float, default=0.5)
    run(parser.parse_args())
