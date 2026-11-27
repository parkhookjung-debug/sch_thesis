"""Bounded acquisition and raw-frame preparation for six user-provided videos."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np
from PIL import Image, ImageDraw

from recovery_probe import atomic_json, digest, read

IDS = ("msa-iDEgKUs", "goucySLD3Os", "7oqDK4kk4-I", "Ob6Jm8cmB_Q", "hC6CdluNUy8", "vghk73Trxtk")
FRACTIONS = (.10, .25, .40, .55, .70, .85)


def sample_indices(count):
    if type(count) is not int or count < 1:
        raise ValueError("Invalid decoded frame count")
    return sorted({min(count-1, int((count-1)*f)) for f in FRACTIONS})


def verify_receipt(folder, receipt):
    for name, expected in receipt.get("files", {}).items():
        if digest(folder / name) != expected:
            raise ValueError(f"Prepared artifact changed: {name}")
    if receipt["status"] == "prepared" and digest(Path(receipt["source_path"])) != receipt["source_sha256"]:
        raise ValueError("Video source changed")


def prepare_one(args, video_id, candidate, folder, media):
    reuse = args.project / "data/derived/youtube_smoke/hC6CdluNUy8/source.mp4"
    source = reuse if video_id == "hC6CdluNUy8" else folder / "source.mp4"
    metadata = {"title": candidate["title"], "webpage_url": candidate["canonical_url"], "metadata_origin": "existing_candidate_record"}
    if source != reuse:
        command = [sys.executable, "-B", "-m", "yt_dlp", "--ignore-config", "--no-playlist",
                   "--no-progress", "--no-overwrites", "--socket-timeout", "20", "--retries", "1",
                   "--fragment-retries", "1", "--max-filesize", "100M", "--js-runtimes", "node:D:\\node.exe",
                   "-f", "bestvideo[vcodec^=avc1][height<=1280][width<=1280]/bestvideo[ext=mp4][height<=1280][width<=1280]",
                   "--print-json", "-o", str(source), candidate["canonical_url"]]
        completed = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180)
        if completed.returncode or not source.is_file():
            raise RuntimeError("Public download failed (no login/cookies/bypass attempted): " + completed.stderr[-1500:])
        lines = [line for line in completed.stdout.splitlines() if line.startswith("{")]
        if not lines:
            raise RuntimeError("Missing downloader metadata")
        full = json.loads(lines[-1])
        metadata = {k: full.get(k) for k in ("id", "title", "channel", "channel_id", "upload_date", "duration", "width", "height", "fps", "format_id", "vcodec", "license", "webpage_url")}
    metadata["usage_permission"] = "unverified; public access is not permission"
    probe = media.probe_metadata(source, str(args.project / "tools/ffmpeg/bin/ffprobe.exe"))
    if probe["status"] != "ok":
        raise ValueError("Media probe failed")
    pts = media.extract_timestamps(source, str(args.project / "tools/ffmpeg/bin/ffprobe.exe"))
    if pts["status"] != "ok":
        raise ValueError("PTS needs review; do not manufacture times")
    indices = sample_indices(pts["frame_count"])
    (folder / "frames").mkdir(exist_ok=True)
    cap = cv2.VideoCapture(str(source))
    samples, count = [], 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if count in indices:
                name = f"frames/{count:05d}.png"
                if not cv2.imwrite(str(folder / name), frame):
                    raise RuntimeError("PNG save failed")
                samples.append({"source_frame_index": count, "pts_s": pts["frames"][count]["pts_s"],
                                "source_local_s": pts["frames"][count]["source_local_s"], "file": name,
                                "width": frame.shape[1], "height": frame.shape[0], "sha256": digest(folder / name),
                                "overlap_review": "unreviewed", "limb_visibility": "unreviewed",
                                "model_predictions": None, "ground_truth": None})
            count += 1
    finally:
        cap.release()
    if count != pts["frame_count"] or len(samples) != len(indices):
        raise ValueError("Decode/PTS frame count mismatch")
    sheet = Image.new("RGB", (1152, 896), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((10, 8), f"{video_id} | RAW DEVELOPMENT SAMPLES | NO POSE OR RISK LABELS", fill="black")
    for slot, row in enumerate(samples):
        x, y = (slot % 3)*384, 32+(slot // 3)*432
        image = Image.open(folder / row["file"]).convert("RGB")
        image.thumbnail((384, 390))
        sheet.paste(image, (x+(384-image.width)//2, y+32))
        draw.text((x+8, y+4), f"frame {row['source_frame_index']} | PTS {row['pts_s']:.3f}s", fill="black")
    sheet.save(folder / "contact_sheet.jpg", quality=95)
    for name, payload in (("metadata.json", metadata), ("probe.json", probe), ("timestamps.json", pts)):
        atomic_json(folder / name, payload)
    files = {name: digest(folder / name) for name in ("metadata.json", "probe.json", "timestamps.json", "contact_sheet.jpg")}
    files.update({r["file"]: r["sha256"] for r in samples})
    return {"status": "prepared", "video_id": video_id, "candidate_id": candidate["candidate_id"],
            "url": candidate["canonical_url"], "source_path": str(source.resolve()), "source_sha256": pts["sha256"],
            "reused_existing_file": source == reuse, "width": probe["width"], "height": probe["height"],
            "frame_count": count, "duration_s": pts["source_end_s"], "average_fps": probe["average_fps"],
            "samples": samples, "files": files, "not_ground_truth": True,
            "training_eligible": False, "training_blockers": ["usage_unverified", "pose_labels_unreviewed", "bout_athlete_duplicate_groups_unresolved"],
            "split": "development_only", "bout_id": None, "athlete_ids": [], "duplicate_group": None,
            "speed_status": "unknown", "shot_continuity": "unreviewed", "technique": "unverified", "injury_risk_label": None}


def run(args):
    sys.path.insert(0, str(args.project))
    from bjj_pilot import media
    candidates_path = args.project / "data/manifests/candidates.json"
    candidates = {parse_qs(urlsplit(r["canonical_url"]).query).get("v", [""])[0]: r for r in read(candidates_path)["candidates"]}
    if not set(IDS).issubset(candidates):
        raise ValueError("A requested candidate is missing")
    provenance = {"ids": list(IDS), "fractions": list(FRACTIONS), "candidates_sha256": digest(candidates_path),
                  "runner_sha256": digest(Path(__file__)), "helper_sha256": digest(Path(__file__).with_name("recovery_probe.py")),
                  "media_sha256": digest(Path(media.__file__)), "yt_dlp": importlib.metadata.version("yt-dlp")}
    path = args.output / "checkpoint.json"
    if path.exists():
        checkpoint = read(path)
        if checkpoint["provenance"] != provenance:
            raise ValueError("Inputs/code changed; use new output")
    else:
        if any(p.name != ".running.lock" for p in args.output.iterdir()):
            raise ValueError("Nonempty output without checkpoint")
        checkpoint = {"provenance": provenance, "receipts": {}}
        atomic_json(path, checkpoint)
        shutil.copyfile(Path(__file__), args.output / "runner_snapshot.py")
        shutil.copyfile(Path(__file__).with_name("recovery_probe.py"), args.output / "recovery_probe.py")
        shutil.copyfile(Path(media.__file__), args.output / "media_snapshot.py")
    for name, expected in (("runner_snapshot.py", provenance["runner_sha256"]), ("recovery_probe.py", provenance["helper_sha256"]), ("media_snapshot.py", provenance["media_sha256"])):
        if digest(args.output / name) != expected:
            raise ValueError("Snapshot changed")
    for video_id, expected in checkpoint["receipts"].items():
        receipt_path = args.output / video_id / "receipt.json"
        if digest(receipt_path) != expected:
            raise ValueError("Receipt changed")
        verify_receipt(receipt_path.parent, read(receipt_path))
    pending = [i for i in IDS if i not in checkpoint["receipts"]]
    for video_id in pending[:args.max_videos]:
        folder = args.output / video_id
        folder.mkdir(exist_ok=True)
        try:
            receipt = prepare_one(args, video_id, candidates[video_id], folder, media)
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
            receipt = {"status": "failed", "video_id": video_id, "url": candidates[video_id]["canonical_url"],
                       "error": str(exc), "training_eligible": False, "files": {}}
        atomic_json(folder / "receipt.json", receipt)
        checkpoint["receipts"][video_id] = digest(folder / "receipt.json")
        atomic_json(path, checkpoint)
        print(f"{video_id}: {receipt['status']}", flush=True)
    rows = [read(args.output / i / "receipt.json") for i in IDS if i in checkpoint["receipts"]]
    atomic_json(args.output / "inventory.json", {"videos": rows, "prepared": sum(r["status"] == "prepared" for r in rows),
                "planned": len(IDS), "remaining": len(IDS)-len(rows), "training_started": False,
                "warning": "Six links are not necessarily six independent bouts; no random frame split."})
    print(f"Receipts {len(rows)}/{len(IDS)}; prepared {sum(r['status']=='prepared' for r in rows)}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-videos", type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.max_videos <= 6:
        parser.error("max-videos must be 1..6")
    args.project = args.project.resolve()
    args.output = args.output.resolve()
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
