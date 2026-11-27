"""Read-only source inventory. Hash identity is separate from human review."""

import hashlib
import json
import math
import shutil
import subprocess
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".m4v", ".webm", ".mts", ".m2ts"}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def number(value):
    try:
        result = float(Fraction(str(value)))
        return result if math.isfinite(result) else None
    except (ValueError, TypeError, ZeroDivisionError):
        return None


def resolve_ffprobe(explicit=None):
    if explicit:
        path = Path(explicit).expanduser()
        if not path.is_file():
            raise ValueError(f"ffprobe executable not found: {path}")
        return str(path.resolve())
    bundled = Path(__file__).resolve().parents[1] / "tools" / "ffmpeg" / "bin" / "ffprobe.exe"
    if bundled.is_file():
        return str(bundled)
    return shutil.which("ffprobe")


def run_probe(executable, path, options, timeout=60):
    completed = subprocess.run(
        [executable, "-v", "error", *options, "-of", "json", str(Path(path).resolve())],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=timeout, check=False, shell=False,
    )
    if completed.returncode:
        raise ValueError(f"ffprobe failed: {completed.stderr.strip()[:1500]}")
    return json.loads(completed.stdout)


def probe_metadata(path, executable):
    if not executable:
        return {"status": "ffprobe_missing", "timing_status": "not_checked"}
    try:
        raw = run_probe(executable, path, ["-show_streams", "-show_format"])
        videos = [s for s in raw.get("streams", []) if s.get("codec_type") == "video"
                  and not s.get("disposition", {}).get("attached_pic")]
        if not videos:
            return {"status": "no_video_stream", "raw": raw}
        stream = videos[0]
        return {
            "status": "ok", "stream_index": stream["index"],
            "video_stream_count": len(videos), "width": stream.get("width"),
            "height": stream.get("height"), "codec": stream.get("codec_name"),
            "nominal_fps": number(stream.get("r_frame_rate")),
            "average_fps": number(stream.get("avg_frame_rate")),
            "stream_duration_s": number(stream.get("duration")),
            "container_duration_s": number(raw.get("format", {}).get("duration")),
            "time_base": stream.get("time_base"),
            "timing_status": "frame_pts_not_checked",
            "raw": raw,
        }
    except (OSError, subprocess.TimeoutExpired, ValueError, KeyError) as exc:
        return {"status": "probe_error", "error": str(exc)}


def hash_file(path):
    digest = hashlib.sha256()
    before = path.stat()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f"Source changed while hashing: {path}")
    return digest.hexdigest(), after.st_size


def scan_directory(root, previous=None, ffprobe=None):
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f"Input directory does not exist: {root}")
    previous = previous or {"schema_version": "1.0", "sources": []}
    if previous.get("schema_version") != "1.0" or not isinstance(previous.get("sources"), list):
        raise ValueError("Unsupported inventory format")
    sources = {}
    for row in previous["sources"]:
        digest = row.get("sha256", "")
        if len(digest) != 64 or row.get("source_id") != "src_" + digest or digest in sources:
            raise ValueError("Invalid or duplicate source identity in existing inventory")
        sources[digest] = {**row, "paths": list(row.get("paths", []))}
    files = sorted(p for p in root.rglob("*")
                   if p.is_file() and not p.is_symlink() and p.suffix.lower() in EXTENSIONS)
    scanned = []
    errors = []
    for path in files:
        try:
            digest, size = hash_file(path)
            absolute = str(path.resolve())
            for old_digest, old_row in sources.items():
                if old_digest != digest and absolute in old_row["paths"]:
                    old_row["paths"].remove(absolute)
                    history = list(old_row.get("historical_paths", []))
                    if absolute not in history:
                        history.append(absolute)
                    old_row["historical_paths"] = history
            row = sources.get(digest)
            if row is None:
                row = {
                    "source_id": "src_" + digest, "sha256": digest,
                    "size_bytes": size, "paths": [], "registered_at": utc_now(),
                    "review": {
                        "bout_id": None, "session_id": None, "athlete_ids": [],
                        "original_group_id": None, "domain": "unknown",
                        "usage_status": "unreviewed", "provenance": "",
                        "speed_status": "unknown", "notes": "",
                    },
                }
                sources[digest] = row
            if absolute not in row["paths"]:
                row["paths"].append(absolute)
            row["metadata"] = probe_metadata(path, ffprobe)
            row["last_scanned_at"] = utc_now()
            scanned.append(row["source_id"])
        except (OSError, ValueError) as exc:
            errors.append({"path": str(path), "error": str(exc)})
    return {
        "schema_version": "1.0", "sources": sorted(sources.values(), key=lambda r: r["source_id"]),
        "last_scan": {"at": utc_now(), "root": str(root), "file_count": len(files),
                      "unique_sources_seen": len(set(scanned)), "errors": errors},
    }


def extract_timestamps(path, executable):
    if not executable:
        raise ValueError("ffprobe is required for frame timestamps")
    metadata = probe_metadata(path, executable)
    if metadata.get("status") != "ok":
        raise ValueError(f"Cannot inspect timestamps: {metadata.get('status')}")
    raw = run_probe(executable, path, [
        "-select_streams", str(metadata["stream_index"]), "-show_frames",
        "-show_entries", "frame=pts_time,best_effort_timestamp_time,duration_time",
    ], timeout=180)
    frames = raw.get("frames", [])
    origin = None
    last = None
    last_known = None
    missing = 0
    nonincreasing = 0
    rows = []
    deltas = []
    for index, frame in enumerate(frames):
        pts = number(frame.get("pts_time"))
        if pts is None:
            missing += 1
        else:
            if origin is None:
                origin = pts
            if last_known is not None and pts <= last_known:
                nonincreasing += 1
            if last is not None:
                delta = pts - last
                if delta > 0:
                    deltas.append(delta)
            last_known = pts
        rows.append({"frame_index": index, "pts_s": pts,
                     "source_local_s": None if pts is None else pts - origin,
                     "best_effort_pts_s": number(frame.get("best_effort_timestamp_time")),
                     "duration_s": number(frame.get("duration_time"))})
        last = pts
    final = rows[-1] if rows else {}
    end = None
    if final.get("source_local_s") is not None and (final.get("duration_s") or 0) > 0:
        end = final["source_local_s"] + final["duration_s"]
    return {
        "schema_version": "1.0", "path": str(Path(path).resolve()),
        "sha256": hash_file(Path(path))[0], "stream_index": metadata["stream_index"],
        "pts_origin_s": origin, "source_end_s": end,
        "status": "ok" if rows and not missing and not nonincreasing else "needs_review",
        "missing_pts_count": missing, "nonincreasing_pts_count": nonincreasing,
        "frame_count": len(rows), "min_positive_delta_s": min(deltas) if deltas else None,
        "max_positive_delta_s": max(deltas) if deltas else None,
        "note": "best_effort is retained separately, never substituted for PTS; delta range is not a VFR verdict",
        "frames": rows,
    }
