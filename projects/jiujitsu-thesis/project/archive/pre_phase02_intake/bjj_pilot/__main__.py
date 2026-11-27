"""Run with python -m bjj_pilot from the project directory."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .analysis import agreement, grouping
from .media import extract_timestamps, resolve_ffprobe, scan_directory
from .storage import read_json, write_json
from .validation import validate


def parser():
    root = argparse.ArgumentParser(description="BJJ Phase 2 pilot dataset tools")
    commands = root.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor", help="Inspect runtime without installing packages")
    doctor.add_argument("--ffprobe")
    scan = commands.add_parser("scan", help="Hash and inspect local source videos")
    scan.add_argument("--input", required=True, type=Path)
    scan.add_argument("--inventory", required=True, type=Path)
    scan.add_argument("--ffprobe")
    timestamps = commands.add_parser("timestamps", help="Read actual per-frame PTS")
    timestamps.add_argument("--input", required=True, type=Path)
    timestamps.add_argument("--output", required=True, type=Path)
    timestamps.add_argument("--ffprobe")
    timestamps.add_argument("--replace", action="store_true")
    for name in ("validate", "agreement"):
        command = commands.add_parser(name)
        command.add_argument("--dataset", required=True, type=Path)
        command.add_argument("--inventory", required=True, type=Path)
        command.add_argument("--protocol", type=Path, default=Path("config/research_protocol.json"))
        command.add_argument("--output", type=Path)
        command.add_argument("--replace", action="store_true")
        if name == "agreement":
            command.add_argument("--annotators", nargs=2, required=True)
    groups = commands.add_parser("groups", help="Audit source/athlete connected components")
    groups.add_argument("--inventory", required=True, type=Path)
    groups.add_argument("--output", type=Path)
    groups.add_argument("--replace", action="store_true")
    return root


def execute(args):
    if args.command == "doctor":
        executable = resolve_ffprobe(args.ffprobe)
        version = None
        if executable:
            version = subprocess.run([executable, "-version"], capture_output=True,
                                     text=True, encoding="utf-8", errors="replace",
                                     check=True, timeout=15).stdout.splitlines()[0]
        return {"python": sys.version.split()[0], "python_executable": sys.executable,
                "ffprobe": executable, "ffprobe_version": version,
                "inventory_and_annotation_tools_ready": sys.version_info >= (3, 10),
                "video_metadata_and_pts_ready": executable is not None}, 0
    if args.command == "scan":
        before = read_json(args.inventory) if args.inventory.exists() else None
        result = scan_directory(args.input, before, resolve_ffprobe(args.ffprobe))
        if before is not None:
            # A snapshot preserves manual source review before refreshing generated metadata.
            backup = args.inventory.with_name(args.inventory.name + ".before-scan.json")
            if not backup.exists():
                write_json(backup, before)
        write_json(args.inventory, result, replace=before is not None)
        seen = result["last_scan"]["unique_sources_seen"]
        statuses = {}
        for source in result["sources"]:
            status = source.get("metadata", {}).get("status", "unknown")
            statuses[status] = statuses.get(status, 0) + 1
        return {"inventory": str(args.inventory.resolve()), "last_scan": result["last_scan"],
                "total_unique_sources": len(result["sources"]), "metadata_status_counts": statuses,
                "note": "No videos found" if not seen else "Sources registered; human review remains separate"}, 1 if result["last_scan"]["errors"] else 0
    if args.command == "timestamps":
        if not args.input.is_file():
            raise ValueError("Input video does not exist")
        if args.input.resolve() == args.output.resolve():
            raise ValueError("Output must not overwrite source video")
        result = extract_timestamps(args.input, resolve_ffprobe(args.ffprobe))
        write_json(args.output, result, replace=args.replace)
        return {key: value for key, value in result.items() if key != "frames"}, 0 if result["status"] == "ok" else 1
    inventory = read_json(args.inventory)
    if args.command == "groups":
        result = grouping(inventory)
        code = 0
    else:
        dataset, protocol = read_json(args.dataset), read_json(args.protocol)
        result = validate(dataset, inventory, protocol)
        code = 0 if result["valid"] else 1
        if args.command == "agreement":
            if not result["valid"]:
                return result, 1
            result = agreement(dataset, *args.annotators)
            code = 0 if result["paired_duration_s"] else 1
    if args.output:
        inputs = [args.inventory, getattr(args, "dataset", None), getattr(args, "protocol", None)]
        if any(path is not None and path.resolve() == args.output.resolve() for path in inputs):
            raise ValueError("Report output must not overwrite input data")
        write_json(args.output, result, replace=args.replace)
    return result, code


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        result, code = execute(args)
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as exc:
        result, code = {"error": str(exc)}, 2
    print(json.dumps(result, ensure_ascii=True, indent=2, allow_nan=False))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
