"""Small, non-training BJJ domain-adaptation packet using official sources."""
import argparse
from collections import Counter
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import urllib.request
import zipfile
import zlib

from PIL import Image, ImageDraw

from recovery_probe import atomic_json, digest, read

ANNOTATIONS_URL = "https://data.vicos.si/datasets/JuiJuitsu/annotations.json"
IMAGES_URL = "https://data.vicos.si/datasets/JuiJuitsu/images.zip"
HARMONY_REVISION = "3fedb23fd9d1a92541d98ccbce025c695bd752e4"


class RangeFile(io.RawIOBase):
    """Seekable bounded HTTP byte ranges consumed by Python's zipfile parser."""
    def __init__(self, url, budget=32*1024*1024):
        self.url, self.position, self.transferred, self.budget = url, 0, 0, budget
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=30) as response:
            self.size = int(response.headers["Content-Length"])
            self.etag = response.headers.get("ETag")

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        if whence not in (0, 1, 2):
            raise ValueError("Invalid whence")
        target = offset + (0 if whence == 0 else self.position if whence == 1 else self.size)
        if target < 0:
            raise ValueError("Negative seek")
        self.position = target
        return target

    def read(self, size=-1):
        size = max(0, self.size-self.position) if size < 0 else min(size, max(0, self.size-self.position))
        if not size:
            return b""
        if self.transferred + size > self.budget:
            raise ValueError("Remote archive byte budget exceeded; no full download")
        start, end = self.position, self.position+size-1
        headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
        if self.etag:
            headers["If-Match"] = self.etag
        with urllib.request.urlopen(urllib.request.Request(self.url, headers=headers), timeout=60) as response:
            if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{self.size}":
                raise ValueError("Server did not honor exact range; full response rejected")
            if self.etag and response.headers.get("ETag") != self.etag:
                raise ValueError("Archive changed during ranged access")
            content = response.read(size+1)
        if len(content) != size:
            raise ValueError("Incomplete range")
        self.transferred += size
        self.position += size
        return content


def adapt_pose(raw):
    if not isinstance(raw, list) or len(raw) != 17:
        raise ValueError("Expected COCO body 17, not a foot schema")
    points = []
    for item in raw:
        if len(item) != 3 or any(type(x) not in (int, float) or not math.isfinite(x) for x in item):
            raise ValueError("Malformed published pose")
        points.append({"xy": item[:2], "model_score": item[2], "visibility": "unreviewed", "label_origin": "publisher_model_candidate"})
    return {"coco17_candidates": points, "maskpose23_candidates": points + [None]*6,
            "foot_landmarks": None, "mask": None, "human_review": "pending", "training_eligible": False}


def training_blockers(row):
    blockers = []
    for name in ("usage_cleared", "image_verified", "labels_reviewed", "group_verified"):
        if row.get(name) is not True:
            blockers.append(name)
    if row.get("split") not in ("train", "validation", "test"):
        blockers.append("split_unassigned")
    if row.get("task") == "mask_conditioned_pose" and row.get("mask_verified") is not True:
        blockers.append("mask_missing_or_unreviewed")
    return blockers


def select_rows(rows, limit):
    selected, seen = [], set()
    # Round-robin positions across sequence prefixes, not random adjacent frames.
    grouped = {}
    for row in rows:
        if not re.fullmatch(r"\d{7}", row.get("image", "")):
            raise ValueError("Unexpected publisher image id")
        if "pose1" not in row or "pose2" not in row:
            continue
        key = (row["image"][:2], row["position"])
        grouped.setdefault(key, []).append(row)
    keys = sorted(grouped, key=lambda k: (k[1], k[0]))
    positions = sorted({k[1] for k in keys})
    for position in positions:
        candidates = [k for k in keys if k[1] == position]
        key = min(candidates, key=lambda k: (k[0] in seen, k[0]))
        block = grouped[key]
        selected.append(block[len(block)//2])
        seen.add(key[0])
        if len(selected) == limit:
            break
    return selected


def run(args):
    if args.output.exists():
        manifest = read(args.output / "manifest.json")
        if digest(args.annotations) != manifest["annotations_sha256"] or digest(Path(__file__)) != manifest["runner_sha256"]:
            raise ValueError("Input/code changed; use new output")
        for name, expected in manifest["files"].items():
            if digest(args.output / name) != expected:
                raise ValueError("Output changed")
        print("Public preparation verified; no network access or repeated conversion.")
        return
    rows = read(args.annotations)
    selected = select_rows(rows, args.limit)
    poses = [{"image_id": r["image"], "sequence_prefix_unresolved": r["image"][:2],
              "publisher_position_label": r["position"], "frame": r["frame"],
              "poses": {k: adapt_pose(r[k]) for k in ("pose1", "pose2") if k in r},
              "usage_cleared": False, "image_verified": False, "labels_reviewed": False,
              "group_verified": False, "split": "quarantine", "task": "mask_conditioned_pose", "mask_verified": False}
             for r in selected]
    destination = args.output
    args.output = destination.with_name(destination.name + ".building")
    build_state = {"annotations_sha256": digest(args.annotations), "runner_sha256": digest(Path(__file__)), "limit": args.limit}
    if args.output.exists():
        if read(args.output / "build_state.json") != build_state:
            raise ValueError("Partial preparation has different inputs/code")
    else:
        args.output.mkdir(parents=True)
        atomic_json(args.output / "build_state.json", build_state)
    (args.output / "images").mkdir(exist_ok=True)
    archive = RangeFile(IMAGES_URL)
    extracted = []
    with zipfile.ZipFile(archive) as zipped:
        by_stem = {}
        for info in zipped.infolist():
            path = PurePosixPath(info.filename)
            if path.suffix.lower() in (".jpg", ".jpeg", ".png"):
                if path.stem in by_stem:
                    raise ValueError("Ambiguous archive image stem")
                by_stem[path.stem] = info
        for row in poses:
            info = by_stem.get(row["image_id"])
            if info is None or info.file_size > 4*1024*1024 or info.compress_size > 4*1024*1024:
                raise ValueError("Missing or oversized archive image")
            name = "images/" + row["image_id"] + PurePosixPath(info.filename).suffix.lower()
            path = args.output / name
            if path.exists():
                data = path.read_bytes()
                if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
                    raise ValueError("Partial image changed")
            else:
                data = zipped.read(info)
                temporary = path.with_suffix(path.suffix + ".part")
                temporary.write_bytes(data)
                os.replace(temporary, path)
            image = Image.open(io.BytesIO(data)).convert("RGB")
            image.load()
            row.update(image_file=name, image_sha256=digest(path), width=image.width, height=image.height,
                       image_verified=True, archive_member=info.filename)
            row["training_blockers"] = training_blockers(row)
            extracted.append(row)
            print(f"Prepared published candidate {row['image_id']}: {row['publisher_position_label']}", flush=True)
    sheet = Image.new("RGB", (1200, 250*((len(extracted)+3)//4)), "white")
    draw = ImageDraw.Draw(sheet)
    for slot, row in enumerate(extracted):
        x, y = (slot % 4)*300, (slot // 4)*250
        picture = Image.open(args.output / row["image_file"]).convert("RGB")
        picture.thumbnail((300, 210))
        sheet.paste(picture, (x+(300-picture.width)//2, y+35))
        draw.text((x+5, y+3), f"{row['image_id']} | {row['publisher_position_label']}", fill="black")
        draw.text((x+5, y+18), "Published candidate, NOT reviewed pose GT", fill="black")
    sheet.save(args.output / "contact_sheet.jpg", quality=95)
    hf = "https://huggingface.co/api/datasets/Jyun-Ting/Harmony4D/tree/" + HARMONY_REVISION + "/train"
    with urllib.request.urlopen(hf, timeout=30) as response:
        harmony = json.load(response)
    atomic_json(args.output / "harmony_train_files.json", harmony)
    atomic_json(args.output / "candidates.json", {"items": extracted, "training_started": False})
    shutil.copyfile(Path(__file__), args.output / "runner_snapshot.py")
    shutil.copyfile(Path(__file__).with_name("recovery_probe.py"), args.output / "recovery_probe.py")
    files = {p.relative_to(args.output).as_posix(): digest(p) for p in args.output.rglob("*") if p.is_file()}
    atomic_json(args.output / "manifest.json", {"annotations_url": ANNOTATIONS_URL, "annotations_sha256": digest(args.annotations),
                "runner_sha256": digest(Path(__file__)), "files": files, "annotation_rows": len(rows),
                "position_counts": dict(Counter(r["position"] for r in rows)), "sequence_prefixes": sorted({r["image"][:2] for r in rows}),
                "images_url": IMAGES_URL, "archive_size_bytes": archive.size, "archive_etag": archive.etag,
                "range_bytes_transferred": archive.transferred, "selected_images": len(extracted),
                "harmony_revision": HARMONY_REVISION, "harmony_archive_downloaded": False,
                "vicos_license": "CC BY-NC-SA 4.0, attribution and scope review pending",
                "harmony_card_declared_license": "mit; card is minimal, no blanket clearance asserted",
                "training_eligible": 0, "note": "Sequence prefixes are not verified independent bout/athlete groups. No random frame train-test split. Publisher pose scores are not visibility labels."})
    os.replace(args.output, destination)
    print(f"Public subset complete: {len(extracted)} images; archive transfer this attempt {archive.transferred} bytes.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=12)
    args = parser.parse_args()
    if not 1 <= args.limit <= 18:
        parser.error("limit must be 1..18")
    run(args)


if __name__ == "__main__":
    main()
