"""Read-only review bridge: compare independent revisions, then export explicit decisions."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import re

from bjj_training_data import validate_manifest
from landmark_review import JOINTS, validate_review


BODY = {"left_hip": 11, "right_hip": 12, "left_knee": 13,
        "right_knee": 14, "left_ankle": 15, "right_ankle": 16}


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False) + "\n").encode("utf-8")


def read_hashed(path):
    data = Path(path).read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def inside(root, relative):
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ValueError("Expected relative path inside data root")
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError("Path escapes data root")
    return path


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def load_packet(entry, root, pinned=True):
    packet = inside(root, entry["packet_dir"])
    store = inside(root, entry["store_dir"])
    manifest, manifest_hash = read_hashed(packet / "manifest.json")
    if pinned and manifest_hash != entry.get("manifest_sha256"):
        raise ValueError("Packet manifest changed; prepare and review a new plan")
    if not re.fullmatch(r"[0-9a-f]{64}", manifest.get("source_sha256", "")):
        raise ValueError("Invalid source hash")
    reviews, revisions = {}, {}
    for slot in ("1", "2"):
        head, _ = read_hashed(store / f"reviewer_{slot}" / "head.json")
        revision = head.get("revision", "")
        if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{64}", revision):
            raise ValueError("Invalid review revision")
        if pinned and revision != entry.get("revisions", {}).get(slot):
            raise ValueError("Review revision changed; decisions must be reviewed again")
        commit, actual = read_hashed(store / f"reviewer_{slot}" / "revisions" / f"{revision}.json")
        if actual != revision:
            raise ValueError("Review revision checksum mismatch")
        validate_review(commit["review"], manifest)
        reviews[slot], revisions[slot] = commit["review"], revision
    for row in manifest["images"]:
        path = inside(root, (packet / f"frames/{row['source_frame_index']:05d}.png").relative_to(root).as_posix())
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("Frame checksum mismatch")
    return manifest, reviews, revisions, manifest_hash


def prepare(packet_dir, store_dir, root, packet_id):
    entry = {"packet_id": packet_id, "packet_dir": packet_dir, "store_dir": store_dir}
    manifest, _, revisions, manifest_hash = load_packet(entry, root, pinned=False)
    entry.update(manifest_sha256=manifest_hash, revisions=revisions, split=None,
                 usage_cleared=False, usage_reference=None, group_verified=False,
                 group_ids=[], athletes={"A": None, "B": None}, heldout_confirmed=False,
                 samples=[{"source_frame_index": row["source_frame_index"], "local_athlete_id": athlete,
                           "include": True, "selected_reviewer": None, "labels_approved": False,
                           "decision_by": None, "decision_reference": None,
                           "bbox_xyxy": None, "bbox_reviewed": False, "exclusion_reason": None}
                          for row in manifest["images"] for athlete in ("A", "B")])
    return {"schema_version": 1, "dataset_kind": "review_export_plan", "packets": [entry]}


def comparison(first, second):
    result = []
    for joint in JOINTS:
        a, b = first["keypoints"][joint], second["keypoints"][joint]
        jointly_visible = a["visibility"] == b["visibility"] == "visible"
        result.append({"joint": joint, "visibility_1": a["visibility"], "visibility_2": b["visibility"],
                       "visibility_disagrees": a["visibility"] != b["visibility"],
                       "distance_px": math.dist(a["xy"], b["xy"]) if jointly_visible else None,
                       "unreviewed": "unreviewed" in (a["visibility"], b["visibility"]),
                       "used_by_body_trainer": joint in BODY})
    return result


def crop_valid(box, width, height, points):
    if (not isinstance(box, list) or len(box) != 4
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in box)):
        return False
    x1, y1, x2, y2 = box
    return (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height
            and all(x1 <= p["xy"][0] < x2 and y1 <= p["xy"][1] < y2
                    for p in points if p["visibility"] == "visible"))


def build(plan, root):
    root = Path(root).resolve(strict=True)
    if plan.get("schema_version") != 1 or plan.get("dataset_kind") != "review_export_plan":
        raise ValueError("Expected review export plan")
    entries = plan.get("packets")
    if not isinstance(entries, list) or not entries:
        raise ValueError("At least one review packet required")
    packet_ids, rows, items, sources = set(), [], [], []
    for entry in entries:
        packet_id = entry.get("packet_id")
        if (not isinstance(packet_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", packet_id)
                or packet_id in packet_ids):
            raise ValueError("Unique simple packet IDs required")
        packet_ids.add(packet_id)
        manifest, reviews, revisions, manifest_hash = load_packet(entry, root)
        sources.append({"packet_id": packet_id, "manifest_sha256": manifest_hash,
                        "source_sha256": manifest["source_sha256"], "revisions": revisions,
                        "dataset_role": manifest.get("dataset_role")})
        frames = {slot: {f["source_frame_index"]: f for f in review["frames"]}
                  for slot, review in reviews.items()}
        refs = {r["source_frame_index"]: r for r in manifest["images"]}
        samples = entry.get("samples")
        if not isinstance(samples, list) or not samples:
            raise ValueError("Explicit sample decisions required")
        seen = set()
        for decision in samples:
            index, local = decision.get("source_frame_index"), decision.get("local_athlete_id")
            key = (index, local)
            if type(index) is not int or index not in refs or local not in ("A", "B") or key in seen:
                raise ValueError("Duplicate or unknown frame/athlete decision")
            seen.add(key)
            pair = {slot: next(a for a in frames[slot][index]["athletes"] if a["athlete_id"] == local)
                    for slot in ("1", "2")}
            item = {"sample_id": f"{packet_id}:{index}:{local}", "include": decision.get("include"),
                    "comparison": comparison(pair["1"], pair["2"]), "blockers": []}
            items.append(item)
            blockers = item["blockers"]
            if type(decision.get("include")) is not bool:
                blockers.append("explicit_include_decision_required")
            elif not decision["include"]:
                if not nonempty(decision.get("exclusion_reason")):
                    blockers.append("exclusion_reason_required")
                continue
            for field in ("usage_cleared", "group_verified"):
                if entry.get(field) is not True:
                    blockers.append(field)
            if not nonempty(entry.get("usage_reference")):
                blockers.append("usage_reference_required")
            groups = entry.get("group_ids")
            if not isinstance(groups, list) or not groups or any(not nonempty(g) for g in groups):
                blockers.append("bout_camera_replay_groups_required")
            ids = entry.get("athletes", {})
            if (not isinstance(ids, dict) or set(ids) != {"A", "B"}
                    or any(not nonempty(v) for v in ids.values()) or len(set(ids.values())) != 2):
                blockers.append("distinct_global_athlete_ids_required")
            split = entry.get("split")
            if split not in ("train", "validation", "test"):
                blockers.append("split_unassigned")
            if split == "test" and (manifest.get("dataset_role") != "heldout_test"
                                    or entry.get("heldout_confirmed") is not True):
                blockers.append("development_or_unconfirmed_packet_cannot_be_test")
            reviewer_ids = [reviews[s].get("reviewer_id") for s in ("1", "2")]
            if any(not nonempty(v) for v in reviewer_ids) or reviewer_ids[0] == reviewer_ids[1]:
                blockers.append("two_distinct_reviewers_required")
            for slot in ("1", "2"):
                frame = frames[slot][index]
                if frame["review_status"] != "complete":
                    blockers.append(f"reviewer_{slot}_frame_incomplete")
                if frame["shot_or_replay_transition"] is not False:
                    blockers.append(f"reviewer_{slot}_transition_unresolved")
                if pair[slot]["identity_visibility"] != "identifiable":
                    blockers.append(f"reviewer_{slot}_owner_unresolved")
            for field in ("labels_approved", "bbox_reviewed"):
                if decision.get(field) is not True:
                    blockers.append(field)
            for field in ("decision_by", "decision_reference"):
                if not nonempty(decision.get(field)):
                    blockers.append(field + "_required")
            selected = decision.get("selected_reviewer")
            if selected not in ("1", "2"):
                blockers.append("select_reviewed_revision_required")
                continue
            points = [{"xy": None, "visibility": "unlabeled"} for _ in range(17)]
            for name, channel in BODY.items():
                point = copy.deepcopy(pair[selected]["keypoints"][name])
                if point["visibility"] in ("unreviewed", "uncertain"):
                    point = {"xy": None, "visibility": "unlabeled"}
                points[channel] = point
            if not any(p["visibility"] == "visible" for p in points):
                blockers.append("no_visible_body_supervision")
            ref = refs[index]
            if not crop_valid(decision.get("bbox_xyxy"), ref["width"], ref["height"], points):
                blockers.append("crop_invalid_or_excludes_visible_target")
            if blockers:
                continue
            reference = {"packet_id": packet_id, "manifest_sha256": manifest_hash, "revisions": revisions,
                         "selected_reviewer": selected, "decision_by": decision["decision_by"],
                         "decision_reference": decision["decision_reference"]}
            rows.append({"sample_id": item["sample_id"], "athlete_id": ids[local],
                         "local_athlete_id": local, "source_frame_index": index,
                         "source_sha256": manifest["source_sha256"], "dataset_role": manifest.get("dataset_role"),
                         "image_file": (Path(entry["packet_dir"]) / f"frames/{index:05d}.png").as_posix(),
                         "image_sha256": ref["sha256"], "width": ref["width"], "height": ref["height"],
                         "bbox_xyxy": decision["bbox_xyxy"], "keypoints": points, "split": split,
                         "group_ids": sorted(set(groups + ["source:" + manifest["source_sha256"]]
                                                 + ["athlete:" + v for v in ids.values()])),
                         "task": "body_pose_no_mask", "label_origin": "human_reviewed",
                         "reviewer_ids": reviewer_ids, "review_reference": json.dumps(reference, sort_keys=True),
                         "usage_reference": entry["usage_reference"], "usage_cleared": True,
                         "image_verified": True, "labels_reviewed": True, "group_verified": True})
        if seen != {(index, local) for index in refs for local in ("A", "B")}:
            raise ValueError("Every frame/athlete needs an inclusion or exclusion decision")
    candidate = {"schema_version": 1, "dataset_kind": "reviewed_bjj", "rows": rows,
                 "export_plan_sha256": hashlib.sha256(encoded(plan)).hexdigest(), "review_sources": sources}
    global_blockers = []
    try:
        validate_manifest(candidate, root)
    except (ValueError, TypeError, KeyError, OSError) as exc:
        global_blockers.append(str(exc))
    distances = [p["distance_px"] for item in items for p in item["comparison"] if p["distance_px"] is not None]
    ready = not global_blockers and not any(item["blockers"] for item in items)
    report = {"schema_version": 1, "purpose": "review_bridge_not_accuracy_or_gt_approval",
              "export_ready": ready, "plan_sha256": candidate["export_plan_sha256"], "sources": sources,
              "samples": len(items), "included": sum(i["include"] is True for i in items),
              "eligible_rows_before_dataset_checks": len(rows), "global_blockers": global_blockers,
              "jointly_visible_comparisons": len(distances),
              "mean_reviewer_distance_px": sum(distances) / len(distances) if distances else None,
              "unreviewed_comparisons": sum(p["unreviewed"] for i in items for p in i["comparison"]),
              "items": items, "labels_automatically_approved": False, "accuracy": None,
              "bjj_optimizer_steps": 0}
    return report, candidate if ready else None


def save_new(path, value):
    """Immutable artifacts: interrupted writes are rejected, never silently overwritten."""
    data = encoded(value)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Output differs; choose a new output directory: {path}")
        return
    with path.open("xb") as stream:
        stream.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "audit", "export"))
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--packet-dir")
    parser.add_argument("--store-dir")
    parser.add_argument("--packet-id", default="pilot")
    args = parser.parse_args()
    root = args.data_root.resolve(strict=True)
    if args.mode == "prepare":
        plan = prepare(args.packet_dir, args.store_dir, root, args.packet_id)
    else:
        if args.plan is None:
            parser.error("--plan required")
        plan, _ = read_hashed(args.plan)
    report, manifest = build(plan, root)
    args.output.mkdir(parents=True, exist_ok=True)
    save_new(args.output / "plan_snapshot.json", plan)
    save_new(args.output / "audit.json", report)
    if args.mode == "prepare":
        save_new(args.output / "decisions_draft.json", plan)
    if args.mode == "export" and manifest is not None:
        save_new(args.output / "reviewed_manifest.json", manifest)
    print(json.dumps({k: report[k] for k in ("export_ready", "samples", "eligible_rows_before_dataset_checks",
                                             "jointly_visible_comparisons", "unreviewed_comparisons", "global_blockers")}))
    if args.mode == "export" and manifest is None:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
