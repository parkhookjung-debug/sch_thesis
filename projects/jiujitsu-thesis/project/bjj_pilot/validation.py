"""Validate references and scientific annotation invariants."""

import math
from collections import defaultdict


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate(dataset, inventory, protocol):
    try:
        return _validate(dataset, inventory, protocol)
    except (TypeError, KeyError, AttributeError) as exc:
        return {"valid": False, "errors": [f"Malformed field type or missing structure: {exc}"],
                "warnings": [], "phase2_complete": False}


def _validate(dataset, inventory, protocol):
    errors, warnings = [], []
    tables = {}
    if not isinstance(dataset, dict) or dataset.get("schema_version") != "1.0":
        return {"valid": False, "errors": ["Unsupported dataset schema"], "warnings": []}
    keys = {"clips": "clip_id", "attempts": "attempt_id", "annotators": "annotator_id",
            "intervals": "interval_id", "keypoints": "keypoint_id", "events": "event_id"}
    for name, key in keys.items():
        rows = dataset.get(name)
        tables[name] = {}
        if not isinstance(rows, list):
            errors.append(f"{name}: expected a list")
            continue
        for i, row in enumerate(rows):
            if not isinstance(row, dict):
                errors.append(f"{name}[{i}]: expected object")
                continue
            identity = row.get(key)
            if not isinstance(identity, str) or not identity.strip():
                errors.append(f"{name}[{i}]: missing {key}")
            elif identity in tables[name]:
                errors.append(f"{name}: duplicate {identity}")
            else:
                tables[name][identity] = row
    if errors:
        return {"valid": False, "errors": errors, "warnings": warnings}
    sources = {}
    for row in inventory.get("sources", []):
        identity = row.get("source_id")
        if not isinstance(identity, str) or identity in sources:
            errors.append("Inventory has invalid/duplicate source_id")
        else:
            sources[identity] = row
    labels = protocol["labels"]

    def enum(row, field, choices, where):
        if row.get(field) not in choices:
            errors.append(f"{where}: invalid {field}")

    def span(row, low, high, where):
        start, end = row.get("start_s"), row.get("end_s")
        good = finite(start) and finite(end) and low <= start < end <= high
        if not good:
            errors.append(f"{where}: invalid [start_s, end_s) bounds")
        return good

    clip_durations = {}
    for identity, clip in tables["clips"].items():
        source = sources.get(clip.get("source_id"))
        if source is None:
            errors.append(f"{identity}: unknown source_id")
        if span(clip, 0, float("inf"), identity):
            clip_durations[identity] = clip["end_s"] - clip["start_s"]
            verified_end = (source or {}).get("review", {}).get("verified_source_end_s")
            if verified_end is not None:
                if not finite(verified_end) or clip["end_s"] > verified_end:
                    errors.append(f"{identity}: exceeds verified source bounds")
            else:
                warnings.append(f"{identity}: source PTS end not verified")
        for field in ("shot_id",):
            if not isinstance(clip.get(field), str) or not clip[field].strip():
                errors.append(f"{identity}: missing {field}")
        athletes = clip.get("athlete_ids")
        if (not isinstance(athletes, list) or len(athletes) != 2
                or not all(isinstance(x, str) and x.strip() for x in athletes)
                or len(set(athletes)) != 2):
            errors.append(f"{identity}: requires two distinct local athlete IDs")
        if clip.get("single_camera_verified") is not True:
            warnings.append(f"{identity}: single-camera shot not reviewed")
        enum(clip, "selection", ["candidate", "included", "excluded"], identity)
        if clip.get("selection") == "excluded" and not str(clip.get("selection_reason", "")).strip():
            errors.append(f"{identity}: excluded clip requires reason")
        for field in ("left_censored", "right_censored"):
            if type(clip.get(field)) is not bool:
                errors.append(f"{identity}: {field} must be boolean")

    for identity, row in tables["annotators"].items():
        enum(row, "kind", ["independent", "consensus"], identity)
        if type(row.get("confirmed")) is not bool:
            errors.append(f"{identity}: confirmed must be boolean")
        if not isinstance(row.get("expertise"), str) or not row["expertise"].strip():
            errors.append(f"{identity}: expertise required")

    for identity, attempt in tables["attempts"].items():
        clip = tables["clips"].get(attempt.get("clip_id"))
        if clip is None:
            errors.append(f"{identity}: unknown clip_id")
            continue
        span(attempt, 0, clip_durations.get(attempt["clip_id"], 0), identity)
        athletes = clip.get("athlete_ids", [])
        attacker, defender = attempt.get("attacker_id"), attempt.get("defender_id")
        if attacker not in athletes or defender not in athletes or attacker == defender:
            errors.append(f"{identity}: invalid attacker/defender references")
        enum(attempt, "target_side", labels["target_side"], identity)
        enum(attempt, "subtype", labels["subtype"], identity)
        if attempt.get("target_side") == "unknown":
            warnings.append(f"{identity}: target-side kinematics unavailable")

    def annotation_refs(row, where):
        attempt = tables["attempts"].get(row.get("attempt_id"))
        annotator = tables["annotators"].get(row.get("annotator_id"))
        if attempt is None:
            errors.append(f"{where}: unknown attempt_id")
        if annotator is None:
            errors.append(f"{where}: unknown annotator_id")
        return attempt

    intervals = defaultdict(list)
    for identity, row in tables["intervals"].items():
        attempt = annotation_refs(row, identity)
        bounds = attempt and finite(attempt.get("start_s")) and finite(attempt.get("end_s"))
        if bounds and span(row, attempt["start_s"], attempt["end_s"], identity):
            intervals[(row["attempt_id"], row.get("annotator_id"))].append(row)
        enum(row, "phase", labels["phase"], identity)
        enum(row, "concern", labels["concern"], identity)
        enum(row, "assessability", labels["assessability"], identity)
        if row.get("assessability") == "unassessable" and row.get("concern") != "indeterminate":
            errors.append(f"{identity}: unassessable must be indeterminate")
        evidence = row.get("evidence")
        if not isinstance(evidence, list) or any(e not in labels["concern_evidence"] for e in evidence):
            errors.append(f"{identity}: invalid evidence codes")
        if row.get("concern") == "concern_present":
            if not evidence or not isinstance(row.get("rationale"), str) or not row["rationale"].strip():
                errors.append(f"{identity}: present requires evidence and rationale")
        if row.get("concern") == "concern_present" and attempt and attempt.get("target_side") == "unknown":
            warnings.append(f"{identity}: concern label has unknown target side; review needed")
    for key, rows in intervals.items():
        rows.sort(key=lambda row: row["start_s"])
        for left, right in zip(rows, rows[1:]):
            if right["start_s"] < left["end_s"]:
                errors.append(f"{key}: overlapping intervals within one annotator/attempt")

    seen_keypoints = set()
    for identity, row in tables["keypoints"].items():
        clip = tables["clips"].get(row.get("clip_id"))
        if clip is None:
            errors.append(f"{identity}: unknown clip_id")
            continue
        if row.get("annotator_id") not in tables["annotators"]:
            errors.append(f"{identity}: unknown annotator_id")
        if row.get("athlete_id") not in clip.get("athlete_ids", []):
            errors.append(f"{identity}: unknown athlete_id")
        frame = row.get("frame_index")
        timestamp = row.get("timestamp_s")
        if type(frame) is not int or frame < 0:
            errors.append(f"{identity}: invalid frame_index")
        if not finite(timestamp) or not 0 <= timestamp < clip_durations.get(row["clip_id"], 0):
            errors.append(f"{identity}: invalid timestamp_s")
        enum(row, "side", protocol["keypoints"]["sides"], identity)
        enum(row, "landmark", protocol["keypoints"]["landmarks_per_side"], identity)
        enum(row, "visibility", labels["visibility"], identity)
        localizable = row.get("localizable")
        if type(localizable) is not bool:
            errors.append(f"{identity}: localizable must be boolean")
        if row.get("visibility") == "visible" and localizable is not True:
            errors.append(f"{identity}: visible landmark must be localizable")
        if row.get("visibility") in ("fully_occluded", "out_of_frame", "ambiguous_owner") and localizable is not False:
            errors.append(f"{identity}: hidden/ambiguous landmark cannot be localizable")
        x, y = row.get("x"), row.get("y")
        if localizable is True:
            metadata = sources.get(clip.get("source_id"), {}).get("metadata", {})
            if not finite(x) or not finite(y) or x < 0 or y < 0:
                errors.append(f"{identity}: invalid visible coordinates")
            elif (finite(metadata.get("width")) and x >= metadata["width"]
                  or finite(metadata.get("height")) and y >= metadata["height"]):
                errors.append(f"{identity}: coordinates outside source dimensions")
        elif x is not None or y is not None:
            errors.append(f"{identity}: non-localizable coordinates must be null")
        signature = tuple(str(row.get(k)) for k in (
            "clip_id", "annotator_id", "athlete_id", "side", "landmark", "frame_index"))
        if signature in seen_keypoints:
            errors.append(f"{identity}: duplicate keypoint observation")
        seen_keypoints.add(signature)

    for identity, row in tables["events"].items():
        attempt = annotation_refs(row, identity)
        enum(row, "event", labels["events"], identity)
        timestamp = row.get("timestamp_s")
        if (not finite(timestamp) or not attempt or not finite(attempt.get("start_s"))
                or not finite(attempt.get("end_s"))
                or not attempt["start_s"] <= timestamp < attempt["end_s"]):
            errors.append(f"{identity}: event outside attempt")

    if not tables["clips"]:
        warnings.append("No actual clips registered; this is an empty preparation dataset")
    if not tables["intervals"]:
        warnings.append("No expert intervals; annotation agreement cannot yet be evaluated")
    confirmed = sum(a.get("kind") == "independent" and a.get("confirmed") is True
                    for a in tables["annotators"].values())
    return {"valid": not errors, "errors": errors, "warnings": warnings,
            "counts": {name: len(rows) for name, rows in tables.items()},
            "confirmed_independent_annotators": confirmed,
            "phase2_complete": False,
            "note": "Structural validity is not pilot completion or expert reliability validation"}
