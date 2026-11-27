"""Freeze existing raw pose outputs; evaluate against each completed human review separately."""
import argparse
import hashlib
import itertools
import math
from pathlib import Path
import statistics

from bjj_review_export import BODY, encoded, inside, load_packet, nonempty, read_hashed, save_new


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def raw_point(value):
    if value is None:
        return None
    if not isinstance(value, list) or len(value) != 2 or not all(finite(v) for v in value):
        raise ValueError("Invalid raw coordinates; cannot silently drop malformed predictions")
    return list(value)


def validate_spec(spec):
    if spec.get("schema_version") != 1:
        raise ValueError("Unknown evaluation specification")
    frames = spec.get("frames")
    if (not isinstance(frames, list) or not frames or any(type(f) is not int or f < 0 for f in frames)
            or sorted(set(frames)) != frames):
        raise ValueError("Unique ascending evaluation frames required")
    if not finite(spec.get("radius_px")) or spec["radius_px"] <= 0:
        raise ValueError("Positive finite fixed pixel radius required")
    methods = spec.get("methods")
    if not isinstance(methods, list) or not methods:
        raise ValueError("At least one fixed method required")
    ids = []
    for method in methods:
        if not nonempty(method.get("method_id")):
            raise ValueError("Method ID required")
        ids.append(method["method_id"])
        if method.get("format") not in ("topdown", "maskpose"):
            raise ValueError("Unsupported prediction adapter")
        if method["format"] == "maskpose" and not nonempty(method.get("condition")):
            raise ValueError("Explicit mask condition required")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate method IDs")


def predictions(spec, manifest, manifest_hash, root):
    references = {r["source_frame_index"]: r for r in manifest["images"]}
    if not set(spec["frames"]) <= set(references):
        raise ValueError("Evaluation frame missing from packet")
    models = []
    for method in spec["methods"]:
        run = inside(root, method["run_dir"])
        checkpoint, checkpoint_hash = read_hashed(run / "checkpoint.json")
        provenance = checkpoint["provenance"]
        if (checkpoint.get("status") != "complete"
                or provenance.get("source_sha256") != manifest["source_sha256"]
                or provenance.get("manifest_sha256") != manifest_hash):
            raise ValueError("Prediction run incomplete or source packet mismatch")
        records, hashes = [], {}
        for frame in spec["frames"]:
            row, row_hash = read_hashed(run / f"frame_{frame:05d}.json")
            if checkpoint["completed"].get(str(frame)) != row_hash:
                raise ValueError("Prediction record checksum mismatch")
            ref = references[frame]
            if (type(row.get("source_frame_index")) is not int or row["source_frame_index"] != frame
                    or row.get("raw_image_sha256") != ref["sha256"]
                    or row.get("decoded_pts_s") != ref["decoded_pts_s"]):
                raise ValueError("Prediction frame/image/PTS mismatch")
            hashes[str(frame)] = row_hash
            if method["format"] == "maskpose":
                variants = [v for v in row["variants"] if v["condition"] == method["condition"]]
                if len(variants) != 1:
                    raise ValueError("Missing or duplicate mask condition")
                athletes = variants[0]["athletes"]
                field = "body_candidates"
            else:
                athletes, field = row["athletes"], "lower_limb_candidates"
            if len(athletes) != 2 or {a["target_athlete_id"] for a in athletes} != {"A", "B"}:
                raise ValueError("Exactly one target A and B required; no identity rematching")
            for local in ("A", "B"):
                athlete = next(a for a in athletes if a["target_athlete_id"] == local)
                points = {}
                for joint in BODY:
                    point = athlete[field].get(joint)
                    if point is None:
                        points[joint] = {"xy": None, "raw_model_score": None}
                    else:
                        score = point.get("model_score")
                        if score is not None and not finite(score):
                            raise ValueError("Invalid raw model score")
                        if "raw_xy" not in point:
                            raise ValueError("Raw coordinates required; candidate filtering is not evaluation")
                        points[joint] = {"xy": raw_point(point["raw_xy"]), "raw_model_score": score}
                records.append({"source_frame_index": frame, "local_athlete_id": local,
                                "width": ref["width"], "height": ref["height"], "points": points})
        models.append({"method_id": method["method_id"], "format": method["format"],
                       "condition": method.get("condition"), "checkpoint_sha256": checkpoint_hash,
                       "model_sha256": provenance["model_sha256"],
                       "input_box_sha256": provenance.get("box_sha256"),
                       "record_sha256": hashes, "records": records})
    return models


def prepare(spec, root):
    validate_spec(spec)
    manifest, _, revisions, manifest_hash = load_packet(spec, root, pinned=False)
    return {"schema_version": 1, "dataset_kind": "locked_pose_reference_evaluation",
            "spec": spec, "manifest_sha256": manifest_hash,
            "source_sha256": manifest["source_sha256"], "dataset_role": manifest.get("dataset_role"),
            "initial_review_revisions": revisions, "models": predictions(spec, manifest, manifest_hash, root),
            "landmarks": list(BODY), "score_policy": "raw_coordinates_no_confidence_threshold",
            "reference_policy": "separate_complete_reviewers_not_adjudicated_ground_truth",
            "identity_policy": "fixed_input_target_A_B_no_rematching"}


def reference_gate(reviews, frames):
    blockers = []
    ids = [reviews[s].get("reviewer_id") for s in ("1", "2")]
    if any(not nonempty(v) for v in ids) or ids[0] == ids[1]:
        blockers.append("two_distinct_reviewers_required")
    progress = []
    for slot in ("1", "2"):
        lookup = {f["source_frame_index"]: f for f in reviews[slot]["frames"]}
        visible = 0
        for index in frames:
            frame = lookup[index]
            points = [p for a in frame["athletes"] for p in a["keypoints"].values()]
            progress.append({"reviewer_slot": slot, "source_frame_index": index,
                             "review_status": frame["review_status"],
                             "reviewed_points": sum(p["visibility"] != "unreviewed" for p in points),
                             "total_points": len(points)})
            if frame["review_status"] != "complete":
                blockers.append(f"reviewer_{slot}_frame_{index}_incomplete")
            if frame["shot_or_replay_transition"] is not False:
                blockers.append(f"reviewer_{slot}_frame_{index}_transition_unresolved")
            visible += sum(a["keypoints"][j]["visibility"] == "visible" for a in frame["athletes"] for j in BODY)
        if not visible:
            blockers.append(f"reviewer_{slot}_no_visible_body_reference")
    return blockers, progress


def summarize(points):
    errors = [p["error_px"] for p in points if p["error_px"] is not None]
    comparisons = [p for p in points if p["opponent_error_px"] is not None]
    return {"visible_reference_points": len(points), "raw_predictions_available": len(errors),
            "missing_predictions": len(points) - len(errors),
            "raw_coverage": len(errors) / len(points) if points else None,
            "out_of_frame_predictions": sum(p["prediction_out_of_frame"] is True for p in points),
            "mean_error_px_available_only": statistics.mean(errors) if errors else None,
            "median_error_px_available_only": statistics.median(errors) if errors else None,
            "within_radius_count": sum(p["within_radius"] for p in points),
            "within_radius_rate_missing_is_failure": sum(p["within_radius"] for p in points) / len(points) if points else None,
            "opponent_distance_comparisons": len(comparisons),
            "opponent_closer_candidates": sum(p["opponent_error_px"] < p["error_px"] for p in comparisons)}


def metrics(model, review, radius):
    frames = {f["source_frame_index"]: {a["athlete_id"]: a for a in f["athletes"]} for f in review["frames"]}
    points = []
    for row in model["records"]:
        index, owner = row["source_frame_index"], row["local_athlete_id"]
        athletes = frames[index]
        opponent = "B" if owner == "A" else "A"
        for joint in BODY:
            ref = athletes[owner]["keypoints"][joint]
            if ref["visibility"] != "visible":
                continue
            prediction = row["points"][joint]["xy"]
            other = athletes[opponent]["keypoints"][joint]
            error = math.dist(prediction, ref["xy"]) if prediction is not None else None
            other_error = math.dist(prediction, other["xy"]) if prediction is not None and other["visibility"] == "visible" else None
            points.append({"source_frame_index": index, "local_athlete_id": owner, "joint": joint,
                           "reference_xy": ref["xy"], "prediction_xy": prediction, "error_px": error,
                           "within_radius": error is not None and error <= radius,
                           "prediction_out_of_frame": not (0 <= prediction[0] < row["width"] and 0 <= prediction[1] < row["height"]) if prediction is not None else None,
                           "opponent_error_px": other_error})
    return {"method_id": model["method_id"], "overall": summarize(points),
            "by_joint": {j: summarize([p for p in points if p["joint"] == j]) for j in BODY},
            "by_athlete": {a: summarize([p for p in points if p["local_athlete_id"] == a]) for a in ("A", "B")},
            "points": points}


def paired_comparisons(results):
    output = []
    key = lambda p: (p["source_frame_index"], p["local_athlete_id"], p["joint"])
    for a, b in itertools.combinations(results, 2):
        first, second = {key(p): p for p in a["points"]}, {key(p): p for p in b["points"]}
        if set(first) != set(second):
            raise ValueError("Method comparison requires identical reference denominators")
        deltas = [second[k]["error_px"] - first[k]["error_px"] for k in first
                  if first[k]["error_px"] is not None and second[k]["error_px"] is not None]
        output.append({"first": a["method_id"], "second": b["method_id"],
                       "common_available_points": len(deltas),
                       "mean_error_delta_second_minus_first_px": statistics.mean(deltas) if deltas else None,
                       "within_radius_count_delta_second_minus_first": b["overall"]["within_radius_count"] - a["overall"]["within_radius_count"],
                       "visible_reference_denominator": len(first)})
    return output


def evaluate(plan, root):
    if plan.get("dataset_kind") != "locked_pose_reference_evaluation" or plan.get("schema_version") != 1:
        raise ValueError("Expected locked evaluation plan")
    # Re-read immutable model records, but allow reviewers to finish after model locking.
    expected = prepare(plan["spec"], root)
    for key in expected:
        if key != "initial_review_revisions" and plan.get(key) != expected[key]:
            raise ValueError("Locked evaluation input changed: " + key)
    manifest, reviews, revisions, manifest_hash = load_packet(plan["spec"], root, pinned=False)
    if manifest_hash != plan["manifest_sha256"]:
        raise ValueError("Packet changed during evaluation")
    blockers, progress = reference_gate(reviews, plan["spec"]["frames"])
    report = {"schema_version": 1, "purpose": "per_reviewer_development_reference_metrics_not_gt_accuracy",
              "status": "blocked" if blockers else "reference_metrics_complete",
              "evaluation_plan_sha256": hashlib.sha256(encoded(plan)).hexdigest(),
              "review_revisions": revisions, "dataset_role": manifest.get("dataset_role"),
              "radius_px": plan["spec"]["radius_px"], "blockers": blockers, "review_progress": progress,
              "methods": [m["method_id"] for m in plan["models"]],
              "prediction_rows": sum(len(m["records"]) for m in plan["models"]),
              "ground_truth_approved": False, "injury_risk": None, "id_switch_count": None,
              "reference_metrics": None, "bjj_optimizer_steps": 0}
    if not blockers:
        report["reference_metrics"] = {}
        for slot in ("1", "2"):
            results = [metrics(m, reviews[slot], report["radius_px"]) for m in plan["models"]]
            report["reference_metrics"][slot] = {"reviewer_id": reviews[slot]["reviewer_id"],
                                                "models": results, "paired_comparisons": paired_comparisons(results)}
    return report


def review_queue(plan):
    return {"purpose": "independent_priority_review_no_model_predictions",
            "source_sha256": plan["source_sha256"], "frames": plan["spec"]["frames"],
            "reviewer_slots": ["1", "2"], "athletes": ["A", "B"],
            "points_per_reviewer": len(plan["spec"]["frames"]) * 2 * 12,
            "prediction_overlay": False, "annotations_created": 0,
            "packet_dir": plan["spec"]["packet_dir"], "store_dir": plan["spec"]["store_dir"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "score"))
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.data_root.resolve(strict=True)
    if args.mode == "prepare":
        if args.spec is None:
            parser.error("--spec required")
        spec, _ = read_hashed(args.spec)
        plan = prepare(spec, root)
    else:
        if args.plan is None:
            parser.error("--plan required")
        plan, _ = read_hashed(args.plan)
    report = evaluate(plan, root)
    args.output.mkdir(parents=True, exist_ok=True)
    save_new(args.output / "evaluation_plan.json", plan)
    save_new(args.output / "review_queue.json", review_queue(plan))
    save_new(args.output / "report.json", report)
    print({k: report[k] for k in ("status", "prediction_rows", "blockers")})
    if args.mode == "score" and report["blockers"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
