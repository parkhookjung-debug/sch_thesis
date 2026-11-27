"""Verify gate output contracts and compare with the ungated development run."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from two_athlete_track import digest, save_json


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_gate_records(records):
    counts, reasons = Counter(), Counter()
    for index, record in enumerate(records):
        require(record["source_frame_index"] == index, "Noncontiguous source indices")
        gate = record["ownership_gate"]
        require(gate["usable_for_kinematics"] is False, "Gate cannot authorize kinematics")
        require([o["athlete_id"] for o in gate["athletes"]] == ["A", "B"], "Gate ID order")
        for obj in gate["athletes"]:
            require(obj["identity_verified"] is False, "Appearance is not identity verification")
            require(obj["usable_for_kinematics"] is False, "Unverified joints cannot be used")
            expected = "abstain" if obj["reasons"] else "appearance_consistent_unverified"
            require(obj["decision"] == expected, "Decision/reason mismatch")
            counts[f"{obj['athlete_id']}:{obj['decision']}"] += 1
            reasons.update(f"{obj['athlete_id']}:{reason}" for reason in obj["reasons"])
        expected = ("abstain" if any(o["decision"] == "abstain" for o in gate["athletes"])
                    else "appearance_consistent_unverified")
        require(gate["pair_decision"] == expected, "Pair decision mismatch")
    require(bool(records), "No records")
    return dict(counts), dict(reasons)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run(args):
    summary = read(args.run / "summary.json")
    baseline_summary = read(args.baseline / "summary.json")
    records = read(args.run / "tracks.json")
    baseline = read(args.baseline / "tracks.json")
    require(read(args.run / "verification.json")["integrity_checks_passed"],
            "Run verify_tracking.py first")
    for field in ("source_sha256", "model_sha256", "prompt_sha256", "precision", "packages",
                  "frames", "manual_prompt_frames", "non_overlap_memory"):
        require(summary[field] == baseline_summary[field], f"Comparison condition differs: {field}")
    require(len(records) == len(baseline) == summary["frames"], "Frame count mismatch")
    counts, reasons = validate_gate_records(records)
    require(counts == summary["ownership_gate"]["counts"], "Summary count mismatch")
    require(digest(args.run / "ownership_gate_snapshot.py") == summary["ownership_gate"]["code_sha256"],
            "Gate snapshot hash mismatch")
    for file, field in (("runner_snapshot.py", "code_sha256"), ("prompts_snapshot.json", "prompt_sha256")):
        require(digest(args.run / file) == summary[field], f"Snapshot hash mismatch: {file}")
    changed_records = []
    for new, old in zip(records, baseline):
        require(new["decoded_pts_s"] == old["decoded_pts_s"], "PTS mismatch")
        if {k: v for k, v in new.items() if k != "ownership_gate"} != old:
            changed_records.append(new["source_frame_index"])
    new_masks = {p.name: p for p in (args.run / "masks").glob("*.png")}
    old_masks = {p.name: p for p in (args.baseline / "masks").glob("*.png")}
    require(new_masks.keys() == old_masks.keys(), "Stored mask frame sets differ")
    changed_masks = [name for name in sorted(new_masks)
                     if not np.array_equal(np.asarray(Image.open(new_masks[name])),
                                           np.asarray(Image.open(old_masks[name])))]
    cases = []
    sheet = Image.new("RGB", (1280, 1680), (20, 20, 20))
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 12), "BEFORE: geometry-only flags", fill="white")
    draw.text((652, 12), "AFTER: appearance screen, NOT tracking correction", fill="white")
    for row, index in enumerate((180, 599, 1199, 2098)):
        new, old = records[index], baseline[index]
        cases.append({"source_frame_index": index, "decoded_pts_s": new["decoded_pts_s"],
                      "baseline_states": [o["state"] for o in old["athletes"]],
                      "gate": new["ownership_gate"],
                      "label_status": "previously inspected development example, NOT independent GT"})
        filename = f"audit_{index:05d}.jpg" if index == 180 else f"sample_{index:05d}.jpg"
        for column, directory in enumerate((args.baseline, args.run)):
            with Image.open(directory / filename) as im:
                im.thumbnail((640, 400))
                sheet.paste(im, (column * 640, 40 + row * 410))
    sheet.save(args.run / "gate_before_after.jpg", quality=94)
    report = {
        "contract_checks_passed": True, "frames": len(records),
        "compared_saved_masks": len(new_masks), "changed_saved_masks": changed_masks,
        "changed_baseline_record_frames": changed_records,
        "same_predicted_outputs_on_checked_data": not changed_masks and not changed_records,
        "counts": counts, "reason_counts": reasons,
        "known_development_cases": cases,
        "independently_annotated_frames": 0, "accuracy": None,
        "identity_recovery_implemented": False,
        "warning": "No accuracy or false-alarm estimate. Abstention is not correct tracking. Remaining masks may still be wrong.",
    }
    save_json(args.run / "gate_verification.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "known_development_cases"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    run(parser.parse_args())
