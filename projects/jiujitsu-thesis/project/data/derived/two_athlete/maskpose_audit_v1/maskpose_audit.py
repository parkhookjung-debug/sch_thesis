"""Read-only prediction diagnostics and official masking contract checks."""
import argparse
from pathlib import Path
import shutil
import sys

import numpy as np

from recovery_probe import atomic_json, digest, pending_frames, read
from maskpose_probe import BODY, CONDITIONS, PLAN, verify_files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--vendor", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checkpoint = read(args.run / "checkpoint.json")
    _, pending = pending_frames(args.run, checkpoint["provenance"])
    verify_files(args.run, checkpoint)
    if pending or checkpoint["status"] != "complete":
        raise ValueError("Run incomplete")
    sys.path.insert(0, str(args.vendor.resolve()))
    from mmpose.datasets.transforms.common_transforms import MaskBackground
    transform = MaskBackground(continue_on_failure=False, alpha=.25)
    raw = np.full((10, 10, 3), 100, dtype=np.uint8)
    result = transform(dict(img=raw.copy(), img_shape=(10, 10), segmentation=[[2, 2, 8, 2, 8, 8, 2, 8]]))
    assert (result["img"][4, 4] == 100).all(), "Foreground must be unchanged"
    assert (result["img"][0, 0] == 75).all(), "alpha=.25 retains 75% of background"
    try:
        transform(dict(img=raw.copy(), img_shape=(10, 10), segmentation=None))
    except ValueError:
        pass
    else:
        raise AssertionError("Missing region must not silently fall back")
    samples, seconds = [], 0
    for index in PLAN:
        with np.load(args.run / f"frame_{index:05d}.npz") as data:
            xy, scores = data["xy"], data["scores"]
        row = read(args.run / f"frame_{index:05d}.json")
        seconds += sum(v["inference_seconds"] for v in row["variants"])
        distances = {}
        for j, name in enumerate(CONDITIONS[1:], 1):
            d = np.linalg.norm(xy[j, :, list(BODY), :] - xy[0, :, list(BODY), :], axis=-1)
            distances[name] = {"median_px": float(np.median(d)), "max_px": float(d.max())}
        samples.append({"frame": index, "body_coordinate_change_vs_no_mask": distances,
                        "raw_body_score_min_max": [float(scores[:, :, list(BODY)].min()), float(scores[:, :, list(BODY)].max())],
                        "mask_areas": {v["condition"]: v["raw_mask_area"] for v in row["variants"]}})
    args.output.mkdir(parents=True, exist_ok=False)
    for name in ("maskpose_audit.py", "maskpose_probe.py", "recovery_probe.py", "topdown_pose_probe.py"):
        shutil.copyfile(Path(__file__).with_name(name), args.output / name)
    result = {"run_checkpoint_sha256": digest(args.run / "checkpoint.json"), "samples": samples,
              "inference_seconds_excluding_model_load": seconds,
              "official_masking_contract_checks": {"foreground_unchanged": True, "background_retained_fraction": .75, "missing_mask_raises": True},
              "metric_warning": "Coordinate changes measure conditioning sensitivity, not ground-truth error, accuracy gain, or temporal tracking.",
              "source_code_hashes": {p.name: digest(p) for p in args.output.glob("*.py")}}
    atomic_json(args.output / "audit.json", result)
    print(result)


if __name__ == "__main__":
    main()
