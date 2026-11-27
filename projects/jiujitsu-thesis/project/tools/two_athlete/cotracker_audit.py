"""Create point-wise raw-image review pairs and compare offline clip horizons."""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from recovery_probe import atomic_json, digest, read, read_frame


def patch(frame, point, radius=72):
    x, y = map(float, point)
    h, w = frame.shape[:2]
    if not np.isfinite([x,y]).all() or not (0 <= x < w and 0 <= y < h):
        return Image.new("RGB", (radius*2, radius*2), (50,50,50))
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    x, y = round(x), round(y)
    crop = image.crop((x-radius,y-radius,x+radius,y+radius))
    draw = ImageDraw.Draw(crop)
    draw.line((radius-6,radius,radius+6,radius), fill="white", width=2)
    draw.line((radius,radius-6,radius,radius+6), fill="white", width=2)
    return crop


def run(args):
    long_checkpoint = read(args.run / "checkpoint.json")
    short_checkpoint = read(args.short / "checkpoint.json")
    for field in ("source_sha256", "model_sha256", "vendor_commit", "queries", "fmaps_chunk_size", "mode"):
        if long_checkpoint["provenance"][field] != short_checkpoint["provenance"][field]:
            raise ValueError(f"Comparison condition differs: {field}")
    if digest(args.source) != long_checkpoint["provenance"]["source_sha256"]:
        raise ValueError("Source mismatch")
    if long_checkpoint["stage"] != "complete" or short_checkpoint["stage"] != "complete":
        raise ValueError("Only completed runs can be audited")
    for folder, cp in ((args.run,long_checkpoint),(args.short,short_checkpoint)):
        if digest(folder / "predictions.npz") != cp["prediction_sha256"]:
            raise ValueError("Prediction hash mismatch")
    with np.load(args.run / "predictions.npz", allow_pickle=False) as values:
        xy, visible, raw = values["xy"], values["visible"], values["raw_visibility"]
    with np.load(args.short / "predictions.npz", allow_pickle=False) as values:
        short_xy, short_visible = values["xy"], values["visible"]
    overlap = min(len(xy), len(short_xy))
    differences = np.linalg.norm(xy[1:overlap]-short_xy[1:overlap], axis=-1)
    args.output.mkdir(parents=True, exist_ok=False)
    cap = cv2.VideoCapture(str(args.source))
    try:
        first, last = read_frame(cap, 0), read_frame(cap, len(xy)-1)
    finally:
        cap.release()
    queries = long_checkpoint["provenance"]["queries"]
    reviews = []
    for athlete in "AB":
        sheet = Image.new("RGB", (1280,800), (24,24,24))
        draw = ImageDraw.Draw(sheet)
        slots = [i for i,q in enumerate(queries) if q["seed_athlete_id"] == athlete]
        for cell, slot in enumerate(slots):
            left, top = (cell%4)*320, (cell//4)*200
            query = queries[slot]
            draw.text((left+8,top+6), f"{query['point_id']} | raw visibility={raw[-1,slot]:.3f}", fill="white")
            draw.text((left+8,top+24), "reference t=0       prediction t=6s", fill="white")
            sheet.paste(patch(first, query["xy"]), (left+8,top+44))
            sheet.paste(patch(last, xy[-1,slot]), (left+168,top+44))
            reviews.append({"point_id": query["point_id"], "target_frame": len(xy)-1,
                            "review_status": "pending", "same_athlete": None,
                            "same_surface_point": None, "target_visibility": "unreviewed",
                            "notes": ""})
        sheet.save(args.output / f"point_pairs_{athlete}.jpg", quality=95)
    samples = []
    for index in (30,60,90,120,150,180):
        if index >= len(xy):
            continue
        samples.append({"frame":index, "athletes":{
            athlete:{"model_visible":int(visible[index,slot:slot+16].sum()),
                     "raw_min":float(raw[index,slot:slot+16].min()),
                     "raw_median":float(np.median(raw[index,slot:slot+16])),
                     "raw_max":float(raw[index,slot:slot+16].max())}
            for athlete,slot in (("A",0),("B",16))}})
    report = {"same_initial_queries":True, "long_frames":len(xy), "short_frames":len(short_xy),
              "overlap_excluding_forced_query_frame":overlap-1,
              "overlap_position_difference_px_median":float(np.median(differences)),
              "overlap_position_difference_px_max":float(differences.max()),
              "overlap_visibility_changes":int((visible[1:overlap] != short_visible[1:overlap]).sum()),
              "samples":samples, "independent_gt_frames":0,
              "warning":"Horizon sensitivity is NOT error against ground truth. Invisible predictions are not measurements."}
    atomic_json(args.output / "report.json", report)
    atomic_json(args.output / "review_template.json", {"not_ground_truth":True,"reviews":reviews})
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "run", "short", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    run(parser.parse_args())
