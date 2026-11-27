"""Prompt-assisted, two-object SAM2 video tracking with persistent object slots."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import subprocess


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def validate_prompts(prompt):
    if prompt.get("source_frame_index") != 0:
        raise ValueError("This runner requires first-frame initialization")
    if [a["id"] for a in prompt["athletes"]] != ["A", "B"]:
        raise ValueError("Exactly two ordered athlete prompts A/B are required")
    w, h = prompt["frame_size"]
    if w <= 0 or h <= 0:
        raise ValueError("Invalid frame size")
    if len(prompt["athletes"][0]["points"]) != len(prompt["athletes"][1]["points"]):
        raise ValueError("SAM batched prompts require equal point counts for both athletes")
    for athlete in prompt["athletes"]:
        if len(athlete["points"]) != len(athlete["labels"]) or 1 not in athlete["labels"]:
            raise ValueError("Each athlete needs matching labels and a positive point")
        for point, label in zip(athlete["points"], athlete["labels"]):
            if len(point) != 2 or label not in (0, 1):
                raise ValueError("Invalid prompt shape or label")
            x, y = point
            if not (math.isfinite(x) and math.isfinite(y) and 0 <= x < w and 0 <= y < h):
                raise ValueError("Prompt point outside source frame")


def read_slot_logits(predictor):
    """Read keyed model state, not filtered Results rows that can renumber absent objects."""
    state = predictor.inference_state
    frame = predictor.dataset.frame
    store = state["output_dict"]
    out = store["cond_frame_outputs"].get(frame)
    if out is None:
        out = store["non_cond_frame_outputs"][frame]
    ids = [state["obj_idx_to_id"][i] for i in range(len(state["obj_idx_to_id"]))]
    logits = out["pred_masks"].flatten(0, 1)
    if ids != [0, 1] or logits.shape[0] != 2:
        raise RuntimeError("Two-object slot contract changed; refusing identity relabeling")
    return logits


def mask_bbox(mask):
    import numpy as np
    y, x = np.nonzero(mask)
    if not len(x):
        return None
    return [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]


def run(args):
    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from ultralytics.models.sam import SAM2VideoPredictor
    from ultralytics.utils import ops

    if args.output.exists():
        raise FileExistsError("Previous output preserved; choose another run directory")
    prompt = json.loads(args.prompts.read_text(encoding="utf-8"))
    validate_prompts(prompt)
    corrections = {}
    for correction in prompt.get("corrections", []):
        index = correction["source_frame_index"]
        if not isinstance(index, int) or index <= 0 or index in corrections:
            raise ValueError("Correction frame indices must be positive and unique")
        validate_prompts(dict(correction, source_frame_index=0, frame_size=prompt["frame_size"]))
        corrections[index] = correction
    if args.max_frames < 0:
        raise ValueError("max-frames must be nonnegative")
    probe = json.loads(subprocess.check_output([
        str(args.ffprobe), "-v", "error", "-select_streams", "v:0", "-show_frames",
        "-show_entries", "frame=best_effort_timestamp_time:stream=width,height,avg_frame_rate",
        "-of", "json", str(args.source)], text=True))
    pts = [float(f["best_effort_timestamp_time"]) for f in probe["frames"]]
    if any(index >= len(pts) for index in corrections):
        raise ValueError("Correction frame outside source")
    if not pts or any(not math.isfinite(t) for t in pts) or any(b <= a for a, b in zip(pts, pts[1:])):
        raise ValueError("Nonmonotonic decoded PTS")
    w, h = probe["streams"][0]["width"], probe["streams"][0]["height"]
    if prompt["frame_size"] != [w, h]:
        raise ValueError("Prompt coordinate space does not match source")
    if prompt["source_sha256"] != digest(args.source):
        raise ValueError("Prompt source hash mismatch")
    n, d = map(int, probe["streams"][0]["avg_frame_rate"].split("/"))
    args.output.mkdir(parents=True)
    (args.output / "masks").mkdir()
    class AssistedPredictor(SAM2VideoPredictor):
        def get_model(self):
            model = super().get_model()
            model.non_overlap_masks_for_mem_enc = args.memory_nonoverlap
            return model

        def inference(self, im, bboxes=None, points=None, labels=None, masks=None):
            correction = corrections.get(self.dataset.frame - 1)
            if correction is not None:
                # Explicit, logged identity reinitialization; never count this as automatic recovery.
                self.inference_state = self._init_state(self.dataset.frames)
                points = [a["points"] for a in correction["athletes"]]
                labels = [a["labels"] for a in correction["athletes"]]
                bboxes, masks = None, None
                self.prompts.clear()
            return super().inference(im, bboxes=bboxes, points=points, labels=labels, masks=masks)

    predictor = AssistedPredictor(overrides={
        "model": str(args.model), "imgsz": 1024, "device": 0,
        "task": "segment", "mode": "predict", "conf": 0.01,
        "save": False, "verbose": False, "vid_stride": 1, "quantize": args.precision})
    points = [a["points"] for a in prompt["athletes"]]
    labels = [a["labels"] for a in prompt["athletes"]]
    stream = predictor(source=str(args.source), stream=True, points=points, labels=labels)
    encoder = None
    records, contacts = [], []
    status_counts = Counter()
    wanted = {min(range(len(pts)), key=lambda i: abs(pts[i]-pts[0]-t))
              for t in (0, 1, 4, 8, 12, 16, 20, 24, 32, 40, 48, 60, 70)}
    colors = [(220, 90, 230), (30, 220, 230)]
    previous_areas = [None, None]
    ownership_gate = None
    gate_counts = Counter()
    if args.ownership_gate:
        from ownership_gate import OwnershipGate
    try:
        encoder = subprocess.Popen([
            str(args.ffmpeg), "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{w}x{h+80}", "-r", str(n/d), "-i", "pipe:0", "-an", "-c:v", "libx264",
            "-preset", "fast", "-crf", "22", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(args.output / "athlete_tracking.mp4")], stdin=subprocess.PIPE)
        for source_index, result in enumerate(stream):
            if source_index >= len(pts) or predictor.dataset.frame != source_index + 1:
                raise RuntimeError("Unexpected frame order; refusing fabricated timestamps")
            frame = result.orig_img
            if source_index in corrections:
                previous_areas = [None, None]
            with torch.inference_mode():
                logits = ops.scale_masks(read_slot_logits(predictor)[None].float(), (h, w), padding=False)[0]
                raw = logits > 0
                overlap_pixels = int((raw[0] & raw[1]).sum().item())
                winner = logits.argmax(dim=0)
                masks = ((winner[None] == torch.arange(2, device=logits.device)[:, None, None]) & raw).cpu().numpy()
            canvas = np.zeros((h+80, w, 3), dtype=np.uint8)
            canvas[80:] = frame
            objects = []
            for slot, mask in enumerate(masks):
                athlete = prompt["athletes"][slot]
                area = int(mask.sum())
                box = mask_bbox(mask)
                flags = []
                if area < 300:
                    flags.append("missing_or_tiny_mask")
                if area > 0.60 * w * h:
                    flags.append("excessive_area")
                if overlap_pixels / max(1, area) > 0.35:
                    flags.append("mask_identity_conflict")
                last = previous_areas[slot]
                if last and (area / last > 3 or area / last < 0.25):
                    flags.append("abrupt_area_change")
                previous_areas[slot] = area
                state = "missing" if area < 300 else ("review" if flags else "tracked_unverified")
                status_counts[f"{athlete['id']}:{state}"] += 1
                objects.append({"athlete_id": athlete["id"], "model_object_id": slot,
                                "mask_area_px": area, "bbox_xyxy": box, "state": state,
                                "review_flags": flags, "keypoints": None})
            gate_result = None
            if args.ownership_gate:
                if ownership_gate is None:
                    ownership_gate = OwnershipGate(frame, masks)
                gate_result = ownership_gate.evaluate(
                    frame, masks, source_index, pts[source_index], [o["review_flags"] for o in objects])
                for item in gate_result["athletes"]:
                    gate_counts[f"{item['athlete_id']}:{item['decision']}"] += 1
            for slot, (mask, obj) in enumerate(zip(masks, objects)):
                area, box = obj["mask_area_px"], obj["bbox_xyxy"]
                color_bgr = colors[slot]
                display_state = obj["state"]
                if gate_result is not None:
                    held = gate_result["athletes"][slot]["decision"] == "abstain"
                    display_state = "HOLD" if held else "APPEARANCE ONLY"
                    if held:
                        color_bgr = (140, 140, 140)
                if area >= 300:
                    color = np.array(color_bgr, dtype=np.float32)
                    canvas[80:][mask] = (frame[mask]*0.72 + color*0.28).astype(np.uint8)
                    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    shifted = [c + np.array([[[0,80]]]) for c in contours]
                    cv2.drawContours(canvas, shifted, -1, color_bgr, 2)
                    x1,y1,x2,y2 = box
                    cv2.rectangle(canvas, (x1,y1+80), (x2,y2+80), color_bgr, 2)
                    cv2.putText(canvas, f"{obj['athlete_id']} | {display_state}", (x1, max(100,y1+74)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color_bgr,2,cv2.LINE_AA)
            t = pts[source_index]-pts[0]
            cv2.putText(canvas, f"TWO ATHLETES | t={t:.3f}s | A: pink shorts | B: dark shorts",
                        (12,25),cv2.FONT_HERSHEY_SIMPLEX,0.65,(255,255,255),1,cv2.LINE_AA)
            cv2.putText(canvas, "SAM 2.1 | prompt-assisted video tracking | masks, NOT verified joints",
                        (12,50),cv2.FONT_HERSHEY_SIMPLEX,0.58,(210,210,210),1,cv2.LINE_AA)
            status_line = "A="+objects[0]["state"]+"   B="+objects[1]["state"]+" | no injury score"
            if gate_result is not None:
                status_line = " | ".join(o["athlete_id"]+": "+(",".join(o["reasons"]) or "appearance only; unverified")
                                         for o in gate_result["athletes"])
            font_scale = min(0.5, (w-24) / max(1, cv2.getTextSize(status_line, cv2.FONT_HERSHEY_SIMPLEX, 1, 1)[0][0]))
            cv2.putText(canvas, status_line,
                        (12,72),cv2.FONT_HERSHEY_SIMPLEX,font_scale,(220,220,220),1,cv2.LINE_AA)
            encoder.stdin.write(canvas.tobytes())
            record = {"source_frame_index": source_index, "decoded_pts_s": pts[source_index],
                      "relative_time_s": t, "raw_overlap_pixels": overlap_pixels, "athletes": objects,
                      "manual_reinitialization":source_index == 0 or source_index in corrections}
            if gate_result is not None:
                record["ownership_gate"] = gate_result
            records.append(record)
            if source_index % 6 == 0 or source_index in wanted:
                label_map = masks[0].astype(np.uint8) + masks[1].astype(np.uint8)*2
                Image.fromarray(label_map).save(args.output / "masks" / f"{source_index:06d}.png")
            if source_index in wanted:
                im = Image.fromarray(cv2.cvtColor(canvas,cv2.COLOR_BGR2RGB))
                im.save(args.output / f"sample_{source_index:05d}.jpg",quality=94)
                im.thumbnail((640,400))
                contacts.append(im)
            if (source_index+1) % 100 == 0:
                print(f"Tracked {source_index+1} frames, t={t:.1f}s",flush=True)
            if args.max_frames and len(records) >= args.max_frames:
                break
        if not args.max_frames and len(records) != len(pts):
            raise RuntimeError("Incomplete source decode")
        encoder.stdin.close()
        if encoder.wait(timeout=60):
            raise RuntimeError("Video encoding failed")
    finally:
        stream.close()
        if getattr(predictor, "dataset", None) is not None and hasattr(predictor.dataset, "cap"):
            predictor.dataset.cap.release()
        if encoder is not None and encoder.poll() is None:
            encoder.kill()
            encoder.wait()
    sheet = Image.new("RGB",(1280,((len(contacts)+1)//2)*400),(20,20,20))
    for index, im in enumerate(contacts):
        sheet.paste(im,((index%2)*640,(index//2)*400))
    sheet.save(args.output / "contact_sheet.jpg",quality=94)
    save_json(args.output / "tracks.json",records)
    summary = {"created_at":datetime.now(timezone.utc).isoformat(),
               "source_sha256":digest(args.source),"model_sha256":digest(args.model),
               "prompt_sha256":digest(args.prompts),"code_sha256":digest(Path(__file__)),
               "precision":args.precision,"frames":len(records),"fps":n/d,
               "mode":"prompt-assisted SAM2 video object segmentation; no biometric identification",
               "packages":{p:importlib.metadata.version(p) for p in ("ultralytics","torch","torchvision","numpy","opencv-python")},
               "state_counts":dict(status_counts),
               "manual_prompt_frames":[r["source_frame_index"] for r in records if r["manual_reinitialization"]],
               "non_overlap_memory":args.memory_nonoverlap,
               "limitations":["Masks are estimates, not verified anatomical ownership",
                              "Fixed slots do not establish zero ID switches",
                              "No independent expert ground truth or injury analysis",
                              "Only configured manual resets; no automatic shot detector",
                              "Mask non-overlap is imposed, not a measured success rate"]}
    if ownership_gate is not None:
        gate_path = Path(__file__).with_name("ownership_gate.py")
        summary["ownership_gate"] = {
            "code_sha256": digest(gate_path), "counts": dict(gate_counts),
            "reference": ownership_gate.reference(), "alters_model_masks": False,
            "note": "Contradiction/observability screen only; no verified identity or joint outputs"}
        (args.output / "ownership_gate_snapshot.py").write_bytes(gate_path.read_bytes())
    save_json(args.output / "summary.json",summary)
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source","model","prompts","ffprobe","ffmpeg","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--max-frames",type=int,default=0)
    parser.add_argument("--precision",type=int,choices=[16,32],default=16)
    parser.add_argument("--memory-nonoverlap",action="store_true")
    parser.add_argument("--ownership-gate",action="store_true",
                        help="Screen appearance contradictions; abstain without identity proof")
    run(parser.parse_args())
