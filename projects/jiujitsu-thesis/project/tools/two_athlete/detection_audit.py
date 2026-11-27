"""Save a fixed-frame detector audit before choosing tracking settings."""
import argparse
import json
from pathlib import Path


def main():
    import cv2
    from PIL import Image
    from ultralytics import YOLO

    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    model = YOLO(str(args.model))
    cap = cv2.VideoCapture(str(args.source))
    images, records = [], []
    for t in (0, 1, 4, 8, 12, 16, 20, 24, 32, 40, 48, 60, 70):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"Cannot decode t={t}")
        result = model.predict(frame, imgsz=960, conf=0.20, iou=0.6, device=0, verbose=False)[0]
        record = {"time_s": t, "boxes": result.boxes.xyxy.cpu().tolist(),
                  "scores": result.boxes.conf.cpu().tolist(),
                  "keypoints": result.keypoints.data.cpu().tolist()}
        records.append(record)
        canvas = result.plot(labels=False, kpt_line=False)
        for i, box in enumerate(record["boxes"]):
            x, y = map(round, box[:2])
            cv2.putText(canvas, str(i), (max(0,x), max(20,y)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
        cv2.putText(canvas, f"t={t}s, raw detections={len(record['boxes'])}", (20,35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255),2)
        im = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        im.save(args.output / f"t{t:02d}.jpg", quality=94)
        im.thumbnail((640, 360))
        images.append(im)
    cap.release()
    sheet = Image.new("RGB", (1280, ((len(images)+1)//2)*360))
    for i, im in enumerate(images):
        sheet.paste(im, ((i%2)*640, (i//2)*360))
    sheet.save(args.output / "sheet.jpg", quality=94)
    (args.output / "detections.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(json.dumps([{ "time_s": r["time_s"], "count": len(r["boxes"])} for r in records]))


if __name__ == "__main__":
    main()
