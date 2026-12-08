"""
scripts/run_real_yolo.py

Run YOLOv8 over every Astyx front-camera frame and store the vehicle
detections as JSON (consumed by scripts/run_eval_real.py).

    python scripts/run_real_yolo.py [--data data/raw/astyx_hires2019] [--conf 0.25]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from perception.radar.astyx import AstyxDataset  # noqa: E402

# COCO ids: car, motorcycle, bus, truck
VEHICLE_COCO = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/raw/astyx_hires2019")
    ap.add_argument("--out", default="data/processed/real_yolo_detections.json")
    ap.add_argument("--weights", default="yolov8n.pt")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--max-frames", type=int, default=0, help="0 = all frames")
    args = ap.parse_args()

    from ultralytics import YOLO

    ds = AstyxDataset(args.data)
    model = YOLO(args.weights)
    n = len(ds) if not args.max_frames else min(args.max_frames, len(ds))

    out, total, t0 = {}, 0, time.time()
    for i in range(n):
        fr = ds.frame(i)
        res = model.predict(fr.image_path, conf=args.conf, imgsz=args.imgsz, verbose=False)[0]
        dets = []
        for b in res.boxes:
            cid = int(b.cls)
            if cid not in VEHICLE_COCO:
                continue
            x1, y1, x2, y2 = (float(v) for v in b.xyxy[0])
            dets.append({"class_id": cid, "class_name": VEHICLE_COCO[cid],
                         "conf": round(float(b.conf), 4), "bbox": [x1, y1, x2, y2]})
        out[str(fr.index)] = dets
        total += len(dets)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{n} frames  {total} vehicle detections  ({time.time() - t0:.0f}s)")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump({"weights": args.weights, "conf": args.conf, "imgsz": args.imgsz,
                   "frames": out}, fh)
    print(f"{n} frames, {total} vehicle detections -> {args.out}")


if __name__ == "__main__":
    main()
