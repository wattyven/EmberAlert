"""Run a submission folder (model.onnx + predict.py + infer.json) on images and save them with the
detections drawn: box, class label and confidence. Optionally draws the ground truth too (thin white).

    python wildfire/yolo/demo.py --model models/yolo26s_832_int4w --images path/to/images --out demo_out
    python wildfire/yolo/demo.py ... --coco data_clean/coco/val.json     # also draw ground-truth boxes
"""
import argparse
import importlib.util
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

COLORS = {"Fire": (40, 80, 235), "Smoke": (230, 150, 40), "Ground vehicle": (60, 190, 60)}  # BGR
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def load_submission(folder):
    spec = importlib.util.spec_from_file_location("submission_predict", os.path.join(folder, "predict.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, mod.load_model(os.path.join(folder, "model.onnx"))


def ground_truth(coco_path):
    d = json.loads(Path(coco_path).read_text())
    by_name = {im["file_name"].split("/")[-1]: im["id"] for im in d["images"]}
    boxes = {}
    for a in d["annotations"]:
        x, y, w, h = a["bbox"]
        boxes.setdefault(a["image_id"], []).append([x, y, x + w, y + h])
    return by_name, boxes


def draw(img, dets, gt=(), conf=0.25):
    s = max(img.shape[:2]) / 900  # scale line width and font to the image
    th, fs = max(1, round(2 * s)), 0.5 * max(s, 0.6)
    for x1, y1, x2, y2 in gt:  # white with a dark outline, visible on any background
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (20, 20, 20), th + 2)
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (255, 255, 255), th)
    for d in sorted(dets, key=lambda d: d["score"]):
        if d["score"] < conf:
            continue
        c = COLORS.get(d["label"], (0, 255, 255))
        x1, y1, x2, y2 = (int(v) for v in d["box"])
        cv2.rectangle(img, (x1, y1), (x2, y2), c, th)
        text = f"{d['label']} {d['score']:.2f}"
        (tw, tht), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, max(1, th // 2))
        ty = y1 - 4 if y1 - tht - 6 > 0 else y1 + tht + 6
        cv2.rectangle(img, (x1, ty - tht - 4), (x1 + tw + 4, ty + base - 2), c, -1)
        cv2.putText(img, text, (x1 + 2, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), max(1, th // 2),
                    cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="submission folder: model.onnx + predict.py + infer.json")
    ap.add_argument("--images", required=True, help="folder of images, or one image")
    ap.add_argument("--out", default="demo_out")
    ap.add_argument("--conf", type=float, default=0.25, help="draw detections at or above this confidence")
    ap.add_argument("--coco", default="", help="optional COCO json: also draw ground-truth boxes (white)")
    a = ap.parse_args()
    mod, model = load_submission(a.model)
    src = Path(a.images)
    files = [src] if src.is_file() else sorted(p for p in src.iterdir() if p.suffix.lower() in EXTS)
    by_name, gt = ground_truth(a.coco) if a.coco else ({}, {})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for p in files:
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            print(f"skip (unreadable): {p.name}")
            continue
        t = time.perf_counter()
        dets = mod.predict(model, np.ascontiguousarray(bgr[:, :, ::-1]))  # predict() takes RGB
        ms = (time.perf_counter() - t) * 1000
        img = draw(bgr.copy(), dets, gt.get(by_name.get(p.name), ()), a.conf)
        cv2.imwrite(str(out / (p.stem + ".jpg")), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        kept = [d for d in dets if d["score"] >= a.conf]
        summary = ", ".join(f"{d['label']} {d['score']:.2f}" for d in sorted(kept, key=lambda d: -d["score"])[:6])
        print(f"{p.name}: {len(kept)} detection(s) >= {a.conf} in {ms:.0f} ms  {summary}")


if __name__ == "__main__":
    main()
