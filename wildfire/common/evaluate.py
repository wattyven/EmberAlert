"""Score a submission folder the way the server does.

    python common/evaluate.py --submission submissions/yolo_x_int8 --coco data_clean/coco/val.json \
        --images data_clean/yolo/images/val [--per-source] [--limit 500]

Mirrors the starting kit (platform/runner.py, ingestion.py, score.py), which does not run on native
Windows (ingestion.py needs the Unix-only `pwd` module):
  * static checks with the kit's own model_checks.py (size limit, file rules, INT8 verdict) if found
  * images decoded with PIL .convert("RGB"), like runner.py (cv2 would apply EXIF rotation, PIL doesn't)
  * predict() per image in 4 processes x 2 threads, like the server
  * detections validated like ingestion.py: label aliases, boxes clipped to the image, empty boxes
    dropped, top 100 by score, bbox rounded to 0.01 px and score to 1e-5
  * COCO mAP@[.50:.95] with pycocotools, like score.py; plus per-class (and optionally per-source) AP
Final word: the kit's check_submission.py inside the scoring Docker image (or WSL).
"""
import os as _os
_os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import argparse
import contextlib
import importlib.util
import io
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.sources import source_of  # noqa: E402

MODEL_EXTS = (".onnx", ".pt", ".pth")
DEFAULT_KIT = Path(__file__).resolve().parents[2] / "Starting Kit"
CLASSES = {"fire": "Fire", "smoke": "Smoke", "ground vehicle": "Ground vehicle", "ground vehicles": "Ground vehicle",
           "ground_vehicle": "Ground vehicle", "ground_vehicles": "Ground vehicle",
           "vehicle": "Ground vehicle", "vehicles": "Ground vehicle"}   # = ingestion.py CLASSES
MAX_DETS = 100


def load_submission(sub_dir):
    sys.dont_write_bytecode = True            # keep __pycache__ out of the submission folder
    sub_dir = Path(sub_dir)
    spec = importlib.util.spec_from_file_location("submission_predict", sub_dir / "predict.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(sub_dir))          # the server puts the submission folder on sys.path
    spec.loader.exec_module(mod)
    models = [p for p in sub_dir.iterdir() if p.suffix.lower() in MODEL_EXTS]
    assert len(models) == 1, f"expected exactly one model file, found {models}"
    return mod, models[0]


def kit_checks(sub_dir, kit_dir):
    """Run the starting kit's model_checks.py (pure Python, no model code executed). Returns the INT8 report."""
    mc_path = Path(kit_dir) / "platform" / "model_checks.py"
    if not mc_path.exists():
        print(f"[checks] starting kit not found at {kit_dir}; skipped (pass --kit)")
        return None
    spec = importlib.util.spec_from_file_location("kit_model_checks", mc_path)
    mc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mc)
    try:
        _, model_path, _, total, _ = mc.list_submission(str(sub_dir))
    except mc.CheckFailed as e:
        raise SystemExit(f"SUBMISSION WOULD BE REJECTED: {e}")
    int8, problem = mc.int8_summary(model_path)
    frac = int8.get("int8_fraction")
    print(f"[checks] size {total:,} bytes ({mc.mb(total):.2f} MB, limit < {mc.MAX_TOTAL_BYTES:,}): OK")
    if frac is None:
        print(f"[checks] INT8: could not inspect ({problem})")
    elif problem:
        print(f"[checks] INT8: {frac:.1%} of weights, NOT counted as an INT8 model ({problem})")
    else:
        print(f"[checks] INT8: {frac:.1%} of weights, counted as an INT8 model")
    return int8


_W = {}


def _init_worker(sub_dir, threads):
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        _os.environ[k] = str(threads)
    mod, model_path = load_submission(sub_dir)
    _W["mod"], _W["model"] = mod, mod.load_model(str(model_path))


def _predict_file(job):
    img_id, path = job
    with Image.open(path) as im:                       # = runner.py
        rgb = np.array(im.convert("RGB"))
    t = time.perf_counter()
    out = _W["mod"].predict(_W["model"], rgb)
    return img_id, out, time.perf_counter() - t, rgb.shape[1], rgb.shape[0]


def validate(dets, w, h):
    """= ingestion.py: parse, alias labels, clip, drop empty boxes, keep the 100 best. Returns (kept, n_invalid)."""
    parsed, invalid = [], 0
    for d in dets if isinstance(dets, (list, tuple)) else []:
        try:
            if isinstance(d, dict):
                label, (x1, y1, x2, y2), score = d["label"], d["box"], d["score"]
            else:
                label, x1, y1, x2, y2, score = d
            label = CLASSES.get(str(label).strip().lower())
            vals = [float(v) for v in (x1, y1, x2, y2, score)]
        except (KeyError, TypeError, ValueError):
            invalid += 1
            continue
        if label is None or not all(math.isfinite(v) for v in vals):
            invalid += 1
            continue
        x1, y1, x2, y2, score = vals
        x1, x2 = max(0.0, min(x1, w)), max(0.0, min(x2, w))
        y1, y2 = max(0.0, min(y1, h)), max(0.0, min(y2, h))
        if x2 <= x1 or y2 <= y1:
            invalid += 1
            continue
        parsed.append((score, label, x1, y1, x2, y2))
    parsed.sort(key=lambda t: -t[0])
    return parsed[:MAX_DETS], invalid


def coco_eval(gt, dets, img_ids, quiet=True):
    from pycocotools.cocoeval import COCOeval
    if not dets:
        return None
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf) if quiet else contextlib.nullcontext():
        ev = COCOeval(gt, gt.loadRes(dets), "bbox")
        ev.params.imgIds = img_ids
        ev.evaluate(); ev.accumulate(); ev.summarize()
    return ev


def class_ap(ev, k):
    prec = ev.eval["precision"][:, :, k, 0, -1]          # IoU x recall, area=all, maxDets=100
    ap = prec[prec > -1].mean() if (prec > -1).any() else float("nan")
    p50 = prec[0]
    ap50 = p50[p50 > -1].mean() if (p50 > -1).any() else float("nan")
    return ap, ap50


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", required=True)
    ap.add_argument("--coco", required=True, help="COCO json with ground truth (category names Fire/Smoke/Ground vehicle)")
    ap.add_argument("--images", required=True)
    ap.add_argument("--limit", type=int, default=0, help="evaluate only N images (spread over the set)")
    ap.add_argument("--save", default="", help="optional path to write raw detections json")
    ap.add_argument("--procs", type=int, default=4, help="parallel processes, like the server (4 x 2 threads)")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--per-source", action="store_true", help="also print AP per source dataset")
    ap.add_argument("--kit", default=str(DEFAULT_KIT), help="starting kit folder (for model_checks.py)")
    ap.add_argument("--json-out", default="", help="write the summary metrics to this json file")
    args = ap.parse_args()

    from pycocotools.coco import COCO

    int8 = kit_checks(args.submission, args.kit)
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(args.coco)
    name2cat = {c["name"]: c["id"] for c in gt.loadCats(gt.getCatIds())}
    img_ids = sorted(gt.getImgIds())
    if args.limit and args.limit < len(img_ids):
        img_ids = img_ids[:: max(1, len(img_ids) // args.limit)][: args.limit]  # spread: val is sorted by source
    jobs = [(i, str(Path(args.images) / gt.loadImgs(i)[0]["file_name"])) for i in img_ids]

    t0 = time.perf_counter()
    results = []
    if args.procs <= 1:
        _init_worker(args.submission, args.threads)
        print(f"load_model: {time.perf_counter() - t0:.2f}s")
        for k, job in enumerate(jobs):
            results.append(_predict_file(job))
            if (k + 1) % 500 == 0:
                print(f"  {k + 1}/{len(jobs)}")
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(args.procs, initializer=_init_worker, initargs=(args.submission, args.threads)) as ex:
            for k, r in enumerate(ex.map(_predict_file, jobs, chunksize=8)):
                results.append(r)
                if (k + 1) % 2000 == 0:
                    print(f"  {k + 1}/{len(jobs)}")
    wall = time.perf_counter() - t0
    print(f"wall time {wall:.0f}s for {len(jobs)} images with {args.procs} process(es) x {args.threads} threads: "
          f"{len(jobs) / wall:.1f} img/s")

    dets, times, invalid, given = [], [], 0, 0
    for img_id, out, dt, w, h in results:
        times.append(dt)
        given += len(out) if isinstance(out, (list, tuple)) else 0
        kept, bad = validate(out, w, h)
        invalid += bad
        for score, label, x1, y1, x2, y2 in kept:
            dets.append({"image_id": img_id, "category_id": name2cat[label],
                         "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                         "score": round(score, 5)})
    ms = np.array(times) * 1000
    print(f"latency per image: median {np.median(ms):.0f} ms, p95 {np.percentile(ms, 95):.0f} ms, max {ms.max():.0f} ms "
          f"(server budget ~1000 ms on 2 threads; a fast desktop CPU under-reports server latency, keep ~2x headroom)")
    if invalid:
        print(f"WARNING: {invalid}/{given} detections invalid (unknown label, non-finite or empty box): ignored")
    if args.save:
        Path(args.save).write_text(json.dumps(dets))
    if not dets:
        print("No detections -> mAP 0")
        return

    ev = coco_eval(gt, dets, img_ids, quiet=False)
    print("\nper-class AP50:95 / AP50:")
    for k, cat_id in enumerate(ev.params.catIds):
        a, a50 = class_ap(ev, k)
        print(f"  {gt.cats[int(cat_id)]['name']:<15} {a:.4f} / {a50:.4f}")
    summary = {"map": float(ev.stats[0]), "map50": float(ev.stats[1]), "images": len(img_ids),
               "latency_ms_median": float(np.median(ms)), "int8_fraction": (int8 or {}).get("int8_fraction")}

    if args.per_source:
        by_src = defaultdict(list)
        for i in img_ids:
            by_src[source_of(gt.loadImgs(i)[0]["file_name"])].append(i)
        dets_by_img = defaultdict(list)
        for d in dets:
            dets_by_img[d["image_id"]].append(d)
        print(f"\nper-source mAP50:95 (mAP50)  [n images]   mean over sources = the 'evenly drawn' view")
        rows, negatives = [], []
        for s, ids in sorted(by_src.items()):
            if not gt.getAnnIds(imgIds=ids):          # background-only source: AP undefined, FPs still hurt pooled mAP
                negatives.append((s, sum(len(dets_by_img[i]) for i in ids) / len(ids), len(ids)))
                continue
            sd = [d for i in ids for d in dets_by_img[i]]
            e = coco_eval(gt, sd, ids) if sd else None
            m, m50 = (max(e.stats[0], 0.0), max(e.stats[1], 0.0)) if e else (0.0, 0.0)
            rows.append((s, m, m50, len(ids)))
        for s, m, m50, n in sorted(rows, key=lambda r: r[1]):
            print(f"  {s:<26} {m:.3f} ({m50:.3f})  [{n}]")
        for s, per_img, n in negatives:
            print(f"  {s:<26} no objects: {per_img:.1f} detections/image  [{n}]")
        summary["per_source"] = {s: m for s, m, _, _ in rows}
        summary["mean_over_sources"] = float(np.mean([m for _, m, _, _ in rows]))
        print(f"  {'MEAN OVER SOURCES':<26} {summary['mean_over_sources']:.3f}")

    print(f"\nmAP50:95 = {ev.stats[0]:.4f}   mAP50 = {ev.stats[1]:.4f}")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
