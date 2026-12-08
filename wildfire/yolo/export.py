"""Export a trained YOLO checkpoint to ready-to-zip submission folders, one per precision.

    python yolo/export.py --set train.name=yolo26n_fast                       # precisions from config
    python yolo/export.py --set train.name=yolo26n_fast export.precision=[fp16] export.eval_limit=500

Steps: Ultralytics ONNX export (FP32) -> each precision in export.precision -> submissions/<name>/
{model.onnx, predict.py, infer.json} + <name>.zip, size-checked with the starting kit's own checks ->
local mAP on the val split -> comparison table. Ranking uses mAP only (INT8 is just reported), so
keep the precision that scores best: fp16 yolo26n (~5 MB) fits the limit too.
"""
import os as _os
_os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")  # silence libtiff/GeoTIFF tag warnings
import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from common.cfg import apply_overrides, load_cfg, rel  # noqa: E402
from common import onnx_tools  # noqa: E402


def main():
    sys.stdout.reconfigure(line_buffering=True)  # keep our lines in order with the evaluate.py subprocess
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    ap.add_argument("--set", nargs="*")
    args = ap.parse_args()
    cfg = apply_overrides(load_cfg(args.config), args.set)
    ex, inf = cfg["export"], dict(cfg["inference"])
    assert int(inf["imgsz"]) == int(ex["imgsz"]), "inference.imgsz must equal export.imgsz"
    precisions = ex["precision"] if isinstance(ex["precision"], list) else [ex["precision"]]

    from ultralytics import YOLO

    run = cfg["train"]["name"]
    # QAT runs: last.pt (best.pt may be a full-precision epoch, which 4-bit rounding would wreck)
    ckpt = "last.pt" if cfg["train"].get("qat") else "best.pt"
    weights = rel(cfg, ex["weights"]) if ex.get("weights") else \
        rel(cfg, cfg["train"]["project"]) / run / "weights" / ckpt
    if not weights.exists():
        raise SystemExit(f"no checkpoint at {weights} (check train.name / export.weights)")
    print(f"[export] {weights}")
    yolo = YOLO(str(weights))
    from torch import nn
    nq = 0
    for m in yolo.model.modules():  # QAT layers -> plain convs; int4w re-applies the same quantizer
        if type(m).__name__ == "QConv2d":
            m.__class__ = nn.Conv2d
            nq += 1
    if nq:
        print(f"[export] {nq} QAT conv layers (trained through the 4-bit quantizer)")
    elif cfg["train"].get("qat"):
        print("[export] WARNING: QAT run but this checkpoint has no QAT layers (training stopped before the QAT "
              "phase?): 4-bit rounding without QAT costs most of the mAP")
    head_idx = len(yolo.model.model) - 1
    # end2end: YOLO26's NMS-free one-to-one head, output (1, 300, 6). Otherwise the one-to-many head,
    # output (1, 4+nc, anchors), with NMS in predict.py: the same head Ultralytics validates with during training.
    e2e = bool(ex.get("end2end", False))
    # rect: dynamic height/width, so predict.py can feed padding-free (non-square) inputs
    rect = bool(ex.get("rect", False))
    fp32 = Path(yolo.export(format="onnx", imgsz=int(ex["imgsz"]), opset=int(ex["opset"]),
                            simplify=bool(ex["simplify"]), dynamic=rect, nms=False if e2e else None))
    print(f"[export] {'end-to-end (NMS-free)' if e2e else 'one-to-many head + NMS in predict.py'}"
          f"{', rectangular inputs (dynamic H/W)' if rect else ''}")
    tag = ("_e2e" if e2e else "") + ("_rect" if rect else "")

    # INT8 calibration uses the exact preprocessing from predict.py
    import predict as P
    infer_cfg = {**P.DEFAULTS, **inf, "names": cfg["names"], "rect": rect}

    def preprocess_fn(rgb):
        return P.preprocess(rgb, infer_cfg, "images")[0]

    qcfg = dict(ex.get("int8") or {})
    qcfg["int4"] = ex.get("int4") or {}
    if cfg["train"].get("qat"):  # use exactly the quantizer the network was trained through
        q = cfg["train"]["qat"]
        qcfg["int4"] = dict(qcfg["int4"], mse=False, target_bytes=None, group=int(q.get("group", 64)),
                            keep8_patterns=list(qcfg["int4"].get("keep8_patterns") or []) + list(q.get("keep8") or []))
    qcfg["exclude_node_patterns"] = [p.replace("{head}", str(head_idx)) for p in qcfg.get("exclude_node_patterns", [])]
    data_root = rel(cfg, cfg["data_yaml"]).parent
    calib = onnx_tools.sample_images(data_root / "images" / "train", int(qcfg.get("calib_images", 300))) \
        if any(p in ("int8", "int8_fp16") for p in precisions) else None  # int8w needs no calibration

    results = {}
    for prec in precisions:
        print(f"\n===== {prec} =====")
        final = fp32.with_name(f"{fp32.stem}_{ex['imgsz']}{tag}_{prec}.onnx")
        onnx_tools.convert_precision(fp32, final, prec, calib, preprocess_fn, qcfg)
        name = str(ex.get("out_name", "yolo_{run}_{imgsz}_{precision}")).format(
            run=run, imgsz=ex["imgsz"], precision=prec) + tag
        sub = onnx_tools.assemble_submission(rel(cfg, ex["out_root"]) / name, final, HERE / "predict.py",
                                             {**infer_cfg, "fold_weight_dq": prec in ("int8w", "int4w")})
        res = {"folder": str(sub), "bytes": onnx_tools.dir_size(sub)}
        if ex.get("evaluate"):
            out_json = sub.parent / f"{name}_val.json"
            cmd = [sys.executable, str(HERE.parent / "common" / "evaluate.py"), "--submission", str(sub),
                   "--coco", str(data_root.parent / "coco" / "val.json"), "--images", str(data_root / "images" / "val"),
                   "--json-out", str(out_json)]
            if ex.get("eval_limit"):
                cmd += ["--limit", str(ex["eval_limit"])]
            if ex.get("per_source"):
                cmd.append("--per-source")
            subprocess.run(cmd, check=True)
            res.update(json.loads(out_json.read_text()))
        if ex.get("zip", True):
            res["zip"] = str(onnx_tools.make_zip(sub))
        results[prec] = res

    print(f"\n{'precision':<11}{'MB':>7}{'mAP50:95':>10}{'mAP50':>8}{'src-mean':>9}{'ms':>6}{'INT8':>7}  folder")
    for prec, r in results.items():
        i8 = r.get("int8_fraction")
        print(f"{prec:<11}{r['bytes'] / 2**20:>7.2f}{r.get('map', float('nan')):>10.4f}{r.get('map50', float('nan')):>8.4f}"
              f"{r.get('mean_over_sources', float('nan')):>9.4f}{r.get('latency_ms_median', float('nan')):>6.0f}"
              f"{'' if i8 is None else f'{i8:.0%}':>7}  {Path(r['folder']).name}")


if __name__ == "__main__":
    main()
