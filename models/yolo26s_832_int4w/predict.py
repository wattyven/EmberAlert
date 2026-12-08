"""Submission entry point for YOLO-family ONNX models.

Settings come from infer.json next to the model file (written by export.py from config.yaml).
Only uses numpy, cv2, onnxruntime and the standard library.
Handles both ONNX output layouts Ultralytics produces:
  end-to-end (YOLO26 / YOLOv10):  (1, K, 6)       [x1, y1, x2, y2, score, cls] in input pixels
  raw (YOLOv8 / 11, or e2e off):  (1, 4 + nc, A)  [cx, cy, w, h, cls scores...] -> NMS here
"""
import json
import os

import cv2
import numpy as np
import onnxruntime as ort

DEFAULTS = {
    "names": ["Fire", "Smoke", "Ground vehicle"],
    "imgsz": 640, "conf_thres": 0.001, "iou_thres": 0.65, "max_det": 100,
    "pre_nms_topk": 3000, "num_threads": 2, "downscale_interp": "area", "tta_hflip": False,
    "tta_merge": "nms", "wbf_iou": 0.55,
    "fold_weight_dq": False,  # export.py sets true for weight-only INT8/4-bit models (no quantized activations)
    "rect": False,  # export.py sets true for dynamic-H/W models: pad only to a multiple of 32, not to a square
}
STRIDE = 32


def load_model(model_path: str):
    cfg = dict(DEFAULTS)
    cfg_path = os.path.join(os.path.dirname(os.path.abspath(model_path)), "infer.json")
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            cfg.update(json.load(f))
    so = ort.SessionOptions()
    so.intra_op_num_threads = int(cfg["num_threads"])
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if cfg.get("fold_weight_dq"):
        # Weight-only INT8: without this, ORT keeps the DequantizeLinear of each constant weight (in case it
        # could fuse a QDQ group) and re-runs it on every image; with it, the weights are folded to float once.
        so.add_session_config_entry("session.disable_quant_qdq", "1")
    sess = ort.InferenceSession(model_path, sess_options=so, providers=["CPUExecutionProvider"])
    return {"sess": sess, "cfg": cfg, "input": sess.get_inputs()[0].name}


# ----------------------------------------------------------------------------- pre-processing
def letterbox(image, size, downscale_interp="area", rect=False):
    """Ultralytics-style: keep aspect ratio, pad with 114 to size x size, or with rect=True only up to the next
    multiple of 32 on each side (like Ultralytics' auto=True). Returns img, gain, (padw, padh)."""
    h, w = image.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    if (nw, nh) != (w, h):
        interp = cv2.INTER_AREA if (r < 1 and downscale_interp == "area") else cv2.INTER_LINEAR
        image = cv2.resize(image, (nw, nh), interpolation=interp)
    tw, th = ((-(-nw // STRIDE) * STRIDE, -(-nh // STRIDE) * STRIDE) if rect else (size, size))
    dw, dh = (tw - nw) / 2, (th - nh) / 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    image = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return image, r, (left, top)


def to_rgb3(image):
    if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)
    elif image.shape[2] == 4:
        image = image[:, :, :3]
    elif image.shape[2] == 1:
        image = np.repeat(image, 3, axis=2)
    return np.ascontiguousarray(image)


def preprocess(image, cfg, input_name="images"):
    """Also used by export.py for INT8 calibration, so calibration sees exactly what inference sees."""
    img, gain, pad = letterbox(to_rgb3(image), int(cfg["imgsz"]), cfg.get("downscale_interp", "area"),
                               bool(cfg.get("rect", False)))
    x = np.ascontiguousarray(img.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
    return {input_name: x}, gain, pad


# ----------------------------------------------------------------------------- post-processing
def nms_classwise(boxes, scores, classes, iou_thres, max_det):
    """boxes xyxy (N,4). Class-wise NMS via coordinate offset trick."""
    if len(boxes) == 0:
        return np.zeros(0, dtype=np.int64)
    offs = boxes + (classes.astype(np.float32) * 10000.0)[:, None]
    x1, y1, x2, y2 = offs.T
    areas = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    order = scores.argsort()[::-1]
    keep = []
    while order.size and len(keep) < max_det:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]]); yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]]); yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = (xx2 - xx1).clip(0) * (yy2 - yy1).clip(0)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thres]
    return np.array(keep, dtype=np.int64)


def nms(boxes, scores, classes, iou_thres, max_det):
    """iou_thres: one float, or a list with one threshold per class id (tuned per class on val)."""
    if np.isscalar(iou_thres):
        return nms_classwise(boxes, scores, classes, float(iou_thres), max_det)
    keep = []
    for c in np.unique(classes):
        idx = np.nonzero(classes == c)[0]
        keep.append(idx[nms_classwise(boxes[idx], scores[idx], classes[idx], float(iou_thres[int(c)]), max_det)])
    keep = np.concatenate(keep) if keep else np.zeros(0, dtype=np.int64)
    return keep[np.argsort(-scores[keep])][:max_det]


def wbf(views, iou_thr, max_det):
    """Weighted box fusion across TTA views. views: [(boxes xyxy, scores, classes)], each already
    NMS'd (<= max_det boxes). Boxes of the same class with IoU > iou_thr (vs the running fused box)
    are averaged, weighted by score; fused score = sum of member scores / number of views, so a box
    seen in one view only keeps half its score. Returns fused boxes, scores, classes (top max_det)."""
    n_views = len(views)
    B = np.concatenate([v[0] for v in views]).astype(np.float32)
    S = np.concatenate([v[1] for v in views]).astype(np.float32)
    C = np.concatenate([v[2] for v in views]).astype(np.int64)
    if not len(S):
        return B, S, C
    fb, fw, fs, fc = [], [], [], []          # fused box (weighted mean), weight sum, score sum, class
    for i in np.argsort(-S):
        j = -1
        if fb:
            cand = np.nonzero(np.asarray(fc) == C[i])[0]
            if len(cand):
                f = np.asarray([fb[k] for k in cand])
                xx1 = np.maximum(f[:, 0], B[i, 0]); yy1 = np.maximum(f[:, 1], B[i, 1])
                xx2 = np.minimum(f[:, 2], B[i, 2]); yy2 = np.minimum(f[:, 3], B[i, 3])
                inter = (xx2 - xx1).clip(0) * (yy2 - yy1).clip(0)
                area = (f[:, 2] - f[:, 0]) * (f[:, 3] - f[:, 1]) + (B[i, 2] - B[i, 0]) * (B[i, 3] - B[i, 1])
                iou = inter / (area - inter + 1e-9)
                k = int(np.argmax(iou))
                if iou[k] > iou_thr:
                    j = int(cand[k])
        if j < 0:
            fb.append(B[i].copy()); fw.append(float(S[i])); fs.append(float(S[i])); fc.append(int(C[i]))
        else:
            w = fw[j] + float(S[i])
            fb[j] = (fb[j] * fw[j] + B[i] * float(S[i])) / w
            fw[j], fs[j] = w, fs[j] + float(S[i])
    boxes, scores = np.asarray(fb, dtype=np.float32), np.minimum(np.asarray(fs, dtype=np.float32) / n_views, 1.0)
    keep = np.argsort(-scores)[:max_det]
    return boxes[keep], scores[keep], np.asarray(fc, dtype=np.int64)[keep]


def decode(out, cfg, nc):
    """Return boxes (xyxy, input pixels), scores, classes, and whether NMS is still needed."""
    out = out[0]
    if out.ndim == 2 and out.shape[-1] == 6:          # end-to-end
        boxes, scores, classes = out[:, :4], out[:, 4], out[:, 5].astype(np.int64)
        m = scores >= cfg["conf_thres"]
        return boxes[m], scores[m], classes[m], False
    pred = out.T if out.shape[0] == 4 + nc else out     # -> (A, 4 + nc)
    cxcywh, cls_scores = pred[:, :4], pred[:, 4:4 + nc]
    # multi-label: one candidate per (anchor, class) above threshold, like Ultralytics val
    ai, ci = np.nonzero(cls_scores >= cfg["conf_thres"])
    scores = cls_scores[ai, ci]
    if len(scores) > cfg["pre_nms_topk"]:
        top = np.argpartition(-scores, cfg["pre_nms_topk"])[: cfg["pre_nms_topk"]]
        ai, ci, scores = ai[top], ci[top], scores[top]
    c = cxcywh[ai]
    boxes = np.stack([c[:, 0] - c[:, 2] / 2, c[:, 1] - c[:, 3] / 2,
                      c[:, 0] + c[:, 2] / 2, c[:, 1] + c[:, 3] / 2], axis=1)
    return boxes, scores, ci.astype(np.int64), True


def run_once(model, image, flip=False):
    cfg = model["cfg"]
    if flip:
        image = image[:, ::-1]
    feeds, gain, (padw, padh) = preprocess(image, cfg, model["input"])
    out = model["sess"].run(None, feeds)[0]
    boxes, scores, classes, needs_nms = decode(out, cfg, len(cfg["names"]))
    boxes = boxes.astype(np.float32).copy()
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - padw) / gain
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - padh) / gain
    h, w = image.shape[:2]
    if flip:
        boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
    return boxes, scores.astype(np.float32), classes, needs_nms


def predict(model, image):
    cfg = model["cfg"]
    image = to_rgb3(image)
    boxes, scores, classes, needs_nms = run_once(model, image)
    if cfg.get("tta_hflip") and cfg.get("tta_merge", "nms") == "wbf":
        views = []
        for b, s, c, nn in ((boxes, scores, classes, needs_nms), run_once(model, image, flip=True)):
            k = nms(b, s, c, cfg["iou_thres"], cfg["max_det"]) if nn else s.argsort()[::-1][: cfg["max_det"]]
            views.append((b[k], s[k], c[k]))
        boxes, scores, classes = wbf(views, float(cfg.get("wbf_iou", 0.55)), cfg["max_det"])
        needs_nms = False
    elif cfg.get("tta_hflip"):
        b2, s2, c2, _ = run_once(model, image, flip=True)
        boxes, scores, classes = np.concatenate([boxes, b2]), np.concatenate([scores, s2]), np.concatenate([classes, c2])
        needs_nms = True
    if needs_nms:
        keep = nms(boxes, scores, classes, cfg["iou_thres"], cfg["max_det"])
    else:
        keep = scores.argsort()[::-1][: cfg["max_det"]]
    names = cfg["names"]
    dets = []
    for i in keep:
        x1, y1, x2, y2 = (float(v) for v in boxes[i])
        c = int(classes[i])
        if x2 <= x1 or y2 <= y1 or not (0 <= c < len(names)):
            continue
        dets.append({"label": names[c], "box": [x1, y1, x2, y2], "score": float(scores[i])})
    return dets
