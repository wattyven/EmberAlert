"""Precision conversion and submission packaging shared by both pipelines.

Needs `onnx` and `onnxruntime` at export time (your training machine), not at scoring time.

precision modes (config: export.precision):
    fp32       exported graph as-is
    fp16       weights *stored* as FP16, with a Cast to FP32 in front of each. ONNX Runtime
               constant-folds the Casts at load, so inference runs in FP32 at full CPU speed
               and accuracy loss is negligible. Halves the file. (Counts as 0% INT8.)
    int8       static QDQ quantization (weights + activations) with calibration images. Nodes
               matching int8.exclude_node_patterns (detection head, decoder, ...) skip it; with
               int8.weight_only_remaining (default) their weights are then stored as INT8 too,
               activations kept float. Result: every weight op INT8, as the organizers count it.
    int8_fp16  int8, then any float initializers left (biases, norms) stored as FP16. Slightly smaller.
    int8w      weight-only per-channel INT8 (DequantizeLinear), compute float. No calibration.
    int4w      weight-only packed 4-bit with fp16 group scales (+ INT8 for small/sensitive tensors),
               decoded by constant ops that ONNX Runtime folds at load. For models too big for INT8.
"""
import json
import os
import random
import re
import shutil
from pathlib import Path

import numpy as np

SIZE_LIMIT = 6_291_456  # bytes, strict "<"
WEIGHT_OPS = {"Conv", "ConvTranspose", "Gemm", "MatMul"}


# --------------------------------------------------------------------------- FP16 storage
def store_weights_fp16(model, min_elems=16, skip_qdq_params=True):
    """Store float32 initializers as float16 + Cast(to=FLOAT). Returns number converted."""
    from onnx import TensorProto, helper, numpy_helper

    g = model.graph
    consumers = {}
    for n in g.node:
        for i in n.input:
            consumers.setdefault(i, []).append(n.op_type)
    graph_inputs = {i.name for i in g.input}

    casts, converted = [], 0
    for init in list(g.initializer):
        if init.data_type != TensorProto.FLOAT:
            continue
        if skip_qdq_params and any(op in ("QuantizeLinear", "DequantizeLinear") for op in consumers.get(init.name, [])):
            continue  # keep Q/DQ scales as real initializers so ORT can fuse them
        arr = numpy_helper.to_array(init)
        if arr.size < min_elems or not np.isfinite(arr).all() or np.abs(arr).max() > 65000:
            continue
        name = init.name
        g.initializer.remove(init)
        g.initializer.append(numpy_helper.from_array(arr.astype(np.float16), name + "__fp16"))
        casts.append(helper.make_node("Cast", [name + "__fp16"], [name], to=TensorProto.FLOAT,
                                      name=name + "__cast"))
        if name in graph_inputs:  # very old IR versions list initializers as inputs
            for gi in list(g.input):
                if gi.name == name:
                    g.input.remove(gi)
        converted += 1
    for i, node in enumerate(casts):  # prepend: keeps the graph topologically sorted
        g.node.insert(i, node)
    return converted


# --------------------------------------------------------------------------- INT8
class _Reader:
    """onnxruntime CalibrationDataReader built from a generator of feed dicts."""

    def __init__(self, feeds):
        self._it = iter(feeds)

    def get_next(self):
        return next(self._it, None)

    def rewind(self):  # required by newer ORT, unused by MinMax
        pass


def calibration_feeds(image_paths, preprocess_fn, input_names):
    import cv2
    for p in image_paths:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            continue
        feeds = preprocess_fn(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        yield {k: v for k, v in feeds.items() if k in input_names}


def quantize_int8(fp32_path, out_path, image_paths, preprocess_fn, qcfg):
    import onnx
    from onnxruntime.quantization import (CalibrationMethod, QuantFormat, QuantType, quantize_static)

    pre_path = str(out_path) + ".pre.onnx"
    try:
        from onnxruntime.quantization.shape_inference import quant_pre_process
        quant_pre_process(str(fp32_path), pre_path, skip_symbolic_shape=True)
    except Exception as e:  # pre-processing is optional
        print(f"[int8] quant_pre_process skipped: {e}")
        shutil.copy(fp32_path, pre_path)

    model = onnx.load(pre_path)
    pats = [re.compile(p) for p in qcfg.get("exclude_node_patterns") or []]
    exclude = [n.name for n in model.graph.node if any(p.search(n.name) for p in pats)]
    input_names = {i.name for i in model.graph.input}
    print(f"[int8] excluding {len(exclude)} nodes; calibrating on {len(image_paths)} images")

    quantize_static(
        pre_path, str(out_path),
        calibration_data_reader=_Reader(calibration_feeds(image_paths, preprocess_fn, input_names)),
        quant_format=QuantFormat.QDQ,
        op_types_to_quantize=qcfg.get("op_types") or ["Conv"],
        per_channel=bool(qcfg.get("per_channel", True)),
        activation_type=QuantType[qcfg.get("activation_type", "QUInt8")],
        weight_type=QuantType[qcfg.get("weight_type", "QInt8")],
        nodes_to_exclude=exclude,
        calibrate_method=CalibrationMethod[qcfg.get("calib_method", "MinMax")],
        extra_options=qcfg.get("extra_options") or {},
    )
    os.remove(pre_path)


# --------------------------------------------------------------------------- weight-only INT8
def weight_axis(op_type, w_ndim, trans_b=0):
    """Output-channel axis of a weight tensor, for per-channel scales."""
    if op_type == "Conv":
        return 0                      # [O, I/g, kh, kw]
    if op_type == "ConvTranspose":
        return 1                      # [I, O/g, kh, kw]
    if op_type == "Gemm":
        return 0 if trans_b else 1    # B is [N, K] if transB else [K, N]
    return w_ndim - 1                 # MatMul: [..., K, N] -> per output column


def quantize_symmetric_int8(arr, axis):
    """Per-channel symmetric INT8 (zero point 0). Returns (q int8, scale float32 per channel)."""
    if arr.ndim == 0:
        axis = None
    if axis is None:
        scale = np.array(max(float(np.abs(arr).max()), 1e-12) / 127.0, dtype=np.float32)
        return np.clip(np.round(arr / scale), -127, 127).astype(np.int8), scale
    red = tuple(i for i in range(arr.ndim) if i != axis)
    scale = (np.maximum(np.abs(arr).max(axis=red), 1e-12) / 127.0).astype(np.float32)
    shape = [1] * arr.ndim
    shape[axis] = -1
    q = np.clip(np.round(arr / scale.reshape(shape)), -127, 127).astype(np.int8)
    return q, scale


def quantize_remaining_weights(model, per_channel=True):
    """Store every float weight of Conv/ConvTranspose/Gemm/MatMul as INT8 + DequantizeLinear.

    Used after static quantization for the layers it excluded (detection head, decoder, ...):
    their weights become INT8 (so the model counts as INT8) while their activations stay float,
    which keeps them almost lossless. Returns the number of weight tensors converted."""
    from onnx import TensorProto, helper, numpy_helper

    g = model.graph
    opset = max((o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), default=13)
    inits = {i.name: i for i in g.initializer}
    done, dq_nodes = {}, []
    for n in g.node:
        if n.op_type not in WEIGHT_OPS or len(n.input) < 2:
            continue
        w = n.input[1]
        if w not in inits or inits[w].data_type != TensorProto.FLOAT:
            continue  # already quantized, computed at run time, or not float
        arr = numpy_helper.to_array(inits[w])
        trans_b = next((a.i for a in n.attribute if a.name == "transB"), 0)
        axis = weight_axis(n.op_type, arr.ndim, trans_b) if (per_channel and opset >= 13 and arr.ndim >= 1) else None
        key = (w, axis)
        if key not in done:
            q, scale = quantize_symmetric_int8(arr, axis)
            tag = f"{w}__w8" + ("" if axis is None else f"a{axis}")
            zp = np.zeros(scale.shape, dtype=np.int8)
            g.initializer.extend([numpy_helper.from_array(q, tag), numpy_helper.from_array(scale, tag + "_scale"),
                                  numpy_helper.from_array(zp, tag + "_zp")])
            attrs = {} if axis is None else {"axis": axis}
            dq_nodes.append(helper.make_node("DequantizeLinear", [tag, tag + "_scale", tag + "_zp"],
                                             [tag + "_dq"], name=tag + "_DequantizeLinear", **attrs))
            done[key] = tag + "_dq"
        n.input[1] = done[key]
    for i, node in enumerate(dq_nodes):  # inputs are initializers, so prepending keeps topological order
        g.node.insert(i, node)
    # drop float weights nothing uses any more
    used = {i for node in g.node for i in node.input} | {o.name for o in g.output}
    for init in list(g.initializer):
        if init.name not in used:
            g.initializer.remove(init)
    return len(done)


# --------------------------------------------------------------------------- weight-only 4-bit (packed)
def quant_int4_groups(w, group=64, mse=True):
    """Symmetric signed 4-bit, one fp16 scale per `group` consecutive weights of each output channel
    (axis 0, weights flattened as I*kh*kw). mse: per-group clip search for the lowest squared error.
    Returns u (uint8 in 0..15, shape (O, Gn, g); value = (u - 8) * scale), scale fp16 (O, Gn, 1), L."""
    o = w.shape[0]
    flat = w.reshape(o, -1).astype(np.float32)
    L = flat.shape[1]
    g = min(group, L) if group > 0 else L
    x = np.pad(flat, ((0, 0), (0, (-L) % g))).reshape(o, -1, g)
    amax = np.abs(x).max(axis=2, keepdims=True)
    best_q = best_s = best_e = None
    for clip in ((1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7) if mse else (1.0,)):
        s = np.maximum(amax * clip / 7.0, 1e-6).astype(np.float16).astype(np.float32)
        q = np.clip(np.round(x / s), -8, 7)
        e = ((q * s - x) ** 2).sum(axis=2, keepdims=True)
        if best_q is None:
            best_q, best_s, best_e = q, s, e
        else:
            m = e < best_e
            best_q, best_s, best_e = np.where(m, q, best_q), np.where(m, s, best_s), np.minimum(e, best_e)
    return (best_q + 8).astype(np.uint8), best_s.astype(np.float16), L


def dequant_int4(u, scale, L, shape):
    return ((u.astype(np.float32) - 8) * scale.astype(np.float32)).reshape(u.shape[0], -1)[:, :L].reshape(shape)


def _int4_decode(tag, u, scale, L, wshape):
    """Initializers + nodes rebuilding float weight `tag` from packed nibbles, with plain opset-13 ops
    (BitShift/Sub/Concat/Cast/Mul/Reshape/Slice). All inputs are constants, so ONNX Runtime folds the
    whole chain once at session load: inference then runs exactly like the float model."""
    from onnx import helper, numpy_helper

    o, gn, g = u.shape
    flat = u.reshape(-1)
    assert flat.size % 2 == 0
    packed = (flat[0::2] | (flat[1::2] << 4)).astype(np.uint8)
    t = lambda s: f"{tag}__{s}"  # noqa: E731
    I = [numpy_helper.from_array(packed, t("p4")), numpy_helper.from_array(scale, t("s4")),
         numpy_helper.from_array(np.array([o, gn, g], np.int64), t("shp3")),
         numpy_helper.from_array(np.array([o, gn * g], np.int64), t("shp2")),
         numpy_helper.from_array(np.array(wshape, np.int64), t("shpw"))]
    N = [helper.make_node("BitShift", [t("p4"), "int4__c4"], [t("hi")], direction="RIGHT"),
         helper.make_node("BitShift", [t("hi"), "int4__c4"], [t("hi_s")], direction="LEFT"),
         helper.make_node("Sub", [t("p4"), t("hi_s")], [t("lo")]),
         helper.make_node("Reshape", [t("lo"), "int4__col"], [t("lo2")]),
         helper.make_node("Reshape", [t("hi"), "int4__col"], [t("hi2")]),
         helper.make_node("Concat", [t("lo2"), t("hi2")], [t("u2")], axis=1),
         helper.make_node("Reshape", [t("u2"), t("shp3")], [t("u3")]),
         helper.make_node("Cast", [t("u3")], [t("uf")], to=1),
         helper.make_node("Sub", [t("uf"), "int4__c8"], [t("qf")]),
         helper.make_node("Cast", [t("s4")], [t("sf")], to=1),
         helper.make_node("Mul", [t("qf"), t("sf")], [t("wg")]),
         helper.make_node("Reshape", [t("wg"), t("shp2")], [t("w2")])]
    last = t("w2")
    if gn * g != L:
        I += [numpy_helper.from_array(np.array([0], np.int64), t("st")),
              numpy_helper.from_array(np.array([L], np.int64), t("en")),
              numpy_helper.from_array(np.array([1], np.int64), t("ax"))]
        N.append(helper.make_node("Slice", [last, t("st"), t("en"), t("ax")], [t("w2s")]))
        last = t("w2s")
    N.append(helper.make_node("Reshape", [last, t("shpw")], [t("w")]))
    return I, N, t("w")


def quantize_weights_int4(model, group=64, mse=True, keep8=(), target_bytes=None, min_len=None):
    """Weight-only mixed 4/8-bit for models whose INT8 file would exceed the size limit.

    Every Conv/Gemm weight with >= max(group, min_len) weights per output channel is stored as packed
    4-bit + fp16 group scales; smaller ones (stem, depthwise) and names matching `keep8` regexes get
    per-channel INT8 (DequantizeLinear). With target_bytes, the tensors with the largest relative
    4-bit error are upgraded to INT8 while the estimated file stays below target_bytes.
    Returns a report dict."""
    from onnx import TensorProto, helper, numpy_helper

    g = model.graph
    inits = {i.name: i for i in g.initializer}
    min_len = max(group, min_len or 0)
    cands = {}
    for n in g.node:
        if n.op_type not in ("Conv", "Gemm") or len(n.input) < 2:
            continue
        w = n.input[1]
        if w not in inits or inits[w].data_type != TensorProto.FLOAT or w in cands:
            continue
        if n.op_type == "Gemm" and not next((a.i for a in n.attribute if a.name == "transB"), 0):
            continue  # axis 0 must be the output axis
        arr = numpy_helper.to_array(inits[w])
        if arr.ndim < 2 or arr[0].size < min_len or any(re.search(p, w) for p in keep8):
            continue
        u, s, L = quant_int4_groups(arr, group, mse)
        err = float(((dequant_int4(u, s, L, arr.shape) - arr) ** 2).sum() / max((arr ** 2).sum(), 1e-12))
        cands[w] = dict(u=u, s=s, L=L, shape=arr.shape, err=err,
                        b4=u.size // 2 + s.size * 2, b8=arr.size + arr.shape[0] * 5)
    upgraded = []
    if target_bytes:
        wset = {n.input[1] for n in g.node if n.op_type in WEIGHT_OPS and len(n.input) > 1}
        fixed = 200_000 + sum(i.ByteSize() // (4 if i.name in wset else 2)  # future INT8 weights / fp16 rest
                              for i in g.initializer if i.name not in cands)  # + graph and scale slack
        est = fixed + sum(c["b4"] for c in cands.values())
        for w in sorted(cands, key=lambda k: -cands[k]["err"]):
            extra = cands[w]["b8"] - cands[w]["b4"]
            if est + extra <= target_bytes:
                est += extra
                upgraded.append(w)
        for w in upgraded:
            cands.pop(w)
    new_inits = [numpy_helper.from_array(np.array(4, np.uint8), "int4__c4"),
                 numpy_helper.from_array(np.array(8.0, np.float32), "int4__c8"),
                 numpy_helper.from_array(np.array([-1, 1], np.int64), "int4__col")] if cands else []
    new_nodes, out_of = [], {}
    for w, c in cands.items():
        I, N, out = _int4_decode(w, c["u"], c["s"], c["L"], c["shape"])
        new_inits += I; new_nodes += N; out_of[w] = out
    for n in g.node:
        if len(n.input) > 1 and n.input[1] in out_of:
            n.input[1] = out_of[n.input[1]]
    for w in out_of:
        g.initializer.remove(inits[w])
    g.initializer.extend(new_inits)
    for i, node in enumerate(new_nodes):  # inputs are initializers: prepending keeps topological order
        g.node.insert(i, node)
    n8 = quantize_remaining_weights(model, per_channel=True)  # everything else -> per-channel INT8
    p4 = sum(int(np.prod(c["shape"])) for c in cands.values())
    return dict(int4_tensors=len(cands), int4_weights=p4, int8_tensors=n8, upgraded=len(upgraded),
                mean_rel_err=float(np.mean([c["err"] for c in cands.values()])) if cands else 0.0)


# --------------------------------------------------------------------------- reports
def int8_share(model):
    """Share of Conv/ConvTranspose/Gemm/MatMul weight elements stored as INT8 (approximates the organizer check)."""
    from onnx import TensorProto, numpy_helper

    inits = {i.name: i for i in model.graph.initializer}
    producer = {o: n for n in model.graph.node for o in n.output}
    int8_types = {TensorProto.INT8, TensorProto.UINT8}

    def resolve(name):
        """Follow DequantizeLinear / Cast back to an initializer; return (is_int8, n_elems)."""
        seen = 0
        while name not in inits and name in producer and seen < 4:
            n = producer[name]
            if n.op_type not in ("DequantizeLinear", "Cast", "Identity"):
                return None
            name, seen = n.input[0], seen + 1
        if name not in inits:
            return None
        init = inits[name]
        return init.data_type in int8_types, int(np.prod(init.dims)) if init.dims else 1

    total = q = 0
    float_ops = []
    for n in model.graph.node:
        if n.op_type in ("QLinearConv", "ConvInteger", "QLinearMatMul", "MatMulInteger"):
            w = n.input[3] if n.op_type in ("QLinearConv", "QLinearMatMul") else n.input[1]
            r = resolve(w)
            if r:
                total += r[1]; q += r[1]
        elif n.op_type in WEIGHT_OPS and len(n.input) > 1:
            r = resolve(n.input[1])
            if r:
                total += r[1]
                if r[0]:
                    q += r[1]
                else:
                    float_ops.append(n.name or n.op_type)
    int8_share.float_ops = float_ops  # exposed for the report below
    return q / total if total else 0.0


def dir_size(path):
    return sum(f.stat().st_size for f in Path(path).iterdir() if f.is_file())


# --------------------------------------------------------------------------- pipeline step
def convert_precision(fp32_path, out_path, precision, image_paths=None, preprocess_fn=None, qcfg=None):
    import onnx

    fp32_path, out_path = Path(fp32_path), Path(out_path)
    if precision == "fp32":
        shutil.copy(fp32_path, out_path)
    elif precision == "fp16":
        m = onnx.load(str(fp32_path))
        n = store_weights_fp16(m)
        onnx.save(m, str(out_path))
        print(f"[fp16] {n} initializers stored as FP16")
    elif precision == "int8w":
        # weight-only INT8 everywhere: every Conv/Gemm/MatMul weight stored as per-channel INT8 +
        # DequantizeLinear, activations and compute stay float. ~INT8 file size, ~fp32 accuracy, no
        # calibration; counts as an INT8 model under the organizer rule (stored weights are INT8).
        m = onnx.load(str(fp32_path))
        n = quantize_remaining_weights(m, per_channel=bool((qcfg or {}).get("per_channel", True)))
        onnx.save(m, str(out_path))
        print(f"[int8w] {n} weight tensors stored as INT8 (weight-only, activations stay float)")
    elif precision == "int4w":
        # weight-only packed 4-bit (+ INT8 for small / sensitive tensors), compute float: lets a model
        # with ~2x the parameters of an INT8-sized one fit the limit (e.g. YOLO26s, 10M params -> ~5.5 MB)
        c = dict((qcfg or {}).get("int4") or {})
        m = onnx.load(str(fp32_path))
        # value_info = optional shape annotations; ORT infers shapes itself. With dynamic H/W (export.rect) they
        # are symbolic expressions worth ~0.5 MB, more than the size estimate's 200 KB graph slack.
        del m.graph.value_info[:]
        rep = quantize_weights_int4(m, group=int(c.get("group", 64)), mse=bool(c.get("mse", True)),
                                    keep8=tuple(c.get("keep8_patterns") or ()), target_bytes=c.get("target_bytes"))
        if c.get("fp16_rest", True):
            store_weights_fp16(m)  # biases etc.
        onnx.save(m, str(out_path))
        print(f"[int4w] {rep}")
    elif precision in ("int8", "int8_fp16"):
        assert image_paths and preprocess_fn, "int8 needs calibration images + preprocess_fn"
        qcfg = qcfg or {}
        quantize_int8(fp32_path, out_path, image_paths, preprocess_fn, qcfg)
        if qcfg.get("weight_only_remaining", True):
            m = onnx.load(str(out_path))
            n = quantize_remaining_weights(m, per_channel=bool(qcfg.get("per_channel", True)))
            onnx.save(m, str(out_path))
            print(f"[int8] {n} remaining float weight tensors stored as INT8 (weight-only, activations stay float)")
        if precision == "int8_fp16":
            m = onnx.load(str(out_path))
            n = store_weights_fp16(m)
            onnx.save(m, str(out_path))
            print(f"[int8_fp16] {n} leftover float initializers stored as FP16")
    else:
        raise ValueError(f"unknown precision {precision}")

    m = onnx.load(str(out_path))
    onnx.checker.check_model(m)
    share = int8_share(m)
    left = getattr(int8_share, "float_ops", [])
    print(f"[model] {out_path.name}: {out_path.stat().st_size / 1e6:.3f} MB, INT8 weight share ~{share:.1%}")
    if precision.startswith("int8"):
        if left:
            print(f"[model] NOT fully INT8 under the organizer rule: {len(left)} weight op(s) still float, e.g. {left[:5]}")
        else:
            print("[model] every Conv/ConvTranspose/Gemm/MatMul weight is INT8: counts as an INT8 model")
    return share


def sample_images(images_dir, n, seed=0, exclude_substr="__gray"):
    """n calibration images spread evenly over sources (round-robin), so INT8 ranges are not set by
    the two sources that make up half of the train split."""
    from common.sources import source_of
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    by_src = {}
    for p in sorted(Path(images_dir).iterdir()):
        if p.suffix.lower() in exts and exclude_substr not in p.name:
            by_src.setdefault(source_of(p.name), []).append(p)
    rng = random.Random(seed)
    for v in by_src.values():
        rng.shuffle(v)
    out, k = [], 0
    while len(out) < n and any(k < len(v) for v in by_src.values()):
        out += [v[k] for v in by_src.values() if k < len(v)]
        k += 1
    rng.shuffle(out)
    return out[:n]


def make_zip(sub_dir):
    """<sub_dir>.zip holding the folder CONTENTS (not the folder), as the upload page requires."""
    import zipfile
    sub_dir = Path(sub_dir)
    z = sub_dir.with_suffix(".zip")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(sub_dir.iterdir()):
            if f.is_file():
                zf.write(f, f.name)
    print(f"[zip] {z} ({z.stat().st_size:,} bytes)")
    return z


def assemble_submission(out_dir, model_path, predict_py, infer_cfg, model_name="model.onnx"):
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    shutil.copy(model_path, out_dir / model_name)
    shutil.copy(predict_py, out_dir / "predict.py")
    (out_dir / "infer.json").write_text(json.dumps(infer_cfg, indent=2))
    size = dir_size(out_dir)
    ok = size < SIZE_LIMIT
    print(f"[submission] {out_dir}: {size:,} bytes ({size / 1048576:.3f} MiB) -> "
          f"{'OK' if ok else 'TOO BIG'} (limit < {SIZE_LIMIT:,})")
    if not ok:
        raise SystemExit("Submission exceeds the size limit.")
    return out_dir
