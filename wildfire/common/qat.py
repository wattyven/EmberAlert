"""Quantization-aware training for the packed 4-bit export (export precision int4w).

Plain rounding of a trained detector to 4-bit weights destroys it (yolo26n: 0.347 -> 0.108 mAP50:95
on val, all layers at group 64), so the network is fine-tuned while every eligible Conv weight is
passed through the SAME quantizer the export applies (onnx_tools.quant_int4_groups with mse=false):
symmetric 4-bit, one scale = max|w|/7 per group of `group` consecutive weights of an output channel,
straight-through gradient. Groups never cross output channels, so folding BatchNorm into the conv at
export (a per-channel scale) keeps the weights on the trained grid: the export re-quantizes the
fused weights to exactly the values the network was trained with.

Converted layers become QConv2d (an nn.Conv2d subclass), which pickles normally inside Ultralytics
checkpoints; scripts that load such a checkpoint must be able to `import common.qat`.
"""
import torch
from torch import nn


def fake_quant_w(w, bits=4, group=64):
    o = w.shape[0]
    flat = w.reshape(o, -1)
    L = flat.shape[1]
    g = min(group, L) if group > 0 else L
    x = nn.functional.pad(flat, (0, (-L) % g)).reshape(o, -1, g)
    qmax = 2 ** (bits - 1) - 1
    s = x.detach().abs().amax(dim=2, keepdim=True).clamp_min(1e-6) / qmax
    q = torch.clamp(torch.round(x / s), -qmax - 1, qmax) * s
    return (x + (q - x).detach()).reshape(o, -1)[:, :L].reshape(w.shape)


class QConv2d(nn.Conv2d):
    qbits = 4
    qgroup = 64

    def forward(self, x):
        return self._conv_forward(x, fake_quant_w(self.weight, self.qbits, self.qgroup), self.bias)


def enable_qat(model, bits=4, group=64, min_len=None, keep8=()):
    """Convert every Conv2d with >= max(group, min_len) weights per output channel (the tensors
    int4w packs as 4-bit; smaller ones are stored INT8, which costs ~nothing). Modules whose name
    matches a `keep8` regex (e.g. '^model\.23\.' = the detection head) stay full precision here and
    are stored INT8 by the export (same regexes as export.int4.keep8_patterns: ONNX weight names are
    the module names + '.weight'). Returns count."""
    import re
    min_len = max(group, min_len or 0)
    n = 0
    for name, m in model.named_modules():
        if any(re.search(p, name) for p in keep8 or ()):
            continue
        if type(m) is nn.Conv2d and m.weight[0].numel() >= min_len:
            m.__class__ = QConv2d
            m.qbits, m.qgroup = int(bits), int(group)
            n += 1
    return n
