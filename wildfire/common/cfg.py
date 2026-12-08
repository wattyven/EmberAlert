import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_cfg(path):
    path = Path(path).resolve()
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["_dir"] = path.parent
    return cfg


def rel(cfg, p):
    """Resolve p relative to the config file's folder (absolute paths and ~ pass through)."""
    p = Path(os.path.expanduser(str(p)))
    return p if p.is_absolute() else (cfg["_dir"] / p).resolve()


def apply_overrides(cfg, sets):
    """--set a.b=c style overrides; values parsed as YAML (numbers, bools, lists)."""
    for s in sets or []:
        key, val = s.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(val)
    return cfg


def require_cuda(device, n_needed=1):
    """Fail fast with a useful message instead of silently training on CPU (or crashing deep in torch)."""
    if str(device).lower() in ("cpu", "mps"):
        print(f"[device] training on {device} (slow; fine only for smoke tests)")
        return
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("[device] CUDA requested but torch.cuda.is_available() is False.\n"
                         "  Colab: Runtime > Change runtime type > GPU, then restart.\n"
                         "  Or run on CPU for a smoke test: --set train.device=cpu")
    n = torch.cuda.device_count()
    if n < n_needed:
        raise SystemExit(f"[device] config asks for {n_needed} GPU(s) but only {n} visible")
    for i in range(n):
        p = torch.cuda.get_device_properties(i)
        print(f"[device] cuda:{i} {p.name} {p.total_memory / 2**30:.1f} GiB, torch {torch.__version__}, "
              f"CUDA {torch.version.cuda}")
