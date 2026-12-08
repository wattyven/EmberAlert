"""Equal-weight average ("model soup") of N Ultralytics checkpoints fine-tuned from the same start.
usage: python wildfire/yolo/average_weights.py <out best.pt> <a.pt> <b.pt> [<c.pt> ...]   (structure and metadata from the last one)"""
import sys
from pathlib import Path

import torch

out_p, ins = sys.argv[1], sys.argv[2:]
cks = [torch.load(p, map_location="cpu", weights_only=False) for p in ins]
sds = [c["model"].state_dict() for c in cks]
assert all(sd.keys() == sds[-1].keys() for sd in sds)
base = cks[-1]
avg = {}
for k, v in sds[-1].items():
    avg[k] = (sum(sd[k].float() for sd in sds) / len(sds)).to(v.dtype) if v.dtype.is_floating_point else v
base["model"].load_state_dict(avg)
base.update(ema=None, optimizer=None, train_metrics={}, best_fitness=None)
Path(out_p).parent.mkdir(parents=True, exist_ok=True)
torch.save(base, out_p)
print(f"soup of {len(ins)}: {', '.join(ins)} -> {out_p}")
