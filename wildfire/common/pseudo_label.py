"""Pseudo-label vehicles (COCO car, motorcycle, bus, truck -> Ground vehicle) in images whose labels have none.
Cascade: YOLO26s (conf >= FLAG_CONF) flags candidates on every image; YOLO26x (conf >= KEEP_CONF) labels the flagged
ones. Images are read and letterboxed to IMGSZ in DataLoader workers. Needs a CUDA GPU (fp16).
  train: python wildfire/common/pseudo_label.py train <data_clean/yolo> <yolo26s.pt> <yolo26x.pt> <out.json>
         candidates = train images without a vehicle label, from sources that do not label vehicles exhaustively
         out = {file name: [[cx, cy, w, h] normalized, ...]} (only images that got boxes) + stats on stdout
         env PL_PART="k/n" labels only the k-th of n chunks -> <out>.part<k>of<n>.json (one process per chunk keeps
         RAM bounded); then: python wildfire/common/pseudo_label.py merge <out.json> <n>
  val:   python wildfire/common/pseudo_label.py val <val.json> <images dir> <yolo26s.pt> <yolo26x.pt> <out.json>
         candidates = val images with fire/smoke labels and no vehicle label; out = val.json + pseudo boxes
         (marked "pseudo": 1), the "completed" validation view
The run aborts if available RAM drops below PL_MIN_FREE_GB (default 8)."""
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

IMGSZ, FLAG_CONF, KEEP_CONF, BATCH = 640, 0.10, 0.50, 64
VEH = [2, 3, 5, 7]  # COCO car, motorcycle, bus, truck
# sources whose vehicle labels are exhaustive (vehicle datasets): an image there without a vehicle label has none
PURE_VEH = {"mapillary_v2", "self_driving", "ai_its", "coco", "street_view", "p2_dhaka", "military_vehicle", "flir"}


def letterbox(im, size=IMGSZ):
    h, w = im.shape[:2]
    r = min(size / h, size / w)
    nh, nw = round(h * r), round(w * r)
    im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
    top, left = (size - nh) // 2, (size - nw) // 2
    out = np.full((size, size, 3), 114, np.uint8)
    out[top:top + nh, left:left + nw] = im
    return out, (r, left, top, w, h)


class Images(Dataset):
    """Decode + letterbox in the worker (the main process only moves tensors to the GPU)."""

    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        # numpy, not torch: on Windows a torch tensor returned by a worker goes through shared memory that the
        # worker never frees (each worker grew by every image it produced, ~38 MB/s); numpy is pickled and copied
        im = cv2.imread(str(self.paths[i]))
        if im is None:
            return np.zeros((3, IMGSZ, IMGSZ), np.uint8), None, str(self.paths[i])
        lb, meta = letterbox(im)
        return np.ascontiguousarray(lb[:, :, ::-1].transpose(2, 0, 1)), meta, str(self.paths[i])


def collate(b):  # module-level: Windows DataLoader workers are spawned, so the collate_fn must pickle
    return np.stack([x[0] for x in b]), [x[1] for x in b], [x[2] for x in b]


def avail_ram_gb():  # Windows GlobalMemoryStatusEx (no psutil dependency); MemAvailable elsewhere
    if os.name != "nt":
        try:
            with open("/proc/meminfo") as f:
                return next(int(l.split()[1]) for l in f if l.startswith("MemAvailable")) / 2**20
        except (OSError, StopIteration):
            return float("inf")
    import ctypes

    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MS()
    m.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys / 2**30


def run(paths, s_w, x_w):
    from ultralytics import YOLO
    from ultralytics.utils.nms import non_max_suppression as nms
    sm = YOLO(s_w).model.cuda().half().eval()
    xm = YOLO(x_w).model.cuda().half().eval()
    out, n, flagged, t0 = {}, 0, 0, time.time()
    # memory: RAM grew ~40 MB/s with 8 workers + pinned memory (Windows shared-memory tensors); fewer workers, no
    # pinning, and callers run ~47k images per process so whatever still leaks is freed when the process exits
    dl = DataLoader(Images(paths), batch_size=BATCH, num_workers=6, collate_fn=collate, prefetch_factor=2,
                    pin_memory=False)
    min_free = float(os.environ.get("PL_MIN_FREE_GB", 8))
    with torch.inference_mode():
        for bi, (imgs, metas, names) in enumerate(dl):
            if bi % 20 == 0 and avail_ram_gb() < min_free:
                raise SystemExit(f"ABORT: free RAM {avail_ram_gb():.1f} GB < {min_free} GB")
            n += len(names)
            x = torch.from_numpy(imgs).cuda().half().div_(255)
            ys = nms(sm(x)[0].float(), conf_thres=FLAG_CONF, iou_thres=0.7, classes=VEH, max_det=300)
            flag = [i for i, d in enumerate(ys) if len(d) and metas[i] is not None]
            flagged += len(flag)
            if flag:
                yx = nms(xm(x[flag])[0].float(), conf_thres=KEEP_CONF, iou_thres=0.7, classes=VEH, max_det=300)
                for i, d in zip(flag, yx):
                    if not len(d):
                        continue
                    r, left, top, w, h = metas[i]
                    b = d[:, :4].cpu().numpy()
                    b[:, [0, 2]] = ((b[:, [0, 2]] - left) / r).clip(0, w) / w
                    b[:, [1, 3]] = ((b[:, [1, 3]] - top) / r).clip(0, h) / h
                    out[Path(names[i]).name] = [[(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]
                                                for x1, y1, x2, y2 in b.tolist() if x2 > x1 and y2 > y1]
            if n % (BATCH * 200) < BATCH:
                el = time.time() - t0
                print(f"  {n:,}/{len(paths):,}  {n / el:.0f} img/s  flagged {flagged:,}  labelled {len(out):,}  "
                      f"eta {(len(paths) - n) / max(1e-9, n / el) / 60:.0f} min", flush=True)
    print(f"{n:,} images in {(time.time() - t0) / 60:.1f} min; flagged by s: {flagged:,}; labelled by x: {len(out):,} "
          f"({sum(map(len, out.values())):,} boxes)")
    return out


def main():
    mode = sys.argv[1]
    if mode == "train":  # env PL_PART="k/n": only the k-th of n contiguous chunks -> <out>.part<k>of<n>.json
        root, s_w, x_w, out_p = sys.argv[2:6]
        root = Path(root)
        cand = Path(out_p + ".candidates.txt")
        if cand.exists():
            paths = [Path(p) for p in cand.read_text().splitlines()]
        else:
            stems = []
            for e in os.scandir(root / "labels" / "train"):
                if not e.name.endswith(".txt") or e.name.split("__", 1)[0] in PURE_VEH:
                    continue
                if any(l.split()[0] == "2" for l in open(e.path) if l.strip()):
                    continue
                stems.append(e.name[:-4])
            imgs = {p.stem: p for p in (root / "images" / "train").iterdir()}
            paths = sorted(imgs[s] for s in stems if s in imgs)
            del imgs
            cand.write_text("\n".join(map(str, paths)))
        if os.environ.get("PL_LIMIT"):  # smoke test: a spread-out subset
            paths = paths[:: max(1, len(paths) // int(os.environ["PL_LIMIT"]))][: int(os.environ["PL_LIMIT"])]
        part = os.environ.get("PL_PART")
        if part:
            k, nparts = map(int, part.split("/"))
            m = -(-len(paths) // nparts)
            paths, out_p = paths[k * m:(k + 1) * m], f"{out_p}.part{k}of{nparts}.json"
        print(f"{len(paths):,} candidate train images (no vehicle label, not a vehicle-only source)"
              f"{f', part {part}' if part else ''}")
        out = run(paths, s_w, x_w)
        Path(out_p).write_text(json.dumps(out))
        by = Counter(n.split("__", 1)[0] for n in out)
        print("labelled images per source:", dict(by.most_common()))
    elif mode == "merge":  # merge <out>.part*of<n>.json -> <out>
        out_p, nparts = sys.argv[2], int(sys.argv[3])
        out = {}
        for k in range(nparts):
            out.update(json.loads(Path(f"{out_p}.part{k}of{nparts}.json").read_text()))
        Path(out_p).write_text(json.dumps(out))
        print(f"merged {nparts} parts: {len(out):,} labelled train images, {sum(map(len, out.values())):,} boxes")
    elif mode == "val":
        coco_p, img_dir, s_w, x_w, out_p = sys.argv[2:7]
        d = json.loads(Path(coco_p).read_text())
        cat = {c["name"]: c["id"] for c in d["categories"]}
        cls = {}
        for a in d["annotations"]:
            cls.setdefault(a["image_id"], set()).add(a["category_id"])
        gap = [im for im in d["images"] if (c := cls.get(im["id"], set())) and cat["Ground vehicle"] not in c
               and (cat["Fire"] in c or cat["Smoke"] in c)]
        print(f"{len(gap):,} val images with fire/smoke labels and no vehicle label")
        out = run([Path(img_dir) / im["file_name"] for im in gap], s_w, x_w)
        by_name = {im["file_name"]: im for im in gap}
        aid = max(a["id"] for a in d["annotations"]) + 1
        for name, boxes in out.items():
            im = by_name[name]
            for cx, cy, w, h in boxes:
                bw, bh = w * im["width"], h * im["height"]
                d["annotations"].append({"id": aid, "image_id": im["id"], "category_id": cat["Ground vehicle"],
                                         "bbox": [(cx - w / 2) * im["width"], (cy - h / 2) * im["height"], bw, bh],
                                         "area": bw * bh, "iscrowd": 0, "pseudo": 1})
                aid += 1
        Path(out_p).write_text(json.dumps(d))
        print(f"wrote {out_p}: +{sum(map(len, out.values())):,} pseudo vehicle boxes in {len(out):,} val images")


if __name__ == "__main__":
    main()
