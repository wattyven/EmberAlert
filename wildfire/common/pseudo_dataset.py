"""Pseudo-labelled copy of the YOLO dataset: data_pl/yolo/{images,labels}/{train,val}.
Images are hard links (no extra space, but data_pl must be on the same drive as data_clean; Ultralytics resolves
junctions/symlinks, which would silently point it back at data_clean's labels). Labels are real copies, so data_clean
stays untouched. Validation labels are not changed.
  python wildfire/common/pseudo_dataset.py skeleton <data_clean/yolo> <data_pl/yolo>
  python wildfire/common/pseudo_dataset.py apply <data_pl/yolo> <pseudo_train.json>   # append vehicle boxes (class 2)"""
import json
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def skeleton(src, dst):
    src, dst = Path(src), Path(dst)
    for split in ("train", "val"):
        for kind, op in (("images", os.link), ("labels", shutil.copyfile)):
            a, b = src / kind / split, dst / kind / split
            b.mkdir(parents=True, exist_ok=True)
            names = [e.name for e in os.scandir(a) if e.is_file()]

            def one(n):
                t = b / n
                if not t.exists():
                    op(a / n, t)

            with ThreadPoolExecutor(8) as ex:
                list(ex.map(one, names, chunksize=512))
            print(f"{kind}/{split}: {len(names):,} files ({op.__name__})", flush=True)
    (dst / "dataset.yaml").write_text(
        f"path: {dst}\ntrain: images/train\nval: images/val\nnames:\n  0: Fire\n  1: Smoke\n  2: Ground vehicle\n")
    print("wrote", dst / "dataset.yaml")


def apply(dst, pseudo):
    dst = Path(dst)
    p = json.loads(Path(pseudo).read_text())  # {image file name: [[cx, cy, w, h], ...] normalized}
    n_img = n_box = 0
    for name, boxes in p.items():
        if not boxes:
            continue
        lab = dst / "labels" / "train" / (Path(name).stem + ".txt")
        old = lab.read_text() if lab.exists() else ""
        if old and not old.endswith("\n"):
            old += "\n"
        lab.write_text(old + "".join(f"2 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n" for cx, cy, w, h in boxes))
        n_img += 1
        n_box += len(boxes)
    for c in (dst / "labels").glob("*.cache"):
        c.unlink()  # force Ultralytics to rebuild its label cache
    print(f"pseudo-labels applied: {n_box:,} vehicle boxes in {n_img:,} train images")


if __name__ == "__main__":
    {"skeleton": skeleton, "apply": apply}[sys.argv[1]](*sys.argv[2:])
