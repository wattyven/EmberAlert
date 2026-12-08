"""Build one cleaned dataset that both pipelines train on. Parallel; sized for ~1M images.

    python common/prepare_data.py [--config common/data_config.yaml] [--set split.val_per_source=250]
    python common/prepare_data.py --dry-run      # list, probe, group and split; print the report; write nothing

Outputs under output_root:
    yolo/images/{train,val}/<source>__<name>.<ext>   (hard links where possible, written files otherwise)
    yolo/labels/{train,val}/<source>__<name>.txt     (only kept classes, remapped)
    yolo/dataset.yaml                                (Ultralytics data file)
    coco/{train,val}.json                            (COCO, category ids 0..2, for pycocotools)
    split_report.json                                (counts per split / class / source, group stats)

"source" = the sub-dataset an image comes from (first "__" field of the organizer file names, e.g.
"visionnest_v4"). The hidden test set is drawn evenly from sources, so the default split
(split.mode=balanced) takes about the same number of val images from every source.
"""
import os as _os
_os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")  # silence libtiff/GeoTIFF tag warnings
import argparse
import json
import os
import pickle
import random
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.cfg import apply_overrides, load_cfg, rel  # noqa: E402
from common.sources import source_of  # noqa: E402

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
TIFF_EXTS = {".tif", ".tiff"}
JPEG_EXTS = {".jpg", ".jpeg"}
VAL_DIR_NAMES = {"val", "valid", "validation"}
EXPECTED_NAME_HINTS = {0: ("fire", "flame"), 1: ("smoke",), 2: ("vehicle", "car", "truck", "bus")}


# ============================================================================ listing + labels
def list_images(images_dir):
    out = []
    for dirpath, dirs, files in os.walk(images_dir):
        dirs[:] = sorted(d for d in dirs if d != "__MACOSX")
        out += [Path(dirpath) / f for f in files
                if Path(f).suffix.lower() in IMG_EXTS and not f.startswith("._")]
    return sorted(out)


def read_labels(label_path, class_map, with_exists=False):
    """Return list of (cls, xc, yc, w, h) with classes remapped; drops unmapped / malformed lines.
    with_exists=True: return (labels, label_file_exists) instead."""
    out = []
    try:
        with open(label_path, encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        return (out, False) if with_exists else out
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            c = int(float(parts[0]))
            xc, yc, w, h = (float(v) for v in parts[1:5])
        except ValueError:
            continue
        if c not in class_map:
            continue
        x1, y1 = max(0.0, xc - w / 2), max(0.0, yc - h / 2)
        x2, y2 = min(1.0, xc + w / 2), min(1.0, yc + h / 2)
        if x2 - x1 <= 1e-6 or y2 - y1 <= 1e-6:
            continue
        out.append((class_map[c], (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
    return (out, True) if with_exists else out


def read_labels_parallel(paths, class_map, threads, desc):
    """read_labels(with_exists=True) for many small files, in order. Threads, not processes:
    the cost is per-file open latency (I/O releases the GIL), and nothing needs pickling."""
    from concurrent.futures import ThreadPoolExecutor
    t, out = time.time(), []
    step = max(100_000, len(paths) // 10)
    with ThreadPoolExecutor(max_workers=threads) as ex:
        for k, r in enumerate(ex.map(lambda p: read_labels(p, class_map, True), paths, chunksize=256)):
            out.append(r)
            if (k + 1) % step == 0:
                print(f"  [{desc}] read {k + 1:,}/{len(paths):,} label files, {time.time() - t:.0f}s")
    return out


def auto_label_path(img):
    """YOLO convention: swap the last 'images' path component for 'labels'.
    Covers images/train/x.jpg -> labels/train/x.txt and train/images/x.jpg -> train/labels/x.txt."""
    parts = list(img.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].lower() == "images":
            parts[i] = "labels" if parts[i] == "images" else "Labels"
            return Path(*parts).with_suffix(".txt")
    return img.with_suffix(".txt")


def check_dataset_yaml(root, keep_classes):
    """If the dataset ships a data.yaml, show what the kept class ids are called and flag surprises."""
    cands = [Path(root) / f for f in ("data.yaml", "dataset.yaml")]
    cands += [d / f for d in sorted(Path(root).iterdir()) if d.is_dir() and d.name != "__MACOSX"
              for f in ("data.yaml", "dataset.yaml")]
    for p in cands:
        if not p.exists():
            continue
        try:
            names = yaml.safe_load(p.read_text()).get("names")
        except Exception as e:
            print(f"[classes] could not read {p}: {e}")
            return
        if isinstance(names, dict):
            names = [names[k] for k in sorted(names, key=int)]
        if not names:
            return
        print(f"[classes] {p.name}: {names}")
        for new_id, src_id in enumerate(keep_classes):
            src_name = names[src_id] if src_id < len(names) else "<missing>"
            ok = any(h in str(src_name).lower() for h in EXPECTED_NAME_HINTS.get(new_id, ()))
            print(f"  source id {src_id} '{src_name}' -> our id {new_id}" + ("" if ok else "   <-- CHECK keep_classes"))
        return


def clean_name(source_name, rel_path, img, keep_original):
    """Cleaned file name, always "<source>__...". Organizer files are already named
    "<source>__<split>__<name>", so they keep their name (keep_original); other datasets get
    "<dataset name>__<relative path>"."""
    if keep_original and "__" in img.stem:
        return img.stem + img.suffix.lower()
    return "__".join([source_name] + list(rel_path.with_suffix("").parts)) + img.suffix.lower()


def collect(source_name, images_dir, labels_dir, class_map, max_images=None, seed=0, keep_original=False,
            threads=32):
    """labels_dir: a folder mirroring images_dir, or "auto" to find labels by YOLO convention."""
    t = time.time()
    images = list_images(images_dir)
    print(f"[{source_name}] {len(images):,} images listed in {time.time() - t:.0f}s")
    auto = labels_dir is None or str(labels_dir).endswith("auto")
    if max_images and len(images) > max_images:
        random.Random(seed).shuffle(images)
        images = sorted(images[:max_images])
    rels = [img.relative_to(images_dir) for img in images]
    lbls = [auto_label_path(img) if auto else Path(labels_dir) / r.with_suffix(".txt")
            for img, r in zip(images, rels)]
    items = []
    for img, rel_path, (labels, exists) in zip(images, rels,
                                               read_labels_parallel(lbls, class_map, threads, source_name)):
        name = clean_name(source_name, rel_path, img, keep_original)
        items.append({
            "src": img,
            "name": name,
            "subsource": source_of(name),
            "source": source_name,
            "in_val_dir": any(part.lower() in VAL_DIR_NAMES for part in rel_path.parts[:-1]),
            "has_label_file": exists,
            "labels": labels,
        })
    print(f"[{source_name}] {len(items):,} images listed + labels read in {time.time() - t:.0f}s")
    return items


def dedupe_names(items):
    """Cleaned names must be unique (one folder per split): suffix any repeats."""
    seen, n = Counter(), 0
    for it in items:
        seen[it["name"]] += 1
        if seen[it["name"]] > 1:
            p = Path(it["name"])
            it["name"] = f"{p.stem}__dup{seen[it['name']] - 1}{p.suffix}"
            n += 1
    if n:
        print(f"WARNING: {n:,} duplicate file names renamed with a __dupN suffix")


# ============================================================================ parallel workers
# Top-level functions so Windows (spawn) can pickle them.
def _init_worker():
    cv2.setNumThreads(1)


def probe(job):
    """(path, want_hash) -> (w, h, dhash, jpeg_ok); w is None if unreadable.
    jpeg_ok=False: the JPEG lacks its end-of-image marker. Ultralytics "restores" such files by
    re-saving them IN PLACE, which through a hard link would modify the raw dataset, so they are
    written as real files instead."""
    path, want_hash = job
    w = h = None
    try:
        with Image.open(path) as im:
            w, h = im.size
    except Exception:
        pass
    jpeg_ok = True
    if Path(path).suffix.lower() in JPEG_EXTS:
        try:
            with open(path, "rb") as f:
                f.seek(-2, 2)
                jpeg_ok = f.read() == b"\xff\xd9"
        except OSError:
            pass
    hsh = None
    if want_hash or w is None:
        # REDUCED_8 lets libjpeg decode at 1/8 scale: ~10x faster than a full decode for JPEGs
        img = cv2.imread(str(path), cv2.IMREAD_REDUCED_GRAYSCALE_8)
        if img is None:
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None, None, None, jpeg_ok
        if w is None:
            full = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            h, w = full.shape[:2]
        if want_hash:
            small = cv2.resize(img, (9, 8), interpolation=cv2.INTER_AREA)
            bits = (small[:, 1:] > small[:, :-1]).flatten()
            hsh = int("".join("1" if b else "0" for b in bits), 2)
    return w, h, hsh, jpeg_ok


def probe_all(items, want_hash, workers, cache_path):
    """probe() every item, reusing results cached by (path, size, mtime) from earlier runs."""
    cache = {}
    if cache_path and Path(cache_path).exists():
        try:
            cache = pickle.loads(Path(cache_path).read_bytes())
        except Exception as e:
            print(f"[probe] ignoring unreadable cache {cache_path}: {e}")
    keys, todo = [], []
    for i, it in enumerate(items):
        st = os.stat(it["src"])
        k = (str(it["src"]), st.st_size, st.st_mtime_ns, want_hash)
        keys.append(k)
        if k not in cache:
            todo.append(i)
    print(f"[probe] {len(items) - len(todo):,} cached, {len(todo):,} to probe")
    for i, r in zip(todo, pmap(probe, [(str(items[i]["src"]), want_hash) for i in todo], workers, "probe")):
        cache[keys[i]] = r
    if cache_path and todo:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        Path(cache_path).write_bytes(pickle.dumps(cache, protocol=pickle.HIGHEST_PROTOCOL))
    return [cache[k] for k in keys]


def decode_bgr8(path):
    """Decode any image incl. TIFF (8/16-bit, float, 1-4+ bands) to 8-bit BGR. Returns (img, format_key)."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None, None
    ch = 1 if img.ndim == 2 else img.shape[2]
    fmt = f"{img.dtype}/{ch}ch"
    if img.dtype != np.uint8:
        f = img.astype(np.float32)
        if np.issubdtype(img.dtype, np.integer) and f.max() > 255:
            f = f / (np.iinfo(img.dtype).max / 255.0)
        elif np.issubdtype(img.dtype, np.floating) and f.max() <= 1.0:
            f = f * 255.0
        img = np.clip(f, 0, 255).astype(np.uint8)
    if img.ndim == 2 or ch == 1:
        img = cv2.cvtColor(img.reshape(img.shape[0], img.shape[1]), cv2.COLOR_GRAY2BGR)
    elif ch == 2:
        img = cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2BGR)
    elif ch > 3:
        img = img[:, :, :3]
    return np.ascontiguousarray(img), fmt


def write_image(job):
    """(src, dst, max_side, gray) -> (w, h, format_key) of the written file, or None."""
    src, dst, max_side, gray = job
    if Path(src).suffix.lower() in TIFF_EXTS:
        img, fmt = decode_bgr8(src)
    else:
        img, fmt = cv2.imread(str(src), cv2.IMREAD_COLOR), None
    if img is None:
        return None
    if gray:
        img = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    if max_side and max(h, w) > max_side:
        r = max_side / max(h, w)
        w, h = max(1, round(w * r)), max(1, round(h * r))
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    if str(dst).lower().endswith(".png"):
        ok = cv2.imwrite(str(dst), img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    else:
        ok = cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return (w, h, fmt) if ok else None


def pmap(fn, jobs, workers, desc):
    """Parallel map with progress; preserves order."""
    if not jobs:
        return []
    t, out = time.time(), []
    chunk = max(16, min(512, len(jobs) // (workers * 8) or 16))
    step = max(1, len(jobs) // 10)
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
        for k, r in enumerate(ex.map(fn, jobs, chunksize=chunk)):
            out.append(r)
            if (k + 1) % step == 0:
                el = time.time() - t
                print(f"  [{desc}] {k + 1:,}/{len(jobs):,}  {el:.0f}s elapsed, ~{el / (k + 1) * (len(jobs) - k - 1):.0f}s left")
    print(f"[{desc}] {len(jobs):,} done in {time.time() - t:.0f}s")
    return out


# ============================================================================ grouping + split
class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))
        self.size = [1] * n

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b, cap=None):
        """Merge the sets of a and b; refuse (return False) if the result would exceed cap."""
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return True
        if cap and self.size[ra] + self.size[rb] > cap:
            return False
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.p[rb] = ra
        self.size[ra] += self.size[rb]
        return True


_SPLIT_TAG = re.compile(r"^(?:train|valid|val|validation|test)__", re.I)
_RF_TAIL = re.compile(r"\.rf\.[0-9A-Za-z]+$")                 # Roboflow export hash
_EXT_TAIL = re.compile(r"_(?:jpe?g|png|bmp|webp|tiff?)$", re.I)  # Roboflow keeps the old extension: "x_jpg"


def base_name(name):
    """File name reduced to what identifies the scene: no source, split tag, Roboflow hash or old
    extensions. "visionnest_v4__train__fire6_mp4-1013_jpg.rf.0ae8..." -> "fire6_mp4-1013"."""
    stem = Path(name).stem
    rest = stem.split("__", 1)[1] if "__" in stem else stem
    rest = _RF_TAIL.sub("", _SPLIT_TAG.sub("", rest))
    while True:
        new = _EXT_TAIL.sub("", rest)
        if new == rest:
            return rest
        rest = new


def compute_groups(items, sp):
    """Group images that must not straddle train/val:
    1. same source + same name prefix once a trailing frame number is removed (video frames);
       groups bigger than max_group_size are cut into chunks of chunk_size consecutive frames
       (a source numbered 1..N is one "group" by name, but not one scene);
    2. identical dHash (near-identical images, also across sources), skipping flat images and
       hash values shared by more than dhash_max_bucket images (those are collisions, not duplicates).
       A link merges two groups only if the result stays <= dhash_max_group images; otherwise
       duplicates chain whole sources together. Returns (groups, dup_buckets): the duplicate sets,
       for purge_val_duplicates() to remove the train copies of val images whose link was refused."""
    rx = re.compile(sp.get("group_regex") or r"^(.*?)[-_ .]*(\d+)[-_ .]*$")
    max_group, chunk = sp.get("max_group_size"), int(sp.get("chunk_size") or 100)
    by_key, order = defaultdict(list), {}
    for i, it in enumerate(items):
        b = base_name(it["name"])
        m = rx.match(b)
        key = (m.group(1) if m else b) or ""
        num = int(m.group(m.lastindex)) if m and m.lastindex and m.group(m.lastindex).isdigit() else -1
        order[i] = (num, b)
        by_key[(it["subsource"], key)].append(i)

    uf, n_chunked = UnionFind(len(items)), 0
    for idx in by_key.values():
        if max_group and len(idx) > max_group:
            idx = sorted(idx, key=order.__getitem__)
            parts = [idx[s:s + chunk] for s in range(0, len(idx), chunk)]
            n_chunked += 1
        else:
            parts = [idx]
        for p in parts:
            for j in p[1:]:
                uf.union(p[0], j)

    n_dup = n_refused = 0
    dup_buckets = []
    if sp.get("dedupe_dhash", True):
        min_bits, max_bucket = int(sp.get("dhash_min_bits", 4)), int(sp.get("dhash_max_bucket", 10))
        dcap = sp.get("dhash_max_group") or max_group
        buckets = defaultdict(list)
        for i, it in enumerate(items):
            h = it.get("hash")
            if h is not None and min_bits < bin(h).count("1") < 64 - min_bits:
                buckets[h].append(i)
        dup_buckets = [idx for idx in buckets.values() if 1 < len(idx) <= max_bucket]
        for idx in sorted(dup_buckets, key=len):
            for j in idx[1:]:
                n_dup += 1
                n_refused += not uf.union(idx[0], j, dcap)
    groups = defaultdict(list)
    for i in range(len(items)):
        groups[uf.find(i)].append(i)
    print(f"[groups] {len(by_key):,} name groups ({n_chunked} oversized ones chunked), "
          f"{n_dup:,} dHash duplicate links ({n_refused:,} refused: group would exceed the size cap)")
    return list(groups.values()), dup_buckets


def purge_val_duplicates(train_idx, val_idx, dup_buckets):
    """Drop train images that are dHash duplicates of a val image (links the group-size cap refused)."""
    drop = set()
    for b in dup_buckets:
        if any(i in val_idx for i in b):
            drop.update(i for i in b if i not in val_idx)
    return [i for i in train_idx if i not in drop], len(drop)


def group_stats(items, groups, top=8):
    sizes = np.array(sorted((len(g) for g in groups), reverse=True))
    biggest = sorted(groups, key=len, reverse=True)[:top]
    stats = {
        "groups": int(len(groups)),
        "size_p50": int(np.percentile(sizes, 50)), "size_p90": int(np.percentile(sizes, 90)),
        "size_p99": int(np.percentile(sizes, 99)), "size_max": int(sizes[0]),
        "share_of_images_in_top_1pct_groups": round(float(sizes[: max(1, len(sizes) // 100)].sum() / sizes.sum()), 3),
        "largest": [{"size": len(g), "example": items[g[0]]["name"],
                     "sources": dict(Counter(items[i]["subsource"] for i in g).most_common(3))} for g in biggest],
    }
    print(f"[groups] {stats['groups']:,} groups; size p50 {stats['size_p50']}, p90 {stats['size_p90']}, "
          f"p99 {stats['size_p99']}, max {stats['size_max']}; top 1% of groups hold "
          f"{stats['share_of_images_in_top_1pct_groups']:.0%} of images")
    for g in stats["largest"]:
        print(f"    {g['size']:>7,}  {g['sources']}  e.g. {g['example']}")
    return stats


def pick_groups(groups, target, rng, slack=0.05, verbose=True):
    """Random whole groups summing to ~target. Groups that would overshoot (e.g. one huge video)
    are skipped and stay in train, so the val size stays near the target."""
    order = list(groups)
    rng.shuffle(order)
    chosen, n, skipped = [], 0, 0
    for g in order:
        if n >= target * (1 - slack):
            break
        if n + len(g) > max(target * (1 + slack), target + 1):
            skipped += 1
            continue
        chosen.append(g)
        n += len(g)
    if skipped and verbose:
        print(f"[split] skipped {skipped:,} groups too large to fit the val target (kept in train)")
    return chosen


def split_balanced(items, groups, sp, rng):
    """~val_per_source images from every source (at most val_max_fraction of it), whole groups only.
    Mirrors the hidden test set, which is drawn evenly from many sources."""
    per, frac = int(sp.get("val_per_source", 200)), float(sp.get("val_max_fraction", 0.15))
    min_n = int(sp.get("val_min_source_images", 20))
    n_src = Counter(it["subsource"] for it in items)
    quota = {s: 0 if n < min_n else min(per, int(frac * n)) for s, n in n_src.items()}
    by_src = defaultdict(list)
    for g in groups:
        # A group spanning sources holds cross-source duplicates, mostly copies inside the aggregate
        # sources (visionnest_*). It belongs to its rarest source that takes val images: the
        # aggregates have plenty of groups of their own, the small source may have no other.
        srcs = Counter(items[i]["subsource"] for i in g)
        owners = [s for s in srcs if quota[s] > 0]
        by_src[min(owners, key=lambda s: (n_src[s], s)) if owners else srcs.most_common(1)[0][0]].append(g)
    val = set()
    for s in sorted(by_src):
        q = quota[s]
        if q > 0:
            val |= {i for g in pick_groups(by_src[s], q, rng, slack=0.1, verbose=False) for i in g}
    print(f"[split] balanced: {len(val):,} val images from {len(by_src)} sources "
          f"(<= {per} per source, <= {frac:.0%} of each; sources under {min_n} images stay in train)")
    return val


def split_items(items, groups, sp):
    rng = random.Random(sp.get("seed", 0))
    mode = sp.get("mode", "balanced")
    if mode == "balanced":
        return split_balanced(items, groups, sp, rng)
    cap = sp.get("val_max_images") or len(items)
    if mode == "existing":
        given = {i for i, it in enumerate(items) if it["in_val_dir"]}
        if not given:
            raise SystemExit("split.mode=existing but no images sit in a val/valid/validation folder")
        if len(given) <= cap:
            print(f"[split] using the dataset's own split: {len(given):,} val images")
            return given
        # sub-sample whole groups of their val split; the rest of their val goes to train
        val_groups = defaultdict(list)
        root = {i: gi for gi, g in enumerate(groups) for i in g}
        for i in given:
            val_groups[root[i]].append(i)
        chosen = pick_groups(list(val_groups.values()), cap, rng)
        val = {i for g in chosen for i in g}
        print(f"[split] dataset's own val has {len(given):,} images; kept {len(val):,} (val_max_images), "
              f"{len(given) - len(val):,} moved to train")
        return val
    if mode != "regroup":
        raise SystemExit(f"unknown split.mode {mode!r} (balanced | regroup | existing)")
    n_given = sum(it["in_val_dir"] for it in items)
    if n_given:
        print(f"[split] dataset has its own val folder ({n_given:,} images); pooling and re-splitting by group")
    target = min(sp["val_fraction"] * len(items), cap)
    val = {i for g in pick_groups(groups, target, rng) for i in g}
    print(f"[split] val: {len(val):,} images (target {int(target):,})")
    return val


def cap_groups(train_idx, groups, cap, items):
    """Keep at most `cap` evenly spaced (by name) train images per group."""
    if not cap:
        return train_idx, 0
    train_set, keep = set(train_idx), []
    for g in groups:
        members = sorted((i for i in g if i in train_set), key=lambda i: items[i]["name"])
        if len(members) > cap:
            members = [members[int(round(x))] for x in np.linspace(0, len(members) - 1, cap)]
        keep += members
    return keep, len(train_idx) - len(keep)


def print_source_table(splits):
    tr, va = (Counter(it["subsource"] for it in splits[s]) for s in ("train", "val"))
    print(f"{'source':<26}{'train':>9}{'val':>7}")
    for s in sorted(set(tr) | set(va), key=lambda s: -(tr[s] + va[s])):
        print(f"{s:<26}{tr[s]:>9,}{va[s]:>7,}")
    print(f"{'TOTAL':<26}{sum(tr.values()):>9,}{sum(va.values()):>7,}")


# ============================================================================ output
def place(src, dst, mode):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if mode in ("symlink", "hardlink"):
        try:
            if mode == "symlink":
                os.symlink(os.path.abspath(src), dst)
            else:
                os.link(src, dst)
            return
        except OSError:
            try:
                os.link(src, dst)
                return
            except OSError:
                pass
    shutil.copy2(src, dst)


def write_label(path, labels):
    path.write_text("".join(f"{c} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n" for c, xc, yc, w, h in labels))


def to_coco(records, names):
    coco = {"images": [], "annotations": [],
            "categories": [{"id": i, "name": n, "supercategory": "none"} for i, n in enumerate(names)]}
    ann_id = 1
    for img_id, (name, w, h, labels) in enumerate(records, start=1):
        coco["images"].append({"id": img_id, "file_name": name, "width": int(w), "height": int(h)})
        for c, xc, yc, bw, bh in labels:
            x, y, ww, hh = (xc - bw / 2) * w, (yc - bh / 2) * h, bw * w, bh * h
            coco["annotations"].append({
                "id": ann_id, "image_id": img_id, "category_id": int(c),
                "bbox": [round(x, 2), round(y, 2), round(ww, 2), round(hh, 2)],
                "area": round(ww * hh, 2), "iscrowd": 0})
            ann_id += 1
    return coco


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(Path(__file__).with_name("data_config.yaml")))
    ap.add_argument("--set", nargs="*", help="e.g. organizer.images_dir=/content/data/images")
    ap.add_argument("--dry-run", action="store_true", help="stop after the split report; write no dataset")
    args = ap.parse_args()
    cfg = apply_overrides(load_cfg(args.config), args.set)
    t0 = time.time()
    names, sp = cfg["names"], cfg["split"]
    out = rel(cfg, cfg["output_root"])
    mode = cfg.get("link_mode", "hardlink")
    workers = int(cfg.get("workers") or os.cpu_count() or 4)
    max_side = cfg.get("max_side")
    convert_tiff = str(cfg.get("convert_tiff", "png")).lower() == "png"
    probe_cache = rel(cfg, cfg["probe_cache"]) if cfg.get("probe_cache") else None

    # ---- organizer data
    org = cfg["organizer"]
    keep = {c: i for i, c in enumerate(cfg["keep_classes"])}
    labels_dir = org.get("labels_dir") or "auto"
    labels_dir = "auto" if str(labels_dir) == "auto" else rel(cfg, labels_dir)
    check_dataset_yaml(rel(cfg, org["images_dir"]), cfg["keep_classes"])
    items = collect(org["name"], rel(cfg, org["images_dir"]), labels_dir, keep, keep_original=True)
    if not items:
        raise SystemExit("no images found: check organizer.images_dir")
    n_lbl = sum(it["has_label_file"] for it in items)
    print(f"[organizer] {len(items):,} images, {n_lbl:,} with a label file, "
          f"{len(set(it['subsource'] for it in items))} sources")
    if n_lbl == 0:
        raise SystemExit("no label files found: check organizer.labels_dir (or use 'auto')")
    if n_lbl < 0.5 * len(items):
        print("WARNING: fewer than half the images have a label file; check the label location")

    want_hash = bool(sp.get("dedupe_dhash", True))
    bad = 0
    for it, (w, h, hsh, jpeg_ok) in zip(items, probe_all(items, want_hash, workers, probe_cache)):
        it["w"], it["h"], it["hash"], it["jpeg_ok"] = w, h, hsh, jpeg_ok
        bad += w is None
    if bad:
        print(f"WARNING: {bad:,} unreadable images dropped")
        items = [it for it in items if it["w"] is not None]

    groups, dup_buckets = compute_groups(items, sp)
    gstats = group_stats(items, groups)
    val_idx = split_items(items, groups, sp)
    train_idx = [i for i in range(len(items)) if i not in val_idx]
    train_idx, n_val_dups = purge_val_duplicates(train_idx, val_idx, dup_buckets)
    if n_val_dups:
        print(f"[split] dropped {n_val_dups:,} train images that duplicate a val image (dHash)")
    train_idx, n_capped = cap_groups(train_idx, groups, sp.get("max_per_group"), items)
    if n_capped:
        print(f"[cap] max_per_group={sp['max_per_group']}: dropped {n_capped:,} near-duplicate train images")
    splits = {"train": [items[i] for i in train_idx], "val": [items[i] for i in sorted(val_idx)]}

    # ---- external data (train only)
    for ds in cfg.get("extra_datasets") or []:
        if not ds.get("enabled"):
            continue
        cmap = {int(k): int(v) for k, v in ds["class_map"].items()}
        ext = collect(ds["name"], rel(cfg, ds["images_dir"]), rel(cfg, ds["labels_dir"]), cmap,
                      ds.get("max_images"), sp.get("seed", 0))
        for it, (w, h, _, jpeg_ok) in zip(ext, probe_all(ext, False, workers, probe_cache)):
            it["w"], it["h"], it["jpeg_ok"] = w, h, jpeg_ok
        splits["train"] += [it for it in ext if it["w"] is not None]
    dedupe_names(splits["train"] + splits["val"])

    # ---- crowded images: the scorer only counts 100 detections per image, and a mosaic of several
    # such images makes the training label assigner allocate GBs (see yolo/config.yaml).
    max_boxes = cfg.get("max_boxes_per_image")
    n_crowded = 0
    if max_boxes:
        n0 = len(splits["train"])
        splits["train"] = [it for it in splits["train"] if len(it["labels"]) <= max_boxes]
        n_crowded = n0 - len(splits["train"])
        print(f"[crowded] dropped {n_crowded:,} train images with > {max_boxes} boxes (val keeps them)")

    print_source_table(splits)
    if args.dry_run:
        print(f"[dry-run] nothing written ({(time.time() - t0) / 60:.1f} min)")
        return

    # ---- plan: link originals where possible, write files where needed
    frac = float(cfg.get("gray_copy_fraction") or 0)
    gray = set()
    if frac > 0:
        rng = random.Random(sp.get("seed", 0) + 1)
        gray = set(rng.sample(range(len(splits["train"])), int(len(splits["train"]) * frac)))

    if out.exists():
        print(f"[output] removing old {out}")
        shutil.rmtree(out)
    yolo_root = out / "yolo"
    jobs, job_meta, links, records = [], [], [], {"train": [], "val": []}
    n_resize = n_tiff = n_trunc = 0
    for split, its in splits.items():
        for k, it in enumerate(its):
            src, name = it["src"], it["name"]
            is_tiff = Path(name).suffix in TIFF_EXTS and convert_tiff
            resize = split == "train" and max_side and max(it["w"], it["h"]) > max_side
            truncated = not it.get("jpeg_ok", True)
            if is_tiff or resize or truncated:
                if is_tiff:
                    name = str(Path(name).with_suffix(".png"))
                    n_tiff += 1
                n_resize += bool(resize)
                n_trunc += truncated
                jobs.append((str(src), str(yolo_root / "images" / split / name), max_side if split == "train" else None, False))
                job_meta.append((split, name, it["labels"]))
            else:
                links.append((src, yolo_root / "images" / split / name))
                records[split].append((name, it["w"], it["h"], it["labels"]))
            if split == "train" and k in gray:
                gname = Path(name).stem + "__gray.jpg"
                jobs.append((str(src), str(yolo_root / "images" / "train" / gname), max_side, True))
                job_meta.append(("train", gname, it["labels"]))
    print(f"[plan] link {len(links):,} files; write {len(jobs):,} (TIFF->PNG {n_tiff:,}, downscaled to "
          f"max_side={max_side}: {n_resize:,}, truncated JPEGs re-encoded: {n_trunc:,}, gray copies {len(gray):,})")

    for split in ("train", "val"):
        (yolo_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (yolo_root / "labels" / split).mkdir(parents=True, exist_ok=True)
    t = time.time()
    for k, (src, dst) in enumerate(links):
        place(src, dst, mode)
        if (k + 1) % 100_000 == 0:
            print(f"  [link] {k + 1:,}/{len(links):,}")
    print(f"[link] {len(links):,} done in {time.time() - t:.0f}s ({mode})")

    fmt_stats = Counter()
    for (split, name, labels), res in zip(job_meta, pmap(write_image, jobs, workers, "write images")):
        if res is None:
            print(f"WARNING: could not write {name}; skipped")
            continue
        w, h, fmt = res
        if fmt:
            fmt_stats[fmt] += 1
        records[split].append((name, w, h, labels))
    if fmt_stats:
        print(f"[tiff] source formats: {dict(fmt_stats)}")
        if any(k != "uint8/3ch" for k in fmt_stats):
            print("NOTE: some TIFFs are not plain 8-bit RGB. The server's decoder may map these to uint8 "
                  "differently than here; see split_report.json -> tiff_formats.")

    t = time.time()
    for split, recs in records.items():
        recs.sort(key=lambda r: r[0])
        for name, _, _, labels in recs:
            write_label((yolo_root / "labels" / split / name).with_suffix(".txt"), labels)
    print(f"[labels] written in {time.time() - t:.0f}s")

    with open(yolo_root / "dataset.yaml", "w") as f:
        yaml.safe_dump({"path": str(yolo_root), "train": "images/train", "val": "images/val",
                        "names": {i: n for i, n in enumerate(names)}}, f, sort_keys=False)
    (out / "coco").mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        with open(out / "coco" / f"{split}.json", "w") as f:
            json.dump(to_coco(records[split], names), f)

    report = {}
    for split, recs in records.items():
        cls = Counter(c for *_, labels in recs for c, *_ in labels)
        src = Counter(source_of(r[0]) for r in recs)
        report[split] = {
            "images": len(recs),
            "empty_images": sum(1 for *_, l in recs if not l),
            "boxes_per_class": {names[c]: cls.get(c, 0) for c in range(len(names))},
            "images_per_source": dict(src.most_common()),
        }
    report["groups"] = gstats
    report["dropped_by_max_per_group"] = n_capped
    report["dropped_train_duplicates_of_val"] = n_val_dups
    report["dropped_crowded_train_images"] = n_crowded
    report["downscaled_train_images"] = n_resize
    report["truncated_jpegs_reencoded"] = n_trunc
    report["tiff_formats"] = dict(fmt_stats)
    report["split_settings"] = sp
    (out / "split_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: {kk: vv for kk, vv in report[k].items() if kk != "images_per_source"}
                      for k in ("train", "val")}, indent=2))
    print(f"[done] {out} in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
