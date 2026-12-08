"""Fine-tune a YOLO model from config.yaml.

    python yolo/train.py [--set train.name=my_run train.time=1.5]
    python yolo/train.py --resume runs/yolo/my_run/weights/last.pt     # continue an interrupted run
    python yolo/train.py --cache-only                                  # build Ultralytics label caches, then exit

Training images are drawn fresh every epoch from the FULL train split with source-balanced
weights (train.sampling): the hidden test set is "drawn evenly from many sources", while the
train split is ~50% two sources. See source_weights() for the weighting.
"""
import os as _os
_os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")  # silence libtiff/GeoTIFF tag warnings
import argparse
import os
import random
import sys
from collections import Counter
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.cfg import apply_overrides, load_cfg, rel, require_cuda  # noqa: E402
from common.sources import allocate, source_of  # noqa: E402

OUR_KEYS = {"max_train_images", "max_val_images", "sampling", "gpu_mem_fraction", "qat", "finish_by"}  # not Ultralytics args
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def ultralytics_keys():
    from ultralytics.cfg import DEFAULT_CFG_DICT
    return set(DEFAULT_CFG_DICT)


# ----------------------------------------------------------------------------- model
def build_custom_yaml(arch, scale, nc, out_dir):
    """Write an architecture yaml whose only scale is `scale` = [depth, width, max_channels]."""
    from ultralytics.utils.checks import check_yaml

    base = Path(check_yaml(arch))
    d = yaml.safe_load(base.read_text())
    d["nc"] = nc
    d["scales"] = {"c": list(scale)}
    d.pop("scale", None)
    out_dir.mkdir(parents=True, exist_ok=True)
    # file name deliberately has no n/s/m/l/x scale letter, so Ultralytics uses our only scale
    out = out_dir / "wildfire-custom.yaml"
    out.write_text(yaml.safe_dump(d, sort_keys=False))
    return out


def build_model(cfg):
    from ultralytics import YOLO

    m = cfg["model"]
    weights = resolve_weights(cfg, m.get("weights"))
    if m.get("custom_scale"):
        y = build_custom_yaml(m["arch"], m["custom_scale"], len(cfg["names"]), rel(cfg, cfg["train"]["project"]))
        model = YOLO(str(y))
        if weights:
            model.load(weights)  # transfers only layers whose shapes still match
        return model
    return YOLO(weights)


def resolve_weights(cfg, w):
    """A local file (relative to the config) if it exists, else the bare name: Ultralytics downloads it."""
    if not w:
        return w
    p = rel(cfg, w)
    return str(p) if p.exists() else Path(str(w)).name


# ----------------------------------------------------------------------------- data
def _sample_names(folder, n, seed):
    names = sorted(p.name for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS)
    if not n or n >= len(names):
        return None, len(names)
    return sorted(random.Random(seed).sample(names, n)), len(names)


def subset_data_yaml(data_yaml, n_train, n_val, seed, out_dir):
    """Random train and/or val subsets as Ultralytics file lists (no files copied).
    The val subset is only for validation during training; export evaluates the full val split."""
    d = yaml.safe_load(Path(data_yaml).read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    changed = {}
    for split, n in (("train", n_train), ("val", n_val)):
        folder = Path(d["path"]) / d[split]
        pick, total = _sample_names(folder, n, seed)
        if pick is None:
            if n:
                print(f"[subset] {split}: {n:,} >= {total:,} images, using all")
            continue
        lst = out_dir / f"{split}_subset_{n}_seed{seed}.txt"
        lst.write_text("".join(f"{folder / x}\n" for x in pick))
        changed[split] = str(lst)
        print(f"[subset] {split}: random {n:,} of {total:,} images ({lst.name})")
    if not changed:
        return Path(data_yaml)
    out = out_dir / f"dataset_subset_t{n_train or 'all'}_v{n_val or 'all'}_seed{seed}.yaml"
    out.write_text(yaml.safe_dump(dict(d, **changed), sort_keys=False))
    return out


def prepare_data_yaml(cfg, tr):
    """Data yaml for this run. With sampling enabled, train = the full train folder (the sampler
    picks images per epoch) and max_train_images is ignored."""
    sampling = (tr.get("sampling") or {}).get("enabled")
    n_train = 0 if sampling else int(tr.get("max_train_images") or 0)
    n_val = int(tr.get("max_val_images") or 0)
    data = rel(cfg, cfg["data_yaml"])
    if n_train or n_val:
        data = subset_data_yaml(data, n_train, n_val, int(tr.get("seed", 0)), rel(cfg, tr.get("project", "runs")))
    return data


def source_weights(im_files, s, labels=None):
    """Per-image sampling weights so that each source gets ~n_s^alpha of the draws, with no image
    drawn more than ~max_repeat times per epoch on average (see common.sources.allocate).
    alpha = 1: proportional to source size (plain shuffling); alpha = 0: equal draws per source.
    s["class_boost"] = {class_id: factor}: inside each source, images containing that class get
    `factor` x the weight of the others; the source's total draws stay the same (source balance is
    unchanged, only the mix within a source shifts). Needs `labels` (Ultralytics dataset.labels).
    Returns (weights, report, total) where report[source] = (n_images, expected draws per epoch)."""
    srcs = [source_of(Path(f).name) for f in im_files]
    n = Counter(srcs)
    max_repeat = float(s.get("max_repeat", 3))
    k = allocate(n, int(s.get("images_per_epoch") or len(srcs)), float(s.get("alpha", 0.5)), max_repeat)
    total = int(round(sum(k.values())))
    report = {src: (n[src], k[src]) for src in sorted(n, key=lambda x: -n[x])}
    boost = {int(c): float(v) for c, v in (s.get("class_boost") or {}).items()}
    if not boost or labels is None:
        return [k[src] / n[src] for src in srcs], report, total
    f = [max([1.0] + [v for c, v in boost.items() if c in set(lb["cls"].reshape(-1).astype(int).tolist())])
         for lb in labels]
    tot = Counter()
    for src, fi in zip(srcs, f):
        tot[src] += fi
    # expected draws per image = k_src * f_i / sum_f_src; keep the per-image repeat cap
    return [min(k[src] * fi / tot[src], max_repeat) for src, fi in zip(srcs, f)], report, total


def finish_time(v):
    """train.finish_by as a datetime (YAML turns an ISO timestamp into a datetime already)."""
    import datetime as dt
    return v if isinstance(v, dt.datetime) else dt.datetime.fromisoformat(str(v))


def make_trainer_class(sampling, qat=None, finish_by=None, refit_until=0.7):
    """DetectionTrainer whose train loader draws `images_per_epoch` images per epoch with source weights.
    qat = {bits: 4, group: 64}: train through the 4-bit weight quantizer of export precision int4w;
    with start_frac (e.g. 0.85) only from that share of the epochs on (full precision before).
    finish_by (ISO date-time): after each epoch, while under refit_until of the run, refit the epoch count
    to the measured mean epoch time so training ends by then (as Ultralytics' `time` mode does, but whole
    epochs only: no mid-epoch cut). The late phases (close_mosaic, QAT) then see a settled epoch count."""
    import datetime as dt
    import torch
    from ultralytics.data.build import InfiniteDataLoader, seed_worker
    from ultralytics.models.yolo.detect import DetectionTrainer

    def qat_on(models, note):
        from common.qat import enable_qat
        keep8 = list(qat.get("keep8") or [])
        n = [enable_qat(m, int(qat.get("bits", 4)), int(qat.get("group", 64)), keep8=keep8) for m in models if m is not None]
        print(f"[qat] {note}: {n[0]} Conv layers train through the {qat.get('bits', 4)}-bit group-{qat.get('group', 64)} "
              f"weight quantizer (export with precision int4w, int4.mse=false)"
              + (f"; layers matching {keep8} stay full precision (exported INT8)" if keep8 else ""))

    def qat_switch(trainer):
        start = int(round(trainer.epochs * float(qat["start_frac"])))
        if trainer.epoch >= start and not getattr(trainer, "_qat_on", False):
            qat_on([trainer.model, getattr(trainer.ema, "ema", None)], f"epoch {trainer.epoch + 1}")
            trainer._qat_on = True

    def refit_epochs(trainer):
        if getattr(trainer, "_fit_failed", False):
            return
        try:
            _refit_epochs(trainer)
        except Exception as e:  # never let the refit end a run: keep the epoch count it has
            trainer._fit_failed = True
            print(f"[fit] WARNING: epoch refit disabled ({type(e).__name__}: {e}); keeping {trainer.epochs} epochs")

    def _refit_epochs(trainer):
        if not hasattr(trainer, "_fit_times"):
            trainer._fit_times = []
        trainer._fit_times.append(trainer.epoch_time)  # set by Ultralytics just before on_fit_epoch_end
        # the first epoch after a (re)start carries ~3 min of dataloader-worker startup: leave it out
        if len(trainer._fit_times) < 2 or trainer.stop or trainer.epoch + 1 >= refit_until * trainer.epochs:
            return
        mean = sum(trainer._fit_times[1:]) / (len(trainer._fit_times) - 1)
        reload = 210 if trainer.args.close_mosaic else 0  # closing mosaic re-spawns the loader workers
        left = (finish_time(finish_by) - dt.datetime.now()).total_seconds() - reload
        total = max(trainer.epoch + 2, trainer.epoch + 1 + int(left // mean))
        eta = dt.datetime.now() + dt.timedelta(seconds=(total - trainer.epoch - 1) * mean)
        print(f"[fit] epoch {trainer.epoch + 1}: {mean / 60:.2f} min/epoch -> {total} epochs "
              f"(was {trainer.epochs}), training ends ~{eta:%H:%M} (finish_by {finish_time(finish_by):%H:%M})")
        if total != trainer.epochs:
            trainer.epochs = trainer.args.epochs = total
            trainer._setup_scheduler()
            trainer.scheduler.last_epoch = trainer.epoch  # as Ultralytics' time mode: next step = epoch + 1

    class BalancedTrainer(DetectionTrainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if qat and float(qat.get("start_frac") or 0) > 0:
                self.add_callback("on_train_epoch_start", qat_switch)
            if finish_by:
                self.add_callback("on_fit_epoch_end", refit_epochs)

        def get_model(self, cfg=None, weights=None, verbose=True):
            model = super().get_model(cfg, weights, verbose)
            if qat and not float(qat.get("start_frac") or 0) > 0:
                qat_on([model], "from the start")
            return model

        def plot_training_labels(self):
            """Label statistics plot on a 100k-image sample (the full train split is ~700k images)."""
            import numpy as np
            from ultralytics.utils.plotting import plot_labels
            labels = self.train_loader.dataset.labels
            idx = np.random.default_rng(0).choice(len(labels), min(len(labels), 100_000), replace=False)
            boxes = np.concatenate([labels[i]["bboxes"] for i in idx], 0)
            cls = np.concatenate([labels[i]["cls"] for i in idx], 0)
            plot_labels(boxes, cls.squeeze(), names=self.data["names"], save_dir=self.save_dir, on_plot=self.on_plot)

        def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
            if mode != "train" or not (sampling or {}).get("enabled"):
                return super().get_dataloader(dataset_path, batch_size, rank, mode)
            dataset = self.build_dataset(dataset_path, mode, batch_size)
            weights, report, n = source_weights(dataset.im_files, sampling, dataset.labels)
            print(f"[sampling] {n:,} draws/epoch from {len(weights):,} images, {len(report)} sources "
                  f"(alpha={sampling.get('alpha', 0.5)}, max_repeat={sampling.get('max_repeat', 3)}, "
                  f"class_boost={sampling.get('class_boost') or {}})")
            if sampling.get("class_boost"):
                import numpy as np
                p = np.asarray(weights) / np.sum(weights)
                for c, name in self.data["names"].items():
                    has = np.array([int(c) in set(lb["cls"].reshape(-1).astype(int).tolist()) for lb in dataset.labels])
                    print(f"    draws containing {name}: {p[has].sum():.1%} (images containing it: {has.mean():.1%})")
            for src, (cnt, k) in report.items():
                print(f"    {src:<24} {cnt:>8,} images  {k:>8,.0f} draws/epoch ({k / n:5.1%})")
            g = torch.Generator()
            g.manual_seed(int(self.args.seed) + 12345)
            sampler = torch.utils.data.WeightedRandomSampler(
                torch.as_tensor(weights, dtype=torch.double), num_samples=n, replacement=True, generator=g)
            nw = min(os.cpu_count() or 1, int(self.args.workers))
            return InfiniteDataLoader(
                dataset=dataset, batch_size=batch_size, shuffle=False, sampler=sampler, num_workers=nw,
                prefetch_factor=4 if nw > 0 else None, pin_memory=True,
                collate_fn=getattr(dataset, "collate_fn", None), worker_init_fn=seed_worker,
                generator=g, drop_last=False, persistent_workers=False)

    return BalancedTrainer


# ----------------------------------------------------------------------------- main
def cap_gpu_memory(tr):
    """Make PyTorch raise OOM above this share of VRAM instead of letting the Windows driver spill
    allocations into (slow) system RAM. Ultralytics recovers from an OOM in the label assigner by
    retrying that batch one image at a time."""
    frac = tr.get("gpu_mem_fraction")
    dev = str(tr.get("device", 0))
    if not frac or dev.lower() in ("cpu", "mps"):
        return
    import torch
    for d in dev.split(","):
        torch.cuda.set_per_process_memory_fraction(float(frac), int(d))
    print(f"[gpu] PyTorch memory capped at {float(frac):.0%} of VRAM")


def build_caches(cfg, tr):
    """Build the Ultralytics label caches (train + val) without training. The first build of the full
    train split reads every image header (~10 min for ~700k images); later runs load it in seconds."""
    from ultralytics.cfg import get_cfg
    from ultralytics.data.build import build_yolo_dataset
    from ultralytics.data.utils import check_det_dataset

    data_yaml = prepare_data_yaml(cfg, tr)
    hyp = get_cfg(overrides={k: v for k, v in tr.items() if k in ultralytics_keys()} | {"data": str(data_yaml)})
    data = check_det_dataset(str(data_yaml))
    for split in ("train", "val"):
        ds = build_yolo_dataset(hyp, data[split], 16, data, mode="val", stride=32)
        print(f"[cache] {split}: {len(ds):,} images")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(Path(__file__).with_name("config.yaml")))
    ap.add_argument("--set", nargs="*", help="override config values, e.g. train.epochs=5")
    ap.add_argument("--resume", default="", help="last.pt of an interrupted run; continues it exactly")
    ap.add_argument("--cache-only", action="store_true", help="build label caches and exit")
    args = ap.parse_args()

    if args.resume:
        # restore our settings (sampling) from the run folder; Ultralytics restores everything else
        run_dir = Path(args.resume).resolve().parent.parent
        saved = run_dir / "wildfire_config.yaml"
        cfg = load_cfg(saved) if saved.exists() else apply_overrides(load_cfg(args.config), args.set)
        dev = cfg["train"].get("device", 0)
        require_cuda(dev, len(str(dev).split(",")))
        cap_gpu_memory(cfg["train"])
        from ultralytics import YOLO
        YOLO(args.resume).train(resume=True, trainer=make_trainer_class(
            cfg["train"].get("sampling"), cfg["train"].get("qat"), cfg["train"].get("finish_by")))
        return

    cfg = apply_overrides(load_cfg(args.config), args.set)
    tr = dict(cfg["train"])
    if args.cache_only:
        build_caches(cfg, tr)
        return
    dev = tr.get("device", 0)
    require_cuda(dev, len(str(dev).split(",")))

    unknown = set(tr) - ultralytics_keys() - OUR_KEYS
    if unknown:
        raise SystemExit(f"unknown train.* keys (typo?): {sorted(unknown)}")
    project = rel(cfg, tr.get("project", "runs"))
    run_dir = project / tr["name"]
    if run_dir.exists():
        # Ultralytics would silently write to '<name>2' and export.py would then pick up the OLD weights
        raise SystemExit(f"{run_dir} already exists: pick a new train.name, resume it with --resume, "
                         f"or delete the folder")

    data = prepare_data_yaml(cfg, tr)
    sampling = tr.get("sampling") if (tr.get("sampling") or {}).get("enabled") else None
    train_args = {k: v for k, v in tr.items() if k not in OUR_KEYS}
    train_args.update(project=str(project), data=str(data), exist_ok=True)
    if train_args.get("time"):
        print(f"[time] {train_args['time']} h budget: Ultralytics sets the epoch count after epoch 1 to fit it")

    run_dir.mkdir(parents=True)
    saved = {k: v for k, v in cfg.items() if k != "_dir"}
    saved["data_yaml"] = str(rel(cfg, cfg["data_yaml"]))  # absolute: the copy lives in another folder
    saved["train"] = dict(saved["train"], project=str(project))
    (run_dir / "wildfire_config.yaml").write_text(yaml.safe_dump(saved, sort_keys=False))

    cap_gpu_memory(tr)
    model = build_model(cfg)
    if tr.get("finish_by"):
        print(f"[fit] epoch count refit after each epoch to end training by {finish_time(tr['finish_by']):%Y-%m-%d %H:%M}")
    model.train(trainer=make_trainer_class(sampling, tr.get("qat"), tr.get("finish_by")), **train_args)


if __name__ == "__main__":
    main()
