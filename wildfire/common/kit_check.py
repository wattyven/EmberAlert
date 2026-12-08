"""Run the starting kit's own check_submission.py on Windows, on a source-balanced val subset.

    python wildfire/common/kit_check.py submissions/<name>.zip              # 500 val images
    python wildfire/common/kit_check.py submissions/<name> --subset 0       # all val images
    python wildfire/common/kit_check.py <sub> --images <dir> --coco <json>  # your own image set

The kit's platform/ingestion.py is written for the Linux scoring container: it imports pwd, calls
os.geteuid() and starts its workers with preexec_fn (CPU pinning, setuid). A sitecustomize.py shim
on PYTHONPATH fills those in for check_submission.py, ingestion.py and score.py only, so the kit's
code runs unmodified. The workers that import predict.py are started by ingestion with `python -I`
(PYTHONPATH ignored) and with ingestion's minimal environment, as on the server; the shim only
adds the Windows variables a process needs to start (SYSTEMROOT, TEMP, ...).

Not reproduced here: the server's library versions (use the scoring Docker image for that),
its 2-CPU pinning per worker, and its speed (ms/image here is far below the server's).
"""
import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.sources import source_of  # noqa: E402

ROOT = HERE.parent.parent  # repository root

SHIM = r'''
import os, subprocess, sys, types
if os.name == "nt":
    if "pwd" not in sys.modules:                      # ingestion.py: import pwd
        pwd = types.ModuleType("pwd")
        def getpwnam(name):
            raise KeyError(name)                      # no sandbox user: run as the current user
        pwd.getpwnam = getpwnam
        sys.modules["pwd"] = pwd
    if not hasattr(os, "geteuid"):
        os.geteuid = lambda: 1000                     # not root: ingestion skips the privilege drop
    _init = subprocess.Popen.__init__
    # USERNAME: getpass.getuser() (torch) needs it on Windows; on Linux it falls back to pwd
    _keep = ("SYSTEMROOT", "WINDIR", "TEMP", "TMP", "COMSPEC", "PATHEXT", "USERNAME")
    def __init__(self, *a, **kw):
        kw.pop("preexec_fn", None)                    # Linux-only (sched_setaffinity, setuid)
        env = kw.get("env")
        if env is not None:
            env = dict(env)
            for k in _keep:
                if k in os.environ and k not in env:
                    env[k] = os.environ[k]
            if "HOME" in env and "USERPROFILE" not in env:
                env["USERPROFILE"] = env["HOME"]      # Windows Python resolves ~ from USERPROFILE
            kw["env"] = env
        _init(self, *a, **kw)
    subprocess.Popen.__init__ = __init__
'''


def make_subset(images_dir, coco_path, n, out_dir, seed=0):
    """Copy n images, round-robin over sources, plus their COCO annotations, into out_dir."""
    gt = json.loads(Path(coco_path).read_text())
    by_src = defaultdict(list)
    for im in gt["images"]:
        by_src[source_of(im["file_name"])].append(im)
    rng = random.Random(seed)
    for v in by_src.values():
        rng.shuffle(v)
    picked = []
    while len(picked) < n and any(by_src.values()):
        for s in sorted(by_src):
            if by_src[s] and len(picked) < n:
                picked.append(by_src[s].pop())
    img_out = Path(out_dir) / "images"
    img_out.mkdir(parents=True)
    for im in picked:
        shutil.copy2(Path(images_dir) / Path(im["file_name"]).name, img_out / Path(im["file_name"]).name)
    ids = {im["id"] for im in picked}
    sub = {**gt, "images": picked, "annotations": [a for a in gt["annotations"] if a["image_id"] in ids]}
    coco_out = Path(out_dir) / "subset.json"
    coco_out.write_text(json.dumps(sub))
    print(f"[kit-check] subset: {len(picked)} images from {len({source_of(i['file_name']) for i in picked})} "
          f"sources, {len(sub['annotations'])} boxes")
    return img_out, coco_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("submission", help="submission folder or .zip (what you would upload)")
    ap.add_argument("--images", default=str(ROOT / "data_clean/yolo/images/val"))
    ap.add_argument("--coco", default=str(ROOT / "data_clean/coco/val.json"))
    ap.add_argument("--subset", type=int, default=500, help="images to sample from --images (0 = all)")
    ap.add_argument("--workers", type=int, default=4, help="parallel predict.py workers (server: 4)")
    ap.add_argument("--kit", default=str(ROOT / "Starting Kit"))
    a = ap.parse_args()

    work = Path(tempfile.mkdtemp(prefix="kitcheck-"))
    try:
        (work / "shim").mkdir()
        (work / "shim" / "sitecustomize.py").write_text(SHIM)
        images, coco = Path(a.images), Path(a.coco) if a.coco else None
        if a.subset:
            if coco is None:
                raise SystemExit("--subset needs --coco (or pass --subset 0)")
            images, coco = make_subset(images, coco, a.subset, work / "data")
        env = dict(os.environ, WORKERS=str(a.workers),
                   PYTHONPATH=os.pathsep.join(filter(None, [str(work / "shim"), os.environ.get("PYTHONPATH")])))
        cmd = [sys.executable, str(Path(a.kit) / "check_submission.py"), str(Path(a.submission).resolve()),
               "--images", str(images)] + (["--coco", str(coco)] if coco else [])
        t = time.time()
        rc = subprocess.run(cmd, env=env, cwd=a.kit).returncode
        print(f"[kit-check] check_submission.py exit code {rc}, {time.time() - t:.0f}s")
        sys.exit(rc)
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
