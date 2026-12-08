"""Run a submission on every frame of a video; write a muted H.264 MP4 with boxes + class/confidence tags,
and downscaled JPEG frames for a Beamer \\animategraphics embed.
usage: python -I video_demo.py <video> <submission dir> <out dir> <slide frames dir> [conf] [workers]"""
import importlib.util
import json
import os
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2

BGR = {"Fire": (40, 80, 235), "Smoke": (230, 150, 40), "Ground vehicle": (60, 190, 60)}  # as demo.py / slides
_model = _mod = None


def _init(sub):
    global _model, _mod
    spec = importlib.util.spec_from_file_location("sub_predict", os.path.join(sub, "predict.py"))
    _mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(_mod)
    _model = _mod.load_model(os.path.join(sub, "model.onnx"))


def _run(job):
    i, rgb = job
    t = time.perf_counter()
    dets = _mod.predict(_model, rgb)
    return i, [d for d in dets if d["score"] >= 0.05], time.perf_counter() - t


def frames(video):
    cap = cv2.VideoCapture(video)
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            return
        yield i, f
        i += 1


def draw(img, dets, conf):
    h = img.shape[0]
    th, fs, ft = max(2, round(4 * h / 1080)), 1.2 * h / 1080, max(1, round(3 * h / 1080))
    keep = sorted((d for d in dets if d["score"] >= conf), key=lambda d: d["score"])
    for d in keep:
        x1, y1, x2, y2 = (int(v) for v in d["box"])
        cv2.rectangle(img, (x1, y1), (x2, y2), BGR[d["label"]], th)
    for d in keep:  # tags after all boxes, so no box line crosses a tag
        x1, y1, x2, y2 = (int(v) for v in d["box"])
        text = f"{d['label']} {d['score']:.2f}"
        (tw, tht), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, ft)
        pad = max(3, round(6 * h / 1080))
        x1 = min(max(x1, 0), img.shape[1] - tw - 2 * pad)
        top = y1 - tht - base - 2 * pad if y1 - tht - base - 2 * pad >= 0 else y1 + th
        cv2.rectangle(img, (x1, top), (x1 + tw + 2 * pad, top + tht + base + 2 * pad), BGR[d["label"]], -1)
        cv2.putText(img, text, (x1 + pad, top + tht + pad), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), ft,
                    cv2.LINE_AA)
    return img


def main():
    video, sub, out, slide_dir = sys.argv[1:5]
    conf = float(sys.argv[5]) if len(sys.argv) > 5 else 0.3
    workers = int(sys.argv[6]) if len(sys.argv) > 6 else 7
    out, slide_dir = Path(out), Path(slide_dir)
    out.mkdir(parents=True, exist_ok=True)
    dets_path = out / "dets.json"

    cap = cv2.VideoCapture(video)
    fps, W, H = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    print(f"{W}x{H} @ {fps:.3f} fps")

    if not dets_path.exists():  # stage 1: inference (cached, so re-drawing never re-runs the model)
        t0, lat, res = time.time(), [], {}
        jobs = ((i, f[:, :, ::-1].copy()) for i, f in frames(video))
        with Pool(workers, initializer=_init, initargs=(sub,)) as pool:
            for i, d, dt in pool.imap(_run, jobs, chunksize=2):
                res[i] = d
                lat.append(dt)
                if len(res) % 50 == 0:
                    print(f"  {len(res)} frames, {len(res) / (time.time() - t0):.1f} fps", flush=True)
        lat.sort()
        print(f"inference: {len(res)} frames in {time.time() - t0:.0f} s; per frame median {lat[len(lat) // 2] * 1e3:.0f} ms "
              f"({workers} processes x 2 threads)")
        dets_path.write_text(json.dumps([res[i] for i in range(len(res))]))
    dets = json.loads(dets_path.read_text())

    # stage 2: draw; full-size muted H.264 MP4 via ffmpeg, plus every 2nd frame at 768x432 for the slide
    mp4 = out / "demo_video.mp4"
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                           "-r", "30000/1001", "-i", "-", "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
                           "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-threads", "4", str(mp4)],
                          stdin=subprocess.PIPE)
    slide_dir.mkdir(parents=True, exist_ok=True)
    for old in slide_dir.glob("f*.jpg"):
        old.unlink()
    n_slide, counts = 0, {}
    for i, f in frames(video):
        img = draw(f, dets[i], conf)
        ff.stdin.write(img.tobytes())
        for d in dets[i]:
            if d["score"] >= conf:
                counts[d["label"]] = counts.get(d["label"], 0) + 1
        if i % 2 == 0:
            small = cv2.resize(img, (768, 432), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(slide_dir / f"f{n_slide}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 78])
            n_slide += 1
    ff.stdin.close()
    ff.wait()
    size = sum(p.stat().st_size for p in slide_dir.glob("f*.jpg"))
    print(f"wrote {mp4} ({mp4.stat().st_size / 1e6:.1f} MB); {n_slide} slide frames f0..f{n_slide - 1}.jpg "
          f"({size / 1e6:.1f} MB) at {fps / 2:.2f} fps")
    print("detections >= conf over all frames:", counts)


if __name__ == "__main__":
    main()
