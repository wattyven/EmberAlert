"""Side-by-side demo video: run A (pseudo-labelled vehicles) vs run B (original labels, final model), from the
per-frame detections video_demo.py saved (<out dir>/dets.json). Writes a muted H.264 MP4 with a header per run
(public score + per-clip stats, the better run's number in green) and an optional footer note, plus every 2nd
frame (no footer) as JPEGs for a Beamer \\animategraphics embed.
usage: python compare_video.py <video> <dets A.json> <dets B.json> <out.mp4> <slide frames dir>
           [--conf 0.3] [--stats carframes,carsperframe,fireframes] [--foot "line 1" --foot "line 2"]
           [--public-a 0.465 --public-b 0.509] [--title-a "..." --title-b "..."]
e.g. the Fort McMurray dashcam demo: --stats carframes and two --foot lines on the leaderboard gap."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from video_demo import BGR, frames  # noqa: E402

PW, GAP = 956, 8                     # panel width: 2 x 956 + 8 = 1920; panel height follows the video's aspect
HEAD, FOOT_LINE = 92, 38
WHITE, INK, GREY = (255, 255, 255), (40, 40, 40), (110, 110, 110)
GOOD, BAD = (60, 150, 60), (60, 60, 200)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw(img, dets, conf, k=1.45):
    """Boxes and tags sized for a ~540 px high panel (k scales them up so they read at slide size)."""
    th, fs, ft = 3, 0.6 * k, 2
    keep = sorted((d for d in dets if d["score"] >= conf), key=lambda d: d["score"])
    for d in keep:
        x1, y1, x2, y2 = (int(v) for v in d["box"])
        cv2.rectangle(img, (x1, y1), (x2, y2), BGR[d["label"]], th)
    for d in keep:
        x1, y1, x2, y2 = (int(v) for v in d["box"])
        text = f"{d['label']} {d['score']:.2f}"
        (tw, tht), base = cv2.getTextSize(text, FONT, fs, ft)
        pad = 4
        x1 = min(max(x1, 0), img.shape[1] - tw - 2 * pad)
        top = y1 - tht - base - 2 * pad if y1 - tht - base - 2 * pad >= 0 else y1 + th
        cv2.rectangle(img, (x1, top), (x1 + tw + 2 * pad, top + tht + base + 2 * pad), BGR[d["label"]], -1)
        cv2.putText(img, text, (x1 + pad, top + tht + pad), FONT, fs, WHITE, ft, cv2.LINE_AA)
    return img


def text(img, s, x, y, fs, color, ft=2):
    cv2.putText(img, s, (x, y), FONT, fs, color, ft, cv2.LINE_AA)
    return cv2.getTextSize(s, FONT, fs, ft)[0][0]


def header(title, parts):
    """title on line 1; line 2 = list of (text, colour) segments."""
    h = np.full((HEAD, PW, 3), 255, np.uint8)
    text(h, title, 12, 36, 0.95, INK, 2)
    x = 12
    for s, c in parts:
        x += text(h, s, x, 76, 0.78, c, 2)
    if x > PW - 6:
        print(f"WARNING: header line 2 of '{title}' is {x} px wide (> {PW})")
    return h


def footer(lines, width):
    f = np.full((FOOT_LINE * len(lines) + 20, width, 3), 255, np.uint8)
    for k, s in enumerate(lines):
        w = text(f, s, 12, 36 + FOOT_LINE * k, 0.8, INK if k == 0 else GREY, 2)
        if w > width - 24:
            print(f"WARNING: footer line {k + 1} is {w} px wide (> {width - 24})")
    return f


def stats(d, conf):
    """Per-clip numbers for the header: {key: (label, value, text)}."""
    n = len(d)
    has = lambda f, lab: any(x["label"] == lab and x["score"] >= conf for x in f)  # noqa: E731
    car_frames = sum(has(f, "Ground vehicle") for f in d)
    cars = sum(x["label"] == "Ground vehicle" and x["score"] >= conf for f in d for x in f) / n
    fire_frames = sum(has(f, "Fire") for f in d)
    return {"carframes": ("cars found in ", car_frames, f"{car_frames} / {n} frames"),
            "carsperframe": ("cars per frame ", cars, f"{cars:.1f}"),
            "fireframes": ("fire found in ", fire_frames, f"{fire_frames} / {n} frames")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video"), ap.add_argument("dets_a"), ap.add_argument("dets_b")
    ap.add_argument("out_mp4"), ap.add_argument("slide_dir")
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--stats", default="carframes")
    ap.add_argument("--foot", action="append", default=[])
    ap.add_argument("--public-a", default="0.465")
    ap.add_argument("--public-b", default="0.509")
    ap.add_argument("--title-a", default="Run A: + pseudo-labelled vehicles")
    ap.add_argument("--title-b", default="Run B: original labels (final model)")
    a = ap.parse_args()
    da, db = json.loads(Path(a.dets_a).read_text()), json.loads(Path(a.dets_b).read_text())
    sa, sb = stats(da, a.conf), stats(db, a.conf)
    pa_, pb_ = float(a.public_a), float(a.public_b)
    col = lambda x, y: GOOD if x > y else BAD if x < y else GREY  # noqa: E731
    parts_a, parts_b = [(f"public {a.public_a}", col(pa_, pb_))], [(f"public {a.public_b}", col(pb_, pa_))]
    for key in a.stats.split(","):
        (lab, va, ta), (_, vb, tb) = sa[key], sb[key]
        parts_a += [("  |  " + lab, GREY), (ta, col(va, vb))]
        parts_b += [("  |  " + lab, GREY), (tb, col(vb, va))]
    ha = header(a.title_a, parts_a)
    hb = header(a.title_b, parts_b)
    top = np.hstack([ha, np.full((HEAD, GAP, 3), 255, np.uint8), hb])

    cap = cv2.VideoCapture(a.video)
    vw, vh, fps = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT), cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    PH = int(round(PW * vh / vw / 2)) * 2                 # even, for yuv420p
    W = 2 * PW + GAP
    foot = footer(a.foot, W) if a.foot else np.zeros((0, W, 3), np.uint8)
    H = HEAD + PH + foot.shape[0]
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                           "-r", f"{fps:.5f}", "-i", "-", "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
                           "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-threads", "4", a.out_mp4],
                          stdin=subprocess.PIPE)
    slide_dir = Path(a.slide_dir)
    slide_dir.mkdir(parents=True, exist_ok=True)
    for old in slide_dir.glob("f*.jpg"):
        old.unlink()
    s = PW / vw
    scale = lambda d: [dict(x, box=[v * s for v in x["box"]]) for x in d]  # noqa: E731
    n_slide = 0
    for i, f in frames(a.video):
        small = cv2.resize(f, (PW, PH), interpolation=cv2.INTER_AREA)
        pa, pb = draw(small.copy(), scale(da[i]), a.conf), draw(small.copy(), scale(db[i]), a.conf)
        mid = np.hstack([pa, np.full((PH, GAP, 3), 255, np.uint8), pb])
        ff.stdin.write(np.vstack([top, mid, foot]).tobytes())
        if i % 2 == 0:
            sl = cv2.resize(np.vstack([top, mid]), (1280, round(1280 * (HEAD + PH) / W)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(slide_dir / f"f{n_slide}.jpg"), sl, [cv2.IMWRITE_JPEG_QUALITY, 80])
            n_slide += 1
    ff.stdin.close()
    ff.wait()
    size = sum(p.stat().st_size for p in slide_dir.glob("f*.jpg"))
    print(f"wrote {a.out_mp4} ({Path(a.out_mp4).stat().st_size / 1e6:.1f} MB, {W}x{H}); {n_slide} slide frames "
          f"({size / 1e6:.1f} MB) at {fps / 2:.2f} fps")
    for key in a.stats.split(","):
        print(f"{key}: A {sa[key][2]}, B {sb[key][2]}")


if __name__ == "__main__":
    main()
