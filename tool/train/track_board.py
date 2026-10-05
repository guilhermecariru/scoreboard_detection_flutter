"""Follows a scoreboard through a video and saves it, straightened the
simple way (cropped and scaled to 200 px tall), frame by frame.

    python tool/train/track_board.py <video> <out dir> <fps> <x0,y0,x1,y1> <ref>

<x0,y0,x1,y1> is the board's outline (pixels) in <ref>, a full-size still
of the video picked by hand where the board is in clear view. The camera is on a
tripod, but it gets nudged: each frame, the board is looked for near its
last place by matching its look in <ref> (housing, cards and digits; the
digits changing barely matters). Where it is hidden (a player in front),
the last place is kept, so every sampled frame is saved and frame names
stay in time order: f_<n>.pgm at <fps> frames per second.

Writes <out dir>/track.tsv: frame, match quality, board box.
"""
import os
import subprocess
import sys

import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
FFMPEG = os.path.join(ROOT, ".ml/venv/lib/python3.12/site-packages/imageio_ffmpeg/binaries/"
                      "ffmpeg-macos-aarch64-v7.1")
H = 200


def video_size(video):
    probe = subprocess.run([FFMPEG, "-i", video], capture_output=True, text=True).stderr
    for token in probe.replace(",", " ").split():
        parts = token.split("x")
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit() and int(parts[0]) > 100:
            return int(parts[0]), int(parts[1])
    raise ValueError("no video size in " + video)


def frames(video, fps):
    w, h = video_size(video)
    cmd = [FFMPEG, "-v", "error", "-i", video,
           "-vf", "fps=%g" % fps, "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    n = w * h
    while True:
        buf = proc.stdout.read(n)
        if len(buf) < n:
            break
        yield np.frombuffer(buf, np.uint8).reshape(h, w)


def main():
    video, out, fps = sys.argv[1], sys.argv[2], float(sys.argv[3])
    x0, y0, x1, y1 = map(int, sys.argv[4].split(","))
    os.makedirs(out, exist_ok=True)
    ref = cv2.imread(sys.argv[5], cv2.IMREAD_GRAYSCALE)
    template = ref[y0:y1, x0:x1].astype(np.float32)
    bw, bh = x1 - x0, y1 - y0
    reach = max(30, int(os.environ.get("REACH", bh)))  # how far the board may move between samples
    offsets = []
    dx = dy = lost = 0
    log = open(os.path.join(out, "track.tsv"), "w")
    matched = 0
    for n, frame in enumerate(frames(video, fps)):
        H_, W_ = frame.shape
        sx0, sy0 = max(0, x0 + dx - reach), max(0, y0 + dy - reach)
        sx1, sy1 = min(W_, x1 + dx + reach), min(H_, y1 + dy + reach)
        area = frame[sy0:sy1, sx0:sx1].astype(np.float32)
        quality = 0.0
        if area.shape[0] > bh and area.shape[1] > bw:
            res = cv2.matchTemplate(area, template, cv2.TM_CCOEFF_NORMED)
            _, quality, _, (mx, my) = cv2.minMaxLoc(res)
            if quality > 0.6:
                matched += 1
                lost = 0
                offsets = (offsets + [(sx0 + mx - x0, sy0 + my - y0)])[-5:]
                dx = int(np.median([o[0] for o in offsets]))
                dy = int(np.median([o[1] for o in offsets]))
            else:
                lost += 1
        if lost >= 5 * fps:
            # Lost for 5 s (the camera panned): look over the whole frame.
            res = cv2.matchTemplate(frame.astype(np.float32), template, cv2.TM_CCOEFF_NORMED)
            _, q, _, (mx, my) = cv2.minMaxLoc(res)
            if q > 0.75:
                dx, dy, offsets, lost = mx - x0, my - y0, [], 0
        log.write("%d\t%.2f\t%d,%d,%d,%d\n" % (n, quality, x0 + dx, y0 + dy, x1 + dx, y1 + dy))
        crop = frame[max(0, y0 + dy):y1 + dy, max(0, x0 + dx):x1 + dx]
        if crop.shape[0] < bh // 2 or crop.shape[1] < bw // 2:
            continue
        w = max(1, round(crop.shape[1] * H / crop.shape[0]))
        crop = cv2.resize(crop, (w, H), interpolation=cv2.INTER_CUBIC)
        with open(os.path.join(out, "f_%05d.pgm" % n), "wb") as f:
            f.write(b"P5\n%d %d\n255\n" % (w, H) + crop.tobytes())
    print("%s: %d frames, board matched in %d" % (os.path.basename(video), n + 1, matched))


if __name__ == "__main__":
    main()
