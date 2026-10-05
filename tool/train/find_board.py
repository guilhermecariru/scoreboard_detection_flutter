"""Finds a known kind of scoreboard in a video, for harvesting training
data without marking every video by hand.

    python tool/train/find_board.py <video> <templates dir> <ref.png out>

Looks at 20 frames spread over the video for any of the template boards
(PNG cut-outs of boards marked by hand), at sizes from half to 1.8x, by
normalised cross-correlation. Only close matches count (0.78: a real
board scores 0.8-0.9, a banner that merely looks alike 0.7-0.77), and a
board counts as found when at least two frames agree on where it is. Prints "x0,y0,x1,y1 score" and saves the
best-matching frame as <ref.png out> (the tracker's reference), or prints
"none".
"""
import glob
import os
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from track_board import FFMPEG, video_size  # noqa: E402

SCALES = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.15, 1.3, 1.5, 1.8]


def duration(video):
    probe = subprocess.run([FFMPEG, "-i", video], capture_output=True, text=True).stderr
    for line in probe.splitlines():
        if "Duration:" in line:
            h, m, s = line.split("Duration:")[1].split(",")[0].strip().split(":")
            return int(h) * 3600 + int(m) * 60 + float(s)
    return 0


def frame_at(video, t, w, h):
    raw = subprocess.run([FFMPEG, "-v", "error", "-ss", str(t), "-i", video, "-frames:v", "1",
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(h, w, 3) if len(raw) == w * h * 3 else None


def best_match(gray, templates):
    """(score, x0, y0, x1, y1) of the best template match in a frame."""
    small = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    best = (-1, 0, 0, 0, 0)
    for t in templates:
        for s in SCALES:
            tw, th = int(t.shape[1] * s * 0.5), int(t.shape[0] * s * 0.5)
            if tw < 12 or th < 8 or tw >= small.shape[1] or th >= small.shape[0]:
                continue
            tt = cv2.resize(t, (tw, th), interpolation=cv2.INTER_AREA)
            res = cv2.matchTemplate(small, tt, cv2.TM_CCOEFF_NORMED)
            _, score, _, (x, y) = cv2.minMaxLoc(res)
            if score > best[0]:
                best = (score, 2 * x, 2 * y, 2 * (x + tw), 2 * (y + th))
    return best


def main():
    video, tdir, ref_out = sys.argv[1:4]
    templates = [cv2.imread(p, cv2.IMREAD_GRAYSCALE) for p in sorted(glob.glob(os.path.join(tdir, "*.png")))]
    w, h = video_size(video)
    dur = duration(video)
    found = []
    for k in range(20):
        t = dur * (0.05 + 0.9 * k / 19)
        frame = frame_at(video, t, w, h)
        if frame is None:
            continue
        score, x0, y0, x1, y1 = best_match(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), templates)
        if score >= 0.78:
            found.append((score, (x0, y0, x1, y1), frame))
    # Frames agreeing on the place (centres within half a board height).
    best_group = []
    for score, box, frame in found:
        cx, cy, bh = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, box[3] - box[1]
        group = [f for f in found if abs((f[1][0] + f[1][2]) / 2 - cx) < bh / 2
                 and abs((f[1][1] + f[1][3]) / 2 - cy) < bh / 2]
        if len(group) > len(best_group):
            best_group = group
    if len(best_group) < 2:
        print("none")
        return
    score, box, frame = max(best_group, key=lambda f: f[0])
    cv2.imwrite(ref_out, frame)
    print("%d,%d,%d,%d %.2f" % (*box, score))


if __name__ == "__main__":
    main()
