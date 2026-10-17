"""Panels for the phone pipeline's ABM readings (Mac copy) in seconds the
dataset left out: whole frame, zoom on the board, the phone's crops.

    python phone_panels.py <out dir> <n wrong seconds> <n right seconds>
"""
import collections
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from panels import FFMPEG, fit, hstack, name, rgb, text, video_frame, vstack  # noqa: E402

ROOT = "/Users/gcs/Desktop/ScoreBoard detection module"
S = os.path.dirname(os.path.abspath(__file__))
U = 40
VIDEO = "/Users/gcs/Downloads/ABM-CFEA.mp4"


def main():
    out, n_bad, n_good = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    os.makedirs(out, exist_ok=True)
    m = np.load(os.path.join(S, "macphone.npz"))
    q = np.load(os.path.join(S, "macphone_quality.npy"))
    a = np.load(os.path.join(ROOT, ".ml/counters/real_test/abm.npz"))
    in_ds = set(a["frame"].tolist())
    track = {}
    for line in open(os.path.join(ROOT, ".ml/abm/seq/track.tsv")):
        n, qq, box = line.rstrip("\n").split("\t")
        track[int(n)] = (float(qq), tuple(map(int, box.split(","))))
    by_sec = collections.defaultdict(list)
    for i, f in enumerate(m["frame"]):
        if int(f) not in in_ds:
            by_sec[int(f)].append(i)
    bad = [s for s, ii in by_sec.items() if any(m["pred"][i] != m["y"][i] for i in ii)]
    good = [s for s, ii in by_sec.items() if all(m["pred"][i] == m["y"][i] for i in ii)]
    rng = np.random.default_rng(0)
    pick = sorted(rng.choice(bad, min(n_bad, len(bad)), replace=False).tolist()) + \
        sorted(rng.choice(good, min(n_good, len(good)), replace=False).tolist())
    rows = ["second\tkind\ttrack_quality\treadings\timage"]
    for s in pick:
        ii = by_sec[s]
        kind = "has_error" if s in bad else "all_right"
        img = video_frame(VIDEO, s)
        qq, (x0, y0, x1, y1) = track[s]
        parts = []
        title = np.full((44, 1000, 3), 40, np.uint8)
        text(title, "ABM phone pipeline  second %d  tracker match %.2f" % (s, qq), (8, 28), 0.7)
        parts.append(title)
        whole = img.copy()
        cv2.rectangle(whole, (x0, y0), (x1, y1), (0, 255, 255), 2)
        whole = fit(whole, w=640)
        text(whole, "whole frame; yellow box = where the board tracker put the board", (6, 20), 0.5)
        bw, bh = x1 - x0, y1 - y0
        X0, Y0 = max(0, x0 - 2 * bw), max(0, y0 - 3 * bh)
        X1, Y1 = min(img.shape[1], x1 + 2 * bw), min(img.shape[0], y1 + 3 * bh)
        zoom = img[Y0:Y1, X0:X1].copy()
        cv2.rectangle(zoom, (x0 - X0, y0 - Y0), (x1 - X0, y1 - Y0), (0, 255, 255), 1)
        zoom = fit(zoom, h=360)
        text(zoom, "zoom around the box", (6, 20), 0.5)
        parts.append(hstack([whole, zoom]))
        crops = []
        for i in sorted(ii, key=lambda i: m["side"][i]):
            c = cv2.resize(rgb(m["x"][i]), (320, 160), interpolation=cv2.INTER_NEAREST)
            cap = np.full((46, 320, 3), 40, np.uint8)
            ok = m["pred"][i] == m["y"][i]
            text(cap, "%s points: label %s" % ("left" if m["side"][i] == 0 else "right", name(m["y"][i])), (4, 18), 0.5)
            text(cap, "model %s (%.2f) %s" % (name(m["pred"][i]), m["conf"][i], "OK" if ok else "WRONG"), (4, 40), 0.5,
                 (150, 255, 150) if ok else (120, 120, 255))
            crops.append(np.vstack([c, cap]))
        parts.append(hstack(crops))
        panel = vstack(parts, 1000)
        fn = os.path.join(out, "s%05d.png" % s)
        cv2.imwrite(fn, panel)
        rows.append("\t".join([str(s), kind, "%.2f" % qq,
                               " ".join("%s:%s>%s" % ("L" if m["side"][i] == 0 else "R", name(m["y"][i]), name(m["pred"][i]))
                                        for i in ii), fn]))
    open(os.path.join(out, "index.tsv"), "w").write("\n".join(rows) + "\n")
    print(len(pick), "panels")


if __name__ == "__main__":
    main()
