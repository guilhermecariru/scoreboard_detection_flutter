"""Cuts the labelled counters in colour, as tool/train/colour_counters.py
does, but from the board boxes scan.py kept (no second decoding pass).

    python colour.py <work dir> <counters.tsv> <out.npz>

out.npz: x (N, 3, 40, 80) uint8 YUV, y value, role (0 points, 1 sets) as
colour_counters.py, plus frame and chunk (source) per crop for checking.
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from colour_counters import yuv  # noqa: E402
from synth_counters import counter_crop  # noqa: E402


def main():
    work, counters, out = sys.argv[1:4]
    col = dict(np.load(os.path.join(work, "colour.npz")))
    index = {int(n): i for i, n in enumerate(col["n"])}
    xs, ys, roles, frames, sources = [], [], [], [], []
    cache = {}
    for line in open(counters):
        r = line.rstrip("\n").split("\t")
        n = int(r[1])
        if n not in index:
            continue
        if n not in cache:
            crop = col["x"][index[n]]
            bw = max(1, round(crop.shape[1] * 200 / crop.shape[0]))
            board = cv2.resize(crop, (bw, 200), interpolation=cv2.INTER_CUBIC)
            cache = {n: (bw, yuv(board))}
        bw, planes = cache[n]
        cx, cy, ch = float(r[4]), float(r[5]), float(r[6])
        xs.append(np.stack([counter_crop(p, cx * bw, cy * 200, ch * 200) for p in planes]))
        ys.append(int(r[3]))
        roles.append(0 if r[2] == "points" else 1)
        frames.append(n)
        sources.append(r[0])
    np.savez_compressed(out, x=np.array(xs, np.uint8).reshape(-1, 3, 40, 80),
                        y=np.array(ys, np.int64), role=np.array(roles, np.int8),
                        frame=np.array(frames, np.int32), source=np.array(sources))
    print(os.path.basename(out), "colour counters:", len(ys))


if __name__ == "__main__":
    main()
