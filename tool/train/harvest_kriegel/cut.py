"""Cuts the labelled counters in colour, as tool/train/colour_counters.py
does, but from one_pass.py's board cut-outs (boards.npz) instead of
decoding the video again:

    python tool/train/harvest_kriegel/cut.py <boards.npz> <counters.tsv> <out.npz>

Writes x (uint8, 3 x 40 x 80: Y, U, V), y (the number), role (0 points,
1 sets), frame (frame number at 1 fps), slot (the counter's
centre x on the board, in % of its width).
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from colour_counters import yuv  # noqa: E402
from synth_counters import counter_crop  # noqa: E402


def main():
    boards_path, counters_path, out = sys.argv[1:4]
    boards = np.load(boards_path)
    xs, ys, roles, frames, slots = [], [], [], [], []
    cache = {}
    for line in open(counters_path):
        r = line.rstrip("\n").split("\t")
        n, role, value, cx, cy, ch = int(r[1]), r[2], int(r[3]), float(r[4]), float(r[5]), float(r[6])
        key = "f%05d" % n
        if key not in boards.files:
            continue
        if n not in cache:
            crop = boards[key]
            bw = max(1, round(crop.shape[1] * 200 / crop.shape[0]))
            cache = {n: (bw, yuv(cv2.resize(crop, (bw, 200), interpolation=cv2.INTER_CUBIC)))}
        bw, planes = cache[n]
        xs.append(np.stack([counter_crop(p, cx * bw, cy * 200, ch * 200) for p in planes]))
        ys.append(value)
        roles.append(0 if role == "points" else 1)
        frames.append(n)
        slots.append(round(cx * 100))
    np.savez_compressed(out, x=np.array(xs, np.uint8).reshape(-1, 3, 40, 80), y=np.array(ys, np.int64),
                        role=np.array(roles, np.int8), frame=np.array(frames, np.int32),
                        slot=np.array(slots, np.int32))
    print(os.path.basename(out), "colour counters:", len(ys))


if __name__ == "__main__":
    main()
