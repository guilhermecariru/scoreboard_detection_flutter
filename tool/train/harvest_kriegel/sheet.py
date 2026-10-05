"""Contact sheet of harvested counters with their labels, for checking the
labels by eye:

    python tool/train/harvest_kriegel/sheet.py <out.npz> <sheet.png> [count] [seed]

Random crops (Y, U, V turned back into colour), 2x, label (P points,
S sets) and frame number above each, numbered for reference.
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from synth_counters import yuv_to_bgr  # noqa: E402


def main():
    d = np.load(sys.argv[1])
    count = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(d["y"]), min(count, len(d["y"])), replace=False)
    tiles = []
    for k, i in enumerate(sorted(idx)):
        im = cv2.resize(yuv_to_bgr(d["x"][i]), (160, 80), interpolation=cv2.INTER_NEAREST)
        t = np.zeros((98, 160, 3), np.uint8)
        t[18:] = im
        fr = d["frame"][i] if "frame" in d.files else -1
        cv2.putText(t, "#%d %s%d f%d" % (k, "PS"[d["role"][i]], d["y"][i], fr), (2, 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
        tiles.append(t)
    while len(tiles) % 6:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]
    cv2.imwrite(sys.argv[2], np.vstack(rows))


if __name__ == "__main__":
    main()
