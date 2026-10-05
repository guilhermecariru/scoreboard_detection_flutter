"""Contact sheet of random labelled counters from a harvest npz, for
checking labels by eye.

    python sheet.py <in.npz> <out.png> [count] [seed] [P|S]

Each tile: the crop (YUV -> colour, x2) with "value role frame" under it.
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from synth_counters import yuv_to_bgr  # noqa: E402


def main():
    path, out = sys.argv[1], sys.argv[2]
    count = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    d = np.load(path)
    rng = np.random.default_rng(seed)
    pool = np.arange(len(d["y"]))
    if len(sys.argv) > 5:  # only one role: P or S
        pool = pool[d["role"] == (0 if sys.argv[5] == "P" else 1)]
    pick = rng.choice(pool, size=min(count, len(pool)), replace=False)
    cols = int(os.environ.get("COLS", 6))
    sc = int(os.environ.get("SCALE", 2))
    tw, th = 80 * sc, 40 * sc + 18
    sheet = np.full((th * ((len(pick) + cols - 1) // cols), tw * cols, 3), 40, np.uint8)
    for j, i in enumerate(sorted(pick)):
        img = cv2.resize(yuv_to_bgr(d["x"][i]), (tw, 40 * sc), interpolation=cv2.INTER_NEAREST)
        x, y = (j % cols) * tw, (j // cols) * th
        sheet[y:y + 40 * sc, x:x + tw] = img
        sheet[y:y + 4, x + tw // 2 - 1:x + tw // 2 + 1] = (0, 255, 0)  # the crop's centre
        frame = int(d["frame"][i]) if "frame" in d else -1
        side = ("L" if d["side"][i] == 0 else "R") if "side" in d else ""
        txt = "%d %s%s %d #%d" % (d["y"][i], "P" if d["role"][i] == 0 else "S", side, frame, j)
        cv2.putText(sheet, txt, (x + 3, y + 40 * sc + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    cv2.imwrite(out, sheet)
    print(out, len(pick))


if __name__ == "__main__":
    main()
