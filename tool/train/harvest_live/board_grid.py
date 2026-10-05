"""Draws a few tracked board crops of a scan, enlarged, with a grid in
fractions of the box (every 0.05, labelled every 0.1), to mark where the
counters are (layout.json: cx, cy, h as fractions of box width / height).

    python board_grid.py <work dir> <out.png> [frame,...]
"""
import sys

import cv2
import numpy as np


def main():
    work, out = sys.argv[1], sys.argv[2]
    d = dict(np.load(work + "/colour.npz"))
    n = list(map(int, d["n"]))
    pick = list(map(int, sys.argv[3].split(","))) if len(sys.argv) > 3 else n[::max(1, len(n) // 4)][:4]
    tiles = []
    for f in pick:
        if f not in n:
            continue
        im = d["x"][n.index(f)][..., ::-1]
        s = 400 / im.shape[0]
        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        H, W = im.shape[:2]
        for k in range(1, 20):
            c = (0, 255, 255) if k % 2 else (255, 0, 255)
            cv2.line(im, (int(W * k / 20), 0), (int(W * k / 20), H), c, 1)
            cv2.line(im, (0, int(H * k / 20)), (W, int(H * k / 20)), c, 1)
            if k % 2 == 0:
                cv2.putText(im, "%.1f" % (k / 20), (int(W * k / 20) + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1)
                cv2.putText(im, "%.1f" % (k / 20), (2, int(H * k / 20) - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1)
        cv2.putText(im, str(f), (5, H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        tiles.append(im)
    cv2.imwrite(out, np.hstack(tiles))


if __name__ == "__main__":
    main()
