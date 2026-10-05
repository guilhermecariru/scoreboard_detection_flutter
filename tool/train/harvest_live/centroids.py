"""Where the counters' ink is on a scan's board crops (median over frames):
red/coloured set cards and bright points digits, per half of the board,
to check the layout's centres. Prints fractions of the box.

    python centroids.py <work dir> [y max fraction]
"""
import sys

import numpy as np


def main():
    d = dict(np.load(sys.argv[1] + "/colour.npz"))
    ymax = float(sys.argv[2]) if len(sys.argv) > 2 else 0.65
    x = d["x"].astype(np.int16)
    n, H, W, _ = x.shape
    yy, xx = np.mgrid[0:H, 0:W]
    band = yy < ymax * H
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    red = (r > 110) & (r > g + 50) & band
    white = (r > 150) & (g > 150) & (b > 150) & band
    for name, m in (("red", red), ("white", white)):
        for half, sel in (("left", xx < W / 2), ("right", xx >= W / 2)):
            mm = m & sel
            cnt = mm.sum(axis=(1, 2))
            ok = cnt > 5
            if ok.sum() < 10:
                print(name, half, "none")
                continue
            cx = ((mm * xx).sum(axis=(1, 2))[ok] / cnt[ok]) / W
            cy = ((mm * yy).sum(axis=(1, 2))[ok] / cnt[ok]) / H
            ys = [np.nonzero(f.any(axis=1))[0] for f in mm[ok][:200]]
            hs = [(v[-1] - v[0] + 1) / H for v in ys if len(v)]
            print("%s %s: cx %.3f cy %.3f h %.3f (%d frames)" % (name, half, np.median(cx), np.median(cy), np.median(hs), ok.sum()))


if __name__ == "__main__":
    main()
