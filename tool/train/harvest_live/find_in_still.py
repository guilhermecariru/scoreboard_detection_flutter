"""Finds a known board (a box in another stream's still) in a new still,
over scales, to start a new stream of the same venue's config.

    python find_in_still.py <ref cfg.json> <still.png> [out.png] [x0,y0,x1,y1 search area]

Prints the best box (x0,y0,x1,y1) and its match score; out.png: the
still's area around it, x4, for checking by eye.
"""
import json
import sys

import cv2
import numpy as np


def main():
    cfg = json.load(open(sys.argv[1]))
    x0, y0, x1, y1 = cfg["box"]
    tpl = cv2.imread(cfg["ref"], cv2.IMREAD_GRAYSCALE)[y0:y1, x0:x1].astype(np.float32)
    img = cv2.imread(sys.argv[2], cv2.IMREAD_GRAYSCALE).astype(np.float32)
    ox = oy = 0
    if len(sys.argv) > 4:
        ox, oy, ex, ey = map(int, sys.argv[4].split(","))
        img = img[oy:ey, ox:ex]
    best = (-1, None)
    for s in np.arange(0.6, 1.65, 0.05):
        t = cv2.resize(tpl, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        if t.shape[0] < 10 or t.shape[1] < 10:
            continue
        r = cv2.matchTemplate(img, t, cv2.TM_CCOEFF_NORMED)
        _, q, _, (mx, my) = cv2.minMaxLoc(r)
        if q > best[0]:
            best = (q, (mx, my, mx + t.shape[1], my + t.shape[0]))
    q, (bx0, by0, bx1, by1) = best
    bx0, bx1, by0, by1 = bx0 + ox, bx1 + ox, by0 + oy, by1 + oy
    print("%d,%d,%d,%d %.2f" % (bx0, by0, bx1, by1, q))
    if len(sys.argv) > 3:
        col = cv2.imread(sys.argv[2])
        cv2.rectangle(col, (bx0 - 1, by0 - 1), (bx1, by1), (0, 255, 0), 1)
        cx, cy = (bx0 + bx1) // 2, (by0 + by1) // 2
        a = col[max(0, cy - 50):cy + 50, max(0, cx - 80):cx + 80]
        cv2.imwrite(sys.argv[3], cv2.resize(a, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST))


if __name__ == "__main__":
    main()
