"""Median of a scan's overlay region over the frames where the board was
matched (the main camera, when the score graphic is usually up), enlarged
with a pixel grid in frame coordinates, to mark the overlay's cells.

    python overlay_median.py <work dir> <out.png> [scale]
"""
import sys

import cv2
import numpy as np


def main():
    work, out = sys.argv[1], sys.argv[2]
    s = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    cells = dict(np.load(work + "/cells.npz"))
    matched = set(int(n) for n in np.load(work + "/colour.npz")["n"])
    sel = [i for i, n in enumerate(cells["n"]) if int(n) in matched]
    med = np.median(cells["region"][sel[::3]], axis=0).astype(np.uint8)[..., ::-1]
    import json, os
    cfg = json.load(open(os.path.join(os.path.dirname(__file__), "../../../.ml/harvest/live/refs",
                                      os.path.basename(work.rstrip("/")) + ".json")))
    rx, ry = cfg["region"][:2]
    img = cv2.resize(med, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
    H, W = img.shape[:2]
    for x in range((rx // 10 + 1) * 10, rx + W // s, 10):
        X = (x - rx) * s
        cv2.line(img, (X, 0), (X, H), (255, 0, 255) if x % 50 == 0 else (255, 255, 0), 1)
        if x % 50 == 0:
            cv2.putText(img, str(x), (X + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1)
    for y in range((ry // 10 + 1) * 10, ry + H // s, 10):
        Y = (y - ry) * s
        cv2.line(img, (0, Y), (W, Y), (255, 0, 255) if y % 50 == 0 else (255, 255, 0), 1)
        if y % 50 == 0:
            cv2.putText(img, str(y), (2, Y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1)
    cv2.imwrite(out, img)


if __name__ == "__main__":
    main()
