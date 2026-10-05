"""Board crops of a scan with their overlay record (pa pb sa sb), x6, to
see which counter is which.

    python boards_rec.py <work dir> <out.png> [count]
"""
import sys

import cv2
import numpy as np


def main():
    W, out = sys.argv[1], sys.argv[2]
    k = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    d = dict(np.load(W + "/colour.npz"))
    n = list(map(int, d["n"]))
    rec = {int(l.split()[0]): l.split()[1:] for l in open(W + "/record.tsv")}
    fr = [f for f in n if f in rec]
    fr = fr[::max(1, len(fr) // k)][:k]
    tiles = []
    for f in fr:
        im = cv2.resize(d["x"][n.index(f)][..., ::-1], None, fx=6, fy=6, interpolation=cv2.INTER_CUBIC)
        cv2.putText(im, " ".join(rec[f]), (3, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        tiles.append(im)
    half = (len(tiles) + 1) // 2
    while len(tiles) < 2 * half:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(out, np.vstack([np.hstack(tiles[:half]), np.hstack(tiles[half:])]))


if __name__ == "__main__":
    main()
