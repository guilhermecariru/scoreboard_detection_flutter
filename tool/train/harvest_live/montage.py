"""Pages of stills (12 per page, half size, id on each) to survey streams.

    python montage.py <out prefix> <still.png> ...
"""
import os
import sys

import cv2
import numpy as np


def main():
    out, files = sys.argv[1], sys.argv[2:]
    for p in range(0, len(files), 12):
        tiles = []
        for f in files[p:p + 12]:
            im = cv2.resize(cv2.imread(f), (640, 360))
            cv2.putText(im, os.path.basename(f)[:11], (5, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            tiles.append(im)
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite("%s%d.png" % (out, p // 12), np.vstack([np.hstack(tiles[j:j + 4]) for j in range(0, len(tiles), 4)]))


if __name__ == "__main__":
    main()
