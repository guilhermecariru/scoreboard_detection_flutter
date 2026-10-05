"""Totals over the harvested streams: crops per stream, per role, and the
class histogram (counter values).

    python summary.py [out dir]
"""
import collections
import glob
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, ".ml/harvest/live/out")
    total = collections.Counter()
    roles = collections.Counter()
    n_all = 0
    for p in sorted(glob.glob(os.path.join(out, "*.npz"))):
        d = np.load(p)
        y, r = d["y"], d["role"]
        n_all += len(y)
        total.update(y.tolist())
        roles.update(r.tolist())
        print("%-14s %5d crops (points %d, sets %d)" % (
            os.path.basename(p)[:-4], len(y), (r == 0).sum(), (r == 1).sum()))
    print("total %d crops: points %d, sets %d" % (n_all, roles[0], roles[1]))
    print("class histogram:", dict(sorted(total.items())))


if __name__ == "__main__":
    main()
