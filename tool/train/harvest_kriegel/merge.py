"""Merges the per-video harvests into one file and prints what is in it:

    python tool/train/harvest_kriegel/merge.py [out.npz]

Reads .ml/harvest/kriegel/out/<id>.npz (verified counters) and writes
x, y, role, frame, slot, video (index into ids), ids to <out.npz>
(default .ml/harvest/kriegel/kriegel_counters.npz). Prints counts per
video and per value and role.
"""
import collections
import glob
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
K = os.path.join(ROOT, ".ml/harvest/kriegel")
HELD_OUT = {"PK1UiwEmrgc", "UofYbd1f5Xw", "-6OLhz2Vejs", "OHl1gkNJPMI"}


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(K, "kriegel_counters.npz")
    parts = {k: [] for k in ("x", "y", "role", "frame", "slot", "video")}
    ids = []
    for path in sorted(glob.glob(os.path.join(K, "out", "*.npz"))):
        vid = os.path.basename(path)[:-4]
        assert vid not in HELD_OUT, vid
        d = np.load(path)
        if len(d["y"]) == 0:
            continue
        for k in ("x", "y", "role", "frame", "slot"):
            parts[k].append(d[k])
        parts["video"].append(np.full(len(d["y"]), len(ids), np.int32))
        ids.append(vid)
        print("%s %d" % (vid, len(d["y"])))
    if not ids:
        print("nothing harvested")
        return
    merged = {k: np.concatenate(v) for k, v in parts.items()}
    np.savez_compressed(out, ids=np.array(ids), **merged)
    y, role = merged["y"], merged["role"]
    print("videos %d, counters %d (points %d, sets %d)" % (len(ids), len(y), (role == 0).sum(), (role == 1).sum()))
    for r, name in ((0, "points"), (1, "sets")):
        c = collections.Counter(y[role == r].tolist())
        print(name, " ".join("%d:%d" % (v, c[v]) for v in sorted(c)))


if __name__ == "__main__":
    main()
