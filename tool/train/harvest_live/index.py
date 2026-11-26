"""Writes .ml/harvest/live/out/index.tsv: one row per harvested stream with
its physical board (streams of one hall share a board: hold out by board,
not by stream), overlay style, crop counts and the spot check.

    python index.py

Boards are named by hall and maker, set here by hand from the stills.
"""
import collections
import glob
import json
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
L = os.path.join(ROOT, ".ml/harvest/live")

# Physical board per stream (by eye from the stills / board crops).
BOARD = {
    "kFc8F84a-Yk": "ostroda_tibhar",
    "LJmujxJIvZA": "ostroda_tibhar",
    "UHDxH3Cj4GI": "joue_cornilleau_white",
    # 2026-10-17 harvest: one stream per hall; maker where it can be read,
    # else the cards' colour.
    "H4itXuwbnUk": "bietigheim_blue",
    "-cFcCO3UErg": "lemans_tibhar",
    "lcT8mDtiXZY": "hilpoltstein_tibhar",
    "ZgfcllAFTh4": "lugau_white",
    # 2026-10-18 harvest: more Le Mans streams (same hall and board), and
    # Bogoria Grodzisk's hall.
    "Zol6pnfQzSI": "lemans_tibhar",
    "fTKe5pxrN_s": "lemans_tibhar",
    "A-s2r8Q_9eg": "lemans_tibhar",
    "3ahdZ2Q8hIM": "lemans_tibhar",
    "aPu9F5Xk2Wg": "grodzisk_tibhar",
}
DEFAULT_BOARD = "joue_stiga_black"  # every other stream: Joue-les-Tours hall


def main():
    rows = []
    hist = collections.Counter()
    by_board = collections.Counter()
    for p in sorted(glob.glob(os.path.join(L, "out", "*.npz"))):
        sid = os.path.basename(p)[:-4]
        d = np.load(p)
        cfg = json.load(open(os.path.join(L, "refs", sid + ".json")))
        board = BOARD.get(sid, DEFAULT_BOARD)
        n_p, n_s = int((d["role"] == 0).sum()), int((d["role"] == 1).sum())
        hist.update(d["y"].tolist())
        by_board[board] += len(d["y"])
        rows.append([sid, board, cfg["style"], str(len(d["y"])), str(n_p), str(n_s)])
    with open(os.path.join(L, "out", "index.tsv"), "w") as f:
        f.write("stream\tboard\toverlay_style\tcrops\tpoints\tsets\n")
        for r in rows:
            f.write("\t".join(r) + "\n")
    print("streams", len(rows), "crops", sum(int(r[3]) for r in rows))
    print("by board", dict(by_board))
    print("class histogram", dict(sorted(hist.items())))


if __name__ == "__main__":
    main()
