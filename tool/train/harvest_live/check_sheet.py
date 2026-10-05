"""Spot-check sheet: random labelled counters of a stream, each shown as
the crop the network gets AND the whole tracked board with the cut
outlined, so the label can be judged without guessing which counter the
crop is centred on.

    python check_sheet.py <id> <out.png> [count] [seed]

Tiles are numbered; under each: value, role (P/S), side (L/R), frame.
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from synth_counters import yuv_to_bgr  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))


def main():
    sid, out = sys.argv[1], sys.argv[2]
    count = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    d = np.load(os.path.join(ROOT, ".ml/harvest/live/out", sid + ".npz"))
    col = dict(np.load(os.path.join(ROOT, ".ml/harvest/live/tmp", sid, "colour.npz")))
    index = {int(n): i for i, n in enumerate(col["n"])}
    rng = np.random.default_rng(seed)
    pick = sorted(rng.choice(len(d["y"]), size=min(count, len(d["y"])), replace=False))
    tiles = []
    for j, i in enumerate(pick):
        crop = cv2.resize(yuv_to_bgr(d["x"][i]), (160, 80), interpolation=cv2.INTER_NEAREST)
        board = col["x"][index[int(d["frame"][i])]][..., ::-1].copy()
        s = 120 / board.shape[0]
        board = cv2.resize(board, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        H, W = board.shape[:2]
        if "where" in d:
            cx, cy, h = d["where"][i]
            x0, x1 = int((cx * W) - 1.5 * h * H), int((cx * W) + 1.5 * h * H)
            y0, y1 = int(cy * H - 0.75 * h * H), int(cy * H + 0.75 * h * H)
            cv2.rectangle(board, (x0, y0), (x1, y1), (0, 255, 0), 1)
            cv2.line(board, (int(cx * W), y0), (int(cx * W), y0 + 4), (0, 255, 255), 2)
        t = np.full((140, 160 + W + 6, 3), 40, np.uint8)
        t[:80, :160] = crop
        t[:H, 166:166 + W] = board
        txt = "#%d  %d %s%s  f%d" % (j, d["y"][i], "PS"[d["role"][i]], "LR"[d["side"][i]] if "side" in d else "",
                                    d["frame"][i])
        cv2.putText(t, txt, (3, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        tiles.append(t)
    w = max(t.shape[1] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, 4, 0, w - t.shape[1] + 4, cv2.BORDER_CONSTANT, value=(0, 0, 0)) for t in tiles]
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(out, np.vstack([np.hstack(tiles[k:k + 3]) for k in range(0, len(tiles), 3)]))
    print(out, len(pick))


if __name__ == "__main__":
    main()
