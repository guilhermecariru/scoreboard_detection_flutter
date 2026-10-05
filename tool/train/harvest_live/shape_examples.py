"""For each glyph group of a style, finds a cell where it occurs in a scan
and pastes that cell (x4) with the group number, to label groups by eye.

    python shape_examples.py <cells.npz> <cfg.json> <out.png> [groups,...]
"""
import json
import sys

import cv2
import numpy as np

from overlay import ORDER, find_cells, glyphs, load_style


def main():
    cfg = json.load(open(sys.argv[2]))
    data = dict(np.load(sys.argv[1]))
    groups, _ = load_style(cfg["style"])
    want = set(map(int, sys.argv[4].split(","))) if len(sys.argv) > 4 else set(range(len(groups)))
    found = {}
    for i in range(len(data["n"])):
        cells = find_cells(data["region"][i], cfg)
        if cells is None:
            continue
        for name in ORDER:
            cell = cells[name]
            for g in glyphs(cell) or []:
                d = np.abs(groups.astype(int) - g).sum(axis=(1, 2))
                k = int(d.argmin())
                if k in want and k not in found and d[k] == 0:
                    found[k] = cell
        if len(found) == len(want):
            break
    tiles = []
    for k in sorted(found):
        c = cv2.resize(found[k][..., ::-1], None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
        t = np.full((c.shape[0] + 20, max(c.shape[1], 60), 3), 40, np.uint8)
        t[:c.shape[0], :c.shape[1]] = c
        cv2.putText(t, str(k), (3, t.shape[0] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        tiles.append(t)
    h = max(t.shape[0] for t in tiles)
    w = max(t.shape[1] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, w - t.shape[1] + 4, cv2.BORDER_CONSTANT, value=(0, 0, 0)) for t in tiles]
    rows = [np.hstack(tiles[i:i + 8] + [np.zeros_like(tiles[0])] * (8 - len(tiles[i:i + 8]))) for i in range(0, len(tiles), 8)]
    cv2.imwrite(sys.argv[3], np.vstack(rows))
    print("examples:", sorted(found), "missing:", sorted(want - set(found)))


if __name__ == "__main__":
    main()
