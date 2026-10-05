"""Checks a stream's config on a still: finds the overlay cells as
overlay.py does, prints their glyph counts, draws them and the board box.

    python check_cfg.py <cfg.json> <out.png> [still.png]
"""
import json
import sys

import cv2

from overlay import ORDER, find_cells, glyphs


def main():
    cfg = json.load(open(sys.argv[1]))
    img = cv2.imread(sys.argv[3] if len(sys.argv) > 3 else cfg["ref"])
    rx0, ry0, rx1, ry1 = cfg["region"]
    region = img[ry0:ry1, rx0:rx1, ::-1]
    cells = find_cells(region, cfg)
    if cells is None:
        print("overlay not found")
    else:
        for name in ORDER:
            print(name, cells[name].shape, "glyphs", len(glyphs(cells[name]) or []))
    cv2.rectangle(img, (rx0, ry0), (rx1 - 1, ry1 - 1), (255, 0, 255), 1)
    x0, y0, x1, y1 = cfg["box"]
    cv2.rectangle(img, (x0 - 1, y0 - 1), (x1, y1), (0, 0, 255), 1)
    cv2.imwrite(sys.argv[2], img)


if __name__ == "__main__":
    main()
