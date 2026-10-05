"""Reads the score overlay of a ttcast.tv table tennis livestream, as an
independent record of the score to benchmark the board reader against.

    python tool/train/read_overlay.py shapes <overlay dir> <out dir>
    python tool/train/read_overlay.py read <overlay dir> <labels.json> <out.tsv>

<overlay dir> holds o_<n>.png: the overlay's corner of the video, 560x150
px from (20, 555) of a 1280x720 frame, one per second (ffmpeg fps=1). The
overlay always uses one font in fixed places, so its digits are read by
matching shapes, not by a text recognizer (those miss lone digits):

1. `shapes` cuts every digit out of the score cells, groups identical
   shapes and writes one picture per group (shapes.png) for labelling by
   eye, plus the groups (groups.npz).
2. `read` uses the labels ({"group": "digit", ...}) to read every frame:
   out.tsv has second, game number, team scores, and for both player rows
   sets and points ("" where the overlay is not shown).

Names on the overlay are not used (the user said they may be wrong).
"""
import glob
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

# Cells in the 560x150 crop: (x0, y0, x1, y1).
CELLS = {
    "team_a": (219, 22, 247, 49),
    "game": (281, 24, 299, 46),
    "team_b": (302, 22, 330, 49),
    "sets_a": (444, 60, 473, 88),
    "points_a": (481, 60, 521, 88),
    "sets_b": (444, 97, 473, 126),
    "points_b": (481, 97, 521, 126),
}
GW, GH = 10, 14  # normalized glyph size


def glyphs(img, cell):
    """Bright digit shapes in a cell, left to right, as GW x GH bitmaps."""
    x0, y0, x1, y1 = cell
    a = img[y0:y1, x0:x1].astype(np.float32)
    if a.max() - a.min() < 60:
        return []
    ink = a > (a.max() + np.median(a)) / 2
    # Connected columns of ink: digits are separated by gaps.
    cols = ink.any(axis=0)
    out, x = [], 0
    while x < len(cols):
        if not cols[x]:
            x += 1
            continue
        start = x
        while x < len(cols) and cols[x]:
            x += 1
        part = ink[:, start:x]
        rows = np.nonzero(part.any(axis=1))[0]
        if len(rows) < 6 or x - start < 2:
            continue  # noise
        part = part[rows[0]:rows[-1] + 1]
        g = Image.fromarray(part.astype(np.uint8) * 255).resize((GW, GH), Image.BILINEAR)
        out.append((np.asarray(g) > 127).astype(np.uint8))
    return out


def overlay_shown(img):
    """The overlay's dark panel is there (not a full-screen graphic, not
    hidden between games)."""
    panel = img[50:140, 60:420].astype(np.float32)
    return 20 < panel.mean() < 80 and panel.std() < 60


def shapes(src, out):
    os.makedirs(out, exist_ok=True)
    groups, examples = [], []
    files = sorted(glob.glob(os.path.join(src, "o_*.png")))
    for f in files[::5]:
        img = np.asarray(Image.open(f).convert("L"))
        if not overlay_shown(img):
            continue
        for cell in CELLS.values():
            for g in glyphs(img, cell):
                for k, ref in enumerate(groups):
                    if np.abs(ref.astype(int) - g).sum() <= 8:
                        break
                else:
                    groups.append(g)
                    examples.append((f, g))
    np.savez(os.path.join(out, "groups.npz"), groups=np.array(groups))
    sheet = Image.new("RGB", (60 * 10, 80 * ((len(groups) + 9) // 10)), (40, 40, 40))
    d = ImageDraw.Draw(sheet)
    for k, g in enumerate(groups):
        x, y = (k % 10) * 60, (k // 10) * 80
        sheet.paste(Image.fromarray(g * 255).resize((40, 56), Image.NEAREST), (x + 10, y + 4))
        d.text((x + 10, y + 62), str(k), fill=(255, 255, 0))
    sheet.save(os.path.join(out, "shapes.png"))
    print(len(groups), "shapes")


def read(src, labels_path, out_path):
    groups = np.load(os.path.join(os.path.dirname(labels_path), "groups.npz"))["groups"]
    labels = {int(k): v for k, v in json.load(open(labels_path)).items()}

    def digit(g):
        d = np.abs(groups.astype(int) - g).sum(axis=(1, 2))
        k = int(d.argmin())
        return labels.get(k, "?") if d[k] <= 14 else "?"

    with open(out_path, "w") as f:
        f.write("second\tgame\tteam_a\tteam_b\tsets_a\tpoints_a\tsets_b\tpoints_b\n")
        for path in sorted(glob.glob(os.path.join(src, "o_*.png"))):
            second = int(os.path.basename(path)[2:-4]) - 1  # ffmpeg counts from 1
            img = np.asarray(Image.open(path).convert("L"))
            values = []
            if overlay_shown(img):
                for name, cell in CELLS.items():
                    found = glyphs(img, cell)
                    if name == "game":
                        found = found[-1:]  # the cell also catches "jogo"
                    values.append("".join(digit(g) for g in found))
            else:
                values = [""] * len(CELLS)
            f.write("\t".join([str(second)] + values) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "shapes":
        shapes(sys.argv[2], sys.argv[3])
    else:
        read(sys.argv[2], sys.argv[3], sys.argv[4])
