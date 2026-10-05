"""Finds the reader's board thumbnail in screen-recording frames of the app.

    python tool/train/find_thumbnails.py <frames dir> <out dir>

The scanner panel shows the straightened board as a grey picture: the solid
block of grey with picture detail in it (text is thin strokes on black,
buttons are flat). Each
frame's thumbnail is saved as <out dir>/<frame name>.pgm, 200 px tall.
"""
import glob
import os
import sys

import numpy as np
from PIL import Image


def box_mean(mask, r):
    """Mean of `mask` over a (2r+1)^2 window, via summed-area tables."""
    c = np.pad(mask.astype(np.float64), ((r + 1, r), (r + 1, r))).cumsum(0).cumsum(1)
    k = 2 * r + 1
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def find(frame):
    a = np.asarray(frame.convert("RGB")).astype(np.int16)
    grey = (a.max(axis=2) - a.min(axis=2)) < 10  # the thumbnail has no colour
    lum = a.mean(axis=2)
    # A board picture is mostly mid-tones; panel text is mostly black with
    # thin strokes, buttons are flat.
    density = box_mean(grey & (lum > 35) & (lum < 215), 12)
    dense = density > 0.45
    rows = np.nonzero(dense.sum(axis=1) > 60)[0]
    if len(rows) < 40:
        return None
    blocks, cur = [], [rows[0]]
    for y in rows[1:]:
        if y - cur[-1] <= 3:
            cur.append(y)
        else:
            blocks.append(cur)
            cur = [y]
    blocks.append(cur)
    best = None
    for block in blocks:
        if len(block) < 40:
            continue
        y0, y1 = block[0], block[-1]
        cols = np.nonzero(dense[y0:y1 + 1].sum(axis=0) > (y1 - y0) * 0.3)[0]
        if len(cols) < 60:
            continue
        x0, x1 = cols[0], cols[-1]
        region = lum[y0:y1 + 1, x0:x1 + 1]
        if region.std() < 20:
            continue  # flat: a button
        # Grow out to the picture's edge: stop at the black panel.
        nonblack = grey & (lum > 12)
        while y0 > 0 and nonblack[y0 - 1, x0:x1 + 1].mean() > 0.6:
            y0 -= 1
        while y1 < lum.shape[0] - 1 and nonblack[y1 + 1, x0:x1 + 1].mean() > 0.6:
            y1 += 1
        while x0 > 0 and nonblack[y0:y1 + 1, x0 - 1].mean() > 0.6:
            x0 -= 1
        while x1 < lum.shape[1] - 1 and nonblack[y0:y1 + 1, x1 + 1].mean() > 0.6:
            x1 += 1
        area = (y1 - y0) * (x1 - x0)
        if best is None or area > best[0]:
            best = (area, (x0 + 2, y0 + 2, x1 - 1, y1 - 1))
    return best[1] if best else None


def main():
    src, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    found = 0
    files = sorted(glob.glob(os.path.join(src, "*.jpg")))
    for path in files:
        name = os.path.splitext(os.path.basename(path))[0]
        if os.path.exists(os.path.join(out, name + ".pgm")):
            found += 1
            continue
        frame = Image.open(path)
        box = find(frame)
        if box is None:
            continue
        thumb = frame.crop(box).convert("L")
        w = max(1, round(thumb.width * 200 / thumb.height))
        thumb = thumb.resize((w, 200), Image.BILINEAR)
        with open(os.path.join(out, name + ".pgm"), "wb") as f:
            f.write(b"P5\n%d %d\n255\n" % (thumb.width, 200) + thumb.tobytes())
        found += 1
    print("thumbnails:", found, "of", len(files), "frames")


if __name__ == "__main__":
    main()
