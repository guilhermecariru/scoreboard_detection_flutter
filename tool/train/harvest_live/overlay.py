"""Reads a livestream's score overlay from the overlay region cut by
scan.py, by matching the overlay font's digit shapes (one font), labelled
once per broadcaster.

    python overlay.py shapes <cells.npz> <cfg.json> <out dir>
        cuts the digits of every cell, groups identical shapes, adds new
        ones to the style's groups.npz and draws them (shapes.png, numbered)
        for labelling by eye into the style's labels.json {"group": "digit"
        or "x" for not a digit}.
    python overlay.py read <cells.npz> <cfg.json> <record.tsv>
        record.tsv: frame, A points, B points, A sets, B sets, only frames
        where the overlay is shown and every digit is known.

The cells are found in each frame, as the overlay's width follows the
players' names: the sets column is a run of columns of the sets cells'
colour ("sets_bg"), directly followed by a run of the points cells' colour
("points_bg"); each is split into the two players' rows. No such pair: the
overlay is not shown. (The team score column has the sets' colour too, but
no points column right after it.)
"""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
STYLES = os.path.join(ROOT, ".ml/harvest/live/styles")
GW, GH = 10, 14
ORDER = ["points_a", "points_b", "sets_a", "sets_b"]


def gray(rgb):
    return rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114


def runs(mask, min_len):
    out, x = [], 0
    while x < len(mask):
        if not mask[x]:
            x += 1
            continue
        s = x
        while x < len(mask) and mask[x]:
            x += 1
        if x - s >= min_len:
            out.append((s, x))
    return out


def closed(mask, width=9):
    """Gaps narrower than width filled (a digit's stroke across a cell)."""
    k = np.ones(width)
    grown = np.convolve(mask.astype(float), k, "same") > 0
    return np.convolve((~grown).astype(float), k, "same") == 0


def fixed_cells(region, cfg):
    """Cells at fixed places ("cells": {name: frame box}), for overlays
    whose sets and points columns share one colour. Shown when each cell's
    background is one of its role's colours ("bg": {"sets": [[r,g,b], ..],
    "points": [..]}) and the "probe" box (a plain part of the panel:
    [x0, y0, x1, y1, [r, g, b]]) is that colour and even."""
    rx, ry = cfg["region"][:2]
    tol = cfg.get("tol", 40)
    if "probe" in cfg:
        x0, y0, x1, y1, col = cfg["probe"]
        p = region[y0 - ry:y1 - ry, x0 - rx:x1 - rx].reshape(-1, 3).astype(np.float32)
        if np.abs(p.mean(axis=0) - col).max() > tol or p.std(axis=0).max() > 14:
            return None
    cells = {}
    for name, (x0, y0, x1, y1) in cfg["cells"].items():
        c = region[y0 - ry:y1 - ry, x0 - rx:x1 - rx]
        med = np.median(c.reshape(-1, 3), axis=0)
        if not any(np.abs(med - np.array(b)).max() < tol for b in cfg["bg"][name.split("_")[0]]):
            return None
        cells[name] = c
    return cells


def games_cells(region, cfg):
    """Overlays listing every game's score ("games": {"rows": [[y0, y1] x2],
    "sets_x": [x0, x1], "games_x": [[x0, x1], ...], "sets_bg": [r,g,b],
    "games_bg": [r,g,b]}): cells sets_a/b and g<k>_a/b, or None when not
    shown (a cell's background is not its colour)."""
    g = cfg["games"]
    rx, ry = cfg["region"][:2]
    tol = cfg.get("tol", 40)
    cells = {}
    for tag, (y0, y1) in zip("ab", g["rows"]):
        boxes = [("sets_" + tag, g["sets_x"], g["sets_bg"])] + [
            ("g%d_%s" % (k, tag), x, g["games_bg"]) for k, x in enumerate(g["games_x"])]
        for name, (x0, x1), bg in boxes:
            c = region[y0 - ry:y1 - ry, x0 - rx:x1 - rx]
            if (np.abs(c.astype(np.int16) - np.array(bg)).max(axis=2) < tol).mean() < 0.5:
                return None
            cells[name] = c
    return cells


def find_cells(region, cfg):
    """{name: cell RGB} or None when the overlay is not shown. The players'
    rows are fixed ("rows", frame y ranges); the columns are found."""
    if "games" in cfg:
        return games_cells(region, cfg)
    if "cells" in cfg:
        return fixed_cells(region, cfg)
    r = region.astype(np.int16)
    tol = cfg.get("tol", 40)
    ry = cfg["region"][1]
    rows = [(y0 - ry, y1 - ry) for y0, y1 in cfg["rows"]]
    band = np.concatenate([r[y0:y1] for y0, y1 in rows])
    sbg = np.array(cfg["sets_bg"]).reshape(-1, 3)  # one colour or several
    ms = np.zeros(band.shape[:2], bool)
    for col in sbg:
        ms |= np.abs(band - col).max(axis=2) < tol
    mp = np.abs(band - np.array(cfg["points_bg"])).max(axis=2) < tol
    sets_cols = runs(closed(ms.mean(axis=0) > 0.5), cfg.get("sets_w", 14))
    pts_cols = runs(closed(mp.mean(axis=0) > 0.5), cfg.get("points_w", 20))
    for s0, s1 in sets_cols:
        nxt = [p for p in pts_cols if 0 <= p[0] - s1 <= 6]
        if not nxt:
            continue
        p0, p1 = nxt[0]
        p1 = min(p1, p0 + cfg.get("points_max", 10**6))  # the panel's dark goes on
        cells = {}
        for tag, (y0, y1) in zip("ab", rows):
            cells["sets_" + tag] = region[y0:y1, s0 + 1:s1 - 1]
            cells["points_" + tag] = region[y0:y1, p0 + 1:p1 - 1]
        # Each cell on its own must show its colour (not just the band).
        def shows(k, c):
            cols = np.array(cfg[k.split("_")[0] + "_bg"]).reshape(-1, 3)
            return max((np.abs(c.astype(np.int16) - col).max(axis=2) < tol).mean() for col in cols) > 0.5
        if all(shows(k, c) for k, c in cells.items()):
            return cells
    return None


def glyphs(cell):
    g = gray(cell.astype(np.float32))
    bgv = np.median(g)
    diff = np.abs(g - bgv)
    if diff.max() < 50:
        return []
    ink = diff > max(35, diff.max() / 2)
    cols = ink.any(axis=0)
    out = []
    for start, x in runs(cols, 1):
        part = ink[:, start:x]
        if start == 0 or x == len(cols):
            rows_ = np.nonzero(part.any(axis=1))[0]
            if x - start <= 3 or rows_[-1] - rows_[0] + 1 >= 0.9 * ink.shape[0]:
                continue  # a separator line at the cell's edge
            return None  # cut by the cell's edge: the overlay is moving
        rows = np.nonzero(part.any(axis=1))[0]
        if len(rows) < 0.4 * ink.shape[0] or part.sum() < 8:
            continue  # noise
        part = part[rows[0]:rows[-1] + 1]
        im = Image.fromarray(part.astype(np.uint8) * 255).resize((GW, GH), Image.BILINEAR)
        out.append((np.asarray(im) > 127).astype(np.uint8))
    return out


def load_style(style):
    path = os.path.join(STYLES, style)
    if not os.path.exists(os.path.join(path, "groups.npz")):
        return np.zeros((0, GH, GW), np.uint8), {}
    groups = np.load(os.path.join(path, "groups.npz"))["groups"]
    lp = os.path.join(path, "labels.json")
    labels = json.load(open(lp)) if os.path.exists(lp) else {}
    return groups, {int(k): v for k, v in labels.items()}


def shapes(cells_path, cfg_path, out):
    cfg = json.load(open(cfg_path))
    data = dict(np.load(cells_path))
    os.makedirs(out, exist_ok=True)
    groups, labels = load_style(cfg["style"])
    groups = list(groups)
    first_new = len(groups)
    shown = 0
    for i in range(len(data["n"])):
        cells = find_cells(data["region"][i], cfg)
        if cells is None:
            continue
        shown += 1
        for name in cells:
            for g in glyphs(cells[name]) or []:
                d = [np.abs(r.astype(int) - g).sum() for r in groups]
                if d and min(d) <= 8:
                    continue
                groups.append(g)
    new = list(range(first_new, len(groups)))
    style_dir = os.path.join(STYLES, cfg["style"])
    os.makedirs(style_dir, exist_ok=True)
    np.savez(os.path.join(style_dir, "groups.npz"), groups=np.array(groups))
    sheet = Image.new("RGB", (60 * 10, 80 * max(1, (len(new) + 9) // 10)), (40, 40, 40))
    d = ImageDraw.Draw(sheet)
    for j, k in enumerate(new):
        x, y = (j % 10) * 60, (j // 10) * 80
        sheet.paste(Image.fromarray(groups[k] * 255).resize((40, 56), Image.NEAREST), (x + 10, y + 4))
        d.text((x + 10, y + 62), str(k), fill=(255, 255, 0))
    sheet.save(os.path.join(out, "shapes.png"))
    print("%d new shapes; overlay shown in %d of %d frames; labelled before: %d -> %s" % (
        len(new), shown, len(data["n"]), len(labels), style_dir))


def read(cells_path, cfg_path, out_path):
    cfg = json.load(open(cfg_path))
    data = dict(np.load(cells_path))
    groups, labels = load_style(cfg["style"])
    gi = groups.astype(int)
    unknown = shown = rows = 0
    with open(out_path, "w") as f:
        for i, n in enumerate(data["n"]):
            cells = find_cells(data["region"][i], cfg)
            if cells is None:
                continue
            shown += 1

            def cell_text(name):
                text = ""
                found = glyphs(cells[name])
                if found is None:
                    return None
                for g in found:
                    d = np.abs(gi - g).sum(axis=(1, 2))
                    k = int(d.argmin())
                    lab = labels.get(k)
                    if d[k] > 12 or lab is None or lab == "x":
                        return None
                    # The best other digit must be clearly worse.
                    other = [d[j] for j in range(len(d)) if labels.get(j) not in (lab, None, "x")]
                    if other and min(other) - d[k] < cfg.get("margin", 6):
                        return None
                    text += lab
                return text or None

            if "games" in cfg and cfg["games"].get("derive_sets"):
                # Only played games are listed (the sets cell is not kept
                # up): the current game is the last filled column, sets
                # are counted from the finished games before it.
                ng = len(cfg["games"]["games_x"])
                cols, ok = [], True
                for j in range(ng):
                    pair = []
                    for t in "ab":
                        found = glyphs(cells["g%d_%s" % (j, t)])
                        pair.append("" if found == [] else cell_text("g%d_%s" % (j, t)))
                    if None in pair:
                        ok = False
                        break
                    cols.append(pair)
                filled = [j for j, (a, b) in enumerate(cols or []) if a or b]
                if not ok or not filled or filled != list(range(len(filled))) \
                        or "" in cols[filled[-1]]:
                    unknown += 1
                    continue
                sa_n = sb_n = 0
                for a, b in cols[:len(filled) - 1]:
                    a, b = int(a or -1), int(b or -1)
                    if max(a, b) < 11 or abs(a - b) < 2:
                        ok = False
                    sa_n, sb_n = sa_n + (a > b), sb_n + (b > a)
                if not ok:
                    unknown += 1
                    continue
                values = cols[filled[-1]] + [str(sa_n), str(sb_n)]
            elif "games" in cfg:
                # The current game's column: sets played so far. Columns
                # after it must read 0 (else the reading is not trusted).
                sa_t, sb_t = cell_text("sets_a"), cell_text("sets_b")
                ng = len(cfg["games"]["games_x"])
                if sa_t is None or sb_t is None or int(sa_t) + int(sb_t) >= ng:
                    unknown += 1
                    continue
                k = int(sa_t) + int(sb_t)
                vals = [cell_text("g%d_%s" % (k, t)) for t in "ab"]
                later = [cell_text("g%d_%s" % (j, t)) for j in range(k + 1, ng) for t in "ab"]
                if None in vals or any(v not in ("0", "00") for v in later):
                    unknown += 1
                    continue
                values = vals + [sa_t, sb_t]
            else:
                values = []
                for name in ORDER:
                    text = cell_text(name)
                    if not text:
                        break
                    values.append(text)
            if len(values) < 4:
                unknown += 1
                continue
            pa, pb, sa, sb = (int(v) for v in values)
            if pa > 40 or pb > 40 or sa > 4 or sb > 4:
                unknown += 1
                continue
            f.write("%d\t%d\t%d\t%d\t%d\n" % (n, pa, pb, sa, sb))
            rows += 1
    print("record rows: %d, overlay shown in %d of %d key frames, unread %d" % (
        rows, shown, len(data["n"]), unknown))


if __name__ == "__main__":
    if sys.argv[1] == "shapes":
        shapes(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        read(sys.argv[2], sys.argv[3], sys.argv[4])
