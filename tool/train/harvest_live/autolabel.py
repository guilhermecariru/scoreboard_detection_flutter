"""Proposes labels for a style's new glyph groups from the groups already
labelled (nearest shape, only when clearly nearer one digit than any
other), and draws them for review by eye.

    python autolabel.py <style> <review.png> [--write]

With --write the proposals are added to the style's labels.json (after
checking the review sheet).
"""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

from overlay import STYLES, load_style


def main():
    style, review = sys.argv[1], sys.argv[2]
    groups, labels = load_style(style)
    g = groups.astype(int)
    known = [k for k, v in labels.items() if v != "x"]
    proposals = {}
    for k in range(len(groups)):
        if k in labels:
            continue
        d = np.abs(g[known] - g[k]).sum(axis=(1, 2))
        order = np.argsort(d)
        best = known[order[0]]
        lab = labels[best]
        other = [d[j] for j in range(len(known)) if labels[known[j]] != lab]
        if d[order[0]] <= 22 and (not other or min(other) - d[order[0]] >= 8):
            proposals[k] = lab
        else:
            proposals[k] = "?"
    todo = sorted(proposals)
    sheet = Image.new("RGB", (60 * 12, 80 * max(1, (len(todo) + 11) // 12)), (40, 40, 40))
    dr = ImageDraw.Draw(sheet)
    for j, k in enumerate(todo):
        x, y = (j % 12) * 60, (j // 12) * 80
        sheet.paste(Image.fromarray(groups[k] * 255).resize((40, 56), Image.NEAREST), (x + 10, y + 4))
        dr.text((x + 6, y + 62), "%d:%s" % (k, proposals[k]), fill=(255, 255, 0) if proposals[k] != "?" else (255, 80, 80))
    sheet.save(review)
    print("proposed", sum(v != "?" for v in proposals.values()), "unsure", sum(v == "?" for v in proposals.values()))
    if "--write" in sys.argv:
        for k, v in proposals.items():
            if v != "?":
                labels[k] = v
        json.dump({str(k): v for k, v in sorted(labels.items())},
                  open(os.path.join(STYLES, style, "labels.json"), "w"), indent=0)


if __name__ == "__main__":
    main()
