"""Shows random patches per label, to check labels by eye.

    python tool/train/label_sheet.py <prefix> <out.png> [per class]
"""
import random
import sys

import numpy as np
from PIL import Image, ImageDraw

N = 32
prefix, out = sys.argv[1], sys.argv[2]
per = int(sys.argv[3]) if len(sys.argv) > 3 else 16
x = np.fromfile(prefix + ".f32", dtype=np.float32).reshape(-1, 2, N, N)
y = [int(l.split("\t")[2]) for l in open(prefix + ".tsv").read().splitlines()]
rng = random.Random(1)
S = 2 * N
sheet = Image.new("L", ((per + 1) * (S + 2), 11 * (S + 2)), 60)
d = ImageDraw.Draw(sheet)
for label in range(11):
    idx = [i for i, v in enumerate(y) if v == label]
    d.text((4, label * (S + 2) + S // 2 - 6), "T/x" if label == 10 else str(label), fill=255)
    for k, i in enumerate(rng.sample(idx, min(per, len(idx)))):
        g = (np.clip(x[i, 0], 0, 1) * 255).astype(np.uint8)
        sheet.paste(Image.fromarray(g).resize((S, S), Image.NEAREST), ((k + 1) * (S + 2), label * (S + 2)))
sheet.save(out)
print(out)
