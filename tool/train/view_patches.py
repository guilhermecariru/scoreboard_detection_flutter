"""Tiles exported patches into one PNG to check them by eye.

    python tool/train/view_patches.py <prefix> <out.png> [columns]
"""
import sys

import numpy as np
from PIL import Image

N = 32
prefix, out = sys.argv[1], sys.argv[2]
cols = int(sys.argv[3]) if len(sys.argv) > 3 else 16
x = np.fromfile(prefix + ".f32", dtype=np.float32).reshape(-1, 2, N, N)
rows = (len(x) + cols - 1) // cols
sheet = np.zeros((rows * (N + 2), cols * (2 * N + 6), 3), dtype=np.uint8)
for i, p in enumerate(x):
    r, c = divmod(i, cols)
    gray = (np.clip(p[0], 0, 1) * 255).astype(np.uint8)
    own = (p[1] * 255).astype(np.uint8)
    y0, x0 = r * (N + 2), c * (2 * N + 6)
    sheet[y0:y0 + N, x0:x0 + N] = gray[..., None]
    sheet[y0:y0 + N, x0 + N + 1:x0 + 2 * N + 1, 1] = own  # mask in green
Image.fromarray(sheet).resize((sheet.shape[1] * 2, sheet.shape[0] * 2), Image.NEAREST).save(out)
print(out, len(x), "patches")
