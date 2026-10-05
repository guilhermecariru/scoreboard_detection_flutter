"""Builds the synthetic part of the training data, end to end.

    python tool/train/make_synth_dataset.py <split> <boards> <workers>

1. Draws <boards> synthetic boards (synth_boards.py) in parallel.
2. Exports every candidate shape with the app's own finder
   (tool/export_candidates.dart), so patches are exactly what the app sees.
3. Labels each candidate against the drawn digits: the digit it matches
   (box overlap >= 0.5, same colour scheme), "not a digit" (10) when it
   matches no digit of its colour scheme (a card around a digit, a small
   piece of a digit or digits merged into one shape are not digits),
   skipped when ambiguous (nearly a digit, overlap 0.3-0.5, or a digit
   marked as mostly hidden).

Writes .ml/data/synth_<split>.npz: x (uint8 patches, 2 x 32 x 32: channel 0
is the brightness mapped from [-0.5, 1.5] to 0..255, channel 1 the shape's
mask) and y (labels).
"""
import json
import os
import subprocess
import sys
from multiprocessing import Pool

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
DATA = os.path.join(ROOT, ".ml/data")
N = 32


def draw(args):
    out, count, split, seed = args
    subprocess.run([sys.executable, os.path.join(ROOT, "tool/train/synth_boards.py"),
                    out, str(count), split, str(seed)], check=True,
                   stdout=subprocess.DEVNULL)


def export(args):
    listfile, prefix = args
    subprocess.run(["dart", os.path.join(ROOT, "tool/export_candidates.dart"),
                    listfile, prefix], check=True, cwd=ROOT,
                   stdout=subprocess.DEVNULL)


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    if inter == 0:
        return 0.0
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return inter / (area(a) + area(b) - inter)


def main():
    split, boards, workers = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    work = os.path.join(DATA, "synth_" + split)
    os.makedirs(work, exist_ok=True)
    per = boards // workers
    seed0 = {"train": 1000, "val": 2000, "test": 3000}[split]
    dirs = [os.path.join(work, "w%d" % w) for w in range(workers)]
    with Pool(workers) as pool:
        pool.map(draw, [(d, per, split, seed0 + w) for w, d in enumerate(dirs)])
        jobs = []
        for d in dirs:
            names = [json.loads(l)["image"] for l in open(os.path.join(d, "labels.jsonl"))]
            with open(d + ".list", "w") as f:
                f.write("\n".join(os.path.join(d, n + ".pgm") for n in names))
            jobs.append((d + ".list", d + "_cands"))
        pool.map(export, jobs)

    xs, ys, tpl = [], [], []
    for d in dirs:
        labels = [json.loads(l) for l in open(os.path.join(d, "labels.jsonl"))]
        patches = np.fromfile(d + "_cands.f32", dtype=np.float32).reshape(-1, 2, N, N)
        rows = [l.split("\t") for l in open(d + "_cands.tsv").read().splitlines()]
        for p, row in zip(patches, rows):
            img, bright = int(row[0]), row[1] == "1"
            left, top, w, h = map(int, row[2:6])
            box = (left, top, left + w, top + h)
            label, skip = 10, False
            for dg in labels[img]["digits"]:
                if dg["bright"] != bright:
                    # A shape of the other colour scheme around a digit is
                    # its card (or a strip of it): not a digit.
                    continue
                o = iou(box, dg["box"])
                if o >= 0.5:
                    if dg.get("ignore"):
                        skip = True
                    else:
                        label = dg["digit"]
                    break
                if o > 0.3 or (o > 0.05 and dg.get("ignore")):
                    # Nearly the digit (cut a little short or long), or a
                    # mostly hidden one: neither right nor wrong to read.
                    skip = True
                # Less overlap is a piece of a digit, or digits merged into
                # one shape: not a digit, and must not be read as one.
            if skip:
                continue
            gray = np.clip((p[0] + 0.5) / 2.0 * 255, 0, 255).astype(np.uint8)
            mask = (p[1] > 0.5).astype(np.uint8) * 255
            xs.append(np.stack([gray, mask]))
            ys.append(label)
            tpl.append([int(row[8]), int(row[9])])
    x, y = np.stack(xs), np.array(ys, dtype=np.int64)
    # What the template classifier reads (strict, lenient; -1 = nothing).
    tpl = np.array(tpl, dtype=np.int8)
    np.savez_compressed(os.path.join(DATA, "synth_%s.npz" % split), x=x, y=y, tpl=tpl)
    counts = np.bincount(y, minlength=11)
    print(split, "patches:", len(y), "per class 0-9 + not-digit:", counts.tolist())


if __name__ == "__main__":
    main()
