"""How diverse two counter datasets are, on samples of the same size.

    python tool/train/dataset_diversity.py --a '.ml/counters/v1/train_*.npz'
        --b '.ml/counters/v2/train_*.npz' [--real '.ml/counters/real_test/*.npz']
        [--teacher .ml/models/counters/pod_runs/teacher.pt] [--n 3000] [--per-class 100]

Each dataset is described by the same number of crops drawn at random, in
four ways:
- structure: histograms of edge directions on a 4 x 8 grid of the
  brightness (layout, strokes, hands, segments; blind to colour);
- colour: a histogram of the crop's colours (U, V);
- pixels: the crop at 10 x 20;
- teacher: the archived teacher's pooled last layer (what a reader sees;
  it learned from the first generator's data, which favours that set).

For each description:
- Vendi score (Friedman and Dieng, 2023) with a Gaussian kernel: the
  effective number of different crops in the sample. The kernel's width
  is the median distance between crops of both sets pooled, so both sets
  are measured with the same ruler.
- The same within each number (0-30, --per-class crops each), averaged:
  how many different looks one number has.
- Coverage of real crops (Naeem et al., 2020): the share of real crops
  with a synthetic crop closer than their 5th nearest real neighbour.

The ratio b / a of each score is printed. Scores depend on the sample
size and the descriptions, so only compare numbers from the same run.
"""
import argparse
import glob
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_counters import load_model, to_input  # noqa: E402


def files(pattern):
    out = []
    for p in filter(None, pattern.split(",")):
        out += sorted(glob.glob(p))
    return [p for p in out if not p.endswith(".tmp.npz")]


def sample(pattern, n, rng, per_class):
    """n crops at random, and per_class crops of each number 0-30, from a
    random subset of the shards big enough for both."""
    paths = files(pattern)
    rng.shuffle(paths)
    xs, ys, have = [], [], 0
    for p in paths:
        d = np.load(p)
        xs.append(d["x"])
        ys.append(d["y"])
        have += len(ys[-1])
        if have >= max(4 * n, 31 * per_class * 6):
            break
    x, y = np.concatenate(xs), np.concatenate(ys)
    idx = rng.choice(len(y), min(n, len(y)), replace=False)
    classes = {}
    for c in range(31):
        k = np.nonzero(y == c)[0]
        if len(k) >= per_class:
            classes[c] = x[rng.choice(k, per_class, replace=False)]
    return x[idx], y[idx], classes, len(paths)


def structure(x):
    """Edge-direction histograms (9 directions, weighted by strength) on a
    4 x 8 grid of the brightness, each normalised."""
    y = x[:, 0].astype(np.float32)
    gx = np.zeros_like(y)
    gy = np.zeros_like(y)
    gx[:, :, 1:-1] = y[:, :, 2:] - y[:, :, :-2]
    gy[:, 1:-1] = y[:, 2:] - y[:, :-2]
    mag = np.hypot(gx, gy)
    ang = (np.arctan2(gy, gx) % np.pi) / np.pi * 9
    b = np.minimum(ang.astype(int), 8)
    n = len(x)
    out = np.zeros((n, 4, 8, 9), np.float32)
    cell_y, cell_x = np.arange(40) // 10, np.arange(80) // 10
    for k in range(9):
        m = mag * (b == k)
        out[..., k] = m.reshape(n, 4, 10, 8, 10).sum(axis=(2, 4))
    out = out.reshape(n, -1)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-6)


def colours(x):
    """Square root of the crop's 8 x 8 histogram of U and V."""
    u = (x[:, 1].astype(np.int32) * 8 // 256).reshape(len(x), -1)
    v = (x[:, 2].astype(np.int32) * 8 // 256).reshape(len(x), -1)
    out = np.zeros((len(x), 64), np.float32)
    np.add.at(out, (np.repeat(np.arange(len(x)), u.shape[1]), (u * 8 + v).ravel()), 1)
    return np.sqrt(out / u.shape[1])


def pixels(x):
    t = torch.from_numpy(x).float()
    t = torch.stack([t[:, 0] / 255, (t[:, 1] - 128) / 128, (t[:, 2] - 128) / 128], 1)
    return F.avg_pool2d(t, 4).flatten(1).numpy()


@torch.no_grad()
def teacher_features(model, x, dev, batch=256):
    out = []
    for i in range(0, len(x), batch):
        f = model.features(to_input(torch.from_numpy(x[i:i + batch]).to(dev)))
        out.append(F.adaptive_avg_pool2d(f, 1).flatten(1).float().cpu())
    return torch.cat(out).numpy()


def sq_dists(a, b):
    a, b = torch.from_numpy(a).double(), torch.from_numpy(b).double()
    return torch.cdist(a, b).pow(2).numpy()


def vendi(f, sigma):
    """Vendi score with the Gaussian kernel exp(-d^2 / 2 sigma^2)."""
    k = np.exp(-sq_dists(f, f) / (2 * sigma ** 2))
    lam = np.linalg.eigvalsh(k / len(f))
    lam = lam[lam > 1e-12]
    lam = lam / lam.sum()
    return float(np.exp(-(lam * np.log(lam)).sum()))


def coverage(real, synth, k=5):
    radius = np.sqrt(np.sort(sq_dists(real, real), axis=1)[:, k])
    nearest = np.sqrt(sq_dists(real, synth).min(axis=1))
    return float((nearest < radius).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--real", default=".ml/counters/real_test/*.npz")
    ap.add_argument("--teacher", default=".ml/models/counters/pod_runs/teacher.pt")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--per-class", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(2)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = load_model(args.teacher, dev)
    describe = {"structure": structure, "colour": colours, "pixels": pixels,
                "teacher": lambda x: teacher_features(model, x, dev)}
    sets = {}
    for name, pattern in (("a", args.a), ("b", args.b)):
        x, y, classes, shards = sample(pattern, args.n, np.random.default_rng(args.seed), args.per_class)
        sets[name] = {"x": x, "y": y, "classes": classes, "shards": shards}
    real = None
    if files(args.real):
        real = np.concatenate([np.load(p)["x"] for p in files(args.real)])
        real = real[np.random.default_rng(1).choice(len(real), min(3000, len(real)), replace=False)]
    rows = {"a": {}, "b": {}}
    for name in ("a", "b"):
        s = sets[name]
        rows[name].update({"shards read": s["shards"], "crops": len(s["y"]),
                           "unreadable share": float((s["y"] == 40).mean()),
                           "numbers present": int(len(np.unique(s["y"][s["y"] != 40]))),
                           "numbers with %d crops" % args.per_class: len(s["classes"])})
    for kind, f in describe.items():
        fa, fb = f(sets["a"]["x"]), f(sets["b"]["x"])
        pool = np.concatenate([fa, fb])
        pick = np.random.default_rng(2).choice(len(pool), min(2000, len(pool)), replace=False)
        d = sq_dists(pool[pick], pool[pick])
        sigma = float(np.sqrt(np.median(d[np.triu_indices(len(pick), 1)])))
        fr = f(real) if real is not None else None
        for name, fx in (("a", fa), ("b", fb)):
            rows[name]["vendi %s" % kind] = vendi(fx, sigma)
            within = [vendi(f(xc), sigma) for xc in sets[name]["classes"].values()]
            rows[name]["within-number vendi %s" % kind] = float(np.mean(within)) if within else float("nan")
            if fr is not None:
                rows[name]["real coverage %s" % kind] = coverage(fr, fx)
        print("done:", kind, flush=True)
    print("\n%-32s %10s %10s %7s" % ("", "a", "b", "b / a"))
    for k in rows["a"]:
        a, b = rows["a"][k], rows["b"][k]
        ratio = "%7.2f" % (b / a) if isinstance(a, float) and a else ""
        print("%-32s %10.4g %10.4g %s" % (k, a, b, ratio))
    print("\na: %s\nb: %s" % (args.a, args.b))


if __name__ == "__main__":
    main()
