"""Trains the digit network on candidate patches.

    python tool/train/train_digits.py <out.pt> [--width 32] [--epochs 12]
        [--real-train a,b] [--real-test c,d]

Input: 2 x 32 x 32 patches (tool/export_candidates.dart): channel 0 the
brightness (shape about 1, surroundings about 0), channel 1 the shape's
mask. Output: 11 classes, digits 0-9 and 10 = not a digit.

Data never seen in training is kept apart for every measurement:
- synthetic val/test boards use font families not in the training fonts;
- real sets named with --real-test (whole videos/matches) are only scored.
Model selection uses synthetic val only.
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
DATA = os.path.join(ROOT, ".ml/data")
N = 32


def load_npz(name):
    d = np.load(os.path.join(DATA, name + ".npz"))
    return d["x"], d["y"]


def load_real(name):
    """A labelled real sequence (tool/train/label_sequence_test.dart)."""
    p = np.fromfile(os.path.join(DATA, name + ".f32"), dtype=np.float32).reshape(-1, 2, N, N)
    rows = [l.split("\t") for l in open(os.path.join(DATA, name + ".tsv")).read().splitlines()]
    y = np.array([int(r[2]) for r in rows], dtype=np.int64)
    gray = np.clip((p[:, 0] + 0.5) / 2.0 * 255, 0, 255).astype(np.uint8)
    mask = (p[:, 1] > 0.5).astype(np.uint8) * 255
    return np.stack([gray, mask], axis=1), y


def to_float(x):
    x = x.float()
    return torch.stack([x[:, 0] / 255 * 2 - 0.5, x[:, 1] / 255], dim=1)


def augment(x):
    """Lighting, noise and small misplacement of the cut-out."""
    b = x.shape[0]
    dev = x.device
    gain = torch.empty(b, 1, 1, device=dev).uniform_(0.7, 1.3)
    offset = torch.empty(b, 1, 1, device=dev).uniform_(-0.15, 0.15)
    g = x[:, 0] * gain + offset + torch.randn_like(x[:, 0]) * torch.empty(b, 1, 1, device=dev).uniform_(0, 0.08)
    x = torch.stack([g.clamp(-0.5, 1.5), x[:, 1]], dim=1)
    # Shift by up to 2 px, scale by +-8% (+-12% in width), slant and turn a
    # little (cards hang at angles; outlines are imprecise): one affine grid.
    s = torch.empty(b, device=dev).uniform_(0.92, 1.08)
    sx = s * torch.empty(b, device=dev).uniform_(0.88, 1.12)
    shear = torch.empty(b, device=dev).uniform_(-0.25, 0.25)
    turn = torch.empty(b, device=dev).uniform_(-0.15, 0.15)  # radians
    tx = torch.empty(b, device=dev).uniform_(-2, 2) * 2 / N
    ty = torch.empty(b, device=dev).uniform_(-2, 2) * 2 / N
    cos, sin = torch.cos(turn), torch.sin(turn)
    theta = torch.zeros(b, 2, 3, device=dev)
    theta[:, 0, 0] = sx * cos
    theta[:, 0, 1] = sx * (shear * cos - sin)
    theta[:, 1, 0] = s * sin
    theta[:, 1, 1] = s * (shear * sin + cos)
    theta[:, 0, 2] = tx
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    # Background is 0 in both channels, which is what padding gives.
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


class DigitNet(nn.Module):
    """Three conv stages (32 -> 16 -> 8 -> 4) and a small classifier."""

    def __init__(self, width=32):
        super().__init__()
        w1, w2, w3 = width, width * 2, width * 4

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(),
                nn.MaxPool2d(2))

        self.features = nn.Sequential(block(2, w1), block(w1, w2), block(w2, w3))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(w3 * 16, 128),
                                  nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 11))

    def forward(self, x):
        return self.head(self.features(x))


def macs(width):
    w1, w2, w3 = width, width * 2, width * 4
    return (9 * (2 * w1 + w1 * w1) * 32 * 32 + 9 * (w1 * w2 + w2 * w2) * 16 * 16 +
            9 * (w2 * w3 + w3 * w3) * 8 * 8 + w3 * 16 * 128 + 128 * 11)


@torch.no_grad()
def predict(model, x, dev, batch=4096):
    model.eval()
    out = []
    for i in range(0, len(x), batch):
        xb = to_float(torch.from_numpy(x[i:i + batch]).to(dev))
        out.append(F.softmax(model(xb), dim=1).cpu())
    return torch.cat(out).numpy()


def report(name, probs, y, min_conf=0.0):
    """Digits: read right / read wrong / rejected. Not-digits: rejected /
    taken for a digit."""
    pred = probs.argmax(1)
    conf = probs.max(1)
    pred = np.where((pred < 10) & (conf < min_conf), 10, pred)
    digit = y < 10
    right = (pred == y) & digit
    wrong = (pred != y) & (pred < 10) & digit
    rejected = (pred == 10) & digit
    line = "%-22s digits %6d: right %6.2f%%  wrong %5.2f%%  rejected %5.2f%%" % (
        name, digit.sum(), 100 * right.sum() / max(1, digit.sum()),
        100 * wrong.sum() / max(1, digit.sum()), 100 * rejected.sum() / max(1, digit.sum()))
    if (~digit).sum():
        fp = ((pred < 10) & ~digit).sum()
        line += "  | not-digits %6d: taken for digits %5.2f%%" % ((~digit).sum(), 100 * fp / (~digit).sum())
    print(line)
    return right.sum() / max(1, digit.sum()), wrong.sum() / max(1, digit.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--real-train", default="")
    ap.add_argument("--real-test", default="")
    ap.add_argument("--real-weight", type=int, default=3, help="repeat real data this often")
    args = ap.parse_args()

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(0)
    np.random.seed(0)

    xs, ys = [], []
    x, y = load_npz("synth_train")
    xs.append(x)
    ys.append(y)
    for name in filter(None, args.real_train.split(",")):
        rx, ry = load_real(name)
        print("real train", name, len(ry))
        for _ in range(args.real_weight):
            xs.append(rx)
            ys.append(ry)
    x_train, y_train = np.concatenate(xs), np.concatenate(ys)
    x_val, y_val = load_npz("synth_val")
    counts = np.bincount(y_train, minlength=11)
    print("train patches", len(y_train), "per class", counts.tolist())
    # Balance classes softly: rare digits count more, but not fully.
    weights = torch.tensor((counts.sum() / (11 * np.maximum(counts, 1))) ** 0.5, dtype=torch.float32, device=dev)

    model = DigitNet(args.width).to(dev)
    params = sum(p.numel() for p in model.parameters())
    print("width %d: %d parameters, %.1f M multiply-adds per patch" % (args.width, params, macs(args.width) / 1e6))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=5e-4)
    steps = args.epochs * (len(y_train) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps, pct_start=0.15)

    x_train_t = torch.from_numpy(x_train)
    y_train_t = torch.from_numpy(y_train)
    best = (-1.0, None)
    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        perm = torch.randperm(len(y_train))
        total = 0.0
        for i in range(0, len(perm) - args.batch + 1, args.batch):
            idx = perm[i:i + args.batch]
            xb = augment(to_float(x_train_t[idx].to(dev)))
            yb = y_train_t[idx].to(dev)
            loss = F.cross_entropy(model(xb), yb, weight=weights, label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        probs = predict(model, x_val, dev)
        acc = (probs.argmax(1) == y_val).mean()
        print("epoch %2d  loss %.4f  synth val accuracy %.4f  (%.0fs)" % (
            epoch + 1, total / (len(perm) // args.batch), acc, time.time() - t0), flush=True)
        if acc > best[0]:
            best = (acc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})

    model.load_state_dict(best[1])
    torch.save({"width": args.width, "state": best[1]}, args.out)
    print("\nbest synth val accuracy %.4f, saved %s\n" % (best[0], args.out))
    report("synth val", predict(model, x_val, dev), y_val)
    xt, yt = load_npz("synth_test")
    report("synth test", predict(model, xt, dev), yt)
    for name in filter(None, args.real_test.split(",")):
        rx, ry = load_real(name)
        report(name, predict(model, rx, dev), ry)


if __name__ == "__main__":
    main()
