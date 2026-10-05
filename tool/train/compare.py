"""Compares the digit network with the template classifier on the same
shapes, all from data the network never trained on.

    python tool/train/compare.py <model.pt> [real set names...]

For digits: read right / read wrong / not read. For shapes that are not
digits (synthetic boards only; real labels have none): taken for a digit.
A wrong digit is the costly error (the validator has to catch it); a digit
not read only delays an update.
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from train_digits import DATA, DigitNet, load_real, predict  # noqa: E402


def line(name, pred, y):
    digit = y < 10
    n, m = digit.sum(), (~digit).sum()
    right = ((pred == y) & digit).sum()
    wrong = ((pred != y) & (pred >= 0) & (pred < 10) & digit).sum()
    out = "  %-26s right %6.2f%%  wrong %5.2f%% (%4d)  not read %5.2f%%" % (
        name, 100 * right / n, 100 * wrong / n, wrong, 100 * (n - right - wrong) / n)
    if m:
        fp = ((pred >= 0) & (pred < 10) & ~digit).sum()
        out += "  | non-digits taken for digits %5.2f%% (%d)" % (100 * fp / m, fp)
    print(out)


def compare(title, probs, y, tpl):
    print("%s: %d digits%s" % (title, (y < 10).sum(),
                               ", %d non-digits" % (y == 10).sum() if (y == 10).any() else ""))
    line("templates (strict)", tpl[:, 0].astype(np.int64), y)
    line("templates (at counters)", tpl[:, 1].astype(np.int64), y)
    net = probs.argmax(1)
    line("network", net, y)
    for c in (0.7, 0.9):
        line("network, sure >= %.1f" % c, np.where(probs.max(1) >= c, net, -1), y)
    print()


def main():
    ckpt = torch.load(sys.argv[1], map_location="cpu")
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = DigitNet(ckpt["width"]).to(dev)
    model.load_state_dict(ckpt["state"])
    for split in ("val", "test"):
        d = np.load(os.path.join(DATA, "synth_%s.npz" % split))
        compare("synthetic %s (unseen fonts)" % split, predict(model, d["x"], dev), d["y"], d["tpl"])
    for name in sys.argv[2:]:
        x, y = load_real(name)
        rows = [l.split("\t") for l in open(os.path.join(DATA, name + ".tsv")).read().splitlines()]
        tpl = np.array([[int(r[8]), int(r[9])] for r in rows])
        compare(name, predict(model, x, dev), y, tpl)


if __name__ == "__main__":
    main()
