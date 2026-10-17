"""Error breakdown of saved probabilities (eval_tflite.py output)."""
import collections
import glob
import os
import sys

import numpy as np

U = 40
S = os.path.dirname(os.path.abspath(__file__))


def name(c):
    return "U" if c == U else str(c)


def summary(tag, probs, y, washed=None, role=None, frame=None):
    pred = probs.argmax(1)
    conf = probs.max(1)
    readable = y != U
    n = readable.sum()
    print("\n=== %s: %d crops, %d readable, %d unreadable" % (tag, len(y), n, (~readable).sum()))
    for cut in (0.0, 0.5, 0.7, 0.8, 0.9, 0.95):
        p = np.where((pred != U) & (conf < cut), U, pred)
        right = ((p == y) & readable).sum()
        wrong = ((p != y) & (p != U) & readable).sum()
        line = "  cut %.2f: right %6.2f%%  wrong %5.2f%% (%4d)  not read %5.2f%%" % (
            cut, 100 * right / n, 100 * wrong / n, wrong, 100 * (n - right - wrong) / n)
        if (~readable).any():
            g = ((p != U) & ~readable).sum()
            line += "  | unreadable guessed %5.2f%% (%d)" % (100 * g / (~readable).sum(), g)
        print(line)
    if washed is not None:
        w = washed
        print("  washedOut flags %d crops (%.2f%%): of those, readable labels %d, model right on %d, wrong %d" % (
            w.sum(), 100 * w.mean(), (w & readable).sum(), (w & readable & (pred == y)).sum(),
            (w & readable & (pred != y) & (pred != U)).sum()))
        p = np.where(w, U, pred)
        right = ((p == y) & readable).sum()
        wrong = ((p != y) & (p != U) & readable).sum()
        print("  with washedOut: right %6.2f%%  wrong %5.2f%% (%d)  not read %5.2f%%" % (
            100 * right / n, 100 * wrong / n, wrong, 100 * (n - right - wrong) / n))
    err = (pred != y)
    pairs = collections.Counter((name(a), name(b)) for a, b in zip(y[err], pred[err]))
    print("  top confusions (true->pred: count, mean conf):")
    for (a, b), c in pairs.most_common(25):
        m = err & (y == (U if a == "U" else int(a))) & (pred == (U if b == "U" else int(b)))
        print("    %3s -> %-3s %4d  conf %.2f" % (a, b, c, conf[m].mean()))
    # Error families on readable crops
    fam = collections.Counter()
    for a, b in zip(y[err & readable], pred[err & readable]):
        if b == U:
            fam["readable -> unreadable"] += 1
        elif a >= 10 and b == a % 10:
            fam["two-digit lost its tens (e.g. 11->1)"] += 1
        elif a >= 10 and b < 10:
            fam["two-digit read as other single digit"] += 1
        elif a < 10 and b >= 10 and b % 10 == a:
            fam["single digit gained a tens (e.g. 1->11)"] += 1
        elif a < 10 and b >= 10:
            fam["single digit read as other two-digit"] += 1
        elif a >= 10 and b >= 10 and a % 10 == b % 10:
            fam["two-digit, tens wrong"] += 1
        elif a >= 10 and b >= 10 and a // 10 == b // 10:
            fam["two-digit, units wrong"] += 1
        elif abs(int(a) - int(b)) == 1:
            fam["off by one (flip?)"] += 1
        else:
            fam["single digit swapped"] += 1
    print("  readable error families:", dict(fam.most_common()))
    if role is not None:
        for r in np.unique(role):
            m = (role == r) & readable
            if m.sum():
                print("  role %s: readable %d, right %.2f%%, wrong %d, not read %d" % (
                    "points" if r == 0 else "sets", m.sum(), 100 * (pred[m] == y[m]).mean(),
                    ((pred != y) & (pred != U) & m).sum(), ((pred == U) & m).sum()))
    # By true value
    print("  by true value: value n right% wrong notread")
    for v in np.unique(y):
        m = y == v
        print("    %3s %5d %6.2f%% %4d %4d" % (name(v), m.sum(), 100 * (pred[m] == v).mean(),
                                            ((pred != v) & (pred != U) & m).sum() if v != U else ((pred != U) & m).sum(),
                                            ((pred == U) & m).sum() if v != U else 0))
    # Confidence of wrong answers
    wr = err & readable & (pred != U)
    if wr.any():
        h = np.histogram(conf[wr], bins=[0, .5, .7, .8, .9, .95, .99, 1.0001])[0]
        print("  confidence of wrong numbers: <.5 %d | .5-.7 %d | .7-.8 %d | .8-.9 %d | .9-.95 %d | .95-.99 %d | >=.99 %d" % tuple(h))
    if frame is not None:
        ef = np.unique(frame[err])
        # group consecutive error seconds into episodes
        eps = []
        for f in ef:
            if eps and f - eps[-1][1] <= 2:
                eps[-1][1] = f
            else:
                eps.append([f, f])
        lens = [b - a + 1 for a, b in eps]
        print("  error seconds %d in %d episodes; episode length: 1s %d, 2-5s %d, 6-30s %d, >30s %d" % (
            len(ef), len(eps), sum(l == 1 for l in lens), sum(2 <= l <= 5 for l in lens),
            sum(6 <= l <= 30 for l in lens), sum(l > 30 for l in lens)))
        big = sorted(eps, key=lambda e: e[0] - e[1])[:12]
        for a, b in sorted(big):
            m = err & (frame >= a) & (frame <= b)
            pc = collections.Counter((name(p), name(q)) for p, q in zip(y[m], pred[m])).most_common(3)
            print("    %5d-%5d (%3ds) %3d errors %s" % (a, b, b - a + 1, m.sum(), pc))


def main():
    files = sys.argv[1:] or sorted(glob.glob(os.path.join(S, "probs", "*.probs.npz")))
    for f in files:
        d = np.load(f)
        summary(os.path.basename(f).replace(".probs.npz", ""), d["probs"], d["y"],
                d["washed"] if "washed" in d.files else None,
                d["role"] if "role" in d.files else None,
                d["frame"] if "frame" in d.files else None)


if __name__ == "__main__":
    main()
