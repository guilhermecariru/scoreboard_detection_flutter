"""Scores the phone pipeline on ABM against the overlay labels (abm_labels.npz):
- the Mac copy of the phone pipeline (.ml/bench/abm_all/c_*: crops + readings)
- the phone's own run (.ml/bench/phone/new_abm/counters.bin, 10 frames a second)
- the dataset's crops (abm.npz) on the same seconds, for comparison.
Saves macphone.npz (crops, labels, probabilities) for panels.
"""
import collections
import os
import struct
import sys

import numpy as np

ROOT = "/Users/gcs/Desktop/ScoreBoard detection module"
S = os.path.dirname(os.path.abspath(__file__))
U = 40
L = np.load(os.path.join(S, "abm_labels.npz"))
lab = {int(s): (int(l), int(r)) for s, l, r in zip(L["second"], L["left"], L["right"])}


def name(c):
    return "U" if c == U else str(int(c))


def table(tag, y, pred, conf):
    n = len(y)
    right = (pred == y).sum()
    wrong = ((pred != y) & (pred != U)).sum()
    print("\n== %s: %d counter readings" % (tag, n))
    for cut in (0.0, 0.8, 0.9):
        p = np.where((pred != U) & (conf < cut), U, pred)
        print("  cut %.1f: right %6.2f%%  wrong %5.2f%% (%d)  not read %5.2f%%" % (
            cut, 100 * (p == y).mean(), 100 * ((p != y) & (p != U)).mean(), ((p != y) & (p != U)).sum(),
            100 * (p == U).mean()))
    err = pred != y
    print("  top confusions:", ", ".join("%s->%s %d" % (name(a), name(b), c) for (a, b), c in
                                        collections.Counter(zip(y[err].tolist(), pred[err].tolist())).most_common(14)))
    print("  by label: " + "  ".join("%s:%d/%.0f%%" % (name(v), (y == v).sum(), 100 * (pred[y == v] == v).mean())
                                    for v in np.unique(y)))


# 1. Mac copy of the phone pipeline
X, Y, P, C, F, SD = [], [], [], [], [], []
for c in ("c_3346", "c_4246"):
    d = os.path.join(ROOT, ".ml/bench/abm_all", c)
    rows = [l.rstrip("\n").split("\t") for l in open(os.path.join(d, "readings.tsv"))]
    crops = np.fromfile(os.path.join(d, "crops.u8"), np.uint8).reshape(-1, 3, 40, 80)
    i = 0
    for r in rows:
        ms = int(r[0])
        for s, v in enumerate(r[1:]):
            cls, p = v.split(":")
            sec = ms // 1000
            if ms % 1000 == 0 and sec in lab and sec >= int(c[2:]):
                X.append(crops[i]); Y.append(lab[sec][s]); P.append(int(cls) if cls != "U" else U)
                C.append(float(p)); F.append(sec); SD.append(s)
            i += 1
X, Y, P, C, F, SD = map(np.array, (X, Y, P, C, F, SD))
# readings.tsv classes: check the encoding
print("reading classes seen:", sorted(set(P.tolist()))[:50])
table("Mac copy of phone pipeline (abm_all chunks, 1/s)", Y, P, C)
np.savez(os.path.join(S, "macphone.npz"), x=X, y=Y, pred=P, conf=C, frame=F, side=SD, role=np.zeros(len(Y), np.int8))

# 2. the phone's own run
rec = 4 + 4 * 41 * 2
b = open(os.path.join(ROOT, ".ml/bench/phone/new_abm/counters.bin"), "rb").read()
y2, p2, c2, s2 = [], [], [], []
for at in range(0, len(b) - rec + 1, rec):
    ms = struct.unpack_from("<i", b, at)[0]
    sec = int(round(ms / 1000))
    if sec not in lab or abs(ms - sec * 1000) > 400:
        continue
    for side in (0, 1):
        q = np.frombuffer(b, "<u2", 41, at + 4 + side * 41 * 2).astype(np.float64) / 65535
        if q.sum() == 0:
            continue
        y2.append(lab[sec][side]); p2.append(int(q.argmax())); c2.append(q.max()); s2.append(sec)
y2, p2, c2, s2 = map(np.array, (y2, p2, c2, s2))
table("phone's own run (new_abm counters.bin, frames within 0.4 s of a labelled second)", y2, p2, c2)
print("  seconds covered: %d (%d-%d)" % (len(np.unique(s2)), s2.min(), s2.max()))

# 3. dataset crops on the same seconds
a = np.load(os.path.join(ROOT, ".ml/counters/real_test/abm.npz"))
side = np.load(os.path.join(S, "phonecut/abm_side.npy"))
pa = np.load(os.path.join(S, "probs/abm.probs.npz"))["probs"]
phone_secs = set(F.tolist())
m = np.array([int(f) in phone_secs and s >= 0 for f, s in zip(a["frame"], side)])
table("dataset crops (abm.npz, bicubic) on the seconds the Mac copy covers", a["y"][m], pa[m].argmax(1), pa[m].max(1))
m2 = np.array([int(f) in set(s2.tolist()) and s >= 0 for f, s in zip(a["frame"], side)])
table("dataset crops on the seconds the phone run covers", a["y"][m2], pa[m2].argmax(1), pa[m2].max(1))
