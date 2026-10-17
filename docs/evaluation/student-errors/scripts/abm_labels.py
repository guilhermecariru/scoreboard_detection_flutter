"""Per-second, per-side ABM point labels from the stream overlay.

Orientation (which overlay player is on the left) is fitted per game on the
dataset's own side-resolved labels (abm.npz + abm_side.npy). Seconds within
LAG s of an overlay change, the excluded post-game stretches and the
known-wrong overlay ranges are left out.
Writes abm_labels.npz: second, left, right.
"""
import collections
import json
import os

import numpy as np

ROOT = "/Users/gcs/Desktop/ScoreBoard detection module"
S = os.path.dirname(os.path.abspath(__file__))
LAG = 5

rows = [l.rstrip("\n").split("\t") for l in open(os.path.join(ROOT, ".ml/abm/overlay.tsv"))][1:]
ov = {}
for r in rows:
    if "" in r[1:] or "?" in "".join(r[1:]):
        continue
    ov[int(r[0])] = ((r[1], r[4], r[6]), int(r[5]), int(r[7]))  # (match, sets_a, sets_b), points_a, points_b
secs = sorted(ov)
change = set()
prev = None
for s in secs:
    st = ov[s]
    if prev is not None and st != prev:
        change.add(s)
    prev = st
near = set()
for c in change:
    near.update(range(c - LAG, c + LAG + 1))
excluded = set(json.load(open(os.path.join(ROOT, ".ml/abm/test_excluded_seconds.json"))))
for a, b, _ in json.load(open(os.path.join(ROOT, ".ml/abm/overlay_wrong.json"))):
    excluded.update(range(a, b + 1))

a = np.load(os.path.join(ROOT, ".ml/counters/real_test/abm.npz"))
side = np.load(os.path.join(S, "phonecut/abm_side.npy"))
votes = collections.defaultdict(lambda: [0, 0])
for f, s, y in zip(a["frame"], side, a["y"]):
    f = int(f)
    if s < 0 or f not in ov:
        continue
    g, pa, pb = ov[f]
    left_if_a = pa if s == 0 else pb
    left_if_b = pb if s == 0 else pa
    votes[g][0] += int(y == left_if_a)
    votes[g][1] += int(y == left_if_b)
orient = {g: (0 if v[0] >= v[1] else 1) for g, v in votes.items()}
print("games:", {g: (orient[g], v) for g, v in votes.items()})
out = []
for s in secs:
    g, pa, pb = ov[s]
    if s in near or s in excluded or g not in orient:
        continue
    left, right = (pa, pb) if orient[g] == 0 else (pb, pa)
    out.append((s, left, right))
out = np.array(out)
np.savez(os.path.join(S, "abm_labels.npz"), second=out[:, 0], left=out[:, 1], right=out[:, 2])
# Agreement with the dataset's labels where both exist
lab = {int(s): (l, r) for s, l, r in out}
agree = n = 0
for f, s, y in zip(a["frame"], side, a["y"]):
    if s >= 0 and int(f) in lab:
        n += 1
        agree += int(lab[int(f)][s] == y)
print("labelled seconds", len(out), "| agreement with abm.npz labels %d/%d" % (agree, n))
