"""How the student copes with misplaced crops: shifts and zooms of crops it
reads right (visible YouTube crops with tracker match >= 0.7, and abm_clean).
Needs probs/<set>.probs.npz with `quality` (eval_tflite.py, then the frame
and quality columns added as in the report). Output: robustness.txt."""
import os
import sys

import cv2
import numpy as np

ROOT = "/Users/gcs/Desktop/ScoreBoard detection module"
sys.path.insert(0, ROOT + "/tool/train")
import train_counters as tc  # noqa: E402

S = os.path.dirname(os.path.abspath(__file__))
m = tc.load_model(ROOT + "/.ml/models/counters/pod_runs/student_repvit32.pt", "mps")
X, Y = [], []
for ds in ["yt_-6OLhz2Vejs", "yt_PK1UiwEmrgc", "yt_UofYbd1f5Xw"]:
    d = np.load(ROOT + "/.ml/counters/real_test/%s.npz" % ds)
    q = np.load(S + "/probs/%s.probs.npz" % ds)["quality"]
    X.append(d["x"][q >= 0.7]); Y.append(d["y"][q >= 0.7])
d = np.load(ROOT + "/.ml/counters/real_test/abm_clean.npz")
X.append(d["x"]); Y.append(d["y"])
X, Y = np.concatenate(X), np.concatenate(Y)
ok = tc.predict(m, X, "mps", batch=512).argmax(1) == Y
X, Y = X[ok], Y[ok]


def warp(x, dx, dy, sc):
    M = cv2.getRotationMatrix2D((40, 20), 0, sc)
    M[0, 2] += dx
    M[1, 2] += dy
    return np.stack([cv2.warpAffine(c, M, (80, 40), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                     for c in x])


for name, dx, dy, sc in [("down 4 px", 0, 4, 1), ("down 8 px", 0, 8, 1), ("down 12 px", 0, 12, 1),
                         ("up 8 px", 0, -8, 1), ("left 8 px", -8, 0, 1), ("right 8 px", 8, 0, 1),
                         ("right 16 px", 16, 0, 1), ("zoom 1.25x", 0, 0, 1.25), ("zoom 1.5x", 0, 0, 1.5),
                         ("zoom 0.75x", 0, 0, 0.75), ("zoom 1.25x + down 6", 0, 6, 1.25)]:
    p = tc.predict(m, np.stack([warp(x, dx, dy, sc) for x in X]), "mps", batch=512)
    pr = p.argmax(1)
    print("  %-20s right %5.1f%%  unread %5.1f%%  wrong %5.1f%%" % (
        name, 100 * (pr == Y).mean(), 100 * (pr == 40).mean(), 100 * ((pr != Y) & (pr != 40)).mean()))
