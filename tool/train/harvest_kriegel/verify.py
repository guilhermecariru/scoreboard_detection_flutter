"""Drops harvested counters whose crop does not look like the others with
the same label from the same video: a player in front of the board, a card
not yet flipped, the score text and the board disagreeing.

    python tool/train/harvest_kriegel/verify.py <in.npz> <out.npz> [rejected.npz]

Within one video the board, light and camera stay the same, so all crops of
one counter showing one number look alike. Per counter (role and place on
the board) and number, the median crop (brightness) is the number's look
when there are at least MIN_GROUP of them. A crop is kept when it matches
its own number's look well (normalised correlation >= KEEP, allowing a few
pixels of shift) and not clearly worse (by MARGIN) than another number's
look on that counter.
Crops of numbers seen fewer than MIN_GROUP times cannot be checked and are
dropped.
"""
import sys

import cv2
import numpy as np

MIN_GROUP = 3
KEEP = 0.55
MARGIN = 0.05


def score(crop, look):
    """Best normalised correlation of the look's middle over the crop,
    shifted up to 4 px up or down and 8 px sideways."""
    t = look[4:36, 12:68]
    area = crop[0:40, 4:76]
    return float(cv2.matchTemplate(area, t, cv2.TM_CCOEFF_NORMED).max())


def main():
    d = np.load(sys.argv[1])
    x, y, role = d["x"], d["y"], d["role"]
    slot = d["slot"] if "slot" in d.files else np.zeros(len(y), np.int32)
    lum = x[:, 0].astype(np.float32)
    keep = np.zeros(len(y), bool)
    own = np.full(len(y), -1.0, np.float32)
    for key in set(zip(role.tolist(), slot.tolist())):
        idx = np.nonzero((role == key[0]) & (slot == key[1]))[0]
        looks = {}
        for v in set(y[idx].tolist()):
            members = idx[y[idx] == v]
            if len(members) >= MIN_GROUP:
                looks[v] = np.median(lum[members], axis=0).astype(np.float32)
        for i in idx:
            if y[i] not in looks:
                continue
            s = {v: score(lum[i], look) for v, look in looks.items()}
            mine = s.pop(y[i])
            own[i] = mine
            other = max(s.values()) if s else -1
            keep[i] = mine >= KEEP and mine >= other - MARGIN
    extra = {k: d[k][keep] for k in d.files if k not in ("x", "y", "role")}
    np.savez_compressed(sys.argv[2], x=x[keep], y=y[keep], role=role[keep], **extra)
    if len(sys.argv) > 3:
        rej = ~keep
        np.savez_compressed(sys.argv[3], x=x[rej], y=y[rej], role=role[rej], own=own[rej],
                            **{k: d[k][rej] for k in d.files if k not in ("x", "y", "role")})
    print("verified %d of %d" % (keep.sum(), len(y)))


if __name__ == "__main__":
    main()
