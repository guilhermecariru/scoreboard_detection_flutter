"""Which survey stills (.ml/youtube/harvest/survey/<id>.jpg, 360p) show a
board like one of the templates, to run those videos first:

    python tool/train/harvest_kriegel/prescreen.py > .ml/harvest/kriegel/prescreen.tsv

Matches every template at find_board.py's scales (at the stills' own size,
which is find_board.py's half of 720p). Prints id, best score, template,
and whether it passes find_board_fast.py's threshold (1/0).
"""
import glob
import os

import cv2

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
SCALES = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.15, 1.3, 1.5, 1.8]


def main():
    paths = sorted(glob.glob(os.path.join(ROOT, ".ml/harvest/kriegel/templates/*.png")))
    tps = [(os.path.basename(p), cv2.imread(p, cv2.IMREAD_GRAYSCALE),
            0.85 if p.endswith("_s360.png") else 0.78) for p in paths]
    for f in sorted(glob.glob(os.path.join(ROOT, ".ml/youtube/harvest/survey/*.jpg"))):
        g = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        if g.shape[0] != 360:
            g = cv2.resize(g, (round(g.shape[1] * 360 / g.shape[0]), 360), interpolation=cv2.INTER_AREA)
        best = (-1.0, "", False)
        for name, t, thr in tps:
            for s in SCALES:
                tw, th = int(t.shape[1] * s * 0.5), int(t.shape[0] * s * 0.5)
                if tw < 12 or th < 8 or tw >= g.shape[1] or th >= g.shape[0]:
                    continue
                score = float(cv2.matchTemplate(g, cv2.resize(t, (tw, th), interpolation=cv2.INTER_AREA),
                                                cv2.TM_CCOEFF_NORMED).max())
                if (score >= thr, score) > (best[2], best[0]):
                    best = (score, name, score >= thr)
        print("%s\t%.2f\t%s\t%d" % (os.path.basename(f)[:-4], best[0], best[1], best[2]), flush=True)


if __name__ == "__main__":
    main()
