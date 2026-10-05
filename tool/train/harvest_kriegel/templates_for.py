"""Prints the board templates to look for in a video, one path per line:

    python tool/train/harvest_kriegel/templates_for.py <youtube id>

Templates in .ml/harvest/kriegel/templates are named <hall>__<source>.png,
<hall> being the hall's representative video in halls.json (the survey's
grouping by hall, .ml/youtube/harvest/halls.json, plus
.ml/harvest/kriegel/halls_extra.json when present). A video of a hall
with templates gets those first, then all the others.
"""
import glob
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
K = os.path.join(ROOT, ".ml/harvest/kriegel")


def hall_of(vid):
    for path in (os.path.join(ROOT, ".ml/youtube/harvest/halls.json"), os.path.join(K, "halls_extra.json")):
        if os.path.exists(path):
            for rep, members in json.load(open(path)).items():
                if vid == rep or vid in members:
                    return rep
    return None


def main():
    vid = sys.argv[1]
    every = sorted(glob.glob(os.path.join(K, "templates", "*.png")))
    hall = hall_of(vid)
    mine = [p for p in every if hall and os.path.basename(p).startswith(hall + "__")]
    # The survey's halls are loose groups (one "hall" can hold several), so
    # every template is tried; the hall's own come first.
    print("\n".join(mine + [p for p in every if p not in mine]))


if __name__ == "__main__":
    main()
