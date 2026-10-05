"""tool/train/find_board.py with a choice of templates and an early stop:

    python tool/train/harvest_kriegel/find_board_fast.py <video> <ref.png out> <template.png>...

Same matching and thresholds as find_board.py (0.78, two frames agreeing
on the place; 0.85 for templates cut from 360p stills), but looks at
up to 20 frames only until three agree, so a video with a board costs a
few frames. Prints "x0,y0,x1,y1 score template" or "none".
"""
import os
import sys

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from find_board import best_match, duration, frame_at  # noqa: E402
from track_board import video_size  # noqa: E402


def main():
    video, ref_out = sys.argv[1:3]
    paths = sys.argv[3:]
    templates = [cv2.imread(p, cv2.IMREAD_GRAYSCALE) for p in paths]
    # Templates cut from the 360p survey stills (*_s360.png) are small and
    # soft: generic shapes match them at 0.8, so they need a closer match.
    threshold = [0.85 if p.endswith("_s360.png") else 0.78 for p in paths]
    w, h = video_size(video)
    dur = duration(video)
    found = []
    # Spread over the video, coarse first (0.05..0.95 in 20 steps, reordered).
    order = [0, 10, 5, 15, 2, 7, 12, 17, 19, 1, 3, 4, 6, 8, 9, 11, 13, 14, 16, 18]
    best_group = []
    misses = 0
    for k in order:
        t = dur * (0.05 + 0.9 * k / 19)
        frame = frame_at(video, t, w, h)
        if frame is None:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Which template: the best of those matching closely enough.
        best = (-1,)
        for j, tpl in enumerate(templates):
            m = best_match(gray, [tpl])
            if m[0] >= threshold[j] and m[0] > best[0]:
                best = m + (j,)
        if best[0] >= 0:
            score, x0, y0, x1, y1, j = best
            found.append((score, (x0, y0, x1, y1), frame, j))
        else:
            misses += 1
        best_group = []
        for f in found:
            box = f[1]
            cx, cy, bh = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, box[3] - box[1]
            group = [g for g in found if abs((g[1][0] + g[1][2]) / 2 - cx) < bh / 2
                     and abs((g[1][1] + g[1][3]) / 2 - cy) < bh / 2]
            if len(group) > len(best_group):
                best_group = group
        if len(best_group) >= 3:
            break
        if misses >= 8 and not found:
            break  # 8 frames without any match: not this board
    if len(best_group) < 2:
        print("none")
        return
    score, box, frame, j = max(best_group, key=lambda f: f[0])
    cv2.imwrite(ref_out, frame)
    print("%d,%d,%d,%d %.2f %s" % (*box, score, os.path.basename(paths[j])))


if __name__ == "__main__":
    main()
