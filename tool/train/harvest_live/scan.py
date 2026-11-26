"""One decoding pass over a livestream that does what
tool/train/track_board.py does (same matching, same thresholds) and also
keeps what later steps need, so the video is decoded only once.

Only the key frames are decoded (YouTube puts one every 2-5 s): some 30x
faster than decoding every frame for 1 per second, and successive seconds
show the same score on the same board anyway. Frame numbers are the key
frame's time in whole seconds (f_<n>.pgm: n s into the video), so they
line up with the overlay cells cut from the same frames.


    python tool/train/harvest_live/scan.py <video> <cfg.json> <out dir>

cfg.json (per stream, see refs/): {"ref": still png, "box": [x0,y0,x1,y1]
(the board in the still), "region": [x0,y0,x1,y1] (the overlay's part of
the 1280x720 frame), "reach": px}. Videos of another size are scaled to
1280x720 while decoding.

Writes to <out dir>:
  seq/f_<n>.pgm   board crops, 200 px tall, only frames matched (q >= 0.6)
                  (n: seconds into the video)
  track.tsv       n, quality, box (every frame, as track_board.py)
  colour.npz      n, the board box cut in RGB (matched frames) -> colour step
  cells.npz       n, the overlay region in RGB (every key frame) -> overlay.py
"""
import json
import os
import re
import subprocess
import sys
import threading

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from track_board import FFMPEG, H, video_size  # noqa: E402


def main():
    video, cfg_path, out = sys.argv[1:4]
    cfg = json.load(open(cfg_path))
    os.makedirs(os.path.join(out, "seq"), exist_ok=True)
    x0, y0, x1, y1 = cfg["box"]
    ref = cv2.imread(cfg["ref"], cv2.IMREAD_GRAYSCALE)
    template = ref[y0:y1, x0:x1].astype(np.float32)
    bw, bh = x1 - x0, y1 - y0
    reach = max(30, int(cfg.get("reach", bh)))
    # Configs are in 1280x720 coordinates: other sizes are scaled to it while decoding.
    vw, vh = video_size(video)
    vf = "showinfo" if (vw, vh) == (1280, 720) else \
        "scale=1280:720:flags=%s,showinfo" % ("area" if vw > 1280 else "bicubic")
    w, h = 1280, 720
    rx0, ry0, rx1, ry1 = cfg["region"]
    proc = subprocess.Popen([FFMPEG, "-v", "info", "-threads", str(cfg.get("threads", 2)),
                             "-skip_frame", "nokey", "-i", video, "-vf", vf,
                             "-fps_mode", "passthrough", "-f", "rawvideo",
                             "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE)
    times = []

    def read_times():
        for line in proc.stderr:
            m = re.search(rb"pts_time:\s*([0-9.]+)", line)
            if m:
                times.append(float(m.group(1)))
    reader = threading.Thread(target=read_times, daemon=True)
    reader.start()
    offsets = []
    dx = dy = lost = 0
    log = open(os.path.join(out, "track.tsv"), "w")
    col_n, col_x = [], []
    cell_n, region = [], []
    matched = 0
    ki, last_n, n = -1, -1, -1
    while True:
        buf = proc.stdout.read(w * h * 3)
        if len(buf) < w * h * 3:
            break
        ki += 1
        while len(times) <= ki and reader.is_alive():
            threading.Event().wait(0.01)
        if len(times) <= ki:
            break
        n = int(round(times[ki]))
        if n <= last_n:
            continue
        last_n = n
        rgb = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
        frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        sx0, sy0 = max(0, x0 + dx - reach), max(0, y0 + dy - reach)
        sx1, sy1 = min(w, x1 + dx + reach), min(h, y1 + dy + reach)
        area = frame[sy0:sy1, sx0:sx1].astype(np.float32)
        quality = 0.0
        if area.shape[0] > bh and area.shape[1] > bw:
            res = cv2.matchTemplate(area, template, cv2.TM_CCOEFF_NORMED)
            _, quality, _, (mx, my) = cv2.minMaxLoc(res)
            if quality > 0.6:
                matched += 1
                lost = 0
                offsets = (offsets + [(sx0 + mx - x0, sy0 + my - y0)])[-5:]
                dx = int(np.median([o[0] for o in offsets]))
                dy = int(np.median([o[1] for o in offsets]))
            else:
                lost += 1
        if lost >= 2:  # lost for two key frames (the camera moved)
            res = cv2.matchTemplate(frame.astype(np.float32), template, cv2.TM_CCOEFF_NORMED)
            _, q, _, (mx, my) = cv2.minMaxLoc(res)
            if q > 0.75:
                dx, dy, offsets, lost = mx - x0, my - y0, [], 0
        bx0, by0, bx1, by1 = x0 + dx, y0 + dy, x1 + dx, y1 + dy
        log.write("%d\t%.2f\t%d,%d,%d,%d\n" % (n, quality, bx0, by0, bx1, by1))
        inside = bx0 >= 0 and by0 >= 0 and bx1 <= w and by1 <= h
        if quality >= 0.6 and inside:
            crop = frame[by0:by1, bx0:bx1]
            cw = max(1, round(crop.shape[1] * H / crop.shape[0]))
            crop = cv2.resize(crop, (cw, H), interpolation=cv2.INTER_CUBIC)
            with open(os.path.join(out, "seq", "f_%05d.pgm" % n), "wb") as f:
                f.write(b"P5\n%d %d\n255\n" % (cw, H) + crop.tobytes())
            col_n.append(n)
            col_x.append(rgb[by0:by1, bx0:bx1].copy())
        cell_n.append(n)
        region.append(rgb[ry0:ry1, rx0:rx1].copy())
    proc.wait()
    log.close()
    np.savez_compressed(os.path.join(out, "colour.npz"), n=np.array(col_n, np.int32),
                        x=np.array(col_x, np.uint8).reshape(len(col_n), bh, bw, 3))
    np.savez_compressed(os.path.join(out, "cells.npz"), n=np.array(cell_n, np.int32),
             region=np.array(region, np.uint8))
    print("%s: %d key frames to %d s, board matched in %d" % (os.path.basename(video), len(cell_n), n, matched))


if __name__ == "__main__":
    main()
