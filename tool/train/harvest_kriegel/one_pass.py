"""One decode of a match video at 1 fps does everything that needs pixels:

    python tool/train/harvest_kriegel/one_pass.py <video> <out dir> <x0,y0,x1,y1> <ref.png>

1. Follows the board exactly as tool/train/track_board.py does (same
   matching, same reach, same re-search after 5 s lost) and writes the same
   f_<n>.pgm (board, 200 px tall) and track.tsv.
2. Keeps the board's colour cut-out of every frame (the tracked box, as
   tool/train/colour_counters.py cuts it) in boards.npz, so the counters can
   be cut in colour later without decoding the video again.
3. Cuts the score text burned into the bottom right of the picture and
   stacks TILES of them per PNG (ocr/o_<k>.png, frame k*TILES + i at tile
   i), for the OCR to read many frames per call; ocr_s/ has the same tiles
   as inverted saturation (a second view of the coloured text).

Frame n is the n-th frame of ffmpeg's fps=1 filter, from 0, as in
track_board.py.
"""
import os
import subprocess
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from track_board import FFMPEG, video_size  # noqa: E402

H = 200
TILES = 12
# The score text: bottom right of the picture (fractions of the frame).
OV_X0, OV_X1, OV_Y0, OV_Y1 = 0.36, 1.0, 0.78, 1.0
OV_W = 640  # tile width in px (height follows)
GAP = 24  # blank rows between tiles


def main():
    video, out = sys.argv[1], sys.argv[2]
    x0, y0, x1, y1 = map(int, sys.argv[3].split(","))
    ref = cv2.imread(sys.argv[4], cv2.IMREAD_GRAYSCALE)
    os.makedirs(os.path.join(out, "seq"), exist_ok=True)
    os.makedirs(os.path.join(out, "ocr"), exist_ok=True)
    os.makedirs(os.path.join(out, "ocr_s"), exist_ok=True)
    template = ref[y0:y1, x0:x1].astype(np.float32)
    bw, bh = x1 - x0, y1 - y0
    reach = max(30, int(os.environ.get("REACH", bh)))
    w, h = video_size(video)
    ox0, ox1, oy0, oy1 = int(OV_X0 * w), w, int(OV_Y0 * h), h
    tile_h = round((oy1 - oy0) * OV_W / (ox1 - ox0))
    proc = subprocess.Popen([FFMPEG, "-v", "error", "-threads", "2", "-i", video, "-vf", "fps=1",
                             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    offsets = []
    dx = dy = lost = matched = 0
    log = open(os.path.join(out, "seq", "track.tsv"), "w")
    boards = {}
    tiles = []
    n = -1

    def flush_tiles(k):
        if not tiles:
            return
        sheet = np.full((TILES * (tile_h + GAP), OV_W, 3), 0, np.uint8)
        for i, t in enumerate(tiles):
            sheet[i * (tile_h + GAP):i * (tile_h + GAP) + tile_h] = t
        bgr = cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR)
        cv2.imwrite(os.path.join(out, "ocr", "o_%05d.png" % k), bgr)
        # The text is filled with a saturated colour on a grey floor: its
        # saturation, inverted, is a second view for the OCR.
        sat = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 1]
        cv2.imwrite(os.path.join(out, "ocr_s", "o_%05d.png" % k), 255 - sat)
        tiles.clear()

    while True:
        buf = proc.stdout.read(w * h * 3)
        if len(buf) < w * h * 3:
            break
        n += 1
        rgb = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
        frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        # Score text tile.
        tiles.append(cv2.resize(rgb[oy0:oy1, ox0:ox1], (OV_W, tile_h), interpolation=cv2.INTER_AREA))
        if len(tiles) == TILES:
            flush_tiles(n // TILES)
        # Board tracking, as track_board.py.
        H_, W_ = frame.shape
        sx0, sy0 = max(0, x0 + dx - reach), max(0, y0 + dy - reach)
        sx1, sy1 = min(W_, x1 + dx + reach), min(H_, y1 + dy + reach)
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
        if lost >= 5:
            res = cv2.matchTemplate(frame.astype(np.float32), template, cv2.TM_CCOEFF_NORMED)
            _, q, _, (mx, my) = cv2.minMaxLoc(res)
            if q > 0.75:
                dx, dy, offsets, lost = mx - x0, my - y0, [], 0
        log.write("%d\t%.2f\t%d,%d,%d,%d\n" % (n, quality, x0 + dx, y0 + dy, x1 + dx, y1 + dy))
        crop = frame[max(0, y0 + dy):y1 + dy, max(0, x0 + dx):x1 + dx]
        if crop.shape[0] < bh // 2 or crop.shape[1] < bw // 2:
            continue
        boards["f%05d" % n] = rgb[max(0, y0 + dy):y1 + dy, max(0, x0 + dx):x1 + dx].copy()
        cw = max(1, round(crop.shape[1] * H / crop.shape[0]))
        crop = cv2.resize(crop, (cw, H), interpolation=cv2.INTER_CUBIC)
        with open(os.path.join(out, "seq", "f_%05d.pgm" % n), "wb") as f:
            f.write(b"P5\n%d %d\n255\n" % (cw, H) + crop.tobytes())
    flush_tiles(n // TILES)
    log.close()
    np.savez(os.path.join(out, "boards.npz"), **boards)
    with open(os.path.join(out, "ocr", "tiles.txt"), "w") as f:
        f.write("%d %d %d\n" % (TILES, tile_h, GAP))
    print("%s: %d frames, board matched in %d" % (os.path.basename(video), n + 1, matched))


if __name__ == "__main__":
    main()
