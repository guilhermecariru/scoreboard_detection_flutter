"""Reference for test/yuv_test.dart: the training data's colour conversion
and straightening (synth_counters.to_yuv and straighten), applied to a small
known frame, so the app's warpBoardYuv can be checked against them.

    .ml/venv/bin/python tool/train/make_yuv_fixture.py

Writes test/fixtures/yuv_reference.bin.gz: a JSON header line, then the
frame's Y, U, V planes (uint8, as a phone delivers them) and the straight
board's Y, U, V planes (uint8, every SUB-th row and column).
"""
import gzip
import json
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import synth_counters as sc  # noqa: E402

W, H = 96, 72
OUT_H = 200
SUB = 2
# The board's outline in the app's convention: frame positions with pixel
# edges at whole numbers (pixel centres at +0.5).
CORNERS = [(14.3, 9.7), (83.1, 15.2), (79.6, 63.4), (10.2, 58.9)]


class Middle:
    """An rng whose draws are all the middle of their range: no outline
    error, the board's own proportions."""

    def uniform(self, a, b):
        return (a + b) / 2


def frame():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    img = np.empty((H, W, 3), np.float32)
    # Smooth colour waves (so a misplaced sample shows) ...
    img[..., 0] = 128 + 90 * np.sin(xx / 3.1 + yy / 7.3)
    img[..., 1] = 128 + 80 * np.sin(yy / 2.7 - xx / 9.1)
    img[..., 2] = 128 + 100 * np.cos((xx + yy) / 4.3)
    # ... and cards with sharp edges.
    img[20:44, 22:46] = (220, 30, 40)
    img[26:38, 30:36] = (255, 255, 255)
    img[30:56, 52:74] = (20, 60, 200)
    return np.clip(img, 0, 255).astype(np.uint8)


def app_out_width(c):
    """warpBoard's width without camera intrinsics (on-screen proportions)."""
    d = lambda p, q: math.dist(c[p], c[q])  # noqa: E731
    aspect = ((d(0, 1) + d(3, 2)) / 2) / max(1, (d(0, 3) + d(1, 2)) / 2)
    exact = OUT_H * aspect
    assert abs(exact - math.floor(exact) - 0.5) > 1e-3, "ambiguous rounding"
    return min(max(int(math.floor(exact + 0.5)), OUT_H // 2), OUT_H * 4)


def main():
    rgb = frame()
    planes = [np.clip(np.round(p), 0, 255).astype(np.uint8) for p in sc.to_yuv(rgb)]
    out_w = app_out_width(CORNERS)
    # The app maps output pixel o (centre o + 0.5) through the homography
    # from the output rectangle to the outline, and samples at that position
    # - 0.5. OpenCV maps pixel o itself, so give straighten() the outline
    # that makes the two the same.
    rect = np.float32([[0, 0], [out_w, 0], [out_w, OUT_H], [0, OUT_H]])
    to_frame = cv2.getPerspectiveTransform(rect, np.float32(CORNERS))
    outline = cv2.perspectiveTransform((rect + 0.5)[None].astype(np.float64), to_frame)[0] - 0.5
    board, _ = sc.straighten(
        tuple(p.astype(np.float32) for p in planes), outline.astype(np.float32), out_w, OUT_H, Middle())
    assert board.shape == (3, OUT_H, out_w), board.shape
    expected = np.clip(np.round(board[:, ::SUB, ::SUB]), 0, 255).astype(np.uint8)
    header = {
        "width": W, "height": H, "outWidth": out_w, "outHeight": OUT_H, "sub": SUB,
        "corners": CORNERS,
    }
    out = os.path.join(os.path.dirname(__file__), "..", "..", "test", "fixtures", "yuv_reference.bin.gz")
    with gzip.open(out, "wb", compresslevel=9) as f:
        f.write((json.dumps(header) + "\n").encode())
        for p in planes:
            f.write(p.tobytes())
        f.write(expected.tobytes())
    print(f"{os.path.normpath(out)}: board {out_w}x{OUT_H}, {os.path.getsize(out)} bytes")


if __name__ == "__main__":
    main()
