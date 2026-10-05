"""Cuts real counters in colour from a video, for testing (and training)
the counter reader.

    python tool/train/colour_counters.py <video> <track dir> <counters.tsv> <fps> <out.npz> [min quality]

<track dir> is tool/train/track_board.py's output (track.tsv: where the
board was in each sampled frame); <counters.tsv> is
tool/train/label_sequence_test.dart's (frame, role, value and where the
counter is on the board). The board is cut and scaled exactly as the
tracker did (to 200 px tall) the way the phone straightens it (colour at
half resolution, bilinear), turned into Y, U, V, and each counter cropped
as the app does (synth_counters.counter_crop).
Frames where the tracker did not find the board (match quality below
[min quality], default 0.7: the camera moved, or the board is hidden) are
left out: a label from an independent record would be wrong there. So
are crops with nothing in them (a blank wall where the board should be).
"""
import os
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from synth_counters import counter_crop  # noqa: E402
from track_board import FFMPEG, video_size  # noqa: E402


# PHONE=0 scales the board up sharply (bicubic), as the first real data was
# made; the default matches the phone (see above).
PHONE = os.environ.get("PHONE", "1") != "0"


def yuv(rgb):
    r, g, b = (rgb[..., k].astype(np.float32) for k in range(3))
    y = 0.299 * r + 0.587 * g + 0.114 * b
    u = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b
    v = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b
    return [np.clip(p, 0, 255) for p in (y, u, v)]


def main():
    video, track_dir, counters_path, fps, out = sys.argv[1:6]
    min_quality = float(sys.argv[6]) if len(sys.argv) > 6 else 0.7
    fps = float(fps)
    boxes = {}
    for line in open(os.path.join(track_dir, "track.tsv")):
        n, quality, box = line.rstrip("\n").split("\t")
        if float(quality) >= min_quality:
            boxes[int(n)] = tuple(map(int, box.split(",")))
    wanted = {}
    for line in open(counters_path):
        r = line.rstrip("\n").split("\t")
        wanted.setdefault(int(r[1]), []).append((r[2], int(r[3]), float(r[4]), float(r[5]), float(r[6])))
    w, h = video_size(video)
    proc = subprocess.Popen([FFMPEG, "-v", "error", "-i", video, "-vf", "fps=%g" % fps,
                             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    xs, ys, roles, frames = [], [], [], []
    n, last = 0, max(wanted) if wanted else -1
    while n <= last:
        buf = proc.stdout.read(w * h * 3)
        if len(buf) < w * h * 3:
            break
        if n in wanted and n in boxes:
            frame = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            x0, y0, x1, y1 = boxes[n]
            crop = frame[max(0, y0):y1, max(0, x0):x1]
            bw = max(1, round(crop.shape[1] * 200 / crop.shape[0]))
            if PHONE:
                # As the phone gets it: colour at half resolution, then
                # stretched to 200 px tall bilinearly (warpBoardYuv).
                y, u, v = yuv(crop)
                ch, cw = max(1, y.shape[0] // 2), max(1, y.shape[1] // 2)
                u, v = (cv2.resize(c, (cw, ch), interpolation=cv2.INTER_AREA) for c in (u, v))
                planes = [cv2.resize(c, (bw, 200), interpolation=cv2.INTER_LINEAR) for c in (y, u, v)]
            else:
                board = cv2.resize(crop, (bw, 200), interpolation=cv2.INTER_CUBIC)
                planes = yuv(board)
            for role, value, cx, cy, ch in wanted[n]:
                crop = np.stack([counter_crop(p, cx * bw, cy * 200, ch * 200) for p in planes])
                # A blank crop (a wall: the tracker matched the wrong spot)
                # cannot show the number on the record.
                centre = crop[0, 8:32, 20:60].astype(np.float32)
                if centre.std() < 12:
                    continue
                xs.append(crop)
                ys.append(value)
                roles.append(0 if role == "points" else 1)
                frames.append(n)
        n += 1
    proc.kill()
    np.savez_compressed(out, x=np.array(xs, np.uint8), y=np.array(ys, np.int64), role=np.array(roles, np.int8),
                        frame=np.array(frames, np.int32))
    print(os.path.basename(video), "colour counters:", len(ys))


if __name__ == "__main__":
    main()
