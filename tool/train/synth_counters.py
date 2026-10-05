"""Synthetic training data for the counter reader: whole counters (a number
on its card) as the app sees them, after a camera and the app's
straightening.

    python tool/train/synth_counters.py <out.npz> <boards> <split> <seed> [preview.png]

Each board from synth_boards.py goes through:
1. A camera: shrunk so points digits are 5-45 px tall, viewed at an angle
   (up to side-on), then glare, exposure and contrast swings, people in
   front, defocus and motion blur, sensor noise and video compression.
2. The app's straightening, from an outline as imprecise as a user's.
3. A crop around each counter, as the app takes it from the counter's
   place in the layout (so somewhat off-centre and off-scale), CROP_H x
   CROP_W pixels.

Boards are drawn in colour and the camera image is turned into what
phones deliver: brightness (Y) at full resolution and colour (U, V) at
half. Crops have those three channels.

Writes x (uint8 crops, 3 x CROP_H x CROP_W), y (the number, or UNREADABLE
when it is mostly hidden or no longer stands out), and per crop: role (0
points, 1 sets) and the digits' height in camera pixels.
"""
import math
import os
import random
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import synth_boards as sb  # noqa: E402

sb.COLOR = True

CROP_H, CROP_W = 40, 80
UNREADABLE = 40


def camera_view(canvas, rng):
    """The board seen by a camera: returns the camera image and the board's
    corners in it (top-left, top-right, bottom-right, bottom-left)."""
    bh, bw = canvas.shape[:2]
    points = [c for c in sb.board.counters if c["role"] == "points"] or sb.board.counters
    ref = points[0]["box"][3] - points[0]["box"][1]
    # Half the boards far away or zoomed out (7-20 px digits), half closer.
    if rng.random() < 0.5:
        digit_px = math.exp(rng.uniform(math.log(7), math.log(20)))
    else:
        digit_px = math.exp(rng.uniform(math.log(20), math.log(70)))
    hc = bh * digit_px / ref  # board height in the camera
    wc = bw * hc / bh
    # Seen at an angle: one side nearer (taller), the board foreshortened.
    near = rng.uniform(0.45, 1.0) if rng.random() < 0.7 else 1.0
    squeeze = rng.uniform(0.35, 1.0) if rng.random() < 0.7 else 1.0
    w = wc * squeeze
    left_h, right_h = (hc, hc * near) if rng.random() < 0.5 else (hc * near, hc)
    corners = np.float32([
        [0, (hc - left_h) / 2], [w, (hc - right_h) / 2],
        [w, (hc + right_h) / 2], [0, (hc + left_h) / 2]])
    turn = math.radians(rng.uniform(-8, 8))
    rot = np.float32([[math.cos(turn), -math.sin(turn)], [math.sin(turn), math.cos(turn)]])
    corners = (corners - corners.mean(0)) @ rot.T
    corners += np.float32([[rng.uniform(-1, 1) * 0.04 * hc for _ in range(2)] for _ in range(4)])
    margin = 0.7 * hc + 4
    corners -= corners.min(0)
    corners += margin
    size = (int(corners[:, 0].max() + margin), int(corners[:, 1].max() + margin))
    # Background: the hall around the board.
    img = np.empty((size[1], size[0], 3), np.float32)
    img[:] = sb.random_colour(rng)
    yy, xx = np.mgrid[0:size[1], 0:size[0]]
    img += (rng.uniform(-60, 60) * xx / size[0] + rng.uniform(-60, 60) * yy / size[1])[..., None]
    for _ in range(rng.randint(0, 4)):
        x0, y0 = rng.randrange(size[0]), rng.randrange(size[1])
        img[y0:y0 + rng.randint(2, size[1]), x0:x0 + rng.randint(2, size[0])] = sb.random_colour(rng)
    # Shrinking a lot needs the detail averaged away first, as a lens does.
    scale = hc / bh
    board = cv2.GaussianBlur(canvas.astype(np.float32), (0, 0), max(0.01, 0.45 / scale))
    m = cv2.getPerspectiveTransform(np.float32([[0, 0], [bw, 0], [bw, bh], [0, bh]]), corners)
    warped = cv2.warpPerspective(board, m, size, flags=cv2.INTER_LINEAR, borderValue=-1)
    mask = cv2.warpPerspective(np.ones_like(board), m, size, flags=cv2.INTER_LINEAR)
    img = img * (1 - mask) + np.where(warped < 0, 0, warped) * mask
    return img, corners, m, digit_px


def to_yuv(rgb):
    """Phone frames: Y full resolution, U and V (BT.601, full range) at half."""
    r, g, b = (rgb[..., k].astype(np.float32) for k in range(3))
    y = 0.299 * r + 0.587 * g + 0.114 * b
    u = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b
    v = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b
    h, w = y.shape
    half = (max(1, w // 2), max(1, h // 2))
    return (np.clip(y, 0, 255), np.clip(cv2.resize(u, half, interpolation=cv2.INTER_AREA), 0, 255),
            np.clip(cv2.resize(v, half, interpolation=cv2.INTER_AREA), 0, 255))


def camera_effects(img, m, rng):
    """Light, people in front, optics, sensor and compression. Returns the
    image and a mask of what is hidden or burnt out."""
    h, w = img.shape[:2]
    hidden = np.zeros((h, w), np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    # Glare: bright hot spots, often right on the cards.
    if rng.random() < 0.4:
        for _ in range(rng.choice([1, 1, 2, 3])):
            cx, cy = rng.uniform(0, w), rng.uniform(0, h)
            sx, sy = rng.uniform(0.05, 0.5) * h, rng.uniform(0.05, 0.5) * h
            # Glare is white: it lifts all three colours alike.
            img += (rng.uniform(30, 180) * np.exp(-((xx - cx) ** 2 / (2 * sx * sx) + (yy - cy) ** 2 / (2 * sy * sy))))[..., None]
    # Glare off a card: the light mirrored by a glossy card turns all of it,
    # or a sharp-edged part, flat white (as at ABM-CFEA). Whether the digit
    # can still be read is decided later, from what is left of it.
    if rng.random() < 0.2 and sb.board.counters:
        c = rng.choice(sb.board.counters)
        x0, y0, x1, y1 = c["box"]
        if rng.random() < 0.5:  # one card of a two-digit counter
            mid = (x0 + x1) / 2
            x0, x1 = (x0, mid) if rng.random() < 0.5 else (mid, x1)
        pad = 0.15 * (y1 - y0)
        quad = np.float32([[x0 - pad, y0 - pad], [x1 + pad, y0 - pad], [x1 + pad, y1 + pad], [x0 - pad, y1 + pad]])
        poly = cv2.perspectiveTransform(quad[None], m)[0]
        shine = np.zeros((h, w), np.float32)
        cv2.fillConvexPoly(shine, np.round(poly).astype(np.int32), 1.0)
        if rng.random() < 0.5:  # cut by a straight edge: part of the card
            a = rng.uniform(0, math.pi)
            ox, oy = poly.mean(0) + rng.uniform(-0.3, 0.3) * (poly.max(0) - poly.min(0))
            shine *= ((xx - ox) * math.cos(a) + (yy - oy) * math.sin(a) > 0)
        shine = cv2.GaussianBlur(shine, (0, 0), rng.uniform(0.3, 1.5))
        white = rng.uniform(215, 255)
        strength = rng.uniform(0.6, 1.0)
        img = img * (1 - strength * shine[..., None]) + white * strength * shine[..., None]
    # Exposure and white balance, contrast (washed out or crushed), uneven
    # light.
    img = img * rng.uniform(0.65, 1.25) * np.float32([rng.uniform(0.88, 1.12) for _ in range(3)]) + rng.uniform(-40, 25)
    if rng.random() < 0.35:
        mean = img.mean()
        img = mean + (img - mean) * rng.uniform(0.4, 1.0)
    img += (rng.uniform(-40, 40) * (xx / w - 0.5) + rng.uniform(-40, 40) * (yy / h - 0.5))[..., None]
    img = np.clip(img, 0, 255)
    gamma = rng.uniform(0.7, 1.4)
    img = 255 * (img / 255) ** gamma
    # Someone in front: a head, a body (often a striped shirt, whose stripes
    # look like ones), an arm.
    if rng.random() < 0.3:
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        if rng.random() < 0.3:  # an arm: long and thin, at any angle
            a = rng.uniform(0, math.pi)
            u = (xx - cx) * math.cos(a) + (yy - cy) * math.sin(a)
            v = -(xx - cx) * math.sin(a) + (yy - cy) * math.cos(a)
            inside = (np.abs(u) < rng.uniform(0.5, 2.0) * h) & (np.abs(v) < rng.uniform(0.06, 0.2) * h)
        else:
            rx, ry = rng.uniform(0.1, 0.6) * h, rng.uniform(0.2, 1.0) * h
            inside = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 < 1
        if rng.random() < 0.4:  # stripes
            period = rng.uniform(0.1, 0.4) * h
            a = math.radians(rng.uniform(-20, 20)) + (math.pi / 2 if rng.random() < 0.3 else 0)
            band = ((xx * math.cos(a) + yy * math.sin(a)) / period) % 1 < rng.uniform(0.3, 0.6)
            one, two = sb.random_colour(rng), sb.random_colour(rng)
            img[inside & band] = one
            img[inside & ~band] = two
        else:
            img[inside] = sb.random_colour(rng)
        hidden[inside] = 1
    # Optics and motion.
    if rng.random() < 0.5:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.2, 0.9))
    if rng.random() < 0.2:
        n = rng.randint(2, 5)
        k = np.zeros((n, n), np.float32)
        if rng.random() < 0.5:
            k[n // 2, :] = 1
        else:
            k[:, n // 2] = 1
        img = cv2.filter2D(img, -1, k / n)
    img += np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(0, 7), img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if rng.random() < 0.85:  # video compression (also halves colour detail)
        # Small boards usually come from far away or from a stream: harder.
        low = h < 60
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY,
                                             rng.randint(12, 60) if low else rng.randint(20, 85)])
        img = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return img, hidden


def straighten(yuv, corners, bw, bh, rng):
    """The app's straightening from a user's outline (a little off): Y from
    the full-resolution plane, U and V from the half-resolution ones."""
    hc = np.linalg.norm(corners[3] - corners[0])
    outline = corners + np.float32([[rng.uniform(-1, 1) * 0.06 * hc for _ in range(2)] for _ in range(4)])
    out_h = 200
    out_w = int(round(out_h * bw / bh * rng.uniform(0.85, 1.15)))
    m = cv2.getPerspectiveTransform(outline, np.float32([[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]]))
    y, u, v = yuv
    half = m @ np.float32([[2, 0, 0.5], [0, 2, 0.5], [0, 0, 1]])  # chroma sample centres
    planes = [cv2.warpPerspective(y, m, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)]
    planes += [cv2.warpPerspective(p, half, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
               for p in (u, v)]
    return np.stack(planes), m


def project(m, box):
    x0, y0, x1, y1 = box
    pts = cv2.perspectiveTransform(np.float32([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]]), m)[0]
    return pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()


def readable(yuv, ink, hidden, box):
    """Whether a person could still read the number: not mostly hidden, and
    its ink still stands out from its card, in brightness or in colour."""
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(yuv.shape[2], x1), min(yuv.shape[1], y1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return False
    if hidden[y0:y1, x0:x1].mean() > 0.4:
        return False
    m = ink[y0:y1, x0:x1]
    a = yuv[:, y0:y1, x0:x1].astype(np.float32)
    on, off = a[:, m > 0.6], a[:, m < 0.05]
    if on.shape[1] < 4 or off.shape[1] < 4:
        return False
    d = np.abs(on.mean(axis=1) - off.mean(axis=1))
    bright = d[0] > max(10, 0.8 * off[0].std())
    colour = np.hypot(d[1], d[2]) > max(12, 0.8 * np.hypot(off[1].std(), off[2].std()))
    return bool(bright or colour)


def counter_crop(board, cx, cy, digit_h):
    """As counterCrop in lib/src/vision/counter_crop.dart: 1.5 x 3 digit
    heights around (cx, cy), CROP_H x CROP_W, edge pixels outside the board,
    several samples averaged per pixel when shrinking. `board` is one plane;
    see crop() for all three."""
    h, w = board.shape
    step = 1.5 * digit_h / CROP_H
    n = max(1, math.ceil(step))
    left, top = cx - 1.5 * digit_h, cy - 0.75 * digit_h
    sub = (np.arange(n) + 0.5) / n
    us = (np.arange(CROP_W)[:, None] + sub[None, :]).ravel()
    vs = (np.arange(CROP_H)[:, None] + sub[None, :]).ravel()
    x = np.clip(left + us * step - 0.5, 0, w - 1)
    y = np.clip(top + vs * step - 0.5, 0, h - 1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    tx, ty = x - x0, y - y0
    b = board.astype(np.float64)
    top_row = b[y0[:, None], x0[None, :]] + (b[y0[:, None], x1[None, :]] - b[y0[:, None], x0[None, :]]) * tx[None, :]
    bottom_row = b[y1[:, None], x0[None, :]] + (b[y1[:, None], x1[None, :]] - b[y1[:, None], x0[None, :]]) * tx[None, :]
    v = top_row + (bottom_row - top_row) * ty[:, None]
    v = v.reshape(CROP_H, n, CROP_W, n).mean(axis=(1, 3))
    return np.clip(np.round(v), 0, 255).astype(np.uint8)


def crop(board, box, rng):
    """The counter's crop as the app takes it: centred where the layout
    expects the counter, scaled to its height, both a little off."""
    x0, y0, x1, y1 = box
    h = (y1 - y0) * rng.uniform(0.88, 1.12)
    cx = (x0 + x1) / 2 + rng.uniform(-0.15, 0.15) * h
    cy = (y0 + y1) / 2 + rng.uniform(-0.12, 0.12) * h
    return np.stack([counter_crop(p, cx, cy, h) for p in board])


def yuv_to_bgr(yuv):
    y, u, v = (p.astype(np.float32) for p in yuv)
    r = y + 1.402 * (v - 128)
    g = y - 0.344136 * (u - 128) - 0.714136 * (v - 128)
    b = y + 1.772 * (u - 128)
    return np.clip(np.stack([b, g, r], axis=-1), 0, 255).astype(np.uint8)


def main():
    out, count, split, seed = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
    preview = sys.argv[5] if len(sys.argv) > 5 else None
    rng = random.Random(seed)
    np.random.seed(seed)
    fonts = sb.usable_fonts(split)
    xs, ys, roles, sizes, previews = [], [], [], [], []
    for _ in range(count):
        canvas, _ = sb.board(rng, fonts)
        counters = sb.board.counters
        if not counters:
            continue
        bh, bw = canvas.shape[:2]
        cam, corners, to_cam, digit_px = camera_view(canvas, rng)
        cam, hidden = camera_effects(cam, to_cam, rng)
        straight, to_straight = straighten(to_yuv(cam), corners, bw, bh, rng)
        full = to_straight @ to_cam
        size = (straight.shape[2], straight.shape[1])
        ink = cv2.warpPerspective(sb.board.ink, full, size, flags=cv2.INTER_LINEAR)
        hid = cv2.warpPerspective(hidden, to_straight, size, flags=cv2.INTER_NEAREST)
        for c in counters:
            box = project(full, c["box"])
            label = c["value"] if readable(straight, ink, hid, box) else UNREADABLE
            xs.append(crop(straight, box, rng))
            ys.append(label)
            roles.append(0 if c["role"] == "points" else 1)
            sizes.append(digit_px)
        if preview and len(previews) < 12:
            previews.append((straight, [project(to_straight @ to_cam, c["box"]) for c in counters]))
    np.savez_compressed(out, x=np.array(xs, np.uint8), y=np.array(ys, np.int64),
                        role=np.array(roles, np.int8), digit_px=np.array(sizes, np.float32))
    if preview:
        rows = []
        for img, boxes in previews:
            vis = yuv_to_bgr(img)
            for b in boxes:
                cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 0, 255), 1)
            rows.append(cv2.resize(vis, (int(vis.shape[1] * 0.6), 120)))
        width = max(r.shape[1] for r in rows)
        sheet = np.vstack([np.pad(r, ((0, 4), (0, width - r.shape[1]), (0, 0))) for r in rows])
        crops = [yuv_to_bgr(c) for c in xs[:60]]
        grid = np.vstack([np.hstack(crops[i:i + 10]) for i in range(0, len(crops) - 9, 10)])
        cv2.imwrite(preview, sheet)
        cv2.imwrite(preview.replace(".png", "_crops.png"), cv2.resize(grid, (grid.shape[1] * 2, grid.shape[0] * 2), interpolation=cv2.INTER_NEAREST))
    print(split, "crops:", len(ys), "unreadable:", sum(1 for v in ys if v == UNREADABLE))


if __name__ == "__main__":
    main()
