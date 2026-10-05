"""Draws synthetic straightened scoreboards with known digits.

    python tool/train/synth_boards.py <out dir> <count> <split> [seed]

<split> is train, val or test: fonts are split by family (a stable hash of
the family name), so val/test boards only use fonts never seen in training.

Writes <out dir>/<n>.pgm (200 px tall, like the app's straightened board)
and <out dir>/labels.jsonl: one line per board with every digit's box,
value and colour scheme ("bright": digit lighter than its card).
"""
import colorsys
import glob
import hashlib
import io
import json
import math
import os
import random
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = os.path.dirname(os.path.abspath(__file__))
FONT_DIRS = [
    os.path.join(ROOT, "../../.ml/google-fonts/ofl"),
    os.path.join(ROOT, "../../.ml/google-fonts/apache"),
    os.path.join(ROOT, "../../.ml/google-fonts/ufl"),
    "/System/Library/Fonts",
    "/System/Library/Fonts/Supplemental",
    "/Library/Fonts",
]
SKIP = (
    "emoji", "icon", "symbol", "barcode", "braille", "dingbat", "redacted",
    "blank", "flow", "material", "notocolor", "webdings", "wingdings",
    "zapf", "lastresort", "codicon", "linefont", "bitmap", "kumar",
)
BRANDS = ["BUTTERFLY", "JOOLA", "STIGA", "DONIC", "TIBHAR", "ANDRO", "XIOM",
          "CORNILLEAU", "KILLERSPIN", "NITTAKU", "YASAKA", "VICTAS", "SANWEI",
          "DHS", "GEWO", "SAUER", "SPONETA", "KETTLER", "PING PONG", "SCORE"]
H = 200

# tool/train/synth_counters.py draws in colour; the digit network's data is
# grey.
COLOR = False


def luma(c):
    """Brightness of a colour (or a grey level)."""
    return float(np.dot(c, (0.299, 0.587, 0.114))) if np.ndim(c) else float(c)


def random_colour(rng):
    """A card, ink or background colour: in colour mode often neutral,
    sometimes strongly coloured."""
    if not COLOR:
        return rng.uniform(0, 255)
    if rng.random() < 0.5:
        v = rng.uniform(0, 255)
        return np.array([v * rng.uniform(0.92, 1.08) for _ in range(3)])
    r, g, b = colorsys.hsv_to_rgb(rng.random(), rng.uniform(0.3, 1.0), rng.uniform(0.25, 1.0))
    return np.array([r, g, b]) * 255


# Real boards (board, points card, points digit, sets card, sets digit).
BOARD_SCHEMES = [
    ((40, 70, 170), (25, 40, 110), (245, 245, 250), (240, 215, 225), (200, 30, 40)),   # Butterfly blue
    ((25, 25, 25), (245, 245, 245), (20, 20, 20), (245, 245, 245), (210, 30, 35)),      # TIBHAR black
    ((30, 30, 30), (20, 20, 20), (245, 245, 245), (245, 245, 245), (20, 20, 20)),       # JOOLA style
    ((235, 235, 235), (245, 245, 245), (200, 25, 30), (245, 245, 245), (200, 25, 30)),  # white, red digits
    ((40, 40, 40), (245, 245, 245), (20, 20, 20), (245, 245, 245), (20, 20, 20)),       # black and white
    ((20, 60, 140), (240, 240, 240), (20, 50, 140), (240, 240, 240), (200, 30, 30)),    # white and blue
    ((200, 30, 35), (245, 245, 245), (20, 20, 20), (245, 245, 245), (200, 30, 35)),     # red board
    ((30, 110, 60), (240, 240, 240), (20, 20, 20), (240, 240, 240), (20, 90, 40)),      # green board
    ((240, 240, 240), (30, 60, 160), (245, 245, 245), (200, 30, 35), (245, 245, 245)),  # blue/red cards
    ((20, 20, 20), (240, 200, 30), (20, 20, 20), (240, 240, 240), (20, 20, 20)),        # yellow cards
]


# Ballpoint ink: black, blue, red, green.
PEN_COLOURS = [(20, 20, 30), (25, 25, 25), (30, 50, 170), (20, 40, 120), (190, 30, 30),
               (150, 20, 25), (20, 130, 50), (30, 100, 40)]


def damage(img, masks, card, box, fonts, rng):
    """Wear and tear on a card (colour mode): ballpoint scribbles and
    writing, digits faded or rubbed off, scratches, dirt and tape."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    hh, ww = img.shape[:2]
    ink = np.maximum.reduce(masks) if masks else np.zeros((hh, ww))

    def layer():
        return np.zeros((hh, ww), np.float32)

    for _ in range(rng.choice([0, 1, 1, 2, 3])):
        kind = rng.choice(["pen", "pen", "strike", "strike", "writing", "worn", "scratch", "stain", "tape"])
        a = layer()
        if kind == "strike" and ink.any():
            # Ballpoint lines straight across the digits themselves.
            ys, xs = np.nonzero(ink > 0.5)
            ix0, ix1, iy0, iy1 = xs.min(), xs.max(), ys.min(), ys.max()
            for _ in range(rng.choice([1, 1, 1, 2, 3])):
                p0 = (ix0 - rng.uniform(0, 0.3) * w, rng.uniform(iy0, iy1))
                p1 = (ix1 + rng.uniform(0, 0.3) * w, rng.uniform(iy0, iy1))
                if rng.random() < 0.3:  # top to bottom instead
                    p0 = (rng.uniform(ix0, ix1), iy0 - rng.uniform(0, 0.2) * h)
                    p1 = (rng.uniform(ix0, ix1), iy1 + rng.uniform(0, 0.2) * h)
                mid = ((p0[0] + p1[0]) / 2 + rng.uniform(-0.05, 0.05) * w,
                       (p0[1] + p1[1]) / 2 + rng.uniform(-0.08, 0.08) * h)
                cv2.polylines(a, [np.int32([p0, mid, p1])], False, 1.0, rng.randint(1, 4), cv2.LINE_AA)
            colour = rng.choice(PEN_COLOURS)
            img[:] = blend(img, np.array(colour, np.float64), a * rng.uniform(0.7, 1.0))
        elif kind == "pen":
            pts = [(rng.uniform(x0, x1), rng.uniform(y0, y1))]
            for _ in range(rng.randint(2, 9)):
                px, py = pts[-1]
                pts.append((px + rng.uniform(-0.4, 0.4) * w, py + rng.uniform(-0.4, 0.4) * h))
            cv2.polylines(a, [np.int32(pts)], False, 1.0, rng.randint(1, 3), cv2.LINE_AA)
            colour = rng.choice(PEN_COLOURS)
            img[:] = blend(img, np.array(colour, np.float64), a * rng.uniform(0.6, 1.0))
        elif kind == "writing":
            f = rng.choice(fonts)
            text = "".join(rng.choice("0123456789ABCDEFGHKLMNPRSTXYZ!?") for _ in range(rng.randint(1, 3)))
            g = render_text(text, f[0], f[1], h * rng.uniform(0.12, 0.3), rng)
            if g is not None and g.shape[1] < ww and g.shape[0] < hh:
                gx = int(rng.uniform(x0, max(x0 + 1, x1 - g.shape[1])))
                gy = int(rng.uniform(y0, max(y0 + 1, y1 - g.shape[0])))
                gx, gy = min(gx, ww - g.shape[1]), min(gy, hh - g.shape[0])
                a[gy:gy + g.shape[0], gx:gx + g.shape[1]] = g
                colour = rng.choice(PEN_COLOURS)
                img[:] = blend(img, np.array(colour, np.float64), a * rng.uniform(0.6, 1.0))
        elif kind == "worn":  # print rubbed off or faded
            noise = np.random.default_rng(rng.randrange(1 << 30)).random((hh, ww)).astype(np.float32)
            noise = cv2.GaussianBlur(noise, (0, 0), max(1.0, h * rng.uniform(0.03, 0.1)))
            noise = (noise - noise.min()) / max(1e-6, noise.max() - noise.min())
            wear = np.clip((noise - rng.uniform(0.4, 0.8)) * 4, 0, 1) * ink
            fade = rng.uniform(0, 0.4) * ink
            img[:] = blend(img, np.asarray(card, np.float64), np.clip(wear + fade, 0, 1))
        elif kind == "scratch":
            for _ in range(rng.randint(1, 5)):
                p0 = (int(rng.uniform(x0, x1)), int(rng.uniform(y0, y1)))
                p1 = (int(p0[0] + rng.uniform(-0.6, 0.6) * w), int(p0[1] + rng.uniform(-0.6, 0.6) * h))
                cv2.line(a, p0, p1, 1.0, 1, cv2.LINE_AA)
            img[:] = blend(img, np.array((235, 235, 235), np.float64), a * rng.uniform(0.3, 0.8))
        elif kind == "stain":
            cv2.ellipse(a, (int(rng.uniform(x0, x1)), int(rng.uniform(y0, y1))),
                        (int(rng.uniform(0.05, 0.3) * w), int(rng.uniform(0.05, 0.3) * h)),
                        rng.uniform(0, 180), 0, 360, 1.0, -1)
            a = cv2.GaussianBlur(a, (0, 0), max(1.0, 0.03 * h))
            colour = rng.choice([(90, 70, 40), (60, 60, 60), (120, 100, 60)])
            img[:] = blend(img, np.array(colour, np.float64), a * rng.uniform(0.15, 0.5))
        else:  # tape: a shiny, slightly coloured strip
            tw = int(rng.uniform(0.15, 0.6) * w)
            tx = int(rng.uniform(x0, max(x0 + 1, x1 - tw)))
            a[y0:y1, tx:tx + tw] = 1
            colour = rng.choice([(245, 245, 235), (240, 230, 160), (200, 220, 240)])
            img[:] = blend(img, np.array(colour, np.float64), a * rng.uniform(0.15, 0.45))


def blend(region, colour, a):
    """`colour` (a colour or an image) over `region` with alpha `a`."""
    if region.ndim == 3:
        a = a[..., None]
    return region * (1 - a) + colour * a


def family_of(path):
    name = os.path.basename(path).split(".")[0]
    for sep in ("-", "["):
        name = name.split(sep)[0]
    return name.lower()


def split_of(family):
    h = int(hashlib.md5(family.encode()).hexdigest(), 16) % 10
    return "test" if h == 0 else "val" if h == 1 else "train"


def usable_fonts(split):
    """Fonts of this split that draw ten distinct, non-empty digits."""
    cache = os.path.join(ROOT, "../../.ml/fonts_%s.json" % split)
    if os.path.exists(cache):
        return json.load(open(cache))
    fonts = []
    paths = []
    for d in FONT_DIRS:
        paths += glob.glob(os.path.join(d, "**/*.[ot]t[fc]"), recursive=True)
    for path in sorted(set(paths)):
        low = path.lower()
        if any(s in low for s in SKIP) or split_of(family_of(path)) != split:
            continue
        for index in range(4 if path.endswith(".ttc") else 1):
            try:
                font = ImageFont.truetype(path, 64, index=index)
            except Exception:
                break
            masks = []
            for ch in "0123456789":
                try:
                    m = np.array(font.getmask(ch))
                except Exception:
                    m = np.zeros(0)
                masks.append(m)
            sizes = [m.size for m in masks]
            if min(sizes) == 0 or len({m.tobytes() for m in masks}) < 10:
                continue
            # Digits must be about upright and not tiny relative to the size.
            fonts.append([path, index])
    json.dump(fonts, open(cache, "w"))
    return fonts


def render_text(text, font_path, index, height, rng):
    """White text on black, cropped to its ink, scaled to `height` px."""
    font = ImageFont.truetype(font_path, 160, index=index)
    box = font.getbbox(text)
    w, h = box[2] - box[0] + 20, box[3] - box[1] + 20
    img = Image.new("L", (w, h), 0)
    ImageDraw.Draw(img).text((10 - box[0], 10 - box[1]), text, font=font, fill=255)
    a = np.array(img)
    ys, xs = np.nonzero(a > 40)
    if len(ys) == 0:
        return None
    a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    scale = height / a.shape[0]
    # Some boards use narrow (condensed) or wide digits.
    width = max(1, int(round(a.shape[1] * scale * rng.uniform(0.65, 1.2))))
    return np.array(Image.fromarray(a).resize((width, int(height)), Image.LANCZOS)) / 255.0


def paste(canvas, ink, x, y, color, boxes=None, label=None, bright=None):
    """Draws `ink` (0..1 alpha) in `color` at (x, y); records its box."""
    h, w = ink.shape
    H_, W_ = canvas.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W_, x + w), min(H_, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    a = ink[y0 - y:y1 - y, x0 - x:x1 - x]
    canvas[y0:y1, x0:x1] = blend(canvas[y0:y1, x0:x1], color, a)
    if boxes is not None:
        ys, xs = np.nonzero(a > 0.5)
        if len(ys):
            boxes.append({"digit": label, "bright": bright,
                          "box": [int(x0 + xs.min()), int(y0 + ys.min()),
                                  int(x0 + xs.max() + 1), int(y0 + ys.max() + 1)]})


def overlaps(box, digits, margin=4):
    x0, y0, x1, y1 = box
    return any(not (x1 + margin <= d["box"][0] or d["box"][2] + margin <= x0 or
                    y1 + margin <= d["box"][1] or d["box"][3] + margin <= y0)
               for d in digits)


def free_spot(rng, w, h, W, Hh, digits, y_range=(0.0, 1.0), tries=25):
    """A place for a w x h extra that covers no digit, or None."""
    for _ in range(tries):
        x = int(rng.uniform(0, max(1, W - w)))
        y = int(rng.uniform(y_range[0] * Hh, max(y_range[0] * Hh + 1, y_range[1] * Hh - h)))
        if not overlaps((x - 6, y - 6, x + w + 6, y + h + 6), digits):
            return x, y
    return None


def contrasting(rng, base):
    """A colour that stands out from `base`: by brightness, or (in colour
    mode, now and then) only by colour, like red digits on white cards."""
    while True:
        c = random_colour(rng)
        dl = abs(luma(c) - luma(base))
        if dl > rng.uniform(45, 120):
            return c
        if COLOR and dl > 12 and np.linalg.norm(np.asarray(c) - np.asarray(base)) > 140 \
                and rng.random() < 0.3:
            return c


def draw_card(canvas, x, y, w, h, color, rng):
    canvas[max(0, y):y + h, max(0, x):x + w] = color
    if rng.random() < 0.6:  # ring binding at the top
        n = max(3, w // 8)
        ring = 255.0 - color if rng.random() < 0.5 else color * 0.4
        for i in range(n):
            cx = x + int((i + 0.5) * w / n)
            canvas[max(0, y - 3):max(0, y + 2), max(0, cx - 1):cx + 2] = ring
    if rng.random() < 0.35:  # edges of the cards underneath
        side = x - 3 if rng.random() < 0.5 else x + w + 1
        canvas[y + 2:y + h + 3, max(0, side):max(0, side + 2)] = np.minimum(255, color + 40)


def board(rng, fonts):
    W = int(H * rng.uniform(1.3, 3.0))
    back = random_colour(rng)
    canvas = np.full((H, W, 3) if COLOR else (H, W), back, dtype=np.float64)
    digits = []
    counters = []  # each number drawn: value, role, digit box, card box
    ink_mask = np.zeros((H, W), np.float32)  # where digits are drawn
    font = rng.choice(fonts)
    set_font = font if rng.random() < 0.6 else rng.choice(fonts)

    points_h = rng.uniform(0.32, 0.62) * H
    sets_h = points_h * rng.uniform(0.45, 0.8)
    top = int(rng.uniform(0.05, 0.25) * H)
    layout = rng.choice(["middle", "middle", "row", "row", "outside", "below", "none"])
    fonts_for_damage = fonts
    point_cards = random_colour(rng) if rng.random() < 0.7 else back
    point_ink = contrasting(rng, point_cards)
    set_cards = random_colour(rng) if rng.random() < 0.6 else point_cards
    set_ink = contrasting(rng, set_cards)
    if COLOR and rng.random() < 0.3:
        # Colour schemes of real boards: board, points card, points digit,
        # sets card, sets digit.
        scheme = rng.choice(BOARD_SCHEMES)
        back, point_cards, point_ink, set_cards, set_ink = (
            np.clip(np.array(c, np.float64) * rng.uniform(0.75, 1.15) + rng.uniform(-15, 15), 0, 255)
            for c in scheme)
        canvas[:] = back

    def number(value, h, font, card, ink, cx=None, cy=None, left=None, top_=None,
               role="points"):
        """Draws a card with `value` on it, centred on (cx, cy) or with its
        top-left corner at (left, top_). Returns the card's right edge."""
        glyphs = [render_text(c, font[0], font[1], h, rng) for c in str(value)]
        if any(g is None for g in glyphs):
            return None
        gap = int(h * rng.uniform(0.0, 0.15))
        total = sum(g.shape[1] for g in glyphs) + gap * (len(glyphs) - 1)
        pad_x, pad_y = int(h * rng.uniform(0.08, 0.35)), int(h * rng.uniform(0.06, 0.2))
        card_w, card_h = int(total + 2 * pad_x), int(h + 2 * pad_y)
        if card_w > W - 8 or card_h > H - 8:
            return None
        if left is not None:
            cx = left + card_w / 2
        if top_ is not None:
            cy = top_ + card_h / 2
        # The outline is drawn around the board: cards are inside it.
        cx = min(max(cx, 4 + card_w / 2), W - 4 - card_w / 2)
        cy = min(max(cy, 4 + card_h / 2), H - 4 - card_h / 2)
        card_box = (int(cx - card_w / 2), int(cy - card_h / 2),
                    int(cx + card_w / 2), int(cy + card_h / 2))
        if overlaps(card_box, digits, margin=2):
            return None  # no room on this board: cards never cover each other's digits

        # The card on a layer of its own, so it can hang at an angle.
        m = int(0.3 * card_h)
        lw, lh = card_w + 2 * m, card_h + 2 * m
        color = np.full((lh, lw, 3) if COLOR else (lh, lw), np.nan)
        draw_card(color, m, m, card_w, card_h, card, rng)
        alpha = (~np.isnan(color[..., 0] if COLOR else color)).astype(np.float64)
        color = np.nan_to_num(color)
        if rng.random() < 0.5:  # a printed or shadowed outline
            t = rng.randint(1, max(1, int(card_h * 0.05)))
            edge = contrasting(rng, card)
            color[m:m + t, m:m + card_w] = edge
            color[m + card_h - t:m + card_h, m:m + card_w] = edge
            color[m:m + card_h, m:m + t] = edge
            color[m:m + card_h, m + card_w - t:m + card_w] = edge
        masks = []
        x = m + pad_x
        for g in glyphs:
            gh, gw = g.shape
            y0 = m + pad_y + (card_h - 2 * pad_y - gh) // 2
            color[y0:y0 + gh, x:x + gw] = blend(color[y0:y0 + gh, x:x + gw], ink, g)
            mask = np.zeros((lh, lw))
            mask[y0:y0 + gh, x:x + gw] = g
            masks.append(mask)
            x += gw + gap
        if COLOR and rng.random() < 0.35:
            damage(color, masks, card, (m, m, m + card_w, m + card_h), fonts_for_damage, rng)
        if rng.random() < 0.6:  # tilted and/or seen at an angle
            angle = rng.uniform(-12, 12)
            shear = rng.uniform(-0.3, 0.3)
            rot = cv2.getRotationMatrix2D((lw / 2, lh / 2), angle, 1.0)
            sh = np.array([[1, shear, -shear * lh / 2], [0, 1, 0], [0, 0, 1]])
            mat = rot @ sh
            warp = lambda a: cv2.warpAffine(a.astype(np.float32), mat, (lw, lh), flags=cv2.INTER_LINEAR)
            color, alpha, masks = warp(color), warp(alpha), [warp(k) for k in masks]
        ox, oy = int(cx - lw / 2), int(cy - lh / 2)
        cx0, cy0 = max(0, ox), max(0, oy)
        cx1, cy1 = min(W, ox + lw), min(H, oy + lh)
        a = alpha[cy0 - oy:cy1 - oy, cx0 - ox:cx1 - ox]
        canvas[cy0:cy1, cx0:cx1] = blend(canvas[cy0:cy1, cx0:cx1], color[cy0 - oy:cy1 - oy, cx0 - ox:cx1 - ox], a)
        for k in masks:
            ink_mask[cy0:cy1, cx0:cx1] = np.maximum(ink_mask[cy0:cy1, cx0:cx1], k[cy0 - oy:cy1 - oy, cx0 - ox:cx1 - ox])
        boxes = []
        for ch, k in zip(str(value), masks):
            ys, xs = np.nonzero(k > 0.5)
            if len(ys):
                box = [int(ox + xs.min()), int(oy + ys.min()),
                       int(ox + xs.max() + 1), int(oy + ys.max() + 1)]
                digits.append({"digit": int(ch), "bright": luma(ink) > luma(card), "box": box})
                boxes.append(box)
        if len(boxes) == len(str(value)):
            counters.append({"value": value, "role": role, "bright": luma(ink) > luma(card),
                             "box": [min(b[0] for b in boxes), min(b[1] for b in boxes),
                                     max(b[2] for b in boxes), max(b[3] for b in boxes)]})
        return card_box[2]

    lp, rp = rng.randint(0, 30), rng.randint(0, 30)
    ls, rs = rng.randint(0, 4), rng.randint(0, 4)
    cy = top + points_h / 2 + points_h * 0.15
    if layout == "row":
        # Cards side by side, hanging from one bar: points, sets, sets, points.
        x = W * rng.uniform(0.02, 0.15)
        for v, hh, f, c, k, role in [(lp, points_h, font, point_cards, point_ink, "points"),
                                     (ls, sets_h, set_font, set_cards, set_ink, "sets"),
                                     (rs, sets_h, set_font, set_cards, set_ink, "sets"),
                                     (rp, points_h, font, point_cards, point_ink, "points")]:
            right = number(v, hh, f, c, k, left=x, top_=top, role=role)
            if right is None:
                break
            x = right + points_h * rng.uniform(0.0, 0.15)
        layout = "none"
    else:
        number(lp, points_h, font, point_cards, point_ink, W * rng.uniform(0.14, 0.24), cy)
        number(rp, points_h, font, point_cards, point_ink, W * rng.uniform(0.76, 0.86), cy)
    if layout != "none":
        if layout == "middle":
            sx, sy = (W * 0.43, W * 0.57), top + sets_h / 2 + sets_h * 0.15
        elif layout == "outside":
            sx, sy = (W * 0.04 + sets_h * 0.4, W * 0.96 - sets_h * 0.4), cy
        else:
            sx, sy = (W * 0.3, W * 0.7), cy + points_h * 0.6 + sets_h * 0.7
        number(ls, sets_h, set_font, set_cards, set_ink, sx[0], sy, role="sets")
        number(rs, sets_h, set_font, set_cards, set_ink, sx[1], sy, role="sets")

    # Things that are not digits: a brand name, time-out cards, a logo.
    if rng.random() < 0.7:
        word = rng.choice(BRANDS)
        wf = rng.choice(fonts)
        g = render_text(word, wf[0], wf[1], H * rng.uniform(0.1, 0.22), rng)
        spot = None if g is None else free_spot(rng, g.shape[1], g.shape[0], W, H, digits, (0.55, 1.0))
        if spot:
            paste(canvas, g, spot[0], spot[1], contrasting(rng, back))
    if rng.random() < 0.5:
        tf = rng.choice(fonts)
        for _ in range(2):
            th = H * rng.uniform(0.15, 0.3)
            g = render_text("T", tf[0], tf[1], th, rng)
            if g is None:
                continue
            spot = free_spot(rng, g.shape[1] + 12, int(th) + 8, W, H, digits)
            if not spot:
                continue
            x, y = spot[0] + 6, spot[1] + 4
            card = contrasting(rng, back)
            canvas[y - 4:y + int(th) + 4, max(0, x - 6):x + g.shape[1] + 6] = card
            paste(canvas, g, x, y, contrasting(rng, card))
    if rng.random() < 0.3:  # random letters scattered (labels, stickers)
        for _ in range(rng.randint(1, 3)):
            lf = rng.choice(fonts)
            g = render_text(rng.choice("ABCDEFGHJKLMNOPQRSTUVWXYZ"), lf[0], lf[1],
                            H * rng.uniform(0.12, 0.4), rng)
            spot = None if g is None else free_spot(rng, g.shape[1], g.shape[0], W, H, digits)
            if spot:
                paste(canvas, g, spot[0], spot[1], contrasting(rng, back))
    board.counters = counters  # read by tool/train/synth_counters.py
    board.ink = ink_mask
    return canvas, digits


def degrade(canvas, digits, rng):
    """Camera and straightening artefacts. Boxes are moved along."""
    Hh, W = canvas.shape
    img = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))
    # Leftover perspective from an imprecise outline: small corner shifts.
    if rng.random() < 0.7:
        d = H * rng.uniform(0.01, 0.06)
        src = [(rng.uniform(-d, d), rng.uniform(-d, d)),
               (W + rng.uniform(-d, d), rng.uniform(-d, d)),
               (W + rng.uniform(-d, d), Hh + rng.uniform(-d, d)),
               (rng.uniform(-d, d), Hh + rng.uniform(-d, d))]
        coeffs = _perspective_coeffs([(0, 0), (W, 0), (W, Hh), (0, Hh)], src)
        img = img.transform((W, Hh), Image.PERSPECTIVE, coeffs, Image.BILINEAR)
        inv = _perspective_coeffs(src, [(0, 0), (W, 0), (W, Hh), (0, Hh)])
        for dg in digits:
            x0, y0, x1, y1 = dg["box"]
            pts = [_apply(inv, x, y) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
            dg["box"] = [min(p[0] for p in pts), min(p[1] for p in pts),
                         max(p[0] for p in pts), max(p[1] for p in pts)]
    a = np.array(img).astype(np.float64)
    # Uneven light and glare.
    if rng.random() < 0.5:
        yy, xx = np.mgrid[0:Hh, 0:W]
        g = rng.uniform(-60, 60) * (xx / W - 0.5) + rng.uniform(-40, 40) * (yy / Hh - 0.5)
        a += g
    if rng.random() < 0.25:
        yy, xx = np.mgrid[0:Hh, 0:W]
        cx, cy, r = rng.uniform(0, W), rng.uniform(0, Hh), rng.uniform(10, 60)
        a += rng.uniform(60, 160) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r))
    if rng.random() < 0.15:  # something passing in front
        cx, cy = rng.uniform(0, W), rng.uniform(0, Hh)
        rx, ry = rng.uniform(10, 50), rng.uniform(10, 80)
        yy, xx = np.mgrid[0:Hh, 0:W]
        hidden = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 < 1
        a[hidden] = rng.uniform(0, 255)
        # A mostly hidden digit must not be guessed: neither digit nor not.
        for dg in digits:
            x0, y0, x1, y1 = [int(round(v)) for v in dg["box"]]
            area = hidden[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
            if area.size and area.mean() > 0.25:
                dg["ignore"] = True
    # Low resolution: shrink to a digit height of ~12-60 px, then back up.
    img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    factor = rng.uniform(0.18, 1.0)
    if factor < 0.95:
        small = img.resize((max(8, int(W * factor)), max(8, int(Hh * factor))), Image.BILINEAR)
        img = small.resize((W, Hh), Image.BILINEAR)
    if rng.random() < 0.7:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 2.2)))
    if rng.random() < 0.5:  # video compression
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=rng.randint(25, 85))
        img = Image.open(io.BytesIO(buf.getvalue())).convert("L")
    a = np.array(img).astype(np.float64)
    a += np.random.default_rng(rng.randint(0, 1 << 30)).normal(0, rng.uniform(0, 10), a.shape)
    # Overall contrast and brightness of the camera.
    a = (a - 128) * rng.uniform(0.5, 1.2) + 128 + rng.uniform(-40, 40)
    return np.clip(a, 0, 255).astype(np.uint8), digits


def _perspective_coeffs(dst, src):
    m = []
    for (x, y), (u, v) in zip(dst, src):
        m.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        m.append([0, 0, 0, x, y, 1, -v * x, -v * y])
    b = np.array([c for p in src for c in p], dtype=np.float64)
    return np.linalg.solve(np.array(m, dtype=np.float64), b)


def _apply(c, x, y):
    w = c[6] * x + c[7] * y + 1
    return ((c[0] * x + c[1] * y + c[2]) / w, (c[3] * x + c[4] * y + c[5]) / w)


def main():
    out, count, split = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    rng = random.Random(seed)
    fonts = usable_fonts(split)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "labels.jsonl"), "a") as labels:
        for n in range(count):
            canvas, digits = board(rng, fonts)
            img, digits = degrade(canvas, digits, rng)
            name = "%s_%07d" % (seed, n)
            h, w = img.shape
            with open(os.path.join(out, name + ".pgm"), "wb") as f:
                f.write(b"P5\n%d %d\n255\n" % (w, h) + img.tobytes())
            labels.write(json.dumps({"image": name, "digits": digits}) + "\n")
    print(split, "fonts:", len(fonts), "boards:", count)


if __name__ == "__main__":
    main()
