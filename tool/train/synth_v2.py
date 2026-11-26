"""Synthetic counter crops, second generation: many more kinds of board,
colour, light and things in the way than tool/train/synth_counters.py.

    python tool/train/synth_v2.py <out.npz> <boards> <split> <seed> [preview.png]

The output has what synth_counters.py writes (x: 3 x 40 x 80 Y, U, V
crops cut as the phone cuts them; y: the number 0-39, or 40 when a person
could not read it; role: 0 points, 1 sets; digit_px: the digits' height in
camera pixels) and what went into each crop, so results can be broken down
by condition, or labels redrawn with other limits (relabel()): value
(the number on the counter, -1 for a decoy), counter_px (its digits'
height in camera pixels), family (FAMILIES), flags
(bits of FLAGS), why (WHY: why a crop is unreadable) and the worst digit's
hidden (share of its ink covered), contrast and shape (digit_metrics).

What it adds to synth_counters.py:
- Board families: flip cards (one card per number, or one flap per digit),
  hanging number plates, number drums, 7-segment LED and LCD panels,
  dot-matrix LEDs, screens, handwriting on white and chalk boards,
  magnetic numbers, and synth_boards.py's boards as they were ("legacy").
- Real board layouts: counters side by side as on table-top boards
  (points, sets, sets, points or the other way round), sets above or
  below, players above each other, team boards; a bar the cards hang from,
  labels such as HOME and GUEST, logos, time-out cards.
- Cards: rounded, bordered, split in the middle, stacked, rings and
  spirals, drop shadows, gloss, metal and wood; digits outlined,
  shadowed, extruded, stencilled, slanted, bolder or lighter; values up
  to 39 and sets up to 9.
- In the way: umpires' hands on the cards (flipping, holding, pointing)
  with their shadows, cards caught mid-flip, arms, heads, bodies with
  shirt numbers, rackets, balls, towels, bottles, the net, barriers,
  the edge of the picture.
- Light: fluorescent tubes, windows and LED panels mirrored in glossy
  surfaces, cards turned white by a reflection, hot spots, haze, lens
  flare, blooming, hard and soft shadows, colour temperatures, flicker
  bands, low light, overexposure.
- Camera: defocus, shake, chromatic aberration, vignetting, digital
  zoom, noise reduction and sharpening, JPEG (twice, for streams), video
  range, the user's outline and the layout further off now and then.

A counter is unreadable (WHY) when any of its digits is more than
HIDDEN_LIMIT covered, no longer stands out from its card
(CONTRAST_LIMIT), has lost its shape (SHAPE_LIMIT), is under
MIN_DIGIT_PX tall in the camera, or is partly outside the crop; when its card is
mid-flip or its drum mid-turn; or when the crop is not of a counter at
all (a decoy: a label or a logo where a layout could put a counter).

Fonts are split by family as in synth_boards.py: val and test boards only
use font families never seen in training. Each shard draws from its own
sample of its split's fonts (FONTS_PER_SHARD), so their digits are drawn
once per shard.
"""
import colorsys
import io
import math
import os
import random
import re
import sys
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synth_boards as sb  # noqa: E402
import synth_counters as sc  # noqa: E402

sb.COLOR = True
cv2.setNumThreads(1)  # one process per core (gen_counters.py)

CROP_H, CROP_W, UNREADABLE = sc.CROP_H, sc.CROP_W, sc.UNREADABLE
H = 200  # the straightened board's height, as in the app
OVERHANG = H  # how far hands and turning cards may reach beyond the board
HIDDEN_LIMIT = 0.25  # share of a digit's ink that may be covered
CONTRAST_LIMIT = 0.6  # see digit_metrics() (blind readers read nothing below it)
SHAPE_LIMIT = 0.3  # see shape_score()
MIN_DIGIT_PX = 7.0  # smaller digits (in camera pixels) are unreadable: blind readers read none
FONTS_PER_SHARD = 150
# How hard each board's conditions are: effects happen this many times as
# often (clean, ordinary, harsh boards), so they pile up less often.
SEVERITY = [(0.35, 30), (0.85, 50), (1.6, 20)]
_severity = [1.0]


def chance(rng, p):
    """Whether an effect of base probability p happens on this board."""
    return rng.random() < min(1.0, p * _severity[0])

FAMILIES = ["flip", "flaps", "plates", "drum", "seg7", "lcd", "dots", "screen",
            "handwritten", "magnets", "legacy"]
FAMILY_WEIGHTS = [27, 10, 6, 5, 9, 4, 4, 7, 8, 4, 16]
FLAGS = {name: 1 << i for i, name in enumerate([
    # in the way
    "hand", "flip", "arm", "head", "body", "object", "net", "barrier", "edge", "near_hand",
    # light
    "tube", "window", "ledgrid", "sheen", "card_glare", "hotspot", "haze", "flare", "bloom",
    "shadow", "tint", "flicker", "low_light", "overexposed",
    # camera
    "defocus", "motion", "zoom", "sharpen", "denoise", "jpeg", "jpeg2", "video_range",
    "aberration", "vignette", "far_off",
    # board
    "damage", "outline", "shadowed", "extruded", "stencil", "slanted", "split", "zero",
    "decoy", "blank", "clean", "harsh",
])}
WHY = ["readable", "hidden", "contrast", "shape", "outside", "flip", "drum", "decoy", "blank", "small"]
LEGIBILITY = [0, 1, 2, 3, 9]  # WHY: the reasons relabel() can redraw

LABEL_WORDS = ["HOME", "GUEST", "HEIM", "GAST", "CASA", "FORA", "VISITANTE", "LOCAL", "PLAYER", "SET",
               "SETS", "GAMES", "GAME", "SATZ", "POINTS", "PONTOS", "SCORE", "TTC", "ESV", "SC", "TSV",
               "CLUB", "TEAM", "A", "B", "X", "Y", "LEFT", "RIGHT", "SERVE", "TIME", "MATCH"]
NAMES = ["SILVA", "MARTINS", "OVTCHAROV", "MA", "FAN", "BOLL", "LEBRUN", "COSTA", "SANTOS", "WANG",
         "MOREGARD", "CALDERANO", "HARIMOTO", "FREITAS", "LIN", "OLIVEIRA", "PEREIRA", "MULLER"]

# Board, points card, points digit, sets card, sets digit (RGB): real
# boards and common club and brand boards.
SCHEMES = [tuple(s) for s in sb.BOARD_SCHEMES] + [
    ((25, 25, 25), (250, 250, 250), (15, 15, 15), (250, 250, 250), (200, 25, 30)),    # table-top, red sets
    ((40, 60, 120), (250, 250, 250), (15, 15, 15), (210, 40, 40), (250, 250, 250)),
    ((60, 60, 65), (200, 50, 40), (245, 245, 245), (200, 50, 40), (245, 245, 245)),   # grey, red cards
    ((60, 140, 70), (245, 245, 245), (20, 20, 20), (20, 20, 20), (245, 245, 245)),
    ((0, 50, 120), (0, 50, 120), (250, 250, 250), (250, 250, 250), (0, 50, 120)),
    ((15, 15, 15), (15, 15, 15), (250, 200, 0), (15, 15, 15), (250, 200, 0)),
    ((230, 230, 230), (20, 20, 20), (250, 250, 250), (20, 20, 20), (250, 250, 250)),
    ((180, 20, 30), (250, 250, 250), (180, 20, 30), (250, 250, 250), (20, 20, 20)),
    ((20, 20, 70), (240, 240, 240), (20, 20, 70), (240, 200, 0), (20, 20, 70)),
    ((90, 90, 95), (250, 250, 245), (10, 60, 160), (250, 250, 245), (200, 30, 30)),
    ((240, 120, 20), (250, 250, 250), (20, 20, 20), (20, 20, 20), (250, 250, 250)),
    ((20, 100, 160), (250, 250, 250), (20, 100, 160), (250, 250, 250), (230, 120, 20)),
    ((120, 40, 140), (250, 250, 250), (120, 40, 140), (250, 250, 250), (20, 20, 20)),
    ((245, 245, 240), (20, 110, 60), (250, 250, 250), (200, 30, 30), (250, 250, 250)),
    ((40, 40, 40), (250, 240, 200), (30, 30, 30), (250, 240, 200), (180, 30, 30)),
    ((10, 40, 30), (240, 240, 240), (10, 40, 30), (240, 240, 240), (200, 30, 30)),
    ((200, 200, 205), (30, 30, 35), (250, 250, 250), (200, 30, 35), (250, 250, 250)),
    ((25, 30, 90), (250, 220, 0), (25, 30, 90), (250, 250, 250), (25, 30, 90)),
    ((150, 20, 20), (20, 20, 20), (250, 250, 250), (250, 250, 250), (150, 20, 20)),
    ((70, 70, 70), (240, 240, 240), (20, 20, 20), (240, 240, 240), (20, 20, 20)),
    ((0, 90, 70), (250, 250, 250), (0, 90, 70), (250, 230, 60), (0, 90, 70)),
    ((250, 250, 250), (0, 70, 160), (250, 250, 250), (230, 30, 40), (250, 250, 250)),
    ((35, 35, 35), (60, 120, 200), (250, 250, 250), (230, 60, 50), (250, 250, 250)),
    ((210, 190, 150), (250, 250, 245), (30, 30, 30), (250, 250, 245), (160, 20, 20)),  # wood frame
    ((120, 80, 50), (240, 235, 220), (20, 20, 20), (240, 235, 220), (20, 20, 20)),
    ((50, 50, 140), (240, 240, 240), (200, 20, 30), (240, 240, 240), (20, 20, 120)),
    ((20, 20, 20), (20, 120, 60), (250, 250, 250), (20, 120, 60), (250, 250, 250)),
    ((255, 210, 0), (20, 20, 20), (255, 210, 0), (250, 250, 250), (20, 20, 20)),
    ((0, 140, 200), (250, 250, 250), (0, 50, 100), (250, 250, 250), (220, 30, 30)),
    ((80, 30, 30), (240, 225, 200), (80, 30, 30), (240, 225, 200), (30, 30, 30)),
]
# Light to dark (Fitzpatrick I-VI and between).
SKIN = [(255, 224, 196), (241, 194, 160), (234, 186, 150), (224, 172, 138), (198, 134, 96),
        (176, 118, 82), (150, 96, 62), (124, 76, 48), (98, 60, 38), (72, 46, 30), (56, 36, 26)]
HAIR = [(20, 18, 16), (35, 28, 22), (55, 38, 26), (90, 62, 40), (190, 160, 110), (150, 150, 150),
        (140, 62, 32), (220, 220, 215)]
UNIFORM = [(20, 30, 60), (20, 20, 22), (90, 90, 95), (240, 240, 240), (30, 80, 160), (160, 25, 30),
           (35, 35, 80), (60, 20, 20)]
LIGHTS = {  # colour of the light (camera white balance off by this much)
    "tungsten": (1.0, 0.82, 0.58), "halogen": (1.0, 0.9, 0.75), "fluorescent": (0.93, 1.0, 0.88),
    "daylight": (0.92, 0.97, 1.05), "cool_led": (0.86, 0.95, 1.1), "sodium": (1.0, 0.72, 0.38),
    "neutral": (1.0, 1.0, 1.0)}

# 7-segment digits (segments a-g; 6, 7 and 9 with or without their tails).
SEG7 = {"0": "abcdef", "1": "bc", "2": "abdeg", "3": "abcdg", "4": "bcfg", "5": "acdfg",
        "6": ("acdefg", "cdefg"), "7": ("abc", "abcf"), "8": "abcdefg", "9": ("abcdfg", "abcfg")}
# 5 x 7 dot-matrix digits (0 with or without its slash).
DOTS = {
    "0": (["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
          ["01110", "10001", "10001", "10001", "10001", "10001", "01110"]),
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00010", "00100", "01000", "11111"],
    "3": ["11111", "00010", "00100", "00010", "00001", "10001", "01110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "6": ["00110", "01000", "10000", "11110", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
}


# ---------------------------------------------------------------- colours

def colour(c):
    return np.asarray(c, np.float32)


def jitter(rng, c, amount=0.12, shift=12):
    return np.clip(colour(c) * rng.uniform(1 - amount, 1 + amount) + rng.uniform(-shift, shift), 0, 255)


def luma(c):
    return float(np.dot(c, (0.299, 0.587, 0.114)))


def hsv(h, s, v):
    return colour(colorsys.hsv_to_rgb(h % 1.0, s, v)) * 255


def contrasting(rng, base, mode="any"):
    """A colour that stands out from `base`: by brightness, or (now and
    then) only by colour, like red digits on green cards."""
    base = colour(base)
    for _ in range(200):
        c = colour(sb.random_colour(rng))
        dl = abs(luma(c) - luma(base))
        if mode != "colour" and dl > rng.uniform(55, 130):
            return c
        if mode != "bright" and dl > 10 and np.linalg.norm(c - base) > 150 and \
                (mode == "colour" or rng.random() < 0.3):
            return c
    return colour((255, 255, 255)) if luma(base) < 128 else colour((15, 15, 15))


def palette(rng):
    """Board, points card, points digit, sets card, sets digit."""
    kind = rng.choices(["scheme", "neutral", "random", "harmonic", "colour_only", "neon", "pastel"],
                       [20, 9, 34, 16, 7, 6, 8])[0]
    if kind == "scheme":
        cols = [jitter(rng, c) for c in rng.choice(SCHEMES)]
        if rng.random() < 0.35:  # the same board in other colours
            turn = rng.uniform(-0.12, 0.12)
            cols = [colour(colorsys.hsv_to_rgb(*((lambda h, s_, v: ((h + turn) % 1, s_, v))(
                *colorsys.rgb_to_hsv(*(c / 255)))))) * 255 for c in cols]
        return cols
    if kind == "neutral":
        light, dark = colour([rng.uniform(205, 255)] * 3), colour([rng.uniform(0, 60)] * 3)
        card, ink = (light, dark) if rng.random() < 0.6 else (dark, light)
        board = colour([rng.uniform(0, 255)] * 3)
        set_card, set_ink = (card, ink) if rng.random() < 0.5 else (card, contrasting(rng, card))
        return [board, card, ink, set_card, set_ink]
    if kind == "harmonic":
        h0, s0 = rng.random(), rng.uniform(0.4, 1)
        board = hsv(h0, s0, rng.uniform(0.2, 0.9))
        card = hsv(h0 + rng.choice([0, 0.5, 1 / 3, -1 / 3]), rng.uniform(0, 0.8), rng.uniform(0.6, 1))
        ink = contrasting(rng, card, "bright")
        return [board, card, ink, card if rng.random() < 0.5 else hsv(h0 + 0.5, 0.8, 0.8),
                contrasting(rng, card, "bright")]
    if kind == "colour_only":
        card = hsv(rng.random(), rng.uniform(0.5, 1), rng.uniform(0.5, 0.9))
        ink = contrasting(rng, card, "colour")
        return [colour(sb.random_colour(rng)), card, ink, card, ink]
    if kind == "neon":
        ink = hsv(rng.choice([0.0, 0.08, 0.15, 0.33, 0.5, 0.83]), 1, 1)
        card = colour([rng.uniform(0, 40)] * 3)
        return [colour([rng.uniform(0, 50)] * 3), card, ink, card, hsv(rng.random(), 1, 1)]
    if kind == "pastel":
        card = hsv(rng.random(), rng.uniform(0.1, 0.35), rng.uniform(0.85, 1))
        ink = hsv(rng.random(), rng.uniform(0.5, 1), rng.uniform(0.15, 0.55))
        return [hsv(rng.random(), 0.25, 0.9), card, ink, card, ink]
    card = colour(sb.random_colour(rng))
    set_card = colour(sb.random_colour(rng)) if rng.random() < 0.5 else card
    return [colour(sb.random_colour(rng)), card, contrasting(rng, card), set_card, contrasting(rng, set_card)]


def skin_tone(rng):
    i = rng.uniform(0, len(SKIN) - 1)
    a, b = colour(SKIN[int(i)]), colour(SKIN[min(len(SKIN) - 1, int(i) + 1)])
    c = a + (b - a) * (i - int(i))
    return np.clip(c * rng.uniform(0.85, 1.1) * colour([rng.uniform(0.97, 1.06), 1, rng.uniform(0.92, 1.03)]),
                   0, 255)


def soft_noise(npr, h, w, cell):
    """Smooth noise in 0..1 with features about `cell` pixels wide."""
    small = npr.random((max(2, int(h / cell) + 2), max(2, int(w / cell) + 2))).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC).clip(0, 1)


# ---------------------------------------------------------------- fonts

def font_categories(fonts):
    """Google Fonts' category of each font ("HANDWRITING", "SANS_SERIF",
    ...; "OTHER" for system fonts)."""
    out = {}
    for path, index in fonts:
        cat = "OTHER"
        meta = os.path.join(os.path.dirname(path), "METADATA.pb")
        if os.path.exists(meta):
            m = re.search(r'category:\s*"(\w+)"', open(meta, encoding="utf-8", errors="ignore").read())
            if m:
                cat = m.group(1)
        out.setdefault(cat, []).append([path, index])
    return out


class Glyphs:
    """Characters of the shard's fonts, drawn once (white on black, cut to
    their ink, 160 px tall) and scaled when needed."""

    def __init__(self):
        self.fonts, self.cache = {}, {}

    def get(self, font, ch):
        key = (font[0], font[1], ch)
        if key not in self.cache:
            a = None
            try:
                f = self.fonts.get((font[0], font[1]))
                if f is None:
                    f = self.fonts[(font[0], font[1])] = ImageFont.truetype(font[0], 160, index=font[1])
                box = f.getbbox(ch)
                w, h = box[2] - box[0] + 20, box[3] - box[1] + 20
                if 0 < w < 2000 and 0 < h < 2000:
                    img = Image.new("L", (w, h), 0)
                    ImageDraw.Draw(img).text((10 - box[0], 10 - box[1]), ch, font=f, fill=255)
                    a = np.array(img)
                    ys, xs = np.nonzero(a > 40)
                    a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1] if len(ys) > 4 else None
                    if a is not None and ch.isdigit() and a.shape[0] < 0.3 * a.shape[1]:
                        a = None  # not a digit's shape
            except Exception:
                a = None
            self.cache[key] = a
        return self.cache[key]

    def mask(self, font, ch, height, widen=1.0):
        a = self.get(font, ch)
        if a is None:
            return None
        h = max(2, int(round(height)))
        w = max(1, int(round(a.shape[1] * h / a.shape[0] * widen)))
        out = cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA if h < a.shape[0] else cv2.INTER_LINEAR)
        return out.astype(np.float32) / 255

    def text(self, font, text, height, rng=None, spacing=0.1):
        """A word as one mask (letters side by side, no kerning)."""
        h = max(2, int(round(height)))
        parts = []
        for ch in text:
            m = np.zeros((h, max(1, int(0.35 * h))), np.float32) if ch == " " else self.mask(font, ch, h)
            if m is None:
                return None
            parts += [m, np.zeros((h, max(1, int(spacing * h))), np.float32)]
        return np.hstack(parts[:-1]) if parts else None


GLYPHS = Glyphs()


# ---------------------------------------------------------------- layers

class Layer:
    """Something drawn on its own before it goes on the board (a card, a
    hand): colour (premultiplied by opacity), opacity, gloss (how
    mirror-like), the masks of the digits on it, marks (other ink on it:
    rings, shadows of the digits, the next digits on a drum) and its face
    (the card's own surface; None: all of it)."""

    def __init__(self, h, w):
        self.rgb = np.zeros((h, w, 3), np.float32)
        self.alpha = np.zeros((h, w), np.float32)
        self.gloss = np.zeros((h, w), np.float32)
        self.marks = np.zeros((h, w), np.float32)
        self.face = None
        self.digits = []

    def mark(self, mask):
        self.marks = np.maximum(self.marks, np.clip(mask, 0, 1))

    def crop(self, y0, y1, x0, x1):
        """A view of part of the layer."""
        out = Layer.__new__(Layer)
        sl = (slice(y0, y1), slice(x0, x1))
        out.rgb, out.alpha, out.gloss, out.marks = self.rgb[sl], self.alpha[sl], self.gloss[sl], self.marks[sl]
        out.face = None if self.face is None else self.face[sl]
        out.digits = [d[sl] for d in self.digits]
        return out

    @property
    def h(self):
        return self.alpha.shape[0]

    @property
    def w(self):
        return self.alpha.shape[1]

    def fill(self, mask, c, gloss=None, sl=None):
        """Paints `c` (a colour or an image) where `mask` (0..1), within the
        slice `sl` of the layer if given."""
        sl = sl or (slice(None), slice(None))
        m = mask[..., None]
        self.rgb[sl] = self.rgb[sl] * (1 - m) + c * m
        self.alpha[sl] = self.alpha[sl] * (1 - mask) + mask
        if gloss is not None:
            self.gloss[sl] = self.gloss[sl] * (1 - mask) + gloss * mask

    def warp(self, mat, size=None, perspective=False):
        size = size or (self.w, self.h)
        f = cv2.warpPerspective if perspective else cv2.warpAffine
        out = Layer.__new__(Layer)
        out.rgb = f(self.rgb, mat, size, flags=cv2.INTER_LINEAR)
        out.alpha = f(self.alpha, mat, size, flags=cv2.INTER_LINEAR)
        out.gloss = f(self.gloss, mat, size, flags=cv2.INTER_LINEAR)
        out.marks = f(self.marks, mat, size, flags=cv2.INTER_LINEAR)
        out.face = None if self.face is None else f(self.face, mat, size, flags=cv2.INTER_LINEAR)
        out.digits = [f(d, mat, size, flags=cv2.INTER_LINEAR) for d in self.digits]
        return out


class Board:
    """A straightened board being drawn: colour, the digits' ink and which
    digit it belongs to, gloss, what covers it, its counters."""

    def __init__(self, w, back):
        self.w = w
        self.rgb = np.empty((H, w, 3), np.float32)
        self.rgb[:] = back
        self.ink = np.zeros((H, w), np.float32)
        self.ids = np.zeros((H, w), np.int16)
        self.gloss = np.zeros((H, w), np.float32)
        self.hidden = np.zeros((H, w), np.float32)
        self.cards = np.zeros((H, w), np.int16)  # whose card each pixel is (counter index + 1)
        self.marks = np.zeros((H, w), np.float32)
        self.overhang = []  # parts of hands and cards beyond the board (extended coordinates)
        self.pending_hands = []  # hands turning cards, drawn once every card is up
        self.boxes = [None]  # digit id -> box
        self.counters = []
        self.decoys = []  # (box, height) of things that are not counters
        self.flags = 0
        self.back = colour(back)

    def paste(self, L, x, y, cover=False, card=None):
        """Composites layer L with its top-left corner at (x, y); its
        digits become the board's (their ids are returned, None for one
        that ended up outside). With `cover`, it hides what is beneath;
        with `card`, its face is that counter's card."""
        x, y = int(round(x)), int(round(y))
        x0, y0, x1, y1 = max(0, x), max(0, y), min(self.w, x + L.w), min(H, y + L.h)
        if x1 <= x0 or y1 <= y0:
            return [None] * len(L.digits)
        ls, bs = (slice(y0 - y, y1 - y), slice(x0 - x, x1 - x)), (slice(y0, y1), slice(x0, x1))
        a = L.alpha[ls]
        self.rgb[bs] = self.rgb[bs] * (1 - a[..., None]) + L.rgb[ls]
        self.gloss[bs] = self.gloss[bs] * (1 - a) + L.gloss[ls]
        self.marks[bs] = np.maximum(self.marks[bs] * (1 - a), L.marks[ls])
        if card is not None:
            face = a if L.face is None else L.face[ls]
            self.cards[bs][face > 0.5] = card
        if cover:
            self.hidden[bs] = np.maximum(self.hidden[bs], a)
        ids = []
        for d in L.digits:
            m = d[ls]
            on = m > 0.5
            if on.sum() < 6 or on.sum() < 0.97 * (d > 0.5).sum():
                ids.append(None)
                continue
            rows_on, rows_any = np.nonzero(on.any(axis=1))[0], np.nonzero((m > 0.05).any(axis=1))[0]
            if rows_on[-1] - rows_on[0] < 0.6 * (rows_any[-1] - rows_any[0]):
                ids.append(None)  # strokes too faint or thin to be its shape (a hairline font)
                continue
            k = len(self.boxes)
            self.ink[bs] = np.maximum(self.ink[bs], m)
            self.ids[bs][on] = k
            self.hidden[bs][m > 0.05] = 0  # on top of whatever was there
            ys, xs = np.nonzero(on)
            self.boxes.append((x0 + xs.min(), y0 + ys.min(), x0 + xs.max() + 1, y0 + ys.max() + 1))
            ids.append(k)
        return ids

    def paste_ext(self, L, cover=False, card=None):
        """paste() for a layer in extended coordinates (the board with
        OVERHANG pixels round it, as from extended()): what is on the
        board goes on it, the rest is kept for the camera."""
        M = OVERHANG
        ids = self.paste(L.crop(M, M + H, M, M + self.w), 0, 0, cover, card)
        alpha = L.alpha.copy()
        alpha[M:M + H, M:M + self.w] = 0
        if alpha.max() > 0.02:
            rgb = L.rgb.copy()
            rgb[M:M + H, M:M + self.w] = 0
            self.overhang.append((rgb, alpha))
        return ids

    def extended(self):
        """Size of the extended canvas and the shift into it."""
        M = OVERHANG
        return (self.w + 2 * M, H + 2 * M), np.float32([[1, 0, M], [0, 1, M], [0, 0, 1]])

    def add_counter(self, value, role, ids, card, label=None, flags=0, why=0):
        if label is None and (not ids or any(k is None for k in ids)):
            return  # partly off the board
        boxes = [self.boxes[k] for k in ids if k is not None]
        if boxes:
            box = (min(b[0] for b in boxes), min(b[1] for b in boxes),
                   max(b[2] for b in boxes), max(b[3] for b in boxes))
        else:  # mid-flip: the card's place, the digits' usual size
            x0, y0, x1, y1 = card
            dh = (y1 - y0) / 1.35
            box = ((x0 + x1) / 2 - 0.4 * dh, (y0 + y1) / 2 - dh / 2, (x0 + x1) / 2 + 0.4 * dh, (y0 + y1) / 2 + dh / 2)
        self.counters.append({"value": value, "role": role, "ids": [k for k in ids if k is not None],
                              "box": box, "card": card, "label": label, "flags": flags, "why": why})


# ---------------------------------------------------------------- shapes

def poly_mask(h, w, pts, value=1.0, mask=None):
    m = np.zeros((h, w), np.float32) if mask is None else mask
    cv2.fillPoly(m, [np.round(np.asarray(pts) * 16).astype(np.int32)], value, cv2.LINE_AA, shift=4)
    return m


def rounded_rect(h, w, x0, y0, x1, y1, r, mask=None):
    r = max(0.0, min(r, (x1 - x0) / 2, (y1 - y0) / 2))
    if r < 1:
        pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    else:
        pts = []
        for cx, cy, a0 in ((x1 - r, y0 + r, 270), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90), (x0 + r, y0 + r, 180)):
            for a in range(a0, a0 + 91, 15):
                pts.append((cx + r * math.cos(math.radians(a)), cy + r * math.sin(math.radians(a))))
    return poly_mask(h, w, pts, mask=mask)


def capsule(m, p0, p1, width, value=1.0):
    """A thick line with round ends (fingers, arms) into mask m."""
    p0, p1 = np.float32(p0), np.float32(p1)
    t = max(1, int(round(width)))
    cv2.line(m, tuple(np.round(p0 * 16).astype(int)), tuple(np.round(p1 * 16).astype(int)), value, t,
             cv2.LINE_AA, shift=4)
    for p in (p0, p1):
        cv2.circle(m, tuple(np.round(p * 16).astype(int)), int(round(width / 2 * 16)), value, -1, cv2.LINE_AA,
                   shift=4)
    return m


def motion_kernel(length, angle):
    n = max(3, int(round(length)) | 1)
    k = np.zeros((n, n), np.float32)
    k[n // 2, :] = 1
    rot = cv2.getRotationMatrix2D(((n - 1) / 2, (n - 1) / 2), angle, 1.0)
    k = cv2.warpAffine(k, rot, (n, n))
    return k / max(1e-6, k.sum())


def disc_kernel(r):
    n = int(math.ceil(r)) * 2 + 1
    k = np.zeros((n, n), np.float32)
    cv2.circle(k, (n // 2 * 16, n // 2 * 16), int(r * 16), 1.0, -1, cv2.LINE_AA, shift=4)
    return k / max(1e-6, k.sum())


# ---------------------------------------------------------------- digits

class Style:
    """How one board looks: family, colours, card and digit design."""


def make_style(rng, family, fonts, cats):
    st = Style()
    st.family = family
    st.board, st.card, st.ink, st.set_card, st.set_ink = palette(rng)
    st.font = rng.choice(fonts)
    if family == "handwritten":
        hand_fonts = cats.get("HANDWRITING") or fonts
        st.font = rng.choice(hand_fonts)
    elif family == "screen" and cats.get("SANS_SERIF") and rng.random() < 0.7:
        st.font = rng.choice(cats["SANS_SERIF"])
    st.set_font = st.font if rng.random() < 0.65 else rng.choice(fonts)
    st.label_font = rng.choice(fonts)
    st.widen = rng.uniform(0.62, 1.25)
    st.weight = rng.choice([0, 0, 0, 0, rng.uniform(-0.05, -0.015), rng.uniform(0.015, 0.07)])
    st.slant = rng.uniform(0.08, 0.3) if rng.random() < 0.12 else 0.0
    st.digit_fx = rng.choices(["plain", "outline_fill", "outline", "shadow", "extrude", "stencil", "gradient"],
                              [63, 10, 1.5, 10, 4, 3, 6])[0]
    st.fx_colour = contrasting(rng, st.ink) if rng.random() < 0.7 else colour((15, 15, 15))
    st.gap = rng.uniform(-0.02, 0.18)
    st.pad_x = rng.uniform(0.06, 0.4)
    st.pad_y = rng.uniform(0.06, 0.28)
    st.min_card = rng.uniform(0.6, 1.4) if rng.random() < 0.5 else 0.0  # cards as wide as two digits
    st.corner = rng.choice([0, 0, rng.uniform(0.02, 0.18)])
    st.card_fill = rng.choices(["solid", "vgrad", "hgrad", "twotone", "texture", "metal", "wood"],
                               [45, 15, 6, 8, 14, 6, 6] if family == "plates" else [55, 15, 6, 10, 14, 0, 0])[0]
    st.border = rng.choices(["none", "line", "thick", "inner"], [55, 20, 13, 12])[0]
    st.border_colour = contrasting(rng, st.card) if rng.random() < 0.6 else st.card * rng.uniform(0.4, 0.8)
    st.binding = rng.choices(["none", "rings", "spiral", "holes"], [35, 38, 15, 12])[0] \
        if family in ("flip", "flaps") else "none"
    st.ring_colour = rng.choice([colour((180, 180, 185)), colour((30, 30, 30)), colour((240, 240, 240)),
                                 st.card * 0.5])
    st.stacked = rng.random() < 0.45 if family in ("flip", "flaps") else False
    st.split = rng.random() < 0.15 if family in ("flip", "flaps") else False
    st.drop_shadow = rng.random() < 0.4
    st.gloss = rng.choice([rng.uniform(0.05, 0.3), rng.uniform(0.4, 1.0), rng.uniform(0.6, 1.0)])
    st.panel_gloss = rng.uniform(0.0, 0.7)
    st.tilt = rng.random() < 0.55
    st.damage = rng.random() < 0.3
    st.zero = rng.random() < 0.35  # electronic: "05", flaps: a 0 flap
    st.bar = rng.random() < 0.5 if family in ("flip", "flaps", "plates") else False
    # Electronic panels.
    st.lit = rng.choice([colour((255, 30, 20)), colour((255, 140, 0)), colour((255, 200, 30)),
                         colour((40, 255, 60)), colour((240, 240, 255)), colour((60, 140, 255)),
                         hsv(rng.random(), rng.uniform(0.6, 1), 1)])
    st.unlit = rng.uniform(0.0, 0.22)
    st.glow = rng.uniform(0, 1) if rng.random() < 0.6 else 0
    st.seg_t = rng.uniform(0.1, 0.22)
    st.seg_gap = rng.uniform(0.005, 0.04)
    st.seg_end = rng.choice(["hex", "flat", "round"])
    st.seg_variant = {d: rng.random() < 0.5 for d in "679"}
    st.dot_shape = rng.choice(["round", "square"])
    st.dot_size = rng.uniform(0.55, 0.92)
    st.dot_zero = rng.random() < 0.5
    st.seg_dots = family == "seg7" and rng.random() < 0.2  # segments made of single LEDs
    st.seg_slant = rng.uniform(0.03, 0.18) if rng.random() < 0.6 else 0.0
    st.chalk = False
    if family == "handwritten":
        st.chalk = rng.random() < 0.35
        st.board = rng.choice([colour((30, 60, 45)), colour((25, 25, 28)), colour((40, 45, 50))]) if st.chalk \
            else colour([rng.uniform(225, 255)] * 3) * colour([1, 1, rng.uniform(0.92, 1.02)])
        st.ink = rng.choice([colour((235, 235, 225)), colour((240, 230, 140)), colour((200, 230, 250))]) \
            if st.chalk else rng.choice([colour((20, 20, 30)), colour((25, 50, 160)), colour((180, 25, 30)),
                                         colour((20, 120, 50))])
        st.card = st.set_card = st.board
        st.set_ink = st.ink
        st.slant = 0.0
    elif family == "magnets":
        st.board = colour([rng.uniform(215, 250)] * 3)
        st.card = st.set_card = st.board
        st.ink = st.set_ink = contrasting(rng, st.board)
    return st


def style_glyph(rng, st, mask):
    """Weight and slant of a digit's ink mask."""
    h = mask.shape[0]
    r = int(round(st.weight * h))
    if r:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * abs(r) + 1, 2 * abs(r) + 1))
        pad = abs(r) + 1
        m = np.pad(mask, pad)
        m = cv2.dilate(m, k) if r > 0 else cv2.erode(m, k)
        mask = m if r > 0 else m[pad:-pad, pad:-pad]
        if mask.sum() < 4:
            return None
    if st.slant:
        hh, ww = mask.shape
        extra = int(math.ceil(st.slant * hh))
        mat = np.float32([[1, -st.slant, st.slant * hh], [0, 1, 0]])
        mask = cv2.warpAffine(mask, mat, (ww + extra, hh), flags=cv2.INTER_LINEAR)
    return mask


def digit_masks(rng, st, text, height, font):
    out = []
    for ch in text:
        if ch == " ":
            out.append(None)
            continue
        m = GLYPHS.mask(font, ch, height, st.widen)
        if m is None:
            return None
        m = style_glyph(rng, st, m)
        if m is None:
            return None
        out.append(m)
    return out


def draw_ink(L, rng, st, mask, x, y, ink, card):
    """A digit's ink at (x, y) on layer L, with the board's digit effect.
    Returns the digit's mask in layer coordinates (what can be read)."""
    h, w = mask.shape
    x, y = int(round(x)), int(round(y))
    full = np.zeros((L.h, L.w), np.float32)
    y0, x0 = max(0, y), max(0, x)
    y1, x1 = min(L.h, y + h), min(L.w, x + w)
    if y1 <= y0 or x1 <= x0:
        return full
    full[y0:y1, x0:x1] = mask[y0 - y:y1 - y, x0 - x:x1 - x]
    fx = st.digit_fx
    readable = full
    if fx in ("outline_fill", "outline", "shadow", "extrude"):
        r = max(1, int(round(rng.uniform(0.03, 0.07) * h if fx != "outline" else rng.uniform(0.07, 0.13) * h)))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        if fx == "outline_fill":
            ring = cv2.dilate(full, k)
            L.fill(ring, st.fx_colour)
            L.fill(full, ink)
            readable = ring
        elif fx == "outline":
            ring = np.clip(full - cv2.erode(full, k), 0, 1)
            L.fill(ring, ink)
            readable = ring
        else:
            steps = 1 if fx == "shadow" else max(2, r)
            dx, dy = rng.choice([1, -1]) * r, r
            shade = st.fx_colour if fx == "extrude" else card * rng.uniform(0.2, 0.6)
            for s in range(steps, 0, -1):
                mat = np.float32([[1, 0, dx * s / steps * (2 if fx == "shadow" else 1)],
                                  [0, 1, dy * s / steps * (2 if fx == "shadow" else 1)]])
                copy = cv2.warpAffine(full, mat, (L.w, L.h)) * (0.8 if fx == "shadow" else 1.0)
                L.fill(copy, shade)
                L.mark(copy)
            L.fill(full, ink)
    elif fx == "stencil":
        cut = np.ones_like(full)
        for _ in range(rng.randint(1, 2)):
            if rng.random() < 0.6:
                yy = int(y + rng.uniform(0.35, 0.65) * h)
                cut[max(0, yy - max(1, h // 25)):yy + max(1, h // 25)] = 0
            else:
                xx = int(x + rng.uniform(0.3, 0.7) * w)
                cut[:, max(0, xx - max(1, h // 30)):xx + max(1, h // 30)] = 0
        readable = full * cut
        L.fill(readable, ink)
    elif fx == "gradient":
        other = contrasting(rng, card) if rng.random() < 0.3 else ink * rng.uniform(0.6, 1.4)
        other = np.clip(other, 0, 255)
        ramp = np.linspace(0, 1, L.h, dtype=np.float32)[:, None, None]
        # The ink still stands out: both ends contrast with the card.
        if abs(luma(other) - luma(card)) < 40:
            other = ink
        L.fill(full, ink * (1 - ramp) + other * ramp)
    else:
        L.fill(full, ink)
    return readable


# ---------------------------------------------------------------- cards

def card_surface(rng, npr, st, h, w, base):
    """The card's colour image: plain, a gradient, two-tone, textured, brushed metal or wood."""
    fill = st.card_fill
    img = np.empty((h, w, 3), np.float32)
    img[:] = base
    if fill == "vgrad":
        img *= np.linspace(rng.uniform(0.85, 1.05), rng.uniform(0.95, 1.15), h, dtype=np.float32)[:, None, None]
    elif fill == "hgrad":
        img *= np.linspace(rng.uniform(0.85, 1.05), rng.uniform(0.95, 1.15), w, dtype=np.float32)[None, :, None]
    elif fill == "twotone":
        img[h // 2:] *= rng.uniform(0.82, 0.97)
    elif fill == "texture":
        img += ((soft_noise(npr, h, w, rng.uniform(1.5, 6)) - 0.5) * rng.uniform(6, 28))[..., None]
    elif fill == "metal":
        streak = cv2.resize(npr.random((h, max(2, w // 12))).astype(np.float32), (w, h))
        img[:] = colour([rng.uniform(140, 215)] * 3) * (0.85 + 0.3 * streak)[..., None]
    elif fill == "wood":
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        warp = soft_noise(npr, h, w, max(4, h / 3)) * rng.uniform(3, 10)
        grain = 0.5 + 0.5 * np.sin((yy + warp * 3) * rng.uniform(0.3, 0.9))
        img[:] = jitter(rng, (150, 105, 65), 0.25) * (0.8 + 0.25 * grain)[..., None]
    return np.clip(img, 0, 255)


def card_layer(rng, npr, st, text, digit_h, role, bare=False, back=False):
    """One card (or plate) with `text` on it, on a layer with room around
    it for rings, shadows and tilting. With `back`, its back (no digits).
    Returns the layer and the card's box in it."""
    font = st.font if role == "points" else st.set_font
    card_c, ink_c = (st.card, st.ink) if role == "points" else (st.set_card, st.set_ink)
    masks = digit_masks(rng, st, text, digit_h, font)
    if masks is None:
        return None, None
    gap = int(round(st.gap * digit_h))
    widths = [m.shape[1] if m is not None else int(0.55 * digit_h * st.widen) for m in masks]
    content = sum(widths) + gap * (len(masks) - 1)
    pad_x, pad_y = int(st.pad_x * digit_h), int(st.pad_y * digit_h)
    cw = max(int(content + 2 * pad_x), int(st.min_card * digit_h))
    ch = int(digit_h + 2 * pad_y)
    m = int(0.32 * ch) + 4
    L = Layer(ch + 2 * m, cw + 2 * m)
    if st.drop_shadow and not bare:
        sh = rounded_rect(L.h, L.w, m, m, m + cw, m + ch, st.corner * ch)
        mat = np.float32([[1, 0, rng.uniform(-0.06, 0.06) * ch], [0, 1, rng.uniform(0.01, 0.08) * ch]])
        sh = cv2.GaussianBlur(cv2.warpAffine(sh, mat, (L.w, L.h)), (0, 0), max(0.5, 0.03 * ch))
        L.fill(sh * rng.uniform(0.25, 0.55), colour((0, 0, 0)))
    if st.stacked and not bare:
        # The bottom edges of the cards behind, a little lower each.
        for i in range(rng.randint(1, 4), 0, -1):
            off = i * max(1, int(round(rng.uniform(0.012, 0.03) * ch)))
            edge = rounded_rect(L.h, L.w, m + rng.uniform(-1, 1), m + off, m + cw + rng.uniform(-1, 1), m + ch + off,
                                st.corner * ch)
            L.fill(edge, np.clip(card_c * rng.uniform(0.55, 1.05), 0, 255), st.gloss)
    shape = rounded_rect(L.h, L.w, m, m, m + cw, m + ch, st.corner * ch)
    surface = card_surface(rng, npr, st, L.h, L.w, card_c)
    L.fill(shape, surface, st.gloss)
    L.face = shape.copy()
    if st.border != "none":
        t = max(1, int(round(rng.uniform(0.015, 0.03 if st.border != "thick" else 0.07) * ch)))
        inset = int(rng.uniform(0.05, 0.1) * ch) if st.border == "inner" else 0
        ring = np.clip(shape - rounded_rect(L.h, L.w, m + t, m + t, m + cw - t, m + ch - t,
                                            st.corner * ch - t), 0, 1)
        if inset:
            ring = rounded_rect(L.h, L.w, m + inset, m + inset, m + cw - inset, m + ch - inset, st.corner * ch)
            ring = np.clip(ring - rounded_rect(L.h, L.w, m + inset + t, m + inset + t, m + cw - inset - t,
                                               m + ch - inset - t, st.corner * ch), 0, 1)
        L.fill(ring, st.border_colour)
    if not back:
        x = m + (cw - content) // 2
        for mask, wd in zip(masks, widths):
            if mask is not None:
                y = m + pad_y + (digit_h - mask.shape[0]) // 2 + int(rng.uniform(-0.03, 0.03) * digit_h)
                L.digits.append(draw_ink(L, rng, st, mask, x, y, ink_c, card_c))
            x += wd + gap
    if st.split and not bare:
        yy = m + ch // 2 + int(rng.uniform(-0.04, 0.04) * ch)
        t = max(1, int(round(rng.uniform(0.006, 0.02) * ch)))
        line = np.zeros((L.h, L.w), np.float32)
        line[yy:yy + t, m:m + cw] = shape[yy:yy + t, m:m + cw]
        L.fill(line, card_c * rng.uniform(0.2, 0.6))
        L.mark(line)
        L.digits = [d * (1 - line) for d in L.digits]
    if st.binding != "none" and not bare:
        n = max(2, int(cw / (rng.uniform(0.12, 0.35) * ch))) if st.binding != "holes" else 2
        ring = np.zeros((L.h, L.w), np.float32)
        for i in range(n):
            cx = m + (i + 0.5) * cw / n
            if st.binding == "holes":
                cv2.circle(ring, (int(cx * 16), int((m + 0.06 * ch) * 16)), int(0.035 * ch * 16) + 8, 1.0, -1,
                           cv2.LINE_AA, shift=4)
            else:
                rw, rh = (0.03 * ch, 0.08 * ch) if st.binding == "rings" else (0.02 * ch, 0.05 * ch)
                cv2.ellipse(ring, (int(cx * 16), int(m * 16)), (int(rw * 16) + 8, int(rh * 16) + 8), 0, 0, 360,
                            1.0, max(1, int(0.012 * ch)), cv2.LINE_AA, shift=4)
        L.fill(ring, st.board if st.binding == "holes" else st.ring_colour)
        L.mark(ring)
    if st.damage and not bare and not back and L.digits and any((d > 0.5).any() for d in L.digits):
        canvas = L.rgb / np.maximum(L.alpha[..., None], 1e-3)
        before = canvas.copy()
        try:
            sb.damage(canvas, [d for d in L.digits], card_c, (m, m, m + cw, m + ch), [st.font], rng)
            L.rgb = canvas * L.alpha[..., None]
        except (ValueError, IndexError):
            L.rgb = before * L.alpha[..., None]
    return L, (m, m, m + cw, m + ch)


def tilt(rng, L, box, amount=1.0):
    """A card hanging a little askew or seen at an angle."""
    angle = rng.uniform(-10, 10) * amount
    shear = rng.uniform(-0.25, 0.25) * amount
    rot = cv2.getRotationMatrix2D((L.w / 2, L.h / 2), angle, 1.0)
    sh = np.array([[1, shear, -shear * L.h / 2], [0, 1, 0], [0, 0, 1]], np.float32)
    mat = (np.vstack([rot, [0, 0, 1]]) @ sh)[:2].astype(np.float32)
    x0, y0, x1, y1 = box
    pts = cv2.transform(np.float32([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]]), mat)[0]
    return L.warp(mat), (pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max())


# ---------------------------------------------------------------- electronic

def seg_polys(d, x, y, w, h, st):
    """The lit and unlit segments of 7-segment digit `d` (polygons) in a
    w x h box at (x, y)."""
    t, g = st.seg_t * h, st.seg_gap * h
    lit = SEG7[d]
    if isinstance(lit, tuple):
        lit = lit[1 if st.seg_variant.get(d) else 0]
    ends = {"a": ((x, y), (x + w, y)), "g": ((x, y + h / 2), (x + w, y + h / 2)), "d": ((x, y + h), (x + w, y + h)),
            "f": ((x, y), (x, y + h / 2)), "b": ((x + w, y), (x + w, y + h / 2)),
            "e": ((x, y + h / 2), (x, y + h)), "c": ((x + w, y + h / 2), (x + w, y + h))}
    out = []
    for s, ((ax, ay), (bx, by)) in ends.items():
        horizontal = ay == by
        if horizontal:
            ax, bx = ax + t / 2 + g, bx - t / 2 - g
            if st.seg_end == "flat":
                pts = [(ax, ay - t / 2), (bx, ay - t / 2), (bx, ay + t / 2), (ax, ay + t / 2)]
            else:
                pts = [(ax - t / 2, ay), (ax, ay - t / 2), (bx, ay - t / 2), (bx + t / 2, ay), (bx, ay + t / 2),
                       (ax, ay + t / 2)]
        else:
            ay, by = ay + t / 2 + g, by - t / 2 - g
            if st.seg_end == "flat":
                pts = [(ax - t / 2, ay), (ax + t / 2, ay), (ax + t / 2, by), (ax - t / 2, by)]
            else:
                pts = [(ax, ay - t / 2), (ax + t / 2, ay), (ax + t / 2, by), (ax, by + t / 2), (ax - t / 2, by),
                       (ax - t / 2, ay)]
        # Slanted displays lean right: x shifts with height.
        pts = [(px + st.seg_slant * (y + h - py), py) for px, py in pts]
        out.append((s in lit, pts))
    return out


def electronic_layer(rng, npr, st, text, digit_h, role):
    """A counter on an LED, LCD or dot-matrix panel: lit digits, the unlit
    segments faintly, a bezel now and then."""
    lcd = st.family == "lcd"
    dw = digit_h * rng.uniform(0.48, 0.62) * st.widen ** 0.5
    gap = digit_h * rng.uniform(0.12, 0.3)
    n = len(text)
    pad = digit_h * rng.uniform(0.1, 0.3)
    cw = int(n * dw + (n - 1) * gap + 2 * pad + st.seg_slant * digit_h)
    ch = int(digit_h + 2 * pad)
    m = int(0.2 * ch) + 4
    L = Layer(ch + 2 * m, cw + 2 * m)
    panel = st.card if lcd else colour([rng.uniform(0, 35)] * 3) * colour([1, 1, rng.uniform(1, 1.6)])
    if lcd:
        panel = rng.choice([colour((170, 180, 150)), colour((190, 195, 185)), colour((150, 170, 160)),
                            colour((60, 90, 200)), colour((200, 205, 200))]) * rng.uniform(0.8, 1.1)
    lit_c = colour((25, 30, 35)) if lcd and luma(panel) > 100 else (st.lit if not lcd else colour((235, 240, 255)))
    if rng.random() < 0.6 or lcd:
        bezel = rounded_rect(L.h, L.w, m, m, m + cw, m + ch, rng.uniform(0, 0.1) * ch)
        L.fill(bezel, panel, rng.uniform(0.5, 1.0))
        L.face = bezel
    on = []
    x = m + pad
    for ch_ in text:
        y = m + pad
        mask_on, mask_off = np.zeros((L.h, L.w), np.float32), np.zeros((L.h, L.w), np.float32)
        shown = ch_ if ch_ != " " else "8"  # a blank digit: all its segments unlit
        if st.family == "dots":
            rows = DOTS[shown]
            if isinstance(rows, tuple):
                rows = rows[0 if st.dot_zero else 1]
            px, py = dw / 5, digit_h / 7
            r = 0.5 * min(px, py) * st.dot_size
            for j, row in enumerate(rows):
                for i, bit in enumerate(row):
                    cx, cy = x + (i + 0.5) * px + st.seg_slant * (digit_h - (j + 0.5) * py), y + (j + 0.5) * py
                    target = mask_on if bit == "1" and ch_ != " " else mask_off
                    if st.dot_shape == "round":
                        cv2.circle(target, (int(cx * 16), int(cy * 16)), int(r * 16), 1.0, -1, cv2.LINE_AA, shift=4)
                    else:
                        poly_mask(L.h, L.w, [(cx - r, cy - r), (cx + r, cy - r), (cx + r, cy + r), (cx - r, cy + r)],
                                  mask=target)
        else:
            for lit, pts in seg_polys(shown, x, y, dw, digit_h, st):
                poly_mask(L.h, L.w, pts, mask=mask_on if lit and ch_ != " " else mask_off)
        if st.seg_dots:
            yy, xx = np.mgrid[0:L.h, 0:L.w].astype(np.float32)
            pitch = max(2.0, st.seg_t * digit_h * 0.5)
            grid = ((np.sin(xx / pitch * math.pi) ** 2) * (np.sin(yy / pitch * math.pi) ** 2) > 0.2)
            mask_on *= grid
            mask_off *= grid
        unlit = min(st.unlit, 0.1) if lcd else st.unlit
        if unlit and (ch_ != " " or unlit > 0.08):
            ghost = panel * (1 - unlit) + lit_c * unlit
            L.fill(np.clip(mask_off, 0, 1) * min(1.0, 3 * unlit), ghost)
            L.mark(mask_off)
        if ch_ != " ":
            L.fill(np.clip(mask_on, 0, 1), lit_c)
            on.append(np.clip(mask_on, 0, 1))
        x += dw + gap
    if st.glow and not lcd:
        glow = cv2.GaussianBlur(sum(on) if on else np.zeros((L.h, L.w), np.float32), (0, 0),
                                max(0.8, 0.06 * digit_h))
        L.rgb += (glow * st.glow * 0.8)[..., None] * lit_c  # light added on top (premultiplied)
    L.digits = on
    return L, (m, m, m + cw, m + ch)


def drum_layer(rng, npr, st, text, digit_h, role):
    """Number drums seen through windows: each digit on a turning drum,
    the next ones peeking in above and below. Returns the layer, its box
    and whether a drum is caught mid-turn."""
    font = st.font
    win_h = digit_h * rng.uniform(1.15, 1.45)
    masks = digit_masks(rng, st, text.replace(" ", "0"), digit_h, font)
    if masks is None:
        return None, None, False
    win_w = max(m.shape[1] for m in masks) * rng.uniform(1.15, 1.45)
    gap = digit_h * rng.uniform(0.06, 0.25)
    frame = digit_h * rng.uniform(0.08, 0.25)
    cw = int(len(masks) * win_w + (len(masks) - 1) * gap + 2 * frame)
    ch = int(win_h + 2 * frame)
    m = 6
    L = Layer(ch + 2 * m, cw + 2 * m)
    L.fill(rounded_rect(L.h, L.w, m, m, m + cw, m + ch, 0.05 * ch), st.board * rng.uniform(0.5, 1.0), st.panel_gloss)
    drum_c, ink_c = st.card, st.ink
    turning = False
    x = m + frame
    for k, (ch_, mask) in enumerate(zip(text, masks)):
        wy0, wx0 = int(m + frame), int(x)
        wy1, wx1 = int(wy0 + win_h), int(wx0 + win_w)
        win = np.zeros((L.h, L.w), np.float32)
        win[wy0:wy1, wx0:wx1] = 1
        L.face = win if L.face is None else np.maximum(L.face, win)
        yy = np.arange(L.h, dtype=np.float32)[:, None]
        shade = 0.55 + 0.45 * np.cos(np.clip((yy - (wy0 + wy1) / 2) / (win_h / 2), -1, 1) * 1.2)
        L.fill(win, drum_c * shade[..., None] * np.ones((1, L.w, 1), np.float32), 0.3)
        offset = rng.uniform(-0.06, 0.06)
        if rng.random() < 0.07 and ch_ != " ":
            offset = rng.choice([-1, 1]) * rng.uniform(0.25, 0.75)
            turning = True
        pitch = digit_h * rng.uniform(1.15, 1.35)
        d = int(ch_) if ch_ != " " else 0
        main = None
        for step in (-1, 0, 1):
            other = masks[k] if step == 0 else GLYPHS.mask(font, str((d - step) % 10), digit_h, st.widen)
            if other is None:
                continue
            other = style_glyph(rng, st, other) if step else other
            if other is None:
                continue
            gy = int((wy0 + wy1) / 2 - other.shape[0] / 2 + (step + offset) * pitch)
            gx = int((wx0 + wx1) / 2 - other.shape[1] / 2)
            full = np.zeros((L.h, L.w), np.float32)
            y0, y1 = max(gy, wy0), min(gy + other.shape[0], wy1)
            x0, x1 = max(gx, 0), min(gx + other.shape[1], L.w)
            if y1 > y0 and x1 > x0:
                full[y0:y1, x0:x1] = other[y0 - gy:y1 - gy, x0 - gx:x1 - gx]
            L.fill(full * np.clip(shade, 0, 1), ink_c)
            if step == 0:
                main = full
            else:
                L.mark(full)
        L.digits.append(main if main is not None else np.zeros((L.h, L.w), np.float32))
        x += win_w + gap
    return L, (m, m, m + cw, m + ch), turning


def screen_layer(rng, npr, st, text, digit_h, role):
    """A score on a screen (TV graphics, a tablet): flat boxes, clean digits."""
    L, box = card_layer(rng, npr, st, text, digit_h, role, bare=True)
    if L is None:
        return None, None
    L.gloss[:] = L.alpha * rng.uniform(0.6, 1.0)
    return L, box


def handwritten_layer(rng, npr, st, text, digit_h, role):
    """Numbers written with a marker on a whiteboard or paper, or in chalk."""
    masks = digit_masks(rng, st, text, digit_h * rng.uniform(0.9, 1.1), st.font)
    if masks is None:
        return None, None
    widths = [mk.shape[1] for mk in masks]
    gap = int(digit_h * rng.uniform(0.0, 0.2))
    m = int(0.35 * digit_h) + 4
    cw, ch = sum(widths) + gap * (len(masks) - 1), int(digit_h * 1.25)
    L = Layer(ch + 2 * m, cw + 2 * m)
    ink = st.ink
    x = m
    for mk in masks:
        a = rng.uniform(-9, 9)
        hh, ww = mk.shape
        rot = cv2.getRotationMatrix2D((ww / 2, hh / 2), a, rng.uniform(0.9, 1.1))
        full = np.zeros((L.h, L.w), np.float32)
        y = int(m + (ch - hh) / 2 + rng.uniform(-0.08, 0.08) * digit_h)
        piece = cv2.warpAffine(mk, rot, (ww, hh))
        y0, y1, x1 = max(0, y), min(L.h, y + hh), min(L.w, x + ww)
        full[y0:y1, x:x1] = piece[y0 - y:y1 - y, :x1 - x]
        if st.chalk:
            full *= np.clip((soft_noise(npr, L.h, L.w, rng.uniform(1, 2.5)) - 0.25) * 2.5, 0, 1)
        else:
            full *= rng.uniform(0.8, 1.0) + 0.2 * soft_noise(npr, L.h, L.w, 6)
        L.fill(full, ink)
        L.digits.append(full)
        x += ww + gap
    if rng.random() < 0.25:  # a box drawn around the number
        box = np.zeros((L.h, L.w), np.float32)
        t = max(1, int(0.04 * digit_h))
        pts = np.float32([[m * 0.4, m * 0.5], [L.w - m * 0.4, m * 0.4], [L.w - m * 0.5, L.h - m * 0.4],
                          [m * 0.5, L.h - m * 0.5]]) + npr.normal(0, 0.03 * digit_h, (4, 2)).astype(np.float32)
        cv2.polylines(box, [np.int32(pts)], True, 1.0, t, cv2.LINE_AA)
        L.fill(box * (1 - np.maximum.reduce(L.digits)), ink)
        L.mark(box)
    return L, (m, m, m + cw, m + ch)


def magnet_layer(rng, npr, st, text, digit_h, role):
    """Magnetic or stick-on numbers: thick, often each its own colour, with
    an edge and a shadow."""
    masks = digit_masks(rng, st, text, digit_h, st.font)
    if masks is None:
        return None, None
    m = int(0.25 * digit_h) + 4
    gap = int(digit_h * rng.uniform(0.02, 0.15))
    cw = sum(mk.shape[1] for mk in masks) + gap * (len(masks) - 1)
    L = Layer(int(digit_h) + 2 * m, cw + 2 * m)
    x = m
    for mk in masks:
        r = max(1, int(0.04 * digit_h))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        full = np.zeros((L.h, L.w), np.float32)
        hh, ww = mk.shape
        full[m:m + hh, x:x + ww] = mk[:L.h - m, :L.w - x]
        full = cv2.dilate(full, k)
        c = contrasting(rng, st.board) if rng.random() < 0.6 else st.ink
        shadow = cv2.GaussianBlur(cv2.warpAffine(full, np.float32([[1, 0, r * 1.5], [0, 1, r * 2]]), (L.w, L.h)),
                                  (0, 0), max(0.6, r))
        L.fill(shadow * 0.45, colour((0, 0, 0)))
        L.fill(full, c * 0.7)  # the edge
        top = cv2.warpAffine(full, np.float32([[1, 0, -r * 0.6], [0, 1, -r * 0.6]]), (L.w, L.h))
        L.fill(top * full, c, rng.uniform(0.3, 0.8))
        L.digits.append(full)
        x += ww + gap
    return L, (m, m, m + cw, m + int(digit_h))


# ---------------------------------------------------------------- hands

def hand_layer(rng, npr, length, skin, sleeve, pose):
    """A hand seen from the back, fingers up (towards -y), its forearm (in a
    sleeve) down to the bottom edge: fingers, palm, thumb and forearm each
    rounded by their own shading, seams between the fingers, knuckle
    creases and nails. Returns the layer and the (middle, or pointing)
    fingertip."""
    Lh = length
    W_, H_ = int(1.7 * Lh) + 8, int(3.0 * Lh) + 8
    cx, top = W_ / 2, 0.08 * Lh + 4
    pw, ph = Lh * rng.uniform(0.38, 0.48), Lh * rng.uniform(0.42, 0.52)
    lengths = np.float32([0.37, 0.43, 0.40, 0.31]) * Lh * rng.uniform(0.9, 1.1)
    widths = np.float32([0.1, 0.105, 0.098, 0.085]) * Lh * rng.uniform(0.95, 1.2)
    knuckle_y = top + lengths[1] * (0.95 if pose != "grip" else 0.5)
    if pose == "grip":
        lengths *= rng.uniform(0.4, 0.6)
    elif pose == "point":
        lengths[[1, 2, 3]] *= 0.45
        knuckle_y = top + lengths[0] * 0.95
    spread = {"open": (-16, -5, 5, 15), "closed": (-4, -1, 1, 4), "grip": (-3, 0, 2, 5),
              "point": (-6, 0, 3, 6), "pinch": (-10, -3, 3, 8)}[pose]
    side = rng.choice([-1, 1])  # the thumb's side (a left or a right hand)
    bases = [cx + side * f * pw * 0.9 for f in (-0.36, -0.12, 0.12, 0.36)]
    parts, tips, creases = [], [], []  # parts: (mask, half width)
    for bx, ln, wd, sp in zip(bases, lengths, widths, spread):
        ang = math.radians(side * sp + rng.uniform(-3, 3))
        base = (bx, knuckle_y + wd * 0.3)
        tip = (bx + math.sin(ang) * ln, knuckle_y - math.cos(ang) * ln)
        parts.append((capsule(np.zeros((H_, W_), np.float32), base, tip, wd), wd / 2))
        tips.append(tip)
        for t in (0.42, 0.72):  # creases across the finger at its joints
            px, py = base[0] + (tip[0] - base[0]) * t, base[1] + (tip[1] - base[1]) * t
            nx, ny = math.cos(ang) * wd * 0.35, math.sin(ang) * wd * 0.35
            creases.append(((px - nx, py - ny), (px + nx, py + ny)))
    palm = rounded_rect(H_, W_, cx - pw / 2, knuckle_y - 0.04 * Lh, cx + pw / 2, knuckle_y + ph, 0.18 * pw)
    poly_mask(H_, W_, [(cx - pw / 2, knuckle_y + 0.1 * ph), (cx + pw / 2, knuckle_y + 0.1 * ph),
                       (cx + pw * 0.45, knuckle_y + ph), (cx - pw * 0.45, knuckle_y + ph)], mask=palm)
    parts.append((np.clip(palm, 0, 1), pw / 2))
    t_ang = math.radians(side * rng.uniform(25, 70) * (0.4 if pose in ("pinch", "grip") else 1))
    t0 = (cx + side * pw * 0.42, knuckle_y + ph * 0.55)
    t1 = (t0[0] + side * math.sin(abs(t_ang)) * 0.34 * Lh, t0[1] - math.cos(t_ang) * 0.34 * Lh)
    parts.append((capsule(np.zeros((H_, W_), np.float32), t0, t1, 0.13 * Lh), 0.065 * Lh))
    wy = knuckle_y + ph
    fw = pw * rng.uniform(0.8, 0.95)
    arm = poly_mask(H_, W_, [(cx - fw / 2, wy - 0.05 * Lh), (cx + fw / 2, wy - 0.05 * Lh),
                             (cx + fw * 0.65, H_), (cx - fw * 0.65, H_)])
    parts.append((arm, fw / 2))
    a = np.clip(np.maximum.reduce([m for m, _ in parts]), 0, 1)
    # Each part rounded: darker towards its own edge, so fingers stand apart.
    shade = np.zeros((H_, W_), np.float32)
    for m, hw in parts:
        d = cv2.distanceTransform((m > 0.5).astype(np.uint8), cv2.DIST_L2, 3).astype(np.float32)
        shade = np.maximum(shade, np.where(m > 0.5, 0.58 + 0.42 * np.clip(d / max(1.0, hw), 0, 1) ** 0.7, 0))
    shade = np.where(shade > 0, shade, 0.58)
    yy, xx = np.mgrid[0:H_, 0:W_].astype(np.float32)
    light = 1 + rng.uniform(-0.18, 0.18) * (xx / W_ - 0.5) + rng.uniform(-0.18, 0.18) * (yy / H_ - 0.5)
    lines = np.zeros((H_, W_), np.float32)
    for p0, p1 in creases:
        cv2.line(lines, tuple(int(v * 16) for v in p0), tuple(int(v * 16) for v in p1), 1.0,
                 max(1, int(0.012 * Lh)), cv2.LINE_AA, shift=4)
    lines = cv2.GaussianBlur(lines, (0, 0), 0.6)
    tone = shade * light * (1 - 0.18 * lines)
    img = skin[None, None, :] * tone[..., None]
    img *= (1 + 0.06 * (soft_noise(npr, H_, W_, max(2, Lh / 20)) - 0.5))[..., None]
    img += (12 * np.clip(shade - 0.92, 0, 1) / 0.08)[..., None]  # a soft sheen along each finger
    if rng.random() < 0.6:  # fingernails
        nails = np.zeros((H_, W_), np.float32)
        for (tx, ty), wd in zip(tips, widths):
            cv2.ellipse(nails, (int(tx * 16), int((ty + wd * 0.45) * 16)), (int(wd * 0.28 * 16), int(wd * 0.4 * 16)),
                        0, 0, 360, 1.0, -1, cv2.LINE_AA, shift=4)
        img = img * (1 - nails[..., None] * 0.5) + np.minimum(skin * 1.15 + 30, 255) * (nails[..., None] * 0.5)
    if sleeve is not None:
        cuff = wy + Lh * rng.uniform(0.1, 0.7)
        sw = poly_mask(H_, W_, [(cx - fw * 0.68, cuff), (cx + fw * 0.68, cuff), (cx + fw * 0.85, H_),
                                (cx - fw * 0.85, H_)])
        d = cv2.distanceTransform((sw > 0.5).astype(np.uint8), cv2.DIST_L2, 3).astype(np.float32)
        round_ = 0.65 + 0.35 * np.clip(d / max(1.0, 0.4 * fw), 0, 1) ** 0.6
        folds = 1 + 0.12 * np.sin(yy / max(2, Lh * 0.12) + xx / max(2, Lh * 0.5)) * rng.uniform(0.3, 1)
        sleeve_img = sleeve[None, None, :] * (folds * round_ * light)[..., None]
        img = img * (1 - sw[..., None]) + sleeve_img * sw[..., None]
        a = np.maximum(a, sw)
    L = Layer(H_, W_)
    L.rgb = np.clip(img, 0, 255) * a[..., None]
    L.alpha = a
    return L, tips[0] if pose == "point" else tips[1]


def place_hand(rng, npr, B, target, length, came_from=None, flags=0):
    """An umpire's hand reaching onto the board, its fingertips at
    `target`, its arm coming from an edge (or `came_from`). Casts a
    shadow, may be blurred by moving; covers what is beneath."""
    pose = rng.choices(["open", "closed", "grip", "point", "pinch"], [20, 30, 25, 12, 13])[0]
    skin = skin_tone(rng)
    sleeve = rng.choice(UNIFORM) if rng.random() < 0.75 else colour(sb.random_colour(rng))
    sleeve = jitter(rng, sleeve, 0.15) if sleeve is not None else None
    L, tip = hand_layer(rng, npr, length, skin, sleeve, pose)
    edge = came_from or rng.choices(["top", "left", "right", "bottom"], [40, 22, 22, 16])[0]
    direction = {"top": 180, "bottom": 0, "left": -90, "right": 90}[edge] + rng.uniform(-35, 35)
    # Layer: fingers point up (-y); rotate so they point along `direction`
    # (0 = up, 90 = towards -x... measured as image rotation angle).
    rot = cv2.getRotationMatrix2D(tip, direction, 1.0)
    rot[:, 2] += np.float32(target) - np.float32(tip) + OVERHANG
    size, _ = B.extended()
    Lb = L.warp(rot, size)
    if rng.random() < 0.35:  # moving
        k = motion_kernel(rng.uniform(0.05, 0.25) * length, rng.uniform(0, 180))
        Lb.rgb, Lb.alpha = cv2.filter2D(Lb.rgb, -1, k), cv2.filter2D(Lb.alpha, -1, k)
        flags |= FLAGS["motion"]
    if rng.random() < 0.6:  # its shadow on the board
        M = OVERHANG
        mat = np.float32([[1, 0, rng.uniform(-0.15, 0.15) * length - M], [0, 1, rng.uniform(-0.05, 0.2) * length - M]])
        sh = cv2.GaussianBlur(cv2.warpAffine(Lb.alpha, mat, (B.w, H)), (0, 0), max(0.6, rng.uniform(0.02, 0.1) * length))
        B.rgb *= (1 - rng.uniform(0.25, 0.6) * sh)[..., None]
    B.paste_ext(Lb, cover=True)
    return flags | FLAGS["hand"]


# ---------------------------------------------------------------- boards

def values(rng):
    r = rng.random()
    points = rng.randint(0, 13) if r < 0.2 else rng.randint(0, 30) if r < 0.94 else rng.randint(31, 39)
    return points


def set_value(rng):
    return rng.randint(0, 4) if rng.random() < 0.9 else rng.randint(5, 9)


def counter_text(rng, st, value, role):
    if role == "points" and value < 10 and st.zero and st.family in ("seg7", "lcd", "dots", "screen"):
        return "%02d" % value, FLAGS["zero"]
    if role == "points" and value < 10 and st.family in ("seg7", "lcd", "dots") and rng.random() < 0.4:
        return " %d" % value, 0
    return str(value), 0


def make_counter(rng, npr, st, value, role, digit_h):
    """The counter's layer, its card's box in it, flags and a forced label
    (unreadable mid-turn)."""
    text, flags = counter_text(rng, st, value, role)
    fam = st.family
    turning = False
    if fam in ("seg7", "lcd", "dots"):
        L, box = electronic_layer(rng, npr, st, text, digit_h, role)
    elif fam == "drum":
        L, box, turning = drum_layer(rng, npr, st, text, digit_h, role)
    elif fam == "screen":
        L, box = screen_layer(rng, npr, st, text, digit_h, role)
    elif fam == "handwritten":
        L, box = handwritten_layer(rng, npr, st, text, digit_h, role)
    elif fam == "magnets":
        L, box = magnet_layer(rng, npr, st, text, digit_h, role)
    elif fam == "flaps" and len(text) <= 2:
        L, box = flaps_layer(rng, npr, st, value, digit_h, role)
        if L is not None and value < 10 and st.zero:
            flags |= FLAGS["zero"]
    else:
        L, box = card_layer(rng, npr, st, text, digit_h, role)
    if L is None:
        return None
    if fam in ("flip", "flaps", "plates", "magnets", "handwritten") and st.tilt:
        L, box = tilt(rng, L, box, 1.0 if fam != "flaps" else 0.6)
    if st.slant or (fam in ("seg7", "lcd", "dots") and st.seg_slant):
        flags |= FLAGS["slanted"]
    fx = {"outline_fill": "outline", "outline": "outline", "shadow": "shadowed", "extrude": "extruded",
          "stencil": "stencil"}.get(st.digit_fx)
    if fx and fam in ("flip", "flaps", "plates", "screen"):
        flags |= FLAGS[fx]
    if st.split:
        flags |= FLAGS["split"]
    if st.damage:
        flags |= FLAGS["damage"]
    return {"layer": L, "box": box, "flags": flags, "turning": turning, "value": value, "role": role,
            "text": text}


def flaps_layer(rng, npr, st, value, digit_h, role):
    """One flap per digit: tens and units side by side (tens blank, or 0,
    below ten)."""
    tens = str(value // 10) if value >= 10 else ("0" if st.zero else None)
    parts = []
    for t in ([tens] if role == "points" else []) + [str(value % 10)]:
        if t is None:
            L, box = card_layer(rng, npr, st, "0", digit_h, role, back=True)
        else:
            L, box = card_layer(rng, npr, st, t, digit_h, role)
        if L is None:
            return None, None
        parts.append((L, box))
    if len(parts) == 1:
        return parts[0]
    gap = int(rng.uniform(0.0, 0.12) * digit_h)
    (a, ba), (b, bb) = parts
    # Side by side: the second's card starts `gap` after the first's ends.
    off = ba[2] + gap - bb[0]
    w = max(a.w, off + b.w)
    hh = max(a.h, b.h)
    L = Layer(hh, w)
    for part, x in ((a, 0), (b, off)):
        sl = (slice(0, part.h), slice(x, x + part.w))
        aa = part.alpha
        L.rgb[sl] = L.rgb[sl] * (1 - aa[..., None]) + part.rgb
        L.alpha[sl] = L.alpha[sl] * (1 - aa) + aa
        L.gloss[sl] = L.gloss[sl] * (1 - aa) + part.gloss
        L.marks[sl] = np.maximum(L.marks[sl], part.marks)
        if part.face is not None:
            if L.face is None:
                L.face = np.zeros((hh, w), np.float32)
            L.face[sl] = np.maximum(L.face[sl], part.face)
        for d in part.digits:
            full = np.zeros((hh, w), np.float32)
            full[sl] = d
            L.digits.append(full)
    return L, (ba[0], min(ba[1], bb[1]), off + bb[2], max(ba[3], bb[3]))


def panel(rng, npr, st, B):
    """The board itself: a colour, a gradient, a texture, a frame."""
    w = B.w
    fam = st.family
    if fam == "handwritten":
        smudge = soft_noise(npr, H, w, rng.uniform(10, 40))
        B.rgb += ((smudge - 0.5) * (40 if st.chalk else 18))[..., None]
        B.gloss[:] = 0.05 if st.chalk else rng.uniform(0.5, 0.9)
        return
    if fam == "magnets":
        B.gloss[:] = rng.uniform(0.4, 0.9)
        return
    kind = rng.choices(["solid", "vgrad", "texture", "metal", "wood", "carbon"], [50, 18, 14, 8, 6, 4])[0]
    if kind == "vgrad":
        B.rgb *= np.linspace(rng.uniform(0.75, 1.1), rng.uniform(0.9, 1.25), H, dtype=np.float32)[:, None, None]
    elif kind == "texture":
        B.rgb += ((soft_noise(npr, H, w, rng.uniform(2, 10)) - 0.5) * rng.uniform(8, 30))[..., None]
    elif kind == "metal":
        streak = cv2.resize(npr.random((H, max(2, w // 20))).astype(np.float32), (w, H))
        B.rgb[:] = colour([rng.uniform(120, 200)] * 3) * (0.85 + 0.3 * streak)[..., None]
    elif kind == "wood":
        yy = np.arange(H, dtype=np.float32)[:, None]
        grain = 0.5 + 0.5 * np.sin((yy + soft_noise(npr, H, w, 30) * 20) * rng.uniform(0.15, 0.5))
        B.rgb[:] = jitter(rng, (140, 95, 55), 0.3) * (0.8 + 0.25 * grain)[..., None]
    elif kind == "carbon":
        yy, xx = np.mgrid[0:H, 0:w]
        weave = np.sin(xx * 1.3) * np.sin(yy * 1.3)
        B.rgb[:] = colour([rng.uniform(15, 40)] * 3) * (0.94 + 0.06 * weave)[..., None]
    B.gloss[:] = st.panel_gloss
    if rng.random() < 0.5:  # a frame round the board
        t = int(rng.uniform(0.02, 0.07) * H)
        fc = contrasting(rng, B.back) if rng.random() < 0.5 else B.back * rng.uniform(0.3, 0.7)
        B.rgb[:t], B.rgb[-t:], B.rgb[:, :t], B.rgb[:, -t:] = fc, fc, fc, fc
    if fam == "screen":
        st.screen_pitch = rng.uniform(1.2, 3.5)


def screen_grid(rng, B, pitch):
    """The pixels of a screen (they become moire in the camera)."""
    xx = np.arange(B.w, dtype=np.float32)
    yy = np.arange(H, dtype=np.float32)[:, None]
    sub = np.stack([(np.sin((xx / pitch + k / 3) * 2 * math.pi) * 0.5 + 0.5) for k in range(3)], -1)
    rows = (np.sin(yy / pitch * 2 * math.pi) * 0.5 + 0.5)[..., None] if rng.random() < 0.5 else 1.0
    depth = rng.uniform(0.15, 0.5)
    B.rgb *= (1 - depth) + depth * (sub[None] * rows)


def place_text(rng, B, text, height, colour_, x, y, font):
    m = GLYPHS.text(font, text, height, rng)
    if m is None:
        return None
    L = Layer(*m.shape)
    L.fill(m, colour_)
    B.paste(L, int(x - m.shape[1] / 2), int(y))
    return (x - m.shape[1] / 2, y, x + m.shape[1] / 2, y + m.shape[0])


def build_board(rng, npr, fonts, cats):
    family = rng.choices(FAMILIES, FAMILY_WEIGHTS)[0]
    if family == "legacy":
        return legacy_board(rng, npr, fonts)
    st = make_style(rng, family, fonts, cats)
    layout = rng.choices(["row", "row_out", "middle", "stacked", "vertical", "points_only", "team", "single",
                          "spread"], [28, 12, 15, 9, 8, 10, 5, 4, 9])[0]
    if family in ("seg7", "lcd", "dots", "screen") and layout == "row_out" and rng.random() < 0.5:
        layout = "vertical"
    set_scale = rng.uniform(0.45, 0.85) if layout not in ("vertical",) else rng.uniform(0.5, 1.0)
    card_units = 1 + 2 * st.pad_y + (0.15 if family in ("seg7", "lcd", "dots", "drum") else 0)
    label_band = rng.uniform(0.2, 0.42) if rng.random() < 0.45 else 0
    top, bottom = rng.uniform(0.1, 0.55), rng.uniform(0.1, 0.55)
    if layout == "stacked":
        rows = [("sets", set_scale), ("points", 1.0)] if rng.random() < 0.6 else [("points", 1.0), ("sets", set_scale)]
    elif layout == "vertical":
        rows = [("both", 1.0), ("both", 1.0)]
    elif layout == "team":
        rows = [("points", 1.0)] * rng.randint(2, 3)
    else:
        rows = [("points", 1.0)]
    row_gap = rng.uniform(0.1, 0.4)
    units = top + bottom + sum(card_units * s for _, s in rows) + row_gap * (len(rows) - 1) + label_band * len(rows)
    p = H / units
    p = min(p, 0.62 * H)
    has_sets = layout not in ("points_only", "single", "team") and (rng.random() < 0.85 or layout == "stacked")
    lp, rp = values(rng), values(rng)
    ls, rs = set_value(rng), set_value(rng)

    def counter(value, role, scale=1.0):
        c = make_counter(rng, npr, st, value, role, p * (scale if role == "points" else set_scale))
        return c

    # Items of each row, left to right: counters, logos, gaps.
    tight = rng.random() < 0.6
    gap_units = (lambda: rng.uniform(-0.02, 0.18)) if tight else (lambda: rng.uniform(0.2, 1.2))
    row_items = []
    if layout in ("row", "row_out", "middle", "spread", "points_only", "single"):
        P = [counter(lp, "points"), counter(rp, "points")]
        S = [counter(ls, "sets"), counter(rs, "sets")] if has_sets else []
        if layout == "single":
            items = [P[0]]
        elif not S:
            items = [P[0], "logo" if rng.random() < 0.2 else None, P[1]]
        elif layout in ("row", "middle"):
            items = [P[0], S[0], "logo" if rng.random() < 0.2 else None, S[1], P[1]]
        elif layout == "row_out":
            items = [S[0], P[0], "logo" if rng.random() < 0.15 else None, P[1], S[1]]
        else:  # spread: sets at the far ends, points in the middle, apart
            items = [S[0], P[0], "wide", P[1], S[1]]
        row_items.append((items, layout == "middle"))
    elif layout == "stacked":
        for role, _ in rows:
            if role == "sets":
                row_items.append(([counter(ls, "sets"), "wide", counter(rs, "sets")], False))
            else:
                row_items.append(([counter(lp, "points"), "wide", counter(rp, "points")], False))
    elif layout == "vertical":
        for sv, pv in ((ls, lp), (rs, rp)):
            items = ["name", counter(sv, "sets"), counter(pv, "points")] if has_sets else \
                ["name", counter(pv, "points")]
            row_items.append((items, False))
    else:  # team
        for _ in rows:
            row_items.append(([counter(values(rng) % 12, "points"), "wide", counter(values(rng) % 12, "points")]
                              if rng.random() < 0.5 else
                              [counter(set_value(rng), "sets"), counter(values(rng) % 12, "points"), "wide",
                               counter(values(rng) % 12, "points"), counter(set_value(rng), "sets")], False))

    # Widths and positions.
    margin = p * rng.uniform(0.08, 0.7)
    placed, row_w = [], []
    for items, middle in row_items:
        x, row = 0.0, []
        for it in items:
            if it is None:
                x += p * gap_units() if row else 0
                continue
            if it == "wide":
                x += p * rng.uniform(0.5, 2.5)
                continue
            if it in ("logo", "name"):
                w = p * (rng.uniform(0.4, 0.9) if it == "logo" else rng.uniform(1.0, 2.6))
                row.append((it, x, w))
                x += w + p * gap_units()
                continue
            if isinstance(it, dict) and it is not None:
                x0, _, x1, _ = it["box"]
                row.append((it, x - x0, x1 - x0))
                x += (x1 - x0) + p * gap_units()
        placed.append(row)
        row_w.append(x)
    W = int(max(row_w) + 2 * margin)
    W = max(W, int(H * rng.uniform(1.1, 1.6)))
    B = Board(W, st.board)
    panel(rng, npr, st, B)
    y = top * p
    words = rng.sample(LABEL_WORDS, 2) if rng.random() < 0.6 else rng.sample(NAMES, 2)
    for r, (row, (role, scale)) in enumerate(zip(placed, rows)):
        row_h = card_units * scale * p
        x_off = (W - row_w[r]) / 2
        align = rng.choice(["top", "top", "center", "bottom"])
        if st.bar and row:
            bh = max(2, int(rng.uniform(0.03, 0.07) * p))
            B.rgb[max(0, int(y - bh * 0.6)):int(y + bh * 0.4), int(x_off):int(x_off + row_w[r])] = \
                st.ring_colour if rng.random() < 0.6 else st.board * 0.5
        side = 0
        for it, x, w in row:
            if isinstance(it, str):
                cx = x_off + x + w / 2
                if it == "logo":
                    logo(rng, npr, B, st, cx, y + row_h / 2, w, row_h * rng.uniform(0.5, 1.0))
                else:
                    word = rng.choice(NAMES)
                    hh = row_h * rng.uniform(0.18, 0.35)
                    box = place_text(rng, B, word, hh, contrasting(rng, B.back), cx, y + (row_h - hh) / 2,
                                     st.label_font)
                    if box:
                        B.decoys.append((box, hh))
                continue
            L, box = it["layer"], it["box"]
            bh = box[3] - box[1]
            if middle and it["role"] == "sets":
                vy = rng.choice([0.0, (row_h - bh) / 2, row_h - bh])
            else:
                vy = {"top": 0.0, "center": (row_h - bh) / 2, "bottom": row_h - bh}[align]
            ox, oy = x_off + x, y + vy - box[1]
            if box[3] - box[1] < H - 4:
                oy = min(max(oy, 2 - box[1]), H - 2 - box[3])
            place_counter(rng, npr, B, st, it, ox, oy)
            if label_band and it["role"] == "points" and role != "both":
                word = words[side % 2]
                side += 1
                hh = label_band * p * rng.uniform(0.55, 0.85)
                box_t = place_text(rng, B, word, hh, contrasting(rng, B.back), ox + (box[0] + box[2]) / 2,
                                   oy + box[3] + 0.08 * p, st.label_font)
                if box_t:
                    B.decoys.append((box_t, hh))
        y += row_h + label_band * p + row_gap * p
    for target, length, edge, k in B.pending_hands:  # over every card, as in life
        place_hand(rng, npr, B, target, length, came_from=edge)
        B.counters[k]["flags"] |= FLAGS["hand"]
    extras(rng, npr, B, st, p)
    if family == "screen":
        screen_grid(rng, B, st.screen_pitch)
    return B, st


def place_counter(rng, npr, B, st, it, ox, oy):
    """Puts a counter on the board, now and then mid-flip (flip cards and
    flaps) or blank."""
    L, box, value, role = it["layer"], it["box"], it["value"], it["role"]
    card = (box[0] + ox, box[1] + oy, box[2] + ox, box[3] + oy)
    flags = it["flags"]
    cid = len(B.counters) + 1  # this counter's card id
    if st.family in ("flip", "flaps") and rng.random() < 0.07:
        flip(rng, npr, B, st, it, ox, oy, card)
        return
    if rng.random() < 0.01 and st.family in ("flip", "plates", "screen"):
        # A blank card (before the match, or a card missing).
        back, bbox = card_layer(rng, npr, st, "0", (box[3] - box[1]) / (1 + 2 * st.pad_y), role, back=True)
        if back is not None:
            B.paste(back, ox + box[0] - bbox[0], oy + box[1] - bbox[1])
            B.add_counter(value, role, [], card, label=UNREADABLE, flags=flags | FLAGS["blank"], why=WHY.index("blank"))
            return
    ids = B.paste(L, ox, oy, card=cid)
    if it["turning"]:
        B.add_counter(value, role, ids, card, label=UNREADABLE, flags=flags, why=WHY.index("drum"))
    else:
        B.add_counter(value, role, ids, card, flags=flags)


def flip(rng, npr, B, st, it, ox, oy, card):
    """A card caught mid-flip: the shown card turning up over its rings,
    the next one appearing beneath, usually an umpire's hand on it.
    Readable as the old number while it has barely moved (FLIP_READ), as
    the new one once it is over the top, unreadable in between."""
    old, role = it["value"], it["role"]
    new = old + 1 if rng.random() < 0.75 else max(0, old - 1) if rng.random() < 0.5 else 0
    if role == "sets":
        new = min(new, 9)
    new = min(new, 39)
    L, box = it["layer"], it["box"]
    digit_h = (box[3] - box[1]) / (1 + 2 * st.pad_y)
    nxt = make_counter(rng, npr, st, new, role, digit_h)
    if nxt is None:
        return
    # The new card beneath, where the old one hangs.
    nl, nb = nxt["layer"], nxt["box"]
    nox, noy = ox + box[0] - nb[0], oy + box[1] - nb[1]
    theta = rng.uniform(0, 180)
    flags = it["flags"] | FLAGS["flip"]
    x0, y0, x1, y1 = card
    ch = y1 - y0
    cid = len(B.counters) + 1
    new_ids = B.paste(nl, nox, noy, card=cid)
    # The turning card: its top stays on the rings, its bottom swings up
    # (and towards the camera, so wider).
    c = math.cos(math.radians(theta))
    if abs(c) < 0.06:  # edge-on: the card would have no height (a singular warp)
        c = math.copysign(0.06, c if c else 1.0)
    widen = 0.18 * math.sin(math.radians(theta)) * (x1 - x0)
    src = np.float32([[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]])
    if theta < 90:
        layer = L
        dst = np.float32([[x0, y0], [x1, y0], [x1 + widen, y0 + c * ch], [x0 - widen, y0 + c * ch]])
        dst_src = np.float32([[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]])
    else:
        layer, bbox = card_layer(rng, npr, st, "0", digit_h, role, back=True)
        if layer is None:
            return
        src = np.float32([[bbox[0], bbox[3]], [bbox[2], bbox[3]], [bbox[2], bbox[1]], [bbox[0], bbox[1]]])
        dst = np.float32([[x0, y0], [x1, y0], [x1 + widen, y0 + c * ch], [x0 - widen, y0 + c * ch]])
    size, shift = B.extended()
    mat = shift @ cv2.getPerspectiveTransform(src, dst)
    turned = layer.warp(mat, size, perspective=True)
    turned.rgb *= rng.uniform(0.75, 1.15)
    turned.rgb = np.minimum(turned.rgb, 255 * turned.alpha[..., None])
    if theta >= 90:
        turned.digits = []
    old_ids = B.paste_ext(turned, cover=True, card=cid if theta <= 15 else None)
    if theta <= 15:
        B.add_counter(old, role, old_ids, card, flags=flags)
    elif theta >= 100:
        B.add_counter(new, role, new_ids, card, flags=flags)
    else:
        B.add_counter(old, role, [], card, label=UNREADABLE, flags=flags, why=WHY.index("flip"))
    if rng.random() < 0.8:  # the umpire's hand turning it
        edge_y = y0 + c * ch
        target = (rng.uniform(x0, x1), edge_y + rng.uniform(-0.1, 0.1) * ch)
        B.pending_hands.append((target, ch * rng.uniform(0.8, 1.3),
                                rng.choice(["bottom", "left", "right"]) if theta < 90 else "top",
                                len(B.counters) - 1))


def logo(rng, npr, B, st, cx, cy, w, h):
    """A logo between the counters: a coloured card, a triangle, a disc,
    stripes or a brand's initials."""
    c = contrasting(rng, B.back) if rng.random() < 0.7 else colour(sb.random_colour(rng))
    L = Layer(int(h) + 4, int(w) + 4)
    kind = rng.choice(["card", "triangle", "disc", "stripes", "initials"])
    if kind == "card":
        L.fill(rounded_rect(L.h, L.w, 2, 2, w + 2, h + 2, 0.05 * h), c)
        inner = contrasting(rng, c)
        L.fill(rounded_rect(L.h, L.w, w * 0.3, h * 0.3, w * 0.7, h * 0.7, 0.2 * h), inner)
    elif kind == "triangle":
        L.fill(poly_mask(L.h, L.w, [(2, h + 2), (w + 2, h + 2), (w + 2, 2)]), c)
    elif kind == "disc":
        m = np.zeros((L.h, L.w), np.float32)
        cv2.circle(m, (int(L.w / 2), int(L.h / 2)), int(min(w, h) / 2), 1.0, -1, cv2.LINE_AA)
        L.fill(m, c)
    elif kind == "stripes":
        for i in range(rng.randint(2, 4)):
            m = np.zeros((L.h, L.w), np.float32)
            m[int(i * h / 4):int(i * h / 4 + h / 8)] = 1
            L.fill(m, colour(sb.random_colour(rng)))
    else:
        t = GLYPHS.text(st.label_font, rng.choice(["BTY", "JL", "ST", "TT", "DHS", "XX"]), h * 0.6)
        if t is not None:
            mm = np.zeros((L.h, L.w), np.float32)
            th, tw = min(t.shape[0], L.h), min(t.shape[1], L.w)
            mm[:th, :tw] = t[:th, :tw]
            L.fill(mm, c)
    B.paste(L, int(cx - L.w / 2), int(cy - L.h / 2))
    B.decoys.append(((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), h * 0.7))


def extras(rng, npr, B, st, p):
    """Things on the board that are not counters: a brand, time-out cards,
    stickers, screws and hooks."""
    taken = [c["card"] for c in B.counters] + [box for box, _ in B.decoys]

    def free(w, h, tries=25):
        for _ in range(tries):
            x, y = rng.uniform(2, max(3, B.w - w - 2)), rng.uniform(2, max(3, H - h - 2))
            if all(x + w + 3 < a or b + 3 < x or y + h + 3 < c or d + 3 < y for a, c, b, d in taken):
                return x, y
        return None

    if rng.random() < 0.6:
        word = rng.choice(sb.BRANDS)
        hh = p * rng.uniform(0.15, 0.32)
        m = GLYPHS.text(st.label_font, word, hh)
        if m is not None:
            spot = free(m.shape[1], m.shape[0])
            if spot:
                box = place_text(rng, B, word, hh, contrasting(rng, B.back), spot[0] + m.shape[1] / 2, spot[1],
                                 st.label_font)
                if box:
                    B.decoys.append((box, hh))
                    taken.append(box)
    if rng.random() < 0.3:
        for _ in range(2):
            hh = p * rng.uniform(0.2, 0.4)
            m = GLYPHS.mask(st.label_font, "T", hh)
            if m is None:
                continue
            spot = free(m.shape[1] + 0.4 * hh, hh * 1.3)
            if not spot:
                continue
            card = contrasting(rng, B.back)
            L = Layer(int(hh * 1.3) + 2, int(m.shape[1] + 0.4 * hh) + 2)
            L.fill(np.ones((L.h, L.w), np.float32), card, st.gloss)
            mm = np.zeros((L.h, L.w), np.float32)
            mm[int(0.15 * hh):int(0.15 * hh) + m.shape[0], int(0.2 * hh):int(0.2 * hh) + m.shape[1]] = m
            L.fill(mm, contrasting(rng, card))
            B.paste(L, spot[0], spot[1])
            box = (spot[0], spot[1], spot[0] + L.w, spot[1] + L.h)
            B.decoys.append((box, hh))
            taken.append(box)
    if st.family == "plates":  # hooks the plates hang from
        for c in B.counters:
            x0, y0, x1, y1 = c["card"]
            for hx in ((x0 + x1) / 2,) if rng.random() < 0.5 else (x0 + 0.2 * (x1 - x0), x1 - 0.2 * (x1 - x0)):
                r = max(1.5, 0.04 * (y1 - y0))
                m = np.zeros((H, B.w), np.float32)
                cv2.circle(m, (int(hx * 16), int((y0 - r * 0.5) * 16)), int(r * 16), 1.0, -1, cv2.LINE_AA, shift=4)
                B.rgb = B.rgb * (1 - m[..., None]) + colour((60, 60, 60)) * m[..., None]


def legacy_board(rng, npr, fonts):
    """synth_boards.py's boards (the first generator's), as they were."""
    canvas, digits = sb.board(rng, fonts)
    st = Style()
    st.family = "legacy"
    B = Board(canvas.shape[1], canvas[0, 0])
    B.rgb = canvas.astype(np.float32)
    B.ink = sb.board.ink.astype(np.float32)
    B.gloss[:] = rng.uniform(0.1, 0.8)
    for d in digits:
        x0, y0, x1, y1 = d["box"]
        k = len(B.boxes)
        region = B.ink[y0:y1, x0:x1] > 0.5
        B.ids[y0:y1, x0:x1][region & (B.ids[y0:y1, x0:x1] == 0)] = k
        B.boxes.append((x0, y0, x1, y1))
    for c in sb.board.counters:
        x0, y0, x1, y1 = c["box"]
        ids = [k for k in range(1, len(B.boxes))
               if x0 - 1 <= (B.boxes[k][0] + B.boxes[k][2]) / 2 <= x1 + 1 and
               y0 - 1 <= (B.boxes[k][1] + B.boxes[k][3]) / 2 <= y1 + 1]
        if len(ids) != len(str(c["value"])):
            continue
        h = y1 - y0
        B.add_counter(c["value"], c["role"], ids, (x0 - 0.2 * h, y0 - 0.15 * h, x1 + 0.2 * h, y1 + 0.15 * h))
    return B, st


# ---------------------------------------------------------------- light on the board

def board_light(rng, npr, B):
    """Light mirrored in glossy cards and panels, and shadows across the
    board."""
    w = B.w
    yy, xx = np.mgrid[0:H, 0:w].astype(np.float32)
    glare = np.zeros((H, w), np.float32)
    if chance(rng, 0.18):  # fluorescent tubes
        a = rng.uniform(0, math.pi)
        along, across = xx * math.cos(a) + yy * math.sin(a), -xx * math.sin(a) + yy * math.cos(a)
        o = rng.uniform(across.min(), across.max())
        width, soft = rng.uniform(2, 0.12 * H), rng.uniform(0.5, 6)
        spacing = rng.uniform(1.5, 5) * width
        a0 = rng.uniform(along.min() - 100, along.max())
        length = rng.uniform(0.3, 2) * H
        span = np.clip((along - a0) / soft, 0, 1) * np.clip((a0 + length - along) / soft, 0, 1)
        for i in range(rng.choice([1, 1, 2, 3])):
            d = np.abs(across - o - i * spacing)
            glare += rng.uniform(50, 220) * np.clip((width / 2 - d) / soft + 0.5, 0, 1) * span
        B.flags |= FLAGS["tube"]
    if chance(rng, 0.08):  # a window
        cx, cy = rng.uniform(0, w), rng.uniform(0, H)
        ww, wh = rng.uniform(0.2, 1.2) * H, rng.uniform(0.2, 1.0) * H
        m = poly_mask(H, w, cv2.boxPoints(((cx, cy), (ww, wh), rng.uniform(-30, 30))))
        bars = np.ones((H, w), np.float32)
        for k in range(1, rng.randint(1, 4)):
            bx = int(cx - ww / 2 + k * ww / 4)
            bars[:, max(0, bx - 2):bx + 2] = 0.3
        bars[max(0, int(cy) - 2):int(cy) + 2] = 0.3
        glare += rng.uniform(60, 200) * cv2.GaussianBlur(m * bars, (0, 0), rng.uniform(1, 6))
        B.flags |= FLAGS["window"]
    if chance(rng, 0.05):  # an LED panel: a grid of bright points
        n, k = rng.randint(3, 8), rng.randint(2, 6)
        x0, y0, pitch = rng.uniform(0, w), rng.uniform(0, H), rng.uniform(4, 25)
        a = rng.uniform(-0.4, 0.4)
        spots = np.zeros((H, w), np.float32)
        for i in range(n):
            for j in range(k):
                px, py = x0 + i * pitch * math.cos(a) - j * pitch * math.sin(a), y0 + i * pitch * math.sin(a) + j * pitch * math.cos(a)
                if 0 <= px < w and 0 <= py < H:
                    spots[int(py), int(px)] = 1
        glare += cv2.GaussianBlur(spots, (0, 0), rng.uniform(0.8, 2.5)) * rng.uniform(800, 3000)
        B.flags |= FLAGS["ledgrid"]
    if chance(rng, 0.15):  # a broad sheen
        cx, cy, r = rng.uniform(0, w), rng.uniform(0, H), rng.uniform(0.3, 1.2) * H
        glare += rng.uniform(30, 120) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r))
        B.flags |= FLAGS["sheen"]
    if glare.any():
        tint = colour([1, 1, 1]) if rng.random() < 0.7 else colour(LIGHTS[rng.choice(list(LIGHTS))])
        B.rgb += (glare * B.gloss)[..., None] * tint
    if chance(rng, 0.12) and B.counters:  # a card turned white by a reflection
        c = rng.choice(B.counters)
        x0, y0, x1, y1 = c["card"]
        if rng.random() < 0.4 and x1 - x0 > 1.2 * (y1 - y0):  # one card of two
            mid = (x0 + x1) / 2
            x0, x1 = (x0, mid) if rng.random() < 0.5 else (mid, x1)
        shine = poly_mask(H, w, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
        if rng.random() < 0.5:
            a = rng.uniform(0, math.pi)
            ox, oy = rng.uniform(x0, x1), rng.uniform(y0, y1)
            shine *= ((xx - ox) * math.cos(a) + (yy - oy) * math.sin(a) > 0)
        shine = cv2.GaussianBlur(shine, (0, 0), rng.uniform(0.3, 2.0)) * rng.uniform(0.6, 1.0)
        B.rgb = B.rgb * (1 - shine[..., None]) + rng.uniform(215, 255) * shine[..., None]
        B.flags |= FLAGS["card_glare"]
        c["flags"] |= FLAGS["card_glare"]
    if chance(rng, 0.18):  # a hard shadow across the board
        a = rng.uniform(0, 2 * math.pi)
        ox, oy = rng.uniform(0, w), rng.uniform(0, H)
        side = ((xx - ox) * math.cos(a) + (yy - oy) * math.sin(a) > 0).astype(np.float32)
        if rng.random() < 0.5:  # a second edge: a band of shadow
            a2 = a + rng.uniform(-0.5, 0.5) + math.pi
            o2 = rng.uniform(0.1, 0.8) * H
            side *= ((xx - ox) * math.cos(a2) + (yy - oy) * math.sin(a2) + o2 > 0)
        side = cv2.GaussianBlur(side, (0, 0), rng.uniform(0.5, 8))
        dark = rng.uniform(0.3, 0.8)
        tint = colour([rng.uniform(0.9, 1.0), rng.uniform(0.95, 1.0), 1.0])
        B.rgb *= 1 - (1 - dark * tint) * side[..., None]
        B.flags |= FLAGS["shadow"]
    if chance(rng, 0.1):  # a soft shadow (someone standing in the light)
        cx, cy, r = rng.uniform(0, w), rng.uniform(0, H), rng.uniform(0.3, 1.0) * H
        B.rgb *= (1 - rng.uniform(0.2, 0.55) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r)))[..., None]
        B.flags |= FLAGS["shadow"]


def hands_on_board(rng, npr, B):
    """Umpires' hands on or near the cards, not flipping."""
    if not B.counters or not chance(rng, 0.14):
        return
    for _ in range(rng.choice([1, 1, 1, 2])):
        c = rng.choice(B.counters)
        x0, y0, x1, y1 = c["card"]
        ch = y1 - y0
        target = (rng.uniform(x0 - 0.3 * ch, x1 + 0.3 * ch), rng.uniform(y0 - 0.25 * ch, y1 + 0.25 * ch))
        place_hand(rng, npr, B, target, ch * rng.uniform(0.55, 1.4))
        for other in B.counters:
            ox0, oy0, ox1, oy1 = other["card"]
            if ox0 - 0.3 * ch < target[0] < ox1 + 0.3 * ch and oy0 - 0.3 * ch < target[1] < oy1 + 0.3 * ch:
                other["flags"] |= FLAGS["hand"]
            elif ox0 - ch < target[0] < ox1 + ch and oy0 - ch < target[1] < oy1 + ch:
                other["flags"] |= FLAGS["near_hand"]


# ---------------------------------------------------------------- camera

def scene(rng, npr, w, h):
    """What is around the board: a hall wall, curtains, a crowd, banners."""
    img = np.empty((h, w, 3), np.float32)
    img[:] = colour([rng.uniform(8, 210)] * 3) * colour([rng.uniform(0.9, 1.1) for _ in range(3)]) \
        if rng.random() < 0.35 else sb.random_colour(rng)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    kind = rng.choices(["flat", "curtain", "wall", "crowd", "banner"], [40, 15, 15, 15, 15])[0]
    if kind == "curtain":
        img[:] = colour([rng.uniform(5, 50)] * 3) * colour([1, 1, rng.uniform(1, 1.8)])
        img *= (0.75 + 0.25 * np.sin(xx / rng.uniform(2, 12) + soft_noise(npr, h, w, 20) * 3))[..., None]
    elif kind == "wall":
        img += ((soft_noise(npr, h, w, rng.uniform(3, 20)) - 0.5) * 30)[..., None]
        if rng.random() < 0.5:
            step = rng.uniform(6, 30)
            img *= (1 - 0.15 * ((yy % step) < 1.5))[..., None]
    elif kind == "crowd":
        for _ in range(int(w * h / rng.uniform(150, 600))):
            cx, cy, r = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(2, 12)
            cv2.circle(img, (int(cx), int(cy)), int(r), tuple(float(v) for v in (
                skin_tone(rng) if rng.random() < 0.4 else colour(sb.random_colour(rng)))), -1)
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 2))
    elif kind == "banner":
        y0 = rng.uniform(0, h)
        bh = rng.uniform(0.1, 0.4) * h
        band = (yy > y0) & (yy < y0 + bh)
        img[band] = sb.random_colour(rng)
    img += (rng.uniform(-50, 50) * xx / w + rng.uniform(-50, 50) * yy / h)[..., None]
    for _ in range(rng.randint(0, 3)):
        x0, y0 = rng.randrange(w), rng.randrange(h)
        img[y0:y0 + rng.randint(2, h), x0:x0 + rng.randint(2, w)] = sb.random_colour(rng)
    return img


def camera_view(rng, npr, B):
    """The board seen by a camera: the image, the board's corners in it
    (top-left, top-right, bottom-right, bottom-left), the board-to-camera
    matrix, the digits' height and where the picture's edge cuts the
    board (1 outside the picture)."""
    points = [c for c in B.counters if c["role"] == "points"] or B.counters
    ref = (points[0]["box"][3] - points[0]["box"][1]) if points else 0.4 * H
    ref = max(ref, 0.12 * H)
    r = rng.random()
    digit_px = math.exp(rng.uniform(math.log(6), math.log(20))) if r < 0.42 else \
        math.exp(rng.uniform(math.log(20), math.log(70))) if r < 0.95 else rng.uniform(70, 100)
    hc = H * digit_px / ref
    if hc > 420:  # keep the picture a sensible size (memory)
        hc, digit_px = 420.0, 420.0 * ref / H
    wc = B.w * hc / H
    near = rng.uniform(0.45, 1.0) if rng.random() < 0.7 else 1.0
    squeeze = rng.uniform(0.35, 1.0) if rng.random() < 0.7 else 1.0
    w = wc * squeeze
    left_h, right_h = (hc, hc * near) if rng.random() < 0.5 else (hc * near, hc)
    corners = np.float32([[0, (hc - left_h) / 2], [w, (hc - right_h) / 2],
                          [w, (hc + right_h) / 2], [0, (hc + left_h) / 2]])
    if rng.random() < 0.3:  # seen from above or below: one edge shorter
        k = rng.uniform(-0.15, 0.15) * w
        corners[0, 0] += k
        corners[1, 0] -= k
    turn = math.radians(rng.uniform(-8, 8) if rng.random() < 0.9 else rng.uniform(-15, 15))
    rot = np.float32([[math.cos(turn), -math.sin(turn)], [math.sin(turn), math.cos(turn)]])
    corners = (corners - corners.mean(0)) @ rot.T
    corners += np.float32([[rng.uniform(-1, 1) * 0.04 * hc for _ in range(2)] for _ in range(4)])
    margin = 0.7 * hc + 4
    corners -= corners.min(0)
    corners += margin
    size = (int(corners[:, 0].max() + margin), int(corners[:, 1].max() + margin))
    img = scene(rng, npr, size[0], size[1])
    scale = hc / H
    m = cv2.getPerspectiveTransform(np.float32([[0, 0], [B.w, 0], [B.w, H], [0, H]]), corners)
    rgb = cv2.GaussianBlur(B.rgb, (0, 0), max(0.01, 0.45 / scale))
    warped = cv2.warpPerspective(rgb, m, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    mask = cv2.warpPerspective(np.ones((H, B.w), np.float32), m, size, flags=cv2.INTER_LINEAR)[..., None]
    img = img * (1 - mask) + warped * mask
    if B.overhang:
        _, shift = B.extended()
        to_cam = m @ np.linalg.inv(shift)
        for rgb_o, alpha_o in B.overhang:
            sigma = max(0.01, 0.45 / scale)
            rgb_o, alpha_o = cv2.GaussianBlur(rgb_o, (0, 0), sigma), cv2.GaussianBlur(alpha_o, (0, 0), sigma)
            a = cv2.warpPerspective(alpha_o, to_cam, size, flags=cv2.INTER_LINEAR)[..., None]
            img = img * (1 - a) + cv2.warpPerspective(rgb_o, to_cam, size, flags=cv2.INTER_LINEAR)
    outside = np.zeros((size[1], size[0]), np.float32)
    if chance(rng, 0.035):  # the picture's edge cuts the board
        side = rng.choice(["left", "right", "top", "bottom"])
        if side in ("left", "right"):
            cut = int(rng.uniform(corners[:, 0].min(), corners[:, 0].max()))
            sl = (slice(None), slice(0, cut)) if side == "left" else (slice(None), slice(cut, None))
        else:
            cut = int(rng.uniform(corners[:, 1].min(), corners[:, 1].max()))
            sl = (slice(0, cut), slice(None)) if side == "top" else (slice(cut, None), slice(None))
        outside[sl] = 1
        B.flags |= FLAGS["edge"]
        return img, corners, m, digit_px, hc, outside, (side, cut)
    return img, corners, m, digit_px, hc, outside, None


def cut_picture(img, cut):
    """The picture ends at `cut`: beyond it the app's straightening repeats
    the edge pixels (BORDER_REPLICATE)."""
    side, pos = cut
    h, w = img.shape[:2]
    pos = min(max(pos, 1), (w if side in ("left", "right") else h) - 1)
    if side == "left":
        img[:, :pos] = img[:, pos:pos + 1]
    elif side == "right":
        img[:, pos:] = img[:, pos - 1:pos]
    elif side == "top":
        img[:pos] = img[pos:pos + 1]
    else:
        img[pos:] = img[pos - 1:pos]


def in_front(rng, npr, img, hidden, hc, glyphs_font):
    """People and things between the camera and the board."""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    flags = 0
    layers = []
    if chance(rng, 0.26):
        kind = rng.choices(["head", "body", "arm", "hand", "racket", "ball", "towel", "bottle"],
                           [18, 22, 14, 14, 8, 6, 8, 6])[0]
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        mask = np.zeros((h, w), np.float32)
        col = np.empty((h, w, 3), np.float32)
        opaque = True
        if kind == "head":
            rx = rng.uniform(0.12, 0.5) * hc
            cv2.ellipse(mask, (int(cx * 16), int(cy * 16)), (int(rx * 16), int(rx * rng.uniform(1.1, 1.35) * 16)),
                        rng.uniform(-15, 15), 0, 360, 1.0, -1, cv2.LINE_AA, shift=4)
            col[:] = jitter(rng, rng.choice(HAIR), 0.2)
            col *= (0.8 + 0.4 * soft_noise(npr, h, w, max(1, rx / 6)))[..., None]
            if rng.random() < 0.4:  # neck and ears
                cv2.ellipse(mask, (int(cx), int(cy + rx)), (int(rx * 0.6), int(rx * 0.8)), 0, 0, 360, 1.0, -1)
                skin = (yy > cy + rx * 0.6)[..., None]
                col = np.where(skin, skin_tone(rng), col)
            flags |= FLAGS["head"]
        elif kind == "body":
            rx, ry = rng.uniform(0.25, 0.9) * hc, rng.uniform(0.5, 1.5) * hc
            cv2.ellipse(mask, (int(cx * 16), int(cy * 16)), (int(rx * 16), int(ry * 16)), 0, 0, 360, 1.0, -1,
                        cv2.LINE_AA, shift=4)
            one = colour(sb.random_colour(rng))
            col[:] = one
            if rng.random() < 0.4:  # stripes
                period = rng.uniform(0.08, 0.4) * hc
                a = math.radians(rng.uniform(-20, 20)) + (math.pi / 2 if rng.random() < 0.3 else 0)
                band = ((xx * math.cos(a) + yy * math.sin(a)) / period) % 1 < rng.uniform(0.3, 0.6)
                col[band] = sb.random_colour(rng)
            if rng.random() < 0.3:  # a number on the shirt
                t = GLYPHS.text(glyphs_font, str(rng.randint(1, 99)), rng.uniform(0.2, 0.6) * hc)
                if t is not None:
                    tx, ty = int(cx - t.shape[1] / 2), int(cy - t.shape[0] / 2)
                    tm = np.zeros((h, w), np.float32)
                    x0, y0 = max(0, tx), max(0, ty)
                    x1, y1 = min(w, tx + t.shape[1]), min(h, ty + t.shape[0])
                    if x1 > x0 and y1 > y0:
                        tm[y0:y1, x0:x1] = t[y0 - ty:y1 - ty, x0 - tx:x1 - tx]
                        col = col * (1 - tm[..., None]) + contrasting(rng, one) * tm[..., None]
            col *= (0.85 + 0.3 * soft_noise(npr, h, w, max(2, rx / 3)))[..., None]
            flags |= FLAGS["body"]
        elif kind == "arm":
            a = rng.uniform(0, math.pi)
            ln, wd = rng.uniform(0.5, 2.0) * hc, rng.uniform(0.08, 0.25) * hc
            capsule(mask, (cx - ln * math.cos(a), cy - ln * math.sin(a)), (cx + ln * math.cos(a), cy + ln * math.sin(a)), wd)
            col[:] = skin_tone(rng) if rng.random() < 0.5 else jitter(rng, rng.choice(UNIFORM), 0.2)
            col *= (0.8 + 0.25 * soft_noise(npr, h, w, max(2, wd / 2)))[..., None]
            flags |= FLAGS["arm"]
        elif kind == "hand":
            length = rng.uniform(0.4, 1.6) * hc
            hl, tip = hand_layer(rng, npr, length, skin_tone(rng), jitter(rng, rng.choice(UNIFORM), 0.2),
                                 rng.choice(["open", "closed", "point", "grip"]))
            rot = cv2.getRotationMatrix2D(tip, rng.uniform(0, 360), 1.0)
            rot[:, 2] += np.float32([cx, cy]) - np.float32(tip)
            hl = hl.warp(rot, (w, h))
            mask = hl.alpha
            col = hl.rgb / np.maximum(hl.alpha[..., None], 1e-3)
            flags |= FLAGS["hand"]
        elif kind == "racket":
            r = rng.uniform(0.15, 0.4) * hc
            cv2.ellipse(mask, (int(cx), int(cy)), (int(r), int(r * 1.1)), rng.uniform(0, 180), 0, 360, 1.0, -1,
                        cv2.LINE_AA)
            a = rng.uniform(0, 2 * math.pi)
            capsule(mask, (cx + r * math.cos(a), cy + r * math.sin(a)),
                    (cx + 2 * r * math.cos(a), cy + 2 * r * math.sin(a)), 0.3 * r)
            col[:] = rng.choice([colour((180, 20, 25)), colour((20, 20, 20)), colour((30, 60, 160))])
            flags |= FLAGS["object"]
        elif kind == "ball":
            r = rng.uniform(0.03, 0.1) * hc
            cv2.circle(mask, (int(cx * 16), int(cy * 16)), int(r * 16) + 8, 1.0, -1, cv2.LINE_AA, shift=4)
            col[:] = rng.choice([colour((250, 250, 245)), colour((255, 140, 20))])
            if rng.random() < 0.6:
                k = motion_kernel(rng.uniform(3, 12) * r, rng.uniform(0, 180))
                mask = cv2.filter2D(mask, -1, k)
            flags |= FLAGS["object"]
        elif kind == "towel":
            pts = [(cx + rng.uniform(0.2, 0.6) * hc * math.cos(t), cy + rng.uniform(0.2, 0.6) * hc * math.sin(t))
                   for t in np.linspace(0, 2 * math.pi, 9)[:-1]]
            poly_mask(h, w, pts, mask=mask)
            col[:] = jitter(rng, rng.choice([(240, 240, 235), (230, 210, 180), (40, 60, 140), (200, 40, 40)]), 0.1)
            col *= (0.75 + 0.35 * soft_noise(npr, h, w, max(2, 0.05 * hc)))[..., None]
            flags |= FLAGS["object"]
        else:  # a bottle: see-through
            bw, bh = rng.uniform(0.08, 0.2) * hc, rng.uniform(0.3, 0.8) * hc
            rounded_rect(h, w, cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2, 0.3 * bw, mask=mask)
            col[:] = rng.choice([colour((200, 230, 255)), colour((120, 200, 120)), colour((240, 240, 240))])
            mask *= rng.uniform(0.3, 0.6)
            opaque = False
            flags |= FLAGS["object"]
        if kind in ("head", "body", "hand", "arm") and rng.random() < 0.6:  # near the camera: out of focus
            sigma = rng.uniform(0.5, 3)
            mask = cv2.GaussianBlur(mask, (0, 0), sigma)
            col = cv2.GaussianBlur(col, (0, 0), sigma)
        if rng.random() < 0.25:  # moving
            k = motion_kernel(rng.uniform(0.05, 0.4) * hc, rng.uniform(0, 180))
            mask = cv2.filter2D(mask, -1, k)
            flags |= FLAGS["motion"]
        layers.append((mask, col, opaque))
    if chance(rng, 0.04):  # the net, or netting round the court
        y0 = rng.uniform(0.3, 1.0) * h
        band = (yy > y0).astype(np.float32) if rng.random() < 0.7 else np.ones((h, w), np.float32)
        pitch = rng.uniform(2, 6)
        a = rng.uniform(-0.3, 0.3)
        u, v = xx * math.cos(a) + yy * math.sin(a), -xx * math.sin(a) + yy * math.cos(a)
        lines = ((u % pitch) < 0.9) | ((v % pitch) < 0.9)
        mesh = lines.astype(np.float32) * band * rng.uniform(0.5, 0.9)
        layers.append((mesh, np.full((h, w, 3), rng.uniform(5, 60), np.float32), False))
        if band.min() < 1:
            tape = ((yy > y0) & (yy < y0 + rng.uniform(0.02, 0.06) * hc)).astype(np.float32)
            layers.append((tape, np.full((h, w, 3), 240, np.float32), True))
        flags |= FLAGS["net"]
    if chance(rng, 0.04):  # a barrier along the bottom
        y0 = rng.uniform(0.55, 0.95) * h
        mask = (yy > y0 + (xx - w / 2) * rng.uniform(-0.1, 0.1)).astype(np.float32)
        col = np.empty((h, w, 3), np.float32)
        col[:] = jitter(rng, rng.choice([(20, 40, 120), (20, 90, 50), (150, 20, 25), (30, 30, 30)]), 0.15)
        layers.append((mask, col, True))
        flags |= FLAGS["barrier"]
    for mask, col, opaque in layers:
        img[:] = img * (1 - mask[..., None]) + col * mask[..., None]
        if opaque:
            hidden[:] = np.maximum(hidden, mask)
    return flags


def camera_effects(rng, npr, img, hidden, hc, font):
    """Light, people in front, optics, sensor, the phone's processing and
    compression (synth_counters.camera_effects, much extended)."""
    h, w = img.shape[:2]
    flags = in_front(rng, npr, img, hidden, hc, font)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Colour of the light and white balance.
    if rng.random() < 0.35:
        light = colour(LIGHTS[rng.choice(list(LIGHTS))])
        light = 1 + (light - 1) * rng.uniform(0.3, 1.0)  # white balance mostly corrected
        img *= light
        flags |= FLAGS["tint"]
    # Glare: hot spots.
    if chance(rng, 0.25):
        for _ in range(rng.choice([1, 1, 2, 3])):
            cx, cy = rng.uniform(0, w), rng.uniform(0, h)
            sx, sy = rng.uniform(0.05, 0.5) * h, rng.uniform(0.05, 0.5) * h
            img += (rng.uniform(30, 200) * np.exp(-((xx - cx) ** 2 / (2 * sx * sx) + (yy - cy) ** 2 / (2 * sy * sy))))[..., None]
        flags |= FLAGS["hotspot"]
    if chance(rng, 0.1):  # haze: light scattered in the lens or the air
        v = rng.uniform(0.1, 0.4) * (1 + rng.uniform(-0.5, 0.5) * (xx / w - 0.5))
        img[:] = img * (1 - v[..., None]) + rng.uniform(180, 255) * v[..., None]
        flags |= FLAGS["haze"]
    if chance(rng, 0.05):  # lens flare: ghosts on a line through the centre
        sx, sy = rng.uniform(0, w), rng.uniform(0, h)
        for k in range(rng.randint(2, 6)):
            t = rng.uniform(-1.2, 1.2)
            gx, gy = w / 2 + (sx - w / 2) * t, h / 2 + (sy - h / 2) * t
            m = np.zeros((h, w), np.float32)
            cv2.circle(m, (int(gx), int(gy)), int(rng.uniform(0.03, 0.25) * h), 1.0, -1, cv2.LINE_AA)
            m = cv2.GaussianBlur(m, (0, 0), rng.uniform(0.5, 3))
            img += (m * rng.uniform(15, 70))[..., None] * colour(sb.random_colour(rng)) / 255
        flags |= FLAGS["flare"]
    # Exposure, contrast, uneven light (as synth_counters.py).
    gain = rng.uniform(0.65, 1.25)
    if chance(rng, 0.08):
        gain = rng.uniform(1.3, 2.2)
        flags |= FLAGS["overexposed"]
    low = chance(rng, 0.08)
    if low:
        gain = rng.uniform(0.3, 0.55)
        flags |= FLAGS["low_light"]
    img = img * gain * np.float32([rng.uniform(0.9, 1.1) for _ in range(3)]) + rng.uniform(-35, 20)
    if chance(rng, 0.35):
        mean = img.mean()
        img = mean + (img - mean) * rng.uniform(0.4, 1.0)
    img += (rng.uniform(-40, 40) * (xx / w - 0.5) + rng.uniform(-40, 40) * (yy / h - 0.5))[..., None]
    if chance(rng, 0.06):  # blooming round the brightest parts
        bright = np.clip(img - 230, 0, None)
        img += cv2.GaussianBlur(bright, (0, 0), rng.uniform(1, 5)) * rng.uniform(0.5, 2.0)
        flags |= FLAGS["bloom"]
    if chance(rng, 0.15):  # vignetting
        r2 = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
        img *= (1 - rng.uniform(0.1, 0.45) * np.clip(r2 / 2, 0, 1))[..., None]
        flags |= FLAGS["vignette"]
    if chance(rng, 0.1):  # mains flicker caught by the rolling shutter
        period = rng.uniform(0.1, 0.7) * h
        img *= (1 + rng.uniform(0.04, 0.2) * np.sin(yy / period * 2 * math.pi + rng.uniform(0, 6.3)))[..., None]
        flags |= FLAGS["flicker"]
    img = np.clip(img, 0, 255)
    img = 255 * (img / 255) ** rng.uniform(0.7, 1.4)
    # Optics and motion.
    r = rng.random()
    if r < 0.4:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.2, 0.9))
    elif r < 0.4 + 0.12 * _severity[0]:
        img = cv2.filter2D(img, -1, disc_kernel(rng.uniform(0.6, 2.2)))
        flags |= FLAGS["defocus"]
    if chance(rng, 0.12):
        img = cv2.filter2D(img, -1, motion_kernel(rng.uniform(2, 7), rng.uniform(0, 180)))
        flags |= FLAGS["motion"]
    if chance(rng, 0.08):  # chromatic aberration: red and blue a little apart
        k = rng.uniform(0.001, 0.005)
        for ch_, s in ((0, 1 + k), (2, 1 - k)):
            mat = cv2.getRotationMatrix2D((w / 2, h / 2), 0, s)
            img[..., ch_] = cv2.warpAffine(img[..., ch_], mat, (w, h), borderMode=cv2.BORDER_REPLICATE)
        flags |= FLAGS["aberration"]
    # Sensor: noise (more in the dark), its colour blotchy.
    zoom = chance(rng, 0.13)
    if zoom:  # digital zoom: a smaller picture scaled up
        z = rng.uniform(1.5, 4)
        small = cv2.resize(img, (max(4, int(w / z)), max(4, int(h / z))), interpolation=cv2.INTER_AREA)
        sigma = rng.uniform(1, 8)
        small += npr.normal(0, sigma, small.shape).astype(np.float32)
        img = cv2.resize(small, (w, h), interpolation=rng.choice([cv2.INTER_LINEAR, cv2.INTER_CUBIC]))
        flags |= FLAGS["zoom"]
    else:
        sigma = rng.uniform(0, 7) * (2.2 if low else 1) * (0.6 + 0.4 * _severity[0])
        img += npr.normal(0, sigma, img.shape).astype(np.float32)
        if rng.random() < 0.3:
            blot = cv2.resize(npr.normal(0, sigma, (max(2, h // 4), max(2, w // 4), 3)).astype(np.float32), (w, h))
            img += blot - blot.mean(axis=2, keepdims=True)
    if chance(rng, 0.2):  # noise reduction
        img = cv2.bilateralFilter(np.clip(img, 0, 255).astype(np.float32), 5, rng.uniform(10, 40), 3)
        flags |= FLAGS["denoise"]
    if zoom or rng.random() < 0.3:  # sharpening
        s = rng.uniform(0.6, 1.6)
        img = img + rng.uniform(0.3, 1.5) * (img - cv2.GaussianBlur(img, (0, 0), s))
        flags |= FLAGS["sharpen"]
    if rng.random() < 0.3:  # saturation
        lum = img.mean(axis=2, keepdims=True)
        img = lum + (img - lum) * rng.uniform(0.5, 1.4)
    img = np.clip(np.nan_to_num(img), 0, 255).astype(np.uint8)
    if rng.random() < 0.85:  # video compression (BGR for the encoder, colour at half resolution)
        small_board = h < 60
        bgr = img[..., ::-1]
        for k in range(2 if chance(rng, 0.25) else 1):
            q = rng.randint(18, 70) if small_board else rng.randint(25, 92)
            ok, enc = cv2.imencode(".jpg", np.ascontiguousarray(bgr), [cv2.IMWRITE_JPEG_QUALITY, q])
            bgr = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            flags |= FLAGS["jpeg"] if k == 0 else FLAGS["jpeg2"]
        img = bgr[..., ::-1]
    return np.ascontiguousarray(img), flags


# ---------------------------------------------------------------- straightening, crops, labels

def straighten(rng, yuv, corners, bw, bh, outside):
    """The app's straightening from a user's outline (synth_counters.straighten),
    now and then further off; planes rounded as the phone stores them.
    Also returns what of the straight board was outside the picture."""
    hc = np.linalg.norm(corners[3] - corners[0])
    off = 0.06 if rng.random() < 0.9 else 0.12
    outline = corners + np.float32([[rng.uniform(-1, 1) * off * hc for _ in range(2)] for _ in range(4)])
    out_h = H
    out_w = int(round(out_h * bw / bh * rng.uniform(0.85, 1.15)))
    m = cv2.getPerspectiveTransform(outline, np.float32([[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]]))
    y, u, v = yuv
    half = m @ np.float32([[2, 0, 0.5], [0, 2, 0.5], [0, 0, 1]])
    planes = [cv2.warpPerspective(y, m, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)]
    planes += [cv2.warpPerspective(p, half, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
               for p in (u, v)]
    out = cv2.warpPerspective(outside, m, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                              borderValue=1)
    return np.round(np.stack(planes)), m, out, off > 0.06


def axis_weights(start, step, n, out, size):
    """Resampling weights along one axis: the bilinear samples (n per
    output pixel, averaged) of counter_crop as a matrix."""
    sub = (np.arange(n) + 0.5) / n
    pos = (start + (np.arange(out)[:, None] + sub[None, :]) * step - 0.5).ravel()
    pos = np.clip(pos, 0, size - 1)
    i0 = np.floor(pos).astype(np.int64)
    i1 = np.minimum(i0 + 1, size - 1)
    t = pos - i0
    rows = np.repeat(np.arange(out), n)
    wts = np.zeros((out, size))
    np.add.at(wts, (rows, i0), (1 - t) / n)
    np.add.at(wts, (rows, i1), t / n)
    return wts


def counter_crop(planes, cx, cy, digit_h, scale=1.0, bias=0.0):
    """synth_counters.counter_crop (lib/src/vision/counter_crop.dart) for
    all three planes at once, as two matrix products; values mapped to
    value * scale + bias first (video range, as counterCropYuv)."""
    _, h, w = planes.shape
    step = 1.5 * digit_h / CROP_H
    n = max(1, math.ceil(step))
    wx = axis_weights(cx - 1.5 * digit_h, step, n, CROP_W, w)
    wy = axis_weights(cy - 0.75 * digit_h, step, n, CROP_H, h)
    out = np.einsum("ij,cjk,lk->cil", wy, planes.astype(np.float64), wx, optimize=True)
    return np.clip(np.round(out * scale + bias), 0, 255).astype(np.uint8)


def shape_score(obs, ink, sigma):
    """How much of a digit's shape is still there: the strongest
    correlation, over Y, U and V, between what the camera saw and the
    digit's ink, both without their slow variation (light gradients)."""
    k = (0, 0)
    ink_hp = ink - cv2.GaussianBlur(ink, k, sigma)
    best = 0.0
    sd_ink = ink_hp.std()
    if sd_ink < 1e-6:
        return 0.0
    for p in obs:
        hp = p - cv2.GaussianBlur(p, k, sigma)
        sd = hp.std()
        if sd > 1e-6:
            best = max(best, abs(float(((hp - hp.mean()) * (ink_hp - ink_hp.mean())).mean() / (sd * sd_ink))))
    return best


def digit_metrics(straight, ink, ids, hidden, cards, marks, cid, k, box):
    """(covered, contrast, shape) of digit k in the straight board: the
    share of its ink that is covered; how far its ink stands out from its
    card, as a multiple of what synth_counters.readable asks (the larger of
    brightness and colour); and shape_score().

    The card is measured close round the digit (within 0.3 of its height,
    not touching its ink), on the counter's own card (`cards` == cid) when
    there are enough such pixels, without other marks (rings, shadows,
    neighbouring drum digits); medians and median deviations, so a corner
    of another card or a glint does not swing it."""
    x0, y0, x1, y1 = box
    dh = max(2.0, y1 - y0)
    pad = 0.35 * dh
    X0, Y0 = max(0, int(x0 - pad)), max(0, int(y0 - pad))
    X1, Y1 = min(straight.shape[2], int(x1 + pad) + 1), min(straight.shape[1], int(y1 + pad) + 1)
    if X1 - X0 < 3 or Y1 - Y0 < 3:
        return 1.0, 0.0, 0.0
    sl = (slice(Y0, Y1), slice(X0, X1))
    ink_r = ink[sl]
    on = (ids[sl] == k) & (ink_r > 0.6)
    if on.sum() < 4:
        return 1.0, 0.0, 0.0
    seen = hidden[sl] < 0.5
    covered = float((~seen[on]).mean())
    on_seen = on & seen
    r_out = max(2, int(round(0.3 * dh)))
    r_in = max(1, int(round(0.05 * dh)))
    disc = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    near = cv2.dilate(on.astype(np.uint8), disc(r_out)) > 0
    inked = cv2.dilate((ink_r > 0.05).astype(np.uint8), disc(r_in)) > 0
    around = near & ~inked & seen & (marks[sl] < 0.1)
    off = around & (cards[sl] == cid) if cid else around
    if off.sum() < 12:
        off = around
    if on_seen.sum() < 4 or off.sum() < 6:
        return covered, 0.0, 0.0
    a = straight[:, Y0:Y1, X0:X1].astype(np.float32)
    a_on, a_off = a[:, on_seen], a[:, off]
    m_on, m_off = np.median(a_on, axis=1), np.median(a_off, axis=1)
    d = np.abs(m_on - m_off)
    sd = 1.4826 * np.median(np.abs(a_off - m_off[:, None]), axis=1)
    contrast = max(d[0] / max(10, 0.8 * sd[0]), math.hypot(d[1], d[2]) / max(12, 0.8 * math.hypot(sd[1], sd[2])))
    # The shape on the digit's own box and a little round it (as calibrated).
    p2 = 0.15 * dh
    sy0, sx0 = max(0, int(y0 - p2)) - Y0, max(0, int(x0 - p2)) - X0
    sy1, sx1 = min(Y1, int(y1 + p2) + 1) - Y0, min(X1, int(x1 + p2) + 1) - X0
    a2, seen2, ink2 = a[:, sy0:sy1, sx0:sx1], seen[sy0:sy1, sx0:sx1], ink_r[sy0:sy1, sx0:sx1]
    obs = [np.where(seen2, a2[c], a2[c][seen2].mean() if seen2.any() else 0) for c in range(3)]
    shape = shape_score(obs, np.where(seen2, ink2, 0).astype(np.float32), 0.5 * dh)
    return covered, float(contrast), shape


def verdict(covered, contrast, shape, size):
    """WHY index for a counter's worst digit measurements and its digits'
    height in camera pixels (0: readable)."""
    if covered > HIDDEN_LIMIT:
        return WHY.index("hidden")
    if size < MIN_DIGIT_PX:
        return WHY.index("small")
    if contrast < CONTRAST_LIMIT:
        return WHY.index("contrast")
    if shape < SHAPE_LIMIT:
        return WHY.index("shape")
    return 0


def render(rng, npr, fonts, cats, previews):
    """One board through the camera and the app: its crops as (label,
    value, role, crop, flags, why, hidden, contrast, shape, counter_px),
    its family and the points digits' height in camera pixels."""
    B, st = build_board(rng, npr, fonts, cats)
    if not B.counters:
        return [], st.family, 0.0
    _severity[0] = rng.choices([v for v, _ in SEVERITY], [w for _, w in SEVERITY])[0]
    B.flags |= FLAGS["clean"] if _severity[0] < 1 else FLAGS["harsh"] if _severity[0] > 1 else 0
    hands_on_board(rng, npr, B)
    board_light(rng, npr, B)
    cam, corners, to_cam, digit_px, hc, hidden, cut = camera_view(rng, npr, B)
    # `hidden` (camera): outside the picture and people in front; the
    # board's own (hands, flipping cards) is warped from the board.
    cam, cam_flags = camera_effects(rng, npr, cam, hidden, hc, rng.choice(fonts))
    if cut:
        cut_picture(cam, cut)
    yuv = sc.to_yuv(cam)
    scale, bias = 1.0, 0.0
    flags = B.flags | cam_flags
    if rng.random() < 0.3:  # video range (iOS): stored 16-235, stretched back by the crop
        yuv = (np.round(16 + yuv[0] * 219 / 255), np.round(128 + (yuv[1] - 128) * 224 / 255),
               np.round(128 + (yuv[2] - 128) * 224 / 255))
        ys, cs = 255 / 219, 255 / 224
        scale = np.float64([ys, cs, cs])[:, None, None]
        bias = np.float64([-16 * ys, 128 * (1 - cs), 128 * (1 - cs)])[:, None, None]
        flags |= FLAGS["video_range"]
    straight, to_straight, out_s, far = straighten(rng, yuv, corners, B.w, H, hidden)
    if far:
        flags |= FLAGS["far_off"]
    full = to_straight @ to_cam
    size = (straight.shape[2], straight.shape[1])
    ink = cv2.warpPerspective(B.ink, full, size, flags=cv2.INTER_LINEAR)
    ids = cv2.warpPerspective(B.ids.astype(np.float32), full, size, flags=cv2.INTER_NEAREST).astype(np.int32)
    cards = cv2.warpPerspective(B.cards.astype(np.float32), full, size, flags=cv2.INTER_NEAREST).astype(np.int32)
    marks = cv2.warpPerspective(B.marks, full, size, flags=cv2.INTER_LINEAR)
    hid = np.maximum(out_s, cv2.warpPerspective(B.hidden, full, size, flags=cv2.INTER_LINEAR))
    crops = []
    for ci, c in enumerate(B.counters):
        box = sc.project(full, c["box"])
        dh = box[3] - box[1]
        if dh < 2:
            continue
        wide = rng.random() < 0.12  # the layout further off (the board or the phone moved)
        h_crop = dh * (rng.uniform(0.75, 1.3) if wide else rng.uniform(0.88, 1.12))
        cx = (box[0] + box[2]) / 2 + (rng.uniform(-0.35, 0.35) if wide else rng.uniform(-0.15, 0.15)) * h_crop
        cy = (box[1] + box[3]) / 2 + (rng.uniform(-0.25, 0.25) if wide else rng.uniform(-0.12, 0.12)) * h_crop
        why, cov, con, shp = c["why"], 0.0, 0.0, 0.0
        cam_box = sc.project(to_cam, c["box"])
        size = cam_box[3] - cam_box[1]  # this counter's digits in camera pixels
        if c["label"] is None:
            window = (cx - 1.5 * h_crop, cy - 0.75 * h_crop, cx + 1.5 * h_crop, cy + 0.75 * h_crop)
            con = shp = 99.0
            for k in c["ids"]:
                db = sc.project(full, B.boxes[k])
                area = max(1e-6, (db[2] - db[0]) * (db[3] - db[1]))
                inside = max(0, min(db[2], window[2]) - max(db[0], window[0])) * \
                    max(0, min(db[3], window[3]) - max(db[1], window[1]))
                if inside / area < 0.9:
                    why = WHY.index("outside")
                c_, n_, s_ = digit_metrics(straight, ink, ids, hid, cards, marks, ci + 1, k, db)
                cov, con, shp = max(cov, c_), min(con, n_), min(shp, s_)
            why = why or verdict(cov, con, shp, size)
            label = c["value"] if why == 0 else UNREADABLE
        else:
            label = c["label"]
        crops.append((label, c["value"], c["role"], counter_crop(straight, cx, cy, h_crop, scale, bias),
                      flags | c["flags"], why, cov, con, shp, size))
    if B.decoys and rng.random() < 0.06:  # a crop of something that is no counter
        box, _ = rng.choice(B.decoys)
        sbox = sc.project(full, box)
        dh = max(2.0, (sbox[3] - sbox[1]) * rng.uniform(0.9, 1.4))
        crops.append((UNREADABLE, -1, "points", counter_crop(straight, (sbox[0] + sbox[2]) / 2,
                                                             (sbox[1] + sbox[3]) / 2, dh, scale, bias),
                      flags | FLAGS["decoy"], WHY.index("decoy"), 0.0, 0.0, 0.0, dh * hc / H))
    if previews is not None and len(previews) < 14:
        previews.append((straight, [sc.project(full, c["box"]) for c in B.counters], st.family))
    return crops, st.family, digit_px


def save(path, **arrays):
    """np.savez with bzip2 (np.load reads it as any .npz): a fifth smaller
    than savez_compressed for these crops, and about as quick to write."""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_BZIP2, compresslevel=9) as z:
        for k, v in arrays.items():
            buf = io.BytesIO()
            np.lib.format.write_array(buf, np.ascontiguousarray(v))
            z.writestr(k + ".npy", buf.getvalue())


def relabel(d, hidden=HIDDEN_LIMIT, contrast=CONTRAST_LIMIT, shape=SHAPE_LIMIT, min_px=MIN_DIGIT_PX):
    """The labels of a shard (np.load) under other limits: crops unreadable
    for a reason other than legibility (mid-flip, outside the crop, ...)
    stay unreadable."""
    policy = ~np.isin(d["why"], LEGIBILITY)
    ok = (d["hidden"].astype(np.float32) <= hidden) & (d["contrast"].astype(np.float32) >= contrast) & \
        (d["shape"].astype(np.float32) >= shape) & (d["counter_px"] >= min_px) & ~policy & (d["value"] >= 0)
    return np.where(ok, d["value"].astype(np.int64), UNREADABLE)


def main():
    out, count, split, seed = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
    preview = sys.argv[5] if len(sys.argv) > 5 else None
    debug = os.environ.get("DEBUG") == "1"
    rng = random.Random(seed)
    np.random.seed(seed % (1 << 32))
    all_fonts = sb.usable_fonts(split)
    fonts = rng.sample(all_fonts, min(FONTS_PER_SHARD, len(all_fonts)))
    # Handwriting from the whole split: few fonts of a shard's sample are.
    hand = font_categories(all_fonts).get("HANDWRITING", [])
    cats = font_categories(fonts)
    cats["HANDWRITING"] = rng.sample(hand, min(25, len(hand))) if hand else fonts
    cols = {k: [] for k in ("x", "y", "value", "role", "digit_px", "counter_px", "family", "flags", "why",
                            "hidden", "contrast", "shape")}
    previews = [] if preview else None
    boards = failed = 0
    while boards < count:
        npr = np.random.default_rng(rng.randrange(1 << 62))
        try:
            crops, family, digit_px = render(rng, npr, fonts, cats, previews)
        except Exception:
            if debug:
                raise
            failed += 1
            if failed > 50 + count // 20:
                raise
            continue
        boards += 1
        for label, value, role, x, fl, why, cov, con, shp, size in crops:
            cols["x"].append(x)
            cols["counter_px"].append(size)
            cols["y"].append(label)
            cols["value"].append(value)
            cols["contrast"].append(min(con, 60000))
            cols["role"].append(0 if role == "points" else 1)
            cols["digit_px"].append(digit_px)
            cols["family"].append(FAMILIES.index(family))
            cols["flags"].append(fl)
            cols["why"].append(why)
            cols["shape"].append(shp)
            cols["hidden"].append(cov)
    save(out, x=np.array(cols["x"], np.uint8).reshape(-1, 3, CROP_H, CROP_W),
                        y=np.array(cols["y"], np.int64), value=np.array(cols["value"], np.int8),
                        role=np.array(cols["role"], np.int8),
                        digit_px=np.array(cols["digit_px"], np.float32),
                        counter_px=np.array(cols["counter_px"], np.float32), family=np.array(cols["family"], np.int8),
                        flags=np.array(cols["flags"], np.int64), why=np.array(cols["why"], np.int8),
                        hidden=np.array(cols["hidden"], np.float16),
                        contrast=np.array(cols["contrast"], np.float16), shape=np.array(cols["shape"], np.float16))
    if preview:
        write_preview(preview, previews, cols)
    ys = np.array(cols["y"])
    print(split, "boards:", boards, "crops:", len(ys), "unreadable:", int((ys == UNREADABLE).sum()),
          "failed:", failed)


def write_preview(path, previews, cols):
    """Contact sheets for looking at the data: straightened boards at full
    size (red: where the counters' digits are), seven per sheet
    (<path>, <path>_2.png, ...), and the first 48 crops at three times
    their size with their labels (<path>_crops.png)."""
    rows = []
    for img, boxes, fam in previews:
        vis = sc.yuv_to_bgr(img)
        for b in boxes:
            cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 0, 255), 1)
        cv2.putText(vis, fam, (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
        rows.append(vis)
    for k in range(0, len(rows), 7):
        part = rows[k:k + 7]
        width = max(r.shape[1] for r in part)
        sheet = np.vstack([np.pad(r, ((0, 6), (0, width - r.shape[1]), (0, 0))) for r in part])
        cv2.imwrite(path if k == 0 else path.replace(".png", "_%d.png" % (k // 7 + 1)), sheet)
    tiles = []
    for x, y, why in list(zip(cols["x"], cols["y"], cols["why"]))[:48]:
        t = cv2.resize(sc.yuv_to_bgr(x), (240, 120), interpolation=cv2.INTER_NEAREST)
        head = np.full((18, 240, 3), 40, np.uint8)
        cv2.putText(head, "#%d  %s %s" % (len(tiles) + 1, y if y != UNREADABLE else "-", WHY[why] if why else ""),
                    (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 0), 1)
        tiles.append(np.vstack([head, t, np.zeros((4, 240, 3), np.uint8)]))
    while len(tiles) % 6:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)])
    cv2.imwrite(path.replace(".png", "_crops.png"), grid)

if __name__ == "__main__":
    main()
