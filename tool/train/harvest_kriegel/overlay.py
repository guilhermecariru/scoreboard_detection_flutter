"""Turns the OCR of the score text burned into a Lars Kriegel match video
into a record of the score, one row per frame (1 fps), for
label_sequence_test.dart's OVERLAY:

    python tool/train/harvest_kriegel/overlay.py <ocr dir> <ocr.tsv>[,<ocr_s.tsv>] <record.tsv>

<ocr dir> is one_pass.py's ocr/ (stacked tiles, tiles.txt); <ocr.tsv> what
ocr_lines prints for it, and for the same tiles as inverted saturation
(ocr_s/): a frame's reading is clean only when the views agree. The text is two centred lines: the sets ("1:0")
over the points between the names ("Wolter 3:1 Lobitz").

A frame's reading only counts when it is unambiguous (a separator between
the numbers, or just two digits); readings missing the separator ("110")
only fill frames between two clean readings of the same score. Then:
- a score must be read in at least MIN_FRAMES frames over MIN_SPAN seconds
  (a misreading rarely repeats; a real score is shown 4+ s);
- consecutive scores must follow (a point for either player, a few at most
  when frames were missed, or a new game at 0:0 with one more set for one
  player): a score that fits neither neighbour is dropped, then both
  scores around any remaining misfit;
- sets are each score stretch's majority reading, else carried over within
  the game (points do not go down within a game).
Not written: a won game's final score (often never put on the board) and,
in the deciding game, the score at which the players change ends.
Writes rows: frame, A points, B points, A sets, B sets (sets may be
empty), group (game number x 2, +1 in the deciding game after the change
of ends: label_kriegel_test.dart finds the board's orientation per group),
and prints a summary.
"""
import collections
import re
import sys

MIN_FRAMES = 3
MIN_SPAN = 2
FILL_GAP = 4
MIN_CHAIN = 4  # scores in a chain that follow one another, when there are misfits  # fill frames between two clean readings at most this far apart

DIGITS = str.maketrans({"O": "0", "o": "0", "Q": "0", "D": "0", "U": "0",
                        "l": "1", "I": "1", "i": "1", "|": "1", "!": "1", "L": "1", "J": "1",
                        "Z": "2", "z": "2", "S": "5", "s": "5", "B": "8", "g": "9", "G": "6",
                        "b": "6", "T": "7", "A": "4"})
SEPS = ":;.,'\"·•-"


def candidates(token, top):
    """Possible (a, b) for a score token. Unique when it has a separator or
    is just two digits."""
    t = token.translate(DIGITS)
    m = re.fullmatch(r"(\d{1,2})\s*[%s]\s*(\d{1,2})" % re.escape(SEPS), t)
    if m:
        return {(int(m[1]), int(m[2]))}, True
    m = re.fullmatch(r"(\d)\s*e\s*(\d{1,2})|(\d{1,2})\s*e\s*(\d)", token)
    if m:
        g = [x for x in m.groups() if x is not None]
        return {(int(g[0]), int(g[1]))}, True
    if not re.fullmatch(r"\d{2,4}", t):
        return set(), False
    if len(t) == 2:
        return {(int(t[0]), int(t[1]))}, True
    out = set()
    for k in range(1, len(t)):
        a, b = t[:k], t[k:]
        if len(a) <= 2 and len(b) <= 2:
            out.add((int(a), int(b)))
        # the separator read as a digit
        if t[k] in "18" and k + 1 < len(t):
            a, b = t[:k], t[k + 1:]
            if len(a) <= 2 and len(b) <= 2:
                out.add((int(a), int(b)))
    out = {(a, b) for a, b in out if a <= top and b <= top
           and not (len(str(a)) == 2 and str(a)[0] == "0")}
    return out, False


def valid_points(a, b):
    return 0 <= a <= 30 and 0 <= b <= 30 and not (max(a, b) > 11 and abs(a - b) > 2)


def parse_frame(lines):
    """lines: [(text, x, y, w, h)] of one tile -> (points cands, clean,
    sets cands, clean)."""
    pts, pclean, sets, sclean = set(), False, set(), False
    pts_y = None
    for text, x, y, w, h in sorted(lines, key=lambda l: l[2]):
        words = text.split()
        if len(words) >= 3:
            # names around the score: letters both sides
            for k in range(1, len(words) - 1):
                left, right = " ".join(words[:k]), " ".join(words[k + 1:])
                if sum(c.isalpha() for c in left) >= 3 and sum(c.isalpha() for c in right) >= 3:
                    c, clean = candidates(words[k], 30)
                    c = {v for v in c if valid_points(*v)}
                    if c:
                        pts, pclean, pts_y = c, clean and len(c) == 1, y
                        break
    for text, x, y, w, h in lines:
        t = text.replace(" ", "")
        if len(t) > 5 or sum(ch.isalpha() and ch not in "OoIlSZB" for ch in t) > 0:
            continue
        if pts_y is not None and y > pts_y:
            continue  # the sets line is above the points
        # Sets are single digits: whatever stands between two digits is the
        # separator ("181", "1R1" for 1:1).
        m = re.fullmatch(r"(\d)\S(\d)", t.translate(DIGITS))
        if m:
            c, clean = {(int(m[1]), int(m[2]))}, True
        else:
            c, clean = candidates(t, 4)
        c = {v for v in c if v[0] <= 4 and v[1] <= 4}
        if c:
            sets, sclean = c, clean and len(c) == 1
    return pts, pclean, sets, sclean


def combine(views):
    """One frame's readings from several views of the text: clean when
    the clean readings agree and every other reading allows the value."""
    cands = [c for c, _ in views if c]
    cleans = {next(iter(c)) for c, clean in views if clean}
    if len(cleans) == 1:
        v = next(iter(cleans))
        if all(v in c for c in cands):
            return {v}, True
    return set().union(*cands) if cands else set(), False


def main():
    ocr_dir, ocr_tsvs, out = sys.argv[1:4]
    tiles, tile_h, gap = map(int, open(ocr_dir + "/tiles.txt").read().split())
    sheet_h = tiles * (tile_h + gap)
    views = []
    for ocr_tsv in ocr_tsvs.split(","):
        per_frame = collections.defaultdict(list)
        for line in open(ocr_tsv):
            r = line.rstrip("\n").split("\t")
            if len(r) < 6:
                continue
            k = int(r[0][2:7])
            x, y, w, h = map(float, r[2:6])
            cy = (y + h / 2) * sheet_h
            i = int(cy // (tile_h + gap))
            if i >= tiles:
                continue
            per_frame[k * tiles + i].append((r[1], x, (cy - i * (tile_h + gap)) / tile_h, w, h))
        views.append(per_frame)
    if not any(views):
        open(out, "w").close()
        print("no text")
        return
    last = max(max(v) for v in views if v)
    per_frame = {n for v in views for n in v}
    P, PC, S, SC = {}, {}, {}, {}
    for n in range(last + 1):
        parsed = [parse_frame(v.get(n, [])) for v in views]
        P[n], PC[n] = combine([(p[0], p[1]) for p in parsed])
        S[n], SC[n] = combine([(p[2], p[3]) for p in parsed])

    # Clean points readings and runs of the same value.
    clean = {n: next(iter(P[n])) for n in P if PC[n]}
    runs = []  # [value, [frames]]
    for n in sorted(clean):
        v = clean[n]
        if runs and runs[-1][0] == v:
            runs[-1][1].append(n)
        else:
            runs.append([v, [n]])
    runs = [r for r in runs if len(r[1]) >= MIN_FRAMES and r[1][-1] - r[1][0] >= MIN_SPAN]
    # Merge neighbours that became equal after dropping short runs.
    merged = []
    for r in runs:
        if merged and merged[-1][0] == r[0]:
            merged[-1][1].extend(r[1])
        else:
            merged.append(r)
    runs = merged

    # Sets per run: majority of clean set readings within its frames.
    def run_sets(r):
        c = collections.Counter(next(iter(S[n])) for n in range(r[1][0], r[1][-1] + 1) if SC[n])
        if not c:
            return None
        (v, k), total = c.most_common(1)[0], sum(c.values())
        return v if k >= 2 and k >= 0.6 * total else None

    def won(a, b):
        return max(a, b) >= 11 and abs(a - b) >= 2

    sets = [run_sets(r) for r in runs]
    # Carry sets within a game: same set score while points do not reset.
    for k in range(1, len(runs)):
        if sets[k] is None and sets[k - 1] is not None and sum(runs[k][0]) > sum(runs[k - 1][0]):
            sets[k] = sets[k - 1]
    # ... and back, but not from a won game's last score (the set may be
    # counted already).
    for k in range(len(runs) - 2, -1, -1):
        if (sets[k] is None and sets[k + 1] is not None and sum(runs[k][0]) < sum(runs[k + 1][0])
                and not won(*runs[k + 1][0])):
            sets[k] = sets[k + 1]

    def follows(k0, k1):
        (a0, b0), (a1, b1) = runs[k0][0], runs[k1][0]
        s0, s1 = sets[k0], sets[k1]
        da, db = a1 - a0, b1 - b0
        step = da >= 0 and db >= 0 and 1 <= da + db <= 3
        if s0 is not None and s1 is not None and s0 != s1:
            d = (s1[0] - s0[0], s1[1] - s0[1])
            if d not in ((1, 0), (0, 1)):
                return False
            # a new game from about 0:0, or the winning point shown with the
            # set already counted
            return a1 + b1 <= 3 or (step and won(a1, b1) and (a1 > b1) == (d == (1, 0)))
        if step:
            return True
        # a new game where the sets were not read
        return (s0 is None or s1 is None) and a1 + b1 <= 2 and a0 + b0 >= 11

    # Drop runs that fit neither neighbour (a misreading, or the video's
    # own score text being wrong), then both runs around any remaining
    # misfit: which of the two is wrong cannot be told.
    alive = list(range(len(runs)))
    while True:
        bad = [k for j, k in enumerate(alive)
               if 0 < j < len(alive) - 1 and not follows(alive[j - 1], k) and not follows(k, alive[j + 1])]
        if not bad:
            break
        alive = [k for k in alive if k not in bad]
    # Chains of scores that follow one another; a short chain between
    # misfits is a run of misreadings that happen to fit each other (an 8
    # read as 3 for a while: 3:1, 3:2, 3:3 for 8:1, 8:2, 8:3).
    drop = set()
    chains = [alive[:1]]
    for k0, k1 in zip(alive, alive[1:]):
        if follows(k0, k1):
            chains[-1].append(k1)
        else:
            drop |= {k0, k1}
            chains.append([k1])
    for c in chains:
        if len(c) < MIN_CHAIN and len(chains) > 1:
            drop |= set(c)
    keep = [k in alive and k not in drop for k in range(len(runs))]
    rows = {}
    game, prev = 0, None
    dropped_end = dropped_switch = 0
    for k, r in enumerate(runs):
        if not keep[k]:
            continue
        v = r[0]
        frames = r[1]
        if prev is not None and (sum(v) < sum(runs[prev][0]) or (
                sets[k] is not None and sets[prev] is not None and sets[k] != sets[prev])):
            game += 1
        prev = k
        a, b = v
        # A won game's last point is often never put on the board (the
        # cards go back to 0:0 and the set is counted): not labelled.
        if max(a, b) >= 11 and abs(a - b) >= 2:
            dropped_end += 1
            continue
        # The deciding game (2:2 in sets): the players change ends when
        # one reaches 5, and the board is turned: each half has its own
        # orientation (group), and the moment of turning is not labelled.
        deciding = sets[k] is not None and sets[k][0] == sets[k][1] == 2
        half = 1 if deciding and max(a, b) >= 5 else 0
        if deciding and max(a, b) == 5 and min(a, b) < 5:
            dropped_switch += 1
            continue
        # fill frames between clean readings when they could be this score
        filled = set(frames)
        for f0, f1 in zip(frames, frames[1:]):
            if f1 - f0 <= FILL_GAP:
                for n in range(f0 + 1, f1):
                    if not PC[n] and (not P[n] or v in P[n]):
                        filled.add(n)
        for n in filled:
            rows[n] = (v, sets[k], game * 2 + half)
    with open(out, "w") as f:
        for n in sorted(rows):
            (a, b), s, g = rows[n]
            f.write("%d\t%d\t%d\t%s\t%s\t%d\n" % (n, a, b, "" if s is None else s[0],
                                                 "" if s is None else s[1], g))
    print("frames %d, with text %d, clean points %d, runs %d kept %d (game ends %d, end changes %d not "
          "used), games %d, record rows %d, with sets %d" % (
              last + 1, len(per_frame), len(clean), len(runs), sum(keep), dropped_end, dropped_switch,
              game + 1, len(rows), sum(1 for v in rows.values() if v[1] is not None)))


if __name__ == "__main__":
    main()
