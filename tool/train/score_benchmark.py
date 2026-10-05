"""Scores a phone benchmark run (example/lib/benchmark.dart) against an
independent record of the match: a livestream's score overlay
(tool/train/read_overlay.py).

    python tool/train/score_benchmark.py <overlay.tsv> <run dir> [points|sets]

The board is read as left/right, the overlay lists players; sides swap
between games, so scores are compared as unordered pairs (points only, or
with sets). The overlay is typed by an operator and the board flipped by
the umpire, so they can be some seconds apart: an update counts as right
when the overlay shows the same score within a minute of it.

Counts:
- updates: every score the app sent, right or never on the overlay nearby
  (the overlay skips a game's last point: 10-7 goes straight to the next
  game, so a game-winning score one point past the overlay's last counts
  as right);
- changes: every point on the overlay, caught (the app sent that score
  within a minute) or missed.
"""
import json
import os
import sys
from collections import Counter

WINDOW = 60  # seconds either way


def overlay_states(path):
    """(second, game, sets pair, points pair) whenever the overlay changes."""
    states, prev = [], None
    for line in open(path).read().splitlines()[1:]:
        r = line.split("\t")
        if "" in r[1:] or "?" in "".join(r[1:]):
            continue
        sec, game = int(r[0]), r[2]
        sa, pa, sb, pb = map(int, r[4:8])
        st = (game, (sa, pa), (sb, pb))
        if st != prev:
            states.append((sec, game, (sa, sb), (pa, pb)))
            prev = st
    return states


def parse(score):
    """'5-3 (1-0)' -> ((5, 3), (1, 0)); sets may be missing."""
    pts, _, rest = score.partition(" ")
    a, b = map(int, pts.split("-"))
    sets = None
    if rest.startswith("("):
        sa, sb = map(int, rest.strip("()").split("-"))
        sets = (sa, sb)
    return (a, b), sets


def key(points, sets, mode):
    if mode == "sets" and sets is not None:
        return frozenset([(points[0], sets[0]), (points[1], sets[1])]) | {("pair",)}
    return tuple(sorted(points))


def main():
    overlay, run = sys.argv[1], sys.argv[2]
    mode = sys.argv[3] if len(sys.argv) > 3 else "points"
    frames = [l.split("\t") for l in open(os.path.join(run, "frames.tsv")).read().splitlines()[1:]]
    end = int(frames[-1][0]) / 1000  # a run cut short only covers this far
    states = [st for st in overlay_states(overlay) if st[0] <= end]
    start = states[0][0]
    events = [json.loads(l) for l in open(os.path.join(run, "events.jsonl"))]

    # Scores the overlay showed, with when; plus the game-winning scores it
    # skips (one point past its last score of a game, to 11+ with a 2-point
    # lead).
    shown = []
    for i, (sec, game, sets, pts) in enumerate(states):
        shown.append((sec, key(pts, sets, mode)))
        nxt = states[i + 1] if i + 1 < len(states) else None
        if nxt and (nxt[2] != sets or nxt[1] != game):
            for k in (0, 1):
                won = list(pts)
                won[k] += 1
                if won[k] >= 11 and won[k] - won[1 - k] >= 2:
                    s2 = list(sets)
                    s2[k] += 1
                    shown.append((nxt[0], key(tuple(won), tuple(s2), mode)))

    def on_overlay(sec, k):
        return any(abs(sec - t) <= WINDOW and kk == k for t, kk in shown)

    rows = []
    for e in events:
        sec = e["videoMs"] / 1000
        pts, sets = parse(e["score"])
        phase = "warm-up (before the first point)" if sec < start else "match"
        ok = on_overlay(sec, key(pts, sets, mode))
        rows.append((sec, e["type"], e["score"], phase, ok))
    print("App updates: %d" % len(rows))
    for phase in ("warm-up (before the first point)", "match"):
        rs = [r for r in rows if r[3] == phase]
        if rs:
            good = sum(r[4] for r in rs)
            print("  %-34s %4d sent, %4d right, %3d not on the overlay" % (phase, len(rs), good, len(rs) - good))
    wrong = [r for r in rows if not r[4] and r[3] == "match"]
    for sec, typ, score, _, _ in wrong[:40]:
        print("    %s  %-10s %s" % (clock(sec), typ, score))

    # Overlay points: was each caught?
    sent = [(r[0], key(*parse(r[2]), mode)) for r in rows]
    caught, missed, delays = 0, [], []
    for sec, game, sets, pts in states:
        k = key(pts, sets, mode)
        hits = [t for t, kk in sent if kk == k and sec - WINDOW / 2 <= t <= sec + WINDOW]
        if hits:
            caught += 1
            delays.append(min(hits, key=lambda t: abs(t - sec)) - sec)
        else:
            missed.append((sec, game, sets, pts))
    print("\nOverlay scores: %d, the app sent %d of them (%.0f%%), missed %d" % (
        len(states), caught, 100 * caught / len(states), len(missed)))
    if delays:
        delays.sort()
        print("  app update minus overlay change: median %+.1f s, middle half %+.1f to %+.1f s" % (
            delays[len(delays) // 2], delays[len(delays) // 4], delays[3 * len(delays) // 4]))
    games = Counter(m[1] for m in missed)
    print("  missed per game (overlay 'jogo'):", dict(sorted(games.items())))

    match = [f for f in frames if int(f[0]) / 1000 >= start]
    read = sum(1 for f in match if f[2])
    print("\nFrames during the match: %d, with a score read: %d (%.0f%%); average read time %.0f ms" % (
        len(match), read, 100 * read / max(1, len(match)),
        sum(int(f[4]) for f in match) / max(1, len(match))))


def clock(sec):
    s = int(sec)
    return "%d:%02d:%02d" % (s // 3600, s // 60 % 60, s % 60)


if __name__ == "__main__":
    main()
