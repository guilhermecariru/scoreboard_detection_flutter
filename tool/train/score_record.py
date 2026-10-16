"""Scores what the app recorded in a phone benchmark run
(example/lib/benchmark.dart): the confirmed score it showed and the updates
it sent, after the tracker, not single frames.

    python tool/train/score_record.py abm <run dir> [verified.json]
    python tool/train/score_record.py butterfly <run dir> [verified.json]

The true score over time comes from an independent record of the match:
- abm: the livestream's overlay (.ml/abm/overlay.tsv). Its known faults are
  handled: it skips a game's last point and resets to 0-0 before the
  umpire flips the board, and the stretches checked by eye where it was
  wrong (.ml/abm/overlay_wrong.json) are left out. Points only (the board
  shows no sets).
- butterfly: the board timeline read by the old template reader
  (.ml/data/butterfly_match.events.txt); its gaps (resync) are unknown.
  Points and sets.
[verified.json]: [[from second, to second, "score" or null], ...] from
checking the board by eye; overrides the record there (null: unknown).

Sides swap between games, so scores compare as unordered pairs.

Reports:
- shown right: the share of the match (10 frames a second) where the
  confirmed score on screen was the true score, give or take TOL seconds;
- points: each true score, shown by the app or missed;
- wrong updates: scores the app sent that were never true nearby, and how
  long each stayed on screen (status events, which repeat the score, are
  left out);
- unconfirmed: when frames.tsv has the uncertain column, the share of the
  wrong-score and right-score time the app flagged the score as uncertain;
- games: whether each game's final score was recorded.
"""
import json
import os
import sys

TOL = 15  # seconds either way between the record and the board
ABM = ".ml/abm"
BUTTERFLY = ".ml/data/butterfly_match.events.txt"


def parse(score):
    """'5-3 (1-0)' -> ((5, 3), (1, 0)); sets None when not shown."""
    pts, _, rest = score.strip().partition(" ")
    a, b = map(int, pts.split("-"))
    sets = None
    if rest.startswith("("):
        sets = tuple(map(int, rest.strip("()").split("-")))
    return (a, b), sets


class Key:
    def __init__(self, with_sets):
        self.with_sets = with_sets

    def __call__(self, pts, sets):
        if self.with_sets:
            if sets is None:
                return None
            return tuple(sorted([(pts[0], sets[0]), (pts[1], sets[1])]))
        return tuple(sorted(pts))


def game_won(pts):
    return max(pts) >= 11 and abs(pts[0] - pts[1]) >= 2


def abm_reference(key):
    """[(from, to, {accepted keys}, game)] from the overlay; None = unknown."""
    states, prev = [], None
    for line in open(os.path.join(ABM, "overlay.tsv")).read().splitlines()[1:]:
        r = line.split("\t")
        if "" in r[1:] or "?" in "".join(r[1:]):
            continue
        sec, game = int(r[0]), r[2]
        sa, pa, sb, pb = map(int, r[4:8])
        st = (game, (sa, sb), (pa, pb))
        if st != prev:
            states.append((sec, game, (sa, sb), (pa, pb)))
            prev = st
    segs = []
    for i, (sec, game, sets, pts) in enumerate(states):
        end = states[i + 1][0] if i + 1 < len(states) else sec + 600
        nxt = states[i + 1] if i + 1 < len(states) else None
        ok = {key(pts, None)}
        if nxt and (nxt[2] != sets or nxt[1] != game) and nxt[3] == (0, 0):
            # The overlay skipped the winning point(s) and went to 0-0 before
            # the board: the game's end could be any time from here on.
            for k in (0, 1):
                won = list(pts)
                won[k] = max(pts[k] + 1, 11, pts[1 - k] + 2)
                if won[k] - pts[k] <= 2:
                    ok.add(key(tuple(won), None))
        segs.append([sec, end, ok, "%s/%d" % (game, sum(sets) + 1)])
    # After a reset the board shows the last game's final until flipped
    # (counted with that game).
    for i in range(1, len(segs)):
        if segs[i][2] == {key((0, 0), None)} and len(segs[i - 1][2]) > 1:
            segs[i][2] = segs[i][2] | segs[i - 1][2]
            segs[i][3] = segs[i - 1][3]
    wrong = json.load(open(os.path.join(ABM, "overlay_wrong.json")))
    return segs, [(a, b) for a, b, _ in wrong]


def butterfly_reference(key):
    lines = [l.split(" ", 2) for l in open(BUTTERFLY).read().splitlines() if l.strip()]
    segs, unknown = [], []
    for i, (sec, typ, score) in enumerate(lines):
        sec = int(sec.rstrip("s"))
        end = int(lines[i + 1][0].rstrip("s")) if i + 1 < len(lines) else sec + 600
        pts, sets = parse(score)
        segs.append([sec, end, {key(pts, sets)}, None])
        if i + 1 < len(lines) and lines[i + 1][1] == "resync" or key(pts, sets) is None:
            unknown.append((sec, end))  # the template reader lost the board
    # Game number from the sets.
    game = 1
    for s in segs:
        k = next(iter(s[2]))
        if k is not None:
            game = sum(p[1] for p in k) + 1
        s[3] = "game %d" % game
    return segs, unknown


def load_verified(path, key):
    """[(from, to, keys or None)] checked by eye."""
    if not path or not os.path.exists(path):
        return []
    out = []
    for a, b, score in json.load(open(path)):
        out.append((a, b + 1, None if score is None else {key(*parse(score))}))
    return out


def main():
    which, run = sys.argv[1], sys.argv[2]
    key = Key(with_sets=which == "butterfly")
    segs, unknown = (abm_reference if which == "abm" else butterfly_reference)(key)
    verified = load_verified(sys.argv[3] if len(sys.argv) > 3 else None, key)

    # What was true in each second: verified by eye, else the record
    # (None where unknown).
    truth = {}
    for a, b, ok, _ in segs:
        for t in range(a, b):
            truth[t] = ok
    for a, b in unknown:
        for t in range(a, b + 1):
            truth[t] = None
    for a, b, ok in verified:
        for t in range(a, b):
            truth[t] = ok

    def accepted(t):
        return truth.get(int(t))

    def true_near(t, k):
        known = False
        for dt in range(-TOL, TOL + 1):
            ok = truth.get(int(t) + dt)
            if ok is not None:
                known = True
                if k in ok:
                    return True
        return False if known else None

    frames = [l.split("\t") for l in open(os.path.join(run, "frames.tsv")).read().splitlines()[1:]]
    events = [json.loads(l) for l in open(os.path.join(run, "events.jsonl"))]
    first = int(frames[0][0]) / 1000
    last = int(frames[-1][0]) / 1000
    match_from = max(first, min(s[0] for s in segs if s[2] != {key((0, 0), (0, 0) if key.with_sets else None)}) - 60)

    # Shown right: every frame in the match where the truth is known.
    right = wrong = unknown_n = blank = 0
    flagged = {True: 0, False: 0}
    wrong_runs, cur = [], None
    for f in frames:
        t = int(f[0]) / 1000
        if t < match_from:
            continue
        if not f[3]:
            blank += 1
            continue
        pts, sets = parse(f[3])
        verdict = true_near(t, key(pts, sets))
        if verdict is None:
            unknown_n += 1
        elif verdict:
            right += 1
        else:
            wrong += 1
            if cur and cur[1] >= t - 0.5 and cur[2] == f[3]:
                cur[1] = t
            else:
                cur = [t, t, f[3]]
                wrong_runs.append(cur)
        if verdict is not None and len(f) > 5 and f[5] == "1":
            flagged[bool(verdict)] += 1
    known = right + wrong
    print("Match on screen from %s to %s" % (clock(match_from), clock(last)))
    print("  confirmed score right %.1f%% of the time (%d of %d frames; %d frames truth unknown, %d before the first score)" % (
        100 * right / max(1, known), right, known, unknown_n, blank))
    print("  wrong on screen: %d stretches, %.0f s in all" % (
        len(wrong_runs), sum(b - a + 0.1 for a, b, _ in wrong_runs)))
    for a, b, s in wrong_runs:
        if b - a >= 2:
            print("    %s  %5.1f s  showed %s" % (clock(a), b - a + 0.1, s))
    if frames and len(frames[0]) > 5:
        statuses = sum(1 for e in events if e.get("type") == "status")
        print("  flagged unconfirmed: %.1f%% of the wrong-score time, %.1f%% of the right-score time; %d status events" % (
            100 * flagged[False] / max(1, wrong), 100 * flagged[True] / max(1, right), statuses))

    # Updates sent.
    sent = [(e["videoMs"] / 1000, e["type"], e["score"]) for e in events if e.get("type") != "status"]
    bad = []
    for t, typ, score in sent:
        if t < match_from:
            continue
        v = true_near(t, key(*parse(score)))
        if v is False:
            bad.append((t, typ, score))
    in_match = [s for s in sent if s[0] >= match_from]
    print("\nUpdates sent in the match: %d; not true nearby: %d" % (len(in_match), len(bad)))
    for t, typ, score in bad:
        print("    %s  %-10s %s" % (clock(t), typ, score))

    # Points: every true score.
    shown_at = {}
    for f in frames:
        if f[3]:
            k = key(*parse(f[3]))
            shown_at.setdefault(k, []).append(int(f[0]) / 1000)
    true_states = []
    for a, b, ok, game in sorted(segs, key=lambda s: s[0]):
        if a < match_from or a > last:
            continue
        if accepted(a + 0.5) is None:
            continue
        true_states.append((a, b, ok, game))
    caught, missed, delays = 0, [], []
    import bisect
    for a, b, ok, game in true_states:
        hit = None
        for k in ok:
            ts = shown_at.get(k, [])
            i = bisect.bisect_left(ts, a - 2 * TOL)
            if i < len(ts) and ts[i] <= b + 4 * TOL:
                hit = ts[i] if hit is None else min(hit, ts[i])
        if hit is not None:
            caught += 1
            delays.append(hit - a)
        else:
            missed.append((a, ok, game))
    print("\nTrue scores in the match: %d; shown by the app: %d (%.1f%%); missed: %d" % (
        len(true_states), caught, 100 * caught / max(1, len(true_states)), len(missed)))
    for a, ok, game in missed:
        print("    %s  %s  %s" % (clock(a), game, " or ".join(fmt(k) for k in ok)))
    if delays:
        delays.sort()
        print("  shown after the record changed: median %+.1f s, middle half %+.1f to %+.1f s" % (
            delays[len(delays) // 2], delays[len(delays) // 4], delays[3 * len(delays) // 4]))

    # Games: the last score of each game, was it recorded?
    games = {}
    for a, b, ok, game in true_states:
        games.setdefault(game, []).append((a, b, ok))
    good = 0
    lines = []
    for game, st in games.items():
        finals = [s for s in st if any(game_won(k if not key.with_sets else (k[0][0], k[1][0])) for k in s[2])]
        if not finals:
            continue
        a, b, ok = finals[-1]
        ks = [k for k in ok if game_won(k if not key.with_sets else (k[0][0], k[1][0]))]
        hit = any(any(a - 2 * TOL <= t <= b + 4 * TOL for t in shown_at.get(k, [])) for k in ks)
        good += hit
        lines.append("    %-10s %s  %s" % (game, " or ".join(fmt(k) for k in ks), "recorded" if hit else "NOT recorded"))
    print("\nGames ended in the run: %d; final score recorded: %d" % (len(lines), good))
    for l in lines:
        print(l)

    reads = [int(f[4]) for f in frames if f[1] == "scanning"]
    reads.sort()
    print("\nPhone: %d frames, read time median %d ms, 95th percentile %d ms" % (
        len(reads), reads[len(reads) // 2], reads[int(0.95 * len(reads))]))


def fmt(k):
    if isinstance(k[0], tuple):
        return "%d-%d (%d-%d)" % (k[0][0], k[1][0], k[0][1], k[1][1])
    return "%d-%d" % k


def clock(sec):
    s = int(sec)
    return "%d:%02d:%02d" % (s // 3600, s // 60 % 60, s % 60)


if __name__ == "__main__":
    main()
