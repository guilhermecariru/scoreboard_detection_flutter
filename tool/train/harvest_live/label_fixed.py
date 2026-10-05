"""Labels a stream's counters from its overlay record without reading the
board: for small, blurred boards the app's reader (and so
tool/train/label_sequence_test.dart) finds no layout, though the digits
are plain to the eye. The camera is fixed and the tracker keeps the board
in place, so the counters are where the stream's config says ("layout":
{"points_l": [cx, cy, h], "points_r", "sets_l", "sets_r"}, fractions of
the board box: cx of its width, cy and h of its height).

    python label_fixed.py <work dir> <cfg.json> <source> <out.npz> [min quality]

Which overlay player is on which board side is worked out per game from
the board itself: when the record says player A scored, the side whose
points counter changed (before vs after, in the board crops) is A's.
A game counts only with 3+ such votes, 80%+ of them agreeing.

Frames: those chunk.py keeps (well inside a score on the record, in play,
board matched with min quality, default 0.6) where the board's red set
cards, if it has any, are where they usually are in the crop (else the
crop slipped or something is in front). Then every crop is compared
with the typical crop of each value on its side in that match (median
image, digit centre only): crops nearer another value's typical crop than
their own label's (the board did not show the record's score: flip late,
hand in front) are dropped, as are crops far from their value's typical
crop (over 2.5x the usual distance) and values seen in fewer than 3 frames.

out.npz as colour.py (x YUV 3x40x80, y, role 0 points / 1 sets, frame,
source) plus side (0 left, 1 right); <out>.counters.tsv as the labeller's.
"""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from chunk import split  # noqa: E402
from colour_counters import yuv  # noqa: E402
from synth_counters import counter_crop  # noqa: E402


def main():
    work, cfg_path, source, out = sys.argv[1:5]
    min_q = float(sys.argv[5]) if len(sys.argv) > 5 else 0.6
    cfg = json.load(open(cfg_path))
    layout = cfg["layout"]
    col = dict(np.load(os.path.join(work, "colour.npz")))
    index = {int(n): i for i, n in enumerate(col["n"])}
    quality = {}
    for line in open(os.path.join(work, "track.tsv")):
        n, q, _ = line.split("\t")
        quality[int(n)] = float(q)

    planes_cache = {}

    def planes(n):
        if n not in planes_cache:
            crop = col["x"][index[n]]
            bw = max(1, round(crop.shape[1] * 200 / crop.shape[0]))
            board = cv2.resize(crop, (bw, 200), interpolation=cv2.INTER_CUBIC)
            planes_cache.clear()
            planes_cache[n] = (bw, yuv(board))
        return planes_cache[n]

    shift = {}

    def cut_at(n, cx, cy, h):
        bw, p = planes(n)
        sx, sy = shift.get(n, (0.0, 0.0))
        return np.stack([counter_crop(q, (cx + sx) * bw, (cy + sy) * 200, h * 200) for q in p])

    def cut(n, slot):
        return cut_at(n, *layout[slot])

    def centre(c):  # the digit itself: middle of the crop, luma, blurred, normalized
        a = cv2.GaussianBlur(c[0, 4:36, 22:58].astype(np.float32), (3, 3), 0)
        return (a - a.mean()) / (a.std() + 8)

    # Where the red (set) cards are in each crop: the crop slips a little
    # as the camera is nudged (the counters are then cut that much further:
    # shift); far less red than usual = something in front (dropped).
    x = col["x"].astype(np.int16)
    nb, Hb, Wb, _ = x.shape
    yy, xx = np.mgrid[0:Hb, 0:Wb]
    red = (x[..., 0] > 110) & (x[..., 0] > x[..., 1] + 50)
    cnt = red.sum(axis=(1, 2))
    has_red = (cnt >= 6).mean() > 0.5 and cfg.get("align") != "none"
    rx = (red * xx).sum(axis=(1, 2)) / np.maximum(cnt, 1) / Wb
    ry = (red * yy).sum(axis=(1, 2)) / np.maximum(cnt, 1) / Hb
    if has_red:
        good = cnt >= 6
        mc, mx, my = np.median(cnt[good]), np.median(rx[good]), np.median(ry[good])
    # "align": "whole" (set cards side by side: one centroid) or "halves"
    # (set cards at both ends: one centroid per half, which must move
    # together; else the crop changed scale or something is in front).
    halves = cfg.get("align", "halves") == "halves"
    if has_red and halves:
        place = np.full((nb, 4), np.nan)
        for k, half in enumerate((xx < Wb / 2, xx >= Wb / 2)):
            m = red & half
            c = m.sum(axis=(1, 2))
            okc = c >= 6
            place[okc, 2 * k] = (m * xx).sum(axis=(1, 2))[okc] / c[okc] / Wb
            place[okc, 2 * k + 1] = (m * yy).sum(axis=(1, 2))[okc] / c[okc] / Hb
        usual = np.nanmedian(place, axis=0)
    for i, n in enumerate(col["n"]):
        if not has_red:
            shift[int(n)] = (0.0, 0.0)
        elif halves:
            if not np.isfinite(place[i]).all():
                continue
            d = place[i] - usual
            if abs(d[0] - d[2]) <= 0.03 and abs(d[1] - d[3]) <= 0.04:
                sx, sy = (d[0] + d[2]) / 2, (d[1] + d[3]) / 2
                if abs(sx) <= 0.15 and abs(sy) <= 0.2:
                    shift[int(n)] = (sx, sy)
        elif 0.6 * mc <= cnt[i] <= 1.6 * mc and abs(rx[i] - mx) <= 0.08 and abs(ry[i] - my) <= 0.12:
            # "red_ref": where the set cards are in the stream the layout
            # was marked on (a layout carried over to another stream of the
            # same board, whose box was found a little off).
            bx, by = cfg.get("red_ref", (mx, my))
            shift[int(n)] = (rx[i] - bx, ry[i] - by)
    aligned = set(shift)
    if has_red and not halves and cfg.get("sets_from_red", True):
        # Set cards side by side: their centres are a quarter of the red
        # area's width either side of its centroid (in the layout's frame).
        steady = [i for i, n in enumerate(col["n"]) if int(n) in shift
                  and abs(rx[i] - mx) < 0.01 and abs(ry[i] - my) < 0.02]
        if len(steady) >= 10:
            cols_ = red[steady].mean(axis=(0, 1)) > 0.25 * red[steady].mean(axis=(0, 1)).max()
            xs_ = np.nonzero(cols_)[0]
            w4 = (xs_[-1] - xs_[0] + 1) / Wb / 4
            bx, by = cfg.get("red_ref", (mx, my))
            layout = dict(layout)
            if "sets_l" in layout:
                layout["sets_l"] = [bx - w4, by, layout["sets_l"][2]]
                layout["sets_r"] = [bx + w4, by, layout["sets_r"][2]]
            print("set cards from the red area: %.3f %.3f, %.3f" % (bx - w4, bx + w4, by))
    if has_red and not halves:
        print("red cards' median place: %.3f %.3f" % (mx, my))
    print("red cards: %s; frames in place (after shifting) %d of %d" % (
        "yes" if has_red else "no", len(aligned), nb))

    # Refine each counter's place on this stream ("refine": true): centre
    # the cut on the digits' white ink in the median of many cuts (moves of
    # over half a digit height are not trusted and leave the place as is).
    if cfg.get("refine"):
        sample = sorted(aligned)[::max(1, len(aligned) // 150)]
        refined = {}
        for slot in list(layout):
            cx0, cy0, h = layout[slot]
            cx, cy = cx0, cy0
            if slot.startswith("sets"):
                # Set digits are white on red: the white-ink centre finds
                # the points digit beside them instead. Left as placed.
                refined[slot] = [cx0, cy0, h]
                continue
            for _ in range(3):
                cuts = np.array([cut_at(n, cx, cy, h) for n in sample], np.float32)
                if not len(cuts):
                    break
                y_, u_, v_ = np.median(cuts, axis=0)
                white = (y_ > 130) & (np.abs(u_ - 128) < 22) & (np.abs(v_ - 128) < 22)
                win = white[8:32, 14:66] * (y_[8:32, 14:66] - 100)
                if win.sum() <= 0:
                    break
                yy_, xx_ = np.mgrid[0:win.shape[0], 0:win.shape[1]]
                dx = (win * xx_).sum() / win.sum() + 14 - 39.5
                dy = (win * yy_).sum() / win.sum() + 8 - 19.5
                step = 1.5 * h * 200 / 40  # board px per crop px
                bw = planes(sample[0])[0]
                cx += dx * step / bw
                cy += dy * step / 200
            bw = planes(sample[0])[0] if sample else 1
            moved = np.hypot((cx - cx0) * bw, (cy - cy0) * 200) / (h * 200)
            refined[slot] = [cx, cy, h] if moved <= 0.5 else [cx0, cy0, h]
            print("  %s moved %.2f digit heights%s" % (slot, moved, "" if moved <= 0.5 else " (not trusted)"))
        layout = refined

    def ok(n):
        return n in index and quality.get(n, 0) >= 0.6

    xs, ys, roles, frames, sides, matches, games, where = [], [], [], [], [], [], [], []
    stats = {"games": 0, "oriented": 0}
    for mi, (m, keep, _) in enumerate(split(work, min_q, set(index))):
        # Runs of one record value in the match, in time order.
        runs = []
        for r in m:
            if runs and runs[-1][0] == r[1:]:
                runs[-1][1].append(r[0])
            else:
                runs.append((r[1:], [r[0]]))
        votes = {}  # sets -> [A left, A right]
        changed_d, still_d = [], []
        for (v0, f0), (v1, f1) in zip(runs, runs[1:]):
            if v0[2:] != v1[2:]:
                continue  # a game ended
            da, db = v1[0] - v0[0], v1[1] - v0[1]
            if sorted((da, db)) != [0, 1]:
                continue
            g0 = [n for n in f0 if ok(n)]
            g1 = [n for n in f1 if ok(n)]
            if not g0 or not g1:
                continue
            a, b = g0[len(g0) // 2], g1[len(g1) // 2]
            dl = np.abs(centre(cut(a, "points_l")) - centre(cut(b, "points_l"))).mean()
            dr = np.abs(centre(cut(a, "points_r")) - centre(cut(b, "points_r"))).mean()
            vote = votes.setdefault(v0[2:], [0, 0])
            left_changed = dl > 1.5 * dr
            right_changed = dr > 1.5 * dl
            if left_changed or right_changed:
                changed_d.append(max(dl, dr))
                still_d.append(min(dl, dr))
            if left_changed or right_changed:
                a_left = left_changed == (da == 1)
                vote[0 if a_left else 1] += 1
        orient = {}
        for sets, (al, ar) in votes.items():
            stats["games"] += 1
            if al + ar >= 3 and max(al, ar) >= 0.8 * (al + ar):
                orient[sets] = al > ar
                stats["oriented"] += 1
        print("match %d: votes per game %s" % (mi, {k: tuple(v) for k, v in votes.items()}))
        # A record that stops following the board (the overlay frozen while
        # play goes on): within one score on the record, the points cards
        # must not change. Runs over 120 s, or whose first and last board
        # differ like a scored point does, are dropped.
        stale = set()
        if changed_d:
            cut_d = 0.8 * np.median(changed_d)
            for v, fr in runs:
                g = [n for n in fr if ok(n) and n in aligned]
                bad = fr[-1] - fr[0] > 120
                if not bad and len(g) >= 4:
                    h_ = len(g) // 2
                    for slot in ("points_l", "points_r"):
                        c0 = np.median([centre(cut(n, slot)) for n in g[:h_]], axis=0)
                        c1 = np.median([centre(cut(n, slot)) for n in g[h_:]], axis=0)
                        bad = bad or np.abs(c0 - c1).mean() > cut_d
                if bad:
                    stale.update(fr)
            stats["stale"] = stats.get("stale", 0) + len(stale)
        for n, pa, pb, sa, sb in keep:
            if n not in aligned or n in stale:
                continue
            a_left = orient.get((sa, sb))
            if a_left is None:
                continue
            vals = {"points_l": pa if a_left else pb, "points_r": pb if a_left else pa}
            if "sets_l" in layout:
                vals["sets_l"] = sa if a_left else sb
                vals["sets_r"] = sb if a_left else sa
            for slot, v in vals.items():
                xs.append(cut(n, slot))
                sx_, sy_ = shift.get(n, (0.0, 0.0))
                cx_, cy_, h_ = layout[slot]
                where.append((cx_ + sx_, cy_ + sy_, h_))
                ys.append(v)
                roles.append(0 if slot.startswith("points") else 1)
                sides.append(0 if slot.endswith("_l") else 1)
                frames.append(n)
                matches.append(mi)
                games.append(mi * 100 + sa * 10 + sb)
    xs, ys, roles = np.array(xs, np.uint8).reshape(-1, 3, 40, 80), np.array(ys), np.array(roles)
    sides, frames, matches = np.array(sides), np.array(frames), np.array(matches)
    games = np.array(games)

    # Agreement with the stream's own typical crops.
    # Each crop must look like the stream's typical crop of its value (on
    # its side), typical over all matches: a match whose record does not
    # fit the board (the overlay showing another table, the board not
    # kept up) disagrees as a whole and is dropped game by game (under 60%
    # agreeing), and single crops that disagree (late flip, hand in front).
    agree = np.zeros(len(ys), bool)
    near = np.zeros(len(ys), bool)  # not far from its value's typical crop
    for role in (0, 1):
        for side in (0, 1):
            sel = np.nonzero((roles == role) & (sides == side))[0]
            if not len(sel):
                continue
            cen = np.array([centre(xs[i]) for i in sel])
            medians = {}
            for v in set(ys[sel].tolist()):
                m = ys[sel] == v
                if m.sum() >= 3:
                    medians[v] = np.median(cen[m], axis=0)
            if not medians:
                continue
            vals = list(medians)
            stack = np.array([medians[v] for v in vals])
            dist = np.array([np.abs(stack - c).mean(axis=(1, 2)) for c in cen])
            own = np.array([dist[j, vals.index(ys[i])] if ys[i] in medians else np.inf
                            for j, i in enumerate(sel)])
            typical = np.median(own[np.isfinite(own)])
            for j, i in enumerate(sel):
                # Nearest to its own value's typical crop, and not far
                # from it (a hand in front is far from every value).
                near[i] = np.isfinite(own[j]) and own[j] <= 2.5 * typical
                if near[i] and vals[int(dist[j].argmin())] == ys[i]:
                    agree[i] = True
    # "agree": "strict" keeps only crops nearest their own value's typical
    # crop; "loose" keeps every crop not far from it; "points" is strict
    # for points, loose for sets (a record lagging the board is off by a
    # point: spot checks found ~7% wrong among loose-only points crops);
    # games agreeing far less than the stream's usual are dropped either way.
    mode = cfg.get("agree", "strict")
    strict = mode == "strict"
    if mode == "points":  # strict for points (a lagging record is off by a point), loose for sets
        keep_mask = np.where(roles == 0, agree, near)
    else:
        keep_mask = agree.copy() if strict else near.copy()
    usual = np.median([agree[games == g].mean() for g in set(games.tolist()) if (games == g).sum() >= 8])
    dropped_games = []
    for g in sorted(set(games.tolist())):
        m = games == g
        print("  game %s frames %d-%d crops %d agreeing %.2f" % (
            (g // 100, g % 100 // 10, g % 10), frames[m].min(), frames[m].max(), m.sum(), agree[m].mean()))
        if agree[m].mean() < (0.6 if strict else 0.65 * usual):
            keep_mask[m] = False
            dropped_games.append((g // 100, g % 100 // 10, g % 10, round(float(agree[m].mean()), 2)))
    print("games dropped (match, sets, agreement):", sorted(dropped_games))
    print("record frames dropped as stale (score unchanged on the record while the board changed, or over 120 s):", stats.get("stale", 0))
    print("%s: games %d, oriented %d; crops %d, nearest their value's typical crop %d, kept %d" % (
        source, stats["games"], stats["oriented"], len(ys), agree.sum(), keep_mask.sum()))
    k = keep_mask
    if os.environ.get("ALL_OUT"):  # every candidate crop, for checking the filters
        np.savez_compressed(os.environ["ALL_OUT"], x=xs, y=ys, role=roles, side=sides,
                            frame=frames, game=games, agree=agree, keep=keep_mask)
    np.savez_compressed(out, x=xs[k], y=ys[k].astype(np.int64), role=roles[k].astype(np.int8),
                        frame=frames[k].astype(np.int32), side=sides[k].astype(np.int8),
                        where=np.array(where, np.float32).reshape(-1, 3)[k],
                        source=np.array([source] * int(k.sum())))
    with open(out.replace(".npz", ".counters.tsv"), "w") as f:
        for i in np.nonzero(k)[0]:
            slot = ("points_" if roles[i] == 0 else "sets_") + ("l" if sides[i] == 0 else "r")
            cx, cy, h = layout[slot]
            f.write("%s\t%d\t%s\t%d\t%.4f\t%.4f\t%.4f\n" % (
                source, frames[i], "points" if roles[i] == 0 else "sets", ys[i], cx, cy, h))


if __name__ == "__main__":
    main()
