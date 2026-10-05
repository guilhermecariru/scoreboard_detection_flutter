"""Splits a stream's overlay record into individual matches for the
labeller (tool/train/label_sequence_test.dart), which works out which
player is on which board side per game by pooling every frame with the same
sets: across matches that pooling would mix orientations, so each match is
labelled on its own.

    python chunk.py <work dir> <min quality>

Reads <work dir>/record.tsv (overlay.py) and track.tsv / seq (scan.py);
writes <work dir>/chunks/m<k>/seq (symlinks) and m<k>/overlay.tsv.

Frames whose score on the board is uncertain are left out of the record:
  - within LAG s of a change on the record;
  - board not matched (camera elsewhere);
  - 0:0 (between games the overlay resets before or after the umpire does,
    and before a match the board may still show the last one);
  - a finished game (11:x, the umpire may already have reset the cards);
  - a deciding game from 5 points on (players change ends, the umpire may
    turn the board mid-game, which per-game orientation cannot follow).
"""
import os
import sys

LAG = 5  # s around a change on the record (the cards are flipped at another moment); key frames are 5 s apart


def split(work, min_q, have=None):
    """[(match rows, kept rows)]: the record split into matches, and the
    rows of each that are safe to label (see above). have: frame numbers
    with a board crop (default: all)."""
    quality = {}
    for line in open(os.path.join(work, "track.tsv")):
        n, q, _ = line.split("\t")
        quality[int(n)] = float(q)
    rows = []
    for line in open(os.path.join(work, "record.tsv")):
        n, pa, pb, sa, sb = map(int, line.split())
        rows.append((n, pa, pb, sa, sb))
    # Matches: sets never go down within one; a long gap ends one too.
    matches, cur = [], []
    for r in rows:
        p = cur[-1] if cur else None
        if cur and (r[3] + r[4] < p[3] + p[4] or r[0] - p[0] > 900
                    or r[3] < p[3] or r[4] < p[4]
                    or (r[3:] == p[3:] and r[1] + r[2] < p[1] + p[2] - 2)):
            matches.append(cur)
            cur = []
        cur.append(r)
    if cur:
        matches.append(cur)
    out = []
    for m in matches:
        if len(m) < 30:
            continue
        win = max(max(r[3], r[4]) for r in m)
        # Runs of one score on the record (gaps where it was unread
        # included): a frame is kept only LAG s inside its run.
        run_of, start = {}, 0
        for j in range(1, len(m) + 1):
            if j == len(m) or m[j][1:] != m[start][1:]:
                for r in m[start:j]:
                    run_of[r[0]] = (m[start][0], m[j - 1][0])
                start = j
        keep, decider_over = [], False
        for n, pa, pb, sa, sb in m:
            s, e = run_of[n]
            if n - s < LAG or e - n < LAG:
                continue
            if sa == sb == win - 1 and win >= 2 and max(pa, pb) >= 5:
                decider_over = True
            if decider_over and sa == sb:
                continue
            if pa == pb == 0:
                continue
            if max(pa, pb) >= 11 and abs(pa - pb) >= 2:
                continue
            if quality.get(n, 0) < min_q or (have is not None and n not in have):
                continue
            keep.append((n, pa, pb, sa, sb))
        if len(keep) < 15:
            continue
        out.append((m, keep, win))
    return out


def main():
    work, min_q = sys.argv[1], float(sys.argv[2])
    chunks = os.path.join(work, "chunks")
    os.makedirs(chunks, exist_ok=True)
    seq = os.path.join(work, "seq")
    have = set(int(f[2:7]) for f in os.listdir(seq) if f.endswith(".pgm"))
    k = 0
    for m, keep, win in split(work, min_q, have):
        d = os.path.join(chunks, "m%02d" % k)
        os.makedirs(os.path.join(d, "seq"), exist_ok=True)
        for n in range(m[0][0], m[-1][0] + 1):
            if n in have:
                dst = os.path.join(d, "seq", "f_%05d.pgm" % n)
                if not os.path.lexists(dst):
                    os.symlink(os.path.join(seq, "f_%05d.pgm" % n), dst)
        with open(os.path.join(d, "overlay.tsv"), "w") as f:
            for r in keep:
                f.write("\t".join(map(str, r)) + "\n")
        print("m%02d: frames %d-%d, record %d, kept %d, best of %d" % (
            k, m[0][0], m[-1][0], len(m), len(keep), 2 * win - 1))
        k += 1


if __name__ == "__main__":
    main()
