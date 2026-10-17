"""One inspection image per error episode: the footage around the board,
the straightened board before / during / after, and the model's crops.

    python panels.py <out dir>
Writes <out dir>/<dataset>/<id>.png and <out dir>/episodes.tsv.
"""
import collections
import os
import subprocess
import sys

import cv2
import numpy as np

ROOT = "/Users/gcs/Desktop/ScoreBoard detection module"
S = os.path.dirname(os.path.abspath(__file__))
FFMPEG = os.path.join(ROOT, ".ml/venv/lib/python3.12/site-packages/imageio_ffmpeg/binaries/ffmpeg-macos-aarch64-v7.1")
U = 40

SETS = {
    "abm": dict(npz=".ml/counters/real_test/abm.npz", video="/Users/gcs/Downloads/ABM-CFEA.mp4",
                seq=".ml/abm/seq", tsv=None),
    "yt_PK1UiwEmrgc": dict(npz=".ml/counters/real_test/yt_PK1UiwEmrgc.npz", video=".ml/youtube/full264/PK1UiwEmrgc.mp4",
                           seq=".ml/youtube/seq/PK1UiwEmrgc", fps=2, tsv=".ml/data/yt_PK1UiwEmrgc.counters.tsv"),
    "yt_UofYbd1f5Xw": dict(npz=".ml/counters/real_test/yt_UofYbd1f5Xw.npz", video=".ml/youtube/full264/UofYbd1f5Xw.mp4",
                           seq=".ml/youtube/seq/UofYbd1f5Xw", fps=2, tsv=".ml/data/yt_UofYbd1f5Xw.counters.tsv"),
    "yt_-6OLhz2Vejs": dict(npz=".ml/counters/real_test/yt_-6OLhz2Vejs.npz", video=".ml/youtube/full/-6OLhz2Vejs.mp4",
                           seq=".ml/youtube/seq/-6OLhz2Vejs", fps=2, tsv=".ml/data/yt_-6OLhz2Vejs.counters.tsv"),
    "butterfly_grey": dict(npz=".ml/counters/real_test/butterfly_grey.npz", video=None,
                           seq=".ml/butterfly/thumbs", frames=".ml/butterfly/frames",
                           tsv=".ml/data/butterfly_match.counters.tsv"),
}


def name(c):
    return "unreadable" if c == U else str(int(c))


def rgb(crop):
    y, u, v = (crop[k].astype(np.float32) for k in range(3))
    r = y + 1.402 * (v - 128)
    g = y - 0.344136 * (u - 128) - 0.714136 * (v - 128)
    b = y + 1.772 * (u - 128)
    return np.clip(np.stack([b, g, r], -1), 0, 255).astype(np.uint8)


def text(img, s, org, scale=0.6, colour=(255, 255, 255), thick=1):
    (tw, th), base = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = org
    cv2.rectangle(img, (x - 2, y - th - 3), (x + tw + 2, y + base), (0, 0, 0), -1)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)


def fit(img, h=None, w=None):
    if h is not None:
        w2 = max(1, round(img.shape[1] * h / img.shape[0]))
        return cv2.resize(img, (w2, h), interpolation=cv2.INTER_CUBIC)
    h2 = max(1, round(img.shape[0] * w / img.shape[1]))
    return cv2.resize(img, (w, h2), interpolation=cv2.INTER_AREA)


def hstack(imgs, pad=8, bg=40):
    h = max(i.shape[0] for i in imgs)
    out = []
    for i in imgs:
        if i.ndim == 2:
            i = cv2.cvtColor(i, cv2.COLOR_GRAY2BGR)
        canvas = np.full((h, i.shape[1], 3), bg, np.uint8)
        canvas[:i.shape[0]] = i
        out += [canvas, np.full((h, pad, 3), bg, np.uint8)]
    return np.hstack(out[:-1])


def vstack(imgs, width, pad=8, bg=40):
    out = []
    for i in imgs:
        if i.ndim == 2:
            i = cv2.cvtColor(i, cv2.COLOR_GRAY2BGR)
        if i.shape[1] > width:
            i = fit(i, w=width)
        canvas = np.full((i.shape[0], width, 3), bg, np.uint8)
        canvas[:, :i.shape[1]] = i
        out += [canvas, np.full((pad, width, 3), bg, np.uint8)]
    return np.vstack(out[:-1])


def video_frame(video, sec):
    p = subprocess.run([FFMPEG, "-v", "error", "-ss", "%.2f" % sec, "-i", video, "-frames:v", "1",
                        "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True)
    if not p.stdout:
        return None
    return cv2.imdecode(np.frombuffer(p.stdout, np.uint8), cv2.IMREAD_COLOR)


def episodes(frame, err, gap=2):
    ef = np.unique(frame[err])
    eps = []
    for f in ef:
        if eps and f - eps[-1][1] <= gap:
            eps[-1][1] = f
        else:
            eps.append([int(f), int(f)])
    return eps


def main():
    out = sys.argv[1]
    only = sys.argv[2:] or list(SETS)
    rows = ["dataset\tid\tfrom\tto\tframe\terrors\tmax_wrong_conf\ttrack_quality\tconfusions\timage"]
    for ds in only:
        cfg = SETS[ds]
        d = np.load(os.path.join(ROOT, cfg["npz"]))
        p = np.load(os.path.join(S, "probs", ds + ".probs.npz"))
        x, y, probs, frame = d["x"], d["y"], p["probs"], p["frame"]
        pred, conf = probs.argmax(1), probs.max(1)
        err = pred != y
        track = {}
        tp = os.path.join(ROOT, cfg["seq"], "track.tsv")
        if os.path.exists(tp):
            for line in open(tp):
                n, q, box = line.rstrip("\n").split("\t")
                track[int(n)] = (float(q), tuple(map(int, box.split(","))))
        # labels per frame (all rows, for before/after captions)
        by_frame = collections.defaultdict(list)
        for i, f in enumerate(frame):
            by_frame[int(f)].append(i)
        os.makedirs(os.path.join(out, ds), exist_ok=True)
        for k, (a, b) in enumerate(episodes(frame, err, 2 * cfg.get("fps", 1))):
            idx = [i for f in range(a, b + 1) for i in by_frame.get(f, []) if err[i]]
            # middle error frame
            fs = sorted({int(frame[i]) for i in idx})
            mid = fs[len(fs) // 2]
            parts = []
            conf_s = collections.Counter("%s->%s" % (name(y[i]), name(pred[i])) for i in idx)
            wrong_num = [conf[i] for i in idx if pred[i] != U]
            title = np.full((70, 1000, 3), 40, np.uint8)
            text(title, "%s  episode %d  frames %d-%d (%d errors)  shown: frame %d (%.1f s)" % (ds, k, a, b, len(idx), mid, mid / cfg.get("fps", 1)),
                 (8, 26), 0.7)
            text(title, "errors (label->model): " + ", ".join("%s x%d" % kv for kv in conf_s.most_common(4)),
                 (8, 56), 0.6, (180, 220, 255))
            parts.append(title)
            # footage context
            if cfg.get("video") and mid in track:
                img = video_frame(os.path.join(ROOT, cfg["video"]), mid / cfg.get("fps", 1))
                if img is not None:
                    q, (x0, y0, x1, y1) = track[mid]
                    bw, bh = x1 - x0, y1 - y0
                    mx, my = int(bw * 1.2) + 20, int(bh * 1.5) + 20
                    X0, Y0 = max(0, x0 - mx), max(0, y0 - my)
                    X1, Y1 = min(img.shape[1], x1 + mx), min(img.shape[0], y1 + my)
                    ctx = img[Y0:Y1, X0:X1].copy()
                    cv2.rectangle(ctx, (x0 - X0, y0 - Y0), (x1 - X0, y1 - Y0), (0, 255, 255), 1)
                    ctx = fit(ctx, h=340)
                    text(ctx, "footage at %.1f s (frame %d); yellow box = tracked board, match quality %.2f" % (mid / cfg.get("fps", 1), mid, q),
                         (6, 20), 0.5)
                    parts.append(ctx)
            elif cfg.get("frames"):
                fp = os.path.join(ROOT, cfg["frames"], "f_%05d.jpg" % mid)
                if os.path.exists(fp):
                    ctx = fit(cv2.imread(fp), h=420)
                    text(ctx, "footage frame %d (screen recording)" % mid, (6, 20), 0.5)
                    parts.append(ctx)
            # straightened boards before / during / after
            boards = []
            for f, tag in ((a - 3 * cfg.get("fps", 1), "3 s before"), (mid, "during"), (b + 3 * cfg.get("fps", 1), "3 s after")):
                fp = os.path.join(ROOT, cfg["seq"], "f_%05d.pgm" % f)
                if not os.path.exists(fp):
                    continue
                g = cv2.cvtColor(cv2.imread(fp, cv2.IMREAD_GRAYSCALE), cv2.COLOR_GRAY2BGR)
                g = fit(g, h=200)
                labs = " ".join(name(y[i]) for i in by_frame.get(f, []))
                text(g, "%s (frame %d)" % (tag, f), (4, 18), 0.5)
                text(g, "labels: %s" % (labs or "none"), (4, 194), 0.5, (180, 255, 180))
                boards.append(g)
            if boards:
                parts.append(hstack(boards))
            # crops at the shown second
            crops = []
            for j, i in enumerate(by_frame[mid]):
                c = rgb(x[i])
                c = cv2.resize(c, (320, 160), interpolation=cv2.INTER_NEAREST)
                cap = np.full((64, 320, 3), 40, np.uint8)
                top3 = np.argsort(-probs[i])[:3]
                ok = pred[i] == y[i]
                text(cap, "counter %d (%s): label %s" % (j + 1, "points" if d["role"][i] == 0 else "sets", name(y[i])),
                     (4, 18), 0.5)
                text(cap, "model %s (%.2f) %s" % (name(pred[i]), conf[i], "OK" if ok else "WRONG"), (4, 38), 0.5,
                     (150, 255, 150) if ok else (120, 120, 255))
                text(cap, "next: " + ", ".join("%s %.2f" % (name(t), probs[i][t]) for t in top3[1:]), (4, 58), 0.45,
                     (200, 200, 200))
                crops.append(np.vstack([c, cap]))
            parts.append(hstack(crops))
            panel = vstack(parts, 1000)
            fn = os.path.join(out, ds, "ep%03d_%05d.png" % (k, a))
            cv2.imwrite(fn, panel)
            rows.append("\t".join(map(str, [ds, k, a, b, mid, len(idx), "%.2f" % max(wrong_num) if wrong_num else "", "%.2f" % track.get(mid, (-1,))[0],
                                            ",".join("%s x%d" % kv for kv in conf_s.most_common()), fn])))
        print(ds, "episodes", k + 1, flush=True)
    with open(os.path.join(out, "episodes_%s.tsv" % "_".join(only) if len(only) < len(SETS) else "episodes.tsv"), "w") as fh:
        fh.write("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
