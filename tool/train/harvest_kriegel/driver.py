"""Runs run_one.sh over the Lars Kriegel videos, JOBS at a time, until a
deadline:

    python tool/train/harvest_kriegel/driver.py [--jobs 3] [--until 17:15] [--ids id,...]

Order: videos whose survey still shows a known board (prescreen.tsv), then
those of the largest hall clusters (halls.json), then the rest of
.ml/youtube/kriegel_all.tsv. Held-out test videos are never run.
Resume-safe: run_one.sh skips ids already in log.tsv or out/. When YouTube
refuses downloads ("confirm you're not a bot"), the id goes back in the
queue and the driver waits BACKOFF seconds, then checks with one cheap
request before starting more downloads.
"""
import argparse
import datetime
import json
import os
import subprocess
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
K = os.path.join(ROOT, ".ml/harvest/kriegel")
HELD_OUT = {"PK1UiwEmrgc", "UofYbd1f5Xw", "-6OLhz2Vejs", "OHl1gkNJPMI"}
BACKOFF = 600


def queue():
    ids = [l.split("|")[0] for l in open(os.path.join(ROOT, ".ml/youtube/kriegel_all.tsv")) if "|" in l]
    halls = json.load(open(os.path.join(ROOT, ".ml/youtube/harvest/halls.json")))
    order = []
    # Videos whose survey still shows a known board first (prescreen.py).
    pre = os.path.join(K, "prescreen.tsv")
    if os.path.exists(pre):
        rows = [l.rstrip("\n").split("\t") for l in open(pre)]
        order += [r[0] for r in sorted((r for r in rows if len(r) == 4 and r[3] == "1"),
                                       key=lambda r: -float(r[1]))]
    for rep, members in sorted(halls.items(), key=lambda kv: -len(kv[1])):
        order += [rep] + members
    order += ids
    seen, out = set(), []
    for i in order:
        if i not in seen and i not in HELD_OUT:
            seen.add(i)
            out.append(i)
    done = set()
    log = os.path.join(K, "log.tsv")
    if os.path.exists(log):
        done = {l.split("\t")[0] for l in open(log)}
    return [i for i in out if i not in done and not os.path.exists(os.path.join(K, "out", i + ".npz"))]


def reachable(vid):
    """One cheap look at a video's formats: False while YouTube asks to
    confirm we are not a bot."""
    r = subprocess.run([os.path.join(ROOT, ".ml/venv/bin/yt-dlp"), "-q", "--no-warnings", "-g", "-f",
                        "bv*[height<=720]", "--", "https://www.youtube.com/watch?v=" + vid],
                       capture_output=True, text=True)
    return "not a bot" not in r.stderr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--until", default="17:15")
    ap.add_argument("--ids", default="")
    a = ap.parse_args()
    hh, mm = map(int, a.until.split(":"))
    deadline = datetime.datetime.now().replace(hour=hh, minute=mm, second=0)
    todo = a.ids.split(",") if a.ids else queue()
    todo = [i for i in todo if i not in HELD_OUT]
    running = {}
    blocked_until = 0
    script = os.path.join(ROOT, "tool/train/harvest_kriegel/run_one.sh")
    while todo or running:
        for vid, p in list(running.items()):
            if p.poll() is not None:
                del running[vid]
                if p.returncode == 3:
                    todo.insert(0, vid)
                    blocked_until = time.time() + BACKOFF
                    print(time.strftime("%H:%M"), vid, "blocked by YouTube, waiting", flush=True)
                else:
                    print(time.strftime("%H:%M"), vid, "done", flush=True)
        if datetime.datetime.now() >= deadline:
            if not running:
                break
        elif todo and len(running) < a.jobs and time.time() >= blocked_until:
            if blocked_until and not running and not reachable(todo[0]):
                blocked_until = time.time() + BACKOFF
                print(time.strftime("%H:%M"), "still blocked by YouTube, waiting", flush=True)
                continue
            blocked_until = 0
            vid = todo.pop(0)
            running[vid] = subprocess.Popen(["zsh", script, vid], stdout=subprocess.DEVNULL,
                                            stderr=subprocess.DEVNULL)
            continue
        time.sleep(5)
    print("driver finished", time.strftime("%H:%M"), flush=True)


if __name__ == "__main__":
    main()
