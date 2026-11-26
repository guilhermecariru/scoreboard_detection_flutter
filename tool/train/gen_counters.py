"""Generates counter-reader data in parallel shards.

    python tool/train/gen_counters.py <out dir> <split> <boards> [workers] [boards per shard]
        [--gen synth_v2.py] [--nice 10]

Writes <out dir>/<split>_<n>.npz shards (tool/train/synth_counters.py, or
the generator given with --gen), each from its own seed, using every CPU
core by default. Shards already there are kept, so a stopped run picks up
where it was. --nice lowers the workers' priority (other work on the
machine goes first); with --min-free-gb, no new shard is started while
the disk has less free space than that (the run ends without a manifest
and can be resumed later).

When all shards are done, <out dir>/<split>_manifest.json records the
generator, the seeds, and each shard's crop count, SHA-256 and the
SHA-256 of the generator's code when it was made (GENERATOR_FILES; shards
made before and after an edit differ there).
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SEED_BASE = {"train": 100000, "val": 200000, "test": 300000}
# synth_v2.py's seeds: apart from the first generator's.
SEED_BASE_V2 = {"train": 1100000, "val": 1200000, "test": 1300000}
GENERATOR_FILES = {"synth_v2.py": ["synth_v2.py", "synth_counters.py", "synth_boards.py"],
                   "synth_counters.py": ["synth_counters.py", "synth_boards.py"]}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def code_sha256(gen):
    h = hashlib.sha256()
    for name in GENERATOR_FILES.get(gen, [gen]):
        with open(os.path.join(HERE, name), "rb") as f:
            h.update(f.read())
    return h.hexdigest()


def shard(args):
    out, split, n, count, gen, seed, nice, min_free = args
    path = os.path.join(out, "%s_%05d.npz" % (split, n))
    code = None
    if not os.path.exists(path) and min_free and shutil.disk_usage(out).free < min_free * 1e9:
        return n, None
    if not os.path.exists(path):
        code = code_sha256(gen)
        cmd = [sys.executable, os.path.join(HERE, gen), path + ".tmp.npz", str(count), split, str(seed)]
        if nice:
            cmd = ["nice", "-n", str(nice)] + cmd
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        os.replace(path + ".tmp.npz", path)
        with open(path + ".code", "w") as f:
            f.write(code)
    return n, path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("split", choices=list(SEED_BASE))
    ap.add_argument("boards", type=int)
    ap.add_argument("workers", type=int, nargs="?", default=os.cpu_count())
    ap.add_argument("per", type=int, nargs="?", default=2000, help="boards per shard")
    ap.add_argument("--gen", default="synth_counters.py")
    ap.add_argument("--nice", type=int, default=0)
    ap.add_argument("--min-free-gb", type=float, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    base = (SEED_BASE_V2 if args.gen == "synth_v2.py" else SEED_BASE)[args.split]
    jobs = [(args.out, args.split, n, args.per, args.gen, base + n, args.nice, args.min_free_gb)
            for n in range((args.boards + args.per - 1) // args.per)]
    done = {}
    with Pool(args.workers) as pool:
        for k, (n, path) in enumerate(pool.imap_unordered(shard, jobs), 1):
            if path is None:
                continue
            done[n] = path
            if k % 10 == 0 or k == len(jobs):
                print("%s: %d/%d shards" % (args.split, k, len(jobs)), flush=True)
    if len(done) < len(jobs):
        print("%s: stopped with %d of %d shards: less than %g GB free" % (
            args.split, len(done), len(jobs), args.min_free_gb), flush=True)
        sys.exit(1)
    shards = []
    for n in sorted(done):
        code = open(done[n] + ".code").read().strip() if os.path.exists(done[n] + ".code") else None
        shards.append({"file": os.path.basename(done[n]), "seed": base + n, "boards": args.per,
                       "crops": int(len(np.load(done[n])["y"])), "sha256": sha256(done[n]),
                       "code_sha256": code})
    codes = sorted({s["code_sha256"] for s in shards if s["code_sha256"]})
    manifest = {"split": args.split, "generator": args.gen, "code_sha256": codes,
                "boards": args.boards, "boards_per_shard": args.per,
                "crops": sum(s["crops"] for s in shards), "shards": shards}
    with open(os.path.join(args.out, "%s_manifest.json" % args.split), "w") as f:
        json.dump(manifest, f, indent=1)
    print("%s: %d crops in %d shards" % (args.split, manifest["crops"], len(shards)), flush=True)


if __name__ == "__main__":
    main()
