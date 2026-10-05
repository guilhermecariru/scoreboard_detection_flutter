"""Generates counter-reader data in parallel shards.

    python tool/train/gen_counters.py <out dir> <split> <boards> [workers] [boards per shard]

Writes <out dir>/<split>_<n>.npz shards (tool/train/synth_counters.py),
each from its own seed, using every CPU core by default.
"""
import os
import subprocess
import sys
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
SEED_BASE = {"train": 100000, "val": 200000, "test": 300000}


def shard(args):
    out, split, n, count = args
    path = os.path.join(out, "%s_%05d.npz" % (split, n))
    if os.path.exists(path):
        return path
    subprocess.run([sys.executable, os.path.join(HERE, "synth_counters.py"), path + ".tmp.npz",
                    str(count), split, str(SEED_BASE[split] + n)], check=True, stdout=subprocess.DEVNULL)
    os.replace(path + ".tmp.npz", path)
    return path


def main():
    out, split, boards = sys.argv[1], sys.argv[2], int(sys.argv[3])
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else os.cpu_count()
    per = int(sys.argv[5]) if len(sys.argv) > 5 else 2000
    os.makedirs(out, exist_ok=True)
    jobs = [(out, split, n, per) for n in range((boards + per - 1) // per)]
    with Pool(workers) as pool:
        for k, _ in enumerate(pool.imap_unordered(shard, jobs), 1):
            if k % 10 == 0 or k == len(jobs):
                print("%s: %d/%d shards" % (split, k, len(jobs)), flush=True)


if __name__ == "__main__":
    main()
