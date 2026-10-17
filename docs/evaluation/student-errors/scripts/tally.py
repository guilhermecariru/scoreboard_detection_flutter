"""Merges the Haiku screening TSVs with the episode list: causes per dataset,
by episode and weighted by the number of wrong crops in each episode."""
import collections
import csv
import glob
import os

S = os.path.dirname(os.path.abspath(__file__))
eps = {}
for r in csv.DictReader(open(os.path.join(S, "panels/episodes.tsv")), delimiter="\t"):
    eps[(r["dataset"], os.path.basename(r["image"]))] = r
rows = []
for f in sorted(glob.glob(os.path.join(S, "screen/batch[0-9].tsv"))):
    for r in csv.DictReader(open(f), delimiter="\t"):
        img = os.path.basename((r.get("image") or "").strip())
        ds = (r.get("dataset") or "").strip()
        e = eps.get((ds, img))
        if e is None:
            print("unmatched", f, ds, img)
            continue
        r["errors"] = int(e["errors"])
        r["max_wrong_conf"] = float(e["max_wrong_conf"] or 0)
        r["track_quality"] = float(e["track_quality"])
        r["confusions"] = e["confusions"]
        rows.append(r)
print("screened episodes:", len(rows), "of", len(eps))
by = collections.defaultdict(list)
for r in rows:
    by[r["dataset"]].append(r)
for ds, rs in sorted(by.items()):
    n_ep, n_err = len(rs), sum(r["errors"] for r in rs)
    c_ep = collections.Counter(r["cause"].strip() for r in rs)
    c_err = collections.Counter()
    c_conf = collections.Counter()
    for r in rs:
        c_err[r["cause"].strip()] += r["errors"]
        if r["max_wrong_conf"] >= 0.9:
            c_conf[r["cause"].strip()] += 1
    print("\n%s: %d episodes, %d wrong crops" % (ds, n_ep, n_err))
    for cause, k in c_err.most_common():
        print("  %-15s episodes %3d  wrong crops %4d (%4.1f%%)  episodes with a >=0.9 wrong number %d" % (
            cause, c_ep[cause], k, 100 * k / n_err, c_conf[cause]))
    lab = collections.Counter(r["label_ok"].strip() for r in rs)
    vis = collections.Counter(r["board_visible"].strip() for r in rs)
    mod = collections.Counter(r["model_ok"].strip() for r in rs)
    print("  label_ok", dict(lab), "| board_visible", dict(vis), "| model_ok", dict(mod))
