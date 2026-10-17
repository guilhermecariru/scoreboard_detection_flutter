import os, sys, glob
import numpy as np, torch
ROOT = "/Users/gcs/Desktop/ScoreBoard detection module"
sys.path.insert(0, os.path.join(ROOT, "tool/train"))
import train_counters as tc
out = sys.argv[1]; ck = sys.argv[2]; tag = sys.argv[3]
dev = "mps"
m = tc.load_model(os.path.join(ROOT, ck), dev)
os.makedirs(out, exist_ok=True)
for path in sys.argv[4:]:
    d = np.load(path)
    p = tc.predict(m, d["x"], dev, batch=512)
    name = os.path.basename(path).replace(".npz", "")
    np.savez(os.path.join(out, "%s.%s.npz" % (name, tag)), probs=p, y=d["y"], **({"frame": d["frame"]} if "frame" in d.files else {}))
    y = d["y"]; r = y != 40
    print("%-12s %-28s readable acc %.4f" % (tag, name, (p.argmax(1)[r] == y[r]).mean()), flush=True)
