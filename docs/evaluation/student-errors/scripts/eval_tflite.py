"""Runs the deployed counter reader (assets/counter_reader.tflite) on npz crop
sets and saves the probabilities next to labels and metadata.

    python eval_tflite.py <out dir> <npz> [<npz> ...]
"""
import os
import sys
import time

import numpy as np

ROOT = "/Users/gcs/Desktop/ScoreBoard detection module"
from ai_edge_litert.interpreter import Interpreter  # noqa: E402

H, W = 40, 80


def washed_out(x):
    """lib/src/vision/counter_crop.dart washedOut() on the Y plane."""
    c = x[:, 0, H // 4:3 * H // 4, 3 * W // 8:5 * W // 8].reshape(len(x), -1)
    dark = np.percentile(c, 10, axis=1, method="inverted_cdf")
    bright = np.percentile(c, 90, axis=1, method="inverted_cdf")
    return (dark >= 165) & (bright - dark <= 75)


def main():
    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=True)
    it = Interpreter(model_path=os.path.join(ROOT, "assets/counter_reader.tflite"), num_threads=6)
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    b = inp["shape"][0]
    for path in sys.argv[2:]:
        d = np.load(path)
        x = d["x"]
        t = time.time()
        probs = []
        for i in range(0, len(x), b):
            chunk = x[i:i + b].transpose(0, 2, 3, 1).astype(np.float32)
            n = len(chunk)
            if n < b:
                chunk = np.concatenate([chunk, np.zeros((b - n, H, W, 3), np.float32)])
            it.set_tensor(inp["index"], chunk)
            it.invoke()
            probs.append(it.get_tensor(out["index"])[:n].copy())
        probs = np.concatenate(probs)
        extra = {k: d[k] for k in d.files if k != "x"}
        name = os.path.basename(path).replace(".npz", "")
        np.savez(os.path.join(out_dir, name + ".probs.npz"), probs=probs, washed=washed_out(x), **extra)
        print("%-28s %6d crops  %.1fs" % (name, len(x), time.time() - t), flush=True)


if __name__ == "__main__":
    main()
