"""Writes a trained counter reader (tool/train/train_counters.py, arch vgg
or repvgg) for lib/src/vision/counter_net.dart.

    python tool/train/export_counter_net.py <model.pt> <out.bin> [check.npz]

RepVGG blocks and batch normalisation are folded into plain 3x3
convolutions. Format: int32 little-endian magic 0x434e5452, width, input
channels; then float16 little-endian: for each convolution its weights
[out][in][3][3] and biases, then the two dense layers' weights [out][in]
and biases. With [check.npz] (crops, as from synth_counters.py), also
writes <out.bin>.check.npz: the first 64 crops and PyTorch's
probabilities, for the Dart side's test.
"""
import os
import struct
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import train_counters as tc  # noqa: E402


def main():
    ck = torch.load(sys.argv[1], map_location="cpu")
    if ck.get("arch", "vgg") == "resnet":
        raise SystemExit("the teacher does not run on the phone")
    channels = 1 if ck.get("grey") else 3
    model = tc.build(ck["arch"], ck["width"], channels)
    model.load_state_dict(ck["state"])
    model.eval()
    parts = []
    for layer in model.features:
        if hasattr(layer, "fold"):
            w, b = layer.fold()
            parts += [w.numpy().ravel(), b.numpy().ravel()]
    for layer in (model.head[2], model.head[5]):
        parts += [layer.weight.detach().numpy().ravel(), layer.bias.detach().numpy().ravel()]
    flat = np.concatenate(parts).astype("<f2")
    with open(sys.argv[2], "wb") as f:
        f.write(struct.pack("<iii", 0x434E5452, ck["width"], channels))
        f.write(flat.tobytes())
    print("%d weights, %.1f MB" % (len(flat), os.path.getsize(sys.argv[2]) / 1e6))
    if len(sys.argv) > 3:
        tc.GREY = channels == 1
        x = np.load(sys.argv[3])["x"][:64]
        p = tc.predict(model, x, torch.device("cpu"))
        np.savez(sys.argv[2] + ".check.npz", x=x, p=p.astype(np.float32))


if __name__ == "__main__":
    main()
