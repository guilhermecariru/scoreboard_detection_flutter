"""Turns a counter-reader checkpoint from train_counters.py into a LiteRT
(TensorFlow Lite) model for the phone, then checks it against PyTorch.

    .ml/tflite-venv/bin/python tool/train/export_tflite.py <model.pt> <out.tflite>
        [--precision fp16|fp32|int8] [--batch 4]
        [--calib '.ml/counters/train_*.npz'] [--check '.ml/counters/real/*.npz']
        [--golden test/fixtures/x.json]

Runs in its own venv (.ml/tflite-venv: Python 3.12, torch 2.13, litert-torch
0.9; litert-torch needs torch < 2.14, which .ml/venv is past):

    UV_CACHE_DIR=.ml/cache UV_PYTHON_INSTALL_DIR=.ml/python \\
      .ml/bin/uv venv .ml/tflite-venv --python 3.12
    UV_CACHE_DIR=.ml/cache .ml/bin/uv pip install \\
      --python .ml/tflite-venv/bin/python litert-torch

Converter: Google's litert-torch (formerly ai-edge-torch) straight from
PyTorch; weights are then cast to float16 (or quantized to int8) with
ai-edge-quantizer. The RepVGG blocks (and the plain blocks' batch norms) are
folded into single 3x3 convolutions with a bias before conversion. The
RepViT student's depthwise branches and batch norms are folded by
train_counters.fuse_for_phone. The ResNet teacher converts too, with its
pooling rewritten; see Pooled. The current bundled RepViT-32 export is
documented in docs/current-student-model.md.
Checkpoints from before train_counters.py saved "arch" (plain VGG, e.g.
.ml/counters/c_w16_starter.pt) load too. A --grey model still takes all
three channels and reads only Y.

The .tflite contract (what lib/src/vision/counter_model.dart feeds it):

  input 0   float32 [B, 40, 80, 3]   NHWC: crop row, column, then channel
                                     Y, U, V; raw byte values 0..255 (the
                                     normalisation of to_input() is inside)
  output 0  float32 [B, 41]          probabilities (softmax inside): the
                                     numbers 0-39, and 40 = cannot be read

B is fixed when exporting (--batch, default 4: all counters of a board in
one call); unused rows can be filled with anything. With --precision int8
the input and output stay float32 (quantize / dequantize inside).

Checks: the folded network against the checkpoint, then the .tflite against
PyTorch on random crops and on --check crops (largest probability
difference, same answers, accuracy), and the time per call on this Mac's
CPU. --golden writes a few crops with the .tflite's outputs for
test/counter_model_test.dart.
"""
import argparse
import base64
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_counters as tc  # noqa: E402

H, W = 40, 80


# ---------------------------------------------------------------- loading

def legacy_state(state):
    """Checkpoints from before the arch key (a plain VGG whose stages were
    Sequential(conv, bn, relu, conv, bn, relu[, pool])) -> the keys of
    CounterNet(rep=False), whose blocks are numbered with the pools in
    between (stage s -> blocks 3s and 3s + 1)."""
    out = {}
    for k, v in state.items():
        part = k.split(".")
        if part[0] == "features":
            stage, layer = int(part[1]), int(part[2])
            block = 3 * stage + (0 if layer < 3 else 1)
            sub = "0" if layer % 3 == 0 else "1"  # conv or its batch norm
            out[".".join(["features", str(block), "0", sub] + part[3:])] = v
        else:
            out[k] = v
    return out


def load_checkpoint(path):
    ck = torch.load(path, map_location="cpu")
    arch, grey = ck.get("arch", "vgg"), bool(ck.get("grey"))
    model = tc.build(arch, ck["width"], 1 if grey else 3)
    state = ck["state"]
    if "arch" not in ck and "features.0.0.weight" in state and state["features.0.0.weight"].dim() == 4:
        state = legacy_state(state)
    model.load_state_dict(state)
    return model.eval(), arch, ck["width"], grey


# ---------------------------------------------------------------- folding

class Folded(nn.Module):
    """CounterNet with every block folded into one 3x3 convolution + ReLU,
    and the classifier's first layer reordered to read the features
    row, column, channel (LiteRT's layout) so no transpose is needed."""

    def __init__(self, net):
        super().__init__()
        layers = []
        for m in net.features:
            if isinstance(m, (tc.RepBlock, tc.PlainBlock)):
                w, b = m.fold()
                conv = nn.Conv2d(w.shape[1], w.shape[0], 3, padding=1)
                conv.weight.data.copy_(w)
                conv.bias.data.copy_(b)
                layers += [conv, nn.ReLU()]
            elif isinstance(m, nn.MaxPool2d):
                layers.append(nn.MaxPool2d(2))
            else:
                raise TypeError("unexpected layer %r" % m)
        self.features = nn.Sequential(*layers)
        # head: Flatten, Dropout, Linear, ReLU, Dropout, Linear (dropouts
        # do nothing at inference).
        first, last = net.head[2], net.head[5]
        c = layers[-2].out_channels
        hw = first.in_features // c
        fc = nn.Linear(first.in_features, first.out_features)
        # PyTorch flattens (channel, position); here it is (position, channel).
        fc.weight.data.copy_(first.weight.detach().view(-1, c, hw).transpose(1, 2).reshape(fc.weight.shape))
        fc.bias.data.copy_(first.bias.detach())
        self.head = nn.Sequential(fc, nn.ReLU(), last)

    def forward(self, x):
        x = self.features(x)
        return self.head(x.permute(0, 2, 3, 1).reshape(x.shape[0], -1))


class Pooled(nn.Module):
    """The ResNet (Teacher) with its average pool written as a mean over
    rows and columns in LiteRT's layout: AdaptiveAvgPool2d converts to
    GATHER_ND and SUM, which GPU delegates do not take, and a transpose."""

    def __init__(self, net):
        super().__init__()
        self.features = net.features
        self.fc = net.head[3]  # AdaptiveAvgPool2d, Flatten, Dropout, Linear

    def forward(self, x):
        return self.fc(self.features(x).permute(0, 2, 3, 1).mean((1, 2)))


class Deployed(nn.Module):
    """What the .tflite computes: raw NHWC crops -> probabilities."""

    def __init__(self, net, grey=False):
        super().__init__()
        self.net, self.grey = net, grey
        # to_input(): Y / 255, (U - 128) / 128, (V - 128) / 128.
        self.register_buffer("scale", torch.tensor([1 / 255, 1 / 128, 1 / 128]))
        self.register_buffer("shift", torch.tensor([0.0, -1.0, -1.0]))

    def forward(self, x):  # x: [B, H, W, 3] float, 0..255
        x = x * self.scale + self.shift
        x = x.permute(0, 3, 1, 2)  # -> NCHW for PyTorch's convolutions
        if self.grey:
            x = x[:, :1]
        return F.softmax(self.net(x), dim=1)


def reference(model, x_nchw_u8, grey):
    """The checkpoint's probabilities, exactly as train_counters.predict."""
    tc.GREY = grey
    with torch.no_grad():
        return F.softmax(model(tc.to_input(torch.from_numpy(x_nchw_u8))), dim=1).numpy()


def to_nhwc(x_nchw_u8):
    return np.ascontiguousarray(x_nchw_u8.transpose(0, 2, 3, 1)).astype(np.float32)


# ---------------------------------------------------------------- conversion

def convert_fp32(deployed, batch):
    import litert_torch
    sample = (torch.rand(batch, H, W, 3) * 255,)
    return litert_torch.convert(deployed.eval(), sample).model_content()


def quantize(flat, precision, calib_x=None):
    """fp32 flatbuffer -> fp16 weights, or int8 weights and activations."""
    from ai_edge_quantizer import quantizer
    if precision == "fp16":
        recipe = [{
            "regex": ".*", "operation": "*", "algorithm_key": "float_casting",
            "op_config": {
                "weight_tensor_config": {"num_bits": 16, "dtype": "FLOAT"},
                "compute_precision": "FLOAT", "explicit_dequantize": True,
            },
        }]
    else:  # int8: per-channel symmetric weights, per-tensor activations
        recipe = [{
            "regex": ".*", "operation": "*", "algorithm_key": "min_max_uniform_quantize",
            "op_config": {
                "activation_tensor_config": {"num_bits": 8, "symmetric": False,
                                             "granularity": "TENSORWISE", "dtype": "INT"},
                "weight_tensor_config": {"num_bits": 8, "symmetric": True,
                                         "granularity": "CHANNELWISE", "dtype": "INT"},
                "compute_precision": "INTEGER", "explicit_dequantize": False,
            },
        }] + [
            # The normalisation in front and the softmax at the end stay
            # float (a QUANTIZE after the normalisation, a DEQUANTIZE before
            # the softmax); float_io() then gives the model float32 ends.
            {"regex": ".*", "operation": op, "algorithm_key": "no_quantize"}
            for op in ("MUL", "ADD", "SOFTMAX")
        ]
    qt = quantizer.Quantizer(bytearray(flat))
    qt.load_quantization_recipe(recipe)
    ranges = None
    if qt.need_calibration:  # the range of every activation, on real crops
        from ai_edge_litert.interpreter import Interpreter
        it = Interpreter(model_content=bytes(flat))
        sig = it.get_signature_list()
        key = next(iter(sig))
        name = sig[key]["inputs"][0]
        batch = it.get_input_details()[0]["shape"][0]
        data = [{name: to_nhwc(calib_x[i:i + batch])}
                for i in range(0, len(calib_x) - batch + 1, batch)]
        ranges = qt.calibrate({key: data})
    result = qt.quantize(ranges)
    return rewrite(bytes(result.quantized_model), float_io=precision == "int8")


def rewrite(flat, float_io=False):
    """ai-edge-quantizer stores weights after the flatbuffer, referenced by
    offset; the LiteRT 2.20 runtime that flutter_litert bundles cannot read
    those ("Input tensor N lacks data"). Rewrites them inside it.

    With float_io, also drops the DEQUANTIZE that follows an int8 graph
    input and the QUANTIZE that precedes an int8 graph output (the
    quantizer always makes the ends int8), so the model takes and gives
    float32 like the others."""
    from ai_edge_litert.tools import flatbuffer_utils
    from ai_edge_quantizer.utils import tfl_flatbuffer_utils
    model = tfl_flatbuffer_utils.read_model(bytearray(flat))  # resolves offsets
    for b in model.buffers:
        b.offset, b.size = 0, 0
    if float_io:
        codes = [max(c.builtinCode, c.deprecatedBuiltinCode) for c in model.operatorCodes]
        sg = model.subgraphs[0]
        swap = {}  # old graph end -> new
        for op in list(sg.operators):
            code = codes[op.opcodeIndex]
            src, dst = int(op.inputs[0]), int(op.outputs[0])
            if code == 6 and src in list(sg.inputs):  # DEQUANTIZE
                swap[src] = dst
                sg.operators.remove(op)
            elif code == 114 and dst in list(sg.outputs):  # QUANTIZE
                swap[dst] = src
                sg.operators.remove(op)
        sg.inputs = [swap.get(int(t), int(t)) for t in sg.inputs]
        sg.outputs = [swap.get(int(t), int(t)) for t in sg.outputs]
        for sig in model.signatureDefs or []:
            for item in list(sig.inputs) + list(sig.outputs):
                item.tensorIndex = swap.get(item.tensorIndex, item.tensorIndex)
    out = bytes(flatbuffer_utils.convert_object_to_bytearray(model))
    from ai_edge_litert import schema_py_generated as schema
    m = schema.Model.GetRootAsModel(out, 0)
    assert all(m.Buffers(i).Offset() == 0 for i in range(m.BuffersLength()))
    return out


# ---------------------------------------------------------------- checks

def interpreter(flat, threads=1):
    from ai_edge_litert.interpreter import Interpreter
    it = Interpreter(model_content=flat, num_threads=threads)
    it.allocate_tensors()
    return it


def run_tflite(it, x_nchw_u8):
    """Feeds crops through the interpreter batch by batch (last one padded)."""
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    b = inp["shape"][0]
    probs = []
    for i in range(0, len(x_nchw_u8), b):
        chunk = to_nhwc(x_nchw_u8[i:i + b])
        n = len(chunk)
        if n < b:
            chunk = np.concatenate([chunk, np.zeros((b - n, H, W, 3), np.float32)])
        it.set_tensor(inp["index"], chunk)
        it.invoke()
        probs.append(it.get_tensor(out["index"])[:n].copy())
    return np.concatenate(probs)


def compare(name, ref, got, y=None):
    diff = np.abs(ref - got)
    same = (ref.argmax(1) == got.argmax(1)).mean()
    line = "  %-28s %6d crops: max |dp| %.2e  mean %.2e  same answer %.4f" % (
        name, len(ref), diff.max(), diff.mean(), same)
    if y is not None:
        readable = y != tc.UNREADABLE
        acc = lambda p: (p.argmax(1)[readable] == y[readable]).mean()  # noqa: E731
        line += "  | readable accuracy torch %.4f tflite %.4f" % (acc(ref), acc(got))
    print(line, flush=True)
    return diff.max()


def ops(flat):
    it = interpreter(flat)
    names = [o["op_name"] for o in it._get_ops_details()]
    return {n: names.count(n) for n in dict.fromkeys(names)}


def latency(flat, threads, runs=300):
    it = interpreter(flat, threads)
    inp = it.get_input_details()[0]
    x = (np.random.default_rng(1).random(inp["shape"]) * 255).astype(np.float32)
    it.set_tensor(inp["index"], x)
    for _ in range(20):
        it.invoke()
    t = []
    for _ in range(runs):
        t0 = time.perf_counter()
        it.invoke()
        t.append(time.perf_counter() - t0)
    return 1000 * float(np.median(t))


def load_crops(pattern, limit, seed=0):
    xs, ys = [], []
    for p in tc.files(pattern):
        d = np.load(p)
        xs.append(d["x"])
        ys.append(d["y"])
    x, y = np.concatenate(xs), np.concatenate(ys)
    if limit and len(x) > limit:
        idx = np.sort(np.random.default_rng(seed).choice(len(x), limit, replace=False))
        x, y = x[idx], y[idx]
    return x, y


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", help="checkpoint from train_counters.py")
    ap.add_argument("out", help=".tflite to write")
    ap.add_argument("--precision", default="fp16", choices=["fp16", "fp32", "int8"])
    ap.add_argument("--batch", type=int, default=4, help="crops per call (fixed)")
    ap.add_argument("--calib", default=".ml/counters/train_*.npz",
                    help="int8: representative crops (npz shards with x)")
    ap.add_argument("--calib-count", type=int, default=2000)
    ap.add_argument("--check", default="", help="npz shards to compare on (x, y)")
    ap.add_argument("--check-count", type=int, default=4000)
    ap.add_argument("--golden", default="", help="write crops + expected outputs (JSON)")
    ap.add_argument("--golden-from", default=".ml/counters/val.npz")
    args = ap.parse_args()
    torch.manual_seed(0)

    model, arch, width, grey = load_checkpoint(args.model)
    print("%s: %s width %d%s, %d parameters" % (
        args.model, arch, width, " (grey)" if grey else "",
        sum(p.numel() for p in model.parameters())), flush=True)
    rng = np.random.default_rng(0)
    rand_x = rng.integers(0, 256, (64, 3, H, W), dtype=np.uint8)

    # 1. Fold, and check the folded network computes the same thing.
    net = (Folded(model) if arch in ("vgg", "repvgg")
           else tc.fuse_for_phone(model) if arch == "repvit"
           else Pooled(model)).eval()
    deployed = Deployed(net, grey).eval()
    with torch.no_grad():
        folded = deployed(torch.from_numpy(to_nhwc(rand_x))).numpy()
    err = compare("folded vs checkpoint", reference(model, rand_x, grey), folded)
    assert err < 1e-4, "folding changed the network"

    # 2. Convert.
    t0 = time.time()
    flat = convert_fp32(deployed, args.batch)
    if args.precision != "fp32":
        calib = load_crops(args.calib, args.calib_count)[0] if args.precision == "int8" else None
        flat = quantize(flat, args.precision, calib)
    with open(args.out, "wb") as f:
        f.write(flat)
    it = interpreter(flat)
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    print("\nwrote %s (%s, %.0f KB, %.0fs)" % (args.out, args.precision, len(flat) / 1024, time.time() - t0))
    print("  input  %-10s %s %s" % (inp["name"], np.dtype(inp["dtype"]).name, list(inp["shape"])))
    print("  output %-10s %s %s" % (out["name"], np.dtype(out["dtype"]).name, list(out["shape"])))
    print("  ops: %s" % ", ".join("%s x%d" % kv for kv in ops(flat).items()), flush=True)

    # 3. The .tflite against PyTorch.
    print("\n.tflite vs PyTorch (probabilities):")
    # float16 weights keep about three significant digits; int8 moves
    # probabilities a lot on some crops, so judge it by its answers.
    tol = {"fp32": 1e-4, "fp16": 1e-2, "int8": None}[args.precision]
    worst = compare("random bytes", reference(model, rand_x, grey), run_tflite(it, rand_x))
    for p in tc.files(args.check):
        x, y = load_crops(p, args.check_count)
        worst = max(worst, compare(os.path.basename(p), reference(model, x, grey), run_tflite(it, x), y))
    print("  largest difference %.2e (%s)" % (
        worst, "int8: compare the answers" if tol is None else
        "ok" if worst < tol else "LARGER THAN %.0e" % tol))

    # 4. Speed on this Mac's CPU (LiteRT's default CPU path, XNNPACK).
    print("\nMac CPU, one call of %d crops (median):" % args.batch)
    for threads in (1, 2, 4):
        print("  %d thread%s %.3f ms" % (threads, "" if threads == 1 else "s", latency(flat, threads)), flush=True)

    # 5. Expected outputs for the Dart test.
    if args.golden:
        gx, gy = load_crops(args.golden_from, 2 * args.batch - 1, seed=1)
        gx = np.concatenate([gx, rand_x[:1]])  # and one crop of noise
        probs = run_tflite(it, gx)
        with open(args.golden, "w") as f:
            json.dump({
                "model": os.path.basename(args.out),
                "note": "crops: base64 of 3*40*80 bytes, Y, U, V planes (row-major); "
                        "probabilities: the .tflite's output, run by ai-edge-litert",
                "crops": [base64.b64encode(c.tobytes()).decode() for c in gx],
                "labels": [int(v) for v in gy] + [-1],
                "probabilities": [[round(float(v), 7) for v in row] for row in probs],
                "torch_probabilities": [[round(float(v), 7) for v in row]
                                        for row in reference(model, gx, grey)],
            }, f)
        print("\nwrote %s (%d crops)" % (args.golden, len(gx)))


if __name__ == "__main__":
    main()
