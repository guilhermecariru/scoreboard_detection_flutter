"""Trains the counter reader: reads a whole counter (a number on its card)
from a crop around where the board's layout puts it.

    python tool/train/train_counters.py <out.pt> --train 'shards/train_*.npz'
        --val val.npz [--test 'real/*.npz'] [--arch repvgg] [--width 16]
        [--teacher teacher.pt] [--epochs 10]

Input: 3 x 40 x 80 crops (Y, U, V; tool/train/synth_counters.py and
lib/src/vision/counter_crop.dart). Output: 41 classes, the numbers 0-39
and 40 = cannot be read (hidden, burnt out, too blurred).

Architectures:
- vgg: plain 3x3 convolutions and a dense classifier;
- repvgg: the same at inference, but each convolution trained with extra
  1x1 and identity branches that fold into it afterwards (RepVGG): better
  accuracy for the same phone cost;
- repvit: depthwise spatial mixers and residual 1x1 channel mixers, with
  squeeze-excitation; width 32 is the current bundled student;
- resnet / resnet34: larger residual networks used as teachers.

The current student's artifacts, results and reproduction limits are
documented in docs/current-student-model.md.

With --teacher, the student also learns to match the teacher's
probabilities (knowledge distillation).

Runs on CUDA (mixed precision) when there is a GPU, else Apple's MPS, else
the CPU. Synthetic validation data (fonts never seen in training) picks the
best epoch; test data (real boards) is only scored, never used to choose.

With --stream N the training shards are read N at a time (in a new random
order each epoch, the next group read while one trains) instead of all
at once: tool/train/synth_v2.py's ten-times-larger set does not fit in
memory (about 9.6 kB per crop).
"""
import argparse
import math
import glob
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CLASSES = 41
UNREADABLE = 40
COLOUR_DROPOUT = 0.2  # share of training crops shown without colour
GREY = False  # --grey: a brightness-only reader (a second opinion)
# --relabel: other legibility limits (hidden, contrast, shape, smallest
# digit in camera pixels) for shards that record their crops'
# measurements (tool/train/synth_v2.py).
RELABEL = None


def files(pattern):
    out = []
    for p in filter(None, pattern.split(",")):
        out += sorted(glob.glob(p)) or [p]
    return out


def labels(d):
    """A shard's labels, redrawn with the --relabel limits if it records
    its crops' measurements (synth_v2.relabel): crops unreadable for
    another reason (mid-flip, a decoy, ...) stay unreadable."""
    if RELABEL is None or "shape" not in d.files:
        return d["y"]
    hidden, contrast, shape, min_px = (tuple(RELABEL) + (7.0,))[:4]
    ok = (d["hidden"].astype(np.float32) <= hidden) & (d["contrast"].astype(np.float32) >= contrast) & \
        (d["shape"].astype(np.float32) >= shape) & (d["counter_px"] >= min_px) & \
        np.isin(d["why"], [0, 1, 2, 3, 9]) & (d["value"] >= 0)
    return np.where(ok, d["value"].astype(np.int64), UNREADABLE)


def load(pattern):
    xs, ys = [], []
    for p in files(pattern):
        d = np.load(p)
        xs.append(d["x"])
        ys.append(labels(d))
    return np.concatenate(xs), np.concatenate(ys)


def stream_groups(pattern, group, real, real_share, seed):
    """Training crops `group` shards at a time (for sets too big to hold):
    the shards in a random order, each group's crops as uint8 tensors with
    real crops mixed in at `real_share` of all crops. The next group is
    read on a thread while this one trains. Shards still being written
    (.tmp.npz) are skipped, so new ones join at the next epoch."""
    from concurrent.futures import ThreadPoolExecutor
    paths = [p for p in files(pattern) if not p.endswith(".tmp.npz")]
    np.random.default_rng(seed).shuffle(paths)
    chunks = [paths[i:i + group] for i in range(0, len(paths), group)]

    def read(k):
        x, y = load(",".join(chunks[k]))
        if real is not None and real_share > 0:
            n = int(round(len(y) * real_share / (1 - real_share)))
            idx = np.random.default_rng(seed * 100003 + k).integers(0, len(real[1]), n)
            x, y = np.concatenate([x, real[0][idx]]), np.concatenate([y, real[1][idx]])
        return torch.from_numpy(x), torch.from_numpy(y)

    with ThreadPoolExecutor(1) as pool:
        ahead = pool.submit(read, 0) if chunks else None
        for k in range(len(chunks)):
            xy = ahead.result()
            if k + 1 < len(chunks):
                ahead = pool.submit(read, k + 1)
            yield xy


def to_input(x):
    """uint8 Y, U, V -> brightness 0-1, colour centred on 0 (or none)."""
    x = x.float()
    if GREY:
        return (x[:, 0] / 255)[:, None]
    return torch.stack([x[:, 0] / 255, (x[:, 1] - 128) / 128, (x[:, 2] - 128) / 128], dim=1)


def augment(x):
    """A little more of what cameras do, on top of the generator's."""
    b, dev = x.shape[0], x.device
    gain = torch.empty(b, 1, 1, device=dev).uniform_(0.8, 1.2)
    offset = torch.empty(b, 1, 1, device=dev).uniform_(-0.08, 0.08)
    y = (x[:, 0] * gain + offset).clamp(0, 1)
    if GREY:
        return y[:, None]
    sat = torch.empty(b, 1, 1, device=dev).uniform_(0.6, 1.3)  # colour strength
    # Now and then no colour at all, so colour is never relied on alone.
    sat = sat * (torch.rand(b, 1, 1, device=dev) > COLOUR_DROPOUT)
    return torch.stack([y, x[:, 1] * sat, x[:, 2] * sat], dim=1)


class ConvBN(nn.Sequential):
    def __init__(self, cin, cout, k):
        super().__init__(nn.Conv2d(cin, cout, k, padding=k // 2, bias=False), nn.BatchNorm2d(cout))


class RepBlock(nn.Module):
    """3x3 convolution trained with parallel 1x1 and identity branches;
    fold() turns it into one 3x3 convolution with a bias (RepVGG)."""

    def __init__(self, cin, cout):
        super().__init__()
        self.c3, self.c1 = ConvBN(cin, cout, 3), ConvBN(cin, cout, 1)
        self.id = nn.BatchNorm2d(cout) if cin == cout else None

    def forward(self, x):
        y = self.c3(x) + self.c1(x)
        if self.id is not None:
            y = y + self.id(x)
        return F.relu(y)

    @staticmethod
    def _fuse(kernel, bn):
        std = torch.sqrt(bn.running_var + bn.eps)
        return kernel * (bn.weight / std)[:, None, None, None], bn.bias - bn.running_mean * bn.weight / std

    def fold(self):
        """(weight [out][in][3][3], bias [out]) of the equivalent convolution."""
        w3, b3 = self._fuse(self.c3[0].weight, self.c3[1])
        w1, b1 = self._fuse(F.pad(self.c1[0].weight, [1, 1, 1, 1]), self.c1[1])
        w, b = w3 + w1, b3 + b1
        if self.id is not None:
            eye = torch.zeros_like(w3)
            for i in range(eye.shape[0]):
                eye[i, i, 1, 1] = 1
            wi, bi = self._fuse(eye, self.id)
            w, b = w + wi, b + bi
        return w.detach(), b.detach()


class PlainBlock(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(ConvBN(cin, cout, 3), nn.ReLU())

    def fold(self):
        return RepBlock._fuse(self[0][0].weight, self[0][1])


class CounterNet(nn.Module):
    """What the phone runs: four stages of two 3x3 convolutions (40x80 ->
    20x40 -> 10x20 -> 5x10, the last without pooling) and a dense
    classifier. `rep` trains each convolution as a RepBlock."""

    def __init__(self, width=16, channels=3, rep=True):
        super().__init__()
        w = [width, 2 * width, 4 * width, 8 * width]
        block = RepBlock if rep else PlainBlock
        stages = []
        cin = channels
        for i, c in enumerate(w):
            stages += [block(cin, c), block(c, c)]
            if i < 3:
                stages.append(nn.MaxPool2d(2))
            cin = c
        self.features = nn.Sequential(*stages)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(w[3] * 50, 256),
                                  nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, CLASSES))

    def forward(self, x):
        return self.head(self.features(x))


class RepDW(nn.Module):
    """Depthwise 3x3 convolution trained with a parallel depthwise 1x1 and
    identity branch, folded into one depthwise 3x3 for the phone (RepViT's
    token mixer)."""

    def __init__(self, c):
        super().__init__()
        self.c3 = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1, groups=c, bias=False), nn.BatchNorm2d(c))
        self.c1 = nn.Sequential(nn.Conv2d(c, c, 1, 1, 0, groups=c, bias=False), nn.BatchNorm2d(c))
        self.id = nn.BatchNorm2d(c)

    def forward(self, x):
        return self.c3(x) + self.c1(x) + self.id(x)


class SqueezeExcite(nn.Module):
    """Squeeze-excitation: each channel scaled by a gate computed from the
    whole map's average."""

    def __init__(self, c):
        super().__init__()
        r = max(8, c // 4)
        self.fc = nn.Sequential(nn.Conv2d(c, r, 1), nn.ReLU(), nn.Conv2d(r, c, 1), nn.Hardsigmoid())

    def forward(self, x):
        # A full-size average pool (AVERAGE_POOL_2D on the phone): mean()
        # becomes SUM there, which GPU delegates do not run.
        return x * self.fc(F.avg_pool2d(x, (x.shape[2], x.shape[3])))


class RepViTBlock(nn.Module):
    """RepViT block (Wang et al. 2024): a re-parameterisable depthwise
    token mixer, squeeze-excitation on every other block, then a residual
    feed-forward channel mixer (1x1 expand 2x, Hardswish, 1x1)."""

    def __init__(self, c, se):
        super().__init__()
        self.mixer = RepDW(c)
        self.se = SqueezeExcite(c) if se else nn.Identity()
        self.ffn = nn.Sequential(nn.Conv2d(c, 2 * c, 1, bias=False), nn.BatchNorm2d(2 * c), nn.Hardswish(),
                                 nn.Conv2d(2 * c, c, 1, bias=False), nn.BatchNorm2d(c))

    def forward(self, x):
        x = self.se(self.mixer(x))
        return x + self.ffn(x)


class RepViTNet(nn.Module):
    """A RepViT-style counter reader for 40x80 crops: a stem, then four
    stages at 40x80, 20x40, 10x20 and 5x10 (2, 2, 4, 2 blocks), each step
    down a stride-2 depthwise convolution and a 1x1 widening, and a dense
    head over the 5x10 map (where in the crop a digit is matters for
    two-digit numbers)."""

    def __init__(self, width=24, channels=3):
        super().__init__()
        w = [width, 2 * width, 4 * width, 8 * width]
        depth = [2, 2, 4, 2]
        layers = [nn.Conv2d(channels, w[0], 3, 1, 1, bias=False), nn.BatchNorm2d(w[0]), nn.Hardswish()]
        for i, (c, d) in enumerate(zip(w, depth)):
            if i > 0:
                layers += [nn.Conv2d(w[i - 1], w[i - 1], 3, 2, 1, groups=w[i - 1], bias=False),
                           nn.BatchNorm2d(w[i - 1]),
                           nn.Conv2d(w[i - 1], c, 1, bias=False), nn.BatchNorm2d(c), nn.Hardswish()]
            layers += [RepViTBlock(c, se=(j % 2 == 0)) for j in range(d)]
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Conv2d(w[3], 128, 1, bias=False), nn.BatchNorm2d(128), nn.Hardswish(),
                                  nn.Flatten(), nn.Dropout(0.3), nn.Linear(128 * 50, 256),
                                  nn.Hardswish(), nn.Dropout(0.3), nn.Linear(256, CLASSES))

    def forward(self, x):
        return self.head(self.features(x))


def _fuse_conv_bn(conv, bn):
    std = torch.sqrt(bn.running_var + bn.eps)
    fused = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride,
                      conv.padding, groups=conv.groups, bias=True)
    fused.weight.data = conv.weight * (bn.weight / std)[:, None, None, None]
    bias = conv.bias if conv.bias is not None else torch.zeros_like(bn.bias)
    fused.bias.data = bn.bias + (bias - bn.running_mean) * bn.weight / std
    return fused


def _fold_repdw(m):
    """RepDW's three branches as one depthwise 3x3 convolution."""
    c = m.c3[0].in_channels
    w3, b3 = RepBlock._fuse(m.c3[0].weight, m.c3[1])
    w1, b1 = RepBlock._fuse(F.pad(m.c1[0].weight, [1, 1, 1, 1]), m.c1[1])
    eye = torch.zeros_like(m.c3[0].weight)
    eye[:, 0, 1, 1] = 1
    wi, bi = RepBlock._fuse(eye, m.id)
    conv = nn.Conv2d(c, c, 3, 1, 1, groups=c, bias=True)
    conv.weight.data, conv.bias.data = (w3 + w1 + wi).detach(), (b3 + b1 + bi).detach()
    return conv


def fuse_for_phone(model):
    """A copy of a RepViTNet with every branch and batch norm folded into
    its convolution (same outputs, fewer and simpler layers)."""
    import copy
    model = copy.deepcopy(model).eval()

    def walk(module):
        for name, child in list(module.named_children()):
            if isinstance(child, RepDW):
                setattr(module, name, _fold_repdw(child))
            elif isinstance(child, nn.Sequential):
                items = list(child)
                out, i = [], 0
                while i < len(items):
                    if (isinstance(items[i], nn.Conv2d) and i + 1 < len(items)
                            and isinstance(items[i + 1], nn.BatchNorm2d)):
                        out.append(_fuse_conv_bn(items[i], items[i + 1]))
                        i += 2
                    else:
                        walk(items[i])
                        out.append(items[i])
                        i += 1
                setattr(module, name, nn.Sequential(*out))
            else:
                walk(child)

    walk(model)
    return model


class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.a = nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(),
                               nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout))
        self.skip = nn.Identity() if stride == 1 and cin == cout else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        return F.relu(self.a(x) + self.skip(x))


class Teacher(nn.Module):
    """A ResNet for 40x80 crops (ResNet-18 layout, or ResNet-34's with
    depth (3, 4, 6, 3)): too slow for a phone, used to teach the phone's
    network."""

    def __init__(self, width=64, channels=3, depth=(2, 2, 2, 2)):
        super().__init__()
        w = [width, 2 * width, 4 * width, 8 * width]
        layers = [nn.Conv2d(channels, w[0], 3, 1, 1, bias=False), nn.BatchNorm2d(w[0]), nn.ReLU()]
        cin = w[0]
        for i, (c, d) in enumerate(zip(w, depth)):
            stride = 1 if i == 0 else 2
            layers += [BasicBlock(cin, c, stride)] + [BasicBlock(c, c, 1) for _ in range(d - 1)]
            cin = c
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(cin, CLASSES))

    def forward(self, x):
        return self.head(self.features(x))


def batches(xt, yt, perm, size, dev):
    """(x, y) batches in the order of perm, on dev. When the data is not on
    dev, the next batch is gathered (and pinned) on a CPU thread while the
    GPU works on this one."""
    starts = range(0, len(perm) - size + 1, size)
    if xt.device.type == dev.type or dev.type != "cuda":
        for i in starts:
            idx = perm[i:i + size]
            yield xt[idx].to(dev), yt[idx].to(dev)
        return
    from concurrent.futures import ThreadPoolExecutor

    def gather(i):
        idx = perm[i:i + size]
        return xt[idx].pin_memory(), yt[idx].pin_memory()

    with ThreadPoolExecutor(2) as pool:
        ahead = [pool.submit(gather, i) for i in list(starts)[:3]]
        for k, _ in enumerate(starts):
            xb, yb = ahead.pop(0).result()
            nxt = k + 3
            if nxt < len(starts):
                ahead.append(pool.submit(gather, starts[nxt]))
            yield xb.to(dev, non_blocking=True), yb.to(dev, non_blocking=True)


def build(arch, width, channels):
    if arch == "resnet":
        return Teacher(width, channels)
    if arch == "resnet34":
        return Teacher(width, channels, depth=(3, 4, 6, 3))
    if arch == "repvit":
        return RepViTNet(width, channels)
    return CounterNet(width, channels, rep=arch == "repvgg")


def macs(width):
    """Multiply-adds of the phone network (vgg/repvgg after folding)."""
    w = [width, 2 * width, 4 * width, 8 * width]
    sizes = [40 * 80, 20 * 40, 10 * 20, 5 * 10]
    cins = [3] + w[:3]
    conv = sum(9 * (cin * c + c * c) * s for cin, c, s in zip(cins, w, sizes))
    return conv + w[3] * 50 * 256 + 256 * CLASSES


def load_model(path, dev):
    ck = torch.load(path, map_location="cpu")
    m = build(ck.get("arch", "vgg"), ck["width"], 1 if ck.get("grey") else 3)
    m.load_state_dict(ck["state"])
    return m.to(dev).eval()


@torch.no_grad()
def predict(model, x, dev, batch=4096):
    model.eval()
    out = []
    for i in range(0, len(x), batch):
        xb = to_input(torch.from_numpy(x[i:i + batch]).to(dev))
        out.append(F.softmax(model(xb).float(), dim=1).cpu())
    return torch.cat(out).numpy()


def report(name, probs, y, sure=0.0):
    pred = probs.argmax(1)
    conf = probs.max(1)
    pred = np.where((pred != UNREADABLE) & (conf < sure), UNREADABLE, pred)
    readable = y != UNREADABLE
    n = readable.sum()
    right = ((pred == y) & readable).sum()
    wrong = ((pred != y) & (pred != UNREADABLE) & readable).sum()
    line = "  %-24s readable %6d: right %6.2f%%  wrong %5.2f%% (%d)  not read %5.2f%%" % (
        name, n, 100 * right / max(1, n), 100 * wrong / max(1, n), wrong, 100 * (n - right - wrong) / max(1, n))
    if (~readable).any():
        guessed = ((pred != UNREADABLE) & ~readable).sum()
        line += "  | unreadable %d: guessed %5.2f%%" % ((~readable).sum(), 100 * guessed / (~readable).sum())
    print(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--test", default="")
    ap.add_argument("--arch", default="repvgg", choices=["vgg", "repvgg", "repvit", "resnet", "resnet34"])
    ap.add_argument("--width", default="16",
                    help="one width, or several trained side by side: 16,24 or with their own "
                         "architecture: repvgg:24,repvit:32")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--grey", action="store_true", help="brightness only")
    ap.add_argument("--real-train", default="", help="real counters, repeated --real-weight times")
    ap.add_argument("--real-weight", type=int, default=3)
    ap.add_argument("--hours", type=float, default=0,
                    help="train for this long (learning rate fitted to it) instead of --epochs")
    ap.add_argument("--grow", action="store_true",
                    help="at each epoch, add training shards that appeared since (data still being made)")
    ap.add_argument("--stream", type=int, default=0,
                    help="read the training shards this many at a time instead of all at once "
                         "(sets bigger than memory); new shards join at each epoch")
    ap.add_argument("--relabel", default="",
                    help="hidden,contrast,shape[,smallest digit px]: other legibility limits for shards "
                         "that record them (synth_v2.py; its defaults are 0.25,0.6,0.3,7)")
    ap.add_argument("--teacher", default="")
    ap.add_argument("--alpha", type=float, default=0.7, help="share of the teacher in the loss")
    ap.add_argument("--temperature", type=float, default=3.0)
    args = ap.parse_args()
    global GREY, RELABEL
    GREY = args.grey
    if args.relabel:
        RELABEL = tuple(float(v) for v in args.relabel.split(","))

    dev = torch.device("cuda" if torch.cuda.is_available() else
                       "mps" if torch.backends.mps.is_available() else "cpu")
    cuda = dev.type == "cuda"
    if cuda:
        torch.backends.cudnn.benchmark = True
    torch.manual_seed(0)
    real, real_share = None, 0.0
    if args.stream:
        # Only the labels now; the crops a group of shards at a time.
        y_train = np.concatenate([labels(np.load(p)) for p in files(args.train) if not p.endswith(".tmp.npz")])
        if args.real_train and files(args.real_train):
            real = load(args.real_train)
            print("real training counters: %d (x%d)" % (len(real[1]), args.real_weight))
            n_real = args.real_weight * len(real[1])
            real_share = n_real / (len(y_train) + n_real)
            y_train = np.concatenate([y_train] + [real[1]] * args.real_weight)
    else:
        x_train, y_train = load(args.train)
        if args.real_train and files(args.real_train):
            xr, yr = load(args.real_train)
            print("real training counters: %d (x%d)" % (len(yr), args.real_weight))
            x_train = np.concatenate([x_train] + [xr] * args.real_weight)
            y_train = np.concatenate([y_train] + [yr] * args.real_weight)
    x_val, y_val = load(args.val)
    print("device %s; train %d crops (%d unreadable), val %d" % (
        dev, len(y_train), (y_train == UNREADABLE).sum(), len(y_val)), flush=True)
    # Several widths train side by side on the same batches (and the same
    # teacher outputs): one copy of the data, one pass over it.
    specs = [(s.split(":")[0], int(s.split(":")[1])) if ":" in s else (args.arch, int(s))
             for s in str(args.width).split(",")]
    widths = [w for _, w in specs]
    outs = [args.out if len(specs) == 1 else args.out.replace(".pt", "_%s%d.pt" % (a, w)) for a, w in specs]
    models = []
    for a, w in specs:
        m = build(a, w, 1 if GREY else 3).to(dev)
        if cuda:
            m = m.to(memory_format=torch.channels_last)
        print("%s width %d: %d parameters%s" % (
            a, w, sum(p.numel() for p in m.parameters()),
            ", %.1f M multiply-adds per crop on the phone" % (macs(w) / 1e6) if a in ("vgg", "repvgg") else ""),
            flush=True)
        models.append(m)
    teacher = load_model(args.teacher, dev) if args.teacher else None
    # (A streamed epoch can be a few batches longer than this: whole
    # batches per group, real crops rounded per group.)
    steps = args.epochs * (len(y_train) // args.batch + (len(files(args.train)) if args.stream else 0))
    opts = [torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=5e-4) for m in models]
    if args.hours:
        # The schedule follows the clock: warm up for 3% of the time, then
        # cosine down to nothing when the time is up.
        start_time = time.time()

        def by_clock(_):
            f = (time.time() - start_time) / (args.hours * 3600)
            return min(1.0, f / 0.03) if f < 0.03 else 0.5 * (1 + math.cos(math.pi * min(1.0, f)))

        scheds = [torch.optim.lr_scheduler.LambdaLR(o, by_clock) for o in opts]
        args.epochs = 10 ** 6
    else:
        scheds = [torch.optim.lr_scheduler.OneCycleLR(o, max_lr=args.lr, total_steps=steps, pct_start=0.1)
                  for o in opts]
    scalers = [torch.amp.GradScaler("cuda", enabled=cuda) for _ in models]
    if args.stream:
        xt = yt = None
        print("training set streamed, %d shards at a time" % args.stream, flush=True)
    elif cuda and not args.grow and x_train.size < 0.6 * torch.cuda.mem_get_info()[0]:
        # The whole set on the GPU: batches are gathered there, and the
        # CPU (busy generating data) is not in the way.
        xt, yt = torch.from_numpy(x_train).to(dev), torch.from_numpy(y_train).to(dev)
        print("training set on the GPU", flush=True)
    else:
        xt, yt = torch.from_numpy(x_train), torch.from_numpy(y_train)
        print("training set in memory; batches prepared ahead on the CPU", flush=True)
    best = [(-1.0, None) for _ in models]
    loaded = set(files(args.train))
    for epoch in range(args.epochs):
        if args.hours and time.time() - start_time > args.hours * 3600:
            break
        if args.grow and epoch > 0 and not args.stream:
            new = [f for f in files(args.train) if f not in loaded and not f.endswith(".tmp.npz")]
            if new:
                xn, yn = load(",".join(new))
                loaded |= set(new)
                xt = torch.cat([xt, torch.from_numpy(xn).to(xt.device)])
                yt = torch.cat([yt, torch.from_numpy(yn).to(yt.device)])
                print("added %d shards: %d crops now" % (len(new), len(yt)), flush=True)
        for m in models:
            m.train()
        t0, totals, n_batches = time.time(), [0.0] * len(models), 0
        groups = stream_groups(args.train, args.stream, real, real_share, epoch) if args.stream else [(xt, yt)]
        out_of_time = False
        for xs, ys in groups:
            perm = torch.randperm(len(ys), device=xs.device)
            for xb, yb in batches(xs, ys, perm, args.batch, dev):
                if args.hours and time.time() - start_time > args.hours * 3600:
                    out_of_time = True
                    break
                xb = augment(to_input(xb))
                if cuda:
                    xb = xb.contiguous(memory_format=torch.channels_last)
                soft = None
                if teacher is not None:
                    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=cuda):
                        soft = F.softmax(teacher(xb).float() / args.temperature, dim=1)
                for k, m in enumerate(models):
                    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=cuda):
                        logits = m(xb)
                        loss = F.cross_entropy(logits.float(), yb, label_smoothing=0.05)
                        if soft is not None:
                            kd = F.kl_div(F.log_softmax(logits.float() / args.temperature, dim=1), soft,
                                          reduction="batchmean") * args.temperature ** 2
                            loss = (1 - args.alpha) * loss + args.alpha * kd
                    opts[k].zero_grad(set_to_none=True)
                    scalers[k].scale(loss).backward()
                    scalers[k].step(opts[k])
                    scalers[k].update()
                    if args.hours or scheds[k].last_epoch < steps - 1:
                        scheds[k].step()
                    totals[k] += loss.detach()
                n_batches += 1
            if out_of_time:
                break
        readable = y_val != UNREADABLE
        for k, m in enumerate(models):
            probs = predict(m, x_val, dev)
            acc = (probs.argmax(1)[readable] == y_val[readable]).mean()
            print("epoch %2d  width %d  loss %.4f  val readable accuracy %.4f  (%.0fs)" % (
                epoch + 1, widths[k], float(totals[k]) / max(1, n_batches), acc,
                time.time() - t0), flush=True)
            if acc > best[k][0]:
                best[k] = (acc, {n: v.detach().cpu().clone() for n, v in m.state_dict().items()})
    tests = [args.val] + files(args.test)
    for k, m in enumerate(models):
        m.load_state_dict(best[k][1])
        torch.save({"arch": specs[k][0], "width": widths[k], "grey": GREY, "state": best[k][1]}, outs[k])
        print("\nsaved %s (val readable accuracy %.4f)" % (outs[k], best[k][0]))
        for path in tests:
            x, y = load(path)
            probs = predict(m, x, dev)
            print(os.path.basename(path))
            for sure in (0.0, 0.7, 0.9):
                report("sure >= %.1f" % sure, probs, y, sure)

if __name__ == "__main__":
    main()
