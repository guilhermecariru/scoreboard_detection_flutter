"""Fine-tunes a trained counter reader from its checkpoint (the trainer,
train_counters.py, always starts from scratch).

    python tool/train/finetune_counters.py <init.pt> <out dir> \
        --synth '.ml/counters/v2/train_*.npz' --replay '.ml/counters/v1/train_*.npz' \
        --real '<cleaned real npz>' --val 'name=glob;name=glob' [--mix 0.5,0.25,0.25] ...

Each epoch draws --per-epoch crops afresh: --mix shares from --synth shards,
--replay shards (the data the model was first trained on, so it does not
forget it) and --real crops (drawn with replacement). Loss: cross-entropy
with label smoothing, plus --kd times a distillation term towards the
starting model on crops labelled readable only, so readable counters keep
their answers while hidden ones are taught to be unreadable.

Every epoch is saved (<out dir>/epoch_<n>.pt) and scored on the --val sets
(<out dir>/val.jsonl): readable accuracy, readable crops answered
unreadable, unreadable crops answered unreadable, and numbers given at
>= 0.9 to unreadable crops. Pick an epoch from these afterwards, never from
test sets.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_counters as tc  # noqa: E402

U = tc.UNREADABLE


WHY = ["readable", "hidden", "contrast", "shape", "outside", "flip", "drum", "decoy", "blank", "small"]


def draw_shards(paths, n, rng, drop_why=()):
    """About n crops from randomly chosen shards (labels via tc.labels).
    drop_why: leave out synth_v2 crops unreadable for these reasons (WHY)."""
    xs, ys, got = [], [], 0
    drop = [WHY.index(w) for w in drop_why]
    for p in rng.permutation(paths):
        if got >= n:
            break
        d = np.load(p)
        y = tc.labels(d)
        pool = np.arange(len(y))
        if drop and "why" in d.files:
            pool = pool[~((y == U) & np.isin(d["why"], drop))]
        take = min(len(pool), n - got)
        idx = rng.choice(pool, take, replace=False)
        xs.append(d["x"][idx]); ys.append(y[idx]); got += take
    return np.concatenate(xs), np.concatenate(ys)


@torch.no_grad()
def predict(model, x, dev, batch):
    """Like tc.predict, with the last batch padded so every batch has the
    same shape (the MPS backend keeps a graph per shape)."""
    model.eval()
    out = []
    for i in range(0, len(x), batch):
        xb = torch.from_numpy(x[i:i + batch])
        n = len(xb)
        if n < batch:
            xb = torch.cat([xb, xb[:1].expand(batch - n, *xb.shape[1:])])
        out.append(F.softmax(model(tc.to_input(xb.to(dev))).float(), dim=1)[:n].cpu())
    return torch.cat(out).numpy()


def metrics(probs, y):
    pred, conf = probs.argmax(1), probs.max(1)
    r = y != U
    out = {"n": int(len(y)), "readable": int(r.sum()), "unreadable": int((~r).sum())}
    if r.any():
        out["readable_acc"] = float((pred[r] == y[r]).mean())
        out["readable_as_unreadable"] = float((pred[r] == U).mean())
        out["readable_wrong_number"] = float(((pred[r] != y[r]) & (pred[r] != U)).mean())
    if (~r).any():
        out["unreadable_recall"] = float((pred[~r] == U).mean())
        out["unreadable_number_sure"] = float(((pred[~r] != U) & (conf[~r] >= 0.9)).mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("init")
    ap.add_argument("out")
    ap.add_argument("--synth", required=True)
    ap.add_argument("--replay", required=True)
    ap.add_argument("--real", required=True)
    ap.add_argument("--val", required=True, help="name=glob;name=glob ...")
    ap.add_argument("--mix", default="0.5,0.25,0.25")
    ap.add_argument("--per-epoch", type=int, default=100000)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--kd", type=float, default=0.3)
    ap.add_argument("--temperature", type=float, default=2.0)
    ap.add_argument("--freeze", type=int, default=0,
                    help="keep the first N modules of model.features fixed (stem and first stage: 5);"
                         " saves the memory and time of training at full resolution")
    ap.add_argument("--drop-why", default="",
                    help="comma list of synth_v2 unreadable reasons to leave out of --synth (e.g. contrast,shape,small)")
    ap.add_argument("--resume", default="", help="continue from this epoch checkpoint (the distillation"
                    " reference stays <init>); with --start-epoch, the learning-rate schedule picks up there")
    ap.add_argument("--start-epoch", type=int, default=0)
    ap.add_argument("--benchmark", type=int, default=0, help="time this many batches and stop")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    ck = torch.load(args.init, map_location="cpu")
    model = tc.build(ck["arch"], ck["width"], 1 if ck.get("grey") else 3)
    model.load_state_dict(torch.load(args.resume, map_location="cpu")["state"] if args.resume else ck["state"])
    model.to(dev)
    start = tc.build(ck["arch"], ck["width"], 1 if ck.get("grey") else 3)
    start.load_state_dict(ck["state"])
    start.to(dev).eval()
    for p in start.parameters():
        p.requires_grad_(False)

    synth, replay = tc.files(args.synth), tc.files(args.replay)
    xr, yr = tc.load(args.real)
    shares = [float(v) for v in args.mix.split(",")]
    val = {}
    for item in filter(None, args.val.split(";")):
        name, pattern = item.split("=", 1)
        val[name] = tc.load(pattern)
    print("real %d crops (%d unreadable); val %s" % (
        len(yr), (yr == U).sum(), {k: len(v[1]) for k, v in val.items()}), flush=True)

    steps = args.epochs * (args.per_epoch // args.batch)
    opt = torch.optim.AdamW([p for n_, p in model.named_parameters()
                             if not (n_.startswith("features.") and int(n_.split(".")[1]) < args.freeze)],
                            lr=args.lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    log = open(os.path.join(args.out, "val.jsonl"), "a")

    def score(epoch):
        row = {"epoch": epoch}
        for name, (x, y) in val.items():
            row[name] = metrics(predict(model, x, dev, args.batch), y)
        log.write(json.dumps(row) + "\n"); log.flush()
        if dev.type == "mps":
            torch.mps.empty_cache()
        print(json.dumps(row), flush=True)

    for _ in range(args.start_epoch * (args.per_epoch // args.batch)):
        sched.step()
    rng = np.random.default_rng(args.start_epoch)
    if not args.benchmark and not args.resume:
        score(0)
    for epoch in range(args.start_epoch + 1, args.epochs + 1):
        n = [int(args.per_epoch * s) for s in shares]
        xs, ys = draw_shards(synth, n[0], rng, [w for w in args.drop_why.split(",") if w])
        xp, yp = draw_shards(replay, n[1], rng)
        ri = rng.choice(len(yr), n[2], replace=True)
        x = torch.from_numpy(np.concatenate([xs, xp, xr[ri]]))
        y = torch.from_numpy(np.concatenate([ys, yp, yr[ri]]).astype(np.int64))
        del xs, xp
        model.train()
        frozen = model.features[:args.freeze]
        frozen.eval()  # batch-norm statistics stay as they were
        for p in frozen.parameters():
            p.requires_grad_(False)
        rest = torch.nn.Sequential(*model.features[args.freeze:], model.head)
        start_rest = torch.nn.Sequential(*start.features[args.freeze:], start.head)
        perm = torch.randperm(len(y))
        t0, total, k = time.time(), 0.0, 0
        for xb, yb in tc.batches(x, y, perm, args.batch, dev):
            xb = tc.augment(tc.to_input(xb))
            with torch.no_grad():
                h = frozen(xb)
            logits = rest(h)
            loss = F.cross_entropy(logits, yb, label_smoothing=0.05)
            if args.kd > 0:
                # Whole batch through the starting model, readable crops
                # weighted in (fixed shapes: the MPS backend builds a new
                # graph for every new shape).
                readable = (yb != U).float()
                with torch.no_grad():
                    soft = F.softmax(start_rest(h) / args.temperature, dim=1)
                kl = (soft * (soft.clamp_min(1e-8).log() - F.log_softmax(logits / args.temperature, dim=1))).sum(1)
                kd = (kl * readable).sum() / readable.sum().clamp_min(1) * args.temperature ** 2
                loss = loss + args.kd * kd
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if sched.last_epoch < steps - 1:
                sched.step()
            total += float(loss.detach()); k += 1
            if args.benchmark and k == args.benchmark:
                if dev.type == "mps":
                    torch.mps.synchronize()
                print("%d batches of %d in %.1fs: %.0f crops/s" % (
                    k, args.batch, time.time() - t0, k * args.batch / (time.time() - t0)))
                return
        print("epoch %d: %d crops, loss %.4f, %.0fs" % (epoch, len(y), total / max(1, k), time.time() - t0),
              flush=True)
        del x, y
        torch.save({"arch": ck["arch"], "width": ck["width"], "grey": ck.get("grey", False),
                    "state": {n_: v.detach().cpu().clone() for n_, v in model.state_dict().items()}},
                   os.path.join(args.out, "epoch_%d.pt" % epoch))
        score(epoch)


if __name__ == "__main__":
    main()
