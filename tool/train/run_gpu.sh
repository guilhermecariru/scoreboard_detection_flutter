#!/usr/bin/env bash
# The counter reader's big training run, on a rented GPU machine (Linux,
# NVIDIA, Python 3.10+ with PyTorch, opencv-python-headless, pillow). From
# the unpacked bundle (tool/train, real_train/, real_test/):
#
#   nohup bash tool/train/run_gpu.sh [boards] [workers] > runs/run.log 2>&1 &
#
# 1. Fetches the open Google Fonts collection (if not there).
# 2. Generates synthetic counters on [workers] CPU cores (val/test from font
#    families never used in training).
# 3. Trains the teacher (a large ResNet), then three sizes of the phone
#    network (RepVGG style) distilled from it, side by side on the GPU, and
#    scores all on the real boards held out in real_test/.
# Results: runs/*.pt and runs/*.log.
set -euo pipefail
BOARDS=${1:-1000000}
WORKERS=${2:-32}
cd "$(dirname "$0")/../.."
mkdir -p runs .ml

if [ ! -d .ml/google-fonts/ofl ]; then
  git clone -q --depth 1 https://github.com/google/fonts.git .ml/google-fonts
fi

python3 tool/train/gen_counters.py data val 6000 "$WORKERS" 500 | tail -1
python3 tool/train/gen_counters.py data test 6000 "$WORKERS" 500 | tail -1
python3 tool/train/gen_counters.py data train "$BOARDS" "$WORKERS" 2000 | tail -1
python3 - <<'PY'
import glob, numpy as np
for split in ("val", "test"):
    xs, ys = [], []
    for p in sorted(glob.glob("data/%s_*.npz" % split)):
        d = np.load(p); xs.append(d["x"]); ys.append(d["y"])
    np.savez("data/%s.npz" % split, x=np.concatenate(xs), y=np.concatenate(ys))
PY

COMMON=(--train "data/train_*.npz" --val data/val.npz --test "data/test.npz,real_test/*.npz" --real-train "real_train/*.npz" --batch 1024)
python3 tool/train/train_counters.py runs/teacher.pt --arch resnet --width 64 \
  "${COMMON[@]}" --epochs 8 --lr 2e-3 > runs/teacher.log 2>&1
for w in 16 24 32; do
  python3 tool/train/train_counters.py runs/student_w$w.pt --arch repvgg --width $w \
    --teacher runs/teacher.pt "${COMMON[@]}" --epochs 12 --lr 3e-3 > runs/student_w$w.log 2>&1 &
done
wait
echo done
