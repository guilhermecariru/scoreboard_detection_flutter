#!/usr/bin/env bash
# Synthetic counter dataset v2 (docs/synthetic-dataset-v2.md): val, test,
# then train. Resumable: shards already made are kept. Low priority (NICE, default 15), a
# few workers, and no new shard while the disk has under MIN_FREE_GB (default 12) free.
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=.ml/venv/bin/python
OUT=.ml/counters/v2
W=${WORKERS:-2}
for split in val test; do
  $PY tool/train/gen_counters.py $OUT $split 15000 $W 500 --gen synth_v2.py --nice ${NICE:-15} --min-free-gb ${MIN_FREE_GB:-12} || exit 1
done
$PY tool/train/gen_counters.py $OUT train 3132000 $W 2000 --gen synth_v2.py --nice ${NICE:-15} --min-free-gb ${MIN_FREE_GB:-12}
