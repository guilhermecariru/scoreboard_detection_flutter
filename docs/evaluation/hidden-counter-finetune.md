# Fine-tune: hidden counters as unreadable

17 October 2026. The bundled RepViT-32 student answered a number on more
than half of the counters a player hides, sometimes with confidence
≥ 0.9 ([test sets v2](test-sets-v2.md)). This fine-tune teaches it to answer
"unreadable" there, and checks that it does not start calling readable
counters unreadable.

The result is in `.ml/models/counters/ft_hidden_b/`:
- `epoch_3.pt`: the checkpoint;
- `student_repvit32_hidden_fp16.tflite`: the export, a drop-in replacement
  for `assets/counter_reader.tflite` (same size, inputs and outputs).

**The bundled model has not been replaced.**

## Results on held-out test data

Test data: the real-board test sets v2 (never used for training or
choosing the epoch), plus synthetic test shards.

| | Current student | Fine-tuned |
| --- | ---: | ---: |
| Hidden counters (504): answered unreadable | 44.0% | **94.8%** |
| Hidden counters: number at confidence ≥ 0.9 | 27 | **2** |
| Visible counters (6,350): right | 98.93% | 98.52% |
| Visible counters: answered unreadable | 12 (0.19%) | 56 (0.88%) |
| Visible counters: wrong number | 56 (0.88%) | 38 (0.60%) |
| Visible counters: wrong number at ≥ 0.9 | 12 | 6 |

Per set:

| Set | Right (before → after) | Answered unreadable | Frames with a counter called unreadable |
| --- | --- | --- | --- |
| `abm` (1,839) | 98.26% → 97.99% | 4 → 15 | 4 → 14 of 946 |
| `butterfly_grey` (1,926) | 99.27% → 98.70% | 3 → 15 | 3 → 10 of 504 |
| `yt_-6OLhz2Vejs` (447) | 99.78% → 99.55% | 1 → 2 | 1 → 2 of 228 |
| `yt_PK1UiwEmrgc` (1,665) | 99.28% → 98.98% | 3 → 14 | 3 → 14 of 596 |
| `yt_UofYbd1f5Xw` (473) | 98.10% → 97.25% | 1 → 10 | 1 → 10 of 136 |

| Hidden set | Answered unreadable (before → after) | Numbers at ≥ 0.9 |
| --- | --- | --- |
| `abm_hidden` (39) | 61.5% → 76.9% | 0 → 0 |
| `butterfly_grey_hidden` (57) | 77.2% → 98.2% | 0 → 0 |
| `yt_-6OLhz2Vejs_hidden` (16) | 37.5% → 100% | 0 → 0 |
| `yt_PK1UiwEmrgc_hidden` (234) | 32.9% → 94.4% | 23 → 2 |
| `yt_UofYbd1f5Xw_hidden` (158) | 44.9% → 98.1% | 4 → 0 |

### Other data

**Synthetic, first generator** (`.ml/counters/test.npz`, 2,844 readable):
- right: 92.51% → 91.81%;
- answered unreadable: 5.27% → 5.77%.

These labels follow the first generator's looser rule for what is readable.

**Synthetic v2** (shards `test_00000`–`test_00007`, about 9,000 readable):
- right: 74–77% → 82–84%;
- answered unreadable: 10–13% → 9–11%;
- wrong numbers: about 13% → about 7%.

**Phone pipeline on ABM** (the Mac copy's crops, labelled from the stream
overlay):

| Seconds | Readings | Right | Answered unreadable | Wrong numbers |
| --- | ---: | --- | --- | --- |
| Board tracked (match ≥ 0.7) | 182 | 92.3% → 92.3% | 8 → 11 | |
| All, including the camera off the board | 694 | | 28% → 42% | 16.1% → 4.0% |

Where the crop misses the board, wrong numbers mostly become "unreadable".
That is the case the score tracker most needs.

### Does it call readable counters unreadable?

A little more often: 56 of the 6,350 visible counters, against 12.

| What the current student answered on those 56 | Count |
| --- | ---: |
| The right number: a real loss of 0.38% of visible counters | 24 |
| A wrong number: unreadable is better there | 21 |
| Unreadable already | 11 |

A Haiku 5.5 agent read the 56, mixed with 25 controls, without labels or
model answers:
- It could not read 34 of the 56 (61%), against 2 of the 25 controls (8%).
- 10 were clearly readable and matched the label. All 10 are on the
  greyscale Butterfly board, and the current student got only 3 of them
  right.
- It read 12 as another number than the label.

The agent read 17 of the 25 controls correctly, so it is a weak reader of
these crops and its verdicts are rough.

On boards, the share of frames where some visible counter is called
unreadable rises:
- from 0.4–0.7% to 0.9–7.4% per set;
- worst on `yt_UofYbd1f5Xw`: 10 of 136 frames.

For the score tracker, an unreadable counter means no evidence for that
frame. A wrong number is evidence for the wrong score.

## What was done

### 1. Real training data cleaned

None of the 12,805 real training crops was labelled unreadable. The four
YouTube training videos kept 874 crops from frames where the board tracker
matched below 0.7, still labelled with the score, and real crops count
three times in training. The current student was therefore trained to name
the score on hidden boards.

Those 874 crops were audited blind (same procedure and brief as the test
sets v2):
- visible: keep the label;
- hidden: relabel unreadable;
- partial: drop.

A random 600-crop sample of the harvested live and Kriegel crops (no
tracker record) held no hidden counters (586 visible, 14 partial, 0
hidden), so those sets were kept as they are.

Result in `.ml/counters/real_train_clean/`:
- 10,788 training crops, 189 now unreadable;
- `85WkwkKg0Ng` held out as real validation: 1,672 visible and 262 hidden.

The current student saw that video in training, with its hidden crops
labelled as the score, so its validation numbers there are in-sample.

### 2. Fine-tuning

[finetune_counters.py](../../tool/train/finetune_counters.py) continues
from the current checkpoint
(`.ml/models/counters/pod_runs/student_repvit32.pt`). It runs on the Mac
GPU (MPS) with a 2.1 GB memory cap, at about 150 crops/s.

**Data per epoch**, 60,000 crops drawn afresh:
- 40%: synthetic v2 (`train_00000`–`train_00115`). Covered counters,
  crops partly outside, mid-flip, decoys and blank cards are labelled
  unreadable. Crops unreadable only because of contrast, shape or size are
  left out (`--drop-why contrast,shape,small`).
- 35%: the first generator's synthetic data, so the model keeps what it
  learnt from it.
- 25%: the cleaned real crops.

**Loss:** cross-entropy with label smoothing 0.05. On crops labelled
readable, it adds 0.5 × distillation towards the current student
(temperature 2), so readable counters keep their answers.

**Settings:**
- the stem and first stage are frozen (`--freeze 5`), which saves the
  memory and time of training at full resolution;
- batch 64;
- AdamW, learning rate 3e-4 with one-cycle;
- 6 epochs.

**Run A**, without dropping the legibility-only v2 crops and with less of
the first generator's data, was stopped after 3 epochs. It lowered
readable accuracy on the first generator's validation by 1.4–1.8 points and
failed the selection rule. Its log and checkpoints are in
`.ml/models/counters/ft_hidden_a/`.

### 3. Choosing the epoch

The rule was written before training
(`.ml/models/counters/ft_hidden_b/SELECTION_RULE.txt`) and uses validation
data only:
- the held-out video;
- the first generator's `.ml/counters/val.npz`;
- synthetic v2 `val_00000`–`val_00005`.

An epoch qualifies if, against the current student:
1. real visible accuracy drops by at most 0.5 points;
2. first-generator readable accuracy drops by at most 1 point;
3. readable crops called unreadable on the held-out video rise by at most
   0.5 points.

Among qualifying epochs, the one that answers unreadable most often on
hidden and unreadable validation crops wins.

| Epoch | Real visible right | Real visible → unreadable | Real hidden → unreadable | v1 readable right | v1 readable → unreadable | v2 readable right | v2 unreadable → unreadable |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 (current) | 99.76% | 0.18% | 24.0% | 91.75% | 5.49% | 74.45% | 74.9% |
| 1 | 99.28% | 0.66% | 94.3% | 91.82% | 5.21% | 80.96% | 74.2% |
| 2 | 99.28% | 0.66% | 96.6% | 92.27% | 4.34% | 82.12% | 74.8% |
| **3** | 99.28% | 0.66% | **96.9%** | 91.64% | 5.66% | 81.65% | **77.8%** |
| 4 | 99.40% | 0.54% | 95.4% | 92.10% | 4.65% | 83.24% | 74.4% |
| 5 | 99.40% | 0.54% | 95.4% | 92.20% | 4.83% | 83.11% | 75.2% |
| 6 | 99.28% | 0.66% | 95.4% | 92.20% | 4.83% | 83.16% | 75.3% |

All epochs qualified; epoch 3 scored highest. Only epoch 3 was run on the
test sets.

The run was resumed once from epoch 1 after running out of GPU memory. The
fix was padding validation batches to a fixed shape. The learning-rate
schedule continued; the Adam state restarted.

### 4. Export

`tool/train/export_tflite.py --precision fp16 --batch 4`. Against PyTorch on
the test sets v2:
- largest probability difference 2.7e-3;
- the same answer on every crop.

On the Mac CPU, one call of 4 crops takes 36 ms with 1 thread and 16 ms
with 4.

SHA-256: `b23858ea3166fd0272469ac281b89392ddeea836653a5400cb87ff488b978d78`.

## Limitations

- **One video for real validation.** The rule's real-data checks rest on
  `85WkwkKg0Ng` alone (262 hidden crops).
- **The hidden test sets are small** (504) and mostly from two YouTube
  matches.
- **Visibility labels come from Haiku audits.** Haiku is a weak reader of
  small, blurry digits.
- **The stem and first stage did not change.** A full fine-tune on a larger
  GPU might keep more readable accuracy.
- **No phone run yet** with the new model, and no rerun of the tracker
  replay. The tracker's settings were tuned with the current student's
  probabilities.

## Reproducing

- Training-crop audit: `.ml/counters/real_train_clean/provenance/`
  (`select_train.py`, `build_train.py`, sheets, verdicts).
- Blind read of the 56 crops: the same folder, `false_unreadable/`.
- Training log, validation per epoch, selection and test outputs:
  `.ml/models/counters/ft_hidden_b/` (`train.log`, `val.jsonl`,
  `eval/selection.txt`, `eval/before.json`, `eval/after.json`,
  `eval/compare.txt`).
