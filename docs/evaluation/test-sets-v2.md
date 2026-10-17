# Real-board test sets, version 2

Built 16 October 2026 to fix the problems found in the
[student error report](student-error-report.md). The new sets are in
`.ml/counters/real_test_v2/`. The old `.ml/counters/real_test/` is left
unchanged for comparison.

Use them like the old ones:

```bash
python tool/train/train_counters.py ... --test '.ml/counters/test.npz,.ml/counters/real_test_v2/*.npz'
```

## What was wrong with version 1

- **Hidden boards were counted as misreads.** The YouTube sets keep crops
  from frames where the board tracker matched below 0.7, still labelled
  with the score. These were 42% of `yt_PK1UiwEmrgc` and 32% of
  `yt_UofYbd1f5Xw`. In many of them a player hides the board or the
  tracker has lost it, and they make up nearly all of those sets'
  errors.
- **Some labels were wrong:**
  - In `abm`, the stream overlay resets to 0-0 after a game before the
    umpire flips the cards. These seconds hold 44 of the 52 confident wrong
    reads.
  - The overlay and the cards change at different moments, so labels around
    each change can lag.
  - In `butterfly_grey`, the old reader's timeline had stretches built only
    from resyncs: frames 4–92 are labelled 0-0 while the board shows 4–8
    points, and frames 1,049–1,085 are labelled 1-0 while it shows 0-0.
- **Crops that miss the counter:** many Butterfly crops are cut at the top or
  bottom edge, or zoomed into blank card.

## How version 2 was built

No step uses any network's answers. Labels come from the same independent
records as before: the ABM stream overlay, and the score timelines of the
older readers for YouTube and Butterfly.

### 1. Label rules

- **ABM:** drop seconds in the post-game stretches
  (`.ml/abm/test_excluded_seconds.json`) and in the known-wrong overlay
  ranges (`.ml/abm/overlay_wrong.json`). Also drop seconds within 5 s of any
  overlay change. 1,238 of 3,145 crops dropped.
- **Butterfly:** keep a frame only if:
  - its labels equal the score of the last timeline event at or before it;
    and
  - that event or the next one is a point, set end, correction or side swap.

  This drops labels back-filled from a resync, stretches where the old reader
  only resynced, and labels that run ahead of their event. 796 of 9,120
  crops dropped.
- **YouTube:** no label change. The labels need two agreeing frames on each
  side.

### 2. Blind visibility audit

Haiku 5.5 subagents looked at the crops on numbered contact sheets, with no
label and no network answer. For the counter at each crop's centre they
answered:
- **V:** whole and uncovered;
- **P:** cut by the edge, partly covered or mid-flip;
- **H:** no counter: a person, a wall, a logo or blank card.

The [brief](../../.ml/counters/real_test_v2/provenance/brief_audit.md) is
with the data.

Which crops were audited:
- YouTube crops where the board tracker matched below 0.7 (1,056 crops).
  Crops at 0.7 or above keep their label without an audit.
- Every ABM crop left after the label rules (1,907). On this tiny board the
  tracker sometimes sits on a head with a good match.
- Butterfly: every 4th frame left after the label rules (2,084 crops).
  Neighbouring frames, one second apart, are near copies.

Outcome per crop:
- V keeps its label.
- H goes to a separate `<set>_hidden.npz`, labelled unreadable (40).
- P is dropped.

Fourteen sheets (560 crops) were audited by two agents independently. Their
verdicts agree on 95.9% of crops: 97.1% on ABM and 94.6% on Butterfly.
Most disagreements are V against P. Crops where they disagree are dropped.
One agent read the first lines of another batch's verdicts before
starting; they were for sheet `bf_00`, which was not double-audited.

### Result

| Set | Version 1 crops | Visible (v2) | Hidden (v2) | Dropped: label rule | Dropped: partial or disagreement | Not sampled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `abm` | 3,145 | 1,839 | 39 | 1,238 | 29 | |
| `butterfly_grey` | 9,120 | 1,926 | 57 | 796 | 101 | 6,240 |
| `yt_-6OLhz2Vejs` | 464 | 447 | 16 | | 1 | |
| `yt_PK1UiwEmrgc` | 1,966 | 1,665 | 234 | | 67 | |
| `yt_UofYbd1f5Xw` | 640 | 473 | 158 | | 9 | |
| **All** | 15,335 | **6,350** | **504** | | | |

Each visible file holds:
- `x`, `y` and `role`, as before;
- `frame` and tracker `quality`;
- `src`: the row in the version 1 file;
- `how`: 0 if kept by the tracker rule, 1 if audited visible.

Each hidden file holds `y = 40` and `y_score`, the original label.
`manifest.tsv` records what happened to every version 1 crop.

## Results on version 2

Readable accuracy on the visible sets. "Wrong ≥ 0.9" counts wrong numbers
answered with confidence 0.9 or more. "Deployed" is
`assets/counter_reader.tflite`. Its answers are identical to the RepViT-32
checkpoint on every crop here.

| Set | Deployed RepViT-32 | RepViT-24 | RepVGG-24 | Teacher |
| --- | ---: | ---: | ---: | ---: |
| `abm` | 98.26% | 97.44% | 96.79% | 96.03% |
| `butterfly_grey` | 99.27% | 99.01% | 99.43% | 99.53% |
| `yt_-6OLhz2Vejs` | 99.78% | 99.78% | 99.55% | 99.33% |
| `yt_PK1UiwEmrgc` | 99.28% | 99.40% | 99.10% | 98.92% |
| `yt_UofYbd1f5Xw` | 98.10% | 97.46% | 97.89% | 97.67% |
| **All visible (6,350)** | **98.93%** | 98.60% | 98.47% | 98.20% |
| Wrong numbers / wrong ≥ 0.9 | 56 / 12 | 75 / 9 | 71 / 8 | 92 / 12 |

Answers on the hidden sets (504 counters, all should be unreadable):

| Model | Answered unreadable | Answered a number | Number at ≥ 0.9 |
| --- | ---: | ---: | ---: |
| Deployed RepViT-32 | 44.0% | 56.0% | 5.4% (27) |
| RepViT-24 | 54.8% | 45.2% | 2.2% (11) |
| RepVGG-24 | 71.0% | 29.0% | 1.0% (5) |
| Teacher | 49.0% | 51.0% | 4.4% (22) |

Per-set hidden results are in
[provenance/scores.txt](../../.ml/counters/real_test_v2/provenance/scores.txt).

For comparison, version 1 scored the deployed model at:

| Set | Version 1 | Version 2 (visible) |
| --- | ---: | ---: |
| `abm` | 95.04% | 98.26% |
| `butterfly_grey` | 93.16% | 99.27% |
| `yt_-6OLhz2Vejs` | 96.34% | 99.78% |
| `yt_PK1UiwEmrgc` | 89.11% | 99.28% |
| `yt_UofYbd1f5Xw` | 75.94% | 98.10% |

### What this changes

- **On visible counters the student is right about 99% of the time.** The
  remaining weak spot is ABM's tiny board (98.3%).
- **The hidden sets now measure the biggest real problem.** The deployed
  student answers a number on more than half of the hidden counters, and 27
  of those answers come at ≥ 0.9. RepVGG-24 answers unreadable far more
  often (71% vs 44%) and gives 5 confident numbers instead of 27. It costs
  0.5 points on the visible sets, mostly on ABM. The current student was
  chosen on synthetic validation alone, which never scored this.
- **Model differences on the visible sets are small**, about 0.3–0.7 points
  pooled. They rest on a few dozen errors (56–92 wrong numbers). Report
  visible and hidden results side by side, with the error counts, when
  comparing models.

The hidden-counter fine-tune that followed is scored on these sets in
[hidden-counter-finetune.md](hidden-counter-finetune.md).

## Limitations

- **Visibility is judged by Haiku, not a person.** Two auditors agree 96%
  of the time; one would mostly say V where the other says P.
- **YouTube crops with tracker match ≥ 0.7 were not audited.** A few
  hidden counters may remain there.
- **Labels are still the old records' labels.** Wrong labels that no rule
  catches remain in the sets. In particular, ABM labels inside a point
  (more than 5 s from an overlay change) were not checked by eye.
- **Butterfly v2 is a 1-in-4 frame sample** of the frames with trusted
  labels.
- **Dropping partial crops makes the visible sets slightly easier** than
  live use, where crops are sometimes cut. The shift test in the error
  report covers that separately.
- **The hidden sets are small (504)** and come mostly from two YouTube
  matches.

## Reproducing

Everything is in `.ml/counters/real_test_v2/provenance/`:

| File | What it is |
| --- | --- |
| `select.py` | Label rules, audit selection and sheets |
| `build.py` | Combines rules and audit into the sets |
| `score_v2.py` | Scores saved probabilities |
| `rules.tsv`, `key.tsv` | Per-crop rule verdicts; sheet tile to crop |
| `sheets/` | The 129 audit sheets |
| `batch_*.txt`, `audit_*.tsv` | Batches and verdicts |

To rebuild after changing a rule, run `select.py` (it regenerates the
sheets and `key.tsv`). Audit only new or changed sheets, then run
`build.py <out dir>`.
