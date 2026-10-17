# Where the RepViT-32 student makes mistakes

Error analysis of the bundled counter reader (`assets/counter_reader.tflite`,
RepViT-32, FP16 weights), written 16 October 2026. It covers every held-out
real board recording and the phone pipeline on the ABM match. Nothing in the
code, model or training data was changed. The supporting scripts, outputs
and screening verdicts are in [student-errors/](student-errors/).

The fixed test sets built afterwards, and the scores on them, are in
[test-sets-v2.md](test-sets-v2.md).

## Summary

1. **Only about 1 in 10 counted errors is the model misreading a visible,
   correctly labelled counter.** The real test sets have 1,165 crops the
   model gets wrong or leaves unread. The footage behind them was screened by
   eye. 109 are genuine misreads (96 clear misreads, 13 with a tens digit dropped or added), and 27 more are glare-washed cards. The
   rest have other causes:

   | Cause | Crops |
   | --- | ---: |
   | A player hides the counter, or the tracker lost the board | 547 |
   | The crop sits off the counter | 339 |
   | The label is wrong | 138 |

2. **The low headline numbers mostly measure the test data.** On YouTube
   frames where the board tracker found the board, the student is right on
   99.0–99.8% of crops. `yt_UofYbd1f5Xw` (75.9%) and `yt_PK1UiwEmrgc`
   (89.1%) keep crops from frames where players hide the board, still
   labelled with the score.
3. **ABM's and Butterfly's confident errors are mostly label errors:**
   - ABM: 44 of the 52 crops read wrong at confidence ≥ 0.9 come from the
     seconds after a game. The stream overlay has reset to 0-0 there, but the
     cards still show the final score.
   - Butterfly: 30 of its 49 come from frames 1,050–1,085, labelled 1-0
     while the board shows 0-0.
4. **The genuine misreads follow a few patterns:**
   - 7 read as 1 on ABM's tiny board: 22 crops, 13% of its 7s. The teacher
     does it more often (51).
   - 5 read as 3 on ABM.
   - The tens digit dropped or added: 11 as 1, 10 as 0, 13 as 12.
   - Clean 0s on the greyscale Butterfly board answered as unreadable.
   - 4 and 7 read as 1 on Butterfly.
5. **Misplaced crops break the model quickly.** Moving a crop by 0.3
   digit heights takes it from 100% to 70–77% right on crops it otherwise
   reads right. A 1.5× zoom gives 79%. Training jitter covers only
   ±0.12–0.15 digit heights. Off-centre crops are the largest cause on
   Butterfly (53% of its errors).
6. **The phone's poor ABM benchmark is mostly the benchmark setup.** Per
   frame the phone reads 62% right. Its errors break down as:
   - 49%: seconds when the board was 15 px or more from the benchmark's fixed
     outline (the livestream framing changed);
   - 21%: the glare stretch;
   - 27%: seconds when players hide the board.

   With the board in place and visible, it reads 95% right.
7. **Bicubic and bilinear test crops score the same** (within 0.6
   points). The earlier note that bicubic test crops overstated the phone is
   not supported. The gap came from which frames the test set kept.
8. **Confidence works on visible counters, not hidden ones.** Number
   answers at ≥ 0.9 are right 99.5% of the time when the board is visible.
   Hidden counters still sometimes get confident digits, for example 4 at
   0.99 on a player's shirt.

## Data and method

- **Model:** the bundled FP16 LiteRT file, run on the Mac CPU
  (ai-edge-litert, XNNPACK). Its accuracy on every real set matches the
  PyTorch checkpoint in [student-training.txt](student-training.txt) to
  within 0.03 points. The teacher
  (`.ml/models/counters/pod_runs/teacher.pt`) was run on the same crops. The
  shift and zoom test and the phone-style re-cuts used the PyTorch student
  checkpoint.
- **Held-out real sets:** `.ml/counters/real_test/*.npz`. None of these
  matches is in the training data. Each error was traced back to its frame
  and the board tracker's match quality there. The YouTube sequences are 2
  frames per second (frame n is at n/2 s); ABM and Butterfly are 1 frame per
  second.
- **Visual screening:**
  - Consecutive frames with a wrong reading were grouped into 244 error
    episodes. Each was drawn as a panel: footage around the board, the
    straightened board 3 s before, during and 3 s after, and the crops the
    model saw with label, answer and confidence.
  - Haiku 5.5 subagents classified every panel against a fixed list of
    causes ([brief](student-errors/screening/brief.md),
    [verdicts](student-errors/screening/)).
  - Another 50 panels covered the phone pipeline's ABM readings
    ([brief](student-errors/screening/brief_phone.md)).
  - Where Haiku judged labels, the verdicts were checked against the numbers.
    In one `PK1UiwEmrgc` stretch Haiku called labels wrong that the model
    matches 100% on clearly tracked frames, so its label calls are treated as
    approximate.
- **Phone pipeline:** two sources were scored against the stream overlay:
  - the phone's own benchmark run on ABM
    (`.ml/bench/phone/new_abm/counters.bin`, 10 frames a second from 55:42 to
    1:57:44, recorded before the glare check existed);
  - the crops of the Mac copy of the phone pipeline (`.ml/bench/abm_all/`).

  The overlay was resolved to board sides per game against the dataset's
  own labels, and agreed on all 1,900 overlapping counters. Left out:
  - seconds within 5 s of an overlay change;
  - the post-game stretches;
  - the known-wrong overlay ranges.

## Results per dataset

Deployed model, no confidence cutoff. Percentages are of readable crops.

| Dataset | Readable crops | Right | Wrong number | Unread | Wrong at ≥ 0.9 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `abm` | 3,145 | 95.04% | 3.31% (104) | 1.65% | 52 |
| `abm_clean` | 2,235 | 96.24% | 1.92% (43) | 1.83% | 8 |
| `butterfly_grey` | 9,120 | 93.16% | 2.94% (268) | 3.90% | 49 |
| `yt_-6OLhz2Vejs` | 464 | 96.34% | 1.94% (9) | 1.72% | 0 |
| `yt_PK1UiwEmrgc` | 1,966 | 89.11% | 6.82% (134) | 4.07% | 14 |
| `yt_UofYbd1f5Xw` | 640 | 75.94% | 12.66% (81) | 11.41% | 5 |
| synthetic test (local copy) | 2,844 | 92.51% | 2.22% (63) | 5.27% | 7 |
| synthetic val (local copy) | 2,860 | 91.75% | 2.76% (79) | 5.49% | 10 |

The synthetic sets in `.ml/counters/` (4,200 and 4,287 crops) are not the
17,000-crop sets in the training log, so their numbers differ from the log.

### Board found vs board hidden (YouTube)

These test sets were cut before frames with a lost board were filtered out
(`colour_counters.py` now drops tracker matches below 0.7 by default).

| Dataset | Crops with tracker match ≥ 0.7 | Right there | Crops below 0.5 | Right there |
| --- | ---: | ---: | ---: | ---: |
| `yt_-6OLhz2Vejs` | 438 (94%) | 99.77% | 26 | 38.5% |
| `yt_PK1UiwEmrgc` | 1,140 (58%) | 99.04% | 236 | 31.4% |
| `yt_UofYbd1f5Xw` | 436 (68%) | 99.08% | 156 | 14.1% |

### Where in the recording (Butterfly)

| Frames | Crops | Right | What happens |
| --- | ---: | ---: | --- |
| 0–599 | 658 | 68.8% | The screen recording is still in setup and the zoom changes. Labels say 0-0 for the first ~300 s while the board shows 4–8 points. |
| 600–1,099 | 726 | 90.9% | Includes frames 1,050–1,085, labelled 1-0 while the board shows 0-0. |
| 1,100 onward | 7,736 | 95.4% | Points 94.8%, sets 96.1%. |

## What causes the errors

Causes come from the screening, counted in wrong or unread crops. Cells
are crops; episodes are groups of consecutive frames.

| Cause | `abm` | `butterfly_grey` | `yt_-6OLhz2Vejs` | `yt_PK1UiwEmrgc` | `yt_UofYbd1f5Xw` | All |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Counter hidden by a player | 6 | 74 | 16 | 211 | 92 | 399 (34%) |
| Crop off the counter (cut at an edge, or a neighbouring card fills it) | 3 | 328 | 0 | 0 | 8 | 339 (29%) |
| Tracker lost the board (crop shows wall, shirt or logo) | 15 | 78 | 1 | 0 | 54 | 148 (13%) |
| Label wrong | 67 | 68 | 0 | 3 | 0 | 138 (12%) |
| **Clear misread of a visible counter** | 30 | 66 | 0 | 0 | 0 | **96 (8%)** |
| Glare-washed card | 27 | 0 | 0 | 0 | 0 | 27 (2%) |
| **Tens digit dropped or added** | 3 | 10 | 0 | 0 | 0 | **13 (1%)** |
| Blur, mid-flip | 5 | 0 | 0 | 0 | 0 | 5 |
| Total | 156 | 624 | 17 | 214 | 154 | 1,165 |

The episode counts and the episodes containing a wrong answer at ≥ 0.9 are
in [tally.txt](student-errors/tally.txt).

### The model's own mistakes, by board

**ABM** (tiny board, about 44 × 27 px in a 720p stream, two-card counters
with a pink tens card):
- A clearly printed 7 read as 1: 22 crops in `abm_clean`, 13% of its 7s,
  confidence 0.53–0.78. The teacher makes this mistake on 51 crops. So it
  comes from the data, a 7 a few pixels tall that looks like a 1, not from
  the student's size.
- 5 read as 3: 6 crops.
- 11 read as 1: 3 crops.
- Visible 6, 8 and 9 answered unreadable under glare.

**Butterfly grey:**
- Clean, centred 0s (left points and sets) answered as unreadable: frames
  1,946–2,200 and 3,403.
- 4 read as 1 (frames 3,257–3,261) and 7 read as 1 (3,340–3,347).
- 13 read as 12, sets 2 read as 1, 10 read as 0, 11 read as 1.
- Sets crops that also show the neighbouring points digit read as 4.
- On this board the teacher is better (94.1% vs 93.2%). Its extra correct
  answers are mostly the student's 2→0 (31) and 0→unreadable (25).

**YouTube**, the 15 errors left on frames with a found board:
- `PK1UiwEmrgc`: a 1 read as 10 at 0.91–0.93 for three frames. Haiku
  judged the board there to show 10, with a red set card next to a 0, so
  this may be a label error. Also 11 read as unreadable, and 8 read as 9, 18
  or 0.
- `UofYbd1f5Xw`: 10 read as 16, 14 or 1; 8 read as 6.
- `-6OLhz2Vejs`: one 3 read as unreadable.

### Misplaced crops

The screening found many Butterfly crops sitting low, or zoomed in on the
board. Digits were cut at the bottom edge while the straightened board
showed them clearly. To measure the sensitivity, 4,149 visible real crops
the student reads right were shifted and zoomed. A digit is about 27 px
tall in the 40 × 80 crop.

| Change | Right | Unread | Wrong number |
| --- | ---: | ---: | ---: |
| none | 100% | 0% | 0% |
| down 4 px (0.15 digit heights) | 99.2% | 0.3% | 0.5% |
| down 8 px (0.3) | 76.7% | 3.0% | 20.2% |
| down 12 px (0.45) | 23.8% | 37.9% | 38.3% |
| up 8 px | 89.6% | 1.0% | 9.4% |
| left 8 px | 84.5% | 4.6% | 10.9% |
| right 8 px | 69.7% | 5.7% | 24.6% |
| right 16 px | 4.7% | 69.6% | 25.7% |
| zoom 0.75× | 96.5% | 0.5% | 2.9% |
| zoom 1.25× | 98.8% | 0.7% | 0.5% |
| zoom 1.5× | 79.0% | 3.4% | 17.6% |

The ECC session's replay of the Butterfly video through the phone
pipeline (`phone_crops_test` with `butterfly_layout.json`) shows the same
problem. The 3-digit-height crops take in the central sets card, so the
right points read as 17 and the sets as 10.

Synthetic training crops are jittered by ±0.15 digit heights sideways,
±0.12 vertically and ±12% in size (`crop()` in
[synth_counters.py](../../tool/train/synth_counters.py)). Just beyond that
range, most failures are wrong numbers rather than "unreadable", though
mostly at low confidence.

## The phone pipeline on ABM

The phone benchmark plays the ABM recording through the app with a fixed
board outline ([sim_abm.json](../../.ml/bench/sim_abm.json)). During the
match the livestream framing changes, and in some seconds the board appears
to be held up by someone.

| Phone readings (labelled seconds, 10 a second) | Readings | Right | Share of all phone errors |
| --- | ---: | ---: | ---: |
| Board ≥ 15 px from the fixed outline | 2,898 | 36.2% | 49% |
| Glare stretch (1:36:40–1:56:00), board in place | 2,628 | 69.6% | 21% |
| Board in place, hidden (tracker match < 0.65) | 1,854 | 44.6% | 27% |
| Board in place and visible | 2,736 | 95.1% | 3% |
| All | 10,116 | 62.4% | |

Haiku screened 40 Mac-copy seconds with phone errors. In 38 of them the
crop missed the counter:
- 16: the framing moved;
- 13: the players' own bodies covered it;
- 9: the counter was cut at the crop edge.

Only 2 were misreads of a usable crop, both a 10. On the 164 seconds both
the phone pipeline and the dataset cover, the phone's crops and the
dataset's crops are both right 96% of the time. They line up to within a
pixel and 5% in scale.

On visible seconds outside the glare stretch, the phone's weakest values
are 5 (76% right, mostly unread), 7 (82%, read as 1), 11 (83%) and 3
(92%).

### Bicubic vs bilinear crops

| Set | Bicubic (test set as stored) | Bilinear (phone-style re-cut) |
| --- | ---: | ---: |
| `abm` | 95.04% | 94.43% |
| `yt_-6OLhz2Vejs`, board found | 99.77% | 99.77% |
| `yt_PK1UiwEmrgc`, board found | 99.12% | 99.03% |
| `yt_UofYbd1f5Xw`, board found | 99.08% | 98.85% |

## Confidence

Pooled real crops with a visible board (ABM clean, Butterfly, the YouTube
sets with tracker match ≥ 0.7):

| Answer confidence | Number answers | Actually right |
| --- | ---: | ---: |
| below 0.5 | 374 | 50.5% |
| 0.5–0.7 | 163 | 71.8% |
| 0.7–0.8 | 152 | 85.5% |
| 0.8–0.9 | 264 | 96.2% |
| 0.9–0.95 | 2,770 | 99.5% |
| 0.95 and above | 9,245 | 99.5% |

On hidden counters, confidence does not protect:
- On `PK1UiwEmrgc` frames where the tracker lost the board, 11 wrong numbers
  came with confidence ≥ 0.9.
- Nine occlusion episodes there contain a wrong answer at ≥ 0.9.
- On synthetic unreadable crops the model guesses a number 5.5% (test) and
  6.1% (val) of the time.

The tracker's sure-reading gate has to absorb this.

## Glare check (`washedOut`)

This section covers the committed rule, which marks every flagged crop
unreadable. On `abm` the check flags 70 crops. The model reads 41 of them
right and 5 wrong, so here it drops 41 correct readings to stop 5 wrong
ones. It flags 12 Butterfly crops (all unread anyway) and 0–6 YouTube
crops. On synthetic boards it flags 12–15% of readable crops, which the
model reads right 85–87% of the time.

The ECC session has an uncommitted change (`washedOutTrust` in
`lib/src/vision/counter_crop.dart`) that keeps a flagged reading when the
top number is ≥ 0.9:

| Set | Correct readings dropped (committed → change) | Wrong stopped (committed → change) | Wrong let through by the change |
| --- | --- | --- | ---: |
| `abm` | 41 → 25 | 5 → 4 | 1 |
| synthetic test | 304 → 45 | 29 → 27 | 2 |
| synthetic val | 353 → 60 | 43 → 39 | 4 |

## Synthetic boards: digit size

| Digit height in the camera frame | Readable crops (test) | Right | Unread |
| --- | ---: | ---: | ---: |
| 8–12 px | 292 | 76.0% | 20.9% |
| 12–16 px | 305 | 82.6% | 12.8% |
| 16–24 px | 556 | 93.0% | 4.9% |
| 24 px and more | 1,691 | 97.0% | 1.4% |

One-digit and two-digit values score the same (92.2% vs 92.9%). Most
synthetic errors are readable counters answered as unreadable (150 of 213).

## Student vs teacher

| Dataset | Student errors | Teacher errors | Both | Student only |
| --- | ---: | ---: | ---: | ---: |
| `abm` | 156 | 203 | 139 | 17 |
| `abm_clean` | 84 | 132 | 68 | 16 |
| `butterfly_grey` | 624 | 535 | 490 | 134 |
| `yt_-6OLhz2Vejs` | 17 | 20 | 17 | 0 |
| `yt_PK1UiwEmrgc` | 214 | 235 | 198 | 16 |
| `yt_UofYbd1f5Xw` | 154 | 164 | 147 | 7 |

The two models share most errors, which points to the data rather than
the student's size. Butterfly grey is the only set where the teacher is
clearly better.

## Recommendations

In order of expected effect:

1. **Fix the test sets before comparing models.** Done the same day; see
   [test-sets-v2.md](test-sets-v2.md). On the fixed sets:
   - the deployed student reads 98.93% of 6,350 visible counters right;
   - it answers a number on 56% of 504 hidden counters, 27 of them at
     ≥ 0.9.
2. **Teach "hidden means unreadable".**
   - Add synthetic boards with arms, shirts and heads over the cards,
     labelled unreadable.
   - Take real hidden frames (tracker match < 0.5) from the training
     videos only, also labelled unreadable.

   Confident digits on hidden counters are the errors most likely to reach
   the tracker.
3. **Widen crop-placement jitter in training** to about ±0.3 digit heights
   and 0.75–1.5× scale. Keep the label while the digits stay mostly inside
   the crop. This targets the largest Butterfly cause and covers a slightly
   off calibration on the phone.
4. **Small boards:**
   - Encourage zooming until digits are at least 16–24 px tall in the frame.
   - Add more small-digit training samples of thin-stroke fonts. ABM's 7→1
     and 5→3 sit in the 8–16 px band, where synthetic accuracy is 72–83%.
5. **Make the ABM phone benchmark measure the reader.** Give it an outline
   track (as the Butterfly benchmark has), or score only seconds when the
   board is in place. Today half of its errors come from the fixed outline.
6. **Glare check:** the committed rule discards 8 correct readings on ABM
   for each wrong one it stops. The uncommitted `washedOutTrust` change
   brings that to about 6, and it should be checked on a match other than
   ABM.

## Caveats

- The Haiku verdicts are visual judgements on small, blurry crops.
  Verdicts marked `unsure` were left as they are. The cause shares are
  approximate; the per-dataset numbers are exact.
- The phone figures cover one match. The tracker defaults were tuned on the
  same recording.
- Crops from one match are strongly correlated, so no confidence intervals
  are given.
- The phone run predates the glare check, so its glare-stretch numbers
  show the model without it.

## Reproducing

[student-errors/scripts/](student-errors/scripts/) holds the scripts. They
expect to sit in a working folder with `probs/`, `phonecut/` and `torch/`
outputs next to them:

| Script | What it does |
| --- | --- |
| `eval_tflite.py` | Runs the bundled model on npz sets |
| `eval_torch.py` | Runs a checkpoint on npz sets |
| `analyse.py` | Error breakdowns |
| `panels.py`, `phone_panels.py` | Screening panels |
| `abm_labels.py`, `phone_eval.py` | Phone scoring against the overlay |
| `robustness.py` | Shift and zoom test |
| `tally.py` | Cause tally |

The phone-style re-cuts used `tool/train/colour_counters.py` with
`PHONE=1`, fps 2 for the YouTube sets and minimum match 0.
