# Current student model: RepViT-32

Verified on 5 October 2026 against the committed weights and reader code.

The bundled counter reader is a custom **RepViT-style CNN with width 32**.
It reads one complete flip-card counter from a crop and predicts its number
or that the counter cannot be read. It is the current selected student and
has the highest readable synthetic validation accuracy among the three
students in the archived comparison. This is the evidence behind the
project's current-best selection; no public scoreboard benchmark is recorded.

**Bundled since 17 October 2026:** the same network fine-tuned so that a
counter hidden by a player reads as unreadable
([hidden-counter fine-tune](evaluation/hidden-counter-finetune.md)). The
architecture, size, input and output are unchanged. The table below lists
both the original and the fine-tuned artifacts. The training, distillation
and evaluation sections describe the original student the fine-tune
started from.

## Model identity and artifacts

| Property | Current value |
| --- | --- |
| Architecture metadata | `arch=repvit`, `width=32`, `grey=false` |
| Parameters in the training model | 2,636,129, including unfused branches and batch-normalization parameters |
| Training checkpoint (original) | [student_repvit32.pt](../.ml/models/counters/pod_runs/student_repvit32.pt) |
| Exported student (original) | [student_repvit32_fp16.tflite](../.ml/models/counters/student_repvit32_fp16.tflite) |
| Fine-tuned checkpoint (bundled) | [epoch_3.pt](../.ml/models/counters/ft_hidden_b/epoch_3.pt) |
| Fine-tuned export (bundled) | [student_repvit32_hidden_fp16.tflite](../.ml/models/counters/ft_hidden_b/student_repvit32_hidden_fp16.tflite) |
| Flutter asset | [counter_reader.tflite](../assets/counter_reader.tflite) |
| Export size | 5,336,332 bytes / 5.09 MiB |
| Stored weights | FP16; input and output tensors are FP32 |
| Input | `[4, 40, 80, 3]`, NHWC, raw full-range YUV values 0-255 |
| Output | `[4, 41]`, softmax probabilities |
| Classes | indices 0-39 are counter values; index 40 is unreadable |

The fine-tuned export and the Flutter asset have identical SHA-256
checksums:

```text
b23858ea3166fd0272469ac281b89392ddeea836653a5400cb87ff488b978d78
```

The original export, bundled until 17 October 2026, has this checksum:

```text
bb7ecf4f24dadcb6d17d298ae28bc6b07ced7f21c189f1779a52a49b3d56f65e
```

The original training checkpoint's SHA-256 checksum is:

```text
8c1cc64d76c6cbe3365bb56b7a57b7e8e483aded180d9dfb5b8575a0718c0d57
```

The batch has four crops so the usual two points and two sets counters can
be read in one call. The runtime pads a partial batch with zeros, ignores
the padded outputs, and splits larger lists across calls.

## Architecture

The implementation is [RepViTNet](../tool/train/train_counters.py), inspired
by [RepViT: Revisiting Mobile CNN From ViT Perspective, CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Wang_RepViT_Revisiting_Mobile_CNN_From_ViT_Perspective_CVPR_2024_paper.html).
This repository adapts that approach to small counter crops and uses its
own spatial classifier head.

A 3x3 convolution, batch normalization and Hardswish form the stem. The
four stages are:

| Stage | Spatial size | Channels | RepViT blocks |
| --- | --- | --- | --- |
| 1 | 40x80 | 32 | 2 |
| 2 | 20x40 | 64 | 2 |
| 3 | 10x20 | 128 | 4 |
| 4 | 5x10 | 256 | 2 |

Between stages, a stride-2 depthwise 3x3 convolution reduces the spatial
size, followed by a 1x1 convolution that widens the channels.

Each block contains a depthwise spatial mixer trained with parallel 3x3,
1x1 and identity branches. Alternating blocks apply squeeze-excitation to
scale channels using the whole feature map. A residual channel mixer then
expands channels by 2x with a 1x1 convolution, applies Hardswish, and projects
back to the stage width.

The head projects the final map to 128 channels, flattens the 5x10 map, and
uses a 6,400-to-256-to-41 classifier with Hardswish and training dropout.
Keeping spatial positions helps distinguish two-digit values. Softmax and
input normalization are added by the deployment wrapper.

Before export, `fuse_for_phone` folds the spatial branches and batch
normalization into their convolutions. This removes training-only branches
without intentionally changing the model's outputs.

## Crops and preprocessing

[counter_crop.dart](../lib/src/vision/counter_crop.dart) takes a crop centered
on a calibrated counter: 1.5 digit heights tall and 3 digit heights wide,
resampled to 40x80. Samples outside the board use its nearest edge pixel.
The crop includes room for both digits and some surrounding card context.

The camera board is straightened first. Y, U and V use BT.601 full range;
video-range camera values are stretched to full range. The Dart crop is
stored as three uint8 planes, while the LiteRT adapter packs it into NHWC
FP32 pixels. The exported graph normalizes Y as `Y / 255` and chroma as
`(U - 128) / 128` and `(V - 128) / 128`. Callers must supply raw values rather
than normalizing them a second time. For brightness-only frames, U and V
are set to 128.

The model uses no sequence history. Its outputs are per-crop probabilities;
the tracker provides the history and score rules separately.

## Recorded training and distillation

The [archived student log](evaluation/student-training.txt) records:

- CUDA training of RepVGG-24, RepViT-24 and RepViT-32 on shared batches.
- 1,125,125 training entries, including 376,498 labeled unreadable.
- 12,805 real training counters, each included three times in that total.
- 17,163 validation crops: 11,046 readable and 6,117 unreadable.
- Six reported epochs; RepViT-32's best validation epoch was epoch 6.

[synth_counters.py](../tool/train/synth_counters.py) generates whole boards,
simulates camera viewing and damage, straightens them, then crops the
counters. Variations include fonts, card colours, two-digit numbers,
perspective, inaccurate outlines, scale, glare, exposure, occlusion, blur,
noise and compression. [synth_boards.py](../tool/train/synth_boards.py) splits
fonts by a stable hash of the family name, so synthetic validation and test
fonts differ from training fonts.

The trainer adds brightness gain and offset, saturation variation, and
20% colour dropout. A crop presented without colour still has brightness
information, which is why the deployed student can also read grey frames.

The archived teacher checkpoint is
[teacher.pt](../.ml/models/counters/pod_runs/teacher.pt), a width-64 ResNet
with a ResNet-18 block layout and 11,189,865 parameters. The
[teacher log](evaluation/teacher-training.txt) records 736,490 training
entries and 4,034 real counters repeated three times. Students therefore
had more real training examples than this teacher run; their results do not
isolate the effect of distillation alone.

[train_counters.py](../tool/train/train_counters.py) supports teacher
distillation through `--teacher`. With that option, the loss combines
cross-entropy with label smoothing 0.05 and KL divergence from the teacher's
softened probabilities. The defaults are `alpha=0.7` and `temperature=3`:

```text
loss = (1 - alpha) * cross_entropy
     + alpha * temperature^2 * KL(teacher || student)
```

The optimizer is AdamW with weight decay `5e-4`. The default learning rate
is `3e-3`; epoch-based runs use OneCycleLR and `--hours` runs use a clock-based
warmup and cosine schedule. CUDA uses BF16 autocast. Best checkpoints are
selected by accuracy on readable synthetic validation crops. Test data is
scored after that selection.

The original full command line was not preserved. Checkpoints contain
architecture, width, grey-mode and model state, but no optimizer settings,
teacher path, dataset hashes or training arguments. The settings above
describe the current trainer's defaults and supported recipe; historical
command-line overrides cannot all be established from the logs.

## Recorded evaluation

These tables summarize the original PyTorch checkpoints' results from the
[student log](evaluation/student-training.txt), using no confidence cutoff.
They measure correctly classified crops divided by **all readable crops**.
A readable crop predicted as unreadable counts against accuracy.

| Student | Training parameters | Synthetic validation | Synthetic test |
| --- | --- | --- | --- |
| RepVGG-24 | 3,204,233 | 89.71% | 89.54% |
| RepViT-24 | 2,216,661 | 90.47% | 90.54% |
| **RepViT-32** | **2,636,129** | **91.25%** | **90.91%** |

Synthetic test results cover 11,424 readable and 5,607 unreadable crops.

| Real test dataset | Readable crops | RepVGG-24 | RepViT-24 | RepViT-32 |
| --- | --- | --- | --- | --- |
| `abm.npz` | 3,145 | 93.48% | 94.47% | 95.01% |
| `butterfly_grey.npz` | 9,120 | 93.82% | 93.49% | 93.16% |
| `yt_-6OLhz2Vejs.npz` | 464 | 96.12% | 96.12% | 96.34% |
| `yt_PK1UiwEmrgc.npz` | 1,966 | 88.50% | 89.06% | 89.11% |
| `yt_UofYbd1f5Xw.npz` | 640 | 74.06% | 74.53% | 75.94% |

RepViT-32 leads on synthetic validation and test and four of the five real
datasets shown. RepVGG-24 leads on the grey Butterfly dataset. RepViT-32's
small gain over RepViT-24 on synthetic test does not establish a universal
advantage across boards.

Confidence cutoffs trade coverage for fewer wrong readings. For RepViT-32
on the ABM crops:

| Minimum probability for an accepted number | Correct | Wrong | Not read |
| --- | --- | --- | --- |
| 0.0 | 95.01% | 3.31% | 1.69% |
| 0.7 | 93.80% | 2.45% | 3.75% |
| 0.9 | 90.17% | 1.65% | 8.17% |

All three percentages use the full readable-crop count as their denominator.
The log also reports the share of truly unreadable synthetic crops guessed
as a number. At cutoff 0.0, RepViT-32 guesses on 5.77% of unreadable validation
crops and 5.97% of unreadable test crops. Softmax confidence alone therefore
does not reliably identify every unreadable counter.

These are historical crop metrics. They are separate from the deployed
FP16 model's accuracy and from event-level match accuracy, latency or
false-update counts after tracking.

## Export and use

[export_tflite.py](../tool/train/export_tflite.py) loads the checkpoint,
fuses branches and batch normalization, adds raw-YUV normalization and
softmax, converts through Google's LiteRT-Torch, and stores weights in FP16.
The conversion environment is separate from the training environment;
the exporter docstring gives its setup.

From the repository root, with the converter environment prepared:

```bash
.ml/tflite-venv/bin/python tool/train/export_tflite.py \
  .ml/models/counters/pod_runs/student_repvit32.pt \
  .ml/models/counters/student_repvit32_fp16.tflite \
  --precision fp16 --batch 4
```

Add `--check '.ml/counters/real_test/*.npz'` when those evaluation crops are
available. The exporter compares probabilities with PyTorch and reports
CPU timing; inspect its reported differences before replacing the asset.
After validating an export, copy it to `assets/counter_reader.tflite`.
Different converter versions may produce different bytes from the same
checkpoint, so the recorded checksum identifies the committed export.

Enable the bundled model in asynchronous Flutter setup:

```dart
final bytes = await ScoreboardScannerController.loadCounterReader();
if (bytes == null) {
  throw StateError('The bundled counter model could not be loaded');
}
final controller = ScoreboardScannerController(
  config: ScannerConfig(counterModel: bytes),
);
```

Flutter's binding must already be initialized. The plain `ScannerConfig()`
does not load the asset automatically. The example app loads it by default.

[board_reader_worker.dart](../lib/src/scanner/board_reader_worker.dart)
creates the model in a background isolate. LiteRT requests Metal on iOS and
Apple Silicon Macs or OpenCL on Android, with an XNNPACK CPU fallback.
FP16 weight storage is separate from the optional `gpuFp16` setting for
reduced-precision GPU computation, which defaults to false. The plain-Dart
`CounterNet` format is for VGG/RepVGG networks; it cannot represent this
RepViT student. If LiteRT cannot load, the worker falls back to the digit
reader rather than evaluating RepViT in plain Dart.

The worker overrides washed-out counter crops with the unreadable class
unless the student gives one number a probability of at least 0.9
(`washedOutTrust`, chosen on synthetic validation crops).
`ScoreTracker` then combines the remaining probabilities with legal score
transitions and confirmation rules. The scanner can also reduce camera
exposure when glare persists.

## Training a replacement

Training files are NPZ arrays with `x` as uint8 `[N, 3, 40, 80]` and `y` as
class labels 0-40. Large datasets, downloaded videos and local environments
are excluded from Git. The committed weights and logs are available after
cloning, but the full training datasets are not.

This is an example recipe for a new student using the archived teacher,
with explicit settings. It is not an exact replay of the historical run:

```bash
python tool/train/train_counters.py .ml/models/counters/new_student_repvit32.pt \
  --arch repvit --width 32 \
  --train '.ml/counters/train_*.npz' \
  --val .ml/counters/val.npz \
  --test '.ml/counters/test.npz,.ml/counters/real_test/*.npz' \
  --real-train '.ml/counters/real_train/*.npz,.ml/counters/real_train_extra/*.npz' \
  --real-weight 3 \
  --teacher .ml/models/counters/pod_runs/teacher.pt \
  --epochs 6 --batch 1024 --lr 3e-3 --alpha 0.7 --temperature 3
```

Use a Python environment with the trainer/generator dependencies installed
(PyTorch, NumPy, OpenCV and Pillow), and provide the referenced datasets.
To compare students on the same batches, use
`--width repvgg:24,repvit:24,repvit:32` and an output filename ending in `.pt`;
the trainer appends architecture and width to each output name.
[run_gpu.sh](../tool/train/run_gpu.sh) is an earlier RepVGG training example;
its student commands do not reproduce the current RepViT run.

## Verification and limitations

On 5 October 2026, the checkpoint was loaded into the current RepViTNet,
its metadata and parameter count were checked, and the actual bundled
LiteRT tensor shapes and identical export/asset checksums were verified.
An additional comparison of the checkpoint, fused network and bundled
FP16 model on 64 seeded random crops is recorded in
[model-verification.txt](evaluation/model-verification.txt). This checks
conversion consistency on those inputs; it does not measure real-board
accuracy.

The existing Flutter tests include LiteRT fixture comparisons, background
isolate execution, YUV handling and the bundled reader on real frame
fixtures. Recheck with `flutter test` when changing weights or runtime code.

The current evidence has these limits:

- Values above 39 have no number class. The tracker also caps point values
  to the model's supported range.
- Correct counter locations still depend on calibration and layout detection.
- Glare, occlusion and unseen board styles can produce confident wrong
  numbers; separate glare handling and temporal confirmation remain necessary.
- Multiple crops from a match may be correlated. The saved logs do not provide
  a full dataset manifest, match-level separation audit or confidence intervals.
- The logs contain no comparative on-device latency for these three students
  and no complete FP16 evaluation on the archived crop datasets. The synthetic
  validation result supports the model selection; hardware speed needs its
  own benchmark.
- Exact retraining requires the original datasets and arguments, which are
  not fully archived. Keep dataset hashes, training arguments, converter
  versions and event-level benchmarks with the next model release.
