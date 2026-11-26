# Synthetic counter dataset v2

The second synthetic dataset for the counter reader, made by
[synth_v2.py](../tool/train/synth_v2.py). It keeps the first generator's
crop format, font split and phone-exact straightening and cropping, and
adds many more kinds of board, colour, light and things in the way.
The first generator ([synth_counters.py](../tool/train/synth_counters.py)
with [synth_boards.py](../tool/train/synth_boards.py)) is unchanged, so
the data behind the current student can still be remade.

## What is in it

| | First generator (v1) | v2 |
| --- | --- | --- |
| Board families | flip cards | flip cards, one flap per digit, hanging number plates, number drums, 7-segment LED, LCD, dot-matrix LED, screens, handwriting on white and chalk boards, magnetic numbers, and v1's boards as they were |
| Layouts | 5 | 9 (points and sets side by side as on table-top boards, sets outside, sets above or below, players above each other, team boards, ...), plus the bar cards hang from, labels under the cards (HOME, GUEST, names), logos |
| Colours | 10 real schemes, random colours | 40 real schemes, 6 palette generators (neutral, random, harmonic, colour-only contrast, neon, pastel), 7 light colours |
| Cards and digits | rings, card edges, printed outline, tilt; plain font digits | 7 card fills (gradients, two-tone, texture, metal, wood), 3 borders, rings, spirals and punched holes, stacked cards, split line, drop shadows, rounded corners, gloss; digits outlined, shadowed, extruded, stencilled, slanted, bolder or lighter; LED ghost segments, glow and single-LED segments; leading zeros |
| In the way | heads and bodies (ellipses), arms, striped shirts | umpires' hands on the cards (5 poses, 11 skin tones, sleeves, their shadow, motion blur), cards caught mid-flip, hands in front of the camera, heads with hair, bodies with stripes and shirt numbers, arms, rackets, balls, towels, see-through bottles, the net, barriers, the picture's edge |
| Light | hot spots, a card turned white, exposure, contrast, gradients | also fluorescent tubes, windows and LED panels mirrored in glossy surfaces, sheen, haze, lens flare, blooming, hard and soft shadows, flicker bands, low light, overexposure, vignetting; each board clean, ordinary or harsh |
| Camera | blur, horizontal or vertical shake, noise, JPEG | also defocus, shake in any direction, chromatic aberration, digital zoom, colour noise, noise reduction, sharpening, saturation, JPEG twice (streams), video range (iOS), the outline and the layout further off now and then |
| Numbers | points 0-30, sets 0-4 | points 0-39 (31-39 rarely), sets 0-9 (5-9 rarely) |
| Unreadable because | covered, no contrast | covered, no contrast, shape lost, partly outside the crop, mid-flip, drum mid-turn, not a counter (decoy), blank card |

Kinds of things in the way went from 3 to 13, board families from 1 to
11, kinds of light from 4 to 17, camera effects from 4 to 15, colour
schemes from 10 to 40 (plus generators).

## Labels

A crop gets the number on its counter only if a person could read every
digit (`digit_metrics`, `verdict`):

- covered: at most 25% of each digit's ink is hidden (`HIDDEN_LIMIT`);
- contrast: the ink stands out from its own card, measured close round
  the digit with medians, at least 0.6 times what v1's rule asked
  (`CONTRAST_LIMIT`);
- shape: the digit's shape is still there, a correlation of at least 0.3
  with its ink after removing slow light changes (`SHAPE_LIMIT`);
- size: the counter's digits are at least 7 pixels tall in the camera
  (`MIN_DIGIT_PX`);
- each digit at least 90% inside the crop.

Mid-flip cards, drums mid-turn, blank cards and decoys are unreadable.
About 35% of crops are unreadable, as in v1.

Each crop records its measurements, so labels can be redrawn with other
limits without generating again: `synth_v2.relabel()`, or
`train_counters.py --relabel hidden,contrast,shape[,smallest px]`.

The limits come from blind readings by Sonnet 5.5 agents, who read crops
sampled around the limits without seeing their labels:

- Round 1 (208 crops; two readers agreed on 97% of the 64 both read):
  below a shape of 0.3 they read none; above it about a third of the
  borderline crops, and 85% of crops with a shape above 0.75. Their only
  misreads were sets counters with a neighbouring counter in the crop.
- Round 2, after the contrast measure became local (96 crops; the two
  readers agreed on all of them): below a contrast of 0.6 they read none;
  from 0.6 up about a quarter to two fifths, with no step at 1.0, so the
  limit went from 1.0 to 0.6.

- In round 1 the readers read none of the crops with digits under 8
  camera pixels, hence the size limit (v1 drew digits from 7 pixels).

These readers are weaker than a trained network on small digits, so the
limits sit where they stop reading anything, not where they read
everything.

## How diverse it is

Measured with [dataset_diversity.py](../tool/train/dataset_diversity.py)
on 3,000 crops of each (v1: its first four training shards here; v2: one
1,000-board shard), Vendi scores with a Gaussian kernel of the same width
for both:

| Score | v1 | v2 | v2 / v1 |
| --- | --- | --- | --- |
| Effective number of crops, edge structure | 18.2 | 18.7 | 1.03 |
| Effective number of crops, colour | 5.9 | 5.1 | 0.86 |
| Effective number of crops, pixels | 9.1 | 7.6 | 0.84 |
| Effective number of crops, teacher features | 9.3 | 9.5 | 1.02 |
| Looks per number, teacher features | 2.18 | 3.17 | 1.46 |
| Real crops covered, teacher features | 11.1% | 12.4% | 1.12 |
| Numbers present | 31 | 40 | |

So v2 has about four times as many kinds of board, light, camera effect
and thing in the way (the table above), and ten times the crops, but by
these scores a sample of v2 is about as spread out as one of v1, and less
in colour: v1 painted every card, digit and wall a random colour, while
v2 also draws real boards' colour schemes. The teacher sees half as many
again different looks of each number in v2, and v2 reaches a little more
of what real boards look like. Whether that helps the reader on real
boards is for training to show.

## Files

Shards are NPZ files compressed with bzip2 (`np.load` reads them as any
NPZ):

| Array | Meaning |
| --- | --- |
| `x` | uint8 `[N, 3, 40, 80]`: Y, U, V crops, as `counterCropYuv` cuts them |
| `y` | 0-39, or 40 = unreadable |
| `value` | the number on the counter (-1 for decoys) |
| `role` | 0 points, 1 sets |
| `digit_px` | the points digits' height in camera pixels (as in v1) |
| `counter_px` | this counter's digits' height in camera pixels |
| `family` | index into `synth_v2.FAMILIES` |
| `flags` | bits of `synth_v2.FLAGS`: what was in the way, the light, the camera |
| `why` | index into `synth_v2.WHY`: why a crop is unreadable (0: readable) |
| `hidden`, `contrast`, `shape` | the worst digit's measurements |

Each split has a `<split>_manifest.json` with the generator's SHA-256,
the seeds and each shard's crop count and SHA-256.

## The dataset as made

Made 16-18 October 2026 on the 8-core Mac, in `.ml/counters/v2`:

| Split | Shards | Crops | Size | Unreadable |
| --- | --- | --- | --- | --- |
| train | 1,566 | 10,866,781 (10.0 x v1's 1,086,710) | 32.9 GB | 35.6% |
| val | 30 | 52,067 (v1: 17,163) | 0.16 GB | 35.3% |
| test | 30 | 51,825 (v1: 17,031) | 0.16 GB | 35.5% |

All 40 numbers are present in every split (points 31-39 are about 3% of
readable crops). Training crops by family: flip 27.9%, flaps 10.3%,
legacy 13.1%, seg7 9.6%, handwritten 7.8%, screen 7.2%, plates 6.2%, drum
5.2%, lcd 4.3%, dots 4.3%, magnets 4.2%. Unreadable because: too small
13.5%, contrast 7.5%, covered 6.7%, shape 4.4%, mid-flip 1.3%, decoy
1.2%, drum mid-turn 0.5%, blank 0.4%, outside 0.1%.

The training manifest lists two code versions: shards 0-115 were made
before a fix for cards caught exactly edge-on mid-flip (a singular warp
that could leave garbage in an image; such crops are labelled unreadable
anyway); the rest after.

## Making it

```bash
python tool/train/gen_counters.py .ml/counters/v2 val 15000 4 500 --gen synth_v2.py --nice 15
python tool/train/gen_counters.py .ml/counters/v2 test 15000 4 500 --gen synth_v2.py --nice 15
python tool/train/gen_counters.py .ml/counters/v2 train 3132000 4 2000 --gen synth_v2.py --nice 15
```

Shards already there are kept, so a stopped run continues where it was.
One core makes about 50 crops a second (about 60 core-hours for the
training set); a crop takes about 2.9 kB on disk (about 32 GB for the
training set). [gen_v2.sh](../tool/train/gen_v2.sh) runs all three
splits with two workers (the Mac has 8 GB), at low priority, and stops starting shards
when the disk has less than 12 GB free.

## Training on it

The training set is about 105 GB uncompressed, too big to hold in
memory; `--stream` reads the shards a group at a time:

```bash
python tool/train/train_counters.py .ml/models/counters/v2_student.pt \
  --arch repvit --width 32 \
  --train '.ml/counters/v2/train_*.npz' --stream 40 \
  --val '.ml/counters/v2/val_*.npz' \
  --test '.ml/counters/v2/test_*.npz,.ml/counters/real_test/*.npz' \
  --real-train '.ml/counters/real_train/*.npz,.ml/counters/real_train_extra/*.npz' \
  --teacher .ml/models/counters/pod_runs/teacher.pt --hours 10 --batch 1024
```

Real held-out boards stay the measure that counts: adopt a model trained
on v2 only if it beats the current student on `real_test`.
