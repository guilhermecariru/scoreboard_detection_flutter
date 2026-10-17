# scoreboard_detection

Flutter package that reads a table tennis **flip-card scoreboard** through the
phone camera and emits **validated** score changes in real time, with the
detection delay attached to every change.

The phone sits on a tripod facing the board. The user zooms and drags the
four corners of an outline onto the board once; from then on the plugin reads
the points (and set counters, if the board has them) about 10 times per
second.

## How it works

```
camera frame (YUV) ─► crop and straighten the board, preserving colour
                  ─► use the calibrated BoardLayout to crop each counter
                  ─► RepViT-32 student: probabilities for 0-39 or unreadable
                  ─► ScoreTracker: accumulate evidence and confirm score changes
                  ─► ScoreEvent ─► controller.events stream + sinks (HTTP POST)
```

The current counter model is **RepViT width 32**, with 2,636,129 training
parameters and a **5.09 MiB FP16-weight LiteRT model**. It has the highest
readable synthetic validation accuracy among the three students in the
recorded comparison: **91.25%**, with **90.91%** on the synthetic test set.
These are per-counter crop results; confirmed match scores also depend on
calibration, glare handling and tracking over time.

Since 17 October 2026 the bundled weights are this student fine-tuned to
answer "unreadable" when a player hides a counter. On the real held-out
boards ([test sets v2](docs/evaluation/test-sets-v2.md)) it answers
unreadable on 94.8% of hidden counters (44.0% before) and reads 98.52% of
visible counters right (98.93% before). See
[the fine-tune](docs/evaluation/hidden-counter-finetune.md).

See the [current student model documentation](docs/current-student-model.md)
for the architecture, checkpoints, training and distillation recipe,
comparisons on real boards, export commands and limitations. The original
[student results](docs/evaluation/student-training.txt) and
[teacher results](docs/evaluation/teacher-training.txt) are included.

**Reading counters.** During setup, the digit reader finds the counters and
their positions. During scanning, the board inside the outline is
straightened using the camera's field of view
(`ScannerConfig.cameraFieldOfView`). Each counter becomes a 40x80 crop with
Y, U and V channels. The student reads the whole number, including two-digit
point scores, and returns probabilities for 0-39 and an unreadable class.
Frames without colour use neutral U and V channels. A separate glare check
marks washed-out crops unreadable unless the student gives one number a
probability of at least 0.9, and the scanner can lower exposure when glare
persists.

The reader runs in a background Dart isolate through `flutter_litert`'s
native LiteRT library. It requests Metal on iOS and Apple Silicon Macs, or
OpenCL on Android, and falls back to XNNPACK on the CPU when a GPU delegate
cannot run the model. Inference time depends on the device and selected
backend.

**Tracking.** `ScoreTracker` combines all counter probabilities with legal
score transitions over time. The most likely board must reach a probability
of at least 0.999 and remain supported by readable frames for the
confirmation period (1 second by default). Corrections wait 3 seconds,
because a misread digit looks exactly like one. Jumps that play could
explain wait 1 second; less plausible jumps, such as sets changing mid-set
or a point that also mirrors the cards, wait 8 seconds. Jumps, corrections
and any change back to the previous score within 20 seconds also need
consistent, confident readings. An unreadable stretch contributes no direct
reading of that counter. The settings are in `TrackerConfig`.

**Unconfirmed scores.** A confirmed score stays until the next change, but
the tracker keeps checking it against the board. It is marked uncertain
when fewer than 10% of the last 15 seconds' frames that read every counter
agree with it: the board shows something else. A board that cannot be seen
leaves the mark as it was. The scanner then shows the score in amber,
`controller.scoreUncertain` is true, and the sinks get a `status` event;
another follows when the board shows the score again. On a phone recording
of a real match, the mark covered 92% of the time a wrong score was on
screen and 7% of the time a right one was, with 32 `status` events in the
hour.

**Digit reader fallback.** Without `ScannerConfig.counterModel`, scanning
uses the bundled digit-network ensemble and `ScoreValidator`. Setting
`useDigitNetwork: false` selects the font-template reader, which can also
learn a board's digit shapes from confirmed scores. If a counter model fails
to load in the worker, it falls back to reading individual digits.

The digit-only validator uses these defaults:

| Change | Needs |
| --- | --- |
| point (one side +1, set not yet won) | 1 s, at least 3 frames |
| set end (points reset to 0-0 after a won set, sets counter may go up at the same time or separately) | 1 s, at least 3 frames |
| side swap (cards mirrored when players change ends) | 1 s, at least 3 frames |
| correction (one side −1) | 1 s, at least 5 frames |
| anything else, e.g. 1-3 → 5-3 | must stay on the board for 3 s, then sent as `resync` |

A single misread frame doesn't reset a change that the digit-only validator
is confirming. Reading the old score again does. Its thresholds are in
`ValidatorConfig`; the counter tracker also has `TrackerConfig` settings.

**Sets.** The board's small counters for sets won (the official rules call
them "games") are read and validated with the points. A set counter always
holds one digit, so two set cards side by side are never read as "03". By
default Start stays disabled until both set counters are found; pass
`ScannerConfig(requireSets: false)` for boards that only show points.

**Players vs. board sides.** Scores are reported per board side (`left` /
`right`, as the camera sees them) and per player (`A` = whoever was on the
left when scanning started). Mirrored cards are detected and update
`playerAOnLeft`.

**Latency.** Every event carries:

- `changedAfter`: the last frame that didn't show the new score yet.
- `firstSeenAt`: the first frame that showed it.
- `estimatedChangeAt`: halfway between the two.
- `confirmedAt`: when the change was accepted.
- `estimatedLatencyMs`: `confirmedAt − estimatedChangeAt`, measured on the phone.

The HTTP sink adds `sentAt` and `lastRoundTripMs`. The server can compute
end-to-end delay as `receivedAt − estimatedChangeAt` when both clocks are
NTP-synced.

## Using it in a Flutter app

```yaml
dependencies:
  scoreboard_detection:
    git: https://github.com/guilhermecariru/scoreboard_detection_flutter.git
```

```dart
// In your asynchronous setup, after Flutter's binding is initialized.
final counterModel = await ScoreboardScannerController.loadCounterReader();
if (counterModel == null) {
  throw StateError('The bundled counter model could not be loaded');
}
final controller = ScoreboardScannerController(
  config: ScannerConfig(counterModel: counterModel),
  sinks: [HttpScoreSink(endpoint: Uri.parse('https://api.example.com/score'))],
  calibration: savedCalibration, // optional, from controller.calibration.toJson()
);
controller.events.listen((event) => print(event.toJson()));

// Full-screen: camera, outline, setup tutorial, score panel.
ScoreboardScanner(
  controller: controller,
  showTutorial: !userHasSeenTutorial,
  onTutorialClosed: () => markTutorialSeen(),
);

// Later
controller.dispose();
```

Load and pass the model bytes to enable the current student.
`ScannerConfig()` alone selects the digit-only path. The example app loads
the student by default; its Debug settings can switch to the digit reader.

Implement `ScoreSink` to send events somewhere else (a WebSocket, your own
state management). Only score events are ever sent.

**Language.** English or European Portuguese, following the phone's language
by default. Pass `language: ScannerLanguage.portuguese` to choose one; the
PT/EN switch in the scanner reports changes through `onLanguageChanged`.

**Troubleshooting a new board.** `controller.diagnostics` streams what the
reader sees (the straightened board as PNG, the digits found). Nothing is
produced unless the host app listens, and nothing is ever uploaded by the
package.

### Platform setup in the host app

**iOS** (`Info.plist`): add `NSCameraUsageDescription`. To POST over plain
HTTP to a local server you also need `NSLocalNetworkUsageDescription` and
`NSAppTransportSecurity` → `NSAllowsLocalNetworking`. The minimum iOS version
is 15.

**Android** (`AndroidManifest.xml`): add the `CAMERA` and `INTERNET`
permissions. For a plain-HTTP endpoint, also set
`android:usesCleartextTraffic="true"`.

## HTTP payload

`POST <endpoint>`, `content-type: application/json`:

```json
{
  "sequence": 12,
  "type": "point",
  "side": "left",
  "mirrored": false,
  "board": {"left": {"points": 5, "sets": 1}, "right": {"points": 3, "sets": 0}},
  "previousBoard": {"left": {"points": 4, "sets": 1}, "right": {"points": 3, "sets": 0}},
  "players": {"A": {"points": 5, "sets": 1}, "B": {"points": 3, "sets": 0}},
  "playerAOnLeft": true,
  "confidence": 0.93,
  "uncertain": false,
  "reverts": null,
  "timing": {
    "changedAfter": "2026-10-03T12:00:00.000Z",
    "firstSeenAt": "2026-10-03T12:00:00.100Z",
    "estimatedChangeAt": "2026-10-03T12:00:00.050Z",
    "confirmedAt": "2026-10-03T12:00:01.100Z",
    "estimatedLatencyMs": 1050,
    "confirmationMs": 1000,
    "framesConfirmed": 10
  },
  "sessionId": "9f2c4e1a7b3d5f60",
  "sentAt": "2026-10-03T12:00:00.402Z",
  "lastRoundTripMs": 41
}
```

`type` is one of `sync`, `point`, `correction`, `setEnd`, `setsUpdate`,
`sideSwap`, `resync`, `status`. `sets` is `null` for boards without set
counters. Every event carries the full board, so a server that only keeps
the latest state can ignore `type`.

- `confidence` is how clearly the confirming frames showed the new score:
  with the counter reader, the share of them that read every counter
  surely (probability 0.8 or more); with the digit reader, the lowest
  recognition confidence.
- `uncertain` is true while the board no longer confirms the score (see
  *Unconfirmed scores*). A `status` event repeats the board when only this
  flag changes; its `confidence` is the share of recent frames that agree
  with the score.
- `reverts` is the `sequence` of an earlier change this one undoes: the
  board went back to the score before it within 20 seconds, so that point
  (or correction) did not stand. A server that counts points should drop
  it. It is `null` otherwise.

Requests are sent in order. If one fails while a newer event is already
waiting, the failed one is dropped.

## Development

```bash
flutter test                       # validator, reader on real board images, angled views, HTTP sink
dart tool/score_server.dart        # test API on :8080, live page at http://<mac-ip>:8080/
cd example && flutter run          # demo app (set the endpoint to the server above)
```

Real board images used as tests live in `test/fixtures/`, including frames
from a real match on a Butterfly board (`butterfly_game_*`), filmed from the
stands at 8-10x zoom.

Status: tested on iOS (iPhone 14) with a JOOLA board at home and frames
from a Butterfly board at a match. Android shares all the
code but hasn't been run on a device yet.
