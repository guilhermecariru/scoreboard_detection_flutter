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
camera frame (YUV) ─► crop the brightness plane to the board
                  ─► undo perspective, using the camera's field of view (warp.dart)
                  ─► find digit-shaped blobs, identify each digit (vision/)
                  ─► assign digits to the board's counters (BoardLayout)
                  ─► ScoreValidator: legal steps only, stable for 1 second
                  ─► ScoreEvent ─► controller.events stream + sinks (HTTP POST)
```

Everything runs in Dart, about 20-30 ms per frame on an iPhone 14, and
behaves the same on iOS and Android. There is no native code and no text
recognition engine.

**Reading digits.** The board inside the outline is straightened to its real
proportions. When it's filmed from the side, its true width is recovered
from the perspective and the camera's field of view
(`ScannerConfig.cameraFieldOfView`). In tests, boards read reliably up to 60°
off-axis with a loosely placed outline, and up to 70° when the corners are
exact.

Every frame is read in both colour schemes, light digits on dark cards and
dark digits on light cards, and each counter keeps the scheme it uses. Boards
mix them: a Butterfly board has white points on blue and red sets on white
cards. Shapes that are not digits are rejected before matching: blank cards
(a rectangle with a digit cut out of it), the letters of logos like
"BUTTERFLY" (three or more same-height shapes in a tight row), the edges of
card stacks, and time-out "T" cards, which have their own reference class.

Each digit is matched against reference shapes from 265 fonts
(`tool/render_font_digits.swift`, `tool/build_digit_templates.dart`). Every
confirmed score also teaches the reader that board's own digit shapes.

**Validation.** A new score is accepted only if it is one legal step from the
current score and the reading stays the same for **1 second**
(`ValidatorConfig.confirmAfter`):

| Change | Needs |
| --- | --- |
| point (one side +1, set not yet won) | 1 s, at least 3 frames |
| set end (points reset to 0-0 after a won set, sets counter may go up at the same time or separately) | 1 s, at least 3 frames |
| side swap (cards mirrored when players change ends) | 1 s, at least 3 frames |
| correction (one side −1) | 1 s, at least 5 frames |
| anything else, e.g. 1-3 → 5-3 | must stay on the board for 3 s, then sent as `resync` |

A single misread frame doesn't reset a change that is being confirmed. Reading
the old score again does. Frames where a counter can't be read (a hand in
front of the cards, a card mid-flip) are skipped. All thresholds are in
`ValidatorConfig`.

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
final controller = ScoreboardScannerController(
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
`sideSwap`, `resync`. `sets` is `null` for boards without set counters.
Every event carries the full board, so a server that only keeps the latest
state can ignore `type`. Requests are sent in order. If one fails while a
newer event is already waiting, the failed one is dropped.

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
