// Times the board reader on the phone itself, in profile mode, the way the
// scanner uses it: while setting up (every shape, both colour schemes) and
// while scanning (the counters' scheme, shapes at the counters only), with
// the network and with the font templates, and through the background
// reader isolate the app uses. From example/:
//
//   dart run ../tool/embed_fixtures.dart
//   flutter build ios --profile -t benchmark/reader_speed.dart
//   (install and open the app; it shows the timings when done)
//   xcrun devicectl device copy from --device <id> \
//     --domain-type appDataContainer \
//     --domain-identifier com.koisys.scoreboardDetectionExample \
//     --source Documents/reader_speed.json --destination reader_speed.json
//
// Reinstall the normal app afterwards.

import 'dart:convert';
import 'dart:io';
import 'dart:isolate';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:path_provider/path_provider.dart';
import 'package:scoreboard_detection/scoreboard_detection.dart';
import 'package:scoreboard_detection/src/recognition/luma_crop.dart';
import 'package:scoreboard_detection/src/scanner/board_reader_worker.dart';
import 'package:scoreboard_detection/src/vision/digit_reader.dart';
import 'package:scoreboard_detection/src/vision/gray_image.dart';
import 'package:scoreboard_detection/src/vision/warp.dart';

import 'fixtures.g.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const _Message('Timing the board reader...'));
  // Timed off the main thread, as in the app.
  final results = await Isolate.run(_timeReaders);
  results.addAll(await _timeWorker());
  final text = const JsonEncoder.withIndent('  ').convert(results);
  final dir = await getApplicationDocumentsDirectory();
  await File('${dir.path}/reader_speed.json').writeAsString(text);
  runApp(_Message('Done.\n\n$text'));
}

class _Message extends StatelessWidget {
  const _Message(this.text);

  final String text;

  @override
  Widget build(BuildContext context) => MaterialApp(
    home: Scaffold(
      body: SafeArea(
        child: SingleChildScrollView(
          padding: const EdgeInsets.all(16),
          child: Text(text),
        ),
      ),
    ),
  );
}

Future<Map<String, Object>> _timeWorker() async {
  final results = <String, Object>{};
  final boards = _boards();
  const rounds = 10;
  // The app's path: straighten and read on the background isolate.
  final worker = await BoardReaderWorker.start();
  final requests = [
    for (final b in boards)
      (
        BoardReadRequest(
          crop: LumaCrop(
            bytes: b.pixels,
            width: b.width,
            height: b.height,
            origin: Offset.zero,
          ),
          corners: [
            Offset.zero,
            Offset(b.width.toDouble(), 0),
            Offset(b.width.toDouble(), b.height.toDouble()),
            Offset(0, b.height.toDouble()),
          ],
          camera: CameraIntrinsics.fromFieldOfView(
            width: b.width,
            height: b.height,
            horizontalFovDegrees: 63,
          ),
        ),
        b,
      ),
  ];
  // Each board's layout, as found while setting up.
  final layouts = <GrayImage, BoardLayout?>{};
  for (final (request, board) in requests) {
    final found = await worker.read(request);
    layouts[board] = BoardLayout.detect([
      for (final g in found.digits.glyphs) g.observation,
    ], found.digits.aspectRatio);
  }
  for (final setup in [true, false]) {
    final watch = Stopwatch();
    var n = 0;
    for (var r = 0; r < rounds + 1; r++) {
      for (final (request, board) in requests) {
        final layout = setup ? null : layouts[board];
        if (!setup && layout == null) continue;
        final req = BoardReadRequest(
          crop: request.crop,
          corners: request.corners,
          camera: request.camera,
          layout: layout,
        );
        if (r > 0) watch.start();
        await worker.read(req);
        watch.stop();
        if (r > 0) n++;
      }
    }
    results['network on background isolate: ${setup ? 'setting up' : 'scanning'}, '
            'ms per frame (round trip)'] =
        watch.elapsedMicroseconds / 1000 / n;
  }
  worker.dispose();
  return results;
}

List<GrayImage> _boards() => [
  for (final data in fixtures.values)
    GrayImage.fromPgm(Uint8List.fromList(base64.decode(data))),
];

Map<String, Object> _timeReaders() {
  final boards = _boards();
  const rounds = 10;
  final results = <String, Object>{};

  double msPerFrame(void Function(GrayImage board) read) {
    for (final b in boards) {
      read(b); // warm up
    }
    final watch = Stopwatch()..start();
    for (var r = 0; r < rounds; r++) {
      for (final b in boards) {
        read(b);
      }
    }
    return watch.elapsedMicroseconds / 1000 / (rounds * boards.length);
  }

  for (final (name, reader) in [
    ('network', DigitReader()),
    ('templates', DigitReader(useNetwork: false)),
  ]) {
    final layouts = {
      for (final b in boards)
        b: () {
          final r = reader.readAll(b);
          return BoardLayout.detect([
            for (final g in r.glyphs) g.observation,
          ], r.aspectRatio);
        }(),
    };
    results['$name: setting up, ms per frame'] = msPerFrame(
      (b) => reader.readAll(b),
    );
    results['$name: scanning, ms per frame'] = msPerFrame((b) {
      final layout = layouts[b];
      if (layout == null) return;
      final schemes = layout.polarities;
      schemes.length == 1
          ? reader.read(
              b,
              brightInk: schemes.single,
              near: layout.isAtCounter,
              onlyNear: true,
            )
          : reader.readAll(b, near: layout.isAtCounter, onlyNear: true);
    });
  }
  return results;
}
