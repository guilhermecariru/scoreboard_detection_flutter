// Runs video frames through the scanner exactly as the phone benchmark does
// (example/lib/benchmark.dart) and saves the counter crops the reader saw,
// to check what the phone reads at a given moment:
//
//   FRAMES=<dir of f_<ms>.nv12 + info.json> QUAD='[[x,y],...]' OUT=<dir> \
//   [REQUIRE_SETS=false] flutter test tool/train/phone_crops_test.dart
//
// Frames (full-range NV12, from a video) are taken in name order; the
// first ones calibrate, Start is pressed once the counters have been found
// for 10 frames. Writes OUT/<ms>_<slot>.pgm (the crop's brightness),
// OUT/readings.tsv (ms, then each counter's top class and probability) and
// OUT/counters.bin (as the benchmark's, for replay_tracker_test.dart). With
// CROPS=false, no .pgm files; with CROPS=yuv, instead OUT/crops.u8 (every
// crop's Y, U and V planes, in readings.tsv order, slots in order).
//
// QUAD_TRACK=<json file> moves the outline during the video as the
// benchmark's quadTrack does ([[ms, [[x, y] x 4]], ...]). STREAM=true takes
// frames as another program writes them, deleting each once read, until
// FRAMES/done exists (for whole matches without the disk space).
// OUT/layout.json is the layout found at Start; LAYOUT=<such a file> starts
// with it instead of calibrating (then QUAD must be the outline at the first
// frame, and the outline track starts after START_MS).

import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:scoreboard_detection/scoreboard_detection.dart';

void main() {
  final env = Platform.environment;
  final dir = env['FRAMES'], out = env['OUT'], quadJson = env['QUAD'];
  if (dir == null || out == null || quadJson == null) return;

  test('phone crops for $dir', () async {
    final info = jsonDecode(File('$dir/info.json').readAsStringSync()) as Map;
    final w = info['width'] as int, h = info['height'] as int;
    final c = [
      for (final p in (jsonDecode(quadJson) as List).cast<List>())
        Offset((p[0] as num).toDouble(), (p[1] as num).toDouble()),
    ];
    final controller = ScoreboardScannerController(
      config: ScannerConfig(
        requireSets: env['REQUIRE_SETS'] == 'true',
        counterModel: File('assets/counter_reader.tflite').readAsBytesSync(),
      ),
      calibration: ScoreboardCalibration(
        quad: BoardQuad(
          topLeft: c[0],
          topRight: c[1],
          bottomRight: c[2],
          bottomLeft: c[3],
        ),
        zoom: 1,
        layout: env['LAYOUT'] == null
            ? null
            : BoardLayout.fromJson(
                (jsonDecode(File(env['LAYOUT']!).readAsStringSync()) as Map)
                    .cast(),
              ),
      ),
    )..initializeWithoutCamera();
    BoardQuad quad(List corners) {
      final c = [
        for (final p in corners.cast<List>())
          Offset((p[0] as num).toDouble(), (p[1] as num).toDouble()),
      ];
      return BoardQuad(
        topLeft: c[0],
        topRight: c[1],
        bottomRight: c[2],
        bottomLeft: c[3],
      );
    }

    final track = [
      if (env['QUAD_TRACK'] case final path?)
        for (final e
            in (jsonDecode(File(path).readAsStringSync()) as List).cast<List>())
          ((e[0] as num).toDouble(), quad(e[1] as List)),
    ];
    var trackAt = 0;
    final startMs = int.tryParse(env['START_MS'] ?? '') ?? -1;
    while (trackAt < track.length && track[trackAt].$1 <= startMs) {
      trackAt++;
    }
    final stream = env['STREAM'] == 'true';
    Stream<File> frames() async* {
      final done = File('$dir/done');
      while (true) {
        final batch =
            Directory(dir)
                .listSync()
                .whereType<File>()
                .where((f) => f.path.endsWith('.nv12'))
                .toList()
              ..sort((a, b) => a.path.compareTo(b.path));
        if (!stream) {
          yield* Stream.fromIterable(batch);
          return;
        }
        // The newest file may still be being written.
        final finished = done.existsSync();
        final ready = finished ? batch : batch.take(batch.length - 1);
        if (ready.isEmpty) {
          if (finished) return;
          await Future<void>.delayed(const Duration(milliseconds: 50));
          continue;
        }
        yield* Stream.fromIterable(ready);
      }
    }

    Directory(out).createSync(recursive: true);
    final readings = StringBuffer();
    final probabilities = BytesBuilder();
    final saveCrops = env['CROPS'] == null || env['CROPS'] == 'true';
    final yuv = env['CROPS'] == 'yuv' ? BytesBuilder() : null;
    var ready = 0;
    // With a layout given, Start at once, as a user who set it up would.
    if (env['LAYOUT'] != null) {
      await controller.startScanning(sessionId: 'crops');
    }
    await for (final f in frames()) {
      final ms = int.parse(f.uri.pathSegments.last.substring(2, 11));
      final bytes = f.readAsBytesSync();
      if (stream) f.deleteSync();
      while (trackAt < track.length && track[trackAt].$1 <= ms) {
        controller.setQuad(track[trackAt++].$2);
      }
      await controller.processFrame(
        LumaFrame(
          bytes: Uint8List.sublistView(bytes, 0, w * h),
          width: w,
          height: h,
          bytesPerRow: w,
          uv: Uint8List.sublistView(bytes, w * h),
          uvBytesPerRow: w,
          uvWidth: w ~/ 2,
          uvHeight: h ~/ 2,
          capturedAt: DateTime.utc(2000).add(Duration(milliseconds: ms)),
        ),
      );
      if (controller.phase == ScannerPhase.calibrating) {
        if (env['DEBUG_CAL'] != null && ms % 1000 == 0) {
          // ignore: avoid_print
          print('$ms canStart ${controller.canStart} reading '
              '${controller.reading?.score} found '
              '${controller.observations.map((o) => o.text).join(' ')}');
        }
        ready = controller.canStart ? ready + 1 : 0;
        if (ready >= 10) {
          await controller.startScanning(sessionId: 'crops');
          File(
            '$out/layout.json',
          ).writeAsStringSync(jsonEncode(controller.layout!.toJson()));
        }
        continue;
      }
      final frame = controller.counterFrame, crops = controller.counterCrops;
      if (frame == null || crops == null) continue;
      final row = <String>['$ms'];
      final probs = [
        frame.leftPoints,
        frame.rightPoints,
        frame.leftSets,
        frame.rightSets,
      ];
      const n = CounterFrame.classes;
      final record = ByteData(4 + 4 * n * 2)..setInt32(0, ms, Endian.little);
      for (var c = 0; c < 4; c++) {
        final p = probs[c];
        if (p == null) continue;
        for (var k = 0; k < n; k++) {
          record.setUint16(
            4 + (c * n + k) * 2,
            (p[k].clamp(0.0, 1.0) * 65535).round(),
            Endian.little,
          );
        }
      }
      probabilities.add(record.buffer.asUint8List());
      for (var i = 0; i < crops.length; i++) {
        const cw = 80, ch = 40;
        yuv?.add(crops[i]);
        if (saveCrops) {
          File('$out/${ms}_$i.pgm').writeAsBytesSync([
            ...ascii.encode('P5\n$cw $ch\n255\n'),
            ...crops[i].sublist(0, cw * ch),
          ]);
        }
        final p = probs[i]!;
        var top = 0;
        for (var k = 1; k < p.length; k++) {
          if (p[k] > p[top]) top = k;
        }
        row.add('$top:${p[top].toStringAsFixed(2)}');
      }
      readings.writeln(row.join('\t'));
    }
    File('$out/readings.tsv').writeAsStringSync('$readings');
    File('$out/counters.bin').writeAsBytesSync(probabilities.takeBytes());
    if (yuv != null) File('$out/crops.u8').writeAsBytesSync(yuv.takeBytes());
    controller.dispose();
  }, timeout: Timeout.none);
}
