import 'dart:io';
import 'dart:ui';

import 'package:flutter_test/flutter_test.dart';
import 'package:scoreboard_detection/scoreboard_detection.dart';
import 'package:scoreboard_detection/src/recognition/luma_crop.dart';
import 'package:scoreboard_detection/src/scanner/board_reader_worker.dart';
import 'package:scoreboard_detection/src/vision/digit_reader.dart';
import 'package:scoreboard_detection/src/vision/gray_image.dart';
import 'package:scoreboard_detection/src/vision/warp.dart';

/// The background worker reading whole counters with the shipped counter
/// reader (TensorFlow Lite), on real match frames without colour.
void main() {
  final frames = {
    'butterfly_game_0300s_3103.pgm': '3-3 (1-0)',
    'butterfly_game_0900s_60211.pgm': '6-11 (0-2)',
    'butterfly_game_1800s_8015.pgm': '8-5 (0-1)',
    'butterfly_game_4200s_4022.pgm': '4-2 (0-2)',
  };

  test('reads the counters of real frames', () async {
    final model = File('assets/counter_reader.tflite').readAsBytesSync();
    final worker = await BoardReaderWorker.start(counterModel: model);
    addTearDown(worker.dispose);
    var right = 0;
    for (final MapEntry(key: name, value: expected) in frames.entries) {
      final board = GrayImage.fromPgm(
        File('test/fixtures/$name').readAsBytesSync(),
      );
      // The layout, as found while setting up.
      final r = DigitReader().readAll(board);
      final layout = BoardLayout.detect([
        for (final g in r.glyphs) g.observation,
      ], r.aspectRatio)!;
      final w = board.width.toDouble(), h = board.height.toDouble();
      final result = await worker.read(
        BoardReadRequest(
          crop: LumaCrop(
            bytes: board.pixels,
            width: board.width,
            height: board.height,
            origin: Offset.zero,
          ),
          corners: [Offset.zero, Offset(w, 0), Offset(w, h), Offset(0, h)],
          camera: CameraIntrinsics.fromFieldOfView(
            width: board.width,
            height: board.height,
            horizontalFovDegrees: 63,
          ),
          layout: layout,
        ),
      );
      final counters = result.counters!;
      expect(counters, hasLength(layout.slots.length));
      String best(int i) {
        final p = counters[i];
        var k = 0;
        for (var j = 1; j < p.length; j++) {
          if (p[j] > p[k]) k = j;
        }
        return k == 40 ? '?' : '$k';
      }

      final read = '${best(0)}-${best(1)} (${best(2)}-${best(3)})';
      if (read == expected) right++;
      // ignore: avoid_print
      print(
        '$name: read $read, board shows $expected, ${result.time.inMilliseconds} ms',
      );
    }
    expect(right, greaterThanOrEqualTo(2));
  });
}
