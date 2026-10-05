// The old reader (single digits + layout, what the phone ran before the
// counter reader) on labelled frames, for a like-for-like comparison:
//
//   SEQ_DIR=<board frames> ROWS=<frame \t left \t right per line> \
//   flutter test tool/train/old_reader_abm_test.dart
//
// Prints, per counter: read right, read wrong, not read.
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:scoreboard_detection/scoreboard_detection.dart';
import 'package:scoreboard_detection/src/vision/digit_reader.dart';
import 'package:scoreboard_detection/src/vision/gray_image.dart';

import 'steady_layouts.dart';

void main() {
  final env = Platform.environment;
  if (env['ROWS'] == null) return;
  test('old reader on labelled frames', () {
    final rows = [
      for (final l in File(env['ROWS']!).readAsLinesSync())
        [for (final c in l.split('\t')) int.parse(c)],
    ];
    final dir = env['SEQ_DIR']!;
    String path(int n) => '$dir/f_${n.toString().padLeft(5, '0')}.pgm';
    final reader = DigitReader();
    // The layout as the labelling tool found it: the most common one.
    final all =
        Directory(dir)
            .listSync()
            .whereType<File>()
            .where((f) => f.path.endsWith('.pgm'))
            .toList()
          ..sort((a, b) => a.path.compareTo(b.path));
    final found = <int, BoardLayout>{};
    for (var i = 0; i < all.length; i += 5) {
      final r = reader.readAll(GrayImage.fromPgm(all[i].readAsBytesSync()));
      final l = BoardLayout.detect([
        for (final g in r.glyphs) g.observation,
      ], r.aspectRatio);
      if (l != null) found[i] = l;
    }
    final layout = steadyLayouts(found, all.length, all.length.toDouble())[0]!;
    var right = 0, wrong = 0, none = 0;
    for (final r in rows) {
      final board = GrayImage.fromPgm(File(path(r[0])).readAsBytesSync());
      final read = reader.readAll(board);
      final s = layout.read([for (final g in read.glyphs) g.observation]).score;
      for (final (got, want) in [
        (s?.leftPoints, r[1]),
        (s?.rightPoints, r[2]),
      ]) {
        if (got == null) {
          none++;
        } else if (got == want) {
          right++;
        } else {
          wrong++;
        }
      }
    }
    final n = right + wrong + none;
    String pct(int k) => '${(100 * k / n).toStringAsFixed(1)}%';
    // ignore: avoid_print
    print(
      'old reader: $n counters: right ${pct(right)}, wrong ${pct(wrong)} ($wrong), not read ${pct(none)}',
    );
  }, timeout: Timeout.none);
}
