import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:scoreboard_detection/scoreboard_detection.dart';
import 'package:scoreboard_detection/src/vision/digit_reader.dart';
import 'package:scoreboard_detection/src/vision/gray_image.dart';

BoardScore s(int lp, int ls, int rs, int rp) =>
    BoardScore(leftPoints: lp, rightPoints: rp, leftSets: ls, rightSets: rs);

/// Frames of the reader's own view during a real match (3 October 2026):
/// a Butterfly board filmed from the stands at 8-10x zoom. Points are white
/// digits on blue, sets are red digits on white cards, "BUTTERFLY" in white
/// letters below, and at 2700 s a time-out "T" card beside the right points.
final frames = {
  'butterfly_game_0300s_3103.pgm': s(3, 1, 0, 3),
  'butterfly_game_0900s_60211.pgm': s(6, 0, 2, 11),
  'butterfly_game_1800s_8015.pgm': s(8, 0, 1, 5),
  'butterfly_game_2700s_4211t.pgm': s(4, 2, 1, 1),
  'butterfly_game_4200s_4022.pgm': s(4, 0, 2, 2),
};

void main() {
  // The network reads digits by default; the font templates remain
  // selectable (ScannerConfig.useDigitNetwork), so both must read these.
  for (final useNetwork in [true, false]) {
    final reader = DigitReader(useNetwork: useNetwork);
    final how = useNetwork ? 'network' : 'templates';
    for (final MapEntry(key: name, value: expected) in frames.entries) {
      test('reads $name ($how)', () {
        final board = GrayImage.fromPgm(
          File('test/fixtures/$name').readAsBytesSync(),
        );
        final reading = reader.readAll(board);
        final glyphs = [for (final g in reading.glyphs) g.observation];
        final layout = BoardLayout.detect(glyphs, reading.aspectRatio);
        expect(layout?.hasSets, isTrue, reason: 'read ${reading.numbers.map((n) => n.text)}');
        expect(layout!.read(glyphs).score, expected);
      });
    }
  }
}
