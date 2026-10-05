import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:scoreboard_detection/scoreboard_detection.dart';
import 'package:scoreboard_detection/src/vision/digit_reader.dart';
import 'package:scoreboard_detection/src/vision/gray_image.dart';

/// Real boards, straightened like the app does, with what they show.
/// File names: `board_source_LLRR`: left points, left sets, right sets, right points.
const fixtures = {
  'joola_photo_0000.pgm': BoardScore(
    leftPoints: 0,
    rightPoints: 0,
    leftSets: 0,
    rightSets: 0,
  ),
  'joola_app_thumb_0000.pgm': BoardScore(
    leftPoints: 0,
    rightPoints: 0,
    leftSets: 0,
    rightSets: 0,
  ),
  'joola_app_thumb_5102.pgm': BoardScore(
    leftPoints: 5,
    rightPoints: 2,
    leftSets: 1,
    rightSets: 0,
  ),
};

List<TextObservation> glyphsOf(DigitReading r) => [
  for (final g in r.glyphs) g.observation,
];

void main() {
  final reader = DigitReader();

  test('the edge of a card stack beside a digit is not read as a 1', () {
    final board = GrayImage.fromPgm(
      File('test/fixtures/joola_app_thumb_5102.pgm').readAsBytesSync(),
    );
    // The "2" (right points) spans about x 233-269, y 12-81. Paint a narrow
    // bright band just left of it, 1.5x as tall, like the edges of the
    // cards underneath seen at an angle.
    for (var y = 2; y < 106; y++) {
      for (var x = 222; x < 230; x++) {
        board.pixels[y * board.width + x] = 235;
      }
    }
    final r = reader.read(board, brightInk: true);
    // Nothing is read where the band is (x 222-230 of 303).
    expect(
      r.glyphs.where((g) => (g.observation.box.center.dx - 0.746).abs() < 0.02),
      isEmpty,
    );
    final layout = BoardLayout.detect(glyphsOf(r), r.aspectRatio)!;
    expect(
      layout.read(glyphsOf(r)).score,
      const BoardScore(
        leftPoints: 5,
        rightPoints: 2,
        leftSets: 1,
        rightSets: 0,
      ),
    );
  });

  test('a board showing only its time-out cards has no counters', () {
    // Frame from the phone: number cards flipped away, "T" cards visible.
    final board = GrayImage.fromPgm(
      File('test/fixtures/joola_phone_tcards_only.pgm').readAsBytesSync(),
    );
    for (final brightInk in [true, false]) {
      final r = reader.read(board, brightInk: brightInk);
      expect(
        BoardLayout.detect(glyphsOf(r), r.aspectRatio),
        isNull,
        reason: 'brightInk=$brightInk read ${r.numbers.map((n) => n.text)}',
      );
    }
  });

  final templates = DigitReader(useNetwork: false);
  for (final (how, reader) in [('network', reader), ('templates', templates)]) {
    for (final MapEntry(key: name, value: expected) in fixtures.entries) {
      test('reads $name ($how)', () {
        final board = GrayImage.fromPgm(
          File('test/fixtures/$name').readAsBytesSync(),
        );
        final watch = Stopwatch()..start();
        final readings = [
          reader.read(board, brightInk: true),
          reader.read(board, brightInk: false),
        ];
        watch.stop();
        for (final r in readings) {
          // ignore: avoid_print
          print(
            '$name bright=${r.brightInk}: ${r.numbers.map((n) => '"${n.text}" '
                'h=${n.box.height.toStringAsFixed(2)} '
                'c=${n.confidence.toStringAsFixed(2)}').join(', ')}',
          );
        }
        // ignore: avoid_print
        print('  both polarities in ${watch.elapsedMilliseconds} ms');

        final best = readings.reduce((a, b) {
          final la = BoardLayout.detect(glyphsOf(a), a.aspectRatio);
          final lb = BoardLayout.detect(glyphsOf(b), b.aspectRatio);
          if ((la?.hasSets ?? false) != (lb?.hasSets ?? false)) {
            return (la?.hasSets ?? false) ? a : b;
          }
          return a.score >= b.score ? a : b;
        });
        final layout = BoardLayout.detect(glyphsOf(best), best.aspectRatio);
        expect(layout, isNotNull, reason: 'no layout found');
        expect(layout!.read(glyphsOf(best)).score, expected);
      });
    }
  }
}
