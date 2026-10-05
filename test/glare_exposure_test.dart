import 'package:flutter_test/flutter_test.dart';
import 'package:scoreboard_detection/src/scanner/glare_exposure.dart';

void main() {
  final start = DateTime.utc(2026, 10, 4, 21);
  DateTime at(int ms) => start.add(Duration(milliseconds: ms));

  /// Feeds [seconds] of frames at 10 fps with [washed] of 2 counters
  /// washed out; returns the offsets set.
  List<double> film(GlareExposure g, int fromMs, int seconds, int washed) => [
    for (var ms = fromMs; ms < fromMs + seconds * 1000; ms += 100)
      ?g.add(at(ms), counters: 2, washed: washed),
  ];

  test('glare darkens step by step, down to the lowest offset', () {
    final g = GlareExposure();
    final offsets = film(g, 0, 20, 1);
    expect(offsets.first, -0.5);
    expect(offsets, orderedEquals([-0.5, -1.0, -1.5, -2.0]));
    expect(g.offset, -2);
  });

  test('a brief glint changes nothing', () {
    final g = GlareExposure();
    expect(film(g, 0, 10, 0), isEmpty);
    // One washed-out frame in 3 s is far below the trigger.
    expect(g.add(at(10000), counters: 2, washed: 1), isNull);
    expect(film(g, 10100, 5, 0), isEmpty);
  });

  test('the exposure comes back once the glare is gone', () {
    final g = GlareExposure();
    film(g, 0, 3, 2);
    // The last glare frames still count for a moment.
    film(g, 3000, 3, 0);
    expect(g.offset, lessThan(0));
    final low = g.offset;
    // Recovery waits recoverAfter without glare, then goes up a step at a
    // time.
    expect(film(g, 6000, 15, 0), isEmpty);
    final back = film(g, 21000, 100, 0);
    expect(back.first, low + 0.5);
    expect(back.last, 0);
  });
}
