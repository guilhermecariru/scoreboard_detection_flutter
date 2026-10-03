import 'dart:math' as math;

import 'text_observation.dart';

/// Joins characters that sit side by side on the same line into one
/// observation ("1" + "1" -> "11"), while characters on separate cards stay
/// apart.
///
/// Two characters belong together when they are about the same height,
/// overlap vertically, and the gap between them is less than
/// [maxGap] times their height. Digits printed on one card are much closer
/// than digits on neighbouring cards.
List<TextObservation> groupCharacters(
  List<TextObservation> glyphs, {
  required double aspectRatio,
  double maxGap = 0.45,
}) {
  final sorted = [...glyphs]..sort((a, b) => a.box.left.compareTo(b.box.left));
  final groups = <List<TextObservation>>[];
  for (final g in sorted) {
    List<TextObservation>? target;
    for (final group in groups) {
      final last = group.last;
      final h = math.min(last.box.height, g.box.height);
      final sizeRatio = g.box.height / last.box.height;
      final overlap =
          math.min(last.box.bottom, g.box.bottom) -
          math.max(last.box.top, g.box.top);
      // Horizontal distances in units of board height, like the heights.
      final gap = (g.box.left - last.box.right) * aspectRatio;
      // Digits printed on one card are the same height.
      if (g.brightInk == last.brightInk &&
          sizeRatio > 0.8 &&
          sizeRatio < 1.25 &&
          overlap > h * 0.5 &&
          gap < h * maxGap &&
          gap > -h * 0.3) {
        target = group;
        break;
      }
    }
    if (target != null) {
      target.add(g);
    } else {
      groups.add([g]);
    }
  }
  return [
    for (final group in groups)
      group.length == 1
          ? group.single
          : TextObservation(
              text: group.map((g) => g.text).join(),
              confidence: group.map((g) => g.confidence).reduce(math.min),
              box: group
                  .map((g) => g.box)
                  .reduce((a, b) => a.expandToInclude(b)),
              brightInk: group.first.brightInk,
            ),
  ];
}
