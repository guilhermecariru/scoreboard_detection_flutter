import 'dart:math' as math;

import 'package:scoreboard_detection/scoreboard_detection.dart';

/// The board's layout for each of [frames] frames of a recording, from the
/// layouts [found] in some of them. A single frame can mislead (a player
/// hides one points card, and the two set cards pass for the points), so
/// each frame gets the layout found most often within a minute either
/// way: the one with set counters if it is common at all.
Map<int, BoardLayout> steadyLayouts(
  Map<int, BoardLayout> found,
  int frames,
  double fps,
) {
  String keyOf(BoardLayout l) => [
    for (final s in l.slots)
      '${(s.center.dx * 20).round()},${(s.center.dy * 20).round()},'
          '${(s.height * 20).round()}',
  ].join(' ');
  final window = (60 * fps).ceil();
  final layouts = <int, BoardLayout>{};
  for (var i = 0; i < frames; i++) {
    final counts = <String, int>{}, example = <String, BoardLayout>{};
    for (var j = math.max(0, i - window); j <= i + window; j++) {
      final l = found[j];
      if (l == null) continue;
      final key = keyOf(l);
      counts.update(key, (n) => n + 1, ifAbsent: () => 1);
      example.putIfAbsent(key, () => l);
    }
    if (counts.isEmpty) continue;
    final ranked = counts.keys.toList()
      ..sort((a, b) => counts[b]!.compareTo(counts[a]!));
    final top = ranked.first;
    final withSets = ranked.where((k) => example[k]!.hasSets).firstOrNull;
    layouts[i] = withSets != null && counts[withSets]! * 3 >= counts[top]!
        ? example[withSets]!
        : example[top]!;
  }
  return layouts;
}
