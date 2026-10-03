import 'dart:math' as math;
import 'dart:ui';

import '../model/board_score.dart';
import 'card_number.dart';
import 'glyph_grouping.dart';
import 'text_observation.dart';

/// Where one counter sits on the straightened board.
class LayoutSlot {
  const LayoutSlot({
    required this.center,
    required this.height,
    this.brightInk,
  });

  /// Normalized board coordinates.
  final Offset center;

  /// Height of the digits, as a fraction of the board height.
  final double height;

  /// Light digits on dark cards (true) or dark on light (false). Counters of
  /// one board can differ: white points on blue, red sets on white.
  final bool? brightInk;

  Map<String, Object?> toJson() => {
    'x': center.dx,
    'y': center.dy,
    'h': height,
    'brightInk': brightInk,
  };

  static LayoutSlot fromJson(Map<String, dynamic> json) => LayoutSlot(
    center: Offset(
      (json['x'] as num).toDouble(),
      (json['y'] as num).toDouble(),
    ),
    height: (json['h'] as num).toDouble(),
    brightInk: json['brightInk'] as bool?,
  );
}

/// What a frame's text says about the board.
class LayoutReading {
  const LayoutReading(this.score, this.confidence);

  /// Null if a counter could not be read.
  final BoardScore? score;
  final double confidence;
}

/// The positions of the counters on a particular scoreboard.
///
/// Learned once from a calibration frame ([detect]), then used to read every
/// frame ([read]), so a misread elsewhere on the board can never be taken for
/// a score.
class BoardLayout {
  const BoardLayout({
    required this.aspectRatio,
    required this.leftPoints,
    required this.rightPoints,
    this.leftSets,
    this.rightSets,
    this.brightInk = true,
  });

  /// Board width / height, used to measure distances in equal units.
  final double aspectRatio;

  final LayoutSlot leftPoints;
  final LayoutSlot rightPoints;
  final LayoutSlot? leftSets;
  final LayoutSlot? rightSets;

  /// Colour scheme of layouts saved before counters had their own.
  final bool brightInk;

  /// The colour schemes the counters use: what each frame must be read as.
  Set<bool> get polarities => {for (final s in slots) s.brightInk ?? brightInk};

  bool get hasSets => leftSets != null;

  List<LayoutSlot> get slots => [
    leftPoints,
    rightPoints,
    if (hasSets) ...[leftSets!, rightSets!],
  ];

  /// Finds the counters on a board: the two tallest numbers are the points,
  /// the next two (clearly smaller) are the sets. Returns null if fewer
  /// than two numbers are visible.
  ///
  /// [glyphs] are single digits. Points may have two digits per card, so
  /// they are found among digits grouped into numbers; set counters always
  /// show one digit, so they are found among single digits, even when the
  /// two set cards sit so close that their digits would group as "03".
  static BoardLayout? detect(
    List<TextObservation> glyphs,
    double aspectRatio, {
    bool brightInk = true,
  }) {
    final digits = _numbers(glyphs);
    final numbers = groupCharacters(digits, aspectRatio: aspectRatio)
      ..sort((a, b) => b.box.height.compareTo(a.box.height));
    if (numbers.length < 2) return null;

    // The two counters of a pair are similar in size, roughly on one row,
    // and apart. Filmed at an angle with the outline not on the board's
    // corners, the far counter is smaller and higher or lower than the near
    // one, so both are allowed some slack.
    bool matching(TextObservation a, TextObservation b) {
      final h = math.min(a.box.height, b.box.height);
      return (a.box.center.dx - b.box.center.dx).abs() * aspectRatio >
              h * 0.5 &&
          (a.box.center.dy - b.box.center.dy).abs() < h &&
          h / math.max(a.box.height, b.box.height) > 0.65;
    }

    (TextObservation, TextObservation)? pair(
      List<TextObservation> from,
      bool Function(TextObservation) accept,
    ) {
      for (var i = 0; i < from.length; i++) {
        if (!accept(from[i])) continue;
        for (var j = i + 1; j < from.length; j++) {
          final a = from[i], b = from[j];
          if (b.box.height < a.box.height * 0.65) break;
          if (!accept(b) || !matching(a, b)) continue;
          return a.box.center.dx < b.box.center.dx ? (a, b) : (b, a);
        }
      }
      return null;
    }

    final points = pair(numbers, (_) => true);
    if (points == null) return null;
    final pointsHeight = math.min(points.$1.box.height, points.$2.box.height);
    bool inPoints(TextObservation d) =>
        points.$1.box.contains(d.box.center) ||
        points.$2.box.contains(d.box.center);
    // Set counters: of the smaller digits, the pair that best looks like two
    // counters, clearly read and alike in size. Taller is not better here:
    // time-out cards and logos below the points can be bigger than the set
    // digits, but are read with far less confidence.
    (TextObservation, TextObservation)? sets;
    var bestScore = 0.0;
    final small = [
      for (final d in digits)
        if (!inPoints(d) && d.box.height < pointsHeight * 0.85) d,
    ];
    for (var i = 0; i < small.length; i++) {
      for (var j = i + 1; j < small.length; j++) {
        final a = small[i], b = small[j];
        if (!matching(a, b)) continue;
        final alike =
            math.min(a.box.height, b.box.height) /
            math.max(a.box.height, b.box.height);
        final score = math.min(a.confidence, b.confidence) * alike;
        if (score > bestScore) {
          bestScore = score;
          sets = a.box.center.dx < b.box.center.dx ? (a, b) : (b, a);
        }
      }
    }

    LayoutSlot slot(TextObservation o) => LayoutSlot(
      center: o.box.center,
      height: o.box.height,
      brightInk: o.brightInk,
    );

    return BoardLayout(
      aspectRatio: aspectRatio,
      leftPoints: slot(points.$1),
      rightPoints: slot(points.$2),
      leftSets: sets == null ? null : slot(sets.$1),
      rightSets: sets == null ? null : slot(sets.$2),
      brightInk: brightInk,
    );
  }

  /// Reads the counters from one frame's text.
  /// Reads the counters from one frame's single digits ([glyphs]): each
  /// digit goes to its nearest counter; a points counter takes up to two
  /// digits, a set counter exactly one.
  LayoutReading read(List<TextObservation> glyphs) {
    final assigned = {for (final s in slots) s: <TextObservation>[]};
    for (final o in glyphs) {
      final s = slotFor(o);
      if (s != null) assigned[s]!.add(o);
    }

    var confidence = 1.0;
    int? valueOf(LayoutSlot? slot, {required int maxDigits}) {
      if (slot == null) return null;
      double distance(TextObservation o) =>
          (o.box.center - slot.center).distance;
      final parts =
          (assigned[slot]!..sort((a, b) => distance(a).compareTo(distance(b))))
              .take(maxDigits)
              .toList()
            ..sort((a, b) => a.box.left.compareTo(b.box.left));
      if (parts.isEmpty) return null;
      final value = parseCardNumber(parts.map((p) => p.text).join());
      if (value == null) return null;
      for (final p in parts) {
        confidence = math.min(confidence, p.confidence);
      }
      return value;
    }

    final lp = valueOf(leftPoints, maxDigits: 2);
    final rp = valueOf(rightPoints, maxDigits: 2);
    final lg = valueOf(leftSets, maxDigits: 1);
    final rg = valueOf(rightSets, maxDigits: 1);
    if (lp == null || rp == null || (hasSets && (lg == null || rg == null))) {
      return const LayoutReading(null, 0);
    }
    return LayoutReading(
      BoardScore(leftPoints: lp, rightPoints: rp, leftSets: lg, rightSets: rg),
      confidence,
    );
  }

  /// The slot [o] belongs to: the closest one, if [o] is about the size of
  /// that slot's digits and not too far from it.
  /// Whether a shape at [box] sits where one of the counters is.
  bool isAtCounter(Rect box) =>
      slotFor(TextObservation(text: '0', confidence: 1, box: box)) != null;

  LayoutSlot? slotFor(TextObservation o) {
    LayoutSlot? best;
    var bestDistance = double.infinity;
    for (final s in slots) {
      final scheme = s.brightInk ?? brightInk;
      if (o.brightInk != null && o.brightInk != scheme) continue;
      // Digits on one card are the same height, at any angle. Card edges
      // (a thin bright line the height of the whole card) are taller.
      final sizeRatio = o.box.height / s.height;
      if (sizeRatio < 0.7 || sizeRatio > 1.35) continue;
      // In slot heights. Numbers grow sideways ("1" -> "10"), never
      // downwards, so the reach is wide but short.
      final dx = (o.box.center.dx - s.center.dx) * aspectRatio / s.height;
      final dy = (o.box.center.dy - s.center.dy) / s.height;
      final distance = math.sqrt(dx * dx / 1.44 + dy * dy / 0.25);
      if (distance < 1 && distance < bestDistance) {
        best = s;
        bestDistance = distance;
      }
    }
    return best;
  }

  static List<TextObservation> _numbers(List<TextObservation> observations) => [
    for (final o in observations)
      if (parseCardNumber(o.text) != null) o,
  ];

  Map<String, Object?> toJson() => {
    'aspectRatio': aspectRatio,
    'leftPoints': leftPoints.toJson(),
    'rightPoints': rightPoints.toJson(),
    'leftSets': leftSets?.toJson(),
    'rightSets': rightSets?.toJson(),
    'brightInk': brightInk,
  };

  static BoardLayout fromJson(Map<String, dynamic> json) {
    LayoutSlot? slot(String key) => json[key] == null
        ? null
        : LayoutSlot.fromJson((json[key] as Map).cast<String, dynamic>());
    return BoardLayout(
      aspectRatio: (json['aspectRatio'] as num).toDouble(),
      leftPoints: slot('leftPoints')!,
      rightPoints: slot('rightPoints')!,
      leftSets: slot('leftSets'),
      rightSets: slot('rightSets'),
      brightInk: json['brightInk'] as bool? ?? true,
    );
  }
}
