import 'dart:ui';

/// A piece of text found on the straightened scoreboard image.
class TextObservation {
  const TextObservation({
    required this.text,
    required this.confidence,
    required this.box,
    this.brightInk,
  });

  final String text;

  /// 0 to 1.
  final double confidence;

  /// Position on the board, normalized: (0, 0) top-left, (1, 1) bottom-right.
  final Rect box;

  /// Light digit on a dark card (true) or dark on light (false); null when
  /// unknown.
  final bool? brightInk;

  Map<String, Object?> toJson() => {
    'text': text,
    'confidence': confidence,
    'x': box.left,
    'y': box.top,
    'w': box.width,
    'h': box.height,
    'brightInk': brightInk,
  };

  @override
  String toString() =>
      'TextObservation("$text", ${confidence.toStringAsFixed(2)}, $box)';
}
