import 'dart:ui';

/// A piece of text found on the straightened scoreboard image.
class TextObservation {
  const TextObservation({
    required this.text,
    required this.confidence,
    required this.box,
  });

  final String text;

  /// 0 to 1.
  final double confidence;

  /// Position on the board, normalized: (0, 0) top-left, (1, 1) bottom-right.
  final Rect box;

  Map<String, Object?> toJson() => {
    'text': text,
    'confidence': confidence,
    'x': box.left,
    'y': box.top,
    'w': box.width,
    'h': box.height,
  };

  @override
  String toString() =>
      'TextObservation("$text", ${confidence.toStringAsFixed(2)}, $box)';
}
