import 'board_score.dart';

/// What the recognizer read from a single camera frame.
///
/// [score] is null when the frame could not be read completely (a hand in
/// front of the cards, a card mid-flip, glare...). Such frames are still fed
/// to the validator so it knows time is passing.
class BoardReading {
  const BoardReading({
    required this.capturedAt,
    required this.score,
    this.confidence = 1,
    this.processingTime = Duration.zero,
  });

  const BoardReading.unreadable({
    required this.capturedAt,
    this.processingTime = Duration.zero,
  }) : score = null,
       confidence = 0;

  /// When the frame reached Dart (closest available proxy for capture time).
  final DateTime capturedAt;

  final BoardScore? score;

  /// Lowest recognition confidence among the digits that make up [score],
  /// from 0 to 1.
  final double confidence;

  /// Time spent recognizing this frame.
  final Duration processingTime;

  bool get isReadable => score != null;
}
