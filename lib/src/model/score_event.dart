import 'board_score.dart';

enum ScoreEventType {
  /// First score read after scanning started.
  sync,

  /// One side gained a point.
  point,

  /// One side lost a point (umpire correction).
  correction,

  /// A set was won and the points were reset to 0-0. The sets counter may
  /// be increased in the same change or in a separate [setsUpdate].
  setEnd,

  /// The sets counter of the side that won the last set was increased,
  /// separately from the points reset.
  setsUpdate,

  /// The cards were mirrored because players changed ends.
  sideSwap,

  /// The board jumped to a score that cannot be reached by a single legal
  /// step, and stayed there long enough to be trusted. Expect a higher
  /// latency, and treat any points in between as missed.
  resync,

  /// The score did not change, but whether the board still shows it did:
  /// see [ScoreEvent.uncertain]. [ScoreEvent.confidence] is then the share
  /// of the recent frames that read every counter and agree with the score.
  status,
}

/// Timing information for one confirmed score change.
///
/// All timestamps come from the phone's clock.
class ScoreTiming {
  const ScoreTiming({
    required this.changedAfter,
    required this.firstSeenAt,
    required this.confirmedAt,
    required this.framesConfirmed,
  });

  /// Capture time of the last frame processed before the new score was first
  /// seen. The physical change happened between this and [firstSeenAt].
  final DateTime changedAfter;

  /// Capture time of the first frame that showed the new score.
  final DateTime firstSeenAt;

  /// When the new score was accepted.
  final DateTime confirmedAt;

  /// Number of matching frames that confirmed the new score.
  final int framesConfirmed;

  /// Best estimate of when the cards actually changed: halfway between the
  /// last frame without the new score and the first frame with it.
  DateTime get estimatedChangeAt => changedAfter.add(
    Duration(
      microseconds: firstSeenAt.difference(changedAfter).inMicroseconds ~/ 2,
    ),
  );

  /// Time from the estimated physical change to confirmation on the phone.
  Duration get estimatedLatency => confirmedAt.difference(estimatedChangeAt);

  /// Time spent confirming, from the first frame showing the new score.
  Duration get confirmationTime => confirmedAt.difference(firstSeenAt);

  Map<String, Object?> toJson() => {
    'changedAfter': changedAfter.toUtc().toIso8601String(),
    'firstSeenAt': firstSeenAt.toUtc().toIso8601String(),
    'estimatedChangeAt': estimatedChangeAt.toUtc().toIso8601String(),
    'confirmedAt': confirmedAt.toUtc().toIso8601String(),
    'estimatedLatencyMs': estimatedLatency.inMilliseconds,
    'confirmationMs': confirmationTime.inMilliseconds,
    'framesConfirmed': framesConfirmed,
  };
}

/// A validated change of the score shown on the board.
class ScoreEvent {
  const ScoreEvent({
    required this.sequence,
    required this.type,
    required this.score,
    required this.previous,
    required this.side,
    required this.mirrored,
    required this.playerAOnLeft,
    required this.timing,
    required this.confidence,
    this.uncertain = false,
    this.reverts,
  });

  /// Increments by one for every event in a scanning session.
  final int sequence;

  final ScoreEventType type;

  /// The score now on the board.
  final BoardScore score;

  /// The score before this change; null for [ScoreEventType.sync], the
  /// same as [score] for [ScoreEventType.status].
  final BoardScore? previous;

  /// The side that scored, lost a point, or won the set, on the board as it
  /// is after the change. Null for events that do not belong to one side.
  final BoardSide? side;

  /// Whether the cards were mirrored (players changed ends) in this change.
  final bool mirrored;

  /// Whether the player who was on the left when scanning started is still
  /// on the left. Flips on every detected side swap, so a server can follow
  /// players across end changes.
  final bool playerAOnLeft;

  final ScoreTiming timing;

  /// How clearly the confirming frames showed the new score, 0 to 1. With
  /// the counter reader: the share of them in which every counter was read
  /// as the new score with at least `TrackerConfig.sureReading` (the lowest
  /// share over the counters). With the digit reader: the lowest
  /// recognition confidence among them.
  final double confidence;

  /// The board no longer confirms [score]: in the last few seconds it was
  /// read as something else (`TrackerConfig.supportWindow`). The score
  /// stays until a change is confirmed; a [ScoreEventType.status] event
  /// says when this flag changes. Only the counter reader sets it.
  final bool uncertain;

  /// The [sequence] of the change this one undoes: the board went back to
  /// the score before it within a few seconds (`TrackerConfig.revertWithin`),
  /// so that change did not stand (a misread, or a card flipped by
  /// mistake). Null otherwise. Only the counter reader sets it.
  final int? reverts;

  /// The score from the players' point of view: player A is whoever was on
  /// the left of the board when scanning started.
  Map<String, Object?> playersJson() {
    final a = playerAOnLeft ? BoardSide.left : BoardSide.right;
    return {
      'A': {'points': score.pointsOf(a), 'sets': score.setsOf(a)},
      'B': {
        'points': score.pointsOf(a.opposite),
        'sets': score.setsOf(a.opposite),
      },
    };
  }

  Map<String, Object?> toJson() => {
    'sequence': sequence,
    'type': type.name,
    'side': side?.name,
    'mirrored': mirrored,
    'board': score.toJson(),
    'previousBoard': previous?.toJson(),
    'players': playersJson(),
    'playerAOnLeft': playerAOnLeft,
    'confidence': double.parse(confidence.toStringAsFixed(3)),
    'uncertain': uncertain,
    'reverts': reverts,
    'timing': timing.toJson(),
  };

  @override
  String toString() =>
      'ScoreEvent#$sequence(${type.name}${side == null ? '' : ' ${side!.name}'}: '
      '$previous -> $score, ${timing.estimatedLatency.inMilliseconds} ms)';
}
