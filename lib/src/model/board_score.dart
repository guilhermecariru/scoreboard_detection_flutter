/// Which half of the scoreboard, as seen by the camera.
enum BoardSide {
  left,
  right;

  BoardSide get opposite => this == left ? right : left;
}

/// The values shown on the scoreboard at one moment.
///
/// Sides are board-relative (camera view), not player-relative: when players
/// change ends the umpire usually mirrors the cards, so the same player can
/// move from [BoardSide.left] to [BoardSide.right].
///
/// [leftSets]/[rightSets] are null for boards without set counters.
class BoardScore {
  const BoardScore({
    required this.leftPoints,
    required this.rightPoints,
    this.leftSets,
    this.rightSets,
  }) : assert((leftSets == null) == (rightSets == null));

  final int leftPoints;
  final int rightPoints;
  final int? leftSets;
  final int? rightSets;

  bool get hasSets => leftSets != null;

  int pointsOf(BoardSide side) =>
      side == BoardSide.left ? leftPoints : rightPoints;

  int? setsOf(BoardSide side) => side == BoardSide.left ? leftSets : rightSets;

  /// The same score with both sides mirrored (players changed ends).
  BoardScore mirrored() => BoardScore(
    leftPoints: rightPoints,
    rightPoints: leftPoints,
    leftSets: rightSets,
    rightSets: leftSets,
  );

  /// True when the board is symmetric, so a mirror is invisible.
  bool get isSymmetric => this == mirrored();

  /// The side that has won the current set, or null if it is still in play.
  BoardSide? setWinner({int pointsToWin = 11, int winBy = 2}) {
    final lead = leftPoints - rightPoints;
    if (leftPoints >= pointsToWin && lead >= winBy) return BoardSide.left;
    if (rightPoints >= pointsToWin && -lead >= winBy) return BoardSide.right;
    return null;
  }

  BoardScore copyWith({
    int? leftPoints,
    int? rightPoints,
    int? leftSets,
    int? rightSets,
  }) => BoardScore(
    leftPoints: leftPoints ?? this.leftPoints,
    rightPoints: rightPoints ?? this.rightPoints,
    leftSets: leftSets ?? this.leftSets,
    rightSets: rightSets ?? this.rightSets,
  );

  Map<String, Object?> toJson() => {
    'left': {'points': leftPoints, 'sets': leftSets},
    'right': {'points': rightPoints, 'sets': rightSets},
  };

  @override
  bool operator ==(Object other) =>
      other is BoardScore &&
      other.leftPoints == leftPoints &&
      other.rightPoints == rightPoints &&
      other.leftSets == leftSets &&
      other.rightSets == rightSets;

  @override
  int get hashCode => Object.hash(leftPoints, rightPoints, leftSets, rightSets);

  @override
  String toString() => hasSets
      ? '$leftPoints-$rightPoints ($leftSets-$rightSets)'
      : '$leftPoints-$rightPoints';
}
