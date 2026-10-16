import '../model/board_reading.dart';
import '../model/board_score.dart';
import '../model/score_event.dart';

class ValidatorConfig {
  const ValidatorConfig({
    this.confirmAfter = const Duration(seconds: 1),
    this.confirmFrames = 3,
    this.correctionConfirmFrames = 5,
    this.syncFrames = 5,
    this.resyncAfter = const Duration(seconds: 3),
    this.maxFrameGap = const Duration(milliseconds: 700),
    this.minConfidence = 0.3,
    this.pointsToWinSet = 11,
    this.winBy = 2,
    this.maxPoints = 40,
    this.maxSets = 9,
    this.assumeSwapOnAmbiguousSetEnd = true,
  });

  /// How long a new reading must stay the same before it is accepted, for
  /// every kind of change.
  final Duration confirmAfter;

  /// Minimum matching frames within [confirmAfter], so a single frame seen
  /// twice a second apart is never enough.
  final int confirmFrames;

  /// Matching frames needed to accept a point being taken back. Higher than
  /// [confirmFrames] because a misread digit looks exactly like a correction.
  final int correctionConfirmFrames;

  /// Matching frames needed for the very first score after starting.
  final int syncFrames;

  /// How long an illegal jump (1-3 -> 5-3) must stay on the board before it
  /// is accepted anyway as a [ScoreEventType.resync]. The counter tracker
  /// has its own (`TrackerConfig.playableJumpAfter` and
  /// `unlikelyJumpAfter`).
  final Duration resyncAfter;

  /// A candidate score is forgotten if it is not read again within this time.
  final Duration maxFrameGap;

  /// Readings below this confidence are treated as unreadable.
  final double minConfidence;

  final int pointsToWinSet;
  final int winBy;

  /// Readings above these values are treated as misreads.
  final int maxPoints;
  final int maxSets;

  /// After a set, umpires mirror the cards when players change ends. When
  /// the new board looks the same either way (sets 1-1, or no set
  /// counters), assume they did. The guess is revised if the sets counter
  /// is later increased on the other side.
  final bool assumeSwapOnAmbiguousSetEnd;
}

/// A score the board might be showing, with the frames that support it.
class PendingScore {
  PendingScore._(
    this.score,
    this.firstSeenAt,
    this.changedAfter,
    this.confidence,
  ) : lastSeenAt = firstSeenAt;

  final BoardScore score;
  final DateTime firstSeenAt;
  final DateTime changedAfter;
  DateTime lastSeenAt;
  int frames = 1;
  double confidence;

  Duration get stableFor => lastSeenAt.difference(firstSeenAt);
}

/// One legal way to get from the confirmed score to another score.
class _Step {
  const _Step(
    this.type,
    this.side,
    this.result, {
    this.creditsSet = false,
    this.revisesSwapGuess = false,
  });

  final ScoreEventType type;

  /// Acting side, in the orientation of the board before the change.
  final BoardSide? side;

  /// The resulting board, before any mirroring.
  final BoardScore result;

  /// Whether this step adds the won set to the sets counter.
  final bool creditsSet;

  /// The sets counter went up on the side opposite to where the last
  /// ambiguous set end guessed the winner would be, so the guess was wrong.
  final bool revisesSwapGuess;
}

typedef _Match = ({_Step step, bool mirrored, bool guessed});

/// Turns noisy per-frame readings into a stream of trustworthy score changes.
///
/// A new score is only accepted when it is one legal step away from the
/// current score (a point, a correction, a finished set, players changing
/// ends) and enough frames agree on it. Anything else must stay on the board
/// for [ValidatorConfig.resyncAfter] before it is accepted as a resync.
class ScoreValidator {
  ScoreValidator({this.config = const ValidatorConfig()});

  final ValidatorConfig config;

  BoardScore? _confirmed;
  bool _playerAOnLeft = true;
  int _sequence = 0;
  DateTime? _lastFrameAt;

  /// Side that has won the current set but whose sets counter has not been
  /// increased yet.
  BoardSide? _uncreditedWin;

  /// The last set end could not tell whether the cards were mirrored, and
  /// the sets counter has not settled it yet.
  bool _swapGuessed = false;

  final Map<BoardScore, PendingScore> _pending = {};

  BoardScore? get confirmed => _confirmed;
  bool get playerAOnLeft => _playerAOnLeft;

  /// Scores currently being considered, most supported first.
  List<PendingScore> get pending =>
      _pending.values.toList()..sort((a, b) => b.frames.compareTo(a.frames));

  void reset() {
    _confirmed = null;
    _playerAOnLeft = true;
    _sequence = 0;
    _lastFrameAt = null;
    _uncreditedWin = null;
    _swapGuessed = false;
    _pending.clear();
  }

  /// Feeds one frame. Returns an event when this frame confirms a change.
  ScoreEvent? add(BoardReading reading) {
    final now = reading.capturedAt;
    final previousFrameAt = _lastFrameAt ?? now;
    _lastFrameAt = now;

    _pending.removeWhere(
      (_, p) => now.difference(p.lastSeenAt) > config.maxFrameGap,
    );

    final score = reading.score;
    if (score == null ||
        reading.confidence < config.minConfidence ||
        !_isPlausible(score)) {
      return null;
    }

    if (score == _confirmed) {
      // The board still shows the accepted score, so whatever else was read
      // recently was a misread or a card mid-flip.
      _pending.clear();
      return null;
    }

    final candidate = _pending[score];
    final PendingScore p;
    if (candidate == null) {
      p = PendingScore._(score, now, previousFrameAt, reading.confidence);
      _pending[score] = p;
    } else {
      p = candidate
        ..frames += 1
        ..lastSeenAt = now;
      if (reading.confidence < p.confidence) p.confidence = reading.confidence;
    }

    return _tryConfirm(p, now);
  }

  ScoreEvent? _tryConfirm(PendingScore p, DateTime now) {
    final current = _confirmed;
    if (current == null) {
      if (p.frames < config.syncFrames || p.stableFor < config.confirmAfter) {
        return null;
      }
      return _accept(p, now, ScoreEventType.sync, null);
    }

    final match = _match(current, p.score);
    if (match != null) {
      final needed = match.step.type == ScoreEventType.correction
          ? config.correctionConfirmFrames
          : config.confirmFrames;
      if (p.frames < needed || p.stableFor < config.confirmAfter) return null;
      return _accept(p, now, match.step.type, match);
    }

    if (p.frames >= config.syncFrames && p.stableFor >= config.resyncAfter) {
      return _accept(p, now, ScoreEventType.resync, null);
    }
    return null;
  }

  ScoreEvent _accept(
    PendingScore p,
    DateTime now,
    ScoreEventType type,
    _Match? match,
  ) {
    final previous = _confirmed;
    _confirmed = p.score;
    _pending.clear();

    final step = match?.step;
    final mirrored = match?.mirrored ?? false;
    if (step == null) {
      // sync / resync: nothing is known about how we got here.
      _uncreditedWin = p.score.hasSets ? _winner(p.score) : null;
      _swapGuessed = false;
    } else {
      if (step.creditsSet) {
        _uncreditedWin = null;
        _swapGuessed = false;
      } else if (step.type == ScoreEventType.point && step.result.hasSets) {
        // Keep an older uncredited win: some umpires flip the sets card
        // only after the next set has started.
        _uncreditedWin = _winner(step.result) ?? _uncreditedWin;
      } else if (step.type == ScoreEventType.correction &&
          _winner(step.result) == null) {
        _uncreditedWin = null;
      }
      if (step.type == ScoreEventType.setEnd) _swapGuessed = match!.guessed;
      if (step.revisesSwapGuess) _playerAOnLeft = !_playerAOnLeft;
      if (mirrored) {
        _uncreditedWin = _uncreditedWin?.opposite;
        _playerAOnLeft = !_playerAOnLeft;
      }
    }

    final side = step?.side;
    return ScoreEvent(
      sequence: ++_sequence,
      type: type,
      score: p.score,
      previous: previous,
      side: side == null ? null : (mirrored ? side.opposite : side),
      mirrored: mirrored,
      playerAOnLeft: _playerAOnLeft,
      confidence: p.confidence,
      timing: ScoreTiming(
        changedAfter: p.changedAfter,
        firstSeenAt: p.firstSeenAt,
        confirmedAt: now,
        framesConfirmed: p.frames,
      ),
    );
  }

  /// Finds the legal step from [from] that produces [to], and whether the
  /// board was mirrored on the way.
  _Match? _match(BoardScore from, BoardScore to) {
    // A step that gives [to] as it is beats one that gives it mirrored:
    // from 2-2, 2-3 is a point to the right, not a point to the left with
    // the cards swapped.
    for (final step in _steps(from)) {
      if (step.type != ScoreEventType.sideSwap &&
          step.result == to &&
          step.result.mirrored() != to) {
        return (step: step, mirrored: false, guessed: false);
      }
    }
    for (final step in _steps(from)) {
      final plain = step.result == to;
      final mirror = step.result.mirrored() == to;
      if (!plain && !mirror) continue;
      if (step.type == ScoreEventType.sideSwap) {
        // The mirror-only step: a plain match would mean "no change".
        if (mirror && !from.isSymmetric) {
          return (step: step, mirrored: true, guessed: false);
        }
        continue;
      }
      if (plain && mirror) {
        // Board looks the same mirrored or not (e.g. 0-0, sets 1-1).
        if (step.type != ScoreEventType.setEnd) {
          return (step: step, mirrored: false, guessed: false);
        }
        return (
          step: step,
          mirrored: config.assumeSwapOnAmbiguousSetEnd,
          guessed: true,
        );
      }
      return (step: step, mirrored: mirror, guessed: false);
    }
    return null;
  }

  List<_Step> _steps(BoardScore c) {
    final winner = _winner(c);
    final uncredited = c.hasSets ? _uncreditedWin : null;
    final reset = c.copyWith(leftPoints: 0, rightPoints: 0);
    return [
      if (winner == null) ...[
        _Step(
          ScoreEventType.point,
          BoardSide.left,
          c.copyWith(leftPoints: c.leftPoints + 1),
        ),
        _Step(
          ScoreEventType.point,
          BoardSide.right,
          c.copyWith(rightPoints: c.rightPoints + 1),
        ),
      ] else ...[
        _Step(ScoreEventType.setEnd, winner, reset),
        if (uncredited == winner)
          _Step(
            ScoreEventType.setEnd,
            winner,
            _credit(reset, winner),
            creditsSet: true,
          ),
      ],
      if (uncredited != null && _swapGuessed)
        _Step(
          ScoreEventType.setsUpdate,
          uncredited.opposite,
          _credit(c, uncredited.opposite),
          creditsSet: true,
          revisesSwapGuess: true,
        ),
      if (uncredited != null)
        _Step(
          ScoreEventType.setsUpdate,
          uncredited,
          _credit(c, uncredited),
          creditsSet: true,
        ),
      if (c.leftPoints > 0)
        _Step(
          ScoreEventType.correction,
          BoardSide.left,
          c.copyWith(leftPoints: c.leftPoints - 1),
        ),
      if (c.rightPoints > 0)
        _Step(
          ScoreEventType.correction,
          BoardSide.right,
          c.copyWith(rightPoints: c.rightPoints - 1),
        ),
      _Step(ScoreEventType.sideSwap, null, c),
    ];
  }

  BoardSide? _winner(BoardScore s) =>
      s.setWinner(pointsToWin: config.pointsToWinSet, winBy: config.winBy);

  static BoardScore _credit(BoardScore s, BoardSide side) =>
      side == BoardSide.left
      ? s.copyWith(leftSets: s.leftSets! + 1)
      : s.copyWith(rightSets: s.rightSets! + 1);

  bool _isPlausible(BoardScore s) =>
      s.leftPoints >= 0 &&
      s.rightPoints >= 0 &&
      s.leftPoints <= config.maxPoints &&
      s.rightPoints <= config.maxPoints &&
      (!s.hasSets ||
          (s.leftSets! >= 0 &&
              s.rightSets! >= 0 &&
              s.leftSets! <= config.maxSets &&
              s.rightSets! <= config.maxSets));
}
