import 'dart:collection';
import 'dart:math' as math;
import 'dart:typed_data';

import '../model/board_score.dart';
import '../model/score_event.dart';
import 'score_validator.dart';

/// What the counter reader saw in one camera frame.
///
/// Each counter is a probability distribution over [classes] classes: the
/// values 0 to 39, then [unreadable] (hidden, glare, blur, card mid-flip).
/// Frames where nothing could be read are still fed to the tracker so it
/// knows time is passing.
class CounterFrame {
  const CounterFrame({
    required this.capturedAt,
    this.leftPoints,
    this.rightPoints,
    this.leftSets,
    this.rightSets,
  });

  static const classes = 41;
  static const unreadable = 40;

  /// When the frame reached Dart (closest available proxy for capture time).
  final DateTime capturedAt;

  /// Null when the counter was not read at all in this frame, or the board
  /// has no such counter. A board whose frames never carry sets counters is
  /// tracked without sets.
  final List<double>? leftPoints, rightPoints, leftSets, rightSets;
}

/// How the score is expected to move, and how far the counter reader is
/// trusted.
///
/// The rates only need to be roughly right: a few clear frames outweigh them.
/// What they decide is how many frames it takes to believe an unlikely change.
class TrackerConfig {
  const TrackerConfig({
    this.confirmProbability = 0.999,
    this.beamWidth = 64,
    this.pointEvery = const Duration(seconds: 20),
    this.correctionEvery = const Duration(minutes: 10),
    this.setEndAfter = const Duration(seconds: 15),
    this.setsUpdateEvery = const Duration(minutes: 5),
    this.sideSwapEvery = const Duration(minutes: 30),
    this.resyncEvery = const Duration(minutes: 10),
    this.playableJumpAfter = const Duration(seconds: 1),
    this.unlikelyJumpAfter = const Duration(seconds: 8),
    this.correctionAfter = const Duration(seconds: 3),
    this.revertWithin = const Duration(seconds: 20),
    this.sureReading = 0.8,
    this.sureShare = 0.6,
    this.counterMisreadRate = 0.05,
    this.frameMisreadRate = 0.1,
    this.evidenceEvery = Duration.zero,
    this.supportWindow = const Duration(seconds: 15),
    this.minSupport = 0.1,
    this.minSupportFrames = 10,
    this.supportGrace = const Duration(seconds: 2),
  });

  /// A score is only confirmed once the tracker is at least this sure that
  /// the board shows it. On the phone's recording of ABM-CFEA, 0.95 let
  /// five wrong updates through in an hour and 0.999 none.
  final double confirmProbability;

  /// Number of scores followed one by one. The rest of the probability is
  /// only kept per counter, so a narrower beam is cheaper but slower to
  /// follow changes off the rules.
  final int beamWidth;

  /// Average time between two points of the same side.
  final Duration pointEvery;

  /// Average time between two points taken back on the same side.
  final Duration correctionEvery;

  /// Average time between the winning point of a set and the points being
  /// reset.
  final Duration setEndAfter;

  /// Average time between sets counter changes that are not part of a set
  /// end (a card flipped once the next set has started, or corrected).
  final Duration setsUpdateEvery;

  /// Average time between cards mirrored mid-set (players change ends at 5
  /// points in the deciding set).
  final Duration sideSwapEvery;

  /// Average time between board changes no rule explains: a stretch the
  /// camera missed, an umpire fixing several cards, a wrong start.
  final Duration resyncEvery;

  /// How long a jump play can explain must stay the most likely before it
  /// is confirmed: up to three points won in the same set, or a set end
  /// the camera missed. Short, so the score catches up quickly after a few
  /// misread seconds; [sureShare] keeps misreads out.
  final Duration playableJumpAfter;

  /// How long a jump play cannot explain must stay the most likely before
  /// it is confirmed: points going down by more than a correction, more
  /// than three points at once, sets changing mid-set. Readings go wrong in
  /// streaks (a player standing in front of the board, glare) that look
  /// exactly like such a jump, so it has to outlast them. A point or a
  /// correction that also mirrors the cards counts as a jump too: ends
  /// only change mid-set at 5 points in the deciding set, and then the
  /// cards are mirrored on their own. Either way, see [sureShare].
  final Duration unlikelyJumpAfter;

  /// How long a point taken back must stay the most likely before it is
  /// confirmed. A misread digit looks exactly like a correction, and some
  /// misreads are confident and last seconds (a Butterfly board's 1 read
  /// as 0 for 7-11 s at a time), while real corrections are rare (one in
  /// 426 points on the ABM-CFEA livestream). See also [sureShare].
  final Duration correctionAfter;

  /// Going back to the score before the last change within this time
  /// means one of the two changes was wrong, so it needs [sureShare] like a
  /// jump. The event says which change it undoes ([ScoreEvent.reverts]).
  final Duration revertWithin;

  /// A frame reads a counter surely when the reader gives the counter's
  /// value at least this probability.
  final double sureReading;

  /// Share of the frames backing a jump, a correction or a change that
  /// undoes the last one ([revertWithin]) in which each counter of the new
  /// score must be read surely ([sureReading]). Streaks of misreads are
  /// mostly unsure, or sure of different things; a board that really
  /// changed is read plainly.
  final double sureShare;

  /// Chance that one counter's reading is wrong however confident it is, so
  /// a single misread can never rule out the true value.
  final double counterMisreadRate;

  /// Chance that a whole frame is wrong (a shirt read as digits, a board
  /// half hidden), so one frame cannot make every counter jump at once.
  final double frameMisreadRate;

  /// Frames closer together than this are not separate evidence: a player
  /// in front of the board, glare or blur look the same in consecutive
  /// frames, and so does a misread. Each frame counts for its share of this
  /// time (with 500 ms, a frame 100 ms after the previous one counts a
  /// fifth), so what the tracker believes depends on how long the board was
  /// seen, not on the frame rate. Zero (the default) counts every frame
  /// fully.
  final Duration evidenceEvery;

  /// The confirmed score is [ScoreTracker.uncertain] when fewer than
  /// [minSupport] of the frames of the last [supportWindow] that read every
  /// counter read it: the board shows something else. It is only judged
  /// while at least [minSupportFrames] such frames are in the window; a
  /// board that cannot be seen leaves it as it was. On the phone's
  /// recording of ABM-CFEA this flagged 92 % of the time a wrong score was
  /// shown and 7 % of the time a right one was.
  final Duration supportWindow;
  final double minSupport;
  final int minSupportFrames;

  /// A score is not judged [ScoreTracker.uncertain] in its first moments:
  /// the frames just before it was confirmed showed the score it replaced.
  final Duration supportGrace;
}

/// A score the tracker is considering.
class TrackedScore {
  const TrackedScore({
    required this.score,
    required this.probability,
    this.frames = 0,
    this.stableFor = Duration.zero,
  });

  final BoardScore score;

  /// Probability that the board shows [score] now, 0 to 1.
  final double probability;

  /// Readable frames in which [score] was the most likely.
  final int frames;

  /// How long [score] has been the most likely, brief interruptions aside.
  final Duration stableFor;

  @override
  String toString() =>
      'TrackedScore($score, p=${probability.toStringAsFixed(3)}, '
      '$frames frames, ${stableFor.inMilliseconds} ms)';
}

/// Turns per-frame counter probabilities into confirmed score changes.
///
/// A hidden Markov model over board scores, filtered with a beam: the
/// [TrackerConfig.beamWidth] most likely scores are followed one by one.
/// Every frame each of them may stay, gain or lose a point, end the set
/// (points back to 0-0, maybe a set credited, maybe the cards mirrored) or
/// jump anywhere, with probabilities that grow with the time since the
/// previous frame. The frame then weighs each score by how well it matches
/// the reader's output. The probability left outside the beam is kept in two
/// parts: unexplained jumps spread evenly over every score, and the rest
/// (all of it at the start) as one distribution per counter, sharpened by the
/// same frames, so a score that joins the beam late brings what the earlier
/// frames said about it.
///
/// Because evidence accumulates across frames, a confidently wrong frame
/// only dents a score that many frames support, an unreadable stretch just
/// lets the likely scores spread out, and the board is followed through
/// changes that were never seen directly.
///
/// A score is confirmed when it is the most likely, with probability at least
/// [TrackerConfig.confirmProbability], and has been the most likely in the
/// readable frames of the last [ValidatorConfig.confirmAfter] (one frame at a
/// time may disagree: that is what a single misread looks like), and most of
/// those frames matched it better than the runner-up. Probability alone is
/// not enough: right after two identical misreads the filter is briefly sure
/// of them, but they never last. Jumps that are not one legal step from the
/// confirmed score wait [TrackerConfig.playableJumpAfter], those play
/// cannot explain [TrackerConfig.unlikelyJumpAfter], corrections
/// [TrackerConfig.correctionAfter], and these, like a change that undoes the
/// last one, need most of their frames to read the new score surely.
/// Events mean the same as [ScoreValidator]'s and are classified the same
/// way, except that [ScoreTiming.framesConfirmed] counts the readable frames
/// in which the new score was the most likely. [ValidatorConfig.minConfidence]
/// is not used: unsure readings simply weigh less.
///
/// Once confirmed, a score stays until the next change, but the tracker
/// keeps checking it against the frames: [uncertain] says when the board
/// no longer shows it, and a [ScoreEventType.status] event when that
/// changes.
class ScoreTracker {
  ScoreTracker({
    this.config = const ValidatorConfig(),
    this.tracking = const TrackerConfig(),
  }) : _maxPoints = math.min(config.maxPoints, CounterFrame.unreadable - 1),
       _maxSets = math.min(config.maxSets, 15),
       _pointRate = _perSecond(tracking.pointEvery),
       _correctionRate = _perSecond(tracking.correctionEvery),
       _setEndRate = _perSecond(tracking.setEndAfter),
       _setsRate = _perSecond(tracking.setsUpdateEvery),
       _swapRate = _perSecond(tracking.sideSwapEvery),
       _resyncRate = _perSecond(tracking.resyncEvery) {
    for (var c = 0; c < 4; c++) {
      final values = (c < 2 ? _maxPoints : _maxSets) + 1;
      _likelihoods[c] = Float64List(values);
      _marginals[c] = Float64List(values);
      _droppedByValue[c] = Float64List(values);
    }
    _resetOutside();
  }

  final ValidatorConfig config;
  final TrackerConfig tracking;

  final int _maxPoints, _maxSets;
  final double _pointRate, _correctionRate, _setEndRate, _setsRate;
  final double _swapRate, _resyncRate;

  /// Whether the board has sets counters; null until a counter is seen.
  bool? _hasSets;

  /// Followed scores, most likely first, with their probabilities.
  Map<int, _Hypothesis> _beam = {};

  /// Probability outside the beam, part one: [_outsideScale] times the
  /// product of [_marginals] (one distribution over the values of each
  /// counter), the scores in [_beam] left out. Everything at the start; later
  /// the scores dropped from the beam.
  double _outsideScale = 1;
  final _marginals = List<Float64List>.filled(4, Float64List(0));

  /// Probability outside the beam, part two: unexplained jumps, spread evenly
  /// over every score. Kept apart because a product of per-counter
  /// distributions cannot spread probability evenly: it would favour scores
  /// one counter away from the current one thousands of times over.
  double _spread = 0;

  // Scores dropped from the beam in this frame, by counter value.
  double _dropped = 0;
  final _droppedByValue = List<Float64List>.filled(4, Float64List(0));

  DateTime? _lastFrameAt;

  /// Capture time of the frame before the current one: a score reached in
  /// this frame changed after it.
  DateTime _changedAfter = DateTime.fromMicrosecondsSinceEpoch(0);

  /// The score that has been the most likely in the latest readable frames.
  _Run? _run;

  /// A score that was the most likely in the latest readable frame instead
  /// of [_run]'s: a misread if [_run]'s score comes back next frame.
  _Run? _challenger;

  BoardScore? _confirmed;
  int? _confirmedKey;
  bool _playerAOnLeft = true;
  int _sequence = 0;

  /// The score confirmed before [_confirmed], when [_confirmed] replaced it,
  /// and the event that did.
  int? _previousKey;
  DateTime? _changedAt;
  int? _changeSequence;

  /// Frames of the last [TrackerConfig.supportWindow] that read every
  /// counter, and whether they read the confirmed score; how many did.
  final _support = ListQueue<(DateTime, bool)>();
  int _agreeing = 0;
  bool _uncertain = false;

  /// Side that has won the current set but whose sets counter has not been
  /// increased yet.
  BoardSide? _uncreditedWin;

  /// The last set end could not tell whether the cards were mirrored, and
  /// the sets counter has not settled it yet.
  bool _swapGuessed = false;

  // Per-frame likelihood of every value of each counter (left points, right
  // points, left sets, right sets), which counters were present and read,
  // and scratch space for the outside update.
  final _likelihoods = List<Float64List>.filled(4, Float64List(0));
  final _present = List<bool>.filled(4, false);
  final _read = List<bool>.filled(4, false);
  final _norms = Float64List(4);
  final _means = Float64List(4);

  /// This frame's most likely class for each counter, and its probability.
  final _top = Int32List(4);
  final _topProbability = Float64List(4);
  double _garbage = 1;

  /// How much this frame counts as evidence (see
  /// [TrackerConfig.evidenceEvery]): each counter's likelihoods are raised
  /// to this power.
  double _weight = 1;

  // Scratch space for the moves out of one score.
  final _moveKeys = List<int>.filled(16, 0);
  final _moveRates = Float64List(16);
  int _moveCount = 0;

  BoardScore? get confirmed => _confirmed;
  bool get playerAOnLeft => _playerAOnLeft;

  /// The board no longer shows the [confirmed] score: see
  /// [TrackerConfig.supportWindow].
  bool get uncertain => _uncertain;

  /// The score waiting to be confirmed, if any (a list, like
  /// [ScoreValidator.pending]).
  List<TrackedScore> get pending => [
    if (_run case final run? when run.key != _confirmedKey) _tracked(run.key),
  ];

  /// Every followed score, most likely first.
  List<TrackedScore> get hypotheses => [
    for (final key in _beam.keys) _tracked(key),
  ];

  void reset() {
    _hasSets = null;
    _beam = {};
    _resetOutside();
    _lastFrameAt = null;
    _run = null;
    _challenger = null;
    _confirmed = null;
    _confirmedKey = null;
    _playerAOnLeft = true;
    _sequence = 0;
    _previousKey = null;
    _changedAt = null;
    _changeSequence = null;
    _support.clear();
    _agreeing = 0;
    _uncertain = false;
    _uncreditedWin = null;
    _swapGuessed = false;
  }

  /// Feeds one frame. Returns an event when this frame confirms a change.
  ScoreEvent? add(CounterFrame frame) {
    final now = frame.capturedAt;
    final last = _lastFrameAt;
    _lastFrameAt = now;
    _changedAfter = last ?? now;
    if (!_learnLayout(frame)) return null;

    // Clamped so a phone left locked for an hour is simply "anything may
    // have happened".
    final dt = last == null
        ? 0.0
        : (now.difference(last).inMicroseconds / 1e6).clamp(0.0, 600.0);
    final every = tracking.evidenceEvery.inMicroseconds / 1e6;
    _weight = last == null || every <= 0 ? 1.0 : math.min(1.0, dt / every);
    final read = _readCounters(frame);

    // Long gaps are split so several points can happen in between.
    final steps = dt <= 1 ? 1 : math.min(dt.ceil(), 8);
    var next = _beam;
    for (var i = 0; i < steps; i++) {
      next = _predict(next.values, dt / steps);
      if (i < steps - 1) next = _prune(next);
    }
    _flushOutside();

    if (read) _propose(next);
    // Scores joining the beam bring their share of the outside probability.
    final even = _spread / _stateCount;
    for (final h in next.values) {
      if (!_beam.containsKey(h.key)) {
        _add(h, _outsideScale * _share(h.key) + even, null);
        _spread -= even;
      }
    }

    for (final h in next.values) {
      h.mass *= h.emission = _emission(h.key);
    }
    _observeOutside();

    _beam = _prune(next);
    _flushOutside();
    var total = _outsideMass;
    for (final h in _beam.values) {
      total += h.mass;
    }
    if (!(total > 0) || !total.isFinite) {
      // Cannot happen with misread rates above 0; start over rather than
      // divide by zero.
      _beam = {};
      _resetOutside();
      return null;
    }
    for (final h in _beam.values) {
      h.mass /= total;
      if (read) h.firstSeenAt ??= now;
    }
    _outsideScale /= total;
    _spread /= total;

    final event = read ? _decide(now) : null;
    final status = _judgeSupport(now);
    return event ?? status;
  }

  /// Decides from the first frames whether the board has sets counters.
  /// Returns false while nothing has been seen.
  bool _learnLayout(CounterFrame f) {
    final sets = f.leftSets != null || f.rightSets != null;
    if (sets && _hasSets != true) {
      if (_hasSets == false) {
        // Sets counters showed up late: every score followed so far lacked
        // them.
        _beam = {};
        _resetOutside();
        _run = _challenger = null;
      }
      _hasSets = true;
    } else if (_hasSets == null &&
        (f.leftPoints != null || f.rightPoints != null)) {
      _hasSets = false;
    }
    return _hasSets != null;
  }

  /// Turns the reader's probabilities into the likelihood of every value,
  /// and returns whether any counter could actually be read.
  ///
  /// A counter that shows value v produces "v" most of the time, sometimes
  /// "cannot read" (which says nothing about v), and with
  /// [TrackerConfig.counterMisreadRate] anything at all. The likelihoods are
  /// then weighed by how much this frame counts ([_weight]).
  bool _readCounters(CounterFrame f) {
    const uniform = 1 / CounterFrame.classes;
    final misread = tracking.counterMisreadRate;
    final weight = _weight;
    final counters = [f.leftPoints, f.rightPoints, f.leftSets, f.rightSets];
    var anyRead = false;
    _garbage = 1;
    for (var c = 0; c < 4; c++) {
      final p = counters[c];
      _present[c] = p != null && (c < 2 || _hasSets!);
      _read[c] = false;
      if (!_present[c]) continue;
      assert(p!.length == CounterFrame.classes);
      var sum = 0.0;
      for (final q in p!) {
        sum += q;
      }
      if (!(sum > 0)) {
        _present[c] = false;
        continue;
      }
      final hidden = p[CounterFrame.unreadable] / sum;
      var top = 0;
      for (var v = 1; v < p.length; v++) {
        if (p[v] > p[top]) top = v;
      }
      _top[c] = top;
      _topProbability[c] = p[top] / sum;
      _read[c] = hidden < 0.5;
      anyRead |= _read[c];
      final table = _likelihoods[c];
      var mean = 0.0;
      for (var v = 0; v < table.length; v++) {
        final l =
            (1 - misread) * (p[v] / sum + hidden * uniform) + misread * uniform;
        mean += table[v] = weight == 1 ? l : math.pow(l, weight).toDouble();
      }
      _means[c] = mean / table.length;
      _garbage *= weight == 1 ? uniform : math.pow(uniform, weight);
    }
    return anyRead;
  }

  /// The counters of [key] this frame reads, and those it reads surely
  /// ([TrackerConfig.sureReading]), as bits (1 << counter).
  (int, int) _sureCounters(int key) {
    final values = [key & 63, key >> 6 & 63, key >> 12 & 15, key >> 16 & 15];
    var seen = 0, sure = 0;
    for (var c = 0; c < 4; c++) {
      if (!_present[c]) continue;
      seen |= 1 << c;
      if (_top[c] == values[c] &&
          _topProbability[c] >= tracking.sureReading) {
        sure |= 1 << c;
      }
    }
    return (seen, sure);
  }

  /// Likelihood of this frame if the board shows [key]: either the frame is
  /// right (counters independently right or misread) or it is garbage
  /// whatever the board shows.
  double _emission(int key) {
    var l = 1.0;
    if (_present[0]) l *= _likelihoods[0][key & 63];
    if (_present[1]) l *= _likelihoods[1][key >> 6 & 63];
    if (_present[2]) l *= _likelihoods[2][key >> 12 & 15];
    if (_present[3]) l *= _likelihoods[3][key >> 16 & 15];
    final garbage = tracking.frameMisreadRate;
    return (1 - garbage) * l + garbage * _garbage;
  }

  /// Moves every followed score forward by [dt] seconds. [beam] is sorted,
  /// most likely first.
  Map<int, _Hypothesis> _predict(Iterable<_Hypothesis> beam, double dt) {
    final next = <int, _Hypothesis>{};
    double? negligible;
    for (final h in beam) {
      _moves(h.key);
      var rate = _resyncRate;
      for (var i = 0; i < _moveCount; i++) {
        rate += _moveRates[i];
      }
      final change = rate > 0 ? 1 - math.exp(-rate * dt) : 0.0;
      _add(_entry(next, h.key), h.mass * (1 - change), h);
      if (change == 0) continue;
      // Where a hopeless score could go is not worth following: most of
      // the beam, most of the time.
      negligible ??= h.mass * 1e-9;
      if (h.mass < negligible) {
        _spread += h.mass * change;
        continue;
      }
      final scale = h.mass * change / rate;
      for (var i = 0; i < _moveCount; i++) {
        final to = _moveKeys[i];
        _add(_entry(next, to), _moveRates[i] * scale, null);
      }
      // A jump anywhere lands, on average, outside the beam.
      _spread += _resyncRate * scale;
    }
    return next;
  }

  _Hypothesis _entry(Map<int, _Hypothesis> map, int key) =>
      map[key] ??= _Hypothesis(key, _changedAfter);

  /// Adds [mass] reaching [h] this frame, from [from] if the score stayed
  /// the same, else by a change now. The largest contribution names the
  /// path whose timing an event reports.
  void _add(_Hypothesis h, double mass, _Hypothesis? from) {
    h.mass += mass;
    if (mass <= h.strongest) return;
    h.strongest = mass;
    if (from != null) {
      h.changedAfter = from.changedAfter;
      h.firstSeenAt = from.firstSeenAt;
    } else {
      h.changedAfter = _changedAfter;
      h.firstSeenAt = null;
    }
  }

  /// Fills [_moveKeys] and [_moveRates] with every change [key] allows, as
  /// rates per second.
  void _moves(int key) {
    _moveCount = 0;
    final lp = key & 63, rp = key >> 6 & 63;
    final ls = key >> 12 & 15, rs = key >> 16 & 15;
    final hasSets = _hasSets!;
    final winner = _winnerOf(lp, rp);
    if (winner == null) {
      if (lp < _maxPoints) _move(key, _pack(lp + 1, rp, ls, rs), _pointRate);
      if (rp < _maxPoints) _move(key, _pack(lp, rp + 1, ls, rs), _pointRate);
    } else {
      // Points back to 0-0, the set maybe credited at the same time, the
      // cards maybe mirrored as players change ends.
      final leftWon = winner == BoardSide.left;
      final canCredit = hasSets && (leftWon ? ls : rs) < _maxSets;
      final share = _setEndRate / (canCredit ? 4 : 2);
      _move(key, _pack(0, 0, ls, rs), share);
      _move(key, _pack(0, 0, rs, ls), share);
      if (canCredit) {
        final cl = leftWon ? ls + 1 : ls, cr = leftWon ? rs : rs + 1;
        _move(key, _pack(0, 0, cl, cr), share);
        _move(key, _pack(0, 0, cr, cl), share);
        // Sets card flipped before the points are reset.
        _move(key, _pack(lp, rp, cl, cr), _setEndRate);
      }
    }
    if (lp > 0) _move(key, _pack(lp - 1, rp, ls, rs), _correctionRate);
    if (rp > 0) _move(key, _pack(lp, rp - 1, ls, rs), _correctionRate);
    if (hasSets) {
      if (ls < _maxSets) _move(key, _pack(lp, rp, ls + 1, rs), _setsRate);
      if (rs < _maxSets) _move(key, _pack(lp, rp, ls, rs + 1), _setsRate);
    }
    _move(key, _pack(rp, lp, rs, ls), _swapRate);
  }

  void _move(int from, int to, double rate) {
    if (to == from || rate <= 0) return;
    _moveKeys[_moveCount] = to;
    _moveRates[_moveCount++] = rate;
  }

  /// Adds the scores this frame reads directly, and the outside's best
  /// guess, so the tracker can reach a score its rules did not predict (a
  /// wrong start, a missed stretch).
  void _propose(Map<int, _Hypothesis> next) {
    final best = _beam.isEmpty ? null : _beam.keys.first;
    final values = [
      for (var c = 0; c < 4; c++)
        _candidates(c, best == null ? null : _valueOf(best, c)),
    ];
    for (final a in values[0]) {
      for (final b in values[1]) {
        for (final c in values[2]) {
          for (final d in values[3]) {
            _entry(next, _pack(a, b, c, d));
          }
        }
      }
    }
  }

  /// Values worth trying for counter [c]: the one or two this frame reads
  /// (or the current best guess [current] when it could not be read), and
  /// the value the outside distribution favours.
  List<int> _candidates(int c, int? current) {
    if (c >= 2 && !_hasSets!) return const [0];
    final values = <int>[];
    if (_read[c]) {
      final table = _likelihoods[c];
      var first = 0, second = -1;
      for (var v = 1; v < table.length; v++) {
        if (table[v] > table[first]) {
          second = first;
          first = v;
        } else if (second < 0 || table[v] > table[second]) {
          second = v;
        }
      }
      values.add(first);
      if (second >= 0 && table[second] > table[first] / 10) values.add(second);
    } else if (current != null) {
      values.add(current);
    }
    final q = _marginals[c];
    var likely = 0;
    for (var v = 1; v < q.length; v++) {
      if (q[v] > q[likely]) likely = v;
    }
    if (!values.contains(likely)) values.add(likely);
    return values;
  }

  /// Keeps the [TrackerConfig.beamWidth] most likely scores and hands the
  /// rest to the outside.
  Map<int, _Hypothesis> _prune(Map<int, _Hypothesis> next) {
    final sorted = next.values.toList()
      ..sort((a, b) => b.mass.compareTo(a.mass));
    final floor = sorted.isEmpty ? 0.0 : sorted.first.mass * 1e-12;
    final kept = <int, _Hypothesis>{};
    for (final h in sorted) {
      if (kept.length < tracking.beamWidth && h.mass > floor) {
        h.strongest = 0;
        kept[h.key] = h;
      } else {
        // The outside already counts its own share of this score once it
        // leaves the beam; only the excess is added.
        final extra = h.mass - _outsideScale * _share(h.key);
        if (extra > 0) {
          _dropped += extra;
          for (var c = 0; c < _counterCount; c++) {
            _droppedByValue[c][_valueOf(h.key, c)] += extra;
          }
        }
      }
    }
    return kept;
  }

  /// Adds the scores dropped from the beam to the per-counter distributions.
  void _flushOutside() {
    if (_dropped == 0) return;
    final total = _outsideScale + _dropped;
    final keep = _outsideScale / total;
    for (var c = 0; c < _counterCount; c++) {
      final q = _marginals[c], dropped = _droppedByValue[c];
      for (var v = 0; v < q.length; v++) {
        q[v] = q[v] * keep + dropped[v] / total;
        dropped[v] = 0;
      }
    }
    _outsideScale = total;
    _dropped = 0;
  }

  /// Weighs the outside probability by this frame, like the beam: each
  /// counter's distribution is sharpened by what the frame read, as far as
  /// the frame is likely to be right at all, and the evenly spread part
  /// gets the average likelihood of all scores.
  void _observeOutside() {
    final garbage = tracking.frameMisreadRate * _garbage;
    var average = 1 - tracking.frameMisreadRate;
    for (var c = 0; c < 4; c++) {
      if (_present[c]) average *= _means[c];
    }
    _spread *= average + garbage;

    var right = 1 - tracking.frameMisreadRate;
    for (var c = 0; c < 4; c++) {
      if (!_present[c]) continue;
      final q = _marginals[c], l = _likelihoods[c];
      var z = 0.0;
      for (var v = 0; v < q.length; v++) {
        z += q[v] * l[v];
      }
      _norms[c] = z;
      right *= z;
    }
    final total = right + garbage;
    final w = right / total;
    for (var c = 0; c < 4; c++) {
      if (!_present[c]) continue;
      final q = _marginals[c], l = _likelihoods[c], z = _norms[c];
      for (var v = 0; v < q.length; v++) {
        // Values ruled out long ago are dropped before they become
        // denormal; the evenly spread part still covers them.
        final x = q[v] * (1 - w + w * l[v] / z);
        q[v] = x < 1e-200 ? 0 : x;
      }
    }
    _outsideScale *= total;
  }

  /// Probability that the board shows a score outside the beam.
  double get _outsideMass {
    var inBeam = 0.0;
    for (final key in _beam.keys) {
      inBeam += _share(key);
    }
    return _outsideScale * math.max(0, 1 - inBeam) + _spread;
  }

  /// Number of scores the board can show.
  int get _stateCount {
    final points = (_maxPoints + 1) * (_maxPoints + 1);
    return _hasSets! ? points * (_maxSets + 1) * (_maxSets + 1) : points;
  }

  /// Weight of [key] in the outside distribution, as if it covered every
  /// score.
  double _share(int key) {
    var q = _marginals[0][key & 63] * _marginals[1][key >> 6 & 63];
    if (_hasSets!) {
      q *= _marginals[2][key >> 12 & 15] * _marginals[3][key >> 16 & 15];
    }
    return q;
  }

  /// Nothing known: every score equally likely.
  void _resetOutside() {
    _outsideScale = 1;
    _spread = _dropped = 0;
    for (var c = 0; c < 4; c++) {
      final q = _marginals[c];
      q.fillRange(0, q.length, 1 / q.length);
      _droppedByValue[c].fillRange(0, q.length, 0);
    }
  }

  int get _counterCount => _hasSets! ? 4 : 2;

  ScoreEvent? _decide(DateTime now) {
    if (_beam.isEmpty) return null;
    final best = _beam.values.first;
    // After two identical misreads the filter needs a few right frames to
    // come back, so a wrong score can stay the most likely with only those
    // two frames for it. What the frames themselves say is counted apart.
    final runnerUp = _beam.length > 1 ? _beam.values.elementAt(1) : null;
    final supported = runnerUp == null || best.emission >= runnerUp.emission;
    final sure = _sureCounters(best.key);
    var run = _run;
    // Like the validator's candidates, a run ends when nothing was read for
    // longer than maxFrameGap: being the best guess behind a player's back
    // is no evidence.
    if (run != null && now.difference(run.lastBestAt) > config.maxFrameGap) {
      run = _challenger = null;
    }
    if (run == null) {
      run = _run = _Run(best.key, now);
    } else if (run.key == best.key) {
      _challenger = null;
    } else {
      // One frame with another best score is what a single misread looks
      // like: forgiven. A second one ends the run, and the newcomer's run
      // starts from its first frame.
      final forgive = _challenger == null;
      final challenger = _challenger?.key == best.key
          ? _challenger!
          : _Run(best.key, now);
      if (forgive) {
        _challenger = challenger
          ..count(now, supported: supported, sure: sure);
        return null;
      }
      run = _run = challenger;
      _challenger = null;
    }
    run.count(now, supported: supported, sure: sure);

    if (best.key == _confirmedKey || best.mass < tracking.confirmProbability) {
      return null;
    }
    final score = _unpack(best.key);
    final current = _confirmed;
    final match = current == null ? null : _match(current, score);
    final type = current == null
        ? ScoreEventType.sync
        : match?.step.type ?? ScoreEventType.resync;
    // Ends change mid-set only in the deciding set, with the cards mirrored
    // on their own: a point or a correction that also mirrors them is
    // treated like a jump.
    final mirroredStep =
        match != null &&
        match.mirrored &&
        type != ScoreEventType.setEnd &&
        type != ScoreEventType.sideSwap;
    final jump =
        (type == ScoreEventType.resync && current != null) || mirroredStep;
    var hold = !jump
        ? config.confirmAfter
        : _playable(current!, score)
        ? tracking.playableJumpAfter
        : tracking.unlikelyJumpAfter;
    if (type == ScoreEventType.correction && hold < tracking.correctionAfter) {
      hold = tracking.correctionAfter;
    }
    // Back to the score before the last change, soon after it: one of the
    // two was wrong.
    final reverts =
        best.key == _previousKey &&
        now.difference(_changedAt!) < tracking.revertWithin;
    if ((jump || reverts || type == ScoreEventType.correction) &&
        !run.sureOf(tracking.sureShare)) {
      return null;
    }
    final frames = switch (type) {
      ScoreEventType.sync || ScoreEventType.resync => config.syncFrames,
      ScoreEventType.correction => config.correctionConfirmFrames,
      _ => config.confirmFrames,
    };
    if (now.difference(run.since) < hold ||
        run.frames < frames ||
        run.support * 2 <= run.frames) {
      return null;
    }
    return _accept(best, score, run, now, type, match, reverts: reverts);
  }

  ScoreEvent _accept(
    _Hypothesis best,
    BoardScore score,
    _Run run,
    DateTime now,
    ScoreEventType type,
    _Match? match, {
    required bool reverts,
  }) {
    final previous = _confirmed;
    final sequence = ++_sequence;
    final undone = reverts ? _changeSequence : null;
    _previousKey = _confirmedKey;
    _changedAt = now;
    _changeSequence = sequence;
    _uncertain = false;
    _confirmed = score;
    _confirmedKey = best.key;
    _run = _challenger = null;

    final step = match?.step;
    final mirrored = match?.mirrored ?? false;
    if (step == null) {
      // sync / resync: nothing is known about how we got here.
      _uncreditedWin = score.hasSets ? _winner(score) : null;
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
    final firstSeenAt = best.firstSeenAt ?? now;
    final changedAfter = best.changedAfter.isAfter(firstSeenAt)
        ? firstSeenAt
        : best.changedAfter;
    return ScoreEvent(
      sequence: sequence,
      type: type,
      score: score,
      previous: previous,
      side: side == null ? null : (mirrored ? side.opposite : side),
      mirrored: mirrored,
      playerAOnLeft: _playerAOnLeft,
      confidence: run.sureShare,
      reverts: undone,
      timing: ScoreTiming(
        changedAfter: changedAfter,
        firstSeenAt: firstSeenAt,
        confirmedAt: now,
        framesConfirmed: run.frames,
      ),
    );
  }

  /// Notes whether this frame read the confirmed score, and returns a
  /// [ScoreEventType.status] event when that changes whether it is
  /// [uncertain].
  ScoreEvent? _judgeSupport(DateTime now) {
    final key = _confirmedKey, changedAt = _changedAt;
    if (key == null || changedAt == null) return null;
    var all = true, agrees = true;
    for (var c = 0; c < _counterCount; c++) {
      if (!_present[c] || _top[c] == CounterFrame.unreadable) {
        all = false;
        break;
      }
      if (_top[c] != _valueOf(key, c)) agrees = false;
    }
    if (all) {
      _support.add((now, agrees));
      if (agrees) _agreeing++;
    }
    final from = now.subtract(tracking.supportWindow);
    while (_support.isNotEmpty && _support.first.$1.isBefore(from)) {
      if (_support.removeFirst().$2) _agreeing--;
    }
    if (now.difference(changedAt) < tracking.supportGrace) return null;

    final read = _support.length;
    // Too little of the board seen to judge: as it was.
    if (read < tracking.minSupportFrames) return null;
    final uncertain = _agreeing < tracking.minSupport * read;
    if (uncertain == _uncertain) return null;
    _uncertain = uncertain;
    final score = _confirmed!;
    return ScoreEvent(
      sequence: ++_sequence,
      type: ScoreEventType.status,
      score: score,
      previous: score,
      side: null,
      mirrored: false,
      playerAOnLeft: _playerAOnLeft,
      confidence: read == 0 ? 0 : _agreeing / read,
      uncertain: uncertain,
      timing: ScoreTiming(
        changedAfter: now,
        firstSeenAt: now,
        confirmedAt: now,
        framesConfirmed: _agreeing,
      ),
    );
  }

  // Legal steps between confirmed scores, as in ScoreValidator, so events
  // are classified the same way (except that a plain step is preferred over
  // a mirrored one).

  _Match? _match(BoardScore from, BoardScore to) {
    final steps = _steps(from);
    // Plain steps first: from 2-2, 2-3 is a point for the right, not a point
    // for the left with the cards mirrored.
    for (final step in steps) {
      if (step.type == ScoreEventType.sideSwap || step.result != to) continue;
      if (step.type == ScoreEventType.setEnd && to.isSymmetric) {
        // Board looks the same mirrored or not (0-0, sets 1-1).
        return (
          step: step,
          mirrored: config.assumeSwapOnAmbiguousSetEnd,
          guessed: true,
        );
      }
      return (step: step, mirrored: false, guessed: false);
    }
    for (final step in steps) {
      if (step.result.mirrored() != to) continue;
      // Mirroring a symmetric board changes nothing.
      if (step.type == ScoreEventType.sideSwap && from.isSymmetric) continue;
      return (step: step, mirrored: true, guessed: false);
    }
    return null;
  }

  /// Whether play can explain going from [from] to [to] in one jump: up to
  /// three points won in the same set, or the set ending (points back to
  /// 0-0, maybe a set credited) when it was at most two points from ending.
  /// Either way the cards may have been mirrored.
  bool _playable(BoardScore from, BoardScore to) {
    final sets = from.hasSets && to.hasSets;
    for (final t in [to, to.mirrored()]) {
      final sameSets =
          !sets || (t.leftSets == from.leftSets && t.rightSets == from.rightSets);
      final left = t.leftPoints - from.leftPoints;
      final right = t.rightPoints - from.rightPoints;
      if (sameSets && left >= 0 && right >= 0 && left + right <= 3) {
        return true;
      }
      if (t.leftPoints == 0 && t.rightPoints == 0 && _endsWithin(from, 2)) {
        if (!sets) return true;
        final dl = t.leftSets! - from.leftSets!;
        final dr = t.rightSets! - from.rightSets!;
        if (dl >= 0 && dr >= 0 && dl + dr <= 1) return true;
      }
    }
    return false;
  }

  /// Whether one side can win the set within [points] more points.
  bool _endsWithin(BoardScore s, int points) {
    final win = config.pointsToWinSet;
    for (final (a, b) in [
      (s.leftPoints, s.rightPoints),
      (s.rightPoints, s.leftPoints),
    ]) {
      final needed = math.max(win, b + 2) - a;
      if (needed <= points) return true;
    }
    return false;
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

  BoardSide? _winnerOf(int left, int right) {
    final lead = left - right;
    if (left >= config.pointsToWinSet && lead >= config.winBy) {
      return BoardSide.left;
    }
    if (right >= config.pointsToWinSet && -lead >= config.winBy) {
      return BoardSide.right;
    }
    return null;
  }

  static BoardScore _credit(BoardScore s, BoardSide side) =>
      side == BoardSide.left
      ? s.copyWith(leftSets: s.leftSets! + 1)
      : s.copyWith(rightSets: s.rightSets! + 1);

  // Scores are packed into ints so the beam is a plain map: 6 bits per
  // points counter, 4 per sets counter (0 on boards without them).
  static int _pack(int lp, int rp, int ls, int rs) =>
      lp | rp << 6 | ls << 12 | rs << 16;

  static int _valueOf(int key, int counter) => switch (counter) {
    0 => key & 63,
    1 => key >> 6 & 63,
    2 => key >> 12 & 15,
    _ => key >> 16 & 15,
  };

  BoardScore _unpack(int key) => BoardScore(
    leftPoints: key & 63,
    rightPoints: key >> 6 & 63,
    leftSets: _hasSets! ? key >> 12 & 15 : null,
    rightSets: _hasSets! ? key >> 16 & 15 : null,
  );

  TrackedScore _tracked(int key) {
    final run = _run?.key == key ? _run : null;
    return TrackedScore(
      score: _unpack(key),
      probability: _beam[key]?.mass ?? 0,
      frames: run?.frames ?? 0,
      stableFor: run == null
          ? Duration.zero
          : run.lastBestAt.difference(run.since),
    );
  }

  static double _perSecond(Duration d) => 1e6 / math.max(1, d.inMicroseconds);
}

/// One followed score and the most likely way the board got there.
class _Hypothesis {
  _Hypothesis(this.key, this.changedAfter);

  final int key;
  double mass = 0;

  /// Largest single contribution to [mass] in the current frame.
  double strongest = 0;

  /// How well the current frame alone matches this score.
  double emission = 1;

  /// Capture time of the last frame before the most likely path reached
  /// this score.
  DateTime changedAfter;

  /// First readable frame since then; null while none was.
  DateTime? firstSeenAt;
}

/// A score being the most likely, frame after frame.
class _Run {
  _Run(this.key, this.since) : lastBestAt = since;

  final int key;
  final DateTime since;
  DateTime lastBestAt;

  /// Readable frames in which [key] was the most likely.
  int frames = 0;

  /// Those of [frames] that, on their own, matched [key] at least as well as
  /// the runner-up.
  int support = 0;

  /// For each counter: frames that had it, and those that read it surely
  /// as [key]'s value.
  final _seen = Int32List(4), _sure = Int32List(4);

  void count(
    DateTime now, {
    required bool supported,
    required (int, int) sure,
  }) {
    lastBestAt = now;
    frames++;
    if (supported) support++;
    final (seen, read) = sure;
    for (var c = 0; c < 4; c++) {
      if (seen & 1 << c != 0) _seen[c]++;
      if (read & 1 << c != 0) _sure[c]++;
    }
  }

  /// The lowest share, over the counters, of the frames that had a counter
  /// and read it surely as [key]'s value; 0 if no frame had any.
  double get sureShare {
    double? lowest;
    for (var c = 0; c < 4; c++) {
      if (_seen[c] == 0) continue;
      final share = _sure[c] / _seen[c];
      if (lowest == null || share < lowest) lowest = share;
    }
    return lowest ?? 0;
  }

  /// Whether each counter was read surely in at least [share] of the frames
  /// that had it.
  bool sureOf(double share) {
    var any = false;
    for (var c = 0; c < 4; c++) {
      if (_seen[c] == 0) continue;
      any = true;
      if (_sure[c] < share * _seen[c]) return false;
    }
    return any;
  }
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
