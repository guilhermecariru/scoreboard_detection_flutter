import 'dart:math';

import 'package:flutter_test/flutter_test.dart';
import 'package:scoreboard_detection/src/model/board_score.dart';
import 'package:scoreboard_detection/src/model/score_event.dart';
import 'package:scoreboard_detection/src/validation/score_tracker.dart';
import 'package:scoreboard_detection/src/validation/score_validator.dart';

BoardScore s(int l, int r, [int? gl, int? gr]) =>
    BoardScore(leftPoints: l, rightPoints: r, leftSets: gl, rightSets: gr);

const frameTime = Duration(milliseconds: 100);
const second = Duration(seconds: 1);

/// How the simulated reader gets a frame confidently wrong (p = 0.9).
enum Misread {
  /// Every counter of the frame reads a random wrong value.
  wholeFrame,

  /// One counter reads a random wrong value.
  oneCounter,

  /// One counter reads the next value up: the misread most easily mistaken
  /// for a real point.
  nextValue,
}

/// A board filmed at 10 fps (or every [interval]) and read by a noisy
/// counter reader.
class Camera {
  Camera({
    int seed = 1,
    this.misreadRate = 0,
    this.misread = Misread.wholeFrame,
    this.interval = frameTime,
    this.unsureRate = 0.15,
    ValidatorConfig config = const ValidatorConfig(),
  }) : rng = Random(seed),
       tracker = ScoreTracker(config: config);

  final ScoreTracker tracker;
  final Duration interval;
  final Random rng;
  final double misreadRate;
  final Misread misread;

  /// Share of right readings that are unsure (45-80 % on the value; the
  /// rest are 80-99 %, as the phone's reader on a clear board).
  final double unsureRate;
  final events = <ScoreEvent>[];

  /// [ScoreEventType.status] events, kept apart from the score changes in
  /// [events] and in what [show] and [hide] return.
  final statuses = <ScoreEvent>[];
  var clock = DateTime.utc(2026, 10, 4, 12);
  var frames = 0;

  /// Capture time of the first frame of each score shown.
  final shownAt = <DateTime>[];
  final shown = <BoardScore>[];
  bool _hasSets = true;

  /// Films [score] for [duration]. Returns the events it produced.
  List<ScoreEvent> show(
    BoardScore score, [
    Duration duration = const Duration(seconds: 4),
  ]) {
    _hasSets = score.hasSets;
    shown.add(score);
    shownAt.add(clock.add(interval));
    return _film(duration, () => _frame(score));
  }

  /// Films the board hidden for [duration]: counters either not read at
  /// all, or read as "cannot read".
  List<ScoreEvent> hide(Duration duration, {bool asUnreadable = false}) =>
      _film(
        duration,
        () => asUnreadable
            ? CounterFrame(
                capturedAt: clock,
                leftPoints: _hidden(),
                rightPoints: _hidden(),
                leftSets: _hasSets ? _hidden() : null,
                rightSets: _hasSets ? _hidden() : null,
              )
            : CounterFrame(capturedAt: clock),
      );

  List<ScoreEvent> _film(Duration duration, CounterFrame Function() frame) {
    final produced = <ScoreEvent>[];
    final n = duration.inMicroseconds ~/ interval.inMicroseconds;
    for (var i = 0; i < n; i++) {
      clock = clock.add(interval);
      frames++;
      final e = tracker.add(frame());
      if (e == null) continue;
      if (e.type == ScoreEventType.status) {
        statuses.add(e);
      } else {
        produced.add(e);
      }
    }
    events.addAll(produced);
    return produced;
  }

  CounterFrame _frame(BoardScore score) {
    final values = [
      score.leftPoints,
      score.rightPoints,
      if (score.hasSets) ...[score.leftSets!, score.rightSets!],
    ];
    final wrong = rng.nextDouble() < misreadRate;
    final victim = rng.nextInt(values.length);
    final readings = [
      for (var c = 0; c < values.length; c++)
        !wrong || (misread != Misread.wholeFrame && c != victim)
            ? _clear(values[c])
            : _wrong(
                misread == Misread.nextValue
                    ? (values[c] < 39 ? values[c] + 1 : values[c] - 1)
                    : (values[c] + 1 + rng.nextInt(39)) % 40,
              ),
    ];
    return CounterFrame(
      capturedAt: clock,
      leftPoints: readings[0],
      rightPoints: readings[1],
      leftSets: score.hasSets ? readings[2] : null,
      rightSets: score.hasSets ? readings[3] : null,
    );
  }

  /// A right reading: sure (80-99 % on the value) or, with [unsureRate],
  /// unsure (45-80 %); a random runner-up, the rest spread over every class
  /// including "cannot read".
  List<double> _clear(int value) {
    final p = List<double>.filled(CounterFrame.classes, 0);
    final top = rng.nextDouble() < unsureRate
        ? 0.45 + 0.35 * rng.nextDouble()
        : 0.8 + 0.19 * rng.nextDouble();
    var rest = 1 - top;
    final runnerUp = (value + 1 + rng.nextInt(39)) % 40;
    final second = rest * 0.6 * rng.nextDouble();
    p[value] = top;
    p[runnerUp] = second;
    rest -= second;
    for (var i = 0; i < p.length; i++) {
      p[i] += rest / p.length;
    }
    return p;
  }

  List<double> _wrong(int value) => _peak(value, 0.9);

  List<double> _hidden() => _peak(CounterFrame.unreadable, 0.95);

  static List<double> _peak(int at, double p) {
    final rest = (1 - p) / (CounterFrame.classes - 1);
    return [for (var i = 0; i < CounterFrame.classes; i++) i == at ? p : rest];
  }

  /// Checks that event [e] confirmed the score first shown at [shownAt]
  /// [shownIndex] between [min] and [max] after it appeared, and that its
  /// estimated change time is within [estimate] (default: one frame; zero
  /// skips the check) of the real one: the board changed between the
  /// previous frame and [shownAt].
  void expectTimely(
    ScoreEvent e,
    int shownIndex, {
    Duration min = second,
    Duration max = const Duration(milliseconds: 1500),
    Duration? estimate,
  }) {
    estimate ??= interval;
    final at = shownAt[shownIndex];
    final latency = e.timing.confirmedAt.difference(at);
    expect(latency, greaterThanOrEqualTo(min), reason: '$e');
    expect(latency, lessThanOrEqualTo(max), reason: '$e');
    if (estimate == Duration.zero) return;
    final changedAt = at.subtract(interval ~/ 2);
    final error = e.timing.estimatedChangeAt.difference(changedAt).abs();
    expect(error, lessThanOrEqualTo(estimate), reason: '$e');
  }
}

typedef Expected = (ScoreEventType, BoardScore);

/// How long a change must stay before it is confirmed.
Duration holdFor(ScoreEventType type) => type == ScoreEventType.correction
    ? const TrackerConfig().correctionAfter
    : second;

/// Films [script]'s scores: each for 4 s, a correction for 8 s (it waits
/// [TrackerConfig.correctionAfter], and a corrected board stays up at least
/// a rally).
void film(Camera cam) {
  for (final (type, score) in script) {
    cam.show(
      score,
      Duration(seconds: type == ScoreEventType.correction ? 8 : 4),
    );
  }
}

List<Expected> summary(List<ScoreEvent> events) => [
  for (final e in events) (e.type, e.score),
];

/// A set end, a few points and a correction, every score shown for 4 s.
final script = <Expected>[
  (ScoreEventType.sync, s(8, 7, 1, 0)),
  (ScoreEventType.point, s(9, 7, 1, 0)),
  (ScoreEventType.point, s(9, 8, 1, 0)),
  (ScoreEventType.point, s(10, 8, 1, 0)),
  (ScoreEventType.point, s(11, 8, 1, 0)),
  (ScoreEventType.setEnd, s(0, 0, 2, 0)),
  (ScoreEventType.point, s(1, 0, 2, 0)),
  (ScoreEventType.point, s(1, 1, 2, 0)),
  (ScoreEventType.point, s(2, 1, 2, 0)),
  (ScoreEventType.correction, s(1, 1, 2, 0)),
  (ScoreEventType.point, s(1, 2, 2, 0)),
];

void main() {
  test('clean match: every change confirmed once, about 1 s after it', () {
    final cam = Camera();
    final scores = [
      s(0, 0, 0, 0),
      s(1, 0, 0, 0),
      s(1, 1, 0, 0),
      s(2, 1, 0, 0),
      s(2, 2, 0, 0),
      s(2, 3, 0, 0),
      s(3, 3, 0, 0),
    ];
    for (final score in scores) {
      cam.show(score);
    }

    expect(cam.events.map((e) => e.score), scores);
    expect(cam.events.map((e) => e.type), [
      ScoreEventType.sync,
      for (var i = 1; i < scores.length; i++) ScoreEventType.point,
    ]);
    expect(cam.events.map((e) => e.side), [
      null,
      BoardSide.left,
      BoardSide.right,
      BoardSide.left,
      BoardSide.right,
      BoardSide.right,
      BoardSide.left,
    ]);
    expect(cam.events.map((e) => e.sequence), [1, 2, 3, 4, 5, 6, 7]);
    for (var i = 0; i < cam.events.length; i++) {
      final e = cam.events[i];
      expect(e.previous, i == 0 ? null : scores[i - 1]);
      // The share of the confirming frames that read the score surely.
      expect(e.confidence, inInclusiveRange(0.5, 1.0));
      expect(e.uncertain, isFalse);
      expect(e.reverts, isNull);
      expect(e.playerAOnLeft, isTrue);
      expect(e.timing.framesConfirmed, greaterThanOrEqualTo(10));
      if (i > 0) cam.expectTimely(e, i);
    }
    // The first score is confirmed 1 s after the board was first read.
    expect(
      cam.events.first.timing.confirmedAt.difference(cam.shownAt.first),
      lessThanOrEqualTo(const Duration(milliseconds: 1500)),
    );
    // The board always showed the confirmed score.
    expect(cam.statuses, isEmpty);
  });

  test('the scripted set: exact events with noisy readings', () {
    for (var seed = 1; seed <= 5; seed++) {
      final cam = Camera(seed: seed);
      film(cam);
      expect(summary(cam.events), script, reason: 'seed $seed');
      for (var i = 1; i < cam.events.length; i++) {
        final hold = holdFor(cam.events[i].type);
        cam.expectTimely(
          cam.events[i],
          i,
          min: hold,
          max: hold + const Duration(milliseconds: 500),
        );
      }
      // The correction came 4 s after the point it takes back.
      final correction = cam.events[9];
      expect(correction.type, ScoreEventType.correction);
      expect(correction.reverts, cam.events[8].sequence);
      expect(cam.events.where((e) => e.reverts != null), [correction]);
    }
  });

  group('10% of frames confidently wrong', () {
    for (final misread in Misread.values) {
      test('${misread.name}: no wrong event, no missed change', () {
        for (var seed = 1; seed <= 10; seed++) {
          final cam = Camera(seed: seed, misreadRate: 0.1, misread: misread);
          film(cam);
          expect(summary(cam.events), script, reason: 'seed $seed');
          for (var i = 1; i < cam.events.length; i++) {
            // A misread can hide the first frame of a change, or show the
            // next value a frame early.
            final hold = holdFor(cam.events[i].type);
            cam.expectTimely(
              cam.events[i],
              i,
              min: hold - const Duration(milliseconds: 200),
              max: hold * 2 + second,
              estimate: const Duration(milliseconds: 350),
            );
          }
        }
      });
    }

    for (final fps in [30, 5]) {
      test('at $fps fps', () {
        for (final misread in Misread.values) {
          for (var seed = 1; seed <= 5; seed++) {
            final cam = Camera(
              seed: seed,
              misreadRate: 0.1,
              misread: misread,
              interval: Duration(microseconds: 1000000 ~/ fps),
            );
            film(cam);
            expect(
              summary(cam.events),
              script,
              reason: '${misread.name} seed $seed',
            );
          }
        }
      });
    }

    test('a misread that keeps coming back is never confirmed', () {
      // 30% of frames read 6-3 while the board shows 5-3.
      final cam = Camera(seed: 3, misreadRate: 0.3, misread: Misread.nextValue);
      cam.show(s(5, 3, 0, 0), const Duration(seconds: 60));
      expect(summary(cam.events), [(ScoreEventType.sync, s(5, 3, 0, 0))]);
    });
  });

  group('occlusion', () {
    for (final asUnreadable in [false, true]) {
      final how = asUnreadable ? '"cannot read"' : 'not read';
      test('$how for 20 s while two points are played', () {
        final cam = Camera();
        cam.show(s(5, 3, 1, 0));
        expect(
          cam.hide(const Duration(seconds: 20), asUnreadable: asUnreadable),
          isEmpty,
        );
        expect(cam.tracker.confirmed, s(5, 3, 1, 0));
        // Nothing seen says nothing against the score.
        expect(cam.tracker.uncertain, isFalse);
        final after = cam.show(s(7, 3, 1, 0), const Duration(seconds: 6));

        expect(summary(after), [(ScoreEventType.resync, s(7, 3, 1, 0))]);
        expect(after.single.uncertain, isFalse);
        expect(cam.tracker.uncertain, isFalse);
        // Two points play can explain: the jump waits playableJumpAfter.
        cam.expectTimely(
          after.single,
          1,
          min: second,
          max: const Duration(milliseconds: 1500),
          estimate: Duration.zero,
        );
        // The change happened somewhere behind the players.
        expect(
          after.single.timing.changedAfter.isBefore(
            cam.shownAt[1].subtract(const Duration(seconds: 19)),
          ),
          isTrue,
        );
        expect(after.single.timing.firstSeenAt, cam.shownAt[1]);
      });
    }

    test('one point behind the players is still a point', () {
      final cam = Camera();
      cam.show(s(5, 3, 1, 0));
      cam.hide(const Duration(seconds: 20));
      final e = cam.show(s(5, 4, 1, 0)).single;
      expect(e.type, ScoreEventType.point);
      expect(e.side, BoardSide.right);
      cam.expectTimely(e, 1, estimate: Duration.zero);
      // Somewhere behind the players.
      expect(
        e.timing.changedAfter.isBefore(cam.shownAt[1].subtract(second * 19)),
        isTrue,
      );
      expect(e.timing.firstSeenAt, cam.shownAt[1]);
    });

    test('nothing changes behind the players: no event', () {
      final cam = Camera(misreadRate: 0.1);
      cam.show(s(5, 3, 1, 0));
      cam.hide(const Duration(seconds: 30), asUnreadable: true);
      expect(cam.show(s(5, 3, 1, 0), const Duration(seconds: 10)), isEmpty);
      // A hidden board is no reason to doubt the score.
      expect(cam.statuses, isEmpty);
    });

    test('with misreads around it', () {
      for (var seed = 1; seed <= 5; seed++) {
        final cam = Camera(seed: seed, misreadRate: 0.1);
        cam.show(s(5, 3, 1, 0));
        cam.hide(const Duration(seconds: 20));
        cam.show(s(7, 3, 1, 0), const Duration(seconds: 6));
        expect(summary(cam.events), [
          (ScoreEventType.sync, s(5, 3, 1, 0)),
          (ScoreEventType.resync, s(7, 3, 1, 0)),
        ], reason: 'seed $seed');
      }
    });

    test('half the board hidden: no confirmation until all of it is seen', () {
      final cam = Camera();
      cam.show(s(5, 3, 1, 0));
      // Right counters hidden for 30 s while the left side scores.
      final hiddenRight = <ScoreEvent>[];
      for (var i = 0; i < 300; i++) {
        cam.clock = cam.clock.add(frameTime);
        final e = cam.tracker.add(
          CounterFrame(
            capturedAt: cam.clock,
            leftPoints: Camera._peak(6, 0.9),
            leftSets: Camera._peak(1, 0.9),
          ),
        );
        if (e != null && e.type != ScoreEventType.status) hiddenRight.add(e);
      }
      // The right side may have scored too: 6-3 is not certain.
      expect(hiddenRight, isEmpty);
      // No frame reads the whole board: too little to doubt 5-3.
      expect(cam.tracker.uncertain, isFalse);
      final e = cam.show(s(6, 3, 1, 0)).single;
      expect(e.type, ScoreEventType.point);
    });
  });

  group('set end', () {
    test('10-8 -> 11-8 -> 0-0 (1-0), same ends', () {
      final cam = Camera();
      cam.show(s(10, 8, 0, 0));
      cam.show(s(11, 8, 0, 0));
      final e = cam.show(s(0, 0, 1, 0)).single;
      expect(e.type, ScoreEventType.setEnd);
      expect(e.side, BoardSide.left);
      expect(e.mirrored, isFalse);
      expect(e.playerAOnLeft, isTrue);
      expect(e.previous, s(11, 8, 0, 0));
      cam.expectTimely(e, 2);
    });

    test('10-8 -> 11-8 -> 0-0 (0-1), players change ends', () {
      final cam = Camera();
      cam.show(s(10, 8, 0, 0));
      cam.show(s(11, 8, 0, 0));
      final e = cam.show(s(0, 0, 0, 1)).single;
      expect(e.type, ScoreEventType.setEnd);
      expect(e.mirrored, isTrue);
      expect(e.side, BoardSide.right, reason: 'the winner is now on the right');
      expect(e.playerAOnLeft, isFalse);
      expect(e.playersJson()['A'], {'points': 0, 'sets': 1});
      cam.expectTimely(e, 2);

      // Player A, now on the right, scores.
      final p = cam.show(s(0, 1, 0, 1)).single;
      expect(p.side, BoardSide.right);
      expect(p.playersJson()['A'], {'points': 1, 'sets': 1});
    });

    test('sets card flipped before the points are reset', () {
      final cam = Camera();
      cam.show(s(10, 8, 0, 0));
      cam.show(s(11, 8, 0, 0));
      cam.show(s(11, 8, 1, 0));
      cam.show(s(0, 0, 1, 0));
      expect(summary(cam.events).skip(2), [
        (ScoreEventType.setsUpdate, s(11, 8, 1, 0)),
        (ScoreEventType.setEnd, s(0, 0, 1, 0)),
      ]);
    });

    test('points reset before the sets card is flipped', () {
      final cam = Camera();
      cam.show(s(10, 8, 0, 0));
      cam.show(s(11, 8, 0, 0));
      final end = cam.show(s(0, 0, 0, 0)).single;
      expect(end.type, ScoreEventType.setEnd);
      expect(end.playerAOnLeft, isFalse, reason: 'ambiguous: swap assumed');
      final update = cam.show(s(0, 0, 1, 0)).single;
      expect(update.type, ScoreEventType.setsUpdate);
      expect(update.side, BoardSide.left);
      expect(update.playerAOnLeft, isTrue);
    });

    test('board without set counters', () {
      final cam = Camera();
      cam.show(s(10, 5));
      cam.show(s(11, 5));
      final e = cam.show(s(0, 0)).single;
      expect(e.type, ScoreEventType.setEnd);
      expect(e.score.hasSets, isFalse);
      expect(cam.events.first.score, s(10, 5));
    });

    test('a reset before the set is won is held back as a resync', () {
      final cam = Camera();
      cam.show(s(10, 9, 0, 0));
      final e = cam.show(s(0, 0, 1, 0)).single;
      expect(e.type, ScoreEventType.resync);
      // Off the rules, but play can explain it (a point missed, then the
      // reset): it waits playableJumpAfter.
      cam.expectTimely(
        e,
        1,
        min: second,
        max: const Duration(seconds: 2),
        estimate: const Duration(milliseconds: 500),
      );
    });
  });

  group('correction', () {
    test('5-3 -> 6-3 -> 5-3 undoes the point', () {
      final cam = Camera();
      cam.show(s(5, 3, 0, 0));
      final point = cam.show(s(6, 3, 0, 0)).single;
      final e = cam.show(s(5, 3, 0, 0), const Duration(seconds: 6)).single;
      expect(e.type, ScoreEventType.correction);
      expect(e.side, BoardSide.left);
      expect(e.previous, s(6, 3, 0, 0));
      expect(e.reverts, point.sequence);
      // A misread digit looks the same: corrections wait correctionAfter.
      cam.expectTimely(
        e,
        2,
        min: const TrackerConfig().correctionAfter,
        max: const Duration(milliseconds: 3500),
      );
      expect(e.toJson()['reverts'], point.sequence);
    });

    test('long after the point: still waits, undoes nothing', () {
      final cam = Camera();
      cam.show(s(5, 3, 0, 0));
      cam.show(s(6, 3, 0, 0), const Duration(seconds: 25));
      final e = cam.show(s(5, 3, 0, 0), const Duration(seconds: 6)).single;
      expect(e.type, ScoreEventType.correction);
      expect(e.reverts, isNull);
      cam.expectTimely(
        e,
        2,
        min: const TrackerConfig().correctionAfter,
        max: const Duration(milliseconds: 3500),
      );
    });

    test('read unsurely: never confirmed', () {
      final cam = Camera(unsureRate: 1);
      cam.show(s(5, 3, 0, 0));
      cam.show(s(6, 3, 0, 0), const Duration(seconds: 25));
      expect(cam.show(s(5, 3, 0, 0), const Duration(seconds: 20)), isEmpty);
      expect(cam.tracker.confirmed, s(6, 3, 0, 0));
    });

    test('with the cards mirrored: held like a jump play cannot explain', () {
      final cam = Camera();
      cam.show(s(2, 4, 0, 0));
      // 4-1 is 1-4 (the left side losing a point) mirrored.
      expect(
        cam.show(s(4, 1, 0, 0), const Duration(milliseconds: 7800)),
        isEmpty,
      );
      final e = cam.show(s(4, 1, 0, 0), const Duration(seconds: 2)).single;
      expect(e.type, ScoreEventType.correction);
      expect(e.mirrored, isTrue);
    });
  });

  group('a point with the cards mirrored', () {
    test('waits playableJumpAfter', () {
      final cam = Camera();
      cam.show(s(4, 3, 2, 2));
      // 5-3, and the players change ends at 5 in the deciding set.
      final e = cam.show(s(3, 5, 2, 2)).single;
      expect(e.type, ScoreEventType.point);
      expect(e.mirrored, isTrue);
      expect(e.playerAOnLeft, isFalse);
      cam.expectTimely(e, 1);
    });

    test('read unsurely: never confirmed', () {
      final cam = Camera(unsureRate: 1);
      cam.show(s(4, 3, 2, 2));
      expect(cam.show(s(3, 5, 2, 2), const Duration(seconds: 20)), isEmpty);
    });
  });

  test('a point shown for less than a second is never confirmed', () {
    final cam = Camera();
    cam.show(s(5, 3, 0, 0));
    expect(cam.show(s(6, 3, 0, 0), const Duration(milliseconds: 800)), isEmpty);
    final pending = cam.tracker.pending.single;
    expect(pending.score, s(6, 3, 0, 0));
    expect(pending.probability, greaterThan(0.95));
    expect(pending.stableFor, greaterThan(const Duration(milliseconds: 500)));
    expect(cam.show(s(5, 3, 0, 0)), isEmpty);
    expect(cam.tracker.pending, isEmpty);
  });

  test('hypotheses: most likely first, probabilities add up to at most 1', () {
    final cam = Camera(misreadRate: 0.1);
    cam.show(s(5, 3, 1, 0));
    cam.hide(const Duration(seconds: 10));
    final all = cam.tracker.hypotheses;
    expect(all.first.score, s(5, 3, 1, 0));
    expect(all.length, lessThanOrEqualTo(const TrackerConfig().beamWidth));
    // Behind the players the score may have moved on: the beam spreads.
    expect(all.first.probability, inExclusiveRange(0.3, 0.95));
    expect(all.map((h) => h.score), contains(s(6, 3, 1, 0)));
    expect(all.map((h) => h.score), contains(s(5, 4, 1, 0)));
    for (var i = 1; i < all.length; i++) {
      expect(all[i].probability, lessThanOrEqualTo(all[i - 1].probability));
    }
    final total = all.fold(0.0, (sum, h) => sum + h.probability);
    expect(total, inInclusiveRange(0.9, 1.0 + 1e-9));
  });

  test('a point from a tied score is not a side swap', () {
    // From 2-2, 2-3 is also "a point for the left, cards mirrored".
    final cam = Camera();
    cam.show(s(2, 2, 1, 1));
    final e = cam.show(s(2, 3, 1, 1)).single;
    expect(e.type, ScoreEventType.point);
    expect(e.side, BoardSide.right);
    expect(e.mirrored, isFalse);
    expect(e.playerAOnLeft, isTrue);
  });

  test('ends changed mid-set in the deciding set', () {
    final cam = Camera();
    cam.show(s(5, 3, 2, 2));
    final e = cam.show(s(3, 5, 2, 2)).single;
    expect(e.type, ScoreEventType.sideSwap);
    expect(e.mirrored, isTrue);
    expect(e.playerAOnLeft, isFalse);
  });

  group('start', () {
    test('mid-match: one sync', () {
      final cam = Camera();
      final events = cam.show(s(7, 4, 1, 0), const Duration(seconds: 10));
      expect(summary(events), [(ScoreEventType.sync, s(7, 4, 1, 0))]);
      expect(events.single.previous, isNull);
      expect(events.single.sequence, 1);
      cam.expectTimely(events.single, 0);
    });

    test('mid-match with misreads: one sync', () {
      for (var seed = 1; seed <= 5; seed++) {
        final cam = Camera(seed: seed, misreadRate: 0.1);
        final events = cam.show(s(7, 4, 1, 0), const Duration(seconds: 10));
        expect(summary(events), [(ScoreEventType.sync, s(7, 4, 1, 0))]);
      }
    });

    test('behind a player: sync only once the whole board is read', () {
      final cam = Camera();
      cam.hide(const Duration(seconds: 5), asUnreadable: true);
      expect(cam.tracker.confirmed, isNull);
      final events = cam.show(s(7, 4, 1, 0));
      expect(summary(events), [(ScoreEventType.sync, s(7, 4, 1, 0))]);
      cam.expectTimely(events.single, 0);
    });

    test('the first frames alone are not enough', () {
      final cam = Camera();
      cam.show(s(7, 4, 1, 0), const Duration(milliseconds: 300));
      expect(cam.hide(const Duration(seconds: 3)), isEmpty);
      expect(cam.tracker.confirmed, isNull);
    });

    test('sets counters that show up late', () {
      final cam = Camera();
      expect(cam.show(s(5, 3)).single.score, s(5, 3));
      // The board did have sets counters: the score is re-read with them.
      final e = cam.show(s(5, 3, 1, 0), const Duration(seconds: 5)).single;
      expect(e.type, ScoreEventType.resync);
      expect(e.score, s(5, 3, 1, 0));
    });

    test('reset starts a new session', () {
      final cam = Camera();
      cam.show(s(7, 4, 1, 0));
      cam.tracker.reset();
      expect(cam.tracker.confirmed, isNull);
      final e = cam.show(s(2, 2, 0, 0)).single;
      expect(e.type, ScoreEventType.sync);
      expect(e.sequence, 1);
    });
  });

  test('a jump play explains waits playableJumpAfter', () {
    final cam = Camera();
    cam.show(s(1, 3, 0, 0));
    expect(
      cam.show(s(3, 3, 0, 0), const Duration(milliseconds: 800)),
      isEmpty,
    );
    final e = cam.show(s(3, 3, 0, 0), second).single;
    expect(e.type, ScoreEventType.resync);
  });

  test('a jump play cannot explain waits unlikelyJumpAfter', () {
    final cam = Camera();
    cam.show(s(9, 7, 0, 0));
    expect(
      cam.show(s(1, 1, 0, 0), const Duration(milliseconds: 7800)),
      isEmpty,
    );
    final e = cam.show(s(1, 1, 0, 0), const Duration(seconds: 2)).single;
    expect(e.type, ScoreEventType.resync);
  });

  test('a player in front of the board read as another score for seconds '
      'changes nothing', () {
    final cam = Camera();
    cam.show(s(9, 7, 0, 0));
    // What a shirt or an arm reads as (seen at ABM-CFEA, 1:13:00): 5 s of
    // the same wrong score, longer than resyncAfter, then something else.
    expect(cam.show(s(1, 1, 0, 0), const Duration(seconds: 5)), isEmpty);
    expect(cam.show(s(1, 7, 0, 0), const Duration(seconds: 2)), isEmpty);
    expect(cam.show(s(9, 7, 0, 0)), isEmpty);
    expect(cam.tracker.confirmed, s(9, 7, 0, 0));
  });

  test('a new match is followed once its board has been read for a while',
      () {
    final cam = Camera();
    cam.show(s(9, 7, 2, 1));
    // Every score of the new match is far from the last one: the board has
    // to be read plainly for unlikelyJumpAfter first, as at the start of a
    // match.
    expect(cam.show(s(0, 0, 0, 0), const Duration(seconds: 6)), isEmpty);
    expect(cam.show(s(0, 0, 0, 0), const Duration(seconds: 3)), isNotEmpty);
    for (final score in [s(1, 0, 0, 0), s(1, 1, 0, 0), s(2, 1, 0, 0)]) {
      expect(cam.show(score, const Duration(seconds: 4)), isNotEmpty);
    }
    expect(cam.tracker.confirmed, s(2, 1, 0, 0));
  });

  test('a jump read unsurely is not confirmed however long it lasts', () {
    final cam = Camera(unsureRate: 1);
    cam.show(s(9, 7, 0, 0));
    expect(cam.show(s(1, 1, 0, 0), const Duration(seconds: 20)), isEmpty);
    // But the board no longer shows 9-7, which the scanner can say.
    final status = cam.statuses.single;
    expect(status.uncertain, isTrue);
    expect(status.score, s(9, 7, 0, 0));
    expect(status.previous, s(9, 7, 0, 0));
    expect(status.confidence, lessThan(0.1));
    expect(status.sequence, 2);
    // Once nearly all of the 4 s of 9-7 have left the 15 s window.
    final after = status.timing.confirmedAt.difference(cam.shownAt[1]);
    expect(after, greaterThanOrEqualTo(second * 12));
    expect(after, lessThanOrEqualTo(second * 15));
    expect(status.toJson()['uncertain'], isTrue);

    // The board shows 9-7 again: confirmed again, still no change.
    expect(cam.show(s(9, 7, 0, 0)), isEmpty);
    expect(cam.statuses.map((e) => e.uncertain), [true, false]);
    expect(cam.statuses.last.sequence, 3);
    expect(cam.tracker.uncertain, isFalse);
  });

  test('frames far apart: points in between are believable', () {
    final cam = Camera();
    cam.show(s(3, 3, 0, 0));
    // The camera stalls for 30 s: one frame, then the board moved on.
    cam.clock = cam.clock.add(const Duration(seconds: 30));
    final e = cam.show(s(4, 4, 0, 0)).single;
    expect(e.type, ScoreEventType.resync);
    expect(cam.tracker.confirmed, s(4, 4, 0, 0));
  });

  test('10,000 frames of a long match, quickly and without wrong events', () {
    final rng = Random(7);
    final cam = Camera(seed: 7, misreadRate: 0.1);
    var score = s(0, 0, 0, 0);
    final watch = Stopwatch()..start();
    var newMatch = false;
    while (cam.frames < 10000) {
      // A new match's 0-0 stays up a while before the first point.
      cam.show(
        score,
        Duration(milliseconds: newMatch ? 10000 : 3000 + rng.nextInt(3000)),
      );
      newMatch = false;
      if (rng.nextInt(8) == 0) cam.hide(const Duration(seconds: 5));
      final winner = score.setWinner();
      if (winner == BoardSide.left) {
        score = s(0, 0, score.leftSets! + 1, score.rightSets!);
      } else if (winner == BoardSide.right) {
        score = s(0, 0, score.leftSets!, score.rightSets! + 1);
      } else if (rng.nextBool()) {
        score = score.copyWith(leftPoints: score.leftPoints + 1);
      } else {
        score = score.copyWith(rightPoints: score.rightPoints + 1);
      }
      if (score.leftSets! + score.rightSets! > 6) {
        score = s(0, 0, 0, 0);
        newMatch = true;
      }
    }
    watch.stop();
    final perFrame = watch.elapsedMicroseconds / cam.frames;
    // ignore: avoid_print
    print(
      '${cam.frames} frames in ${watch.elapsedMilliseconds} ms '
      '(${perFrame.toStringAsFixed(1)} µs/frame), ${cam.events.length} events',
    );
    expect(watch.elapsed, lessThan(const Duration(seconds: 5)));

    // Every event is a score that was shown, in the order it was shown.
    var at = 0;
    for (final e in cam.events) {
      while (at < cam.shown.length && cam.shown[at] != e.score) {
        at++;
      }
      expect(at, lessThan(cam.shown.length), reason: 'never shown: $e');
    }
    expect(cam.events.length, greaterThan(cam.shown.length * 0.9));
  });
}
