import 'package:flutter_test/flutter_test.dart';
import 'package:scoreboard_detection/src/model/board_reading.dart';
import 'package:scoreboard_detection/src/model/board_score.dart';
import 'package:scoreboard_detection/src/model/score_event.dart';
import 'package:scoreboard_detection/src/validation/score_validator.dart';

/// Feeds frames 100 ms apart, like a camera processed at 10 fps.
class Feeder {
  Feeder([
    ValidatorConfig config = const ValidatorConfig(confirmAfter: Duration.zero),
  ]) : validator = ScoreValidator(config: config);

  final ScoreValidator validator;
  final events = <ScoreEvent>[];
  var clock = DateTime.utc(2026, 10, 3, 12);

  /// Feeds [frames] readings of [score] (null = unreadable). Returns the
  /// events produced by these frames.
  List<ScoreEvent> show(BoardScore? score, {int frames = 1}) {
    final produced = <ScoreEvent>[];
    for (var i = 0; i < frames; i++) {
      clock = clock.add(const Duration(milliseconds: 100));
      final e = validator.add(
        score == null
            ? BoardReading.unreadable(capturedAt: clock)
            : BoardReading(capturedAt: clock, score: score, confidence: 0.9),
      );
      if (e != null) produced.add(e);
    }
    events.addAll(produced);
    return produced;
  }

  /// Syncs the validator on [score].
  void start(BoardScore score) {
    show(score, frames: 5);
    expect(validator.confirmed, score);
  }
}

BoardScore s(int l, int r, [int? gl, int? gr]) =>
    BoardScore(leftPoints: l, rightPoints: r, leftSets: gl, rightSets: gr);

void main() {
  test('first score needs syncFrames matching frames', () {
    final f = Feeder();
    expect(f.show(s(0, 0, 0, 0), frames: 4), isEmpty);
    final e = f.show(s(0, 0, 0, 0)).single;
    expect(e.type, ScoreEventType.sync);
    expect(e.sequence, 1);
    expect(e.previous, isNull);
  });

  test('a point is confirmed after 3 matching frames with latency', () {
    final f = Feeder()..start(s(3, 2, 0, 0));
    final lastOld = f.clock;
    expect(f.show(s(4, 2, 0, 0), frames: 2), isEmpty);
    final e = f.show(s(4, 2, 0, 0)).single;

    expect(e.type, ScoreEventType.point);
    expect(e.side, BoardSide.left);
    expect(e.score, s(4, 2, 0, 0));
    expect(e.previous, s(3, 2, 0, 0));
    expect(e.timing.changedAfter, lastOld);
    expect(
      e.timing.firstSeenAt,
      lastOld.add(const Duration(milliseconds: 100)),
    );
    expect(e.timing.framesConfirmed, 3);
    // Changed ~50 ms after the last old frame, confirmed 300 ms after it.
    expect(e.timing.estimatedLatency, const Duration(milliseconds: 250));
  });

  test('a point from a tie is a point, not a side swap', () {
    final f = Feeder()..start(s(2, 2, 0, 0));
    final playerAOnLeft = f.validator.playerAOnLeft;
    final e = f.show(s(2, 3, 0, 0), frames: 3).single;
    expect(e.type, ScoreEventType.point);
    expect(e.side, BoardSide.right);
    expect(e.mirrored, isFalse);
    expect(f.validator.playerAOnLeft, playerAOnLeft);
  });

  test('an impossible jump is held back, then accepted as a resync', () {
    final f = Feeder()..start(s(1, 3, 0, 0));
    expect(f.show(s(5, 3, 0, 0), frames: 10), isEmpty);
    expect(f.validator.confirmed, s(1, 3, 0, 0));

    // Still on the board after resyncAfter (3 s) -> trusted.
    final e = f.show(s(5, 3, 0, 0), frames: 25).single;
    expect(e.type, ScoreEventType.resync);
    expect(e.score, s(5, 3, 0, 0));
  });

  test('one misread frame does not delay a real change', () {
    final f = Feeder()..start(s(3, 3, 0, 0));
    f.show(s(4, 3, 0, 0));
    f.show(s(4, 8, 0, 0)); // misread
    f.show(s(4, 3, 0, 0));
    expect(f.events.length, 1);
    final e = f.show(s(4, 3, 0, 0)).single;
    expect(e.type, ScoreEventType.point);
  });

  test('reading the old score again discards candidates', () {
    final f = Feeder()..start(s(3, 3, 0, 0));
    f.show(s(4, 3, 0, 0), frames: 2);
    f.show(s(3, 3, 0, 0));
    expect(f.show(s(4, 3, 0, 0), frames: 2), isEmpty);
    expect(f.show(s(4, 3, 0, 0)), hasLength(1));
  });

  test('unreadable frames longer than maxFrameGap drop candidates', () {
    final f = Feeder()..start(s(3, 3, 0, 0));
    f.show(s(4, 3, 0, 0), frames: 2);
    f.show(null, frames: 8);
    expect(f.show(s(4, 3, 0, 0), frames: 2), isEmpty);
    expect(f.show(s(4, 3, 0, 0)), hasLength(1));
  });

  test('short occlusion keeps candidate', () {
    final f = Feeder()..start(s(3, 3, 0, 0));
    f.show(s(4, 3, 0, 0), frames: 2);
    f.show(null, frames: 3);
    expect(f.show(s(4, 3, 0, 0)), hasLength(1));
  });

  test('a correction needs more frames than a point', () {
    final f = Feeder()..start(s(6, 4, 0, 0));
    expect(f.show(s(5, 4, 0, 0), frames: 4), isEmpty);
    final e = f.show(s(5, 4, 0, 0)).single;
    expect(e.type, ScoreEventType.correction);
    expect(e.side, BoardSide.left);
  });

  test('deuce: 11-10 is still in play, 12-10 wins', () {
    final f = Feeder()..start(s(10, 10, 0, 0));
    expect(
      f.show(s(11, 10, 0, 0), frames: 3).single.type,
      ScoreEventType.point,
    );
    expect(
      f.show(s(12, 10, 0, 0), frames: 3).single.type,
      ScoreEventType.point,
    );
    // Set won: a further point is not legal.
    expect(f.show(s(13, 10, 0, 0), frames: 5), isEmpty);
  });

  group('set end', () {
    test('points reset and sets credited in one change, same ends', () {
      final f = Feeder()..start(s(10, 8, 0, 0));
      f.show(s(11, 8, 0, 0), frames: 3);
      final e = f.show(s(0, 0, 1, 0), frames: 3).single;
      expect(e.type, ScoreEventType.setEnd);
      expect(e.side, BoardSide.left);
      expect(e.mirrored, isFalse);
      expect(e.playerAOnLeft, isTrue);
    });

    test('players change ends: cards mirrored at reset', () {
      final f = Feeder()..start(s(10, 8, 0, 0));
      f.show(s(11, 8, 0, 0), frames: 3);
      final e = f.show(s(0, 0, 0, 1), frames: 3).single;
      expect(e.type, ScoreEventType.setEnd);
      expect(e.mirrored, isTrue);
      expect(e.side, BoardSide.right, reason: 'the winner is now on the right');
      expect(e.playerAOnLeft, isFalse);
      expect(e.playersJson()['A'], {'points': 0, 'sets': 1});
    });

    test('sets card flipped before points are reset', () {
      final f = Feeder()..start(s(10, 8, 0, 0));
      f.show(s(11, 8, 0, 0), frames: 3);
      expect(
        f.show(s(11, 8, 1, 0), frames: 3).single.type,
        ScoreEventType.setsUpdate,
      );
      expect(
        f.show(s(0, 0, 1, 0), frames: 3).single.type,
        ScoreEventType.setEnd,
      );
    });

    test('points reset before sets card is flipped', () {
      final f = Feeder()..start(s(10, 8, 0, 0));
      f.show(s(11, 8, 0, 0), frames: 3);
      // 0-0 (0-0) looks the same mirrored or not: guessed as mirrored.
      final end = f.show(s(0, 0, 0, 0), frames: 3).single;
      expect(end.type, ScoreEventType.setEnd);
      expect(end.playerAOnLeft, isFalse);
      // The set is credited on the left, so the winner (A) is still there.
      final update = f.show(s(0, 0, 1, 0), frames: 3).single;
      expect(update.type, ScoreEventType.setsUpdate);
      expect(update.mirrored, isFalse);
      expect(update.side, BoardSide.left);
      expect(update.playerAOnLeft, isTrue);
      // A second credit for the same set is not legal.
      expect(f.show(s(0, 0, 2, 0), frames: 5), isEmpty);
    });

    test('sets card flipped late, after the next set started', () {
      final f = Feeder()..start(s(10, 8, 0, 0));
      f.show(s(11, 8, 0, 0), frames: 3);
      f.show(s(0, 0, 0, 0), frames: 3);
      f.show(s(1, 0, 0, 0), frames: 3);
      final e = f.show(s(1, 0, 1, 0), frames: 3).single;
      expect(e.type, ScoreEventType.setsUpdate);
      expect(e.playerAOnLeft, isTrue);
    });

    test('sets credited on the guessed side confirms the swap', () {
      final f = Feeder()..start(s(10, 8, 0, 0));
      f.show(s(11, 8, 0, 0), frames: 3);
      f.show(s(0, 0, 0, 0), frames: 3);
      final e = f.show(s(0, 0, 0, 1), frames: 3).single;
      expect(e.type, ScoreEventType.setsUpdate);
      expect(e.side, BoardSide.right);
      expect(e.playerAOnLeft, isFalse);
      expect(e.playersJson()['A'], {'points': 0, 'sets': 1});
    });

    test('ambiguous mirror (sets become 1-1) follows the policy', () {
      final f = Feeder()..start(s(10, 8, 0, 1));
      f.show(s(11, 8, 0, 1), frames: 3);
      final e = f.show(s(0, 0, 1, 1), frames: 3).single;
      expect(e.mirrored, isTrue);
      expect(e.playerAOnLeft, isFalse);

      final g = Feeder(
        const ValidatorConfig(
          confirmAfter: Duration.zero,
          assumeSwapOnAmbiguousSetEnd: false,
        ),
      )..start(s(10, 8, 0, 1));
      g.show(s(11, 8, 0, 1), frames: 3);
      expect(g.show(s(0, 0, 1, 1), frames: 3).single.mirrored, isFalse);
    });

    test('board without set counters', () {
      final f = Feeder()..start(s(10, 5));
      f.show(s(11, 5), frames: 3);
      final e = f.show(s(0, 0), frames: 3).single;
      expect(e.type, ScoreEventType.setEnd);
      expect(e.score.hasSets, isFalse);
    });

    test('reset is not legal before the set is won', () {
      final f = Feeder()..start(s(10, 9, 0, 0));
      expect(f.show(s(0, 0, 1, 0), frames: 10), isEmpty);
    });
  });

  test('ends changed mid-set in the deciding set', () {
    final f = Feeder()..start(s(5, 3, 2, 2));
    final e = f.show(s(3, 5, 2, 2), frames: 3).single;
    expect(e.type, ScoreEventType.sideSwap);
    expect(e.playerAOnLeft, isFalse);

    // Player A is now on the right and scores.
    final p = f.show(s(3, 6, 2, 2), frames: 3).single;
    expect(p.side, BoardSide.right);
    expect(p.playersJson()['A'], {'points': 6, 'sets': 2});
  });

  test('low confidence and implausible readings are ignored', () {
    final f = Feeder()..start(s(3, 3, 0, 0));
    for (var i = 0; i < 5; i++) {
      f.clock = f.clock.add(const Duration(milliseconds: 100));
      expect(
        f.validator.add(
          BoardReading(
            capturedAt: f.clock,
            score: s(4, 3, 0, 0),
            confidence: 0.1,
          ),
        ),
        isNull,
      );
    }
    expect(f.show(s(4, 77, 0, 0), frames: 40), isEmpty);
  });

  group('one second of stability', () {
    test('a point is only accepted after the reading held for 1 s', () {
      final f = Feeder(const ValidatorConfig());
      f.show(s(0, 0, 0, 0), frames: 11); // sync also waits 1 s
      expect(f.validator.confirmed, s(0, 0, 0, 0));
      // 10 frames = 0.9 s of the new score: not yet.
      expect(f.show(s(1, 0, 0, 0), frames: 10), isEmpty);
      final e = f.show(s(1, 0, 0, 0)).single;
      expect(e.type, ScoreEventType.point);
      expect(e.timing.confirmationTime, const Duration(seconds: 1));
    });

    test('flicker back to the old score restarts the second', () {
      final f = Feeder(const ValidatorConfig());
      f.show(s(0, 0, 0, 0), frames: 11);
      f.show(s(1, 0, 0, 0), frames: 8);
      f.show(s(0, 0, 0, 0));
      expect(f.show(s(1, 0, 0, 0), frames: 10), isEmpty);
      expect(f.show(s(1, 0, 0, 0)), hasLength(1));
    });
  });

  test('event JSON', () {
    final f = Feeder()..start(s(3, 2, 1, 0));
    final e = f.show(s(3, 3, 1, 0), frames: 3).single;
    final json = e.toJson();
    expect(json['type'], 'point');
    expect(json['side'], 'right');
    expect(json['board'], {
      'left': {'points': 3, 'sets': 1},
      'right': {'points': 3, 'sets': 0},
    });
    expect(json['previousBoard'], isNotNull);
    expect((json['timing'] as Map)['estimatedLatencyMs'], 250);
  });
}
