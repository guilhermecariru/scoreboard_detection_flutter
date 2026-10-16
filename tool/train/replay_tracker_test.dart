// Replays the score tracker on the counter reader's output saved by a phone
// benchmark run (example/lib/benchmark.dart, counters.bin), so tracker
// settings can be compared without the phone:
//
//   RUN=<run dir> OUT=<dir> [CONFIRM_P=0.999] [PLAYABLE_AFTER=1] \
//   flutter test tool/train/replay_tracker_test.dart
//
// Other knobs (seconds or numbers, defaults from TrackerConfig and
// ValidatorConfig): CONFIRM_AFTER, UNLIKELY_AFTER, CORRECTION_AFTER,
// REVERT_WITHIN, SURE_READING, SURE_SHARE, FRAME_MISREAD, COUNTER_MISREAD,
// EVIDENCE_EVERY, SUPPORT_WINDOW, MIN_SUPPORT, SUPPORT_GRACE.
//
// Writes OUT/frames.tsv and OUT/events.jsonl like the benchmark, for
// tool/train/score_record.py.

import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:scoreboard_detection/scoreboard_detection.dart';

void main() {
  final env = Platform.environment;
  final run = env['RUN'], out = env['OUT'];
  if (run == null || out == null) return; // only when run as a tool

  test('replay the tracker on $run', () {
    double? number(String name) =>
        env[name] == null ? null : double.parse(env[name]!);
    Duration seconds(String name, Duration fallback) {
      final s = number(name);
      return s == null
          ? fallback
          : Duration(microseconds: (s * 1e6).round());
    }

    const v = ValidatorConfig();
    const t = TrackerConfig();
    final validator = ValidatorConfig(
      confirmAfter: seconds('CONFIRM_AFTER', v.confirmAfter),
    );
    final tracking = TrackerConfig(
      confirmProbability: number('CONFIRM_P') ?? t.confirmProbability,
      frameMisreadRate: number('FRAME_MISREAD') ?? t.frameMisreadRate,
      playableJumpAfter: seconds('PLAYABLE_AFTER', t.playableJumpAfter),
      unlikelyJumpAfter: seconds('UNLIKELY_AFTER', t.unlikelyJumpAfter),
      correctionAfter: seconds('CORRECTION_AFTER', t.correctionAfter),
      revertWithin: seconds('REVERT_WITHIN', t.revertWithin),
      supportWindow: seconds('SUPPORT_WINDOW', t.supportWindow),
      minSupport: number('MIN_SUPPORT') ?? t.minSupport,
      supportGrace: seconds('SUPPORT_GRACE', t.supportGrace),
      evidenceEvery: seconds('EVIDENCE_EVERY', t.evidenceEvery),
      sureReading: number('SURE_READING') ?? t.sureReading,
      sureShare: number('SURE_SHARE') ?? t.sureShare,
      counterMisreadRate: number('COUNTER_MISREAD') ?? t.counterMisreadRate,
    );
    final tracker = ScoreTracker(config: validator, tracking: tracking);
    // DEBUG=from_ms:to_ms prints the tracker's state every second.
    final debug = env['DEBUG']?.split(':').map(int.parse).toList();
    final debugFrom = debug?[0], debugTo = debug?[1];

    const n = CounterFrame.classes, record = 4 + 4 * n * 2;
    final bytes = File('$run/counters.bin').readAsBytesSync();
    final data = ByteData.sublistView(bytes);
    final epoch = DateTime.utc(2000);
    Directory(out).createSync(recursive: true);
    final frames = StringBuffer(
      'video_ms\tphase\treading\tconfirmed\tread_ms\tuncertain\n',
    );
    final events = StringBuffer();
    for (var at = 0; at + record <= bytes.length; at += record) {
      final ms = data.getInt32(at, Endian.little);
      List<double>? counter(int c) {
        final p = Float64List(n);
        var sum = 0.0;
        for (var i = 0; i < n; i++) {
          sum += p[i] =
              data.getUint16(at + 4 + (c * n + i) * 2, Endian.little) / 65535;
        }
        return sum == 0 ? null : p;
      }

      final frame = CounterFrame(
        capturedAt: epoch.add(Duration(milliseconds: ms)),
        leftPoints: counter(0),
        rightPoints: counter(1),
        leftSets: counter(2),
        rightSets: counter(3),
      );
      final e = tracker.add(frame);
      if (e != null) {
        events.writeln(
          jsonEncode({
            'videoMs': e.timing.confirmedAt.difference(epoch).inMilliseconds,
            'changedAtVideoMs': e.timing.estimatedChangeAt
                .difference(epoch)
                .inMilliseconds,
            'type': e.type.name,
            'score': '${e.score}',
            'previous': e.previous == null ? null : '${e.previous}',
            'uncertain': e.uncertain,
            'reverts': e.reverts,
          }),
        );
      }
      frames.writeln(
        '$ms\tscanning\t\t${tracker.confirmed ?? ''}\t0\t'
        '${tracker.uncertain ? 1 : 0}',
      );
      if (debugFrom != null && ms >= debugFrom && ms <= debugTo! &&
          ms % 1000 == 0) {
        final top = tracker.hypotheses.take(3).map(
          (h) => '${h.score} ${h.probability.toStringAsFixed(3)}',
        );
        // ignore: avoid_print
        print('$ms confirmed ${tracker.confirmed} pending '
            '${tracker.pending.map((p) => '${p.score} ${p.frames}f '
                '${p.stableFor.inMilliseconds}ms').join(', ')} | '
            '${top.join(' | ')}');
      }
    }
    File('$out/frames.tsv').writeAsStringSync('$frames');
    File('$out/events.jsonl').writeAsStringSync('$events');
  });
}
