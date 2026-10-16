import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:scoreboard_detection/scoreboard_detection.dart';

ScoreEvent event(
  int sequence,
  ScoreEventType type,
  BoardScore score, {
  BoardScore? previous,
  bool uncertain = false,
  int? reverts,
}) => ScoreEvent(
  sequence: sequence,
  type: type,
  score: score,
  previous: previous,
  side: type == ScoreEventType.point ? BoardSide.left : null,
  mirrored: false,
  playerAOnLeft: true,
  confidence: 0.87,
  uncertain: uncertain,
  reverts: reverts,
  timing: ScoreTiming(
    changedAfter: DateTime.utc(2026, 10, 3, 17),
    firstSeenAt: DateTime.utc(2026, 10, 3, 17, 0, 0, 100),
    confirmedAt: DateTime.utc(2026, 10, 3, 17, 0, 1, 100),
    framesConfirmed: 10,
  ),
);

void main() {
  group('LisbonTime', () {
    test('summer time is UTC+1, winter time UTC+0', () {
      expect(
        LisbonTime(DateTime.utc(2026, 10, 3, 17, 4, 5, 6)).toString(),
        '2026-10-03 18:04:05.006',
      );
      expect(
        LisbonTime(DateTime.utc(2026, 1, 15, 9)).toString(),
        '2026-01-15 09:00:00.000',
      );
      expect(
        LisbonTime(DateTime.utc(2026, 10, 3, 17)).toIso8601(),
        '2026-10-03T18:00:00.000+01:00',
      );
    });

    test('switches at 01:00 UTC on the last Sundays of March and October', () {
      // 2026: 29 March and 25 October.
      expect(LisbonTime(DateTime.utc(2026, 3, 29, 0, 59)).offset.inHours, 0);
      expect(LisbonTime(DateTime.utc(2026, 3, 29, 1)).offset.inHours, 1);
      expect(LisbonTime(DateTime.utc(2026, 10, 25, 0, 59)).offset.inHours, 1);
      expect(LisbonTime(DateTime.utc(2026, 10, 25, 1)).offset.inHours, 0);
      // 2027: 28 March and 31 October.
      expect(LisbonTime(DateTime.utc(2027, 3, 28, 1)).offset.inHours, 1);
      expect(LisbonTime(DateTime.utc(2027, 10, 30, 12)).offset.inHours, 1);
      expect(LisbonTime(DateTime.utc(2027, 10, 31, 1)).offset.inHours, 0);
    });
  });

  test('records every change of a session to CSV and JSON lines', () {
    final dir = Directory.systemTemp.createTempSync('match_log_test');
    addTearDown(() => dir.deleteSync(recursive: true));
    final sink = RecordingScoreSink(directory: dir);
    const start = BoardScore(
      leftPoints: 0,
      rightPoints: 0,
      leftSets: 0,
      rightSets: 0,
    );
    const one = BoardScore(
      leftPoints: 1,
      rightPoints: 0,
      leftSets: 0,
      rightSets: 0,
    );
    sink.add(event(1, ScoreEventType.sync, start), sessionId: 's1');
    sink.add(
      event(2, ScoreEventType.point, one, previous: start),
      sessionId: 's1',
    );
    sink.add(
      event(3, ScoreEventType.correction, start, previous: one, reverts: 2),
      sessionId: 's1',
    );
    sink.add(
      event(4, ScoreEventType.status, start, previous: start, uncertain: true),
      sessionId: 's1',
    );

    final files = RecordingScoreSink.recordings(dir);
    expect(files, hasLength(1));
    final rows = RecordingScoreSink.readRows(files.single);
    expect(rows.map((r) => r['change']), [
      'sync',
      'point',
      'correction',
      'status',
    ]);
    expect(rows.map((r) => r['uncertain']), ['no', 'no', 'no', 'yes']);
    expect(rows.map((r) => r['reverts']), ['', '', '2', '']);
    expect(rows.last['session'], 's1');
    expect(rows[1]['left_points'], '1');
    expect(rows[1]['side'], 'left');
    expect(rows[1]['previous_board'], '0-0 (0-0)');
    expect(rows[1]['detection_delay_ms'], '1050');
    expect(rows[1]['cards_changed_lisbon'], '2026-10-03 18:00:00.050');
    expect(
      rows[1]['sent_lisbon'],
      matches(RegExp(r'^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3}$')),
    );

    final jsonl = File(files.single.path.replaceAll('.csv', '.jsonl'))
        .readAsLinesSync()
        .map((l) => jsonDecode(l) as Map<String, dynamic>)
        .toList();
    expect(jsonl, hasLength(4));
    expect((jsonl[1]['payload'] as Map)['type'], 'point');
    expect((jsonl[1]['payload'] as Map)['uncertain'], false);
    expect((jsonl[2]['payload'] as Map)['reverts'], 2);
    expect((jsonl[3]['payload'] as Map)['uncertain'], true);
    expect((jsonl[1]['payload'] as Map)['sessionId'], 's1');
    expect(jsonl[1]['sentLisbon'], matches(RegExp(r'[+]0[01]:00$')));
  });

  test('a new session starts a new file', () async {
    final dir = Directory.systemTemp.createTempSync('match_log_test');
    addTearDown(() => dir.deleteSync(recursive: true));
    final sink = RecordingScoreSink(directory: dir);
    const s = BoardScore(leftPoints: 0, rightPoints: 0);
    sink.add(event(1, ScoreEventType.sync, s), sessionId: 'a');
    await Future<void>.delayed(const Duration(milliseconds: 1100));
    sink.add(event(1, ScoreEventType.sync, s), sessionId: 'b');
    expect(RecordingScoreSink.recordings(dir), hasLength(2));
  });
}
