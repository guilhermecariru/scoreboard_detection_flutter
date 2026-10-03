import 'dart:async';
import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:scoreboard_detection/scoreboard_detection.dart';

ScoreEvent event(int sequence, int leftPoints) {
  final t = DateTime.utc(2026, 10, 3, 12);
  return ScoreEvent(
    sequence: sequence,
    type: ScoreEventType.point,
    score: BoardScore(leftPoints: leftPoints, rightPoints: 0),
    previous: BoardScore(leftPoints: leftPoints - 1, rightPoints: 0),
    side: BoardSide.left,
    mirrored: false,
    playerAOnLeft: true,
    confidence: 0.9,
    timing: ScoreTiming(
      changedAfter: t,
      firstSeenAt: t.add(const Duration(milliseconds: 100)),
      confirmedAt: t.add(const Duration(milliseconds: 400)),
      framesConfirmed: 3,
    ),
  );
}

void main() {
  test('posts events in order with session and timing', () async {
    final bodies = <Map<String, dynamic>>[];
    final sink = HttpScoreSink(
      endpoint: Uri.parse('http://server/score'),
      headers: {'authorization': 'Bearer x'},
      client: MockClient((request) async {
        expect(request.headers['authorization'], 'Bearer x');
        expect(request.headers['content-type'], startsWith('application/json'));
        bodies.add(jsonDecode(request.body) as Map<String, dynamic>);
        return http.Response('{}', 200);
      }),
    );
    sink.add(event(1, 1), sessionId: 's1');
    sink.add(event(2, 2), sessionId: 's1');
    await sink.status.take(2).toList();

    expect(bodies.map((b) => b['sequence']), [1, 2]);
    expect(bodies.first['sessionId'], 's1');
    expect(bodies.first['sentAt'], isA<String>());
    expect(bodies.first['lastRoundTripMs'], isNull);
    expect(bodies.last['lastRoundTripMs'], isA<int>());
    expect((bodies.first['timing'] as Map)['estimatedLatencyMs'], 350);
    expect(bodies.first['players'], {
      'A': {'points': 1, 'sets': null},
      'B': {'points': 0, 'sets': null},
    });
    await sink.close();
  });

  test('a failed event is dropped once a newer one is waiting', () async {
    final sent = <int>[];
    var failures = 1;
    final firstRequest = Completer<void>();
    final sink = HttpScoreSink(
      endpoint: Uri.parse('http://server/score'),
      client: MockClient((request) async {
        final seq = (jsonDecode(request.body) as Map)['sequence'] as int;
        if (!firstRequest.isCompleted) firstRequest.complete();
        await Future<void>.delayed(const Duration(milliseconds: 10));
        if (failures-- > 0) return http.Response('down', 503);
        sent.add(seq);
        return http.Response('{}', 200);
      }),
    );
    final statuses = sink.status.take(2).toList();
    sink.add(event(1, 1), sessionId: 's');
    await firstRequest.future;
    sink.add(event(2, 2), sessionId: 's');

    final results = await statuses;
    expect(results.map((s) => (s.sequence, s.ok)), [(1, false), (2, true)]);
    expect(sent, [2]);
    await sink.close();
  });
}
