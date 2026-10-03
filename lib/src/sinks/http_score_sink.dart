import 'dart:async';
import 'dart:convert';
import 'dart:developer' as developer;

import 'package:http/http.dart' as http;

import '../model/score_event.dart';
import 'score_sink.dart';

/// POSTs each score change as JSON to [endpoint].
///
/// Requests are sent one at a time, in order. Every event carries the full
/// board, so when a request fails and a newer event is already waiting, the
/// failed one is dropped instead of retried: the server only ever needs the
/// latest state. The last event is retried with backoff until it gets
/// through or a newer one replaces it.
///
/// Body: the event's [ScoreEvent.toJson] plus `sessionId`, `sentAt`, and
/// `lastRoundTripMs` (duration of the previous successful request, to help
/// the server separate network delay from detection delay).
class HttpScoreSink implements ScoreSink {
  HttpScoreSink({
    required this.endpoint,
    this.headers = const {},
    this.timeout = const Duration(seconds: 3),
    http.Client? client,
  }) : _client = client ?? http.Client();

  final Uri endpoint;
  final Map<String, String> headers;
  final Duration timeout;
  final http.Client _client;

  final _queue = <(ScoreEvent, String)>[];
  bool _sending = false;
  bool _closed = false;
  int? _lastRoundTripMs;

  final _status = StreamController<SinkStatus>.broadcast();

  /// Outcome of every request, for showing connection health in the UI.
  Stream<SinkStatus> get status => _status.stream;

  @override
  void add(ScoreEvent event, {required String sessionId}) {
    if (_closed) return;
    _queue.add((event, sessionId));
    if (!_sending) unawaited(_drain());
  }

  Future<void> _drain() async {
    _sending = true;
    var backoff = const Duration(milliseconds: 250);
    while (_queue.isNotEmpty && !_closed) {
      final (event, sessionId) = _queue.first;
      final ok = await _post(event, sessionId);
      if (ok || _queue.length > 1) {
        _queue.removeAt(0);
        backoff = const Duration(milliseconds: 250);
      } else {
        await Future<void>.delayed(backoff);
        backoff = backoff * 2 > const Duration(seconds: 5)
            ? const Duration(seconds: 5)
            : backoff * 2;
      }
    }
    _sending = false;
  }

  Future<bool> _post(ScoreEvent event, String sessionId) async {
    final sentAt = DateTime.now();
    final body = jsonEncode(
      scorePayload(
        event,
        sessionId: sessionId,
        sentAt: sentAt,
        lastRoundTripMs: _lastRoundTripMs,
      ),
    );
    try {
      final response = await _client
          .post(
            endpoint,
            headers: {'content-type': 'application/json', ...headers},
            body: body,
          )
          .timeout(timeout);
      final roundTrip = DateTime.now().difference(sentAt).inMilliseconds;
      final ok = response.statusCode >= 200 && response.statusCode < 300;
      if (ok) _lastRoundTripMs = roundTrip;
      _status.add(
        SinkStatus(
          sequence: event.sequence,
          ok: ok,
          roundTrip: Duration(milliseconds: roundTrip),
          error: ok ? null : 'HTTP ${response.statusCode}',
        ),
      );
      return ok;
    } catch (e) {
      developer.log('POST $endpoint failed: $e', name: 'scoreboard_detection');
      _status.add(SinkStatus(sequence: event.sequence, ok: false, error: '$e'));
      return false;
    }
  }

  @override
  Future<void> close() async {
    _closed = true;
    _client.close();
    await _status.close();
  }
}

class SinkStatus {
  const SinkStatus({
    required this.sequence,
    required this.ok,
    this.roundTrip,
    this.error,
  });

  final int sequence;
  final bool ok;
  final Duration? roundTrip;
  final String? error;
}
