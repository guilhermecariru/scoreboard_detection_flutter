import '../model/score_event.dart';

/// Somewhere confirmed score changes are delivered to (an HTTP API, a
/// WebSocket, the host app's own state...).
abstract interface class ScoreSink {
  /// Called once per confirmed change, in order. Must not throw.
  void add(ScoreEvent event, {required String sessionId});

  Future<void> close();
}

/// The JSON body sent to a server for [event]: the event itself plus the
/// session, the moment it is sent, and the previous request's round trip.
Map<String, Object?> scorePayload(
  ScoreEvent event, {
  required String sessionId,
  required DateTime sentAt,
  int? lastRoundTripMs,
}) => {
  ...event.toJson(),
  'sessionId': sessionId,
  'sentAt': sentAt.toUtc().toIso8601String(),
  'lastRoundTripMs': lastRoundTripMs,
};
