import 'dart:convert';
import 'dart:io';

import '../model/board_score.dart';
import '../model/score_event.dart';
import '../time/lisbon_time.dart';
import 'score_sink.dart';

/// Records every score change on the device, exactly as it would be sent to
/// the server, with Lisbon times. Works without any network: a local
/// simulation of production.
///
/// Each scanning session gets two files in [directory]:
/// - `match_<Lisbon date and time>.csv`: one row per event (a change, or
///   the score becoming unconfirmed or confirmed again), for a spreadsheet
///   (see [csvColumns]).
/// - the same name with `.jsonl`: one line per event with the Lisbon time
///   it would be sent and the exact payload.
///
/// Rows are written as they happen, so a match survives the app being
/// closed.
class RecordingScoreSink implements ScoreSink {
  RecordingScoreSink({required this.directory});

  final Directory directory;

  static const csvColumns = [
    'sent_lisbon',
    'sequence',
    'change',
    'side',
    'left_points',
    'left_sets',
    'right_points',
    'right_sets',
    'player_a_points',
    'player_a_sets',
    'player_b_points',
    'player_b_sets',
    'previous_board',
    'cards_changed_lisbon',
    'detection_delay_ms',
    'confidence',
    'ends_changed',
    'uncertain',
    'reverts',
    'session',
  ];

  String? _session;
  File? _csv;
  File? _jsonl;

  /// The CSV file of the session being recorded, once something was added.
  File? get currentFile => _csv;

  @override
  void add(ScoreEvent event, {required String sessionId}) {
    final sentAt = DateTime.now();
    try {
      if (sessionId != _session) _start(sessionId, sentAt);
      final players = event.playersJson();
      String? n(Object? v) => v?.toString();
      final a = players['A']! as Map, b = players['B']! as Map;
      final row = [
        LisbonTime(sentAt).toString(),
        '${event.sequence}',
        event.type.name,
        event.side?.name ?? '',
        '${event.score.leftPoints}',
        n(event.score.leftSets) ?? '',
        '${event.score.rightPoints}',
        n(event.score.rightSets) ?? '',
        '${a['points']}',
        n(a['sets']) ?? '',
        '${b['points']}',
        n(b['sets']) ?? '',
        _board(event.previous),
        LisbonTime(event.timing.estimatedChangeAt).toString(),
        '${event.timing.estimatedLatency.inMilliseconds}',
        event.confidence.toStringAsFixed(2),
        event.mirrored ? 'yes' : 'no',
        event.uncertain ? 'yes' : 'no',
        n(event.reverts) ?? '',
        sessionId,
      ];
      _csv!.writeAsStringSync(
        '${row.join(',')}\n',
        mode: FileMode.append,
        flush: true,
      );
      _jsonl!.writeAsStringSync(
        '${jsonEncode({'sentLisbon': LisbonTime(sentAt).toIso8601(), 'payload': scorePayload(event, sessionId: sessionId, sentAt: sentAt)})}\n',
        mode: FileMode.append,
        flush: true,
      );
    } catch (_) {
      // Recording must never disturb scoring; a full disk loses the log only.
    }
  }

  void _start(String sessionId, DateTime at) {
    directory.createSync(recursive: true);
    final t = LisbonTime(at);
    final name =
        'match_${t.date}_${t.time.substring(0, 8).replaceAll(':', '-')}';
    _session = sessionId;
    _csv = File('${directory.path}/$name.csv')
      ..writeAsStringSync('${csvColumns.join(',')}\n');
    _jsonl = File('${directory.path}/$name.jsonl')..writeAsStringSync('');
  }

  static String _board(BoardScore? s) => s?.toString() ?? '';

  /// Recorded matches in [directory], newest first.
  static List<File> recordings(Directory directory) {
    if (!directory.existsSync()) return [];
    return directory
        .listSync()
        .whereType<File>()
        .where((f) => f.path.endsWith('.csv'))
        .toList()
      ..sort((a, b) => b.path.compareTo(a.path));
  }

  /// Reads a recorded CSV back as rows of named values.
  static List<Map<String, String>> readRows(File csv) {
    final lines = csv.readAsLinesSync().where((l) => l.isNotEmpty).toList();
    if (lines.isEmpty) return [];
    final header = lines.first.split(',');
    return [
      for (final line in lines.skip(1))
        Map.fromIterables(header, line.split(',')),
    ];
  }

  @override
  Future<void> close() async {}
}
