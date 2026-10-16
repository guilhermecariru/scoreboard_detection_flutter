import 'dart:convert';
import 'dart:io';

import 'package:flutter/material.dart';
import 'package:path_provider/path_provider.dart';
import 'package:scoreboard_detection/scoreboard_detection.dart';

/// Settings for testing this build: where scores go, and match recording.
/// Kept across app restarts.
class DevSettings extends ChangeNotifier {
  bool sendToApi = true;
  String endpoint = 'http://192.168.1.117:8080/score';
  bool record = true;

  /// Read whole counters with the counter reader and weigh them over time
  /// (on), or read single digits as before (off).
  bool counterReader = true;

  /// Folder of recorded matches; also visible in the Files app.
  Directory? logs;

  /// Where the switches are saved; out of the Files app's sight.
  File? _file;

  Future<void> load() async {
    final documents = await getApplicationDocumentsDirectory();
    logs = Directory('${documents.path}/match_logs');
    final support = await getApplicationSupportDirectory();
    _file = File('${support.path}/dev_settings.json');
    try {
      final saved = jsonDecode(await _file!.readAsString()) as Map;
      sendToApi = saved['sendToApi'] as bool? ?? sendToApi;
      endpoint = saved['endpoint'] as String? ?? endpoint;
      record = saved['record'] as bool? ?? record;
      counterReader = saved['counterReader'] as bool? ?? counterReader;
    } catch (_) {
      // First run, or an unreadable file: keep the defaults.
    }
    notifyListeners();
  }

  void update(VoidCallback change) {
    change();
    notifyListeners();
    final file = _file;
    if (file == null) return;
    file.parent.createSync(recursive: true);
    file.writeAsStringSync(
      jsonEncode({
        'sendToApi': sendToApi,
        'endpoint': endpoint,
        'record': record,
        'counterReader': counterReader,
      }),
    );
  }
}

const _texts = {
  ScannerLanguage.english: (
    title: 'Debug',
    send: 'Send scores to API',
    endpoint: 'Endpoint (HTTP POST)',
    record: 'Record matches on this phone',
    recordHint:
        'Every change is saved as it would be sent to the server, with '
        'Lisbon times. Works without a network.',
    matches: 'Recorded matches',
    none: 'No matches recorded yet.',
    files: 'Also in the Files app: On My iPhone › Scoreboard Detection › match_logs.',
    changes: 'changes',
  ),
  ScannerLanguage.portuguese: (
    title: 'Depuração',
    send: 'Enviar resultados para a API',
    endpoint: 'Endereço (HTTP POST)',
    record: 'Gravar jogos neste telemóvel',
    recordHint:
        'Cada alteração é guardada tal como seria enviada para o servidor, '
        'com a hora de Lisboa. Funciona sem rede.',
    matches: 'Jogos gravados',
    none: 'Ainda não há jogos gravados.',
    files: 'Também na app Ficheiros: No iPhone › Scoreboard Detection › match_logs.',
    changes: 'alterações',
  ),
};

class DebugPage extends StatefulWidget {
  const DebugPage({super.key, required this.settings, required this.language});

  final DevSettings settings;
  final ScannerLanguage language;

  @override
  State<DebugPage> createState() => _DebugPageState();
}

class _DebugPageState extends State<DebugPage> {
  late final _endpoint = TextEditingController(text: widget.settings.endpoint);

  @override
  void dispose() {
    _endpoint.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final t = _texts[widget.language]!;
    final s = widget.settings;
    final logs = s.logs;
    final recordings = logs == null
        ? <File>[]
        : RecordingScoreSink.recordings(logs);
    return Scaffold(
      appBar: AppBar(title: Text(t.title)),
      body: ListenableBuilder(
        listenable: s,
        builder: (context, _) => ListView(
          padding: const EdgeInsets.all(16),
          children: [
            SwitchListTile(
              contentPadding: EdgeInsets.zero,
              title: Text(t.send),
              value: s.sendToApi,
              onChanged: (v) => s.update(() => s.sendToApi = v),
            ),
            TextField(
              controller: _endpoint,
              enabled: s.sendToApi,
              keyboardType: TextInputType.url,
              autocorrect: false,
              onChanged: (v) => s.update(() => s.endpoint = v.trim()),
              decoration: InputDecoration(
                labelText: t.endpoint,
                border: const OutlineInputBorder(),
              ),
            ),
            const SizedBox(height: 16),
            SwitchListTile(
              contentPadding: EdgeInsets.zero,
              title: Text(t.record),
              subtitle: Text(t.recordHint),
              value: s.record,
              onChanged: (v) => s.update(() => s.record = v),
            ),
            SwitchListTile(
              contentPadding: EdgeInsets.zero,
              title: const Text('Counter reader (new)'),
              subtitle: const Text(
                'Reads whole counters in colour and weighs them over time. '
                'Off: single digits, as before.',
              ),
              value: s.counterReader,
              onChanged: (v) => s.update(() => s.counterReader = v),
            ),
            const Divider(height: 32),
            Text(t.matches, style: Theme.of(context).textTheme.titleMedium),
            const SizedBox(height: 4),
            Text(t.files, style: Theme.of(context).textTheme.bodySmall),
            const SizedBox(height: 8),
            if (recordings.isEmpty) Text(t.none),
            for (final file in recordings)
              ListTile(
                contentPadding: EdgeInsets.zero,
                leading: const Icon(Icons.sports_tennis),
                title: Text(_title(file)),
                subtitle: Text(
                  '${RecordingScoreSink.readRows(file).length} ${t.changes}',
                ),
                trailing: const Icon(Icons.chevron_right),
                onTap: () => Navigator.of(context).push(
                  MaterialPageRoute(builder: (_) => MatchLogPage(file: file)),
                ),
              ),
          ],
        ),
      ),
    );
  }

  /// "match_2026-10-03_18-42-05.csv" -> "2026-10-03 18:42:05".
  static String _title(File file) {
    final name = file.uri.pathSegments.last
        .replaceAll('match_', '')
        .replaceAll('.csv', '');
    final parts = name.split('_');
    return parts.length == 2
        ? '${parts[0]} ${parts[1].replaceAll('-', ':')}'
        : name;
  }
}

/// Every change of one recorded match, as it would have reached the server.
class MatchLogPage extends StatelessWidget {
  const MatchLogPage({super.key, required this.file});

  final File file;

  @override
  Widget build(BuildContext context) {
    final rows = RecordingScoreSink.readRows(file);
    final style = Theme.of(context).textTheme.bodyMedium
        ?.copyWith(fontFeatures: const [FontFeature.tabularFigures()]);
    return Scaffold(
      appBar: AppBar(title: Text(file.uri.pathSegments.last)),
      body: ListView.separated(
        padding: const EdgeInsets.all(12),
        itemCount: rows.length,
        separatorBuilder: (_, _) => const Divider(height: 1),
        itemBuilder: (context, i) {
          final r = rows[i];
          final sets = (r['left_sets'] ?? '').isEmpty
              ? ''
              : '  (${r['left_sets']}-${r['right_sets']})';
          final resync = r['change'] == 'resync' || r['uncertain'] == 'yes';
          return ListTile(
            dense: true,
            contentPadding: EdgeInsets.zero,
            tileColor: resync ? Colors.amber.withValues(alpha: 0.15) : null,
            leading: Text('#${r['sequence']}', style: style),
            title: Text(
              '${r['left_points']}-${r['right_points']}$sets   '
              '${r['change']}${(r['side'] ?? '').isEmpty ? '' : ' ${r['side']}'}',
              style: style?.copyWith(fontWeight: FontWeight.w600),
            ),
            subtitle: Text(
              '${(r['sent_lisbon'] ?? '').split(' ').last} Lisbon · '
              'delay ${r['detection_delay_ms']} ms · '
              'conf ${r['confidence']}',
              style: style,
            ),
          );
        },
      ),
    );
  }
}
