import 'dart:async';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:scoreboard_detection/scoreboard_detection.dart';

import 'benchmark.dart';
import 'debug.dart';

void main() => runApp(const ExampleApp());

class ExampleApp extends StatelessWidget {
  const ExampleApp({super.key});

  @override
  Widget build(BuildContext context) => MaterialApp(
    title: 'Scoreboard detection',
    theme: ThemeData(colorSchemeSeed: Colors.green, useMaterial3: true),
    home: const HomePage(),
  );
}

/// Stand-in for the host app: open the scanner. Testing settings and the
/// recorded matches are behind the debug button.
class HomePage extends StatefulWidget {
  const HomePage({super.key});

  @override
  State<HomePage> createState() => _HomePageState();
}

/// This screen's own texts; the scanner translates itself.
const _texts = {
  ScannerLanguage.english: (
    title: 'Scoreboard detection',
    open: 'Open scanner',
    reused: 'The last board setup will be reused.',
    debug: 'Debug',
    status: _statusEn,
  ),
  ScannerLanguage.portuguese: (
    title: 'Leitura de marcador',
    open: 'Abrir leitor',
    reused: 'A última configuração do marcador vai ser reutilizada.',
    debug: 'Depuração',
    status: _statusPt,
  ),
};

String _statusEn(bool api, bool record) => [
  api ? 'Sending to the API' : 'Not sending to the API',
  record ? 'recording on this phone' : 'not recording',
].join(' · ');

String _statusPt(bool api, bool record) => [
  api ? 'A enviar para a API' : 'Sem envio para a API',
  record ? 'a gravar neste telemóvel' : 'sem gravação',
].join(' · ');

class _HomePageState extends State<HomePage> {
  ScannerLanguage _language = ScannerLanguage.fromDevice();
  final _settings = DevSettings()..load();
  bool _tutorialSeen = false;
  ScoreboardCalibration? _calibration;

  @override
  void initState() {
    super.initState();
    // Saved settings load a moment after start; show them when they do.
    _settings.addListener(_refresh);
    unawaited(_runPendingBenchmark());
  }

  /// A recorded match placed on the phone to be run as a benchmark (see
  /// [BenchmarkPage]) starts by itself.
  Future<void> _runPendingBenchmark() async {
    final config = await BenchmarkPage.pending();
    if (config == null || !mounted) return;
    await Navigator.of(context)
        .push(MaterialPageRoute(builder: (_) => BenchmarkPage(config: config)));
  }

  void _refresh() => setState(() {});

  @override
  void dispose() {
    _settings
      ..removeListener(_refresh)
      ..dispose();
    super.dispose();
  }

  Future<void> _openScanner() async {
    final s = _settings;
    final counterModel = s.counterReader
        ? await ScoreboardScannerController.loadCounterReader()
        : null;
    if (!mounted) return;
    final calibration = await Navigator.of(context).push<ScoreboardCalibration>(
      MaterialPageRoute(
        builder: (_) => ScannerPage(
          endpoint: s.sendToApi ? Uri.tryParse(s.endpoint) : null,
          recordTo: s.record ? s.logs : null,
          counterModel: counterModel,
          calibration: _calibration,
          showTutorial: !_tutorialSeen,
          onTutorialClosed: () => _tutorialSeen = true,
          language: _language,
          onLanguageChanged: (l) => setState(() => _language = l),
        ),
      ),
    );
    if (calibration != null) setState(() => _calibration = calibration);
  }

  @override
  Widget build(BuildContext context) {
    final t = _texts[_language]!;
    return Scaffold(
      appBar: AppBar(
        title: Text(t.title),
        actions: [
          IconButton(
            tooltip: t.debug,
            icon: const Icon(Icons.bug_report_outlined),
            onPressed: () async {
              await Navigator.of(context).push(
                MaterialPageRoute(
                  builder: (_) =>
                      DebugPage(settings: _settings, language: _language),
                ),
              );
              setState(() {});
            },
          ),
          Padding(
            padding: const EdgeInsets.only(right: 12),
            child: SegmentedButton<ScannerLanguage>(
              showSelectedIcon: false,
              segments: [
                for (final l in ScannerLanguage.values)
                  ButtonSegment(value: l, label: Text(l.label)),
              ],
              selected: {_language},
              onSelectionChanged: (s) => setState(() => _language = s.single),
            ),
          ),
        ],
      ),
      body: ListView(
        padding: const EdgeInsets.all(16),
        children: [
          FilledButton.icon(
            onPressed: _openScanner,
            icon: const Icon(Icons.camera_alt),
            label: Text(t.open),
          ),
          if (_calibration != null)
            Padding(
              padding: const EdgeInsets.only(top: 8),
              child: Text(t.reused),
            ),
          const SizedBox(height: 16),
          Text(
            t.status(_settings.sendToApi, _settings.record),
            style: Theme.of(context).textTheme.bodySmall,
          ),
        ],
      ),
    );
  }
}

class ScannerPage extends StatefulWidget {
  const ScannerPage({
    super.key,
    this.endpoint,
    this.recordTo,
    this.calibration,
    this.showTutorial = true,
    this.onTutorialClosed,
    this.language,
    this.onLanguageChanged,
    this.counterModel,
  });

  final Uri? endpoint;

  /// The counter reader, or null to read single digits.
  final Uint8List? counterModel;

  /// Folder to record the match in, as it would be sent in production.
  final Directory? recordTo;
  final ScoreboardCalibration? calibration;
  final bool showTutorial;
  final VoidCallback? onTutorialClosed;
  final ScannerLanguage? language;
  final ValueChanged<ScannerLanguage>? onLanguageChanged;

  @override
  State<ScannerPage> createState() => _ScannerPageState();
}

class _ScannerPageState extends State<ScannerPage> {
  late final HttpScoreSink? _sink = widget.endpoint == null
      ? null
      : HttpScoreSink(endpoint: widget.endpoint!);
  late final RecordingScoreSink? _recorder = widget.recordTo == null
      ? null
      : RecordingScoreSink(directory: widget.recordTo!);
  late final _controller = ScoreboardScannerController(
    config: ScannerConfig(counterModel: widget.counterModel),
    sinks: [?_sink, ?_recorder],
    calibration: widget.calibration,
  );
  late final StreamSubscription<ScoreEvent> _subscription;
  StreamSubscription<SinkStatus>? _sinkStatus;

  /// Outcome of the latest request to the API, shown on screen: null until
  /// the first request, then the round trip or the error.
  ({bool ok, String text})? _api;

  void _apiResult({required bool ok, Duration? roundTrip, String? error}) {
    if (!ok) debugPrint('API request failed: $error');
    if (!mounted) return;
    setState(
      () => _api = (
        ok: ok,
        text: ok ? 'API ${roundTrip?.inMilliseconds ?? '?'} ms' : 'API: $error',
      ),
    );
  }

  @override
  void initState() {
    super.initState();
    // The host app can react to scores directly as well.
    _subscription = _controller.events.listen((e) => debugPrint('$e'));
    _sinkStatus = _sink?.status.listen(
      (s) => _apiResult(ok: s.ok, roundTrip: s.roundTrip, error: s.error),
    );
  }

  @override
  void dispose() {
    _subscription.cancel();
    _sinkStatus?.cancel();
    _controller.dispose();
    _sink?.close();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return PopScope(
      canPop: false,
      onPopInvokedWithResult: (didPop, _) {
        if (!didPop) Navigator.of(context).pop(_controller.calibration);
      },
      child: Scaffold(
        backgroundColor: Colors.black,
        body: Stack(
          children: [
            ScoreboardScanner(
              controller: _controller,
              showTutorial: widget.showTutorial,
              onTutorialClosed: widget.onTutorialClosed,
              language: widget.language,
              onLanguageChanged: widget.onLanguageChanged,
            ),
            SafeArea(
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  IconButton(
                    color: Colors.white,
                    icon: const Icon(Icons.arrow_back),
                    onPressed: () =>
                        Navigator.of(context).pop(_controller.calibration),
                  ),
                  if (_api case final api?)
                    Container(
                      margin: const EdgeInsets.only(top: 8),
                      padding: const EdgeInsets.symmetric(
                        horizontal: 8,
                        vertical: 4,
                      ),
                      constraints: const BoxConstraints(maxWidth: 320),
                      decoration: BoxDecoration(
                        color: (api.ok ? Colors.green : Colors.red).withValues(
                          alpha: 0.85,
                        ),
                        borderRadius: BorderRadius.circular(12),
                      ),
                      child: Text(
                        api.text,
                        maxLines: 2,
                        overflow: TextOverflow.ellipsis,
                        style: const TextStyle(
                          color: Colors.white,
                          fontSize: 12,
                        ),
                      ),
                    ),
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }
}
