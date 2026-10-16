import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:wakelock_plus/wakelock_plus.dart';

import '../model/board_score.dart';
import '../model/score_event.dart';
import 'quad_overlay.dart';
import 'scanner_controller.dart';
import 'scanner_strings.dart';
import 'setup_tutorial.dart';

/// Full-screen scanner: camera preview with the board outline, and a side
/// panel to calibrate, start and watch the scoring.
///
/// The host app owns [controller] (create it, listen to its events, dispose
/// it). The scanner initializes it if needed, keeps the screen awake and,
/// with [lockLandscape], holds the app in landscape while it is shown.
///
/// With [showTutorial], a step-by-step setup guide opens over the camera as
/// soon as it is ready; the help button in the panel reopens it. Store
/// that the user has seen it from [onTutorialClosed].
///
/// Text is in English or European Portuguese: [language], or the phone's
/// language when null. The PT/EN switch in the panel changes it and reports
/// the choice through [onLanguageChanged], so the host app can keep it.
class ScoreboardScanner extends StatefulWidget {
  const ScoreboardScanner({
    super.key,
    required this.controller,
    this.lockLandscape = true,
    this.showTutorial = true,
    this.onTutorialClosed,
    this.language,
    this.onLanguageChanged,
  });

  final ScoreboardScannerController controller;
  final bool lockLandscape;
  final bool showTutorial;
  final VoidCallback? onTutorialClosed;
  final ScannerLanguage? language;
  final ValueChanged<ScannerLanguage>? onLanguageChanged;

  @override
  State<ScoreboardScanner> createState() => _ScoreboardScannerState();
}

class _ScoreboardScannerState extends State<ScoreboardScanner> {
  ScoreboardScannerController get c => widget.controller;
  final _previewKey = GlobalKey();
  final _startKey = GlobalKey();
  late bool _tutorialOpen = widget.showTutorial;
  late ScannerLanguage _language =
      widget.language ?? ScannerLanguage.fromDevice();

  @override
  void didUpdateWidget(ScoreboardScanner old) {
    super.didUpdateWidget(old);
    final language = widget.language;
    if (language != null && language != old.language) _language = language;
  }

  void _setLanguage(ScannerLanguage language) {
    setState(() => _language = language);
    widget.onLanguageChanged?.call(language);
  }

  void _closeTutorial() {
    setState(() => _tutorialOpen = false);
    widget.onTutorialClosed?.call();
  }

  @override
  void initState() {
    super.initState();
    if (widget.lockLandscape) {
      SystemChrome.setPreferredOrientations([
        DeviceOrientation.landscapeLeft,
        DeviceOrientation.landscapeRight,
      ]);
    }
    WakelockPlus.enable();
    if (c.phase == ScannerPhase.initializing && c.camera == null) {
      c.initialize();
    }
  }

  @override
  void dispose() {
    if (widget.lockLandscape) {
      SystemChrome.setPreferredOrientations(DeviceOrientation.values);
    }
    WakelockPlus.disable();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final strings = ScannerStrings.of(_language);
    return _StringsScope(
      strings: strings,
      child: Theme(
        data: ThemeData(
          colorSchemeSeed: Colors.green,
          brightness: Brightness.dark,
        ),
        child: Material(
          color: Colors.black,
          child: ListenableBuilder(
            listenable: c,
            builder: (context, _) => switch (c.phase) {
              ScannerPhase.initializing => const Center(
                child: CircularProgressIndicator(),
              ),
              ScannerPhase.error => _Message(
                c.cameraAccessDenied
                    ? strings.cameraDenied
                    : c.error ?? strings.cameraUnavailable,
              ),
              _ => Stack(
                children: [
                  SafeArea(
                    child: Row(
                      children: [
                        Expanded(
                          child: Center(
                            child: CameraPreview(
                              c.camera!,
                              child: QuadOverlay(
                                key: _previewKey,
                                controller: c,
                              ),
                            ),
                          ),
                        ),
                        SizedBox(
                          width: 300,
                          child: _Panel(
                            controller: c,
                            startKey: _startKey,
                            onHelp: () => setState(() => _tutorialOpen = true),
                            language: _language,
                            onLanguage: _setLanguage,
                          ),
                        ),
                      ],
                    ),
                  ),
                  if (_tutorialOpen && c.phase == ScannerPhase.calibrating)
                    Positioned.fill(
                      child: SetupTutorial(
                        strings: strings,
                        controller: c,
                        previewKey: _previewKey,
                        startKey: _startKey,
                        onClose: _closeTutorial,
                      ),
                    ),
                ],
              ),
            },
          ),
        ),
      ),
    );
  }
}

/// Makes the current language's texts available to the scanner's widgets.
class _StringsScope extends InheritedWidget {
  const _StringsScope({required this.strings, required super.child});

  final ScannerStrings strings;

  static ScannerStrings of(BuildContext context) =>
      context.dependOnInheritedWidgetOfExactType<_StringsScope>()!.strings;

  @override
  bool updateShouldNotify(_StringsScope old) => strings != old.strings;
}

class _Panel extends StatelessWidget {
  const _Panel({
    required this.controller,
    required this.startKey,
    required this.onHelp,
    required this.language,
    required this.onLanguage,
  });

  final ScoreboardScannerController controller;
  final GlobalKey startKey;
  final VoidCallback onHelp;
  final ScannerLanguage language;
  final ValueChanged<ScannerLanguage> onLanguage;

  @override
  Widget build(BuildContext context) {
    final strings = _StringsScope.of(context);
    final c = controller;
    final scanning = c.phase == ScannerPhase.scanning;
    final text = Theme.of(context).textTheme;
    return Padding(
      padding: const EdgeInsets.fromLTRB(12, 8, 12, 8),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Expanded(
            child: ListView(
              children: [
                if (scanning) ...[
                  _ScoreView(score: c.score, uncertain: c.scoreUncertain),
                  const SizedBox(height: 4),
                  _PendingView(controller: c),
                ] else ...[
                  Row(
                    children: [
                      Expanded(
                        child: Text(strings.setUp, style: text.titleMedium),
                      ),
                      IconButton(
                        tooltip: strings.howToSetUp,
                        visualDensity: VisualDensity.compact,
                        icon: const Icon(Icons.help_outline),
                        onPressed: onHelp,
                      ),
                    ],
                  ),
                  Text(strings.setUpInstructions, style: text.bodySmall),
                  Row(
                    children: [
                      const Icon(Icons.zoom_in, size: 18),
                      Expanded(
                        child: Slider(
                          value: c.zoom.clamp(c.minZoom, c.maxZoom),
                          min: c.minZoom,
                          max: c.maxZoom,
                          onChanged: c.maxZoom > c.minZoom ? c.setZoom : null,
                        ),
                      ),
                      Text(
                        '${c.zoom.toStringAsFixed(1)}x',
                        style: text.bodySmall,
                      ),
                    ],
                  ),
                  _DetectionView(controller: c),
                  // Raw digits only help while no layout is found yet.
                  if (c.detectedLayout == null) _TextFoundView(controller: c),
                ],
                const SizedBox(height: 8),
                if (c.boardImage != null)
                  ClipRRect(
                    borderRadius: BorderRadius.circular(6),
                    child: Image.memory(
                      c.boardImage!,
                      gaplessPlayback: true,
                      height: 90,
                      fit: BoxFit.contain,
                    ),
                  ),
                const SizedBox(height: 6),
                _StatsView(controller: c),
                if (c.error != null)
                  Text(
                    c.error!,
                    style: text.bodySmall?.copyWith(color: Colors.redAccent),
                  ),
                if (scanning) ...[
                  const Divider(),
                  for (final e in c.recentEvents.take(6)) _EventTile(e),
                ],
              ],
            ),
          ),
          const SizedBox(height: 8),
          Row(
            children: [
              Expanded(
                child: scanning
                    ? OutlinedButton.icon(
                        onPressed: c.stopScanning,
                        icon: const Icon(Icons.stop),
                        label: Text(strings.stop),
                      )
                    : FilledButton.icon(
                        key: startKey,
                        onPressed: c.canStart ? c.startScanning : null,
                        icon: const Icon(Icons.play_arrow),
                        label: Text(strings.start),
                      ),
              ),
              const SizedBox(width: 8),
              SegmentedButton<ScannerLanguage>(
                showSelectedIcon: false,
                style: const ButtonStyle(visualDensity: VisualDensity.compact),
                segments: [
                  for (final l in ScannerLanguage.values)
                    ButtonSegment(value: l, label: Text(l.label)),
                ],
                selected: {language},
                onSelectionChanged: (selection) => onLanguage(selection.single),
              ),
            ],
          ),
        ],
      ),
    );
  }
}

class _DetectionView extends StatelessWidget {
  const _DetectionView({required this.controller});

  final ScoreboardScannerController controller;

  @override
  Widget build(BuildContext context) {
    final strings = _StringsScope.of(context);
    final layout = controller.detectedLayout;
    final score = controller.reading?.score;
    final style = Theme.of(context).textTheme.bodyMedium;
    if (layout == null) {
      if (controller.canStart) {
        return Text(strings.usingSavedLayout, style: style);
      }
      if (controller.observations.length >= 2) {
        return Text(
          strings.placeCornersOnBoard,
          style: style?.copyWith(color: Colors.amberAccent),
        );
      }
      return Text(strings.lookingForNumbers, style: style);
    }
    if (!controller.canStart) {
      return Text(
        strings.stillLookingForSets(score),
        style: style?.copyWith(color: Colors.amberAccent),
      );
    }
    return Text(
      layout.hasSets
          ? strings.foundPointsAndSets(score)
          : strings.foundPointsOnly(score),
      style: style?.copyWith(color: Colors.greenAccent),
    );
  }
}

/// Every number the reader found in the latest frame, so it is clear
/// whether nothing is read or something unexpected is.
class _TextFoundView extends StatelessWidget {
  const _TextFoundView({required this.controller});

  final ScoreboardScannerController controller;

  @override
  Widget build(BuildContext context) {
    final strings = _StringsScope.of(context);
    final found = controller.observations.map((o) => o.text).join('  ');
    return Padding(
      padding: const EdgeInsets.only(top: 4),
      child: Text(
        found.isEmpty ? strings.noDigitsFound : '${strings.digitsFound} $found',
        style: Theme.of(context).textTheme.bodySmall
            ?.copyWith(color: Colors.white70),
      ),
    );
  }
}

class _ScoreView extends StatelessWidget {
  const _ScoreView({required this.score, required this.uncertain});

  final BoardScore? score;

  /// The board no longer shows [score].
  final bool uncertain;

  @override
  Widget build(BuildContext context) {
    final strings = _StringsScope.of(context);
    final text = Theme.of(context).textTheme;
    final s = score;
    if (s == null) {
      return Text(strings.readingBoard, style: text.titleMedium);
    }
    const figures = [FontFeature.tabularFigures()];
    return Column(
      children: [
        Text(
          '${s.leftPoints} – ${s.rightPoints}',
          style: text.displayMedium?.copyWith(
            fontWeight: FontWeight.w700,
            fontFeatures: figures,
            color: uncertain ? Colors.amberAccent : null,
          ),
        ),
        if (s.hasSets)
          Text(
            strings.sets(s.leftSets, s.rightSets),
            style: text.titleMedium?.copyWith(fontFeatures: figures),
          ),
      ],
    );
  }
}

/// What the validator is waiting on: a change being confirmed, or an
/// illegal jump being held back.
class _PendingView extends StatelessWidget {
  const _PendingView({required this.controller});

  final ScoreboardScannerController controller;

  @override
  Widget build(BuildContext context) {
    final strings = _StringsScope.of(context);
    final style = Theme.of(context).textTheme.bodySmall;
    final pending = controller.pending;
    if (pending.isEmpty) {
      final uncertain = controller.scoreUncertain;
      return Text(
        uncertain ? strings.scoreUnconfirmed : strings.boardMatches,
        style: uncertain ? style?.copyWith(color: Colors.amberAccent) : style,
        textAlign: TextAlign.center,
      );
    }
    final p = pending.first;
    return Text(
      strings.checking(p.score, p.frames, p.stableFor.inMilliseconds / 1000),
      style: style?.copyWith(color: Colors.amberAccent),
      textAlign: TextAlign.center,
    );
  }
}

class _StatsView extends StatelessWidget {
  const _StatsView({required this.controller});

  final ScoreboardScannerController controller;

  @override
  Widget build(BuildContext context) {
    final s = controller.stats;
    return Text(
      _StringsScope.of(context).statsLine(
        s.framesPerSecond,
        s.recognitionTime.inMilliseconds,
        s.frameTime.inMilliseconds,
        s.lastEventLatency?.inMilliseconds,
      ),
      style: Theme.of(context).textTheme.bodySmall
          ?.copyWith(color: Colors.white70),
    );
  }
}

class _EventTile extends StatelessWidget {
  const _EventTile(this.event);

  final ScoreEvent event;

  @override
  Widget build(BuildContext context) {
    final strings = _StringsScope.of(context);
    final style = Theme.of(context).textTheme.bodySmall;
    final status = event.type == ScoreEventType.status;
    final warn =
        event.type == ScoreEventType.resync || (status && event.uncertain);
    final side = event.side;
    final what = status
        ? strings.statusChange(event.uncertain)
        : strings.eventType(event.type);
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 2),
      child: Row(
        children: [
          Expanded(
            child: Text(
              '$what'
              '${side == null ? '' : ' ${strings.side(side)}'}  ${event.score}',
              style: style?.copyWith(color: warn ? Colors.amberAccent : null),
            ),
          ),
          Text(
            '${event.timing.estimatedLatency.inMilliseconds} ms',
            style: style,
          ),
        ],
      ),
    );
  }
}

class _Message extends StatelessWidget {
  const _Message(this.text);

  final String text;

  @override
  Widget build(BuildContext context) => Center(
    child: Padding(
      padding: const EdgeInsets.all(24),
      child: Text(text, textAlign: TextAlign.center),
    ),
  );
}
