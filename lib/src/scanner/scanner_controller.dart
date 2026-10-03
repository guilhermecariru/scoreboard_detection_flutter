import 'dart:async';
import 'dart:math' as math;

import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';

import '../geometry/board_quad.dart';
import '../model/board_reading.dart';
import '../model/board_score.dart';
import '../model/score_event.dart';
import '../recognition/board_layout.dart';
import '../recognition/luma_crop.dart';
import '../recognition/text_observation.dart';
import '../sinks/score_sink.dart';
import '../validation/score_validator.dart';
import '../vision/digit_reader.dart';
import '../vision/gray_image.dart';
import '../vision/warp.dart';

class ScannerConfig {
  const ScannerConfig({
    this.resolution = ResolutionPreset.high,
    this.frameInterval = const Duration(milliseconds: 100),
    this.requireSets = true,
    this.cameraFieldOfView = 63,
    this.validator = const ValidatorConfig(),
  });

  /// Camera resolution. Higher reads smaller boards but costs more per frame.
  final ResolutionPreset resolution;

  /// Minimum time between processed frames (100 ms = at most 10 fps).
  final Duration frameInterval;

  /// Only allow starting once the set counters were found too. Turn off for
  /// boards that only show points.
  final bool requireSets;

  /// Field of view of the camera at 1x zoom, across the long side, in
  /// degrees. Used to undo perspective when the board is filmed at an angle.
  /// A slightly low value is safer than a high one; phone main cameras are
  /// around 63-70.
  final double cameraFieldOfView;

  final ValidatorConfig validator;
}

/// Everything the user set up for one scoreboard, so it can be saved and
/// restored by the host app.
class ScoreboardCalibration {
  const ScoreboardCalibration({
    required this.quad,
    required this.zoom,
    this.layout,
  });

  final BoardQuad quad;
  final double zoom;
  final BoardLayout? layout;

  Map<String, Object?> toJson() => {
    'quad': quad.toJson(),
    'zoom': zoom,
    'layout': layout?.toJson(),
  };

  static ScoreboardCalibration fromJson(Map<String, dynamic> json) =>
      ScoreboardCalibration(
        quad: BoardQuad.fromJson(json['quad'] as List),
        zoom: (json['zoom'] as num).toDouble(),
        layout: json['layout'] == null
            ? null
            : BoardLayout.fromJson((json['layout'] as Map).cast()),
      );
}

enum ScannerPhase { initializing, calibrating, scanning, error }

/// One frame as the recognizer saw it, for troubleshooting recognition.
class ScannerDiagnostics {
  const ScannerDiagnostics({
    required this.capturedAt,
    required this.phase,
    required this.boardImage,
    required this.boardAspectRatio,
    required this.observations,
    required this.reading,
    required this.layout,
    required this.recognitionTime,
  });

  final DateTime capturedAt;
  final ScannerPhase phase;

  /// The straightened board (PNG).
  final Uint8List boardImage;
  final double boardAspectRatio;
  final List<TextObservation> observations;
  final BoardScore? reading;
  final BoardLayout? layout;
  final Duration recognitionTime;

  /// Everything except the image.
  Map<String, Object?> toJson() => {
    'capturedAt': capturedAt.toUtc().toIso8601String(),
    'phase': phase.name,
    'boardAspectRatio': boardAspectRatio,
    'observations': [for (final o in observations) o.toJson()],
    'reading': reading?.toJson(),
    'layout': layout?.toJson(),
    'recognitionMs': recognitionTime.inMilliseconds,
  };
}

/// Live numbers about the pipeline, for display and diagnostics.
class ScannerStats {
  double framesPerSecond = 0;
  Duration recognitionTime = Duration.zero;
  Duration frameTime = Duration.zero;
  Duration? lastEventLatency;
  int processedFrames = 0;
  int unreadableFrames = 0;
}

/// Runs the camera, reads the scoreboard and emits validated [ScoreEvent]s.
///
/// 1. [initialize] starts the camera in the [ScannerPhase.calibrating] phase.
/// 2. The user places the [quad] on the board; every frame tries to find the
///    counters ([detectedLayout]).
/// 3. [startScanning] locks the layout and starts emitting [events] and
///    delivering them to [sinks].
class ScoreboardScannerController extends ChangeNotifier {
  ScoreboardScannerController({
    this.config = const ScannerConfig(),
    List<ScoreSink> sinks = const [],
    ScoreboardCalibration? calibration,
    DigitReader? reader,
  }) : _sinks = List.of(sinks),
       _reader = reader ?? DigitReader(),
       _quad = calibration?.quad ?? BoardQuad.initial,
       _zoom = calibration?.zoom ?? 1,
       _savedLayout = calibration?.layout,
       _validator = ScoreValidator(config: config.validator);

  final ScannerConfig config;
  final List<ScoreSink> _sinks;
  final DigitReader _reader;
  final ScoreValidator _validator;

  CameraController? _camera;
  ScannerPhase _phase = ScannerPhase.initializing;
  String? _error;
  bool _cameraAccessDenied = false;
  BoardQuad _quad;
  double _zoom;
  double _minZoom = 1, _maxZoom = 1;
  BoardLayout? _savedLayout;
  BoardLayout? _detectedLayout;
  BoardLayout? _layout;
  int _layoutMisses = 0;
  List<TextObservation> _observations = const [];
  LayoutReading? _reading;
  Uint8List? _boardImage;
  String _sessionId = '';
  final stats = ScannerStats();
  final _events = StreamController<ScoreEvent>.broadcast();
  final _diagnostics = StreamController<ScannerDiagnostics>.broadcast();
  final _recentEvents = <ScoreEvent>[];

  bool _busy = false;
  bool _disposed = false;
  DateTime? _lastFrameStart;

  CameraController? get camera => _camera;
  ScannerPhase get phase => _phase;
  String? get error => _error;

  /// The user refused camera access; it can only be granted in Settings.
  bool get cameraAccessDenied => _cameraAccessDenied;
  BoardQuad get quad => _quad;
  double get zoom => _zoom;
  double get minZoom => _minZoom;
  double get maxZoom => _maxZoom;

  /// Layout found in the latest calibration frames, null if none.
  BoardLayout? get detectedLayout => _detectedLayout;

  /// Layout being used while scanning.
  BoardLayout? get layout => _layout;

  /// Text found in the latest frame, in board coordinates.
  List<TextObservation> get observations => _observations;

  /// What the latest frame said, before validation.
  LayoutReading? get reading => _reading;

  /// The straightened board as the recognizer sees it (PNG), refreshed every
  /// few frames.
  Uint8List? get boardImage => _boardImage;

  /// Last validated score.
  BoardScore? get score => _validator.confirmed;

  /// Scores the validator is waiting to confirm.
  List<PendingScore> get pending => _validator.pending;

  List<ScoreEvent> get recentEvents => List.unmodifiable(_recentEvents);

  /// Confirmed score changes. Broadcast; listen before [startScanning].
  Stream<ScoreEvent> get events => _events.stream;

  /// Frames as the recognizer saw them (image, text found, reading), every
  /// few frames. For troubleshooting; nothing is produced without listeners.
  Stream<ScannerDiagnostics> get diagnostics => _diagnostics.stream;

  /// Identifies the current scanning session in sink payloads.
  String get sessionId => _sessionId;

  ScoreboardCalibration get calibration => ScoreboardCalibration(
    quad: _quad,
    zoom: _zoom,
    layout: _layout ?? _detectedLayout ?? _savedLayout,
  );

  void addSink(ScoreSink sink) => _sinks.add(sink);
  void removeSink(ScoreSink sink) => _sinks.remove(sink);

  Future<void> initialize() async {
    try {
      final cameras = await availableCameras();
      final description = cameras.firstWhere(
        (c) => c.lensDirection == CameraLensDirection.back,
        orElse: () => cameras.first,
      );
      final camera = CameraController(
        description,
        config.resolution,
        enableAudio: false,
        imageFormatGroup: ImageFormatGroup.yuv420,
      );
      await camera.initialize();
      if (_disposed) {
        await camera.dispose();
        return;
      }
      _camera = camera;
      _minZoom = await camera.getMinZoomLevel();
      _maxZoom = math.min(await camera.getMaxZoomLevel(), 10);
      await setZoom(_zoom);
      await camera.startImageStream(_onFrame);
      _phase = ScannerPhase.calibrating;
    } on CameraException catch (e) {
      _phase = ScannerPhase.error;
      _cameraAccessDenied = e.code == 'CameraAccessDenied';
      _error = '${e.code}: ${e.description}';
    }
    _notify();
  }

  void setQuad(BoardQuad quad) {
    _quad = quad;
    // A layout saved for another framing no longer matches.
    _savedLayout = null;
    _notify();
  }

  Future<void> setZoom(double zoom) async {
    _zoom = zoom.clamp(_minZoom, _maxZoom);
    _notify();
    await _camera?.setZoomLevel(_zoom);
  }

  /// Whether [startScanning] can be called.
  bool get canStart =>
      _phase == ScannerPhase.calibrating && _usableLayout != null;

  /// The layout [startScanning] would use, if it has every counter needed.
  BoardLayout? get _usableLayout {
    final layout = _detectedLayout ?? _savedLayout;
    if (layout == null || (config.requireSets && !layout.hasSets)) return null;
    return layout;
  }

  /// Locks the detected layout and starts emitting events. [sessionId]
  /// defaults to a random id.
  Future<void> startScanning({String? sessionId}) async {
    final layout = _usableLayout;
    if (_phase != ScannerPhase.calibrating || layout == null) return;
    _layout = layout;
    _savedLayout = layout;
    _validator.reset();
    _recentEvents.clear();
    _sessionId = sessionId ?? _randomId();
    _phase = ScannerPhase.scanning;
    _notify();
    await _focusOnBoard();
  }

  /// Back to calibration; the next [startScanning] starts a new session.
  Future<void> stopScanning() async {
    if (_phase != ScannerPhase.scanning) return;
    _phase = ScannerPhase.calibrating;
    _layout = null;
    _notify();
    try {
      await _camera?.setFocusMode(FocusMode.auto);
    } on CameraException catch (_) {}
  }

  Future<void> _focusOnBoard() async {
    final camera = _camera;
    if (camera == null) return;
    final center = _quad.center;
    try {
      if (camera.value.exposurePointSupported) {
        await camera.setExposurePoint(center);
      }
      if (camera.value.focusPointSupported) {
        await camera.setFocusPoint(center);
        // Give autofocus a moment, then stop it from hunting when people
        // walk in front of the board.
        await Future<void>.delayed(const Duration(milliseconds: 800));
        if (_phase == ScannerPhase.scanning) {
          await camera.setFocusMode(FocusMode.locked);
        }
      }
    } on CameraException catch (_) {
      // Not supported on this device: keep continuous autofocus.
    }
  }

  void _onFrame(CameraImage image) {
    if (_busy || _disposed) return;
    final now = DateTime.now();
    final last = _lastFrameStart;
    if (last != null && now.difference(last) < config.frameInterval) return;
    _busy = true;
    _lastFrameStart = now;
    if (last != null) {
      final fps = 1e6 / now.difference(last).inMicroseconds;
      stats.framesPerSecond = _smooth(stats.framesPerSecond, fps);
    }
    try {
      _process(image, now);
    } catch (e, stack) {
      _error = '$e';
      debugPrintStack(stackTrace: stack, label: 'scoreboard_detection: $e');
      _notify();
    } finally {
      _busy = false;
    }
  }

  void _process(CameraImage image, DateTime capturedAt) {
    final camera = _camera;
    if (camera == null) return;
    final watch = Stopwatch()..start();
    final corners = _quad.toFramePixels(
      image.width,
      image.height,
      _frameQuarterTurns(camera),
    );
    final plane = image.planes.first;
    final crop = cropLuma(
      plane: plane.bytes,
      bytesPerRow: plane.bytesPerRow,
      frameWidth: image.width,
      frameHeight: image.height,
      points: corners,
    );
    final board = warpBoard(
      crop,
      corners,
      camera: CameraIntrinsics.fromFieldOfView(
        width: image.width,
        height: image.height,
        horizontalFovDegrees: config.cameraFieldOfView,
        zoom: _zoom,
      ),
    );
    final scanning = _phase == ScannerPhase.scanning;
    final digits = scanning
        ? _reader.read(
            board,
            brightInk: _layout!.brightInk,
            near: _layout!.isAtCounter,
          )
        : _readEitherPolarity(board);
    watch.stop();

    final boardPng = stats.processedFrames % (scanning ? 10 : 3) == 0
        ? board.toPng()
        : null;
    if (boardPng != null) _boardImage = boardPng;
    stats.processedFrames++;
    stats.recognitionTime = _smoothDuration(
      stats.recognitionTime,
      watch.elapsed,
    );
    stats.frameTime = _smoothDuration(
      stats.frameTime,
      DateTime.now().difference(capturedAt),
    );
    _observations = digits.numbers;

    final glyphs = [for (final g in digits.glyphs) g.observation];
    if (scanning) {
      final layout = _layout!;
      final reading = layout.read(glyphs);
      _reading = reading;
      if (reading.score == null) stats.unreadableFrames++;
      final event = _validator.add(
        BoardReading(
          capturedAt: capturedAt,
          score: reading.score,
          confidence: reading.confidence,
          processingTime: DateTime.now().difference(capturedAt),
        ),
      );
      if (event != null) {
        _learn(layout, digits, event.score);
        _emit(event);
      }
    } else {
      final detected = BoardLayout.detect(
        glyphs,
        digits.aspectRatio,
        brightInk: digits.brightInk,
      );
      if (detected != null) {
        _detectedLayout = detected;
        _layoutMisses = 0;
      } else if (++_layoutMisses > 5) {
        _detectedLayout = null;
      }
      _reading = _detectedLayout?.read(glyphs);
    }
    if (boardPng != null && _diagnostics.hasListener) {
      _diagnostics.add(
        ScannerDiagnostics(
          capturedAt: capturedAt,
          phase: _phase,
          boardImage: boardPng,
          boardAspectRatio: digits.aspectRatio,
          observations: digits.numbers,
          reading: _reading?.score,
          layout: _layout ?? _detectedLayout,
          recognitionTime: watch.elapsed,
        ),
      );
    }
    _notify();
  }

  /// While setting up, the card colours are unknown: read the board as
  /// light-on-dark and as dark-on-light, and keep whichever gives a usable
  /// layout (with set counters, if possible) and clearer digits.
  DigitReading _readEitherPolarity(GrayImage board) {
    final light = _reader.read(board, brightInk: true);
    final dark = _reader.read(board, brightInk: false);
    int rank(DigitReading r) {
      final layout = BoardLayout.detect([
        for (final g in r.glyphs) g.observation,
      ], r.aspectRatio);
      if (layout == null) return 0;
      return layout.hasSets ? 2 : 1;
    }

    final (rl, rd) = (rank(light), rank(dark));
    if (rl != rd) return rl > rd ? light : dark;
    return light.score >= dark.score ? light : dark;
  }

  /// A confirmed score tells which digit every glyph on the board is: keep
  /// those shapes, so the board's own font becomes the reference.
  void _learn(BoardLayout layout, DigitReading digits, BoardScore score) {
    final values = {
      layout.leftPoints: score.leftPoints,
      layout.rightPoints: score.rightPoints,
      if (layout.hasSets) ...{
        layout.leftSets!: score.leftSets,
        layout.rightSets!: score.rightSets,
      },
    };
    for (final MapEntry(key: slot, value: value) in values.entries) {
      if (value == null) continue;
      final glyphs =
          digits.glyphs
              .where((g) => layout.slotFor(g.observation) == slot)
              .toList()
            ..sort(
              (a, b) =>
                  a.observation.box.left.compareTo(b.observation.box.left),
            );
      final text = '$value';
      if (glyphs.length != text.length) continue;
      for (var i = 0; i < glyphs.length; i++) {
        _reader.classifier.learn(glyphs[i].features, int.parse(text[i]));
      }
    }
  }

  void _emit(ScoreEvent event) {
    stats.lastEventLatency = event.timing.estimatedLatency;
    _recentEvents.insert(0, event);
    if (_recentEvents.length > 20) _recentEvents.removeLast();
    _events.add(event);
    for (final sink in _sinks) {
      sink.add(event, sessionId: _sessionId);
    }
  }

  /// How many clockwise quarter turns make a camera frame look like the
  /// preview. iOS already rotates frames to the device orientation.
  static int _frameQuarterTurns(CameraController camera) {
    if (defaultTargetPlatform != TargetPlatform.android) return 0;
    final device = switch (camera.value.deviceOrientation) {
      DeviceOrientation.portraitUp => 0,
      DeviceOrientation.landscapeLeft => 90,
      DeviceOrientation.portraitDown => 180,
      DeviceOrientation.landscapeRight => 270,
    };
    return ((camera.description.sensorOrientation - device + 360) % 360) ~/ 90;
  }

  static double _smooth(double previous, double value) =>
      previous == 0 ? value : previous * 0.8 + value * 0.2;

  static Duration _smoothDuration(Duration previous, Duration value) =>
      Duration(
        microseconds: _smooth(
          previous.inMicroseconds.toDouble(),
          value.inMicroseconds.toDouble(),
        ).round(),
      );

  static String _randomId() {
    final r = math.Random.secure();
    return List.generate(16, (_) => r.nextInt(16).toRadixString(16)).join();
  }

  void _notify() {
    if (!_disposed) notifyListeners();
  }

  @override
  void dispose() {
    _disposed = true;
    final camera = _camera;
    _camera = null;
    if (camera != null) {
      unawaited(() async {
        try {
          if (camera.value.isStreamingImages) await camera.stopImageStream();
        } finally {
          await camera.dispose();
        }
      }());
    }
    unawaited(_events.close());
    unawaited(_diagnostics.close());
    super.dispose();
  }
}
