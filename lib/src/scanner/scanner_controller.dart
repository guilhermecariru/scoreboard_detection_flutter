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
import '../validation/score_tracker.dart';
import '../validation/score_validator.dart';
import '../vision/counter_net.dart';
import '../vision/digit_reader.dart';
import '../vision/warp.dart';
import 'board_reader_worker.dart';
import 'glare_exposure.dart';

class ScannerConfig {
  const ScannerConfig({
    this.resolution = ResolutionPreset.high,
    this.frameInterval = const Duration(milliseconds: 100),
    this.requireSets = true,
    this.cameraFieldOfView = 63,
    this.validator = const ValidatorConfig(),
    this.useDigitNetwork = true,
    this.counterModel,
    this.lowerExposureForGlare = true,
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

  /// Read digits with the trained network (true) or by matching font
  /// templates (false).
  final bool useDigitNetwork;

  /// The counter reader: a TensorFlow Lite model
  /// (tool/train/export_tflite.py) or weights for the plain-Dart
  /// [CounterNet] (tool/train/export_counter_net.py). With it, scanning
  /// reads whole counters and a [ScoreTracker] weighs the evidence over
  /// time; without it, single digits are read and the [ScoreValidator]
  /// counts agreeing frames.
  final Uint8List? counterModel;

  /// While scanning with [counterModel], darken the camera step by step
  /// when glare keeps washing counters out, and bring it back once the
  /// glare is gone ([GlareExposure]).
  final bool lowerExposureForGlare;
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

/// A frame's brightness plane from somewhere other than the camera (a
/// recorded match, for benchmarks): one byte per pixel, rows [bytesPerRow]
/// apart, upright. Optionally its colour too ([uv]).
class LumaFrame {
  const LumaFrame({
    required this.bytes,
    required this.width,
    required this.height,
    required this.bytesPerRow,
    required this.capturedAt,
    this.uv,
    this.uvBytesPerRow = 0,
    this.uvWidth,
    this.uvHeight,
    this.videoRange = false,
  });

  final Uint8List bytes;
  final int width;
  final int height;
  final int bytesPerRow;
  final DateTime capturedAt;

  /// The frame's colour, if known: Cb and Cr interleaved (CbCrCbCr...) at
  /// half the width and height, rows [uvBytesPerRow] apart, as in iOS's
  /// biplanar 4:2:0 frames (and NV12).
  final Uint8List? uv;
  final int uvBytesPerRow;

  /// Size of the colour plane in Cb-Cr pairs; half the frame's, rounded up,
  /// when not given.
  final int? uvWidth;
  final int? uvHeight;

  /// The frame uses video range (Y 16-235, Cb and Cr 16-240) rather than
  /// full range. Only affects the colour board.
  final bool videoRange;

  ChromaPlanes? get _chroma {
    final uv = this.uv;
    if (uv == null) return null;
    return ChromaPlanes.interleaved(
      bytes: uv,
      bytesPerRow: uvBytesPerRow,
      width: uvWidth ?? (width + 1) ~/ 2,
      height: uvHeight ?? (height + 1) ~/ 2,
      videoRange: videoRange,
    );
  }
}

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
  }) : _sinks = List.of(sinks),
       _quad = calibration?.quad ?? BoardQuad.initial,
       _zoom = calibration?.zoom ?? 1,
       _savedLayout = calibration?.layout,
       _validator = ScoreValidator(config: config.validator),
       _tracker = ScoreTracker(config: config.validator);

  /// The counter reader shipped with this package, for
  /// [ScannerConfig.counterModel]; null if it cannot be loaded.
  static Future<Uint8List?> loadCounterReader() async {
    try {
      final data = await rootBundle.load(
        'packages/scoreboard_detection/assets/counter_reader.tflite',
      );
      return data.buffer.asUint8List(data.offsetInBytes, data.lengthInBytes);
    } catch (_) {
      return null;
    }
  }

  final ScannerConfig config;
  final List<ScoreSink> _sinks;
  final ScoreValidator _validator;
  final ScoreTracker _tracker;
  final _glare = GlareExposure();

  bool get _useTracker => config.counterModel != null;
  Future<BoardReaderWorker>? _worker;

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
  CounterFrame? _counterFrame;
  List<Uint8List>? _counterCrops;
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

  /// The counter reader's output for the latest frame, as given to the
  /// tracker; null when the frame was not read that way.
  CounterFrame? get counterFrame => _counterFrame;

  /// The crops [counterFrame] was read from (Y, U and V planes of 40 x 80),
  /// in [BoardLayout.slots] order. Stays on the device, for diagnostics.
  List<Uint8List>? get counterCrops => _counterCrops;

  /// The straightened board as the recognizer sees it (PNG), refreshed every
  /// few frames.
  Uint8List? get boardImage => _boardImage;

  /// Last validated score.
  BoardScore? get score =>
      _useTracker ? _tracker.confirmed : _validator.confirmed;

  /// The board no longer shows [score]: it reads as something else
  /// ([ScoreTracker.uncertain]). Only with the counter reader.
  bool get scoreUncertain => _useTracker && _tracker.uncertain;

  /// Scores waiting to be confirmed, most advanced first.
  List<TrackedScore> get pending => _useTracker
      ? _tracker.pending
      : [
          for (final p in _validator.pending)
            TrackedScore(
              score: p.score,
              probability: p.confidence,
              frames: p.frames,
              stableFor: p.stableFor,
            ),
        ];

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

  /// Starts without a camera: frames come from [processFrame] instead, and
  /// go through exactly the same reading, validation and sinks. For
  /// running recorded matches as a user would.
  void initializeWithoutCamera() {
    if (_phase != ScannerPhase.initializing) return;
    _phase = ScannerPhase.calibrating;
    _notify();
  }

  /// Reads one frame from a source other than the camera (see
  /// [initializeWithoutCamera]). Frames are read one at a time: the next
  /// should be passed once this one is done.
  Future<void> processFrame(LumaFrame frame) async {
    if (_disposed || _camera != null) return;
    await _process(
      bytes: frame.bytes,
      bytesPerRow: frame.bytesPerRow,
      width: frame.width,
      height: frame.height,
      chroma: frame._chroma,
      quarterTurns: 0,
      capturedAt: frame.capturedAt,
    );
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
    _tracker.reset();
    _resetExposure();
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
    _resetExposure();
    try {
      await _camera?.setFocusMode(FocusMode.auto);
    } on CameraException catch (_) {}
  }

  void _resetExposure() {
    if (_glare.offset == 0) return;
    _glare.reset();
    _setExposureOffset(0);
  }

  Future<void> _setExposureOffset(double offset) async {
    final camera = _camera;
    if (camera == null) return;
    try {
      final lowest = await camera.getMinExposureOffset();
      await camera.setExposureOffset(offset < lowest ? lowest : offset);
    } on CameraException catch (_) {
      // Not supported on this device.
    }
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
    unawaited(() async {
      try {
        final plane = image.planes.first;
        await _process(
          bytes: plane.bytes,
          bytesPerRow: plane.bytesPerRow,
          width: image.width,
          height: image.height,
          chroma: chromaOf(image),
          quarterTurns: _frameQuarterTurns(_camera!),
          capturedAt: now,
        );
      } catch (e, stack) {
        if (_disposed) return;
        _error = '$e';
        debugPrintStack(stackTrace: stack, label: 'scoreboard_detection: $e');
        _notify();
      } finally {
        _busy = false;
      }
    }());
  }

  Future<void> _process({
    required Uint8List bytes,
    required int bytesPerRow,
    required int width,
    required int height,
    required ChromaPlanes? chroma,
    required int quarterTurns,
    required DateTime capturedAt,
  }) async {
    final corners = _quad.toFramePixels(width, height, quarterTurns);
    final crop = cropLuma(
      plane: bytes,
      bytesPerRow: bytesPerRow,
      frameWidth: width,
      frameHeight: height,
      points: corners,
    );
    // The colour of the same part, for the colour board (if the frame has
    // it, and it is all there).
    final chromaCrop = chroma != null && chroma.isValid
        ? cropChroma(chroma, points: corners)
        : null;
    // Straightening and reading happen on a background isolate.
    final worker = await (_worker ??= BoardReaderWorker.start(
      useNetwork: config.useDigitNetwork,
      counterModel: config.counterModel,
    ));
    final result = await worker.read(
      BoardReadRequest(
        crop: crop,
        chroma: chromaCrop,
        corners: corners,
        camera: CameraIntrinsics.fromFieldOfView(
          width: width,
          height: height,
          horizontalFovDegrees: config.cameraFieldOfView,
          zoom: _zoom,
        ),
        layout: _phase == ScannerPhase.scanning ? _layout : null,
      ),
    );
    if (_disposed) return;
    final board = result.board, digits = result.digits;
    final scanning = _phase == ScannerPhase.scanning && _layout != null;

    final boardPng = stats.processedFrames % (scanning ? 10 : 3) == 0
        ? board.toPng()
        : null;
    if (boardPng != null) _boardImage = boardPng;
    stats.processedFrames++;
    stats.recognitionTime = _smoothDuration(stats.recognitionTime, result.time);
    stats.frameTime = _smoothDuration(
      stats.frameTime,
      DateTime.now().difference(capturedAt),
    );
    _observations = digits.numbers;

    final glyphs = [for (final g in digits.glyphs) g.observation];
    final counters = result.counters;
    _counterFrame = null;
    _counterCrops = result.counterCrops;
    if (scanning && counters != null) {
      final layout = _layout!;
      final frame = _counterFrame = CounterFrame(
        capturedAt: capturedAt,
        leftPoints: counters[0],
        rightPoints: counters[1],
        leftSets: layout.hasSets ? counters[2] : null,
        rightSets: layout.hasSets ? counters[3] : null,
      );
      final event = _tracker.add(frame);
      _reading = _counterReading(counters, layout.hasSets);
      if (config.lowerExposureForGlare) {
        final offset = _glare.add(
          capturedAt,
          counters: counters.length,
          washed: result.washedOut,
        );
        if (offset != null) _setExposureOffset(offset);
      }
      if (_reading?.score == null) stats.unreadableFrames++;
      if (event != null) _emit(event);
    } else if (scanning) {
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
        brightInk: digits.brightInk ?? true,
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
          recognitionTime: result.time,
        ),
      );
    }
    _notify();
  }

  /// What this frame's counters say on their own (for display): each
  /// counter's most likely value, if any counter is unreadable, null.
  static LayoutReading _counterReading(List<Float32List> c, bool sets) {
    int? best(Float32List p) {
      var k = 0;
      for (var i = 1; i < p.length; i++) {
        if (p[i] > p[k]) k = i;
      }
      return k == CounterNet.unreadable ? null : k;
    }

    final values = [for (final p in c) best(p)];
    var confidence = 1.0;
    for (final p in c) {
      var top = 0.0;
      for (final v in p) {
        if (v > top) top = v;
      }
      if (top < confidence) confidence = top;
    }
    if (values.take(sets ? 4 : 2).contains(null)) {
      return LayoutReading(null, confidence);
    }
    return LayoutReading(
      BoardScore(
        leftPoints: values[0]!,
        rightPoints: values[1]!,
        leftSets: sets ? values[2] : null,
        rightSets: sets ? values[3] : null,
      ),
      confidence,
    );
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
        unawaited(
          _worker?.then((w) => w.learn(glyphs[i].features, int.parse(text[i]))),
        );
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

  /// The colour planes of a camera frame, null if it has none we know.
  ///
  /// iOS: two planes (biplanar 4:2:0), Cb and Cr interleaved in the second;
  /// the camera plugin asks for '420v', video range. Android YUV_420_888:
  /// separate U and V planes, each with its own pixel stride; taken as full
  /// range (JFIF), which camera YUV output normally is.
  @visibleForTesting
  static ChromaPlanes? chromaOf(CameraImage image) {
    final planes = image.planes;
    final width = (image.width + 1) ~/ 2, height = (image.height + 1) ~/ 2;
    final raw = image.format.raw;
    if (planes.length == 2 && (raw == _ios420Video || raw == _ios420Full)) {
      final uv = planes[1];
      return ChromaPlanes.interleaved(
        bytes: uv.bytes,
        bytesPerRow: uv.bytesPerRow,
        width: uv.width ?? width,
        height: uv.height ?? height,
        videoRange: raw == _ios420Video,
      );
    }
    if (planes.length == 3 && image.format.group == ImageFormatGroup.yuv420) {
      ChromaPlane plane(Plane p) => ChromaPlane(
        bytes: p.bytes,
        bytesPerRow: p.bytesPerRow,
        pixelStride: p.bytesPerPixel ?? 1,
      );
      return ChromaPlanes(
        u: plane(planes[1]),
        v: plane(planes[2]),
        width: width,
        height: height,
      );
    }
    return null;
  }

  /// kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange ('420v') and
  /// ...FullRange ('420f').
  static const _ios420Video = 0x34323076, _ios420Full = 0x34323066;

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
    unawaited(_worker?.then((w) => w.dispose()));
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
