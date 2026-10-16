import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:path_provider/path_provider.dart';
import 'package:scoreboard_detection/scoreboard_detection.dart';

/// Runs recorded matches through the scanner on the phone, as a user would
/// with the camera: the board outline is set, the scanner looks for the
/// counters, Start is pressed once it has found them for a moment, and it
/// scans to the end. Frames come from the video instead of the camera; the
/// reading, tracking and recording are the app's own. The screen shows the
/// video playing with the outline, the straightened board, this frame's
/// reading, the confirmed score, the time per frame and the updates sent.
///
/// Started by placing Documents/benchmark/benchmark.json on the phone: one
/// run, or a list of runs done one after another:
///
///     {"name": "abm", "video": "match.mp4",
///      "quad": [[x, y], ...4 corners, 0-1 of the frame, clockwise from
///               top left],
///      "quadTrack": [[ms, [[x, y], ...4 corners]], ...] (optional: the
///               outline moved during the video, from these times on),
///      "startMs": 0, "endMs": null, "fps": 10, "fieldOfView": 63,
///      "zoom": 1, "requireSets": true, "reader": "counters" | "digits"}
///
/// Writes `Documents/benchmark/run_<time>_<name>/`: frames.tsv (every frame
/// read), events.jsonl (every score update the app sent), summary.json,
/// and the app's own match recording. The settings file is then renamed,
/// so the benchmark runs once.
class BenchmarkPage extends StatefulWidget {
  const BenchmarkPage({super.key, required this.config});

  final File config;

  /// The benchmark settings file, if one is waiting to run.
  static Future<File?> pending() async {
    final dir = await getApplicationDocumentsDirectory();
    final file = File('${dir.path}/benchmark/benchmark.json');
    return file.existsSync() ? file : null;
  }

  @override
  State<BenchmarkPage> createState() => _BenchmarkPageState();
}

class _BenchmarkPageState extends State<BenchmarkPage> {
  static const _video = MethodChannel('scoreboard_example/video_frames');

  ScoreboardScannerController? _controller;
  String _title = 'Benchmark';
  String _status = 'Starting...';
  double _videoMs = 0, _durationMs = 0;
  int _frames = 0;
  final _events = <ScoreEvent>[];
  final _done = <String>[];
  bool _cancelled = false;
  ui.Image? _preview;
  List<Offset> _outline = const [];

  @override
  void initState() {
    super.initState();
    unawaited(_runAll());
  }

  @override
  void dispose() {
    _cancelled = true;
    unawaited(_video.invokeMethod('keepAwake', {'on': false}));
    _controller?.dispose();
    _preview?.dispose();
    super.dispose();
  }

  Future<void> _runAll() async {
    final decoded = jsonDecode(widget.config.readAsStringSync());
    final runs = decoded is List
        ? decoded.cast<Map<String, dynamic>>()
        : [decoded as Map<String, dynamic>];
    await _video.invokeMethod('keepAwake', {'on': true});
    for (final settings in runs) {
      if (_cancelled) break;
      final summary = await _run(settings);
      _done.add(
        '${settings['name'] ?? settings['video']}: ${summary['updates']} '
        'updates, ${summary['frames']} frames, '
        '${summary['msPerFrame']} ms per frame',
      );
      _controller?.dispose();
      _controller = null;
    }
    await _video.invokeMethod('keepAwake', {'on': false});
    widget.config.renameSync(
      '${widget.config.parent.path}/benchmark.done.json',
    );
    if (mounted) setState(() => _status = 'Done.\n${_done.join('\n')}');
  }

  Future<Map<String, Object?>> _run(Map<String, dynamic> settings) async {
    final base = widget.config.parent;
    final name = settings['name'] as String? ?? 'run';
    final stamp = DateTime.now().toIso8601String().replaceAll(':', '-');
    final out = Directory('${base.path}/run_${stamp}_$name')
      ..createSync(recursive: true);
    List<Offset> quadOf(List corners) => [
      for (final p in corners.cast<List>())
        Offset((p[0] as num).toDouble(), (p[1] as num).toDouble()),
    ];
    BoardQuad boardQuad(List<Offset> c) => BoardQuad(
      topLeft: c[0],
      topRight: c[1],
      bottomRight: c[2],
      bottomLeft: c[3],
    );
    final corners = quadOf(settings['quad'] as List);
    // The outline over time, if the user moved it during the video.
    final track = [
      for (final e in (settings['quadTrack'] as List? ?? const []).cast<List>())
        ((e[0] as num).toDouble(), quadOf(e[1] as List)),
    ];
    var trackAt = 0;
    final fps = (settings['fps'] as num?)?.toDouble() ?? 10;
    final startMs = (settings['startMs'] as num?)?.toDouble() ?? 0;
    final endMs = (settings['endMs'] as num?)?.toDouble();
    final counters = settings['reader'] != 'digits';

    final controller = _controller = ScoreboardScannerController(
      config: ScannerConfig(
        cameraFieldOfView: (settings['fieldOfView'] as num?)?.toDouble() ?? 63,
        requireSets: settings['requireSets'] as bool? ?? true,
        counterModel: counters
            ? await ScoreboardScannerController.loadCounterReader()
            : null,
      ),
      sinks: [
        RecordingScoreSink(directory: Directory('${out.path}/recording')),
      ],
      calibration: ScoreboardCalibration(
        quad: boardQuad(corners),
        zoom: (settings['zoom'] as num?)?.toDouble() ?? 1,
      ),
    )..initializeWithoutCamera();
    _outline = corners;
    _events.clear();
    _frames = 0;
    if (mounted) {
      setState(
        () => _title =
            '$name · ${counters ? 'counter reader + tracker' : 'digit reader'}',
      );
    }
    final events = File('${out.path}/events.jsonl').openWrite();
    final frames = File('${out.path}/frames.tsv').openWrite()
      ..writeln('video_ms\tphase\treading\tconfirmed\tread_ms\tuncertain');
    // The counter reader's output for every frame the tracker was given,
    // to replay the tracker on a computer: little-endian int32 video ms,
    // then the 41 probabilities of each of the 4 counters (left points,
    // right points, left sets, right sets) as uint16 (x 65535; all 0 for a
    // counter the board does not have).
    final probabilities = File('${out.path}/counters.bin').openWrite();
    final subscription = controller.events.listen((e) {
      _events.insert(0, e);
      events.writeln(
        jsonEncode({
          'videoMs': e.timing.confirmedAt.difference(_epoch).inMilliseconds,
          'changedAtVideoMs': e.timing.estimatedChangeAt
              .difference(_epoch)
              .inMilliseconds,
          'type': e.type.name,
          'score': '${e.score}',
          'previous': e.previous == null ? null : '${e.previous}',
          'uncertain': e.uncertain,
          'reverts': e.reverts,
        }),
      );
    });

    final info = await _video.invokeMapMethod<String, Object?>('open', {
      'path': '${base.path}/${settings['video']}',
      'startMs': startMs,
    });
    _durationMs = endMs ?? (info!['durationMs']! as num).toDouble();
    final wall = Stopwatch()..start();
    var readMs = 0;
    var readyFrames = 0;
    var target = startMs;
    while (!_cancelled) {
      final f = await _video.invokeMapMethod<String, Object?>('next', {
        'atLeastMs': target,
      });
      if (f == null) break;
      final ms = (f['timeMs']! as num).toDouble();
      if (endMs != null && ms > endMs) break;
      while (trackAt < track.length && track[trackAt].$1 <= ms) {
        _outline = track[trackAt].$2;
        controller.setQuad(boardQuad(_outline));
        trackAt++;
      }
      final frame = LumaFrame(
        bytes: (f['bytes']! as Uint8List),
        width: f['width']! as int,
        height: f['height']! as int,
        bytesPerRow: f['bytesPerRow']! as int,
        uv: f['uv'] as Uint8List?,
        uvBytesPerRow: f['uvBytesPerRow'] as int? ?? 0,
        uvWidth: f['uvWidth'] as int?,
        uvHeight: f['uvHeight'] as int?,
        capturedAt: _epoch.add(Duration(microseconds: (ms * 1000).round())),
      );
      await controller.processFrame(frame);
      // Like a user: press Start once the counters have been found for a
      // second of video.
      if (controller.phase == ScannerPhase.calibrating) {
        readyFrames = controller.canStart ? readyFrames + 1 : 0;
        if (readyFrames >= fps) {
          await controller.startScanning(sessionId: 'benchmark');
        }
      }
      readMs += controller.stats.recognitionTime.inMilliseconds;
      final counterFrame = controller.counterFrame;
      if (counterFrame != null) {
        probabilities.add(_packCounters(ms.round(), counterFrame));
      }
      frames.writeln(
        [
          ms.round(),
          controller.phase.name,
          controller.reading?.score ?? '',
          controller.score ?? '',
          controller.stats.recognitionTime.inMilliseconds,
          controller.scoreUncertain ? 1 : 0,
        ].join('\t'),
      );
      _frames++;
      target = ms + 1000 / fps;
      if (_frames % 3 == 0 && mounted) {
        final preview = await _previewOf(frame);
        if (!mounted) break;
        setState(() {
          _preview?.dispose();
          _preview = preview;
          _videoMs = ms;
          _status = controller.phase == ScannerPhase.scanning
              ? 'Scanning'
              : 'Setting up: looking for the counters';
        });
      }
    }
    await _video.invokeMethod('close');
    await subscription.cancel();
    await controller.stopScanning();
    await events.close();
    await frames.close();
    await probabilities.close();
    final summary = <String, Object?>{
      'name': name,
      'video': settings['video'],
      'reader': counters ? 'counters' : 'digits',
      'frames': _frames,
      'videoSeconds': (_videoMs - startMs) / 1000,
      'wallSeconds': wall.elapsedMilliseconds / 1000,
      'msPerFrame': _frames == 0 ? 0 : (readMs / _frames).round(),
      'updates': _events.length,
      'finalScore': '${controller.score}',
      'cancelled': _cancelled,
    };
    File('${out.path}/summary.json')
        .writeAsStringSync(const JsonEncoder.withIndent('  ').convert(summary));
    return summary;
  }

  /// A small colour picture of the frame (every 4th pixel), for the screen.
  static Future<ui.Image> _previewOf(LumaFrame f) {
    const step = 4;
    final w = f.width ~/ step, h = f.height ~/ step;
    final rgba = Uint8List(w * h * 4);
    final uv = f.uv;
    for (var y = 0; y < h; y++) {
      for (var x = 0; x < w; x++) {
        final yy = f.bytes[y * step * f.bytesPerRow + x * step].toDouble();
        var u = 0.0, v = 0.0;
        if (uv != null) {
          final i = (y * step ~/ 2) * f.uvBytesPerRow + (x * step ~/ 2) * 2;
          if (i + 1 < uv.length) {
            u = uv[i] - 128.0;
            v = uv[i + 1] - 128.0;
          }
        }
        final o = (y * w + x) * 4;
        rgba[o] = (yy + 1.402 * v).round().clamp(0, 255);
        rgba[o + 1] = (yy - 0.344 * u - 0.714 * v).round().clamp(0, 255);
        rgba[o + 2] = (yy + 1.772 * u).round().clamp(0, 255);
        rgba[o + 3] = 255;
      }
    }
    final done = Completer<ui.Image>();
    ui.decodeImageFromPixels(
      rgba,
      w,
      h,
      ui.PixelFormat.rgba8888,
      done.complete,
    );
    return done.future;
  }

  static final _epoch = DateTime.utc(2000);

  @override
  Widget build(BuildContext context) {
    final c = _controller;
    final image = c?.boardImage;
    final preview = _preview;
    String clock(double ms) {
      final s = ms ~/ 1000;
      return '${s ~/ 3600}:${(s ~/ 60 % 60).toString().padLeft(2, '0')}:'
          '${(s % 60).toString().padLeft(2, '0')}';
    }

    return Scaffold(
      appBar: AppBar(title: Text(_title)),
      body: ListView(
        padding: const EdgeInsets.all(16),
        children: [
          if (preview != null)
            AspectRatio(
              aspectRatio: preview.width / preview.height,
              child: CustomPaint(painter: _Preview(preview, _outline)),
            ),
          const SizedBox(height: 8),
          Text(_status),
          const SizedBox(height: 8),
          LinearProgressIndicator(
            value: _durationMs == 0 ? null : _videoMs / _durationMs,
          ),
          const SizedBox(height: 8),
          Text(
            'Video ${clock(_videoMs)} / ${clock(_durationMs)} · '
            '$_frames frames · '
            'reading ${c?.stats.recognitionTime.inMilliseconds ?? 0} ms',
          ),
          if (image != null) ...[
            const SizedBox(height: 12),
            SizedBox(
              height: 100,
              child: Image.memory(image, gaplessPlayback: true),
            ),
          ],
          const SizedBox(height: 12),
          Text(
            'This frame: ${c?.reading?.score ?? '-'}   '
            'Confirmed: ${c?.score ?? '-'}',
            style: Theme.of(context).textTheme.titleMedium,
          ),
          const SizedBox(height: 12),
          for (final e in _events.take(10))
            Text(
              '${clock(e.timing.confirmedAt.difference(_epoch).inMilliseconds.toDouble())}  '
              '${e.type.name}  ${e.score}',
            ),
          for (final d in _done) Text(d),
        ],
      ),
    );
  }
}

class _Preview extends CustomPainter {
  _Preview(this.image, this.outline);

  final ui.Image image;
  final List<Offset> outline;

  @override
  void paint(Canvas canvas, Size size) {
    canvas.drawImageRect(
      image,
      Rect.fromLTWH(0, 0, image.width.toDouble(), image.height.toDouble()),
      Offset.zero & size,
      Paint()..filterQuality = FilterQuality.low,
    );
    if (outline.length == 4) {
      final path = Path()
        ..addPolygon([
          for (final p in outline)
            Offset(p.dx * size.width, p.dy * size.height),
        ], true);
      canvas.drawPath(
        path,
        Paint()
          ..color = Colors.amberAccent
          ..style = PaintingStyle.stroke
          ..strokeWidth = 2,
      );
    }
  }

  @override
  bool shouldRepaint(_Preview old) =>
      old.image != image || old.outline != outline;
}

Uint8List _packCounters(int ms, CounterFrame frame) {
  const n = CounterFrame.classes;
  final out = ByteData(4 + 4 * n * 2)..setInt32(0, ms, Endian.little);
  final counters = [
    frame.leftPoints,
    frame.rightPoints,
    frame.leftSets,
    frame.rightSets,
  ];
  for (var c = 0; c < 4; c++) {
    final p = counters[c];
    if (p == null) continue;
    for (var i = 0; i < n; i++) {
      out.setUint16(
        4 + (c * n + i) * 2,
        (p[i].clamp(0.0, 1.0) * 65535).round(),
        Endian.little,
      );
    }
  }
  return out.buffer.asUint8List();
}
