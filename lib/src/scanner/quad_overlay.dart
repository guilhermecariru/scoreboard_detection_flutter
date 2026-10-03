import 'package:flutter/material.dart';

import '../geometry/board_quad.dart';
import '../model/board_score.dart';
import '../recognition/board_layout.dart';
import '../recognition/text_observation.dart';
import 'scanner_controller.dart';

/// Drawn over the camera preview: the board outline with draggable corners,
/// the counters found on the board, and pinch-to-zoom.
class QuadOverlay extends StatefulWidget {
  const QuadOverlay({super.key, required this.controller});

  final ScoreboardScannerController controller;

  @override
  State<QuadOverlay> createState() => _QuadOverlayState();
}

class _QuadOverlayState extends State<QuadOverlay> {
  static const _handleRadius = 14.0;
  static const _grabDistance = 44.0;

  int? _corner;
  bool _movingQuad = false;
  Offset _lastPoint = Offset.zero;
  double _zoomAtStart = 1;

  ScoreboardScannerController get c => widget.controller;
  bool get _editable => c.phase == ScannerPhase.calibrating;

  void _onScaleStart(ScaleStartDetails d, Size size) {
    _zoomAtStart = c.zoom;
    _corner = null;
    _movingQuad = false;
    if (!_editable || d.pointerCount > 1) return;
    final p = d.localFocalPoint;
    var best = _grabDistance;
    for (var i = 0; i < 4; i++) {
      final distance =
          (c.quad.corners[i].scale(size.width, size.height) - p).distance;
      if (distance < best) {
        best = distance;
        _corner = i;
      }
    }
    if (_corner == null && _quadPath(c.quad, size).contains(p)) {
      _movingQuad = true;
    }
    _lastPoint = p;
  }

  void _onScaleUpdate(ScaleUpdateDetails d, Size size) {
    if (d.pointerCount > 1) {
      _corner = null;
      _movingQuad = false;
      c.setZoom(_zoomAtStart * d.scale);
      return;
    }
    if (!_editable) return;
    final normalized = Offset(
      d.localFocalPoint.dx / size.width,
      d.localFocalPoint.dy / size.height,
    );
    if (_corner != null) {
      c.setQuad(c.quad.withCorner(_corner!, normalized));
    } else if (_movingQuad) {
      final delta = d.localFocalPoint - _lastPoint;
      final shift = Offset(delta.dx / size.width, delta.dy / size.height);
      final moved = c.quad.corners.map((p) => p + shift).toList();
      if (moved.every(
        (p) => p.dx >= 0 && p.dx <= 1 && p.dy >= 0 && p.dy <= 1,
      )) {
        c.setQuad(
          BoardQuad(
            topLeft: moved[0],
            topRight: moved[1],
            bottomRight: moved[2],
            bottomLeft: moved[3],
          ),
        );
      }
    }
    _lastPoint = d.localFocalPoint;
  }

  @override
  Widget build(BuildContext context) {
    return LayoutBuilder(
      builder: (context, constraints) {
        final size = constraints.biggest;
        return GestureDetector(
          behavior: HitTestBehavior.opaque,
          onScaleStart: (d) => _onScaleStart(d, size),
          onScaleUpdate: (d) => _onScaleUpdate(d, size),
          onScaleEnd: (_) {
            _corner = null;
            _movingQuad = false;
          },
          child: CustomPaint(
            size: size,
            painter: _OverlayPainter(
              quad: c.quad,
              layout: c.layout ?? c.detectedLayout,
              observations: _editable ? c.observations : const [],
              values: _slotValues(),
              scanning: c.phase == ScannerPhase.scanning,
              handleRadius: _editable ? _handleRadius : 0,
            ),
          ),
        );
      },
    );
  }

  /// Text to show next to each counter, and whether it disagrees with the
  /// latest frame. While setting up: what the latest frame read. While
  /// scanning: the confirmed score, so a digit missed in one frame does not
  /// make the labels flicker.
  Map<LayoutSlot, (String, bool)> _slotValues() {
    final layout = c.layout ?? c.detectedLayout;
    if (layout == null) return const {};
    final raw = c.reading?.score;
    final shown = c.phase == ScannerPhase.scanning ? c.score ?? raw : raw;
    String v(int? n) => n?.toString() ?? '?';
    (String, bool) entry(int? Function(BoardScore? s) of) =>
        (v(of(shown)), raw == null || of(raw) != of(shown));
    return {
      layout.leftPoints: entry((s) => s?.leftPoints),
      layout.rightPoints: entry((s) => s?.rightPoints),
      if (layout.hasSets) ...{
        layout.leftSets!: entry((s) => s?.leftSets),
        layout.rightSets!: entry((s) => s?.rightSets),
      },
    };
  }
}

Path _quadPath(BoardQuad quad, Size size) {
  final points = quad.corners
      .map((p) => p.scale(size.width, size.height))
      .toList();
  return Path()..addPolygon(points, true);
}

class _OverlayPainter extends CustomPainter {
  _OverlayPainter({
    required this.quad,
    required this.layout,
    required this.observations,
    required this.values,
    required this.scanning,
    required this.handleRadius,
  });

  final BoardQuad quad;
  final BoardLayout? layout;
  final List<TextObservation> observations;
  final Map<LayoutSlot, (String, bool)> values;
  final bool scanning;
  final double handleRadius;

  @override
  void paint(Canvas canvas, Size size) {
    final outline = _quadPath(quad, size);
    final accent = scanning ? Colors.greenAccent : Colors.amberAccent;

    // Dim everything outside the board.
    canvas.drawPath(
      Path()
        ..fillType = PathFillType.evenOdd
        ..addRect(Offset.zero & size)
        ..addPath(outline, Offset.zero),
      Paint()..color = Colors.black.withValues(alpha: 0.45),
    );
    canvas.drawPath(
      outline,
      Paint()
        ..style = PaintingStyle.stroke
        ..strokeWidth = 2.5
        ..color = accent,
    );

    Path boardPolygon(Rect r) => Path()
      ..addPolygon([
        for (final p in [r.topLeft, r.topRight, r.bottomRight, r.bottomLeft])
          quad.fromBoard(p).scale(size.width, size.height),
      ], true);

    for (final o in observations) {
      canvas.drawPath(
        boardPolygon(o.box),
        Paint()
          ..style = PaintingStyle.stroke
          ..strokeWidth = 1
          ..color = Colors.white.withValues(alpha: 0.6),
      );
    }

    final l = layout;
    if (l != null) {
      for (final slot in l.slots) {
        // Tall enough for the digits, wide enough for two of them.
        final h = slot.height * 1.2;
        final w = slot.height * 1.3 / l.aspectRatio;
        final rect = Rect.fromCenter(center: slot.center, width: w, height: h);
        canvas.drawPath(
          boardPolygon(rect),
          Paint()
            ..style = PaintingStyle.stroke
            ..strokeWidth = 2
            ..color = accent,
        );
        final label = values[slot];
        if (label != null) {
          final (text, differs) = label;
          final anchor = quad
              .fromBoard(Offset(rect.left, rect.top))
              .scale(size.width, size.height);
          // Amber while scanning: the latest frame reads something else.
          _label(
            canvas,
            text,
            anchor,
            scanning && differs ? Colors.amberAccent : accent,
          );
        }
      }
    }

    if (handleRadius > 0) {
      for (final p in quad.corners) {
        final center = p.scale(size.width, size.height);
        canvas.drawCircle(
          center,
          handleRadius,
          Paint()..color = Colors.black54,
        );
        canvas.drawCircle(
          center,
          handleRadius,
          Paint()
            ..style = PaintingStyle.stroke
            ..strokeWidth = 3
            ..color = accent,
        );
      }
    }
  }

  void _label(Canvas canvas, String text, Offset anchor, Color color) {
    final painter = TextPainter(
      text: TextSpan(
        text: ' $text ',
        style: TextStyle(
          color: Colors.black,
          backgroundColor: color,
          fontSize: 14,
          fontWeight: FontWeight.w700,
          fontFeatures: const [FontFeature.tabularFigures()],
        ),
      ),
      textDirection: TextDirection.ltr,
    )..layout();
    painter.paint(canvas, anchor - Offset(0, painter.height + 2));
  }

  @override
  bool shouldRepaint(_OverlayPainter old) => true;
}
