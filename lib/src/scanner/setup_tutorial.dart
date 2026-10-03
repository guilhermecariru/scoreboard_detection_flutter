import 'dart:math' as math;

import 'package:flutter/material.dart';

import 'scanner_controller.dart';
import 'scanner_strings.dart';

enum _Hint { none, pinch, dragCorner }

class _Step {
  const _Step({required this.icon, this.target, this.hint = _Hint.none});

  final IconData icon;

  /// Which part of the scanner to spotlight; null dims everything.
  final _Target? target;
  final _Hint hint;
}

enum _Target { preview, start }

/// Texts are in [ScannerStrings.tutorial], in the same order.
const _steps = [
  _Step(icon: Icons.videocam_outlined),
  _Step(icon: Icons.pinch_outlined, target: _Target.preview, hint: _Hint.pinch),
  _Step(icon: Icons.crop_free, target: _Target.preview, hint: _Hint.dragCorner),
  _Step(icon: Icons.fact_check_outlined, target: _Target.preview),
  _Step(icon: Icons.play_arrow_rounded, target: _Target.start),
];

/// Step-by-step translucent guide over the scanner's setup screen.
///
/// Dims the screen except the part being explained, and animates the
/// gesture to use. Blocks touches to the scanner while open.
class SetupTutorial extends StatefulWidget {
  const SetupTutorial({
    super.key,
    required this.strings,
    required this.controller,
    required this.previewKey,
    required this.startKey,
    required this.onClose,
  });

  final ScannerStrings strings;
  final ScoreboardScannerController controller;

  /// Key of the widget covering exactly the camera preview.
  final GlobalKey previewKey;
  final GlobalKey startKey;
  final VoidCallback onClose;

  @override
  State<SetupTutorial> createState() => _SetupTutorialState();
}

class _SetupTutorialState extends State<SetupTutorial>
    with SingleTickerProviderStateMixin {
  late final _animation = AnimationController(
    vsync: this,
    duration: const Duration(milliseconds: 1800),
  )..repeat();
  int _index = 0;

  @override
  void initState() {
    super.initState();
    // Spotlight positions need the scanner laid out first.
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (mounted) setState(() {});
    });
  }

  @override
  void dispose() {
    _animation.dispose();
    super.dispose();
  }

  Rect? _rectOf(GlobalKey key) {
    final box = key.currentContext?.findRenderObject() as RenderBox?;
    final self = context.findRenderObject() as RenderBox?;
    if (box == null || self == null || !box.hasSize || !self.hasSize) {
      return null;
    }
    return box.localToGlobal(Offset.zero, ancestor: self) & box.size;
  }

  void _go(int delta) {
    final next = _index + delta;
    if (next >= _steps.length) {
      widget.onClose();
    } else if (next >= 0) {
      setState(() => _index = next);
    }
  }

  @override
  Widget build(BuildContext context) {
    final step = _steps[_index];
    final preview = _rectOf(widget.previewKey);
    final spotlight = switch (step.target) {
      _Target.preview => preview,
      _Target.start => _rectOf(widget.startKey)?.inflate(6),
      null => null,
    };

    return LayoutBuilder(
      builder: (context, constraints) {
        final size = constraints.biggest;
        return GestureDetector(
          behavior: HitTestBehavior.opaque,
          onTap: () {},
          child: Stack(
            children: [
              Positioned.fill(
                child: AnimatedBuilder(
                  animation: _animation,
                  builder: (context, _) => CustomPaint(
                    painter: _ScrimPainter(
                      spotlight: spotlight,
                      hint: step.hint,
                      progress: _animation.value,
                      preview: preview,
                      quadCorner: widget.controller.quad.topLeft,
                    ),
                  ),
                ),
              ),
              _placeCard(size, spotlight, step),
            ],
          ),
        );
      },
    );
  }

  /// Puts the card next to the spotlight, where it covers none of it.
  Widget _placeCard(Size size, Rect? spotlight, _Step step) {
    const margin = 16.0, cardHeight = 240.0;
    final maxWidth = math.min(340.0, size.width - 2 * margin);
    if (spotlight == null) {
      return Center(
        child: SizedBox(width: maxWidth, child: _card(step)),
      );
    }
    final spaceRight = size.width - spotlight.right - 2 * margin;
    final spaceLeft = spotlight.left - 2 * margin;
    final top = (spotlight.center.dy - cardHeight / 2)
        .clamp(margin, math.max(margin, size.height - cardHeight - margin))
        .toDouble();
    if (spaceRight >= 240 || spaceLeft >= 240) {
      final right = spaceRight >= spaceLeft;
      final width = math.min(maxWidth, right ? spaceRight : spaceLeft);
      return Positioned(
        top: top,
        left: right ? spotlight.right + margin : null,
        right: right ? null : size.width - spotlight.left + margin,
        width: width,
        child: _card(step),
      );
    }
    return Positioned(
      bottom: margin,
      left: (size.width - maxWidth) / 2,
      width: maxWidth,
      child: _card(step),
    );
  }

  Widget _card(_Step step) {
    final theme = Theme.of(context);
    final strings = widget.strings;
    final (title, body) = strings.tutorial[_index];
    final last = _index == _steps.length - 1;
    return Card(
      elevation: 0,
      color: theme.colorScheme.surfaceContainerHigh,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(16),
        side: BorderSide(color: theme.colorScheme.outlineVariant),
      ),
      child: Padding(
        padding: const EdgeInsets.fromLTRB(16, 12, 8, 8),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                Icon(step.icon, color: theme.colorScheme.primary),
                const SizedBox(width: 10),
                Expanded(
                  child: Text(title, style: theme.textTheme.titleMedium),
                ),
                Padding(
                  padding: const EdgeInsets.only(left: 8, right: 8),
                  child: Text(
                    '${_index + 1}/${_steps.length}',
                    style: theme.textTheme.labelMedium?.copyWith(
                      color: theme.colorScheme.onSurfaceVariant,
                    ),
                  ),
                ),
              ],
            ),
            Padding(
              padding: const EdgeInsets.only(right: 8, top: 6, bottom: 8),
              child: Text(body, style: theme.textTheme.bodyMedium),
            ),
            // Compact on purpose: the card can be as narrow as the side panel.
            Row(
              children: [
                if (!last)
                  TextButton(
                    onPressed: widget.onClose,
                    child: Text(strings.skip),
                  ),
                const Spacer(),
                if (_index > 0)
                  IconButton(
                    tooltip: strings.back,
                    onPressed: () => _go(-1),
                    icon: const Icon(Icons.arrow_back),
                  ),
                FilledButton(
                  onPressed: () => _go(1),
                  child: Text(last ? strings.gotIt : strings.next),
                ),
              ],
            ),
          ],
        ),
      ),
    );
  }
}

class _ScrimPainter extends CustomPainter {
  _ScrimPainter({
    required this.spotlight,
    required this.hint,
    required this.progress,
    required this.preview,
    required this.quadCorner,
  });

  final Rect? spotlight;
  final _Hint hint;

  /// 0 to 1, repeating.
  final double progress;
  final Rect? preview;

  /// Normalized position of the quad's top-left handle on the preview.
  final Offset quadCorner;

  @override
  void paint(Canvas canvas, Size size) {
    final scrim = Path()
      ..fillType = PathFillType.evenOdd
      ..addRect(Offset.zero & size);
    final hole = spotlight == null
        ? null
        : RRect.fromRectAndRadius(spotlight!, const Radius.circular(12));
    if (hole != null) scrim.addRRect(hole);
    canvas.drawPath(
      scrim,
      Paint()..color = Colors.black.withValues(alpha: 0.72),
    );
    if (hole != null) {
      canvas.drawRRect(
        hole,
        Paint()
          ..style = PaintingStyle.stroke
          ..strokeWidth = 2
          ..color = Colors.white.withValues(alpha: 0.9),
      );
    }

    final area = preview;
    if (area == null) return;
    final ease = Curves.easeInOut.transform(
      progress < 0.5 ? progress * 2 : (1 - progress) * 2,
    );
    switch (hint) {
      case _Hint.pinch:
        final c = area.center;
        final d = 24 + 56 * ease;
        final dir = const Offset(1, -0.6) / const Offset(1, -0.6).distance;
        _finger(canvas, c + dir * d);
        _finger(canvas, c - dir * d);
      case _Hint.dragCorner:
        final corner = Offset(
          area.left + quadCorner.dx * area.width,
          area.top + quadCorner.dy * area.height,
        );
        final target = corner - const Offset(48, 32);
        final p = Offset.lerp(corner, target, ease)!;
        canvas.drawLine(
          corner,
          p,
          Paint()
            ..strokeWidth = 2
            ..color = Colors.white.withValues(alpha: 0.5),
        );
        _finger(canvas, p);
      case _Hint.none:
        break;
    }
  }

  void _finger(Canvas canvas, Offset at) {
    canvas.drawCircle(
      at,
      22,
      Paint()..color = Colors.white.withValues(alpha: 0.25),
    );
    canvas.drawCircle(
      at,
      13,
      Paint()..color = Colors.white.withValues(alpha: 0.85),
    );
  }

  @override
  bool shouldRepaint(_ScrimPainter old) => true;
}
