import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui';

/// A rectangular piece of a camera frame's brightness (Y) plane.
class LumaCrop {
  const LumaCrop({
    required this.bytes,
    required this.width,
    required this.height,
    required this.origin,
  });

  /// One byte per pixel, rows packed without padding.
  final Uint8List bytes;
  final int width;
  final int height;

  /// Top-left of the crop in frame pixels.
  final Offset origin;
}

/// Copies the part of a Y plane that contains [points], plus [margin]
/// pixels around it. Only the brightness is needed to read the cards, and it
/// is the first plane of the YUV frames both platforms deliver.
LumaCrop cropLuma({
  required Uint8List plane,
  required int bytesPerRow,
  required int frameWidth,
  required int frameHeight,
  required List<Offset> points,
  int margin = 8,
}) {
  final xs = points.map((p) => p.dx), ys = points.map((p) => p.dy);
  final left = math.max(0, xs.reduce(math.min).floor() - margin);
  final top = math.max(0, ys.reduce(math.min).floor() - margin);
  final right = math.min(frameWidth, xs.reduce(math.max).ceil() + margin);
  final bottom = math.min(frameHeight, ys.reduce(math.max).ceil() + margin);
  final width = math.max(1, right - left), height = math.max(1, bottom - top);

  final bytes = Uint8List(width * height);
  for (var row = 0; row < height; row++) {
    final src = (top + row) * bytesPerRow + left;
    bytes.setRange(row * width, (row + 1) * width, plane, src);
  }
  return LumaCrop(
    bytes: bytes,
    width: width,
    height: height,
    origin: Offset(left.toDouble(), top.toDouble()),
  );
}
