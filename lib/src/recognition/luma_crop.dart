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

/// One colour channel (U = Cb or V = Cr) of a frame, at half the frame's
/// width and height: chroma pixel (x, y) is at
/// `bytes[offset + y * bytesPerRow + x * pixelStride]`.
///
/// iOS delivers Cb and Cr interleaved in one plane (pixel stride 2, Cr at
/// offset 1); Android delivers a U and a V plane, each with its own pixel
/// stride (1, or 2 when they are views of one interleaved buffer).
class ChromaPlane {
  const ChromaPlane({
    required this.bytes,
    required this.bytesPerRow,
    this.pixelStride = 1,
    this.offset = 0,
  });

  final Uint8List bytes;
  final int bytesPerRow;
  final int pixelStride;
  final int offset;

  /// Whether every pixel of a [width] x [height] plane is within [bytes].
  /// (Android's last row is often not padded to [bytesPerRow].)
  bool covers(int width, int height) =>
      width > 0 &&
      height > 0 &&
      offset >= 0 &&
      offset + (height - 1) * bytesPerRow + (width - 1) * pixelStride <
          bytes.length;
}

/// A frame's colour: U and V, [width] x [height] chroma pixels (half the
/// frame's size, rounded up).
class ChromaPlanes {
  const ChromaPlanes({
    required this.u,
    required this.v,
    required this.width,
    required this.height,
    this.videoRange = false,
  });

  /// Cb and Cr interleaved in one plane (CbCrCbCr...), as iOS's biplanar
  /// 4:2:0 frames (and NV12) have them.
  factory ChromaPlanes.interleaved({
    required Uint8List bytes,
    required int bytesPerRow,
    required int width,
    required int height,
    bool videoRange = false,
  }) => ChromaPlanes(
    u: ChromaPlane(bytes: bytes, bytesPerRow: bytesPerRow, pixelStride: 2),
    v: ChromaPlane(
      bytes: bytes,
      bytesPerRow: bytesPerRow,
      pixelStride: 2,
      offset: 1,
    ),
    width: width,
    height: height,
    videoRange: videoRange,
  );

  final ChromaPlane u;
  final ChromaPlane v;
  final int width;
  final int height;

  /// The frame (brightness too) uses video range (Y 16-235, U and V
  /// 16-240) instead of full range (0-255). iOS camera frames do.
  final bool videoRange;

  /// Whether the planes hold all [width] x [height] pixels they claim to
  /// (at least 2 x 2, for sampling).
  bool get isValid =>
      width >= 2 &&
      height >= 2 &&
      u.covers(width, height) &&
      v.covers(width, height);
}

/// The U and V of a part of a frame, de-interleaved: what [cropChroma]
/// copies for the board.
class ChromaCrop {
  const ChromaCrop({
    required this.u,
    required this.v,
    required this.width,
    required this.height,
    required this.origin,
    this.videoRange = false,
  });

  /// One byte per chroma pixel each, rows packed without padding.
  final Uint8List u;
  final Uint8List v;
  final int width;
  final int height;

  /// Top-left of the crop in chroma pixels (half frame pixels): chroma pixel
  /// (x, y) is the colour around frame pixels 2x..2x+1, 2y..2y+1, centred
  /// at frame position (2x + 0.5, 2y + 0.5).
  final Offset origin;

  /// See [ChromaPlanes.videoRange].
  final bool videoRange;
}

/// Copies the U and V of the part of the frame that contains [points]
/// (frame pixels), plus [margin] frame pixels around it: the colour for
/// what [cropLuma] copies with the same [points] and [margin].
ChromaCrop cropChroma(
  ChromaPlanes planes, {
  required List<Offset> points,
  int margin = 8,
}) {
  final cw = planes.width, ch = planes.height;
  // Frame position x is chroma position (x - 0.5) / 2; one more pixel on
  // each side for bilinear sampling.
  int lo(double x) => ((x - margin - 0.5) / 2).floor();
  int hi(double x) => ((x + margin - 0.5) / 2).floor() + 2;
  final xs = points.map((p) => p.dx), ys = points.map((p) => p.dy);
  // At least 2 x 2 pixels, inside the planes.
  final int left = lo(xs.reduce(math.min)).clamp(0, cw < 2 ? 0 : cw - 2);
  final int top = lo(ys.reduce(math.min)).clamp(0, ch < 2 ? 0 : ch - 2);
  final int right = hi(xs.reduce(math.max))
      .clamp(left + 2 < cw ? left + 2 : cw, cw);
  final int bottom = hi(ys.reduce(math.max))
      .clamp(top + 2 < ch ? top + 2 : ch, ch);
  final width = right - left, height = bottom - top;

  final u = Uint8List(width * height), v = Uint8List(width * height);
  void copy(ChromaPlane plane, Uint8List out) {
    final src = plane.bytes, stride = plane.pixelStride;
    for (var row = 0; row < height; row++) {
      final start = plane.offset + (top + row) * plane.bytesPerRow;
      final o = row * width;
      if (stride == 1) {
        out.setRange(o, o + width, src, start + left);
      } else {
        var s = start + left * stride;
        for (var x = 0; x < width; x++, s += stride) {
          out[o + x] = src[s];
        }
      }
    }
  }

  copy(planes.u, u);
  copy(planes.v, v);
  return ChromaCrop(
    u: u,
    v: v,
    width: width,
    height: height,
    origin: Offset(left.toDouble(), top.toDouble()),
    videoRange: planes.videoRange,
  );
}
