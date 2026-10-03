import 'dart:math' as math;
import 'dart:ui' show Offset;

import '../recognition/luma_crop.dart';
import 'gray_image.dart';

/// Camera geometry needed to undo perspective correctly.
class CameraIntrinsics {
  const CameraIntrinsics({required this.focalLength, required this.center});

  /// From the field of view across the long side of a [width] x [height]
  /// frame, at digital [zoom] (zooming in narrows the view).
  factory CameraIntrinsics.fromFieldOfView({
    required int width,
    required int height,
    required double horizontalFovDegrees,
    double zoom = 1,
  }) => CameraIntrinsics(
    focalLength:
        zoom *
        (math.max(width, height) / 2) /
        math.tan(horizontalFovDegrees * math.pi / 360),
    center: Offset(width / 2, height / 2),
  );

  /// In pixels.
  final double focalLength;

  /// Principal point, in frame pixels.
  final Offset center;
}

/// The board's real width / height, from the quad it makes in the frame.
///
/// Seen at an angle, the near edge of the board looks longer than the far
/// one, so the edge lengths on screen understate the width. With the
/// camera's focal length, the true proportions of a rectangle can be
/// recovered from a single view (Zhang & He, "Whiteboard scanning and image
/// enhancement", 2007). Without [camera], the on-screen proportions are used.
double boardAspectRatio(List<Offset> corners, {CameraIntrinsics? camera}) {
  final top = (corners[1] - corners[0]).distance;
  final bottom = (corners[2] - corners[3]).distance;
  final left = (corners[3] - corners[0]).distance;
  final right = (corners[2] - corners[1]).distance;
  final onScreen = ((top + bottom) / 2) / math.max(1, (left + right) / 2);
  if (camera == null) return onScreen;

  // Homogeneous image points relative to the principal point; m1..m4 are
  // the rectangle's (0,0), (w,0), (0,h), (w,h) corners.
  List<double> m(Offset p) => [
    p.dx - camera.center.dx,
    p.dy - camera.center.dy,
    1,
  ];
  final m1 = m(corners[0]),
      m2 = m(corners[1]),
      m3 = m(corners[3]),
      m4 = m(corners[2]);
  List<double> cross(List<double> a, List<double> b) => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
  double dot(List<double> a, List<double> b) =>
      a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  final k2 = dot(cross(m1, m4), m3) / dot(cross(m2, m4), m3);
  final k3 = dot(cross(m1, m4), m2) / dot(cross(m3, m4), m2);
  final n2 = [for (var i = 0; i < 3; i++) k2 * m2[i] - m1[i]];
  final n3 = [for (var i = 0; i < 3; i++) k3 * m3[i] - m1[i]];
  final f2 = camera.focalLength * camera.focalLength;
  final w2 = n2[0] * n2[0] + n2[1] * n2[1] + n2[2] * n2[2] * f2;
  final h2 = n3[0] * n3[0] + n3[1] * n3[1] + n3[2] * n3[2] * f2;
  final ratio = math.sqrt(w2 / h2);
  // A badly placed outline can give nonsense; stay near what is on screen.
  if (!ratio.isFinite || ratio < onScreen * 0.8 || ratio > onScreen * 5) {
    return onScreen;
  }
  return ratio;
}

/// Straightens the board: maps the quad [corners] (top-left, top-right,
/// bottom-right, bottom-left, in frame pixels) of [crop] onto a rectangle
/// [outHeight] pixels tall, with the board's real proportions when
/// [camera] is known.
GrayImage warpBoard(
  LumaCrop crop,
  List<Offset> corners, {
  int outHeight = 200,
  CameraIntrinsics? camera,
}) {
  final c = [for (final p in corners) p - crop.origin];
  final aspect = boardAspectRatio(corners, camera: camera);
  final outWidth = (outHeight * aspect).round().clamp(
    outHeight ~/ 2,
    outHeight * 4,
  );
  final out = GrayImage(outWidth, outHeight);

  // Projective map from the unit square to the quad (Heckbert).
  final (x0, y0, x1, y1) = (c[0].dx, c[0].dy, c[1].dx, c[1].dy);
  final (x2, y2, x3, y3) = (c[2].dx, c[2].dy, c[3].dx, c[3].dy);
  final sx = x0 - x1 + x2 - x3, sy = y0 - y1 + y2 - y3;
  double a, b, d, e, g = 0, h = 0;
  if (sx.abs() < 1e-9 && sy.abs() < 1e-9) {
    (a, b, d, e) = (x1 - x0, x3 - x0, y1 - y0, y3 - y0);
  } else {
    final dx1 = x1 - x2, dx2 = x3 - x2, dy1 = y1 - y2, dy2 = y3 - y2;
    final den = dx1 * dy2 - dx2 * dy1;
    g = (sx * dy2 - dx2 * sy) / den;
    h = (dx1 * sy - sx * dy1) / den;
    a = x1 - x0 + g * x1;
    b = x3 - x0 + h * x3;
    d = y1 - y0 + g * y1;
    e = y3 - y0 + h * y3;
  }

  final src = crop.bytes;
  final sw = crop.width, sh = crop.height;
  final px = out.pixels;
  var i = 0;
  for (var oy = 0; oy < outHeight; oy++) {
    final v = (oy + 0.5) / outHeight;
    for (var ox = 0; ox < outWidth; ox++) {
      final u = (ox + 0.5) / outWidth;
      final w = g * u + h * v + 1;
      final fx = (a * u + b * v + x0) / w - 0.5;
      final fy = (d * u + e * v + y0) / w - 0.5;
      // Bilinear sample, clamped to the crop.
      final ix = fx.floor().clamp(0, sw - 2), iy = fy.floor().clamp(0, sh - 2);
      final tx = (fx - ix).clamp(0.0, 1.0), ty = (fy - iy).clamp(0.0, 1.0);
      final p = iy * sw + ix;
      final top = src[p] + (src[p + 1] - src[p]) * tx;
      final bot = src[p + sw] + (src[p + sw + 1] - src[p + sw]) * tx;
      px[i++] = (top + (bot - top) * ty).round();
    }
  }
  return out;
}
