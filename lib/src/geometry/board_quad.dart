import 'dart:ui';

/// The four corners of the scoreboard, as the user placed them on the camera
/// preview.
///
/// Coordinates are normalized to the preview: (0, 0) is its top-left corner
/// and (1, 1) its bottom-right, in the orientation the user sees.
class BoardQuad {
  const BoardQuad({
    required this.topLeft,
    required this.topRight,
    required this.bottomRight,
    required this.bottomLeft,
  });

  /// A centered rectangle, a starting point for the user to adjust.
  static const initial = BoardQuad(
    topLeft: Offset(0.2, 0.25),
    topRight: Offset(0.8, 0.25),
    bottomRight: Offset(0.8, 0.75),
    bottomLeft: Offset(0.2, 0.75),
  );

  final Offset topLeft;
  final Offset topRight;
  final Offset bottomRight;
  final Offset bottomLeft;

  /// Corners in clockwise order starting at the top-left.
  List<Offset> get corners => [topLeft, topRight, bottomRight, bottomLeft];

  Offset get center => (topLeft + topRight + bottomRight + bottomLeft) / 4;

  BoardQuad withCorner(int index, Offset point) {
    final p = Offset(point.dx.clamp(0.0, 1.0), point.dy.clamp(0.0, 1.0));
    final c = corners..[index] = p;
    return BoardQuad(
      topLeft: c[0],
      topRight: c[1],
      bottomRight: c[2],
      bottomLeft: c[3],
    );
  }

  /// Maps a point on the straightened board ((0, 0) top-left, (1, 1)
  /// bottom-right) to preview coordinates, following the perspective of the
  /// quad.
  Offset fromBoard(Offset uv) {
    final (x0, y0) = (topLeft.dx, topLeft.dy);
    final (x1, y1) = (topRight.dx, topRight.dy);
    final (x2, y2) = (bottomRight.dx, bottomRight.dy);
    final (x3, y3) = (bottomLeft.dx, bottomLeft.dy);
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
    final w = g * uv.dx + h * uv.dy + 1;
    return Offset(
      (a * uv.dx + b * uv.dy + x0) / w,
      (d * uv.dx + e * uv.dy + y0) / w,
    );
  }

  /// Corners in pixels of a camera frame of [width] x [height].
  ///
  /// [quarterTurns] is how many times the frame must be turned clockwise to
  /// look like the preview (0 on iOS, where frames already follow the device
  /// orientation).
  List<Offset> toFramePixels(int width, int height, int quarterTurns) => [
    for (final p in corners)
      _displayToFrame(
        p,
        quarterTurns,
      ).scale(width.toDouble(), height.toDouble()),
  ];

  static Offset _displayToFrame(Offset p, int quarterTurns) =>
      switch (quarterTurns % 4) {
        1 => Offset(p.dy, 1 - p.dx),
        2 => Offset(1 - p.dx, 1 - p.dy),
        3 => Offset(1 - p.dy, p.dx),
        _ => p,
      };

  List<double> toJson() => [
    for (final p in corners) ...[p.dx, p.dy],
  ];

  static BoardQuad fromJson(List<dynamic> json) {
    final v = json.cast<num>().map((n) => n.toDouble()).toList();
    return BoardQuad(
      topLeft: Offset(v[0], v[1]),
      topRight: Offset(v[2], v[3]),
      bottomRight: Offset(v[4], v[5]),
      bottomLeft: Offset(v[6], v[7]),
    );
  }
}
