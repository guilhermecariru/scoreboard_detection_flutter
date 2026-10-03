import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:scoreboard_detection/scoreboard_detection.dart';
import 'package:scoreboard_detection/src/recognition/luma_crop.dart';
import 'package:scoreboard_detection/src/vision/digit_reader.dart';
import 'package:scoreboard_detection/src/vision/gray_image.dart';
import 'package:scoreboard_detection/src/vision/warp.dart';

/// 3x3 homography, row-major.
typedef H = List<double>;

Offset apply(H m, Offset p) {
  final w = m[6] * p.dx + m[7] * p.dy + m[8];
  return Offset(
    (m[0] * p.dx + m[1] * p.dy + m[2]) / w,
    (m[3] * p.dx + m[4] * p.dy + m[5]) / w,
  );
}

/// Homography mapping the unit square onto [q] (TL, TR, BR, BL).
H squareToQuad(List<Offset> q) {
  final (x0, y0, x1, y1, x2, y2, x3, y3) = (
    q[0].dx,
    q[0].dy,
    q[1].dx,
    q[1].dy,
    q[2].dx,
    q[2].dy,
    q[3].dx,
    q[3].dy,
  );
  final sx = x0 - x1 + x2 - x3, sy = y0 - y1 + y2 - y3;
  final dx1 = x1 - x2, dx2 = x3 - x2, dy1 = y1 - y2, dy2 = y3 - y2;
  final den = dx1 * dy2 - dx2 * dy1;
  final g = (sx * dy2 - dx2 * sy) / den, h = (dx1 * sy - sx * dy1) / den;
  return [
    x1 - x0 + g * x1, x3 - x0 + h * x3, x0, //
    y1 - y0 + g * y1, y3 - y0 + h * y3, y0,
    g, h, 1,
  ];
}

H invert(H m) {
  final (a, b, c, d, e, f, g, h, i) = (
    m[0],
    m[1],
    m[2],
    m[3],
    m[4],
    m[5],
    m[6],
    m[7],
    m[8],
  );
  final det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
  return [
    (e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det, //
    (f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det,
    (d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det,
  ];
}

/// Where the board's corners land in a 1280x720 camera frame when the
/// board is turned [yawDeg] around its vertical axis.
List<Offset> projectedCorners(double aspect, double yawDeg) {
  final t = yawDeg * math.pi / 180;
  const boardWidth = 1.0;
  final boardHeight = boardWidth / aspect;
  const distance = 2.2, focal = trueFocal;
  Offset project(double x, double y) {
    final xr = x * math.cos(t), z = x * math.sin(t);
    return Offset(
      640 + focal * xr / (distance + z),
      360 + focal * y / (distance + z),
    );
  }

  final w = boardWidth / 2, h = boardHeight / 2;
  return [project(-w, -h), project(w, -h), project(w, h), project(-w, h)];
}

/// Renders [board] into a camera frame at [corners], with a mid-gray
/// background and a little noise.
LumaCrop renderFrame(GrayImage board, List<Offset> corners, math.Random rnd) {
  const fw = 1280, fh = 720;
  final toBoard = invert(squareToQuad(corners));
  final px = Uint8List(fw * fh);
  for (var y = 0; y < fh; y++) {
    for (var x = 0; x < fw; x++) {
      final uv = apply(toBoard, Offset(x + 0.5, y + 0.5));
      double v;
      if (uv.dx < 0 || uv.dy < 0 || uv.dx >= 1 || uv.dy >= 1) {
        v = 130;
      } else {
        // Bilinear sample of the board image.
        final bx = uv.dx * board.width - 0.5, by = uv.dy * board.height - 0.5;
        final ix = bx.floor().clamp(0, board.width - 2),
            iy = by.floor().clamp(0, board.height - 2);
        final tx = (bx - ix).clamp(0.0, 1.0), ty = (by - iy).clamp(0.0, 1.0);
        final p00 = board.at(ix, iy), p10 = board.at(ix + 1, iy);
        final p01 = board.at(ix, iy + 1), p11 = board.at(ix + 1, iy + 1);
        v = (p00 + (p10 - p00) * tx) * (1 - ty) + (p01 + (p11 - p01) * tx) * ty;
      }
      px[y * fw + x] = (v + rnd.nextDouble() * 10 - 5).round().clamp(0, 255);
    }
  }
  return LumaCrop(bytes: px, width: fw, height: fh, origin: Offset.zero);
}

/// The simulated camera: 1150 px focal length. The app only assumes a
/// field of view, so test with a 15 % error.
const trueFocal = 1150.0;
final assumedCamera = CameraIntrinsics(
  focalLength: trueFocal * 0.85,
  center: const Offset(640, 360),
);

BoardScore? readAt(
  GrayImage board,
  List<Offset> quad,
  LumaCrop frame,
  DigitReader reader,
) {
  final crop = cropLuma(
    plane: frame.bytes,
    bytesPerRow: frame.width,
    frameWidth: frame.width,
    frameHeight: frame.height,
    points: quad,
  );
  final straight = warpBoard(crop, quad, camera: assumedCamera);
  for (final brightInk in [true, false]) {
    final r = reader.read(straight, brightInk: brightInk);
    final glyphs = [for (final g in r.glyphs) g.observation];
    final layout = BoardLayout.detect(
      glyphs,
      r.aspectRatio,
      brightInk: brightInk,
    );
    if (layout == null || !layout.hasSets) continue;
    // Then scan like the app: lenient where the counters are.
    final scan = reader.read(
      straight,
      brightInk: brightInk,
      near: layout.isAtCounter,
    );
    return layout.read([for (final g in scan.glyphs) g.observation]).score;
  }
  return null;
}

void main() {
  // Frame after frame, the same board must read the same: a "1" that comes
  // and goes turns "14" into "4" and back.
  for (final yaw in [45.0, 60.0]) {
    test('reading is steady over many frames at $yaw°', () {
      final board = GrayImage.fromPgm(
        File('test/fixtures/joola_app_thumb_5102.pgm').readAsBytesSync(),
      );
      const expected = BoardScore(
        leftPoints: 5,
        rightPoints: 2,
        leftSets: 1,
        rightSets: 0,
      );
      final corners = projectedCorners(board.width / board.height, yaw);
      final quad = [
        for (final (i, c) in corners.indexed)
          c + Offset(i.isEven ? -9 : 7, i < 2 ? -8 : 6),
      ];
      final reader = DigitReader();
      final readings = [
        for (var seed = 0; seed < 8; seed++)
          readAt(
            board,
            quad,
            renderFrame(board, corners, math.Random(seed)),
            reader,
          ),
      ];
      expect(readings, everyElement(expected));
    });
  }

  const cases = {
    'joola_app_thumb_5102.pgm': BoardScore(
      leftPoints: 5,
      rightPoints: 2,
      leftSets: 1,
      rightSets: 0,
    ),
    'joola_app_thumb_0000.pgm': BoardScore(
      leftPoints: 0,
      rightPoints: 0,
      leftSets: 0,
      rightSets: 0,
    ),
  };
  for (final MapEntry(key: name, value: expected) in cases.entries) {
    final board = GrayImage.fromPgm(
      File('test/fixtures/$name').readAsBytesSync(),
    );
    for (final yaw in [0.0, 30.0, 45.0, 60.0, 70.0]) {
      // A plain rectangle drawn around the board instead of on its corners:
      // nothing gets straightened, the board stays tilted inside it. Beyond
      // 45 degrees the corners have to be placed on the board.
      if (yaw > 0 && yaw <= 45) {
        test('$name at $yaw°, plain rectangle around the board', () {
          final rnd = math.Random(7);
          final corners = projectedCorners(board.width / board.height, yaw);
          final frame = renderFrame(board, corners, rnd);
          final xs = corners.map((c) => c.dx), ys = corners.map((c) => c.dy);
          final l = xs.reduce(math.min) - 20, r = xs.reduce(math.max) + 20;
          final t = ys.reduce(math.min) - 20, b = ys.reduce(math.max) + 20;
          final quad = [Offset(l, t), Offset(r, t), Offset(r, b), Offset(l, b)];
          expect(readAt(board, quad, frame, DigitReader()), expected);
        });
      }
      // At 70 degrees a loosely placed outline is too far off to undo.
      for (final loose in [false, if (yaw <= 60) true]) {
        test('$name at $yaw°${loose ? ', outline placed loosely' : ''}', () {
          final rnd = math.Random(7);
          final corners = projectedCorners(board.width / board.height, yaw);
          final frame = renderFrame(board, corners, rnd);
          // A person drags the corners to within a few pixels, not exactly.
          final quad = loose
              ? [
                  for (final (i, c) in corners.indexed)
                    c + Offset(i.isEven ? -9 : 7, i < 2 ? -8 : 6),
                ]
              : corners;
          final score = readAt(board, quad, frame, DigitReader());
          expect(score, expected);
        });
      }
    }
  }
}
