import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:camera/camera.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:scoreboard_detection/scoreboard_detection.dart';
import 'package:scoreboard_detection/src/recognition/luma_crop.dart';
import 'package:scoreboard_detection/src/scanner/board_reader_worker.dart';
import 'package:scoreboard_detection/src/vision/counter_crop.dart';
import 'package:scoreboard_detection/src/vision/gray_image.dart';
import 'package:scoreboard_detection/src/vision/warp.dart';

typedef Rgb = (int, int, int);

/// BT.601 full range, as tool/train/synth_counters.py's to_yuv().
(double, double, double) yuvOf(Rgb c) {
  final (r, g, b) = c;
  return (
    0.299 * r + 0.587 * g + 0.114 * b,
    128 - 0.168736 * r - 0.331264 * g + 0.5 * b,
    128 + 0.5 * r - 0.418688 * g - 0.081312 * b,
  );
}

// A red card with a white digit on a blue background, in a 320 x 240 frame.
const fw = 320, fh = 240;
const Rgb blue = (30, 60, 200), red = (220, 30, 40), white = (255, 255, 255);

/// Frame pixels [left, right) x [top, bottom).
typedef Box = (int, int, int, int);
const Box card = (100, 60, 220, 180), digit = (150, 80, 170, 160);

bool inBox(Box b, double x, double y, [double margin = 0]) =>
    x >= b.$1 + margin &&
    x <= b.$3 - margin &&
    y >= b.$2 + margin &&
    y <= b.$4 - margin;

Rgb colourAt(int x, int y) {
  if (inBox(digit, x + 0.5, y + 0.5)) return white;
  if (inBox(card, x + 0.5, y + 0.5)) return red;
  return blue;
}

/// The colour expected around continuous frame position (x, y), or null
/// within [margin] of an edge (where colour is blurred).
Rgb? colourNear(double x, double y, double margin) {
  if (inBox(digit, x, y, margin)) return white;
  if (inBox(digit, x, y, -margin)) return null;
  if (inBox(card, x, y, margin)) return red;
  if (inBox(card, x, y, -margin)) return null;
  return blue;
}

/// The frame as a phone delivers it: Y at full resolution, U and V at half
/// (2 x 2 averages), rounded; in video range if asked.
({Uint8List y, Uint8List u, Uint8List v}) renderPlanes({
  bool videoRange = false,
}) {
  final y = Uint8List(fw * fh);
  const cw = fw ~/ 2, ch = fh ~/ 2;
  final u = Uint8List(cw * ch), v = Uint8List(cw * ch);
  int luma(double l) => (videoRange ? 16 + l * 219 / 255 : l).round();
  int chroma(double c) =>
      (videoRange ? 128 + (c - 128) * 224 / 255 : c).round().clamp(0, 255);
  for (var row = 0; row < fh; row++) {
    for (var x = 0; x < fw; x++) {
      y[row * fw + x] = luma(yuvOf(colourAt(x, row)).$1);
    }
  }
  for (var row = 0; row < ch; row++) {
    for (var x = 0; x < cw; x++) {
      var su = 0.0, sv = 0.0;
      for (final (dx, dy) in const [(0, 0), (1, 0), (0, 1), (1, 1)]) {
        final (_, cu, cv) = yuvOf(colourAt(2 * x + dx, 2 * row + dy));
        su += cu;
        sv += cv;
      }
      u[row * cw + x] = chroma(su / 4);
      v[row * cw + x] = chroma(sv / 4);
    }
  }
  return (y: y, u: u, v: v);
}

/// A frame in one of the phones' memory layouts.
class Layout {
  Layout(this.name, this.y, this.yRow, this.chroma);

  final String name;
  final Uint8List y;
  final int yRow;
  final ChromaPlanes chroma;
}

/// iOS: rows padded; Cb and Cr interleaved in a second plane.
Layout iosLayout(
  ({Uint8List y, Uint8List u, Uint8List v}) p, {
  bool videoRange = false,
}) {
  const cw = fw ~/ 2, ch = fh ~/ 2, yRow = fw + 32, uvRow = 2 * cw + 24;
  final y = Uint8List(yRow * fh)..fillRange(0, yRow * fh, 7);
  for (var row = 0; row < fh; row++) {
    y.setRange(row * yRow, row * yRow + fw, p.y, row * fw);
  }
  final uv = Uint8List(uvRow * ch)..fillRange(0, uvRow * ch, 3);
  for (var row = 0; row < ch; row++) {
    for (var x = 0; x < cw; x++) {
      uv[row * uvRow + 2 * x] = p.u[row * cw + x];
      uv[row * uvRow + 2 * x + 1] = p.v[row * cw + x];
    }
  }
  return Layout(
    'iOS',
    y,
    yRow,
    ChromaPlanes.interleaved(
      bytes: uv,
      bytesPerRow: uvRow,
      width: cw,
      height: ch,
      videoRange: videoRange,
    ),
  );
}

/// Android YUV_420_888 with pixel stride 2: U and V are views of one
/// V-U interleaved buffer, rows padded except the last.
Layout androidLayout(({Uint8List y, Uint8List u, Uint8List v}) p) {
  const cw = fw ~/ 2, ch = fh ~/ 2, yRow = fw + 16, cRow = 2 * cw + 16;
  final y = Uint8List(yRow * fh);
  for (var row = 0; row < fh; row++) {
    y.setRange(row * yRow, row * yRow + fw, p.y, row * fw);
  }
  final vu = Uint8List(cRow * ch)..fillRange(0, cRow * ch, 5);
  for (var row = 0; row < ch; row++) {
    for (var x = 0; x < cw; x++) {
      vu[row * cRow + 2 * x] = p.v[row * cw + x];
      vu[row * cRow + 2 * x + 1] = p.u[row * cw + x];
    }
  }
  const length = cRow * (ch - 1) + 2 * (cw - 1) + 1;
  return Layout(
    'Android',
    y,
    yRow,
    ChromaPlanes(
      u: ChromaPlane(
        bytes: Uint8List.fromList(vu.sublist(1, 1 + length)),
        bytesPerRow: cRow,
        pixelStride: 2,
      ),
      v: ChromaPlane(
        bytes: Uint8List.fromList(vu.sublist(0, length)),
        bytesPerRow: cRow,
        pixelStride: 2,
      ),
      width: cw,
      height: ch,
    ),
  );
}

({LumaCrop luma, ChromaCrop chroma}) crops(
  Layout f,
  List<Offset> corners, {
  int width = fw,
  int height = fh,
}) {
  expect(f.chroma.isValid, isTrue);
  return (
    luma: cropLuma(
      plane: f.y,
      bytesPerRow: f.yRow,
      frameWidth: width,
      frameHeight: height,
      points: corners,
    ),
    chroma: cropChroma(f.chroma, points: corners),
  );
}

/// Where the centre of straight board pixel (ox, oy) is in the frame, as
/// warpBoard maps it (unit square to the quad, Heckbert).
Offset framePosition(List<Offset> q, int outW, int outH, int ox, int oy) {
  final (x0, y0, x1, y1) = (q[0].dx, q[0].dy, q[1].dx, q[1].dy);
  final (x2, y2, x3, y3) = (q[2].dx, q[2].dy, q[3].dx, q[3].dy);
  final sx = x0 - x1 + x2 - x3, sy = y0 - y1 + y2 - y3;
  final dx1 = x1 - x2, dx2 = x3 - x2, dy1 = y1 - y2, dy2 = y3 - y2;
  final den = dx1 * dy2 - dx2 * dy1;
  final g = (sx * dy2 - dx2 * sy) / den, h = (dx1 * sy - sx * dy1) / den;
  final u = (ox + 0.5) / outW, v = (oy + 0.5) / outH;
  final w = g * u + h * v + 1;
  return Offset(
    ((x1 - x0 + g * x1) * u + (x3 - x0 + h * x3) * v + x0) / w,
    ((y1 - y0 + g * y1) * u + (y3 - y0 + h * y3) * v + y0) / w,
  );
}

const tilted = [
  Offset(60.4, 40.2),
  Offset(262.7, 52.9),
  Offset(255.1, 197.6),
  Offset(66.3, 205.3),
];

void main() {
  group('cropChroma', () {
    // An 8 x 6 frame: 4 x 3 chroma, U = 10 row + column, V = 100 + that.
    int u(int x, int y) => 10 * y + x;
    int v(int x, int y) => 100 + 10 * y + x;

    test('de-interleaves iOS CbCr', () {
      final uv = Uint8List(3 * 10); // 4 pairs + 2 bytes padding per row
      for (var y = 0; y < 3; y++) {
        for (var x = 0; x < 4; x++) {
          uv[y * 10 + 2 * x] = u(x, y);
          uv[y * 10 + 2 * x + 1] = v(x, y);
        }
      }
      final planes = ChromaPlanes.interleaved(
        bytes: uv,
        bytesPerRow: 10,
        width: 4,
        height: 3,
      );
      expect(planes.isValid, isTrue);
      final all = cropChroma(
        planes,
        points: const [Offset(0, 0), Offset(8, 0), Offset(8, 6), Offset(0, 6)],
        margin: 0,
      );
      expect((all.width, all.height, all.origin), (4, 3, Offset.zero));
      expect(all.u, [
        for (var y = 0; y < 3; y++)
          for (var x = 0; x < 4; x++) u(x, y),
      ]);
      expect(all.v, [
        for (var y = 0; y < 3; y++)
          for (var x = 0; x < 4; x++) v(x, y),
      ]);

      // Frame x 4..6 needs chroma x 1..2.75 (+1 for sampling): 1..3.
      final part = cropChroma(
        planes,
        points: const [Offset(4, 2), Offset(6, 2), Offset(6, 4), Offset(4, 4)],
        margin: 0,
      );
      expect(
        (part.width, part.height, part.origin),
        (3, 3, const Offset(1, 0)),
      );
      expect(part.u, [
        for (var y = 0; y < 3; y++)
          for (var x = 1; x < 4; x++) u(x, y),
      ]);
      expect(part.v, [
        for (var y = 0; y < 3; y++)
          for (var x = 1; x < 4; x++) v(x, y),
      ]);
    });

    test('reads separate planes with any pixel stride', () {
      for (final stride in [1, 2]) {
        Uint8List plane(int Function(int, int) f) {
          // Rows 9 bytes apart; the last row not padded.
          final b = Uint8List(9 * 2 + (4 - 1) * stride + 1);
          for (var y = 0; y < 3; y++) {
            for (var x = 0; x < 4; x++) {
              b[y * 9 + x * stride] = f(x, y);
            }
          }
          return b;
        }

        final planes = ChromaPlanes(
          u: ChromaPlane(bytes: plane(u), bytesPerRow: 9, pixelStride: stride),
          v: ChromaPlane(bytes: plane(v), bytesPerRow: 9, pixelStride: stride),
          width: 4,
          height: 3,
        );
        expect(planes.isValid, isTrue);
        final c = cropChroma(
          planes,
          points: const [
            Offset(0, 0),
            Offset(8, 0),
            Offset(8, 6),
            Offset(0, 6),
          ],
        );
        expect(c.u, [
          for (var y = 0; y < 3; y++)
            for (var x = 0; x < 4; x++) u(x, y),
        ]);
        expect(c.v, [
          for (var y = 0; y < 3; y++)
            for (var x = 0; x < 4; x++) v(x, y),
        ]);
      }
    });

    test('notices planes too short for their size', () {
      final short = ChromaPlanes.interleaved(
        bytes: Uint8List(2 * 10 + 7), // last row one byte short
        bytesPerRow: 10,
        width: 4,
        height: 3,
      );
      expect(short.isValid, isFalse);
    });
  });

  group('warpBoardYuv', () {
    final full = renderPlanes();
    for (final layout in [iosLayout(full), androidLayout(full)]) {
      for (final camera in [
        null,
        CameraIntrinsics.fromFieldOfView(
          width: fw,
          height: fh,
          horizontalFovDegrees: 63,
        ),
      ]) {
        final label = '${layout.name}${camera == null ? '' : ', with camera'}';

        test('brightness is exactly warpBoard\'s ($label)', () {
          final c = crops(layout, tilted);
          final board = warpBoardYuv(c.luma, c.chroma, tilted, camera: camera);
          final gray = warpBoard(c.luma, tilted, camera: camera);
          expect(board.y.width, gray.width);
          expect(board.y.height, 200);
          expect(board.u.width, gray.width);
          expect(board.v.height, 200);
          expect(board.y.pixels, gray.pixels);
          expect(board.videoRange, isFalse);
        });

        test('colours are the BT.601 values of the scene ($label)', () {
          final c = crops(layout, tilted);
          final board = warpBoardYuv(c.luma, c.chroma, tilted, camera: camera);
          final w = board.width, h = board.height;
          final checked = <Rgb, int>{};
          for (var oy = 0; oy < h; oy++) {
            for (var ox = 0; ox < w; ox++) {
              final p = framePosition(tilted, w, h, ox, oy);
              // Chroma is 2 x 2 frame pixels, then sampled bilinearly.
              final colour = colourNear(p.dx, p.dy, 4);
              if (colour == null) continue;
              final (ey, eu, ev) = yuvOf(colour);
              final i = oy * w + ox;
              expect(board.y.pixels[i], closeTo(ey, 1), reason: '($ox, $oy) Y');
              expect(board.u.pixels[i], closeTo(eu, 1), reason: '($ox, $oy) U');
              expect(board.v.pixels[i], closeTo(ev, 1), reason: '($ox, $oy) V');
              checked[colour] = (checked[colour] ?? 0) + 1;
            }
          }
          for (final colour in [blue, red, white]) {
            expect(checked[colour], greaterThan(1000), reason: '$colour');
          }
        });
      }
    }

    test('matches the training code (tool/train/make_yuv_fixture.py)', () {
      final raw = gzip.decode(
        File('test/fixtures/yuv_reference.bin.gz').readAsBytesSync(),
      );
      final eol = raw.indexOf(10);
      final header =
          jsonDecode(utf8.decode(raw.sublist(0, eol))) as Map<String, dynamic>;
      var at = eol + 1;
      Uint8List take(int n) => Uint8List.fromList(raw.sublist(at, at += n));
      final w = header['width'] as int, h = header['height'] as int;
      final cw = w ~/ 2, ch = h ~/ 2;
      final y = take(w * h), u = take(cw * ch), v = take(cw * ch);
      final outW = header['outWidth'] as int, outH = header['outHeight'] as int;
      final sub = header['sub'] as int;
      final sw = (outW + sub - 1) ~/ sub, sh = (outH + sub - 1) ~/ sub;
      final expected = [take(sw * sh), take(sw * sh), take(sw * sh)];
      expect(at, raw.length);
      final corners = [
        for (final p in header['corners'] as List)
          Offset((p[0] as num).toDouble(), (p[1] as num).toDouble()),
      ];

      final uv = Uint8List(2 * cw * ch);
      for (var i = 0; i < cw * ch; i++) {
        uv[2 * i] = u[i];
        uv[2 * i + 1] = v[i];
      }
      final luma = cropLuma(
        plane: y,
        bytesPerRow: w,
        frameWidth: w,
        frameHeight: h,
        points: corners,
      );
      final chroma = cropChroma(
        ChromaPlanes.interleaved(
          bytes: uv,
          bytesPerRow: 2 * cw,
          width: cw,
          height: ch,
        ),
        points: corners,
      );
      final board = warpBoardYuv(luma, chroma, corners, outHeight: outH);
      expect((board.width, board.height), (outW, outH));
      final planes = [board.y, board.u, board.v];
      for (var k = 0; k < 3; k++) {
        var worst = 0, total = 0;
        for (var j = 0; j < sh; j++) {
          for (var i = 0; i < sw; i++) {
            final d = (planes[k].at(i * sub, j * sub) - expected[k][j * sw + i])
                .abs();
            if (d > worst) worst = d;
            total += d;
          }
        }
        final mean = total / (sw * sh);
        // OpenCV interpolates with 1/32 pixel weights; a misplaced sample
        // (e.g. a quarter chroma pixel) would be several levels off.
        expect(worst, lessThanOrEqualTo(2), reason: 'plane $k worst');
        expect(mean, lessThan(0.25), reason: 'plane $k mean $mean');
      }
    });
  });

  group('counterCropYuv', () {
    // The board is the frame's (40, 30)-(280, 210): 267 x 200 straight, so
    // board x = (frame x - 40) * 267 / 240, y = (frame y - 30) / 0.9.
    const square = [
      Offset(40, 30),
      Offset(280, 30),
      Offset(280, 210),
      Offset(40, 210),
    ];
    const n = counterCropHeight * counterCropWidth;

    void expectColour(Uint8List crop, int u, int v, Rgb colour, double tol) {
      final (ey, eu, ev) = yuvOf(colour);
      final i = v * counterCropWidth + u;
      expect(crop[i], closeTo(ey, tol), reason: 'Y at ($u, $v)');
      expect(crop[n + i], closeTo(eu, tol), reason: 'U at ($u, $v)');
      expect(crop[2 * n + i], closeTo(ev, tol), reason: 'V at ($u, $v)');
    }

    test('crops Y, U and V around a counter', () {
      final c = crops(androidLayout(renderPlanes()), square);
      final board = warpBoardYuv(c.luma, c.chroma, square);
      expect(board.width, 267);
      // Centred on the card, digits 60 board pixels tall: 90 x 180 around.
      final crop = counterCropYuv(board, 133.5, 100, 60);
      expect(crop.length, 3 * 40 * 80);
      // Planes in order: Y is the grey crop.
      expect(crop.sublist(0, n), counterCrop(board.y, 133.5, 100, 60));
      expect(crop.sublist(n, 2 * n), counterCrop(board.u, 133.5, 100, 60));
      expect(crop.sublist(2 * n), counterCrop(board.v, 133.5, 100, 60));
      expectColour(crop, 40, 20, white, 1); // the digit
      expectColour(crop, 20, 20, red, 1); // the card
      expectColour(crop, 60, 20, red, 1);
      expectColour(crop, 2, 20, blue, 1); // around the card
      expectColour(crop, 77, 20, blue, 1);
    });

    test('converts video range to full range', () {
      final layout = iosLayout(
        renderPlanes(videoRange: true),
        videoRange: true,
      );
      final c = crops(layout, square);
      final board = warpBoardYuv(c.luma, c.chroma, square);
      expect(board.videoRange, isTrue);
      // The brightness the digits are read from is untouched.
      expect(board.y.pixels, warpBoard(c.luma, square).pixels);
      final crop = counterCropYuv(board, 133.5, 100, 60);
      expectColour(crop, 40, 20, white, 2);
      expectColour(crop, 20, 20, red, 2);
      expectColour(crop, 2, 20, blue, 2);
    });
  });

  group('scanner', () {
    test('finds the colour planes of camera frames', () {
      Map<String, Object?> plane(int length, int row, {int? stride, int? w}) =>
          {
            'bytes': Uint8List(length),
            'bytesPerRow': row,
            'bytesPerPixel': stride,
            'width': w,
            'height': w == null ? null : 3,
          };
      // ignore: deprecated_member_use
      CameraImage image(Object format, List<Object?> planes) =>
          // ignore: deprecated_member_use
          CameraImage.fromPlatformData({
            'format': format,
            'width': 8,
            'height': 6,
            'planes': planes,
          });

      // Android YUV_420_888 (35): U and V planes with a pixel stride.
      final android = ScoreboardScannerController.chromaOf(
        image(35, [
          plane(48, 8, stride: 1),
          plane(2 * 8 + 7, 8, stride: 2),
          plane(2 * 8 + 7, 8, stride: 2),
        ]),
      )!;
      expect((android.width, android.height), (4, 3));
      expect((android.u.pixelStride, android.v.pixelStride), (2, 2));
      expect((android.u.offset, android.v.offset), (0, 0));
      expect(android.videoRange, isFalse);
      expect(android.isValid, isTrue);

      // iOS '420v' (the camera plugin's) and '420f': CbCr interleaved.
      for (final (raw, video) in [(875704438, true), (875704422, false)]) {
        final ios = ScoreboardScannerController.chromaOf(
          image(raw, [plane(48, 8, w: 8), plane(3 * 8, 8, w: 4)]),
        )!;
        expect((ios.width, ios.height), (4, 3));
        expect((ios.u.pixelStride, ios.u.offset), (2, 0));
        expect((ios.v.pixelStride, ios.v.offset), (2, 1));
        expect(ios.videoRange, video);
        expect(ios.isValid, isTrue);
      }

      // BGRA: no colour planes we know.
      expect(
        ScoreboardScannerController.chromaOf(
          image(1111970369, [plane(8 * 6 * 4, 32)]),
        ),
        isNull,
      );
    });

    test('the worker reads the same with or without colour', () async {
      final gray = GrayImage.fromPgm(
        File('test/fixtures/joola_photo_0000.pgm').readAsBytesSync(),
      );
      final w = gray.width, h = gray.height;
      final corners = [
        Offset.zero,
        Offset(w.toDouble(), 0),
        Offset(w.toDouble(), h.toDouble()),
        Offset(0, h.toDouble()),
      ];
      final luma = cropLuma(
        plane: gray.pixels,
        bytesPerRow: w,
        frameWidth: w,
        frameHeight: h,
        points: corners,
      );
      final cw = (w + 1) ~/ 2, ch = (h + 1) ~/ 2;
      final chroma = cropChroma(
        ChromaPlanes.interleaved(
          bytes: Uint8List(2 * cw * ch)..fillRange(0, 2 * cw * ch, 128),
          bytesPerRow: 2 * cw,
          width: cw,
          height: ch,
        ),
        points: corners,
      );
      final camera = CameraIntrinsics.fromFieldOfView(
        width: w,
        height: h,
        horizontalFovDegrees: 63,
      );
      final worker = await BoardReaderWorker.start();
      try {
        final plain = await worker.read(
          BoardReadRequest(crop: luma, corners: corners, camera: camera),
        );
        final coloured = await worker.read(
          BoardReadRequest(
            crop: luma,
            chroma: chroma,
            corners: corners,
            camera: camera,
          ),
        );
        expect(plain.colour, isNull);
        final colour = coloured.colour!;
        expect(coloured.board.pixels, plain.board.pixels);
        expect(colour.y.pixels, plain.board.pixels);
        expect(colour.u.pixels.every((p) => p == 128), isTrue);
        String numbers(BoardReadResult r) =>
            jsonEncode([for (final o in r.digits.numbers) o.toJson()]);
        expect(plain.digits.numbers, isNotEmpty);
        expect(numbers(coloured), numbers(plain));
      } finally {
        worker.dispose();
      }
    });
  });
}
