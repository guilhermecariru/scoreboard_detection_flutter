import 'dart:typed_data';
import 'dart:ui';

import 'package:flutter_test/flutter_test.dart';
import 'package:scoreboard_detection/scoreboard_detection.dart';
import 'package:scoreboard_detection/src/recognition/card_number.dart';
import 'package:scoreboard_detection/src/recognition/glyph_grouping.dart';
import 'package:scoreboard_detection/src/recognition/luma_crop.dart';

TextObservation obs(
  String text,
  double cx,
  double cy,
  double h, {
  double confidence = 0.9,
  double? w,
}) => TextObservation(
  text: text,
  confidence: confidence,
  box: Rect.fromCenter(center: Offset(cx, cy), width: w ?? h * 0.3, height: h),
);

void main() {
  group('parseCardNumber', () {
    test('digits and lookalikes', () {
      expect(parseCardNumber('7'), 7);
      expect(parseCardNumber('11'), 11);
      expect(parseCardNumber('1 1'), 11);
      expect(parseCardNumber('O'), 0);
      expect(parseCardNumber('l0'), 10);
      expect(parseCardNumber('S'), 5);
    });

    test('rejects words and long numbers', () {
      expect(parseCardNumber(''), isNull);
      expect(parseCardNumber('123'), isNull);
      expect(parseCardNumber('GO'), isNull);
      expect(parseCardNumber('A'), isNull);
      expect(parseCardNumber('SCORE'), isNull);
    });
  });

  group('BoardLayout', () {
    // A 2:1 board: big points left and right, small sets in the middle.
    final calibration = [
      obs('BUTTERFLY', 0.5, 0.08, 0.06),
      obs('0', 0.22, 0.5, 0.6),
      obs('0', 0.78, 0.5, 0.6),
      obs('0', 0.42, 0.7, 0.25),
      obs('O', 0.58, 0.7, 0.25),
    ];

    test('finds points and sets by size and position', () {
      final layout = BoardLayout.detect(calibration, 2)!;
      expect(layout.hasSets, isTrue);
      expect(layout.leftPoints.center.dx, closeTo(0.22, 1e-9));
      expect(layout.rightPoints.center.dx, closeTo(0.78, 1e-9));
      expect(layout.leftSets!.center.dx, closeTo(0.42, 1e-9));
      expect(layout.rightSets!.center.dx, closeTo(0.58, 1e-9));
    });

    test('reads a frame, joining split digits', () {
      final layout = BoardLayout.detect(calibration, 2)!;
      final reading = layout.read([
        obs('1', 0.20, 0.5, 0.6, confidence: 0.8),
        obs('1', 0.25, 0.5, 0.6),
        obs('9', 0.78, 0.52, 0.58),
        obs('2', 0.42, 0.7, 0.25),
        obs('1', 0.58, 0.69, 0.24, confidence: 0.6),
        obs('BUTTERFLY', 0.5, 0.08, 0.06),
      ]);
      expect(
        reading.score,
        const BoardScore(
          leftPoints: 11,
          rightPoints: 9,
          leftSets: 2,
          rightSets: 1,
        ),
      );
      expect(reading.confidence, 0.6);
    });

    test('set cards side by side are read as two single digits', () {
      // Filmed at an angle: the set digits are almost touching.
      final close = [
        obs('0', 0.22, 0.5, 0.6),
        obs('0', 0.78, 0.5, 0.6),
        obs('0', 0.455, 0.7, 0.25, w: 0.04),
        obs('0', 0.545, 0.7, 0.25, w: 0.04),
      ];
      // Close enough that grouping would join them into "00".
      expect(groupCharacters(close.sublist(2), aspectRatio: 2), hasLength(1));
      final layout = BoardLayout.detect(close, 2)!;
      expect(layout.hasSets, isTrue);
      final reading = layout.read([
        obs('7', 0.22, 0.5, 0.6),
        obs('4', 0.78, 0.5, 0.6),
        obs('0', 0.455, 0.7, 0.25, w: 0.04),
        obs('3', 0.545, 0.7, 0.25, w: 0.04),
      ]);
      expect(
        reading.score,
        const BoardScore(
          leftPoints: 7,
          rightPoints: 4,
          leftSets: 0,
          rightSets: 3,
        ),
      );
    });

    test('the edge of the card stack is not read as a 1', () {
      final layout = BoardLayout.detect(calibration, 2)!;
      final reading = layout.read([
        // A thin bright line, the height of the whole card, beside the 4.
        obs('1', 0.735, 0.5, 0.85, w: 0.01),
        obs('1', 0.755, 0.5, 0.6),
        obs('4', 0.8, 0.5, 0.6),
        obs('7', 0.22, 0.5, 0.6),
        obs('0', 0.42, 0.7, 0.25),
        obs('3', 0.58, 0.7, 0.25),
      ]);
      expect(reading.score?.rightPoints, 14);

      // The dangerous case: a single "4" with the edge beside it must not
      // become "14".
      final single = layout.read([
        obs('1', 0.745, 0.5, 0.85, w: 0.01),
        obs('4', 0.78, 0.5, 0.6),
        obs('7', 0.22, 0.5, 0.6),
        obs('0', 0.42, 0.7, 0.25),
        obs('3', 0.58, 0.7, 0.25),
      ]);
      expect(single.score?.rightPoints, 4);
    });

    test('a missing counter makes the frame unreadable', () {
      final layout = BoardLayout.detect(calibration, 2)!;
      final reading = layout.read([
        obs('4', 0.22, 0.5, 0.6),
        obs('2', 0.42, 0.7, 0.25),
        obs('1', 0.58, 0.7, 0.25),
      ]);
      expect(reading.score, isNull);
    });

    test('board with only points', () {
      final layout = BoardLayout.detect([
        obs('3', 0.25, 0.5, 0.7),
        obs('5', 0.75, 0.5, 0.7),
      ], 2)!;
      expect(layout.hasSets, isFalse);
      expect(
        layout.read([obs('4', 0.25, 0.5, 0.7), obs('5', 0.75, 0.5, 0.7)]).score,
        const BoardScore(leftPoints: 4, rightPoints: 5),
      );
    });

    test('needs two numbers side by side', () {
      expect(BoardLayout.detect([obs('3', 0.25, 0.5, 0.7)], 2), isNull);
      expect(
        BoardLayout.detect([
          obs('3', 0.5, 0.3, 0.3),
          obs('5', 0.5, 0.7, 0.3),
        ], 2),
        isNull,
      );
    });

    test('JSON round trip', () {
      final layout = BoardLayout.detect(calibration, 2)!;
      final copy = BoardLayout.fromJson(layout.toJson());
      expect(copy.toJson(), layout.toJson());
    });
  });

  group('BoardQuad', () {
    test('fromBoard maps board corners onto the quad corners', () {
      const quad = BoardQuad(
        topLeft: Offset(0.1, 0.2),
        topRight: Offset(0.9, 0.1),
        bottomRight: Offset(0.8, 0.9),
        bottomLeft: Offset(0.2, 0.7),
      );
      const board = [Offset(0, 0), Offset(1, 0), Offset(1, 1), Offset(0, 1)];
      for (var i = 0; i < 4; i++) {
        final p = quad.fromBoard(board[i]);
        expect(p.dx, closeTo(quad.corners[i].dx, 1e-9));
        expect(p.dy, closeTo(quad.corners[i].dy, 1e-9));
      }
    });

    test('fromBoard on a rectangle is linear', () {
      final p = BoardQuad.initial.fromBoard(const Offset(0.5, 0.5));
      expect(p.dx, closeTo(0.5, 1e-9));
      expect(p.dy, closeTo(0.5, 1e-9));
    });

    test('toFramePixels follows the frame rotation', () {
      const quad = BoardQuad(
        topLeft: Offset(0.1, 0.2),
        topRight: Offset(0.9, 0.2),
        bottomRight: Offset(0.9, 0.8),
        bottomLeft: Offset(0.1, 0.8),
      );
      expect(quad.toFramePixels(100, 50, 0).first, const Offset(10, 10));
      // Frame must turn 90° clockwise to match the preview: the preview's
      // top-left is the frame's bottom-left.
      final rotated = quad.toFramePixels(100, 200, 1).first;
      expect(rotated.dx, closeTo(20, 1e-9));
      expect(rotated.dy, closeTo(180, 1e-9));
    });
  });

  test('cropLuma copies the bounding box of the corners', () {
    // 6x4 frame with 8 bytes per row (2 bytes of padding).
    final plane = Uint8List.fromList(List.generate(32, (i) => i));
    final crop = cropLuma(
      plane: plane,
      bytesPerRow: 8,
      frameWidth: 6,
      frameHeight: 4,
      points: const [Offset(2, 1), Offset(4, 1), Offset(4, 3), Offset(2, 3)],
      margin: 0,
    );
    expect(crop.width, 2);
    expect(crop.height, 2);
    expect(crop.origin, const Offset(2, 1));
    expect(crop.bytes, [10, 11, 18, 19]);
  });
}
