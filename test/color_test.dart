import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:scoreboard_detection/scoreboard_detection.dart';
import 'package:scoreboard_detection/src/vision/digit_reader.dart';
import 'package:scoreboard_detection/src/vision/gray_image.dart';

/// Brightness (luma) of a colour, as the camera's Y plane records it.
int luma(int r, int g, int b) => (0.299 * r + 0.587 * g + 0.114 * b).round();

/// Repaints a white-on-black board with [digit] digits on [card] cards, in
/// brightness terms, keeping the original shading.
GrayImage recolor(GrayImage board, int digit, int card) {
  final px = Uint8List(board.pixels.length);
  for (var i = 0; i < px.length; i++) {
    final ink = board.pixels[i] / 255; // 1 = white digit, 0 = black card
    px[i] = (card + (digit - card) * ink).round().clamp(0, 255);
  }
  return GrayImage(board.width, board.height, px);
}

/// Reads like the app does while setting up: both polarities, keep the one
/// that finds points and sets.
BoardScore? read(GrayImage board) {
  final reader = DigitReader();
  for (final brightInk in [true, false]) {
    final r = reader.read(board, brightInk: brightInk);
    final glyphs = [for (final g in r.glyphs) g.observation];
    final layout = BoardLayout.detect(
      glyphs,
      r.aspectRatio,
      brightInk: brightInk,
    );
    if (layout != null && layout.hasSets) return layout.read(glyphs).score;
  }
  return null;
}

void main() {
  final white = luma(255, 255, 255), black = luma(20, 20, 20);
  final cards = {
    'white digits on black cards': (white, black),
    'black digits on white cards': (black, white),
    'white digits on blue cards': (white, luma(0, 70, 170)),
    'white digits on red cards': (white, luma(200, 30, 30)),
    'white digits on green cards': (white, luma(0, 120, 60)),
    'red digits on white cards': (luma(200, 30, 30), white),
    'blue digits on white cards': (luma(0, 70, 170), white),
    'yellow digits on black cards': (luma(250, 220, 0), black),
  };
  const expected = BoardScore(
    leftPoints: 5,
    rightPoints: 2,
    leftSets: 1,
    rightSets: 0,
  );
  final board = GrayImage.fromPgm(
    File('test/fixtures/joola_app_thumb_5102.pgm').readAsBytesSync(),
  );
  for (final MapEntry(key: name, value: (digit, card)) in cards.entries) {
    test(name, () => expect(read(recolor(board, digit, card)), expected));
  }

  test('black points and red sets, both on white cards', () {
    final points = recolor(board, black, white);
    final sets = recolor(board, luma(200, 30, 30), white);
    // The set cards sit in the middle third of this board.
    final px = Uint8List.fromList(points.pixels);
    for (var y = 0; y < board.height; y++) {
      for (var x = board.width ~/ 3; x < board.width * 2 ~/ 3; x++) {
        px[y * board.width + x] = sets.pixels[y * board.width + x];
      }
    }
    expect(read(GrayImage(board.width, board.height, px)), expected);
  });
}
