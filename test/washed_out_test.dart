import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:scoreboard_detection/src/vision/counter_crop.dart';

/// A crop's brightness plane: [background] with a digit-like pattern of
/// [ink] (two vertical strokes and a bar), or none.
Uint8List crop(int background, {int? ink, int glare = 0}) {
  const h = counterCropHeight, w = counterCropWidth;
  final out = Uint8List(3 * h * w)..fillRange(h * w, 3 * h * w, 128);
  for (var y = 0; y < h; y++) {
    for (var x = 0; x < w; x++) {
      var v = background;
      final stroke =
          (x >= 30 && x < 34) || (x >= 44 && x < 48) || (y >= 18 && y < 22);
      if (ink != null && y >= 7 && y < 33 && x >= 28 && x < 52 && stroke) {
        v = ink;
      }
      out[y * w + x] = (v + glare).clamp(0, 255);
    }
  }
  return out;
}

void main() {
  test('an even bright patch is washed out', () {
    expect(washedOut(crop(225)), isTrue);
    // A white card under glare with the digit barely there.
    expect(washedOut(crop(200, ink: 240)), isTrue);
  });

  test('readable counters are not', () {
    // White digits on a blue card (ABM-CFEA), dark digits on a white card.
    expect(washedOut(crop(80, ink: 240)), isFalse);
    expect(washedOut(crop(230, ink: 30)), isFalse);
    // Bright light that leaves the digit visible.
    expect(washedOut(crop(150, ink: 30, glare: 60)), isFalse);
    // Nothing there but dark: unreadable maybe, but not glare.
    expect(washedOut(crop(40)), isFalse);
  });

  test('a washed-out counter is left unread unless the reader is sure', () {
    Float32List reading(int value, double p) {
      final out = Float32List(41)..fillRange(0, 41, (1 - p) / 40);
      return out..[value] = p;
    }

    final crops = [crop(225), crop(225), crop(80, ink: 240)];
    final read = [reading(7, 0.95), reading(7, 0.6), reading(3, 0.5)];
    expect(dropWashedOut(crops, read), 2);
    // Sure despite the glare: kept.
    expect(read[0][7], closeTo(0.95, 1e-6));
    // Unsure: "cannot read".
    expect(read[1][40], 1);
    expect(read[1].take(40), everyElement(0));
    // Not washed out: kept, however unsure.
    expect(read[2][3], closeTo(0.5, 1e-6));
  });
}
