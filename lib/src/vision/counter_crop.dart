import 'dart:math' as math;
import 'dart:typed_data';

import 'gray_image.dart';
import 'warp.dart' show YuvBoard;

/// Size of the counter reader's input.
const counterCropHeight = 40;
const counterCropWidth = 80;

/// The counter reader's input: the part of a straightened [board] around a
/// counter whose digits are [digitHeight] pixels tall, centred at ([cx],
/// [cy]) - 1.5 digit heights tall and 3 wide (room for two digits and a bit
/// of the neighbours) - resampled to [counterCropHeight] x
/// [counterCropWidth]. Outside the board, the nearest edge pixel is used.
///
/// tool/train/synth_counters.py implements the same crop for training.
Uint8List counterCrop(
  GrayImage board,
  double cx,
  double cy,
  double digitHeight,
) {
  final out = Uint8List(counterCropHeight * counterCropWidth);
  _cropInto(out, 0, board, cx, cy, digitHeight, 1, 0);
  return out;
}

/// Whether glare has washed out a [counterCrop] or [counterCropYuv] crop:
/// the middle, where the digits are, is an almost even bright patch. The
/// reader tends to name a digit anyway; unless it is sure of it
/// ([washedOutTrust]), such a counter is better left unread.
///
/// The darkest tenth of the middle (a quarter of the crop each way from
/// the centre) is at least [minDark] and the brightest tenth at most
/// [maxContrast] above it. Tuned on the phone's crops of a stretch of
/// ABM-CFEA where glare turned the cards white (63 % flagged) against
/// readable counters from other matches (0.2-0.3 % flagged).
bool washedOut(Uint8List crop, {int minDark = 165, int maxContrast = 75}) {
  const h = counterCropHeight, w = counterCropWidth;
  final counts = Int32List(256);
  var n = 0;
  for (var y = h ~/ 4; y < 3 * h ~/ 4; y++) {
    for (var x = 3 * w ~/ 8; x < 5 * w ~/ 8; x++) {
      counts[crop[y * w + x]]++;
      n++;
    }
  }
  int percentile(double q) {
    final target = q * n;
    var seen = 0;
    for (var v = 0; v < 256; v++) {
      seen += counts[v];
      if (seen >= target) return v;
    }
    return 255;
  }

  final dark = percentile(0.1), bright = percentile(0.9);
  return dark >= minDark && bright - dark <= maxContrast;
}

/// A washed-out counter ([washedOut]) is still read when the counter reader
/// gives one number at least this probability. Chosen on the synthetic
/// validation crops washedOut flags (939 of 4,287): readings this sure were
/// right 293 times and wrong 4 times, against 349 and 32 at 0.5. On the
/// synthetic test crops: 259 right, 2 wrong. On real ABM-CFEA crops it
/// keeps 16 of the 41 right readings the check used to drop, and lets 1 of
/// its 5 wrong ones through.
const washedOutTrust = 0.9;

/// Gives "cannot read" (the last class) to every crop glare has washed out
/// ([washedOut]) unless the reader gave one number at least
/// [washedOutTrust]. [probabilities] are the reader's, one list per crop.
/// Returns how many crops were washed out.
int dropWashedOut(List<Uint8List> crops, List<Float32List> probabilities) {
  var washed = 0;
  for (var i = 0; i < crops.length; i++) {
    if (!washedOut(crops[i])) continue;
    washed++;
    final p = probabilities[i];
    final unreadable = p.length - 1;
    var top = 0.0;
    for (var k = 0; k < unreadable; k++) {
      if (p[k] > top) top = p[k];
    }
    if (top < washedOutTrust) {
      probabilities[i] = Float32List(p.length)..[unreadable] = 1;
    }
  }
  return washed;
}

/// [counterCrop] in colour: Y, U and V planes one after the other
/// (3 x [counterCropHeight] x [counterCropWidth] bytes), BT.601 full range
/// as the counter reader is trained (a video-range [board] is converted).
Uint8List counterCropYuv(
  YuvBoard board,
  double cx,
  double cy,
  double digitHeight,
) {
  const n = counterCropHeight * counterCropWidth;
  final out = Uint8List(3 * n);
  // Video range: Y 16-235 and U, V 16-240 around 128, stretched to 0-255.
  final video = board.videoRange;
  final ys = video ? 255 / 219 : 1.0, cs = video ? 255 / 224 : 1.0;
  _cropInto(out, 0, board.y, cx, cy, digitHeight, ys, video ? -16 * ys : 0);
  _cropInto(out, n, board.u, cx, cy, digitHeight, cs, 128 * (1 - cs));
  _cropInto(out, 2 * n, board.v, cx, cy, digitHeight, cs, 128 * (1 - cs));
  return out;
}

/// Writes the crop of one plane into [out] from [offset], each value
/// mapped to value * [scale] + [bias] before rounding.
void _cropInto(
  Uint8List out,
  int offset,
  GrayImage board,
  double cx,
  double cy,
  double digitHeight,
  double scale,
  double bias,
) {
  const outH = counterCropHeight, outW = counterCropWidth;
  final ch = 1.5 * digitHeight, cw = 3.0 * digitHeight;
  final step = ch / outH; // board pixels per output pixel (same both ways)
  // Average several samples per output pixel when shrinking.
  final n = math.max(1, step.ceil());
  final w = board.width, h = board.height, px = board.pixels;
  double at(double x, double y) {
    final fx = x.clamp(0.0, w - 1.0), fy = y.clamp(0.0, h - 1.0);
    final x0 = fx.floor(), y0 = fy.floor();
    final x1 = math.min(x0 + 1, w - 1), y1 = math.min(y0 + 1, h - 1);
    final tx = fx - x0, ty = fy - y0;
    final top = px[y0 * w + x0] + (px[y0 * w + x1] - px[y0 * w + x0]) * tx;
    final bottom = px[y1 * w + x0] + (px[y1 * w + x1] - px[y1 * w + x0]) * tx;
    return top + (bottom - top) * ty;
  }

  final left = cx - cw / 2, top = cy - ch / 2;
  final nn = n * n;
  for (var v = 0; v < outH; v++) {
    for (var u = 0; u < outW; u++) {
      var sum = 0.0;
      for (var j = 0; j < n; j++) {
        for (var i = 0; i < n; i++) {
          sum += at(
            left + (u + (i + 0.5) / n) * step - 0.5,
            top + (v + (j + 0.5) / n) * step - 0.5,
          );
        }
      }
      // (x * 1 + 0 is exactly x: the grey crop is unchanged.)
      out[offset + v * outW + u] = (sum / nn * scale + bias).round().clamp(
        0,
        255,
      );
    }
  }
}
