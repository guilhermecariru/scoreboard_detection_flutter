import 'dart:math' as math;
import 'dart:typed_data';

import 'glyphs.dart';
import 'gray_image.dart';

/// A shape on the board that may be a digit.
class DigitCandidate {
  const DigitCandidate(this.blob, this.features, this.labels);

  final Blob blob;
  final GlyphFeatures features;

  /// Label image from [findBlobs] the shape was found in: which pixel
  /// belongs to which shape.
  final Int32List labels;
}

/// Finds the shapes that may be digits, in the colour scheme [brightInk]:
/// connected shapes of ink, without the ones cut by the outline, blank
/// cards, letters of words, and shapes of impossible size or proportions.
///
/// Ink is told from its surroundings at two scales. The wider one sees
/// whole cards; the narrower one separates a digit from its card when the
/// board around the card is brighter (or darker) than the digit itself,
/// which happens with small set cards. A third pass first thins every
/// shape, which cuts the narrow joins between a digit that nearly fills its
/// card and the card's dark edge. A shape found by a later pass is only
/// added where the earlier ones found nothing.
///
/// The app and the training tools both use this, so the network is trained
/// on exactly the shapes it will be shown.
List<DigitCandidate> findCandidates(
  GrayImage board, {
  required bool brightInk,
}) {
  final found = _candidates(board, brightInk: brightInk, window: 6);
  bool taken(Blob b) => found.any((c) {
    final a = c.blob;
    final ix = math.min(a.right, b.right) - math.max(a.left, b.left) + 1;
    final iy = math.min(a.bottom, b.bottom) - math.max(a.top, b.top) + 1;
    if (ix <= 0 || iy <= 0) return false;
    final smaller = math.min(a.width * a.height, b.width * b.height);
    return ix * iy > smaller * 0.3;
  });
  for (final (window, thin, contrast) in [
    (12, 0, 15),
    (6, thinning, 15),
    ...extraPasses,
  ]) {
    found.addAll([
      for (final c in _candidates(
        board,
        brightInk: brightInk,
        window: window,
        thin: thin,
        contrast: contrast,
      ))
        if (!taken(c.blob)) c,
    ]);
  }
  return found;
}

/// How many pixels the third pass of [findCandidates] thins shapes by.
const thinning = 2;

/// Experiment.
var extraPasses = <(int, int, int)>[];

/// Removes ink pixels within [radius] of a non-ink pixel.
Uint8List _thin(Uint8List mask, int w, int h, int radius) {
  var current = mask;
  for (var r = 0; r < radius; r++) {
    final next = Uint8List(w * h);
    for (var y = 1; y < h - 1; y++) {
      for (var x = 1; x < w - 1; x++) {
        final i = y * w + x;
        if (current[i] != 0 &&
            current[i - 1] != 0 &&
            current[i + 1] != 0 &&
            current[i - w] != 0 &&
            current[i + w] != 0 &&
            current[i - w - 1] != 0 &&
            current[i - w + 1] != 0 &&
            current[i + w - 1] != 0 &&
            current[i + w + 1] != 0) {
          next[i] = 1;
        }
      }
    }
    current = next;
  }
  return current;
}

List<DigitCandidate> _candidates(
  GrayImage board, {
  required bool brightInk,
  required int window,
  int thin = 0,
  int contrast = 15,
}) {
  final w = board.width, h = board.height;
  var mask = binarize(
    board,
    brightInk: brightInk,
    window: window,
    contrast: contrast,
  );
  if (thin > 0) mask = _thin(mask, w, h, thin);
  final (labels, blobs) = findBlobs(mask, w, h);

  // Shapes cut by the outline are only partly visible; drop them first
  // (thinned shapes as if they still had their edge pixels).
  final shapes = [
    for (final b in blobs)
      if (b.height >= h * 0.08 &&
          b.height <= h * 0.95 &&
          b.left > 1 + thin &&
          b.top > 1 + thin &&
          b.right < w - 2 - thin &&
          b.bottom < h - 2 - thin)
        b,
  ];
  final features = {for (final b in shapes) b: glyphFeatures(labels, w, b)};
  // A card with a digit cut out of it (a white set card seen as light ink)
  // fills its rectangle, corners included; no digit does. Cards go before
  // looking for words, or a row of points and set cards would pass for one.
  shapes.removeWhere((b) => features[b]!.aspect > 0.3 && isCard(features[b]!));
  final words = wordLetters(shapes);

  return [
    for (final b in shapes)
      if (!words.contains(b) && _plausibleDigit(b, h))
        DigitCandidate(b, features[b]!, labels),
  ];
}

bool _plausibleDigit(Blob b, int boardHeight) {
  final aspect = b.width / b.height;
  final fill = b.area / (b.width * b.height);
  if (b.height < boardHeight * 0.12) return false;
  // A "1" filmed at an angle can be very thin.
  if (aspect < 0.06 || aspect > 1.1) return false;
  // A solid wide shape is a card or a label, but a solid thin one can be a
  // "1" drawn as a plain stroke.
  return fill >= 0.1 && !(fill > 0.9 && aspect > 0.3);
}

/// Shapes that are letters of a word (a brand name like "BUTTERFLY"): 3 or
/// more shapes of one height, side by side in a tight row. A card holds at
/// most two digits, and neighbouring cards are further apart.
Set<Blob> wordLetters(List<Blob> blobs) {
  final shapes = [...blobs]..sort((a, b) => a.left.compareTo(b.left));
  bool neighbours(Blob a, Blob b) {
    final h = math.min(a.height, b.height);
    final ratio = a.height / b.height;
    if (ratio < 0.75 || ratio > 1.33) return false;
    final overlap = math.min(a.bottom, b.bottom) - math.max(a.top, b.top);
    if (overlap < h * 0.6) return false;
    final gap = b.left > a.right ? b.left - a.right : a.left - b.right;
    return gap <= h * 0.35;
  }

  // Group shapes chained by neighbourhood; groups of 3+ are words.
  final group = {for (final b in shapes) b: b};
  Blob root(Blob b) {
    while (group[b] != b) {
      b = group[b]!;
    }
    return b;
  }

  for (var i = 0; i < shapes.length; i++) {
    for (var j = i + 1; j < shapes.length; j++) {
      if (shapes[j].left - shapes[i].right > shapes[i].height) break;
      if (neighbours(shapes[i], shapes[j])) {
        group[root(shapes[j])] = root(shapes[i]);
      }
    }
  }
  final sizes = <Blob, int>{};
  for (final b in shapes) {
    sizes.update(root(b), (n) => n + 1, ifAbsent: () => 1);
  }
  return {
    for (final b in shapes)
      if (sizes[root(b)]! >= 3) b,
  };
}

/// A rectangle with a digit cut out of it: nearly solid, with its corners
/// inked (one may be broken by the ring binding at the top). No digit is
/// like that: a 0 is round, and digits with three inked corners (a closed
/// 4, a 5) are far from solid.
bool isCard(GlyphFeatures f) {
  double corner(int x0, int y0) {
    var sum = 0.0;
    for (var y = y0; y < y0 + 3; y++) {
      for (var x = x0; x < x0 + 2; x++) {
        sum += f.grid[y * glyphGridWidth + x];
      }
    }
    return sum / 6;
  }

  const right = glyphGridWidth - 2, bottom = glyphGridHeight - 3;
  final inked = [
    corner(0, 0),
    corner(right, 0),
    corner(0, bottom),
    corner(right, bottom),
  ].where((c) => c > 0.55).length;
  return f.solidity > 0.93 || inked == 4 || (inked == 3 && f.solidity > 0.85);
}

/// Side of the square image the digit network reads.
const patchSize = 32;

/// The input of the digit network for [blob]: a square cut-out of the
/// board around the shape, [patchSize] pixels a side, in two channels.
///
/// Channel 0 is the brightness, turned so the shape is light on dark and
/// scaled so the shape is about 1 and its surroundings about 0, whatever
/// the lighting and colours. Channel 1 marks the shape itself, since
/// neighbouring digits often show in the same cut-out.
Float32List glyphPatch(
  GrayImage board,
  DigitCandidate candidate, {
  required bool brightInk,
}) {
  const n = patchSize;
  final blob = candidate.blob, labels = candidate.labels;
  final w = board.width, h = board.height;
  final side = math.max(blob.width, blob.height) * 1.25;
  final cx = (blob.left + blob.right + 1) / 2,
      cy = (blob.top + blob.bottom + 1) / 2;
  final x0 = cx - side / 2, y0 = cy - side / 2;

  // Brightness of the shape and of what surrounds it, to normalize contrast.
  // The surroundings are taken as their median: the card, even where the
  // cut-out also catches card outlines or the board's housing.
  var inkSum = 0.0, inkN = 0, backN = 0;
  final backHistogram = List<int>.filled(256, 0);
  for (
    var y = math.max(0, y0.floor());
    y < math.min(h, (y0 + side).ceil());
    y++
  ) {
    for (
      var x = math.max(0, x0.floor());
      x < math.min(w, (x0 + side).ceil());
      x++
    ) {
      final i = y * w + x;
      final v = brightInk ? board.pixels[i] : 255 - board.pixels[i];
      if (labels[i] == blob.label) {
        inkSum += v;
        inkN++;
      } else if (labels[i] == 0) {
        backHistogram[v]++;
        backN++;
      }
    }
  }
  final ink = inkN == 0 ? 255.0 : inkSum / inkN;
  var back = 0.0;
  for (var v = 0, seen = 0; v < 256; v++) {
    seen += backHistogram[v];
    if (2 * seen >= backN && backN > 0) {
      back = v.toDouble();
      break;
    }
  }
  final range = math.max(8.0, ink - back);

  final out = Float32List(2 * n * n);
  for (var py = 0; py < n; py++) {
    for (var px = 0; px < n; px++) {
      final fx = x0 + (px + 0.5) * side / n - 0.5;
      final fy = y0 + (py + 0.5) * side / n - 0.5;
      final ix = fx.floor(), iy = fy.floor();
      double value;
      var own = 0.0;
      if (ix < 0 || iy < 0 || ix >= w - 1 || iy >= h - 1) {
        value = 0; // outside the board: like background
      } else {
        final tx = fx - ix, ty = fy - iy;
        final p = iy * w + ix;
        double at(int i) =>
            (brightInk ? board.pixels[i] : 255 - board.pixels[i]).toDouble();
        final top = at(p) + (at(p + 1) - at(p)) * tx;
        final bottom = at(p + w) + (at(p + w + 1) - at(p + w)) * tx;
        value = ((top + (bottom - top) * ty) - back) / range;
        final nearest = (ty < 0.5 ? iy : iy + 1) * w + (tx < 0.5 ? ix : ix + 1);
        if (labels[nearest] == blob.label) own = 1;
      }
      out[py * n + px] = value.clamp(-0.5, 1.5);
      out[n * n + py * n + px] = own;
    }
  }
  return out;
}
