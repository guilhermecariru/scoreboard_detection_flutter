import 'dart:math' as math;
import 'dart:typed_data';

import 'gray_image.dart';

/// Size of the normalized glyph pattern used for matching.
const glyphGridWidth = 16;
const glyphGridHeight = 24;

/// Marks the pixels that are digit ink: brighter than their surroundings for
/// white-on-dark cards ([brightInk]), darker for dark-on-light cards.
///
/// A pixel is ink when it is on the ink side of the global (Otsu) threshold
/// and also stands out from its local neighbourhood, which keeps uneven
/// lighting and glare from merging digits with the card.
Uint8List binarize(
  GrayImage image, {
  required bool brightInk,
  int contrast = 15,
}) {
  final w = image.width, h = image.height, px = image.pixels;
  final otsu = otsuThreshold(image);

  // Integral image for local means.
  final integral = Int32List((w + 1) * (h + 1));
  for (var y = 0; y < h; y++) {
    var row = 0;
    for (var x = 0; x < w; x++) {
      row += px[y * w + x];
      integral[(y + 1) * (w + 1) + x + 1] = integral[y * (w + 1) + x + 1] + row;
    }
  }
  final r = math.max(8, h ~/ 6);
  final mask = Uint8List(w * h);
  for (var y = 0; y < h; y++) {
    final y0 = math.max(0, y - r), y1 = math.min(h, y + r + 1);
    for (var x = 0; x < w; x++) {
      final x0 = math.max(0, x - r), x1 = math.min(w, x + r + 1);
      final sum =
          integral[y1 * (w + 1) + x1] -
          integral[y0 * (w + 1) + x1] -
          integral[y1 * (w + 1) + x0] +
          integral[y0 * (w + 1) + x0];
      final mean = sum / ((x1 - x0) * (y1 - y0));
      final p = px[y * w + x];
      final ink = brightInk
          ? p >= otsu && p - mean > contrast
          : p <= otsu && mean - p > contrast;
      if (ink) mask[y * w + x] = 1;
    }
  }
  return mask;
}

int otsuThreshold(GrayImage image) {
  final hist = List<int>.filled(256, 0);
  for (final p in image.pixels) {
    hist[p]++;
  }
  final total = image.pixels.length;
  var sumAll = 0.0;
  for (var i = 0; i < 256; i++) {
    sumAll += i * hist[i];
  }
  var sumB = 0.0, weightB = 0, best = 0.0, threshold = 128;
  for (var t = 0; t < 256; t++) {
    weightB += hist[t];
    if (weightB == 0) continue;
    final weightF = total - weightB;
    if (weightF == 0) break;
    sumB += t * hist[t];
    final meanB = sumB / weightB, meanF = (sumAll - sumB) / weightF;
    final between = weightB * weightF * (meanB - meanF) * (meanB - meanF);
    if (between > best) {
      best = between;
      threshold = t;
    }
  }
  return threshold;
}

/// A connected group of ink pixels.
class Blob {
  Blob(this.label, this.left, this.top) : right = left, bottom = top;

  final int label;
  int left, top, right, bottom; // inclusive
  int area = 0;

  int get width => right - left + 1;
  int get height => bottom - top + 1;
}

/// Labels 8-connected ink regions. Returns the label image (0 = background)
/// and the blobs, indexed by label - 1.
(Int32List, List<Blob>) findBlobs(Uint8List mask, int w, int h) {
  final labels = Int32List(w * h);
  final parent = <int>[0];
  int find(int x) {
    while (parent[x] != x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  }

  void union(int a, int b) {
    final ra = find(a), rb = find(b);
    if (ra != rb) parent[math.max(ra, rb)] = math.min(ra, rb);
  }

  for (var y = 0; y < h; y++) {
    for (var x = 0; x < w; x++) {
      final i = y * w + x;
      if (mask[i] == 0) continue;
      var label = 0;
      void consider(int j) {
        final l = labels[j];
        if (l == 0) return;
        if (label == 0) {
          label = l;
        } else if (l != label) {
          union(label, l);
        }
      }

      if (x > 0) consider(i - 1);
      if (y > 0) {
        consider(i - w);
        if (x > 0) consider(i - w - 1);
        if (x < w - 1) consider(i - w + 1);
      }
      if (label == 0) {
        label = parent.length;
        parent.add(label);
      }
      labels[i] = label;
    }
  }

  final blobs = <int, Blob>{};
  final remap = <int, int>{};
  for (var y = 0; y < h; y++) {
    for (var x = 0; x < w; x++) {
      final i = y * w + x;
      if (labels[i] == 0) continue;
      final root = find(labels[i]);
      final id = remap.putIfAbsent(root, () => remap.length + 1);
      labels[i] = id;
      final b = blobs.putIfAbsent(id, () => Blob(id, x, y));
      b.area++;
      if (x < b.left) b.left = x;
      if (x > b.right) b.right = x;
      if (y < b.top) b.top = y;
      if (y > b.bottom) b.bottom = y;
    }
  }
  return (labels, [for (var id = 1; id <= blobs.length; id++) blobs[id]!]);
}

/// The shape of one glyph, ready to compare against digit templates.
class GlyphFeatures {
  const GlyphFeatures(this.grid, this.aspect, this.holes, [this.solidity = 0]);

  /// Ink coverage of each cell of a [glyphGridWidth] x [glyphGridHeight]
  /// grid stretched over the glyph's bounding box, 0 to 1.
  final Float32List grid;

  /// Width / height of the bounding box.
  final double aspect;

  /// Enclosed background regions: 1 for 0, 6, 9 (and some 4s), 2 for 8.
  final int holes;

  /// Share of the bounding box covered by the shape with its holes filled
  /// in. A card with a digit cut out of it covers all of it (about 1); a
  /// real digit never does (an oval 0 is about 0.8).
  final double solidity;
}

GlyphFeatures glyphFeatures(Int32List labels, int w, Blob blob) {
  // Slant from second-order moments: tilted cards and italic-ish fonts are
  // straightened so they compare like upright ones.
  var n = 0, sx = 0.0, sy = 0.0;
  for (var y = blob.top; y <= blob.bottom; y++) {
    for (var x = blob.left; x <= blob.right; x++) {
      if (labels[y * w + x] != blob.label) continue;
      n++;
      sx += x;
      sy += y;
    }
  }
  final cx = sx / n, cy = sy / n;
  var mu11 = 0.0, mu02 = 0.0;
  for (var y = blob.top; y <= blob.bottom; y++) {
    for (var x = blob.left; x <= blob.right; x++) {
      if (labels[y * w + x] != blob.label) continue;
      mu11 += (x - cx) * (y - cy);
      mu02 += (y - cy) * (y - cy);
    }
  }
  final skew = mu02 == 0 ? 0.0 : (mu11 / mu02).clamp(-0.4, 0.4);

  // Bounding box after removing the slant: x' = x - skew * (y - cy).
  var minX = double.infinity, maxX = -double.infinity;
  for (var y = blob.top; y <= blob.bottom; y++) {
    for (var x = blob.left; x <= blob.right; x++) {
      if (labels[y * w + x] != blob.label) continue;
      final xd = x - skew * (y - cy);
      if (xd < minX) minX = xd;
      if (xd + 1 > maxX) maxX = xd + 1;
    }
  }
  final bw = maxX - minX, bh = blob.height.toDouble();

  final raw = Float32List(glyphGridWidth * glyphGridHeight);
  const samples = 3;
  for (var gy = 0; gy < glyphGridHeight; gy++) {
    for (var gx = 0; gx < glyphGridWidth; gx++) {
      var hits = 0;
      for (var sy = 0; sy < samples; sy++) {
        final y =
            blob.top +
            ((gy + (sy + 0.5) / samples) * bh / glyphGridHeight).floor();
        for (var sx = 0; sx < samples; sx++) {
          final xd = minX + (gx + (sx + 0.5) / samples) * bw / glyphGridWidth;
          final x = (xd + skew * (y - cy)).floor();
          if (x >= blob.left &&
              x <= blob.right &&
              labels[y * w + x] == blob.label) {
            hits++;
          }
        }
      }
      raw[gy * glyphGridWidth + gx] = hits / (samples * samples);
    }
  }
  final (holes, enclosed) = _countHoles(labels, w, blob);
  return GlyphFeatures(
    _blur(raw),
    bw / bh,
    holes,
    (blob.area + enclosed) / (blob.width * blob.height),
  );
}

/// 3x3 box blur, so a pixel of misalignment costs little.
Float32List _blur(Float32List g) {
  const gw = glyphGridWidth, gh = glyphGridHeight;
  final out = Float32List(gw * gh);
  for (var y = 0; y < gh; y++) {
    for (var x = 0; x < gw; x++) {
      var sum = 0.0, count = 0;
      for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
          final nx = x + dx, ny = y + dy;
          if (nx < 0 || ny < 0 || nx >= gw || ny >= gh) continue;
          sum += g[ny * gw + nx];
          count++;
        }
      }
      out[y * gw + x] = sum / count;
    }
  }
  return out;
}

/// Counts background regions inside the blob's box that do not reach the
/// box edge, ignoring specks.
/// Holes (enclosed background regions, ignoring specks) and the total area
/// of all enclosed background.
(int, int) _countHoles(Int32List labels, int w, Blob blob) {
  final bw = blob.width, bh = blob.height;
  final seen = Uint8List(bw * bh);
  final minArea = math.max(4, (bw * bh * 0.01).round());
  var holes = 0, enclosed = 0;
  final stack = <int>[];
  for (var start = 0; start < bw * bh; start++) {
    if (seen[start] != 0) continue;
    final sx = start % bw, sy = start ~/ bw;
    if (labels[(blob.top + sy) * w + blob.left + sx] == blob.label) continue;
    var area = 0;
    var touchesEdge = false;
    stack.add(start);
    seen[start] = 1;
    while (stack.isNotEmpty) {
      final i = stack.removeLast();
      area++;
      final x = i % bw, y = i ~/ bw;
      if (x == 0 || y == 0 || x == bw - 1 || y == bh - 1) touchesEdge = true;
      for (final (nx, ny) in [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)]) {
        if (nx < 0 || ny < 0 || nx >= bw || ny >= bh) continue;
        final j = ny * bw + nx;
        if (seen[j] != 0) continue;
        if (labels[(blob.top + ny) * w + blob.left + nx] == blob.label) {
          continue;
        }
        seen[j] = 1;
        stack.add(j);
      }
    }
    if (!touchesEdge) {
      enclosed += area;
      if (area >= minArea) holes++;
    }
  }
  return (holes, enclosed);
}
