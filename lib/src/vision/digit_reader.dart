import 'dart:ui' show Rect;

import '../recognition/glyph_grouping.dart';
import '../recognition/text_observation.dart';
import 'digit_classifier.dart';
import 'glyphs.dart';
import 'gray_image.dart';

/// One digit found on the board.
class ReadGlyph {
  const ReadGlyph(this.observation, this.features);

  /// The digit as text, with its box in normalized board coordinates.
  final TextObservation observation;
  final GlyphFeatures features;
}

class DigitReading {
  const DigitReading({
    required this.numbers,
    required this.glyphs,
    required this.aspectRatio,
    this.brightInk,
  });

  /// Digits grouped into numbers ("1" + "1" -> "11").
  final List<TextObservation> numbers;

  /// The individual digits.
  final List<ReadGlyph> glyphs;

  /// Board width / height.
  final double aspectRatio;

  /// The colour scheme read, or null when both were.
  final bool? brightInk;

  /// Sum of the digits' confidences: compares readings of the same board.
  double get score => glyphs.fold(0.0, (s, g) => s + g.observation.confidence);
}

/// Finds and reads the digits on a straightened board image.
///
/// Digits are found as connected shapes of ink, kept if their size and
/// proportions are plausible for a digit, and identified by
/// [DigitClassifier]. No text recognition engine is involved, so it works
/// the same on every platform and reads isolated digits reliably.
class DigitReader {
  DigitReader({DigitClassifier? classifier})
    : classifier = classifier ?? DigitClassifier();

  final DigitClassifier classifier;

  /// With [near], shapes for which it returns true (they sit where a
  /// counter is) are matched leniently; see [DigitClassifier.classify].
  DigitReading read(
    GrayImage board, {
    required bool brightInk,
    bool Function(Rect box)? near,
  }) {
    final w = board.width, h = board.height;
    final mask = binarize(board, brightInk: brightInk);
    final (labels, blobs) = findBlobs(mask, w, h);

    // Shapes cut by the outline are only partly visible; drop them first.
    final shapes = [
      for (final b in blobs)
        if (b.height >= h * 0.08 &&
            b.height <= h * 0.95 &&
            b.left > 1 &&
            b.top > 1 &&
            b.right < w - 2 &&
            b.bottom < h - 2)
          b,
    ];
    final features = {for (final b in shapes) b: glyphFeatures(labels, w, b)};
    // A card with a digit cut out of it (a white set card seen as light
    // ink) fills its rectangle, corners included; no digit does. Cards go
    // before looking for words, or a row of points and set cards would
    // pass for one.
    shapes.removeWhere(
      (b) => features[b]!.aspect > 0.3 && _isCard(features[b]!),
    );
    final words = _wordLetters(shapes, h);

    final glyphs = <ReadGlyph>[];
    for (final b in shapes) {
      if (words.contains(b)) continue;
      final aspect = b.width / b.height;
      final fill = b.area / (b.width * b.height);
      if (b.height < h * 0.12) continue;
      // A "1" filmed at an angle can be very thin.
      if (aspect < 0.06 || aspect > 1.1) continue;
      // A solid wide shape is a card or a label, but a solid thin one can be
      // a "1" drawn as a plain stroke.
      if (fill < 0.1 || (fill > 0.9 && aspect > 0.3)) continue;

      final f = features[b]!;
      final box = Rect.fromLTRB(
        b.left / w,
        b.top / h,
        (b.right + 1) / w,
        (b.bottom + 1) / h,
      );
      final match = classifier.classify(f, lenient: near?.call(box) ?? false);
      if (match == null) continue;
      glyphs.add(
        ReadGlyph(
          TextObservation(
            text: '${match.digit}',
            confidence: match.confidence,
            box: box,
            brightInk: brightInk,
          ),
          f,
        ),
      );
    }

    final kept = _dropCardEdges(glyphs, w / h);
    return DigitReading(
      numbers: groupCharacters([
        for (final g in kept) g.observation,
      ], aspectRatio: w / h),
      glyphs: kept,
      aspectRatio: w / h,
      brightInk: brightInk,
    );
  }

  /// Shapes that are letters of a word (a brand name like "BUTTERFLY"): 3
  /// or more shapes of one height, side by side in a tight row. A card holds
  /// at most two digits, and neighbouring cards are further apart.
  static Set<Blob> _wordLetters(List<Blob> blobs, int boardHeight) {
    final shapes = [...blobs]..sort((a, b) => a.left.compareTo(b.left));
    bool neighbours(Blob a, Blob b) {
      final h = a.height < b.height ? a.height : b.height;
      final ratio = a.height / b.height;
      if (ratio < 0.75 || ratio > 1.33) return false;
      final overlap =
          (a.bottom < b.bottom ? a.bottom : b.bottom) -
          (a.top > b.top ? a.top : b.top);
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
  static bool _isCard(GlyphFeatures f) {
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

  /// Reads both colour schemes and keeps the digits of each: boards mix
  /// them (white points on blue, red sets on white cards). Where the two
  /// disagree about the same spot, the bigger shape wins, or the clearer
  /// one if they are the same size.
  DigitReading readAll(GrayImage board, {bool Function(Rect box)? near}) {
    final light = read(board, brightInk: true, near: near);
    final dark = read(board, brightInk: false, near: near);
    double overlap(Rect a, Rect b) {
      final i = a.intersect(b);
      if (i.width <= 0 || i.height <= 0) return 0;
      return i.width *
          i.height /
          (a.width * a.height < b.width * b.height
              ? a.width * a.height
              : b.width * b.height);
    }

    final glyphs = <ReadGlyph>[];
    for (final g in [...light.glyphs, ...dark.glyphs]) {
      final clash = glyphs.indexWhere(
        (o) => overlap(o.observation.box, g.observation.box) > 0.5,
      );
      if (clash < 0) {
        glyphs.add(g);
        continue;
      }
      // A clearly smaller shape inside a digit is a piece of a card (the
      // white strip beside a dark digit), not a digit of its own.
      final other = glyphs[clash].observation, mine = g.observation;
      final ratio = mine.box.height / other.box.height;
      final better =
          ratio > 1.25 || (ratio >= 0.8 && mine.confidence > other.confidence);
      if (better) glyphs[clash] = g;
    }
    return DigitReading(
      numbers: groupCharacters([
        for (final g in glyphs) g.observation,
      ], aspectRatio: light.aspectRatio),
      glyphs: glyphs,
      aspectRatio: light.aspectRatio,
    );
  }

  /// Flip cards hang in stacks, and at an angle the edges of the cards
  /// underneath show as a thin bright line beside the digits. It looks like
  /// a "1", but it is clearly taller than the digit right next to it, while
  /// a real "1" is as tall as the other digits on its card.
  static List<ReadGlyph> _dropCardEdges(List<ReadGlyph> glyphs, double aspect) {
    bool isEdge(ReadGlyph g) {
      final box = g.observation.box;
      if (g.observation.text != '1' || g.features.aspect > 0.2) return false;
      for (final other in glyphs) {
        if (identical(other, g)) continue;
        final o = other.observation.box;
        final ratio = o.height / box.height;
        // A set digit beside a real points "1" is about half as tall:
        // not a sign of an edge.
        if (ratio < 0.6 || ratio > 0.82) continue;
        final gap =
            (box.left > o.right ? box.left - o.right : o.left - box.right) *
            aspect;
        final overlap =
            (box.bottom < o.bottom ? box.bottom : o.bottom) -
            (box.top > o.top ? box.top : o.top);
        if (gap < o.height * 0.5 && overlap > o.height * 0.6) return true;
      }
      return false;
    }

    return [
      for (final g in glyphs)
        if (!isEdge(g)) g,
    ];
  }
}
