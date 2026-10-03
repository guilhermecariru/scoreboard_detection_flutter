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
    required this.brightInk,
  });

  /// Digits grouped into numbers ("1" + "1" -> "11").
  final List<TextObservation> numbers;

  /// The individual digits.
  final List<ReadGlyph> glyphs;

  /// Board width / height.
  final double aspectRatio;

  final bool brightInk;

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

    final glyphs = <ReadGlyph>[];
    for (final b in blobs) {
      final aspect = b.width / b.height;
      final fill = b.area / (b.width * b.height);
      if (b.height < h * 0.12 || b.height > h * 0.95) continue;
      // A "1" filmed at an angle can be very thin.
      if (aspect < 0.06 || aspect > 1.1) continue;
      // A solid wide shape is a card or a label, but a solid thin one can be
      // a "1" drawn as a plain stroke.
      if (fill < 0.1 || (fill > 0.9 && aspect > 0.3)) continue;
      // Cut by the outline: only part of the shape is visible.
      if (b.left == 0 || b.top == 0 || b.right == w - 1 || b.bottom == h - 1) {
        continue;
      }

      final features = glyphFeatures(labels, w, b);
      final box = Rect.fromLTRB(
        b.left / w,
        b.top / h,
        (b.right + 1) / w,
        (b.bottom + 1) / h,
      );
      final match = classifier.classify(
        features,
        lenient: near?.call(box) ?? false,
      );
      if (match == null) continue;
      glyphs.add(
        ReadGlyph(
          TextObservation(
            text: '${match.digit}',
            confidence: match.confidence,
            box: box,
          ),
          features,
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
