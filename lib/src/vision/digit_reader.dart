import 'dart:ui' show Rect;

import '../recognition/glyph_grouping.dart';
import '../recognition/text_observation.dart';
import 'candidates.dart';
import 'digit_classifier.dart';
import 'digit_net.dart';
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
/// proportions are plausible for a digit, and identified by the trained
/// [DigitNets] (or, with `useNetwork: false`, by matching font templates
/// with [DigitClassifier]). No text recognition engine is involved, so it
/// works the same on every platform and reads isolated digits reliably.
class DigitReader {
  DigitReader({
    DigitClassifier? classifier,
    DigitNets? network,
    bool useNetwork = true,
  }) : classifier = classifier ?? DigitClassifier(),
       network = useNetwork ? network ?? DigitNets.bundled() : null;

  /// Template matcher: reads digits when there is no [network].
  final DigitClassifier classifier;

  final DigitNets? network;

  /// How sure the network must be of a digit: anywhere on the board, and
  /// where a counter is known to be.
  static const networkMinConfidence = 0.7;
  static const networkMinConfidenceAtCounter = 0.6;

  /// With [near], shapes for which it returns true (they sit where a
  /// counter is) are read leniently; with [onlyNear], the others are not
  /// read at all (while scanning, nothing else matters).
  DigitReading read(
    GrayImage board, {
    required bool brightInk,
    bool Function(Rect box)? near,
    bool onlyNear = false,
  }) {
    final w = board.width, h = board.height;
    final candidates = findCandidates(board, brightInk: brightInk);
    final glyphs = <ReadGlyph>[];
    for (final c in candidates) {
      final b = c.blob;
      final box = Rect.fromLTRB(
        b.left / w,
        b.top / h,
        (b.right + 1) / w,
        (b.bottom + 1) / h,
      );
      final lenient = near?.call(box) ?? false;
      if (onlyNear && !lenient) continue;
      final match = network == null
          ? classifier.classify(c.features, lenient: lenient)
          : _readWithNetwork(board, c, brightInk, lenient);
      if (match == null) continue;
      glyphs.add(
        ReadGlyph(
          TextObservation(
            text: '${match.digit}',
            confidence: match.confidence,
            box: box,
            brightInk: brightInk,
          ),
          c.features,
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

  DigitMatch? _readWithNetwork(
    GrayImage board,
    DigitCandidate candidate,
    bool brightInk,
    bool lenient,
  ) {
    final p = network!.probabilities(
      glyphPatch(board, candidate, brightInk: brightInk),
    );
    var best = 0;
    for (var k = 1; k < p.length; k++) {
      if (p[k] > p[best]) best = k;
    }
    final min = lenient ? networkMinConfidenceAtCounter : networkMinConfidence;
    if (best == DigitNets.notADigitClass || p[best] < min) return null;
    return DigitMatch(best, 1 - p[best], p[best]);
  }

  /// Reads both colour schemes and keeps the digits of each: boards mix
  /// them (white points on blue, red sets on white cards). Where the two
  /// disagree about the same spot, the bigger shape wins, or the clearer
  /// one if they are the same size.
  DigitReading readAll(
    GrayImage board, {
    bool Function(Rect box)? near,
    bool onlyNear = false,
  }) {
    final light = read(board, brightInk: true, near: near, onlyNear: onlyNear);
    final dark = read(board, brightInk: false, near: near, onlyNear: onlyNear);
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
