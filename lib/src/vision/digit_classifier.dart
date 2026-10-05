import 'dart:convert';
import 'dart:math' as math;
import 'dart:typed_data';

import 'digit_templates.dart';
import 'glyphs.dart';

/// Template label for shapes that look like digits but are not: the "T" of
/// time-out cards.
const notADigit = 10;

/// A reference shape for one digit, or for [notADigit].
class DigitTemplate {
  const DigitTemplate(this.digit, this.features);

  final int digit;
  final GlyphFeatures features;

  /// Packed form used by the generated template file: digit, holes,
  /// aspect * 1000 (2 bytes), then the grid as bytes (coverage * 255).
  static const packedLength = 4 + glyphGridWidth * glyphGridHeight;

  void pack(BytesBuilder out) {
    final aspect = (features.aspect * 1000).round().clamp(0, 65535);
    out
      ..addByte(digit)
      ..addByte(features.holes)
      ..addByte(aspect >> 8)
      ..addByte(aspect & 0xFF)
      ..add([for (final v in features.grid) (v * 255).round().clamp(0, 255)]);
  }

  static List<DigitTemplate> unpackAll(Uint8List data) => [
    for (var o = 0; o + packedLength <= data.length; o += packedLength)
      DigitTemplate(
        data[o],
        GlyphFeatures(
          Float32List.fromList([
            for (var i = 0; i < glyphGridWidth * glyphGridHeight; i++)
              data[o + 4 + i] / 255,
          ]),
          ((data[o + 2] << 8) | data[o + 3]) / 1000,
          data[o + 1],
        ),
      ),
  ];
}

class DigitMatch {
  const DigitMatch(this.digit, this.distance, this.confidence);

  final int digit;

  /// Distance to the closest template of [digit] (0 = identical).
  final double distance;

  /// How clearly [digit] beats the next best digit, 0 to 1.
  final double confidence;
}

/// Recognizes single digit glyphs by comparing them with reference shapes
/// rendered from hundreds of fonts, plus shapes learned from the board
/// being read.
class DigitClassifier {
  DigitClassifier({
    List<DigitTemplate>? templates,
    this.maxDistance = 0.075,
    this.minConfidence = 0.45,
  }) : _builtIn = templates ?? _defaultTemplates;

  static final List<DigitTemplate> _defaultTemplates = DigitTemplate.unpackAll(
    base64Decode(builtInDigitTemplates),
  );

  final List<DigitTemplate> _builtIn;
  final _learned = <DigitTemplate>[];

  /// Glyphs further than this from every template are not digits. Real
  /// digits land around 0.01-0.07, even squashed by an angle; cards, words
  /// and "T"s are caught by other checks before distance matters.
  final double maxDistance;

  /// Glyphs that look about as much like two different digits are rejected,
  /// unless the shape matches a reference very closely (see [classify]).
  final double minConfidence;

  /// At most this many learned shapes are kept per digit.
  static const _learnedPerDigit = 6;

  int get learnedCount => _learned.length;

  /// Adds a glyph read from the board, now known to be [digit]. Shapes from
  /// the board's own font quickly become the best references.
  void learn(GlyphFeatures features, int digit) {
    final same = _learned.where((t) => t.digit == digit).toList();
    if (same.any((t) => _distance(features, t.features) < 0.01)) return;
    if (same.length >= _learnedPerDigit) _learned.remove(same.first);
    _learned.add(DigitTemplate(digit, features));
  }

  void forgetLearned() => _learned.clear();

  /// With [lenient], a looser match is accepted: for glyphs exactly where a
  /// counter is known to be, a digit is by far the likeliest thing to see,
  /// even when the angle makes it a poor match (a "1" a few pixels wide).
  DigitMatch? classify(GlyphFeatures glyph, {bool lenient = false}) {
    final best = List<double>.filled(notADigit + 1, double.infinity);
    for (final t in _builtIn) {
      final d = _distance(glyph, t.features);
      if (d < best[t.digit]) best[t.digit] = d;
    }
    for (final t in _learned) {
      // Learned shapes come from this very board: trust them a bit more.
      final d = _distance(glyph, t.features) * 0.8;
      if (d < best[t.digit]) best[t.digit] = d;
    }
    var first = 0;
    for (var i = 1; i < best.length; i++) {
      if (best[i] < best[first]) first = i;
    }
    // Closer to a "T" than to any digit: a time-out card.
    if (first == notADigit) return null;
    var second = first == 0 ? 1 : 0;
    for (var i = 0; i < best.length; i++) {
      if (i != first && best[i] < best[second]) second = i;
    }
    final d1 = best[first], d2 = best[second];
    if (d1 > maxDistance * (lenient ? 1.6 : 1)) return null;
    final confidence = d2 <= 0 ? 0.0 : (1 - d1 / d2).clamp(0.0, 1.0);
    // A very close match is trusted with a smaller lead over the next digit:
    // some fonts' 6 sits near their 5 and 8, yet matches its own reference
    // almost exactly. Cards and letters never match that closely.
    final closeMatch = d1 <= 0.04;
    if (confidence < (lenient || closeMatch ? 0.3 : minConfidence)) {
      return null;
    }
    return DigitMatch(first, d1, confidence);
  }

  /// Distance to the closest digit template, whatever the digit.
  double nearestDistance(GlyphFeatures glyph) {
    var best = double.infinity;
    for (final t in _builtIn) {
      if (t.digit == notADigit) continue;
      final d = _distance(glyph, t.features);
      if (d < best) best = d;
    }
    return best;
  }

  static double _distance(GlyphFeatures a, GlyphFeatures b) {
    final ga = a.grid, gb = b.grid;
    var sum = 0.0;
    for (var i = 0; i < ga.length; i++) {
      final d = ga[i] - gb[i];
      sum += d * d;
    }
    final aspect = math.log(a.aspect / b.aspect);
    return sum / ga.length +
        // Proportions matter little: boards filmed at an angle squash
        // digits sideways, and fonts range from condensed to wide.
        0.03 * aspect * aspect +
        0.06 * (a.holes - b.holes).abs();
  }
}
