// Exports the digit-network input for every candidate shape of a set of
// straightened board images, using exactly the app's candidate finder.
//
//   dart tool/export_candidates.dart <list.txt> <out prefix>
//
// <list.txt> has one PGM path per line. Writes:
// - <out prefix>.f32: float32 patches, 2 x patchSize x patchSize each
// - <out prefix>.tsv: one row per patch: image index, brightInk (1/0),
//   left, top, width, height (pixels), image width, image height, and what
//   the template classifier reads (the digit, or -1 for nothing), strictly
//   and leniently, to compare readers on the same shapes

import 'dart:io';
import 'dart:typed_data';

import 'package:scoreboard_detection/src/vision/candidates.dart';
import 'package:scoreboard_detection/src/vision/digit_classifier.dart';
import 'package:scoreboard_detection/src/vision/glyphs.dart';
import 'package:scoreboard_detection/src/vision/gray_image.dart';

void main(List<String> args) {
  final paths = File(args[0])
      .readAsLinesSync()
      .map((l) => l.trim())
      .where((l) => l.isNotEmpty)
      .toList();
  final patches = File('${args[1]}.f32').openSync(mode: FileMode.write);
  final rows = StringBuffer();
  final templates = DigitClassifier();
  var count = 0;
  for (var i = 0; i < paths.length; i++) {
    final board = GrayImage.fromPgm(File(paths[i]).readAsBytesSync());
    for (final brightInk in [true, false]) {
      for (final c in findCandidates(board, brightInk: brightInk)) {
        final b = c.blob;
        final patch = glyphPatch(board, c, brightInk: brightInk);
        patches.writeFromSync(Uint8List.sublistView(patch));
        rows.writeln(
          [
            i,
            brightInk ? 1 : 0,
            b.left,
            b.top,
            b.width,
            b.height,
            board.width,
            board.height,
            templateRead(templates, c.features, lenient: false),
            templateRead(templates, c.features, lenient: true),
          ].join('\t'),
        );
        count++;
      }
    }
  }
  patches.closeSync();
  File('${args[1]}.tsv').writeAsStringSync(rows.toString());
  stdout.writeln('${paths.length} images, $count candidate patches');
}

/// The template classifier's reading of a shape: the digit, or -1 when it
/// matches nothing well enough (the app then ignores the shape).
int templateRead(
  DigitClassifier templates,
  GlyphFeatures features, {
  required bool lenient,
}) => templates.classify(features, lenient: lenient)?.digit ?? -1;
