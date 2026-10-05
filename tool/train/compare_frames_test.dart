// Compares the two digit readers on a whole recorded match, frame by frame:
//
//   SEQ_DIR=<dir of .pgm frames, in time order> FPS=1 \
//   flutter test tool/train/compare_frames_test.dart
//
// The reference score timeline is built as in label_sequence_test.dart
// (template reader + score validator over the whole match). Each reader
// then reads every frame where the score is settled; a frame counts as
// right when the board's whole score (points and sets) is read exactly.
// Each reader's readings also go through the app's validator, to count
// the score updates it would have sent that are not in the reference.

import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:scoreboard_detection/scoreboard_detection.dart';
import 'package:scoreboard_detection/src/vision/digit_reader.dart';
import 'package:scoreboard_detection/src/vision/gray_image.dart';

import 'steady_layouts.dart';

void main() {
  final env = Platform.environment;
  final dir = env['SEQ_DIR'];
  if (dir == null) return; // only when run as a tool

  test('compare readers on $dir', () {
    final fps = double.parse(env['FPS'] ?? '1');
    final files =
        Directory(dir)
            .listSync()
            .whereType<File>()
            .where((f) => f.path.endsWith('.pgm'))
            .toList()
          ..sort((a, b) => a.path.compareTo(b.path));
    DateTime at(int i) =>
        DateTime.utc(2000)
            .add(Duration(milliseconds: (i * 1000 / fps).round()));
    final boards = [
      for (final f in files) GrayImage.fromPgm(f.readAsBytesSync()),
    ];

    // Reads every frame with a steady layout per stretch of the match, as
    // the labelling tool does (in the app, the layout is fixed at setup).
    List<BoardScore?> readAll(DigitReader reader) {
      final readings = <int, List<TextObservation>>{};
      final found = <int, BoardLayout>{};
      for (var i = 0; i < boards.length; i++) {
        final r = reader.readAll(boards[i]);
        readings[i] = [for (final g in r.glyphs) g.observation];
        final layout = BoardLayout.detect(readings[i]!, r.aspectRatio);
        if (layout != null) found[i] = layout;
      }
      final layouts = steadyLayouts(found, boards.length, fps);
      return [
        for (var i = 0; i < boards.length; i++)
          layouts[i]?.read(readings[i]!).score,
      ];
    }

    List<ScoreEvent> events(List<BoardScore?> scores, ValidatorConfig config) {
      final validator = ScoreValidator(config: config);
      return [
        for (var i = 0; i < scores.length; i++)
          ?validator.add(
            BoardReading(
              capturedAt: at(i),
              score: scores[i],
              confidence: scores[i] == null ? 0 : 1,
            ),
          ),
      ];
    }

    final templates = DigitReader(useNetwork: false);
    final network = DigitReader();
    final sw = Stopwatch()..start();
    final byTemplates = readAll(templates);
    final templateTime = sw.elapsedMilliseconds;
    sw.reset();
    final byNetwork = readAll(network);
    final networkTime = sw.elapsedMilliseconds;

    // Reference timeline, settled frames only (as label_sequence_test).
    final reference = events(
      byTemplates,
      ValidatorConfig(
        confirmAfter: Duration.zero,
        confirmFrames: 3,
        correctionConfirmFrames: 5,
        syncFrames: 3,
        resyncAfter: const Duration(seconds: 8),
        maxFrameGap: Duration(milliseconds: (3000 / fps).round()),
      ),
    );
    final frameOf = {for (var i = 0; i < files.length; i++) at(i): i};
    BoardScore? settled(int i) {
      BoardScore? score;
      for (final e in reference) {
        final first = frameOf[e.timing.firstSeenAt] ?? 0;
        if ((i - first).abs() <= 2 * fps) return null; // around a change
        if (first <= i) score = e.score;
      }
      return score;
    }

    // Every frame's readings, for a closer look.
    final dump = StringBuffer('frame\tsettled\ttemplates\tnetwork\n');
    for (var i = 0; i < files.length; i++) {
      dump.writeln(
        '${files[i].path.split('/').last}\t${settled(i)}\t'
        '${byTemplates[i]}\t${byNetwork[i]}',
      );
    }
    if (env['DUMP'] case final path?) File(path).writeAsStringSync('$dump');

    final appConfig = ValidatorConfig(
      maxFrameGap: Duration(milliseconds: (3000 / fps).round()),
    );
    final known = {for (final e in reference) e.score};
    for (final (name, scores, ms) in [
      ('templates', byTemplates, templateTime),
      ('network', byNetwork, networkTime),
    ]) {
      var right = 0, wrong = 0, none = 0;
      for (var i = 0; i < scores.length; i++) {
        final truth = settled(i);
        if (truth == null) continue;
        final s = scores[i];
        if (s == null) {
          none++;
        } else if (s == truth || s == truth.mirrored()) {
          right++;
        } else {
          wrong++;
        }
      }
      final total = right + wrong + none;
      String pct(int n) => '${(100 * n / total).toStringAsFixed(2)}%';
      final sent = events(scores, appConfig);
      final unknown = sent
          .where(
            (e) =>
                !known.contains(e.score) && !known.contains(e.score.mirrored()),
          )
          .toList();
      for (final e in unknown) {
        final i = frameOf[e.timing.firstSeenAt] ?? 0;
        // ignore: avoid_print
        print(
          '  $name sent ${e.score} (${e.type.name}), first seen in '
          '${files[i].path.split('/').last}',
        );
      }
      // ignore: avoid_print
      print(
        '$name: $total settled frames: right ${pct(right)}, '
        'wrong ${pct(wrong)} ($wrong), not read ${pct(none)}; '
        '${sent.length} updates sent, ${unknown.length} never on the board '
        '${unknown.map((e) => e.score).take(10).toList()}; '
        '${(ms / boards.length).toStringAsFixed(1)} ms per frame',
      );
    }
    // ignore: avoid_print
    print('reference: ${reference.length} score changes');
  }, timeout: Timeout.none);
}
