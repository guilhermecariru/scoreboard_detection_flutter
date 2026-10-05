// Labels digit shapes in a time-ordered sequence of straightened boards
// (a video), for training the digit network. Run as a test, so it can use
// the app's code:
//
//   SEQ_DIR=<dir of .pgm frames, named in time order> FPS=1 SOURCE=<name> \
//   OUT=<out prefix> flutter test tool/train/label_sequence_test.dart
//
// Pass 1 reads every frame with the app's reader and runs the app's score
// validator over time: the confirmed score timeline. Pass 2 labels every
// candidate shape of every frame whose score is known from the readings
// around it, including frames the reader itself got wrong; frames near a
// change are skipped, so a card being flipped is never labelled. Only digits are
// labelled, plus shapes of the other colour scheme lying over a labelled
// digit (its card, or a strip of it): elsewhere, real video gives no sure
// "not a digit", since digits can sit outside the counters (another board,
// a re-framed outline).
//
// Writes <OUT>.f32 (patches, as tool/export_candidates.dart) and <OUT>.tsv:
// source, frame, label (0-9, 10 = not a digit), brightInk, left, top, w, h,
// and the template classifier's reading, strict and lenient (as
// tool/export_candidates.dart).

import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui';

import 'package:flutter_test/flutter_test.dart';
import 'package:scoreboard_detection/scoreboard_detection.dart';
import 'package:scoreboard_detection/src/vision/candidates.dart';
import 'package:scoreboard_detection/src/vision/counter_crop.dart';
import 'package:scoreboard_detection/src/vision/digit_reader.dart';
import 'package:scoreboard_detection/src/vision/gray_image.dart';

import '../../export_candidates.dart' show templateRead;
import '../steady_layouts.dart';

// Kriegel harvest variant of tool/train/label_sequence_test.dart: the same,
// except that a counter's crop (OUT.counters.*) is only written when the
// counter is in view: in the counter's own colour scheme, its slot holds as
// many digit-like shapes as the number has digits (as for the digit
// patches below). Without this, frames where a player stands in front of
// the board give crops of a shirt labelled with the score.

void main() {
  final env = Platform.environment;
  final dir = env['SEQ_DIR'];
  if (dir == null) return; // only when run as a tool

  test('label ${env['SOURCE']}', () {
    final fps = double.parse(env['FPS'] ?? '1');
    final source = env['SOURCE'] ?? 'video';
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

    // A frame's number: the one in its file name (f_<n>.pgm), else its
    // place in the sequence.
    int frameNumber(int i) =>
        int.tryParse(
          RegExp(r'(\d+)').firstMatch(files[i].uri.pathSegments.last)?[1] ?? '',
        ) ??
        i;

    // Pass 1: the confirmed score timeline, read with the font templates:
    // labels must never come from the network they will train.
    final reader = DigitReader(useNetwork: false);
    final validator = ScoreValidator(
      config: ValidatorConfig(
        confirmAfter: Duration.zero,
        confirmFrames: 3,
        correctionConfirmFrames: 5,
        syncFrames: 3,
        resyncAfter: const Duration(seconds: 8),
        maxFrameGap: Duration(milliseconds: (3000 / fps).round()),
      ),
    );
    // The board's layout, frame by frame. A single frame can mislead (a
    // player hides one points card, and the two set cards pass for the
    // points), so each frame uses the layout found most often within a
    // minute either way, the one with set counters if it is common at all.
    final readings = <int, List<TextObservation>>{};
    // READERS=both: a reading counts only when the digit network reads the
    // same score as the templates (catches a template that keeps misreading
    // one board's font, which no time check can).
    final both = env['READERS'] == 'both';
    final second = both ? DigitReader() : null;
    final secondReadings = <int, List<TextObservation>>{};
    final found = <int, BoardLayout>{};
    for (var i = 0; i < files.length; i++) {
      final board = GrayImage.fromPgm(files[i].readAsBytesSync());
      final r = reader.readAll(board);
      readings[i] = [for (final g in r.glyphs) g.observation];
      if (second != null) {
        secondReadings[i] = [
          for (final g in second.readAll(board).glyphs) g.observation,
        ];
      }
      final layout = BoardLayout.detect(readings[i]!, r.aspectRatio);
      if (layout != null) found[i] = layout;
    }
    // LAYOUT=fixed: one layout for the whole video (the one found most
    // often), for a camera that does not move: small boards are read too
    // rarely to find their layout minute by minute.
    final layouts = env['LAYOUT'] == 'fixed'
        ? steadyLayouts(found, files.length, files.length.toDouble())
        : steadyLayouts(found, files.length, fps);

    final events = <ScoreEvent>[];
    final raw = <int, BoardScore>{}; // what the reader saw, frame by frame
    for (var i = 0; i < files.length; i++) {
      final layout = layouts[i];
      if (layout == null) continue;
      final reading = layout.read(readings[i]!);
      final agrees =
          !both ||
          layout.read(secondReadings[i] ?? const []).score == reading.score;
      if (reading.score != null && agrees) raw[i] = reading.score!;
      final event = validator.add(
        BoardReading(
          capturedAt: at(i),
          score: reading.score,
          confidence: reading.confidence,
        ),
      );
      if (event != null) events.add(event);
    }

    // A frame's score is taken as known when the board was read with that
    // same score twice just before it and twice just after it (within 8 s
    // each way), whatever was read in the frame itself: the score cannot
    // change and change back in between. So frames the reader got wrong or
    // could not read are labelled too, but never a frame near a change, and
    // never with a score the validator still holds after a cut in an edited
    // video skipped ahead.
    final reach = (8 * fps).ceil();
    BoardScore? Function(int i)? overlayScore;
    BoardScore? stableScore(int i) {
      final before = <BoardScore>[], after = <BoardScore>[];
      for (var j = i - 1; j >= 0 && j >= i - reach && before.length < 2; j--) {
        if (raw[j] != null) before.add(raw[j]!);
      }
      for (
        var j = i + 1;
        j < files.length && j <= i + reach && after.length < 2;
        j++
      ) {
        if (raw[j] != null) after.add(raw[j]!);
      }
      if (before.length < 2 || after.length < 2) return null;
      final score = before.first;
      return [...before, ...after].every((s) => s == score) ? score : null;
    }

    // OVERLAY=<tsv>: the score from an independent record instead (a
    // stream's score graphics, or score text burned into the video), one
    // row per frame: frame number (the number in the frame's file name,
    // f_<n>.pgm), player A points, player B points, A sets, B sets (sets
    // may be empty). The record does not say which player is on
    // which side of the board, and the sides swap between games, so each
    // game's orientation is the one the reader agrees with most. Frames
    // within LAG seconds (default 5) of a change on the record are skipped:
    // the record and the cards are not changed at the same moment.
    final overlayPath = env['OVERLAY'];
    if (overlayPath != null) {
      final byNumber = <int, (int, int, int?, int?)>{};
      // Kriegel variant: an optional 6th column splits a game into parts
      // that get their own orientation (the deciding game, where the
      // players change ends at 5 points).
      final groupByNumber = <int, int?>{};
      for (final line in File(overlayPath).readAsLinesSync()) {
        final c = line.split('\t');
        if (c.length < 3) continue;
        final f = int.tryParse(c[0]), a = int.tryParse(c[1]);
        final b = int.tryParse(c[2]);
        if (f == null || a == null || b == null) continue;
        byNumber[f] = (
          a,
          b,
          c.length > 3 ? int.tryParse(c[3]) : null,
          c.length > 4 ? int.tryParse(c[4]) : null,
        );
        groupByNumber[f] = c.length > 5 ? int.tryParse(c[5]) : null;
      }
      // Keyed by frame index from here on.
      final record = <int, (int, int, int?, int?)>{};
      final group = <int, int?>{};
      for (var i = 0; i < files.length; i++) {
        final r = byNumber[frameNumber(i)];
        if (r != null) record[i] = r;
        group[i] = groupByNumber[frameNumber(i)];
      }
      final lag = (double.parse(env['LAG'] ?? '5') * fps).ceil();
      BoardScore asBoard((int, int, int?, int?) r, {required bool swap}) {
        final (a, b, sa, sb) = r;
        final sets = sa != null && sb != null;
        return swap
            ? BoardScore(
                leftPoints: b,
                rightPoints: a,
                leftSets: sets ? sb : null,
                rightSets: sets ? sa : null,
              )
            : BoardScore(
                leftPoints: a,
                rightPoints: b,
                leftSets: sets ? sa : null,
                rightSets: sets ? sb : null,
              );
      }

      bool samePoints(BoardScore? read, BoardScore want) =>
          read != null &&
          read.leftPoints == want.leftPoints &&
          read.rightPoints == want.rightPoints;
      // Votes per game (a stretch with the same sets on the record).
      final votes = <(int?, int?, int?), (int, int)>{};
      for (final MapEntry(key: j, value: r) in record.entries) {
        final read = raw[j];
        if (read == null) continue;
        final (s0, s1) = votes[(r.$3, r.$4, group[j])] ?? (0, 0);
        votes[(r.$3, r.$4, group[j])] = (
          s0 + (samePoints(read, asBoard(r, swap: false)) ? 1 : 0),
          s1 + (samePoints(read, asBoard(r, swap: true)) ? 1 : 0),
        );
      }
      final orientation = <int, bool>{};
      for (final MapEntry(key: i, value: r) in record.entries) {
        final (straight, swapped) = votes[(r.$3, r.$4, group[i])] ?? (0, 0);
        // Kriegel variant: a clear majority only.
        final most = math.max(straight, swapped);
        final least = math.min(straight, swapped);
        if (most >= 2 && most >= 3 * least) {
          orientation[i] = swapped > straight;
        }
      }
      // ignore: avoid_print
      print(
        'record: ${record.length} frames, layouts found in ${found.length}, '
        'read in ${raw.length}, orientation known for ${orientation.length}',
      );
      overlayScore = (int i) {
        final r = record[i], swap = orientation[i];
        if (r == null || swap == null) return null;
        for (var j = i - lag; j <= i + lag; j++) {
          if (record[j] != null && record[j] != r) return null;
        }
        return asBoard(r, swap: swap);
      };
    }

    // Pass 2: label every candidate.
    final patches = File('${env['OUT']}.f32').openSync(mode: FileMode.write);
    // Whole counters, cut where the layout puts them (the counter reader's
    // input), with their values: <OUT>.counters.u8 and .counters.tsv.
    final counterCrops = File('${env['OUT']}.counters.u8')
        .openSync(mode: FileMode.write);
    final counterRows = StringBuffer();
    final rows = StringBuffer();
    final counts = List<int>.filled(11, 0);
    for (var i = 0; i < files.length; i++) {
      final layout = layouts[i];
      final score = overlayScore != null ? overlayScore(i) : stableScore(i);
      if (layout == null || score == null) continue;
      // Without set counters on both, only the points are labelled.
      final board = GrayImage.fromPgm(files[i].readAsBytesSync());
      final w = board.width.toDouble(), h = board.height.toDouble();
      final values = {
        layout.leftPoints: score.leftPoints,
        layout.rightPoints: score.rightPoints,
        if (layout.hasSets && score.hasSets) ...{
          layout.leftSets!: score.leftSets!,
          layout.rightSets!: score.rightSets!,
        },
      };
      // Shapes per slot, per colour scheme (for the in-view check).
      final shapesBySlot = <bool, Map<LayoutSlot, List<DigitCandidate>>>{};
      final candidates = {
        for (final brightInk in [true, false])
          brightInk: findCandidates(board, brightInk: brightInk),
      };
      for (final brightInk in [true, false]) {
        final bySlot = shapesBySlot[brightInk] = {};
        for (final c in candidates[brightInk]!) {
          final b = c.blob;
          final slot = layout.slotFor(
            TextObservation(
              text: '0',
              confidence: 1,
              box: Rect.fromLTRB(
                b.left / w,
                b.top / h,
                (b.right + 1) / w,
                (b.bottom + 1) / h,
              ),
              brightInk: brightInk,
            ),
          );
          if (slot != null) bySlot.putIfAbsent(slot, () => []).add(c);
        }
      }
      bool inView(LayoutSlot slot, int value) {
        final found =
            shapesBySlot[slot.brightInk ?? layout.brightInk]![slot] ?? [];
        if (found.length != '$value'.length) return false;
        return !found.any(
          (c) =>
              reader.classifier.classify(c.features, lenient: true) == null &&
              reader.classifier.nearestDistance(c.features) > 0.15,
        );
      }

      for (final MapEntry(key: slot, value: value) in values.entries) {
        if (!inView(slot, value)) continue;
        counterCrops.writeFromSync(
          counterCrop(
            board,
            slot.center.dx * w,
            slot.center.dy * h,
            slot.height * h,
          ),
        );
        final role = slot == layout.leftPoints || slot == layout.rightPoints
            ? 'points'
            : 'sets';
        // Where the counter is (fractions of the board), to cut it again
        // in colour from the video: centre x, centre y, digit height.
        counterRows.writeln(
          [
            source,
            frameNumber(i),
            role,
            value,
            slot.center.dx.toStringAsFixed(4),
            slot.center.dy.toStringAsFixed(4),
            slot.height.toStringAsFixed(4),
          ].join('\t'),
        );
      }
      void write(DigitCandidate c, bool brightInk, int label) {
        final b = c.blob;
        final patch = glyphPatch(board, c, brightInk: brightInk);
        patches.writeFromSync(Uint8List.sublistView(patch));
        rows.writeln(
          [
            source,
            i,
            label,
            brightInk ? 1 : 0,
            b.left,
            b.top,
            b.width,
            b.height,
            templateRead(reader.classifier, c.features, lenient: false),
            templateRead(reader.classifier, c.features, lenient: true),
          ].join('\t'),
        );
        counts[label]++;
      }

      final digits = <bool, List<DigitCandidate>>{true: [], false: []};
      for (final brightInk in [true, false]) {
        final bySlot = <LayoutSlot, List<DigitCandidate>>{};
        for (final c in candidates[brightInk]!) {
          final b = c.blob;
          final o = TextObservation(
            text: '0',
            confidence: 1,
            box: Rect.fromLTRB(
              b.left / w,
              b.top / h,
              (b.right + 1) / w,
              (b.bottom + 1) / h,
            ),
            brightInk: brightInk,
          );
          final slot = layout.slotFor(o);
          if (slot != null) {
            bySlot.putIfAbsent(slot, () => []).add(c);
          }
        }
        for (final MapEntry(key: slot, value: value) in values.entries) {
          final found = (bySlot[slot] ?? [])
            ..sort((a, b) => a.blob.left.compareTo(b.blob.left));
          final text = '$value';
          if (found.length != text.length) continue; // ambiguous: skip
          final templates = reader.classifier;
          if (found.any(
            (c) =>
                templates.classify(c.features, lenient: true) == null &&
                templates.nearestDistance(c.features) > 0.15,
          )) {
            continue; // something in front of the card, not a digit
          }
          for (var k = 0; k < found.length; k++) {
            write(found[k], brightInk, int.parse(text[k]));
            digits[brightInk]!.add(found[k]);
          }
        }
      }
      // A shape of the other colour scheme over a known digit is its card
      // (or a strip of it): a sure "not a digit".
      for (final brightInk in [true, false]) {
        for (final c in candidates[brightInk]!) {
          final a = c.blob;
          final overDigit = digits[!brightInk]!.any((d) {
            final b = d.blob;
            final ix =
                math.min(a.right, b.right) - math.max(a.left, b.left) + 1;
            final iy =
                math.min(a.bottom, b.bottom) - math.max(a.top, b.top) + 1;
            return ix > 0 && iy > 0 && ix * iy > 0.3 * b.width * b.height;
          });
          if (overDigit) write(c, brightInk, 10);
        }
      }
    }
    patches.closeSync();
    counterCrops.closeSync();
    File('${env['OUT']}.counters.tsv').writeAsStringSync('$counterRows');
    File('${env['OUT']}.tsv').writeAsStringSync(rows.toString());
    File('${env['OUT']}.events.txt').writeAsStringSync(
      events
          .map(
            (e) =>
                '${e.timing.estimatedChangeAt.difference(DateTime.utc(2000)).inSeconds}s ${e.type.name} ${e.score}',
          )
          .join('\n'),
    );
    // ignore: avoid_print
    print(
      '$source: ${files.length} frames, ${events.length} score changes, '
      'labels per class 0-9 + not-digit: $counts',
    );
  }, timeout: Timeout.none);
}
