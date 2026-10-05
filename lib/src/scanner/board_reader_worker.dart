import 'dart:async';
import 'dart:isolate';
import 'dart:typed_data';
import 'dart:ui';

import '../recognition/board_layout.dart';
import '../recognition/luma_crop.dart';
import '../vision/counter_crop.dart';
import '../vision/counter_model.dart';
import '../vision/counter_net.dart';
import '../vision/digit_reader.dart';
import '../vision/glyphs.dart';
import '../vision/gray_image.dart';
import '../vision/warp.dart';

/// What to read in one frame: the board's part of the camera frame and
/// where its corners are.
class BoardReadRequest {
  const BoardReadRequest({
    required this.crop,
    required this.corners,
    required this.camera,
    this.chroma,
    this.layout,
  });

  final LumaCrop crop;

  /// The colour of the same part of the frame, when the source has it:
  /// the board is then also straightened in colour
  /// ([BoardReadResult.colour]).
  final ChromaCrop? chroma;
  final List<Offset> corners;
  final CameraIntrinsics camera;

  /// While scanning: the board's known layout. Only its colour schemes are
  /// read, and only shapes where a counter is.
  final BoardLayout? layout;
}

class BoardReadResult {
  const BoardReadResult(
    this.board,
    this.digits,
    this.time, {
    this.colour,
    this.counters,
    this.counterCrops,
    this.washedOut = 0,
  });

  /// While scanning with a counter reader: for each of the layout's
  /// counters ([BoardLayout.slots] order), the probabilities of 0-39 and of
  /// "cannot be read" (index [CounterNet.unreadable]).
  final List<Float32List>? counters;

  /// The crops [counters] were read from ([counterCropYuv] layout).
  final List<Uint8List>? counterCrops;

  /// How many of [counters] glare had washed out ([washedOut]): those are
  /// given as "cannot read".
  final int washedOut;

  /// The straightened board.
  final GrayImage board;

  /// The straightened board in colour, when the request had
  /// [BoardReadRequest.chroma]. Its brightness is [board].
  final YuvBoard? colour;
  final DigitReading digits;

  /// Time spent straightening and reading.
  final Duration time;
}

/// Straightens and reads boards on a background isolate, so reading never
/// holds up the camera preview or the user dragging the outline.
class BoardReaderWorker {
  BoardReaderWorker._(this._isolate, this._toWorker, this._replies);

  /// [counterModel]: the counter reader, a TensorFlow Lite model
  /// (tool/train/export_tflite.py; run on the GPU where there is one) or
  /// the same network for [CounterNet] (tool/train/export_counter_net.py;
  /// plain Dart, slower). With it, scanning reads whole counters
  /// ([BoardReadResult.counters]) instead of single digits.
  static Future<BoardReaderWorker> start({
    bool useNetwork = true,
    Uint8List? counterModel,
  }) async {
    final replies = ReceivePort();
    final isolate = await Isolate.spawn(_main, (
      replies.sendPort,
      useNetwork,
      counterModel == null
          ? null
          : TransferableTypedData.fromList([counterModel]),
    ), debugName: 'scoreboard reader');
    final messages = replies.asBroadcastStream();
    final toWorker = await messages.first as SendPort;
    final worker = BoardReaderWorker._(isolate, toWorker, replies);
    messages.listen(worker._onReply);
    return worker;
  }

  final Isolate _isolate;
  final SendPort _toWorker;
  final ReceivePort _replies;
  final _pending = <int, Completer<BoardReadResult>>{};
  var _nextId = 0;

  Future<BoardReadResult> read(BoardReadRequest request) {
    final id = _nextId++;
    final done = _pending[id] = Completer<BoardReadResult>();
    _toWorker.send((id, request));
    return done.future;
  }

  /// Teaches the template reader the board's own font (a confirmed score
  /// tells which digit each shape is). The network does not need it.
  void learn(GlyphFeatures features, int digit) =>
      _toWorker.send(_Learn(features, digit));

  void dispose() {
    _toWorker.send(null);
    _replies.close();
    _isolate.kill(priority: Isolate.beforeNextEvent);
    for (final p in _pending.values) {
      p.completeError(StateError('reader stopped'));
    }
    _pending.clear();
  }

  void _onReply(Object? message) {
    if (message case (int id, Object result)) {
      final done = _pending.remove(id);
      if (done == null) return;
      if (result is BoardReadResult) {
        done.complete(result);
      } else {
        done.completeError(StateError('$result'));
      }
    }
  }

  static Future<void> _main(
    (SendPort, bool, TransferableTypedData?) args,
  ) async {
    final (replies, useNetwork, weights) = args;
    final reader = DigitReader(useNetwork: useNetwork);
    final counters = await _loadCounterModel(
      weights?.materialize().asUint8List(),
    );
    final requests = ReceivePort();
    replies.send(requests.sendPort);
    requests.listen((message) {
      switch (message) {
        case (int id, BoardReadRequest r):
          try {
            replies.send((id, _read(reader, counters, r)));
          } catch (e) {
            replies.send((id, '$e'));
          }
        case _Learn(:final features, :final digit):
          reader.classifier.learn(features, digit);
        case null:
          counters?.close();
          requests.close();
      }
    });
  }

  /// A TensorFlow Lite model if [bytes] is one ("TFL3" at byte 4), else
  /// weights for [CounterNet]. If TensorFlow Lite cannot be loaded, the
  /// scanner reads digits as before.
  static Future<CounterModel?> _loadCounterModel(Uint8List? bytes) async {
    if (bytes == null) return null;
    final tflite =
        bytes.length > 8 && String.fromCharCodes(bytes.sublist(4, 8)) == 'TFL3';
    try {
      final model = tflite
          ? TfliteCounterModel.fromBytes(bytes)
          : CounterNet.fromBytes(bytes);
      await model.load();
      return model;
    } catch (_) {
      return null;
    }
  }

  static BoardReadResult _read(
    DigitReader reader,
    CounterModel? counters,
    BoardReadRequest r,
  ) {
    final watch = Stopwatch()..start();
    final chroma = r.chroma;
    final colour = chroma == null
        ? null
        : warpBoardYuv(r.crop, chroma, r.corners, camera: r.camera);
    // The colour board's brightness is exactly warpBoard's.
    final board = colour?.y ?? warpBoard(r.crop, r.corners, camera: r.camera);
    final layout = r.layout;
    if (layout != null && counters != null) {
      // Each counter's crop, where the layout puts it: in colour when the
      // frame has it, else brightness with neutral colour (the reader is
      // trained for both).
      final w = board.width.toDouble(), h = board.height.toDouble();
      final crops = <Uint8List>[];
      for (final slot in layout.slots) {
        final cx = slot.center.dx * w, cy = slot.center.dy * h;
        crops.add(
          colour != null
              ? counterCropYuv(colour, cx, cy, slot.height * h)
              : _greyCrop(board, cx, cy, slot.height * h),
        );
      }
      final read = counters.probabilities(crops);
      // A counter glare has washed out says nothing, whatever the reader
      // makes of it.
      var washed = 0;
      for (var i = 0; i < crops.length; i++) {
        if (washedOut(crops[i])) {
          washed++;
          read[i] = Float32List(read[i].length)
            ..[CounterNet.unreadable] = 1;
        }
      }
      return BoardReadResult(
        board,
        const DigitReading(numbers: [], glyphs: [], aspectRatio: 1),
        watch.elapsed,
        colour: colour,
        counters: read,
        counterCrops: crops,
        washedOut: washed,
      );
    }
    final DigitReading digits;
    if (layout == null) {
      // Unknown board: every counter may use either scheme.
      digits = reader.readAll(board);
    } else {
      // Only the colour schemes this board's counters use, and only the
      // shapes where its counters are.
      final schemes = layout.polarities;
      digits = schemes.length == 1
          ? reader.read(
              board,
              brightInk: schemes.single,
              near: layout.isAtCounter,
              onlyNear: true,
            )
          : reader.readAll(board, near: layout.isAtCounter, onlyNear: true);
    }
    return BoardReadResult(board, digits, watch.elapsed, colour: colour);
  }
}

Uint8List _greyCrop(GrayImage board, double cx, double cy, double h) {
  const n = counterCropHeight * counterCropWidth;
  final out = Uint8List(3 * n)..fillRange(n, 3 * n, 128);
  out.setRange(0, n, counterCrop(board, cx, cy, h));
  return out;
}

class _Learn {
  const _Learn(this.features, this.digit);

  final GlyphFeatures features;
  final int digit;
}
