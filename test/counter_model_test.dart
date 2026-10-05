import 'dart:convert';
import 'dart:io';
import 'dart:isolate';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:scoreboard_detection/src/vision/counter_model.dart';

/// A tiny counter network (RepVGG width 2, float16 weights) exported by
/// tool/train/export_tflite.py, with crops and the probabilities LiteRT's
/// Python interpreter gave for them (`--golden`):
///
///     .ml/tflite-venv/bin/python tool/train/export_tflite.py \
///       .ml/counters/tflite_fixture_w2.pt test/fixtures/counter_net_w2.tflite \
///       --golden test/fixtures/counter_net_w2.json
///
/// Runs LiteRT's macOS library bundled with flutter_litert, on the CPU.
void main() {
  final modelBytes = File('test/fixtures/counter_net_w2.tflite')
      .readAsBytesSync();
  final golden = jsonDecode(
    File('test/fixtures/counter_net_w2.json').readAsStringSync(),
  ) as Map<String, dynamic>;
  final crops = [
    for (final c in golden['crops'] as List) base64.decode(c as String),
  ];
  final expected = [
    for (final row in golden['probabilities'] as List)
      [for (final v in row as List) (v as num).toDouble()],
  ];

  void expectClose(List<Float32List> got, List<List<double>> want) {
    expect(got.length, want.length);
    for (var i = 0; i < got.length; i++) {
      expect(got[i].length, counterClasses);
      for (var k = 0; k < counterClasses; k++) {
        expect(
          got[i][k],
          closeTo(want[i][k], 1e-4),
          reason: 'crop $i, class $k',
        );
      }
    }
  }

  late TfliteCounterModel model;
  setUpAll(() async {
    model = TfliteCounterModel.fromBytes(modelBytes, useGpu: false);
    await model.load();
  });
  tearDownAll(() => model.close());

  test('reads the batch size and runs on the CPU when asked', () {
    expect(model.batchSize, 4);
    expect(model.backend, CounterModelBackend.cpu);
  });

  test('gives the probabilities Python gave', () {
    expect(crops, hasLength(8));
    final got = model.probabilities(crops);
    expectClose(got, expected);
    for (final p in got) {
      expect(p.fold<double>(0, (a, b) => a + b), closeTo(1, 1e-4));
    }
    // The fixture is only a useful check if the crops read differently.
    final answers = {for (final p in got) _argmax(p)};
    expect(answers.length, greaterThan(2));
  });

  test('pads a part-filled batch without changing the answers', () {
    expectClose(
      model.probabilities(crops.sublist(0, 5)),
      expected.sublist(0, 5),
    );
    expectClose(model.probabilities([crops[6]]), [expected[6]]);
    expect(model.probabilities(const []), isEmpty);
  });

  test('rejects crops of the wrong size', () {
    expect(
      () => model.probabilities([Uint8List(counterCropBytes - 1)]),
      throwsArgumentError,
    );
  });

  test('fails to load bytes that are not a model', () async {
    final bad = TfliteCounterModel.fromBytes(Uint8List(16));
    await expectLater(bad.load(), throwsA(anything));
  });

  test('runs in a background isolate given the model bytes', () async {
    final got = await Isolate.run(() async {
      final m = TfliteCounterModel.fromBytes(
        modelBytes,
        useGpu: false,
        threads: 2,
      );
      await m.load();
      try {
        return m.probabilities(crops);
      } finally {
        m.close();
      }
    });
    expectClose(got, expected);
  });

  // The same Metal delegate as on iOS, where the Mac has an Apple GPU.
  test('gives the same probabilities on the GPU', () async {
    final gpu = TfliteCounterModel.fromBytes(modelBytes);
    await gpu.load();
    try {
      if (gpu.backend != CounterModelBackend.metal) {
        markTestSkipped('no Metal delegate here (${gpu.backend})');
        return;
      }
      expectClose(gpu.probabilities(crops), expected);
    } finally {
      gpu.close();
    }
  });
}

int _argmax(Float32List p) {
  var best = 0;
  for (var k = 1; k < p.length; k++) {
    if (p[k] > p[best]) best = k;
  }
  return best;
}
