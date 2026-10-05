import 'dart:ffi' show Abi;
import 'dart:io' show Platform;
import 'dart:typed_data';

// The native API directly: the package's main library picks native or web
// with a conditional export, which the analyzer resolves to web.
import 'package:flutter_litert/native.dart';

import 'counter_crop.dart';

/// Classes of the counter reader: the numbers 0-39, then
/// [counterUnreadableClass] (hidden, burnt out, too blurred).
const counterClasses = 41;
const counterUnreadableClass = 40;

/// Bytes of one counter crop: [counterCropHeight] x [counterCropWidth]
/// pixels of Y, then of U, then of V (planes, row by row).
const counterCropBytes = 3 * counterCropHeight * counterCropWidth;

/// Reads whole counters (a number on its card) from crops around them.
///
/// Use it from one isolate: [load] there, call [probabilities] there, and
/// [close] there.
abstract class CounterModel {
  /// Prepares the model. Call once before [probabilities].
  Future<void> load();

  /// For each crop ([counterCropBytes] bytes, see `counterCrop`), the
  /// probabilities of the [counterClasses] classes.
  List<Float32List> probabilities(List<Uint8List> crops);

  /// Frees the model. It cannot be used afterwards.
  void close();
}

/// Where a [TfliteCounterModel] runs.
enum CounterModelBackend {
  /// Apple's GPU, through LiteRT's Metal delegate (iOS, Apple Silicon
  /// Macs).
  metal,

  /// An Android GPU, through LiteRT's GPU delegate (OpenCL).
  gpu,

  /// The CPU (XNNPACK).
  cpu,
}

/// A [CounterModel] that runs a LiteRT (TensorFlow Lite) model exported by
/// tool/train/export_tflite.py, with the GPU where there is one.
///
/// The model takes float32 `[B, 40, 80, 3]`: B crops, each row by row,
/// pixel by pixel, Y, U, V as raw byte values 0-255 (it normalises them
/// itself), and gives float32 `[B, 41]` probabilities. B is fixed in the
/// model (4 by default: every counter of a board in one call); more crops
/// take more calls, and unused rows of the last one are zeros.
///
/// LiteRT is reached through FFI, so this works in any isolate, including
/// a background one: no platform channel, no `rootBundle`. Load the model's
/// bytes on the main isolate (e.g. `rootBundle.load`) and send them to the
/// isolate that builds this model.
class TfliteCounterModel implements CounterModel {
  /// [modelBytes]: the .tflite file. With [useGpu], Metal on iOS (and
  /// Apple Silicon Macs) and the GPU delegate on Android, falling back to
  /// the CPU when the delegate cannot run the model; elsewhere the CPU.
  /// [gpuFp16] lets the GPU compute in half precision (faster, slightly
  /// different probabilities). [threads]: CPU threads.
  TfliteCounterModel.fromBytes(
    Uint8List modelBytes, {
    this.useGpu = true,
    this.gpuFp16 = false,
    this.threads = 2,
  }) : _modelBytes = modelBytes;

  final Uint8List _modelBytes;
  final bool useGpu;
  final bool gpuFp16;
  final int threads;

  Interpreter? _interpreter;
  Delegate? _delegate;
  GpuDelegateOptions? _metalOptions;
  GpuDelegateOptionsV2? _gpuOptions;
  late Float32List _input;
  late Float32List _output;
  var _batch = 0;
  var _backend = CounterModelBackend.cpu;

  /// Where the model runs (after [load]).
  CounterModelBackend get backend => _backend;

  /// Crops per call to the model (after [load]).
  int get batchSize => _batch;

  /// Time spent in the model by the last [probabilities] call.
  Duration get lastCallTime => _watch.elapsed;
  final _watch = Stopwatch();

  static CounterModelBackend? get _gpuHere {
    if (Platform.isIOS || Abi.current() == Abi.macosArm64) {
      return CounterModelBackend.metal;
    }
    if (Platform.isAndroid) return CounterModelBackend.gpu;
    return null;
  }

  @override
  Future<void> load() async {
    if (_interpreter != null) return;
    final gpu = useGpu ? _gpuHere : null;
    if (gpu != null) {
      try {
        _interpreter = _create(gpu);
      } catch (_) {
        // No such GPU or library here: the CPU, below.
      }
      if (_interpreter != null && !_interpreter!.hasActiveDelegate) {
        // The delegate refused the model and LiteRT retried on the CPU, with
        // default settings: build the CPU model properly instead.
        _interpreter!.close();
        _interpreter = null;
        _freeDelegate();
      }
    }
    _interpreter ??= _create(CounterModelBackend.cpu);
    final interpreter = _interpreter!;
    final input = interpreter.getInputTensor(0);
    final output = interpreter.getOutputTensor(0);
    final inShape = input.shape, outShape = output.shape;
    if (input.type != TensorType.float32 ||
        output.type != TensorType.float32 ||
        inShape.length != 4 ||
        inShape[1] != counterCropHeight ||
        inShape[2] != counterCropWidth ||
        inShape[3] != 3 ||
        outShape.length != 2 ||
        outShape[0] != inShape[0] ||
        outShape[1] != counterClasses) {
      close();
      throw ArgumentError(
        'Not a counter model: input ${input.type} $inShape, '
        'output ${output.type} $outShape '
        '(expected float32 [B, 40, 80, 3] -> float32 [B, 41])',
      );
    }
    _batch = inShape[0];
    _input = input.asFloat32View();
    _output = output.asFloat32View();
  }

  Interpreter _create(CounterModelBackend backend) {
    final options = InterpreterOptions();
    try {
      switch (backend) {
        case CounterModelBackend.metal:
          _metalOptions = GpuDelegateOptions(allowPrecisionLoss: gpuFp16);
          _delegate = GpuDelegate(options: _metalOptions);
        case CounterModelBackend.gpu:
          _gpuOptions = GpuDelegateOptionsV2(
            isPrecisionLossAllowed: gpuFp16,
            inferencePreference: TfLiteGpuInferenceUsage
                .TFLITE_GPU_INFERENCE_PREFERENCE_SUSTAINED_SPEED,
            // OpenCL only: OpenGL needs every call on the thread that made
            // the delegate, and a Dart isolate can move between threads.
            experimentalFlags: const [
              TfLiteGpuExperimentalFlags
                  .TFLITE_GPU_EXPERIMENTAL_FLAGS_ENABLE_QUANT,
              TfLiteGpuExperimentalFlags.TFLITE_GPU_EXPERIMENTAL_FLAGS_CL_ONLY,
            ],
          );
          _delegate = GpuDelegateV2(options: _gpuOptions);
        case CounterModelBackend.cpu:
          options.threads = threads;
          _delegate = XNNPackDelegate(
            options: XNNPackDelegateOptions(numThreads: threads),
          );
      }
      options.addDelegate(_delegate!);
      final interpreter = Interpreter.fromBuffer(_modelBytes, options: options);
      _backend = backend;
      return interpreter;
    } catch (_) {
      _freeDelegate();
      rethrow;
    } finally {
      options.delete(); // the interpreter keeps what it needs
    }
  }

  void _freeDelegate() {
    _delegate?.delete();
    _delegate = null;
    _metalOptions?.delete();
    _metalOptions = null;
    _gpuOptions?.delete();
    _gpuOptions = null;
  }

  @override
  List<Float32List> probabilities(List<Uint8List> crops) {
    final interpreter = _interpreter;
    if (interpreter == null) {
      throw StateError('TfliteCounterModel: call load() first');
    }
    const plane = counterCropHeight * counterCropWidth;
    final out = <Float32List>[];
    _watch.reset();
    for (var first = 0; first < crops.length; first += _batch) {
      final n = crops.length - first < _batch ? crops.length - first : _batch;
      final input = _input;
      for (var k = 0; k < n; k++) {
        final crop = crops[first + k];
        if (crop.length != counterCropBytes) {
          throw ArgumentError(
            'crop ${first + k}: ${crop.length} bytes, '
            'expected $counterCropBytes',
          );
        }
        // Planes (Y..., U..., V...) -> pixels (Y, U, V, Y, U, V, ...).
        var at = k * 3 * plane;
        for (var p = 0; p < plane; p++) {
          input[at] = crop[p].toDouble();
          input[at + 1] = crop[plane + p].toDouble();
          input[at + 2] = crop[2 * plane + p].toDouble();
          at += 3;
        }
      }
      if (n < _batch) input.fillRange(n * 3 * plane, _batch * 3 * plane, 0);
      _watch.start();
      interpreter.invoke();
      _watch.stop();
      for (var k = 0; k < n; k++) {
        out.add(
          Float32List.fromList(
            Float32List.sublistView(
              _output,
              k * counterClasses,
              (k + 1) * counterClasses,
            ),
          ),
        );
      }
    }
    return out;
  }

  @override
  void close() {
    final interpreter = _interpreter;
    _interpreter = null;
    if (interpreter != null && !interpreter.isDeleted) interpreter.close();
    _freeDelegate(); // after the interpreter that used it
  }
}
