import 'dart:math' as math;
import 'dart:typed_data';

import 'counter_crop.dart';
import 'counter_model.dart';

/// The counter reader in plain Dart (tool/train/train_counters.py,
/// CounterNet with its RepVGG branches folded): reads a whole counter from
/// a [counterCropYuv] crop as one of 0-39 or [unreadable].
///
/// The phone runs the same network through TensorFlow Lite; this copy runs
/// anywhere (tests, the replay tools on a computer) and is the fallback
/// when TensorFlow Lite cannot be loaded.
///
/// Weights come from tool/train/export_counter_net.py: a little-endian
/// header of int32 values (magic 0x434e5452, width, input channels) and
/// then 16-bit floats in the order the layers are listed in [_layers].
class CounterNet implements CounterModel {
  CounterNet._(this.width, this.channels, this._convs, this._dense);

  factory CounterNet.fromBytes(Uint8List bytes) {
    final header = ByteData.sublistView(bytes, 0, 12);
    if (header.getInt32(0, Endian.little) != _magic) {
      throw ArgumentError('not a counter network');
    }
    final width = header.getInt32(4, Endian.little);
    final channels = header.getInt32(8, Endian.little);
    final values = _halfFloats(Uint8List.sublistView(bytes, 12));
    var at = 0;
    Float32List take(int n) => Float32List.sublistView(values, at, at += n);
    final convs = <_Layer>[];
    var cin = channels;
    for (final cout in [
      for (final c in _stageWidths(width)) ...[c, c],
    ]) {
      convs.add(_Layer(cin, cout, take(cout * cin * 9), take(cout))..pack());
      cin = cout;
    }
    // The first dense layer reads the last stage channels-first in
    // training ([c][y][x]); here it is channels-last ([y][x][c]).
    final last = cin, flat = last * _lastH * _lastW;
    final trained = take(256 * flat);
    final reordered = Float32List(256 * flat);
    for (var o = 0; o < 256; o++) {
      for (var c = 0; c < last; c++) {
        for (var i = 0; i < _lastH * _lastW; i++) {
          reordered[o * flat + i * last + c] =
              trained[o * flat + c * _lastH * _lastW + i];
        }
      }
    }
    final dense = [
      _Layer(flat, 256, reordered, take(256)),
      _Layer(256, classes, take(classes * 256), take(classes)),
    ];
    if (at != values.length) {
      throw ArgumentError('weights do not fit a network of width $width');
    }
    return CounterNet._(width, channels, convs, dense);
  }

  static const _magic = 0x434e5452; // "CNTR"
  static const classes = 41;
  static const unreadable = 40;
  static const _lastH = counterCropHeight ~/ 8, _lastW = counterCropWidth ~/ 8;

  static List<int> _stageWidths(int w) => [w, 2 * w, 4 * w, 8 * w];

  final int width;

  /// 3 (Y, U, V) or 1 (brightness only).
  final int channels;
  final List<_Layer> _convs;
  final List<_Layer> _dense;

  @override
  Future<void> load() async {}

  @override
  void close() {}

  @override
  List<Float32List> probabilities(List<Uint8List> crops) => [
    for (final c in crops) read(c),
  ];

  /// Probabilities of the 41 classes for a [counterCropYuv] crop (Y, U, V
  /// planes of [counterCropHeight] x [counterCropWidth] bytes).
  Float32List read(Uint8List crop) {
    const h = counterCropHeight, w = counterCropWidth, n = h * w;
    // Channels-last, so 4 output channels are computed at once with SIMD.
    var x = Float32List(n * channels);
    for (var i = 0; i < n; i++) {
      x[channels * i] = crop[i] / 255;
      if (channels == 3) {
        x[3 * i + 1] = (crop[n + i] - 128) / 128;
        x[3 * i + 2] = (crop[2 * n + i] - 128) / 128;
      }
    }
    var hh = h, ww = w;
    for (var i = 0; i < _convs.length; i++) {
      x = _conv(x, hh, ww, _convs[i]);
      // Pool after each stage's second convolution, but the last.
      if (i.isOdd && i < _convs.length - 1) {
        x = _maxPool(x, _convs[i].outputs, hh, ww);
        hh ~/= 2;
        ww ~/= 2;
      }
    }
    final hidden = _dense0(x, _dense[0], relu: true);
    final logits = _dense0(hidden, _dense[1], relu: false);
    var top = logits[0];
    for (final v in logits) {
      top = math.max(top, v);
    }
    var sum = 0.0;
    for (var i = 0; i < logits.length; i++) {
      logits[i] = math.exp(logits[i] - top);
      sum += logits[i];
    }
    for (var i = 0; i < logits.length; i++) {
      logits[i] /= sum;
    }
    return logits;
  }

  /// 3x3 convolution with zero padding, then ReLU, channels-last.
  static Float32List _conv(Float32List input, int h, int w, _Layer layer) {
    final cin = layer.inputs, groups = layer.outputs ~/ 4;
    final pw = w + 2;
    final padded = Float32List((h + 2) * pw * cin);
    for (var y = 0; y < h; y++) {
      padded.setRange(
        ((y + 1) * pw + 1) * cin,
        ((y + 1) * pw + 1 + w) * cin,
        input,
        y * w * cin,
      );
    }
    final wt = layer.packed!, bias = layer.packedBiases!;
    final out = Float32x4List(h * w * groups);
    final acc = Float32x4List(groups);
    final zero = Float32x4.zero();
    for (var y = 0; y < h; y++) {
      for (var x = 0; x < w; x++) {
        for (var g = 0; g < groups; g++) {
          acc[g] = bias[g];
        }
        for (var ky = 0; ky < 3; ky++) {
          for (var kx = 0; kx < 3; kx++) {
            final from = ((y + ky) * pw + x + kx) * cin;
            var wi = (ky * 3 + kx) * cin * groups;
            for (var ic = 0; ic < cin; ic++) {
              final v = padded[from + ic];
              if (v == 0) {
                wi += groups; // after ReLU, many inputs are 0
                continue;
              }
              final s = Float32x4.splat(v);
              for (var g = 0; g < groups; g++) {
                acc[g] += wt[wi++] * s;
              }
            }
          }
        }
        final o = (y * w + x) * groups;
        for (var g = 0; g < groups; g++) {
          out[o + g] = acc[g].max(zero);
        }
      }
    }
    return Float32List.view(out.buffer);
  }

  static Float32List _maxPool(Float32List input, int channels, int h, int w) {
    final hh = h ~/ 2, hw = w ~/ 2;
    final out = Float32List(hh * hw * channels);
    for (var y = 0; y < hh; y++) {
      for (var x = 0; x < hw; x++) {
        final a = (2 * y * w + 2 * x) * channels;
        final b = a + channels, c = a + w * channels, d = c + channels;
        final o = (y * hw + x) * channels;
        for (var k = 0; k < channels; k++) {
          out[o + k] = math.max(
            math.max(input[a + k], input[b + k]),
            math.max(input[c + k], input[d + k]),
          );
        }
      }
    }
    return out;
  }

  static Float32List _dense0(
    Float32List input,
    _Layer layer, {
    required bool relu,
  }) {
    final out = Float32List(layer.outputs);
    final w = layer.weights, n = layer.inputs;
    for (var o = 0; o < layer.outputs; o++) {
      var sum = layer.biases[o];
      final row = o * n;
      for (var i = 0; i < n; i++) {
        sum += w[row + i] * input[i];
      }
      out[o] = relu && sum < 0 ? 0 : sum;
    }
    return out;
  }

  /// Little-endian IEEE half floats to 32-bit floats.
  static Float32List _halfFloats(Uint8List bytes) {
    final out = Float32List(bytes.length ~/ 2);
    final data = ByteData.sublistView(bytes);
    for (var i = 0; i < out.length; i++) {
      final h = data.getUint16(2 * i, Endian.little);
      final sign = (h & 0x8000) != 0 ? -1.0 : 1.0;
      final exp = (h >> 10) & 0x1f, frac = h & 0x3ff;
      out[i] = exp == 0
          ? sign * frac * math.pow(2, -24)
          : exp == 31
          ? (frac == 0 ? sign * double.infinity : double.nan)
          : sign * (1 + frac / 1024) * math.pow(2, exp - 15);
    }
    return out;
  }
}

class _Layer {
  _Layer(this.inputs, this.outputs, this.weights, this.biases);

  final int inputs, outputs;

  /// As trained: [out][in] (dense) or [out][in][3][3] (convolution).
  final Float32List weights, biases;

  /// Convolution weights for SIMD: [ky][kx][in][out / 4], 4 outputs each.
  Float32x4List? packed, packedBiases;

  void pack() {
    final groups = outputs ~/ 4;
    final w = Float32x4List(9 * inputs * groups);
    for (var k = 0; k < 9; k++) {
      for (var i = 0; i < inputs; i++) {
        for (var g = 0; g < groups; g++) {
          double at(int o) => weights[(o * inputs + i) * 9 + k];
          w[(k * inputs + i) * groups + g] = Float32x4(
            at(4 * g),
            at(4 * g + 1),
            at(4 * g + 2),
            at(4 * g + 3),
          );
        }
      }
    }
    packed = w;
    packedBiases = Float32x4List(groups);
    for (var g = 0; g < groups; g++) {
      packedBiases![g] = Float32x4(
        biases[4 * g],
        biases[4 * g + 1],
        biases[4 * g + 2],
        biases[4 * g + 3],
      );
    }
  }
}
