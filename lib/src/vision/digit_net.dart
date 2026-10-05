import 'dart:convert';
import 'dart:math' as math;
import 'dart:typed_data';

import 'candidates.dart';
import 'digit_net_weights.dart';

/// The digit networks shipped with the package, read together: their
/// probabilities are averaged, so a shape is only read with confidence
/// when they agree. Networks trained apart make different mistakes.
class DigitNets {
  DigitNets(this.members);

  factory DigitNets.bundled() => _bundled ??= DigitNets([
    for (final weights in digitNetWeights)
      DigitNet.fromBase64(digitNetWidth, weights),
  ]);
  static DigitNets? _bundled;

  static const notADigitClass = DigitNet.notADigitClass;

  final List<DigitNet> members;

  /// Average probabilities of the 11 classes for a [glyphPatch].
  Float32List probabilities(Float32List patch) {
    final sum = Float32List(11);
    for (final net in members) {
      final p = net.probabilities(patch);
      for (var k = 0; k < sum.length; k++) {
        sum[k] += p[k] / members.length;
      }
    }
    return sum;
  }
}

/// A trained digit network (tool/train/train_digits.py): reads a shape's
/// [glyphPatch] as one of the digits 0-9 or [notADigitClass].
///
/// Three stages of two 3x3 convolutions and a 2x2 max-pool (32 -> 16 -> 8
/// -> 4 pixels), then two dense layers. Plain Dart, so it runs the same in
/// the app, in tests and in the training tools.
class DigitNet {
  DigitNet._(this._width, this._convs, this._dense);

  /// A network of [width] with weights from tool/train/export_digit_net.py.
  factory DigitNet.fromBase64(int width, String weights) {
    final values = _halfFloats(base64.decode(weights));
    var at = 0;
    Float32List take(int n) => Float32List.sublistView(values, at, at += n);
    final convs = <_Layer>[];
    var cin = 2;
    for (final cout in [
      width,
      width,
      2 * width,
      2 * width,
      4 * width,
      4 * width,
    ]) {
      convs.add(_Layer(cin, cout, take(cout * cin * 9), take(cout))..pack());
      cin = cout;
    }
    // The first dense layer reads the last stage channels-first in
    // training ([c][y][x]); here it is channels-last ([y][x][c]).
    final channels = 4 * width, flat = channels * 16;
    final trained = take(128 * flat);
    final reordered = Float32List(128 * flat);
    for (var o = 0; o < 128; o++) {
      for (var c = 0; c < channels; c++) {
        for (var i = 0; i < 16; i++) {
          reordered[o * flat + i * channels + c] =
              trained[o * flat + c * 16 + i];
        }
      }
    }
    final dense = [
      _Layer(flat, 128, reordered, take(128)),
      _Layer(128, 11, take(11 * 128), take(11)),
    ];
    if (at != values.length) {
      throw ArgumentError('weights do not fit a network of width $width');
    }
    return DigitNet._(width, convs, dense);
  }

  static const notADigitClass = 10;

  final int _width;
  final List<_Layer> _convs;
  final List<_Layer> _dense;

  int get width => _width;

  /// Probabilities of the 11 classes for a [glyphPatch].
  Float32List probabilities(Float32List patch) {
    // Channels-last from here on, so 4 output channels are computed at
    // once with SIMD: [y][x][channel].
    const n = patchSize;
    var x = Float32List(n * n * 2);
    for (var i = 0; i < n * n; i++) {
      x[2 * i] = patch[i];
      x[2 * i + 1] = patch[n * n + i];
    }
    var size = n;
    for (var i = 0; i < _convs.length; i++) {
      x = _conv(x, size, _convs[i]);
      if (i.isOdd) {
        x = _maxPool(x, _convs[i].outputs, size);
        size ~/= 2;
      }
    }
    final hidden = _denseRelu(x, _dense[0], relu: true);
    final logits = _denseRelu(hidden, _dense[1], relu: false);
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
  static Float32List _conv(Float32List input, int size, _Layer layer) {
    final cin = layer.inputs, groups = layer.outputs ~/ 4;
    final p = size + 2;
    final padded = Float32List(p * p * cin);
    for (var y = 0; y < size; y++) {
      padded.setRange(
        ((y + 1) * p + 1) * cin,
        ((y + 1) * p + 1 + size) * cin,
        input,
        y * size * cin,
      );
    }
    final w = layer.packed!, bias = layer.packedBiases!;
    final out = Float32x4List(size * size * groups);
    final acc = Float32x4List(groups);
    final zero = Float32x4.zero();
    for (var y = 0; y < size; y++) {
      for (var x = 0; x < size; x++) {
        for (var g = 0; g < groups; g++) {
          acc[g] = bias[g];
        }
        for (var ky = 0; ky < 3; ky++) {
          for (var kx = 0; kx < 3; kx++) {
            final from = ((y + ky) * p + x + kx) * cin;
            var wi = (ky * 3 + kx) * cin * groups;
            for (var ic = 0; ic < cin; ic++) {
              final v = padded[from + ic];
              if (v == 0) {
                wi += groups; // after ReLU, many inputs are 0
                continue;
              }
              final s = Float32x4.splat(v);
              for (var g = 0; g < groups; g++) {
                acc[g] += w[wi++] * s;
              }
            }
          }
        }
        final o = (y * size + x) * groups;
        for (var g = 0; g < groups; g++) {
          out[o + g] = acc[g].max(zero);
        }
      }
    }
    return Float32List.view(out.buffer);
  }

  static Float32List _maxPool(Float32List input, int channels, int size) {
    final half = size ~/ 2;
    final out = Float32List(half * half * channels);
    for (var y = 0; y < half; y++) {
      for (var x = 0; x < half; x++) {
        final a = (2 * y * size + 2 * x) * channels;
        final b = a + channels, c = a + size * channels, d = c + channels;
        final o = (y * half + x) * channels;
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

  static Float32List _denseRelu(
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
