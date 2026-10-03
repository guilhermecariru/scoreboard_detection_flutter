import 'dart:io' show ZLibEncoder;
import 'dart:typed_data';

/// An 8-bit grayscale image, rows packed without padding.
class GrayImage {
  GrayImage(this.width, this.height, [Uint8List? pixels])
    : pixels = pixels ?? Uint8List(width * height);

  final int width;
  final int height;
  final Uint8List pixels;

  int at(int x, int y) => pixels[y * width + x];

  /// Binary PGM, the simplest image file there is. Used by the tools.
  Uint8List toPgm() =>
      Uint8List.fromList([...'P5\n$width $height\n255\n'.codeUnits, ...pixels]);

  static GrayImage fromPgm(Uint8List data) {
    // Header: "P5", width, height, maxval, each separated by whitespace.
    var offset = 0;
    String token() {
      while (data[offset] == 0x20 ||
          data[offset] == 0x0A ||
          data[offset] == 0x0D) {
        offset++;
      }
      final start = offset;
      while (data[offset] != 0x20 &&
          data[offset] != 0x0A &&
          data[offset] != 0x0D) {
        offset++;
      }
      return String.fromCharCodes(data.sublist(start, offset));
    }

    if (token() != 'P5') throw const FormatException('Not a binary PGM');
    final w = int.parse(token()), h = int.parse(token());
    token(); // maxval
    offset++;
    return GrayImage(
      w,
      h,
      Uint8List.fromList(data.sublist(offset, offset + w * h)),
    );
  }

  /// Grayscale PNG, for showing the board in the UI and in diagnostics.
  Uint8List toPng() {
    final raw = BytesBuilder();
    for (var y = 0; y < height; y++) {
      raw.addByte(0); // no filter
      raw.add(Uint8List.sublistView(pixels, y * width, (y + 1) * width));
    }
    final out = BytesBuilder()
      ..add(const [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]);
    void chunk(String type, List<int> data) {
      final typed = [...type.codeUnits, ...data];
      out
        ..add(_u32(data.length))
        ..add(typed)
        ..add(_u32(_crc32(typed)));
    }

    chunk('IHDR', [..._u32(width), ..._u32(height), 8, 0, 0, 0, 0]);
    chunk('IDAT', ZLibEncoder(level: 1).convert(raw.takeBytes()));
    chunk('IEND', const []);
    return out.takeBytes();
  }

  static List<int> _u32(int v) => [
    (v >> 24) & 0xFF,
    (v >> 16) & 0xFF,
    (v >> 8) & 0xFF,
    v & 0xFF,
  ];

  static final _crcTable = List<int>.generate(256, (n) {
    var c = n;
    for (var k = 0; k < 8; k++) {
      c = (c & 1) != 0 ? 0xEDB88320 ^ (c >> 1) : c >> 1;
    }
    return c;
  });

  static int _crc32(List<int> bytes) {
    var c = 0xFFFFFFFF;
    for (final b in bytes) {
      c = _crcTable[(c ^ b) & 0xFF] ^ (c >> 8);
    }
    return c ^ 0xFFFFFFFF;
  }
}
