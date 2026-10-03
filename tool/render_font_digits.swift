// Renders the digits 0-9 of every installed font, plus "T" (the letter of
// time-out cards, which must not be read as a 1), as black/white PGM images:
// the raw material for lib/src/vision/digit_templates.dart.
//
//   swift tool/render_font_digits.swift <output dir> [extra font files...]
//   dart tool/build_digit_templates.dart <output dir>
//
// Writes <output dir>/<PostScript name>/<digit>.pgm and T.pgm, white ink on
// black.

import AppKit
import CoreText

let args = CommandLine.arguments
guard args.count >= 2 else {
  print("usage: render_font_digits <output dir> [font files...]")
  exit(1)
}
let outDir = URL(fileURLWithPath: args[1])
for path in args.dropFirst(2) {
  CTFontManagerRegisterFontsForURL(URL(fileURLWithPath: path) as CFURL, .process, nil)
}

// Fonts whose digits are not digits, or are too decorative for scoreboards.
let skip = [
  "symbol", "dingbat", "webdings", "wingdings", "emoji", "lastresort", "braille",
  "ornament", "zapfino", "mathematical", "music", "bodoniornaments", "keyboard",
  "italic", "oblique", "script", "hand", "brush", "chalk", "marker", "snell",
  "fraktur", "blackletter", "papyrus", "trattatello", "apple chancery", "party",
  "comic", "noteworthy", "bradley", "luminari", "mishafi", "stix", "dfkai",
]

let size: CGFloat = 96
let canvas = 192
var rendered = 0
for name in NSFontManager.shared.availableFonts {
  let lower = name.lowercased()
  if name.hasPrefix(".") || skip.contains(where: { lower.contains($0) }) { continue }
  guard let font = NSFont(name: name, size: size) else { continue }
  // Fonts without Latin digits fall back to another font; skip those.
  let ctFont = font as CTFont
  var chars = Array("0123456789T".utf16)
  var glyphs = [CGGlyph](repeating: 0, count: chars.count)
  guard CTFontGetGlyphsForCharacters(ctFont, &chars, &glyphs, chars.count),
    !glyphs.contains(0)
  else { continue }

  let dir = outDir.appendingPathComponent(name)
  try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
  for (i, glyph) in glyphs.enumerated() {
    let ctx = CGContext(
      data: nil, width: canvas, height: canvas, bitsPerComponent: 8, bytesPerRow: canvas,
      space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue)!
    ctx.setFillColor(gray: 0, alpha: 1)
    ctx.fill(CGRect(x: 0, y: 0, width: canvas, height: canvas))
    ctx.setFillColor(gray: 1, alpha: 1)
    var g = glyph
    var position = CGPoint(x: CGFloat(canvas) * 0.2, y: CGFloat(canvas) * 0.25)
    CTFontDrawGlyphs(ctFont, &g, &position, 1, ctx)
    let data = ctx.data!.assumingMemoryBound(to: UInt8.self)
    var pgm = Data("P5\n\(canvas) \(canvas)\n255\n".utf8)
    // A bitmap context stores its top row first, like PGM.
    pgm.append(UnsafeBufferPointer(start: data, count: canvas * canvas))
    let name = i < 10 ? "\(i)" : "T"
    try pgm.write(to: dir.appendingPathComponent("\(name).pgm"))
  }
  rendered += 1
}
print("Rendered digits of \(rendered) fonts into \(outDir.path)")
