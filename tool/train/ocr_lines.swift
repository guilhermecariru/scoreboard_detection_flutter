// Reads the text in a folder of images with Apple's Vision framework.
//
//   swift tool/train/ocr_lines.swift <dir of .png> > lines.tsv
//
// One row per text line: image name, text, then its box in image
// fractions (x, y from the top, width, height). Used to read a livestream's
// score overlay as an independent record of the score.
import AppKit
import Foundation
import Vision

let dir = CommandLine.arguments[1]
let names = try FileManager.default.contentsOfDirectory(atPath: dir)
  .filter { $0.hasSuffix(".png") }.sorted()
for name in names {
  guard let image = NSImage(contentsOfFile: "\(dir)/\(name)"),
    let cg = image.cgImage(forProposedRect: nil, context: nil, hints: nil)
  else { continue }
  let request = VNRecognizeTextRequest()
  request.recognitionLevel = .accurate
  request.usesLanguageCorrection = false
  try? VNImageRequestHandler(cgImage: cg).perform([request])
  for case let o as VNRecognizedTextObservation in request.results ?? [] {
    guard let text = o.topCandidates(1).first?.string else { continue }
    let b = o.boundingBox
    print(
      [name, text, String(format: "%.3f", b.minX), String(format: "%.3f", 1 - b.maxY),
       String(format: "%.3f", b.width), String(format: "%.3f", b.height)]
        .joined(separator: "\t"))
  }
}
