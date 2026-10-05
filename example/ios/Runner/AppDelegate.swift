import AVFoundation
import Flutter
import UIKit

@main
@objc class AppDelegate: FlutterAppDelegate, FlutterImplicitEngineDelegate {
  override func application(
    _ application: UIApplication,
    didFinishLaunchingWithOptions launchOptions: [UIApplication.LaunchOptionsKey: Any]?
  ) -> Bool {
    return super.application(application, didFinishLaunchingWithOptions: launchOptions)
  }

  func didInitializeImplicitFlutterEngine(_ engineBridge: FlutterImplicitEngineBridge) {
    GeneratedPluginRegistrant.register(with: engineBridge.pluginRegistry)
    if let registrar = engineBridge.pluginRegistry.registrar(forPlugin: "VideoFrames") {
      VideoFrames.register(with: registrar)
    }
  }
}

/// Decodes a video file into brightness (Y) and colour (interleaved CbCr)
/// planes, full range, for running a recorded match through the scanner as
/// if it came from the camera (benchmarks).
final class VideoFrames: NSObject {
  private var reader: AVAssetReader?
  private var output: AVAssetReaderTrackOutput?
  private let queue = DispatchQueue(label: "video-frames")

  static func register(with registrar: FlutterPluginRegistrar) {
    let channel = FlutterMethodChannel(
      name: "scoreboard_example/video_frames", binaryMessenger: registrar.messenger())
    let instance = VideoFrames()
    channel.setMethodCallHandler { call, result in instance.handle(call, result: result) }
  }

  private func handle(_ call: FlutterMethodCall, result: @escaping FlutterResult) {
    let args = call.arguments as? [String: Any] ?? [:]
    switch call.method {
    case "open":
      guard let path = args["path"] as? String else {
        result(FlutterError(code: "args", message: "path missing", details: nil))
        return
      }
      open(path: path, startMs: args["startMs"] as? Double ?? 0, result: result)
    case "next":
      next(atLeastMs: args["atLeastMs"] as? Double ?? 0, result: result)
    case "keepAwake":
      UIApplication.shared.isIdleTimerDisabled = args["on"] as? Bool ?? false
      result(nil)
    case "close":
      reader?.cancelReading()
      reader = nil
      output = nil
      result(nil)
    default:
      result(FlutterMethodNotImplemented)
    }
  }

  private func open(path: String, startMs: Double, result: @escaping FlutterResult) {
    let asset = AVURLAsset(url: URL(fileURLWithPath: path))
    guard let track = asset.tracks(withMediaType: .video).first else {
      result(FlutterError(code: "video", message: "no video track in \(path)", details: nil))
      return
    }
    do {
      let reader = try AVAssetReader(asset: asset)
      reader.timeRange = CMTimeRange(
        start: CMTime(seconds: startMs / 1000, preferredTimescale: 600),
        duration: .positiveInfinity)
      let output = AVAssetReaderTrackOutput(
        track: track,
        outputSettings: [
          kCVPixelBufferPixelFormatTypeKey as String:
            kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
        ])
      output.alwaysCopiesSampleData = false
      reader.add(output)
      reader.startReading()
      self.reader = reader
      self.output = output
      let size = track.naturalSize
      let t = track.preferredTransform
      result([
        "width": Int(size.width), "height": Int(size.height),
        "durationMs": asset.duration.seconds * 1000,
        "frameRate": Double(track.nominalFrameRate),
        "transform": [t.a, t.b, t.c, t.d],
      ])
    } catch {
      result(FlutterError(code: "video", message: "\(error)", details: nil))
    }
  }

  /// The first frame at or after [atLeastMs], or nil at the end.
  private func next(atLeastMs: Double, result: @escaping FlutterResult) {
    guard let output = output else {
      result(nil)
      return
    }
    queue.async {
      while let sample = output.copyNextSampleBuffer() {
        let ms = CMSampleBufferGetPresentationTimeStamp(sample).seconds * 1000
        if ms + 0.5 < atLeastMs { continue }
        guard let image = CMSampleBufferGetImageBuffer(sample) else { continue }
        CVPixelBufferLockBaseAddress(image, .readOnly)
        let width = CVPixelBufferGetWidthOfPlane(image, 0)
        let height = CVPixelBufferGetHeightOfPlane(image, 0)
        let bytesPerRow = CVPixelBufferGetBytesPerRowOfPlane(image, 0)
        let data = Data(
          bytes: CVPixelBufferGetBaseAddressOfPlane(image, 0)!, count: bytesPerRow * height)
        var frame: [String: Any] = [
          "timeMs": ms, "width": width, "height": height, "bytesPerRow": bytesPerRow,
          "bytes": FlutterStandardTypedData(bytes: data),
        ]
        // Colour: Cb and Cr interleaved, at half the width and height.
        if CVPixelBufferGetPlaneCount(image) >= 2,
          let uvBase = CVPixelBufferGetBaseAddressOfPlane(image, 1)
        {
          let uvHeight = CVPixelBufferGetHeightOfPlane(image, 1)
          let uvBytesPerRow = CVPixelBufferGetBytesPerRowOfPlane(image, 1)
          frame["uv"] = FlutterStandardTypedData(
            bytes: Data(bytes: uvBase, count: uvBytesPerRow * uvHeight))
          frame["uvBytesPerRow"] = uvBytesPerRow
          frame["uvWidth"] = CVPixelBufferGetWidthOfPlane(image, 1)
          frame["uvHeight"] = uvHeight
        }
        CVPixelBufferUnlockBaseAddress(image, .readOnly)
        DispatchQueue.main.async { result(frame) }
        return
      }
      DispatchQueue.main.async { result(nil) }
    }
  }
}
