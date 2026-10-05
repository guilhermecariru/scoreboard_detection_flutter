/// Darkens the camera while glare washes counters out (see `washedOut` in
/// counter_crop.dart), and brings it back once the glare is gone.
///
/// Glare is far brighter than the cards around it, so exposing for the
/// board still leaves it white: lowering the exposure a little at a time
/// can bring the digits back under it. Changes wait [settle] so the camera
/// has adjusted before the next frames are judged.
class GlareExposure {
  GlareExposure({
    this.step = 0.5,
    this.lowest = -2,
    this.window = const Duration(seconds: 3),
    this.trigger = 0.2,
    this.settle = const Duration(seconds: 2),
    this.recoverAfter = const Duration(seconds: 20),
  });

  /// Exposure change per adjustment, in stops (EV).
  final double step;

  /// Lowest exposure offset, in stops.
  final double lowest;

  /// Frames looked at together.
  final Duration window;

  /// Share of counters washed out within [window] that lowers the exposure.
  final double trigger;

  /// Minimum time between two adjustments.
  final Duration settle;

  /// Glare-free time after which the exposure goes back up a step.
  final Duration recoverAfter;

  /// Current exposure offset, in stops (0 or below).
  double get offset => _offset;
  double _offset = 0;

  final _recent = <(DateTime, int, int)>[];
  DateTime? _changedAt, _glareAt;

  /// Feeds one frame: how many counters were read and how many of them
  /// were washed out. Returns the new offset when it should change.
  double? add(DateTime now, {required int counters, required int washed}) {
    _recent.add((now, counters, washed));
    while (now.difference(_recent.first.$1) > window) {
      _recent.removeAt(0);
    }
    if (washed > 0) _glareAt = now;
    final changed = _changedAt;
    if (changed != null && now.difference(changed) < settle) return null;

    var seen = 0, white = 0;
    for (final (_, c, w) in _recent) {
      seen += c;
      white += w;
    }
    if (seen > 0 && white >= trigger * seen && _offset > lowest) {
      return _change(now, _offset - step);
    }
    final glare = _glareAt;
    if (_offset < 0 &&
        (glare == null || now.difference(glare) >= recoverAfter) &&
        (changed == null || now.difference(changed) >= recoverAfter)) {
      return _change(now, _offset + step);
    }
    return null;
  }

  double _change(DateTime now, double offset) {
    _offset = offset.clamp(lowest, 0).toDouble();
    _changedAt = now;
    _recent.clear();
    return _offset;
  }

  void reset() {
    _offset = 0;
    _recent.clear();
    _changedAt = _glareAt = null;
  }
}
