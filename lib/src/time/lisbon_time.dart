/// A moment as shown on a clock in Lisbon (Europe/Lisbon), whatever time
/// zone the phone is set to.
///
/// Portugal mainland uses UTC+0 in winter (WET) and UTC+1 in summer (WEST),
/// switching at 01:00 UTC on the last Sunday of March and of October, like
/// the rest of the EU.
class LisbonTime {
  factory LisbonTime(DateTime moment) {
    final utc = moment.toUtc();
    final summer =
        !utc.isBefore(_lastSundayAt1Utc(utc.year, 3)) &&
        utc.isBefore(_lastSundayAt1Utc(utc.year, 10));
    final offset = Duration(hours: summer ? 1 : 0);
    return LisbonTime._(utc.add(offset), offset);
  }

  LisbonTime._(this._wallClock, this.offset);

  /// Lisbon's clock reading, stored in a UTC DateTime so the fields are not
  /// shifted again by the phone's own time zone.
  final DateTime _wallClock;

  /// Offset from UTC: 0 in winter, 1 hour in summer.
  final Duration offset;

  int get year => _wallClock.year;
  int get month => _wallClock.month;
  int get day => _wallClock.day;
  int get hour => _wallClock.hour;
  int get minute => _wallClock.minute;
  int get second => _wallClock.second;
  int get millisecond => _wallClock.millisecond;

  static String _two(int n) => n.toString().padLeft(2, '0');

  /// "2026-10-03" in Lisbon.
  String get date => '$year-${_two(month)}-${_two(day)}';

  /// "18:42:05.123" in Lisbon.
  String get time =>
      '${_two(hour)}:${_two(minute)}:${_two(second)}.'
      '${millisecond.toString().padLeft(3, '0')}';

  /// "2026-10-03 18:42:05.123", for people and spreadsheets.
  @override
  String toString() => '$date $time';

  /// "2026-10-03T18:42:05.123+01:00", unambiguous for machines.
  String toIso8601() => '${date}T$time+${_two(offset.inHours)}:00';

  static DateTime _lastSundayAt1Utc(int year, int month) {
    final lastDay = DateTime.utc(year, month + 1, 0, 1);
    return lastDay.subtract(Duration(days: lastDay.weekday % 7));
  }
}
