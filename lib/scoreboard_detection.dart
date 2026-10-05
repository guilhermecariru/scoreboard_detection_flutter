/// Reads a table tennis flip-card scoreboard through the phone camera and
/// emits validated score changes.
library;

export 'src/geometry/board_quad.dart';
export 'src/model/board_reading.dart';
export 'src/model/board_score.dart';
export 'src/model/score_event.dart';
export 'src/recognition/board_layout.dart';
export 'src/recognition/text_observation.dart';
export 'src/scanner/scanner_controller.dart';
export 'src/scanner/scanner_strings.dart' show ScannerLanguage;
export 'src/scanner/scoreboard_scanner.dart';
export 'src/sinks/http_score_sink.dart';
export 'src/sinks/recording_score_sink.dart';
export 'src/sinks/score_sink.dart';
export 'src/time/lisbon_time.dart';
export 'src/validation/score_tracker.dart';
export 'src/validation/score_validator.dart';
