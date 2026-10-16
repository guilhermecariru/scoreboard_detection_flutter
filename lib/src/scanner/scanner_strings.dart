import 'dart:ui' show PlatformDispatcher;

import '../model/board_score.dart';
import '../model/score_event.dart';

enum ScannerLanguage {
  english('EN'),
  portuguese('PT');

  const ScannerLanguage(this.label);

  /// Short label for the language switch.
  final String label;

  /// The phone's language, if supported; English otherwise.
  static ScannerLanguage fromDevice() =>
      PlatformDispatcher.instance.locale.languageCode == 'pt'
      ? portuguese
      : english;
}

/// Every text the scanner shows, per language. Portuguese is European
/// Portuguese (pt-PT).
class ScannerStrings {
  const ScannerStrings._({
    required this.cameraUnavailable,
    required this.cameraDenied,
    required this.setUp,
    required this.howToSetUp,
    required this.setUpInstructions,
    required this.start,
    required this.stop,
    required this.usingSavedLayout,
    required this.lookingForNumbers,
    required this.placeCornersOnBoard,
    required this.stillLookingForSets,
    required this.foundPointsAndSets,
    required this.foundPointsOnly,
    required this.noDigitsFound,
    required this.digitsFound,
    required this.readingBoard,
    required this.sets,
    required this.boardMatches,
    required this.scoreUnconfirmed,
    required this.checking,
    required this.statsLine,
    required this.eventType,
    required this.statusChange,
    required this.side,
    required this.tutorial,
    required this.skip,
    required this.back,
    required this.next,
    required this.gotIt,
  });

  static ScannerStrings of(ScannerLanguage language) =>
      language == ScannerLanguage.portuguese ? portuguese : english;

  final String cameraUnavailable;
  final String cameraDenied;
  final String setUp;
  final String howToSetUp;
  final String setUpInstructions;
  final String start;
  final String stop;
  final String usingSavedLayout;
  final String lookingForNumbers;

  /// Digits are found, but not in a points-and-sets arrangement: usually
  /// the outline is not on the board's corners and the board is at an angle.
  final String placeCornersOnBoard;
  final String Function(BoardScore? points) stillLookingForSets;
  final String Function(BoardScore? score) foundPointsAndSets;
  final String Function(BoardScore? score) foundPointsOnly;
  final String noDigitsFound;
  final String digitsFound;
  final String readingBoard;
  final String Function(int? left, int? right) sets;
  final String boardMatches;

  /// The board no longer shows the score on screen.
  final String scoreUnconfirmed;
  final String Function(BoardScore score, int frames, double seconds) checking;
  final String Function(double fps, int readMs, int frameMs, int? lastChangeMs)
  statsLine;
  final String Function(ScoreEventType type) eventType;

  /// A [ScoreEventType.status] event: the score became unconfirmed, or was
  /// confirmed again.
  final String Function(bool uncertain) statusChange;
  final String Function(BoardSide side) side;

  /// Setup tutorial steps: (title, body).
  final List<(String, String)> tutorial;
  final String skip;
  final String back;
  final String next;
  final String gotIt;

  static String _suffix(BoardScore? s) => s == null ? '' : ': $s';

  static final english = ScannerStrings._(
    cameraUnavailable: 'Camera unavailable',
    cameraDenied: 'Camera access was denied. Allow it in Settings.',
    setUp: 'Set up',
    howToSetUp: 'How to set up',
    setUpInstructions:
        'Zoom until the scoreboard fills most of the picture, '
        'then drag the corners onto its edges. Drag inside the outline to '
        'move it.',
    start: 'Start',
    stop: 'Stop',
    usingSavedLayout: 'Using the saved layout.',
    lookingForNumbers: 'Looking for the numbers on the board…',
    placeCornersOnBoard:
        'Numbers found, but not yet as points and sets. '
        'Drag each corner exactly onto the board\'s corner.',
    stillLookingForSets: (p) =>
        'Found the points${p == null ? '' : ' ($p)'}. '
        'Still looking for the set counters: zoom in or adjust the corners '
        'so they are inside the outline.',
    foundPointsAndSets: (s) => 'Found points and sets${_suffix(s)}',
    foundPointsOnly: (s) => 'Found points (no set counters)${_suffix(s)}',
    noDigitsFound: 'No digits found inside the outline.',
    digitsFound: 'Digits found:',
    readingBoard: 'Reading the board…',
    sets: (l, r) => 'Sets $l – $r',
    boardMatches: 'Board matches the score.',
    scoreUnconfirmed:
        'Can\'t confirm this score: the board reads differently.',
    checking: (score, frames, seconds) =>
        'Checking $score · $frames frames · ${seconds.toStringAsFixed(1)} s',
    statsLine: (fps, read, frame, last) =>
        '${fps.toStringAsFixed(1)} fps · '
        'read $read ms · frame $frame ms'
        '${last == null ? '' : ' · last change $last ms'}',
    eventType: (t) => switch (t) {
      ScoreEventType.sync => 'start',
      ScoreEventType.point => 'point',
      ScoreEventType.correction => 'correction',
      ScoreEventType.setEnd => 'set won',
      ScoreEventType.setsUpdate => 'sets updated',
      ScoreEventType.sideSwap => 'ends changed',
      ScoreEventType.resync => 'resync',
      ScoreEventType.status => 'status',
    },
    statusChange: (uncertain) => uncertain ? 'unconfirmed' : 'confirmed again',
    side: (s) => s == BoardSide.left ? 'left' : 'right',
    tutorial: const [
      (
        'Put the phone on a tripod',
        'Face the scoreboard as straight on as you can, in landscape. '
            'Once it is set up, don\'t move the phone.',
      ),
      (
        'Zoom in on the board',
        'Pinch the picture, or use the zoom slider, until the scoreboard '
            'fills most of the frame. Bigger digits are read faster and more '
            'reliably.',
      ),
      (
        'Match the corners',
        'Drag each corner handle onto the matching corner of the scoreboard. '
            'Drag inside the outline to move it in one piece.',
      ),
      (
        'Check what it reads',
        'Every number found gets a box, with the value read next to it. '
            'Check that the points and sets are all right. If they aren\'t, '
            'zoom in more or adjust the corners.',
      ),
      (
        'Start scoring',
        'Tap Start. The score updates as the cards are flipped. Someone '
            'passing in front of the board is fine; a moved phone is not.',
      ),
    ],
    skip: 'Skip',
    back: 'Back',
    next: 'Next',
    gotIt: 'Got it',
  );

  static final portuguese = ScannerStrings._(
    cameraUnavailable: 'Câmara indisponível',
    cameraDenied: 'O acesso à câmara foi recusado. Autorize-o nas Definições.',
    setUp: 'Configurar',
    howToSetUp: 'Como configurar',
    setUpInstructions:
        'Aproxime a imagem até o marcador ocupar quase todo o '
        'ecrã e depois arraste os cantos para as extremidades do marcador. '
        'Arraste dentro do contorno para o mover.',
    start: 'Iniciar',
    stop: 'Parar',
    usingSavedLayout: 'A usar a disposição guardada.',
    lookingForNumbers: 'A procurar os números no marcador…',
    placeCornersOnBoard:
        'Números encontrados, mas ainda não como pontos e '
        'sets. Arraste cada canto exatamente para o canto do marcador.',
    stillLookingForSets: (p) =>
        'Pontos encontrados${p == null ? '' : ' ($p)'}. '
        'Ainda à procura dos contadores de sets: aproxime a imagem ou ajuste '
        'os cantos para que fiquem dentro do contorno.',
    foundPointsAndSets: (s) => 'Pontos e sets encontrados${_suffix(s)}',
    foundPointsOnly: (s) =>
        'Pontos encontrados (sem contadores de sets)${_suffix(s)}',
    noDigitsFound: 'Nenhum algarismo encontrado dentro do contorno.',
    digitsFound: 'Algarismos encontrados:',
    readingBoard: 'A ler o marcador…',
    sets: (l, r) => 'Sets $l – $r',
    boardMatches: 'O marcador corresponde ao resultado.',
    scoreUnconfirmed:
        'Não é possível confirmar este resultado: o marcador mostra outra '
        'coisa.',
    checking: (score, frames, seconds) =>
        'A confirmar $score · $frames imagens · '
        '${seconds.toStringAsFixed(1).replaceAll('.', ',')} s',
    statsLine: (fps, read, frame, last) =>
        '${fps.toStringAsFixed(1).replaceAll('.', ',')} fps · '
        'leitura $read ms · imagem $frame ms'
        '${last == null ? '' : ' · última alteração $last ms'}',
    eventType: (t) => switch (t) {
      ScoreEventType.sync => 'início',
      ScoreEventType.point => 'ponto',
      ScoreEventType.correction => 'correção',
      ScoreEventType.setEnd => 'set ganho',
      ScoreEventType.setsUpdate => 'sets atualizados',
      ScoreEventType.sideSwap => 'troca de lado',
      ScoreEventType.resync => 'ressincronização',
      ScoreEventType.status => 'estado',
    },
    statusChange: (uncertain) =>
        uncertain ? 'por confirmar' : 'confirmado de novo',
    side: (s) => s == BoardSide.left ? 'esq.' : 'dir.',
    tutorial: const [
      (
        'Coloque o telemóvel num tripé',
        'Aponte-o para o marcador, o mais de frente possível e na horizontal. '
            'Depois de configurado, não mexa no telemóvel.',
      ),
      (
        'Aproxime a imagem do marcador',
        'Afaste dois dedos sobre a imagem, ou use o controlo de zoom, até o '
            'marcador ocupar quase toda a imagem. Algarismos maiores são '
            'lidos mais depressa e com mais fiabilidade.',
      ),
      (
        'Ajuste os cantos',
        'Arraste cada canto do contorno para o canto correspondente do '
            'marcador. Arraste dentro do contorno para o mover por inteiro.',
      ),
      (
        'Confirme a leitura',
        'Cada número encontrado fica dentro de uma caixa, com o valor lido '
            'ao lado. Confirme que os pontos e os sets estão corretos. Se não '
            'estiverem, aproxime mais a imagem ou ajuste os cantos.',
      ),
      (
        'Comece a marcar',
        'Toque em Iniciar. O resultado é atualizado à medida que os cartões '
            'são virados. Alguém passar à frente do marcador não faz mal; '
            'mexer no telemóvel faz.',
      ),
    ],
    skip: 'Saltar',
    back: 'Anterior',
    next: 'Seguinte',
    gotIt: 'Percebi',
  );
}
