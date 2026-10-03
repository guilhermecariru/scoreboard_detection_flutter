/// Letters that text recognizers return for digits printed on flip cards.
/// Kept short on purpose: boards also carry letters (the "T" of time-out
/// cards, brand names) that must never turn into numbers.
const _lookalikes = {
  'O': '0', 'o': '0', //
  'I': '1', 'l': '1', '|': '1',
  'Z': '2', 'z': '2',
  'S': '5', 's': '5',
  'B': '8',
};

/// Parses the number on a card, or returns null if [text] does not look like
/// one. Accepts at most [maxDigits] digits.
int? parseCardNumber(String text, {int maxDigits = 2}) {
  final cleaned = text.replaceAll(RegExp(r'\s+'), '');
  if (cleaned.isEmpty || cleaned.length > maxDigits) return null;
  final buffer = StringBuffer();
  for (final ch in cleaned.split('')) {
    final digit = RegExp(r'\d').hasMatch(ch) ? ch : _lookalikes[ch];
    if (digit == null) return null;
    buffer.write(digit);
  }
  // Every character was a lookalike letter: more likely a word than a number.
  if (!RegExp(r'\d').hasMatch(cleaned) && cleaned.length > 1) return null;
  return int.parse(buffer.toString());
}
