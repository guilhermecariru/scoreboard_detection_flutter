// Test API for the scanner: receives score events and shows them live.
//
//   dart tool/score_server.dart [port]
//
// POST /score   score events from HttpScoreSink
// GET  /        live page (open it in a browser)
// GET  /events  server-sent events feeding the live page

import 'dart:async';
import 'dart:convert';
import 'dart:io';

final _clients = <HttpResponse>[];
Map<String, Object?>? _latest;

Future<void> main(List<String> args) async {
  final port = args.isEmpty ? 8080 : int.parse(args.first);
  final server = await HttpServer.bind(InternetAddress.anyIPv4, port);
  final addresses = [
    for (final i in await NetworkInterface.list(type: InternetAddressType.IPv4))
      for (final a in i.addresses) a.address,
  ];
  stdout.writeln('Listening on port $port');
  for (final a in addresses) {
    stdout.writeln('  POST http://$a:$port/score   live page http://$a:$port/');
  }

  // Requests are handled independently, so one stalled upload (say, from an
  // app that was closed mid-request) never holds up the others.
  await for (final request in server) {
    unawaited(
      _handle(request)
          .timeout(const Duration(seconds: 15))
          .catchError((Object e) async {
            stderr.writeln('Error: $e');
            try {
              request.response.statusCode = HttpStatus.badRequest;
              await request.response.close();
            } catch (_) {}
          }),
    );
  }
}

Future<void> _handle(HttpRequest request) async {
  final path = request.uri.path;
  if (request.method == 'POST' && path == '/score') {
    final receivedAt = DateTime.now().toUtc();
    final body = await utf8.decodeStream(request);
    final event = jsonDecode(body) as Map<String, Object?>;
    final timing = event['timing'] as Map<String, Object?>;

    int? since(Object? iso) => iso is String
        ? receivedAt.difference(DateTime.parse(iso)).inMilliseconds
        : null;
    final enriched = {
      ...event,
      'receivedAt': receivedAt.toIso8601String(),
      // Only meaningful when phone and server clocks agree (both on NTP).
      'networkMs': since(event['sentAt']),
      'endToEndMs': since(timing['estimatedChangeAt']),
    };
    _latest = enriched;
    _print(enriched);
    _broadcast(enriched);

    request.response
      ..statusCode = HttpStatus.ok
      ..headers.contentType = ContentType.json
      ..write('{"ok":true}');
    await request.response.close();
  } else if (request.method == 'GET' && path == '/events') {
    final response = request.response
      ..bufferOutput = false
      ..headers.set('content-type', 'text/event-stream')
      ..headers.set('cache-control', 'no-cache');
    _clients.add(response);
    if (_latest != null) response.write('data: ${jsonEncode(_latest)}\n\n');
    await response.flush();
    unawaited(response.done.whenComplete(() => _clients.remove(response)));
  } else if (request.method == 'GET' && path == '/') {
    request.response
      ..headers.contentType = ContentType.html
      ..write(_page);
    await request.response.close();
  } else {
    request.response.statusCode = HttpStatus.notFound;
    await request.response.close();
  }
}

void _broadcast(Map<String, Object?> event) {
  for (final client in List.of(_clients)) {
    try {
      client.write('data: ${jsonEncode(event)}\n\n');
    } catch (_) {
      _clients.remove(client);
    }
  }
}

void _print(Map<String, Object?> e) {
  final board = e['board'] as Map<String, Object?>;
  final left = board['left'] as Map<String, Object?>;
  final right = board['right'] as Map<String, Object?>;
  final sets = left['sets'] == null
      ? ''
      : ' (${left['sets']}-${right['sets']})';
  final timing = e['timing'] as Map<String, Object?>;
  final score = '${left['points']}-${right['points']}$sets';
  stdout.writeln(
    '#${e['sequence']} ${'${e['type']}'.padRight(11)} ${score.padRight(14)}'
    ' detect ${timing['estimatedLatencyMs']} ms'
    ' · network ${e['networkMs']} ms'
    ' · end-to-end ${e['endToEndMs']} ms'
    ' · conf ${e['confidence']}'
    '${e['uncertain'] == true ? ' · UNCONFIRMED' : ''}'
    '${e['reverts'] == null ? '' : ' · undoes #${e['reverts']}'}',
  );
}

const _page = '''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Scoreboard feed</title>
<style>
  :root { color-scheme: dark; font-family: -apple-system, system-ui, sans-serif; }
  body { margin: 0; padding: 24px; background: #111; color: #eee; }
  #score { font-size: 120px; font-weight: 700; text-align: center;
           font-variant-numeric: tabular-nums; line-height: 1; }
  #sets { font-size: 32px; text-align: center; color: #aaa; margin: 8px 0 24px; }
  table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
  th, td { text-align: left; padding: 4px 8px; border-bottom: 1px solid #333; font-size: 14px; }
  th { color: #888; font-weight: 500; }
  .resync { color: #fc6; }
  .uncertain { color: #fc6; }
</style>
</head>
<body>
<div id="score">– : –</div>
<div id="sets">waiting for the scanner…</div>
<table>
  <thead><tr><th>#</th><th>type</th><th>board</th><th>detect ms</th>
  <th>network ms</th><th>end-to-end ms</th><th>conf</th></tr></thead>
  <tbody id="log"></tbody>
</table>
<script>
  const fmt = b => b.left.points + '-' + b.right.points +
    (b.left.sets == null ? '' : ' (' + b.left.sets + '-' + b.right.sets + ')');
  new EventSource('/events').onmessage = m => {
    const e = JSON.parse(m.data);
    const b = e.board;
    document.getElementById('score').textContent = b.left.points + ' : ' + b.right.points;
    document.getElementById('score').className = e.uncertain ? 'uncertain' : '';
    document.getElementById('sets').textContent =
      b.left.sets == null ? '' : 'sets ' + b.left.sets + ' : ' + b.right.sets;
    const row = document.createElement('tr');
    if (e.type === 'resync' || e.uncertain) row.className = 'resync';
    const what = e.type === 'status'
      ? (e.uncertain ? 'unconfirmed' : 'confirmed again')
      : e.type + (e.side ? ' ' + e.side : '') +
        (e.reverts == null ? '' : ' (undoes #' + e.reverts + ')');
    for (const v of [e.sequence, what, fmt(b),
        e.timing.estimatedLatencyMs, e.networkMs, e.endToEndMs, e.confidence]) {
      const td = document.createElement('td');
      td.textContent = v ?? '';
      row.appendChild(td);
    }
    document.getElementById('log').prepend(row);
  };
</script>
</body>
</html>
''';
