#!/bin/zsh
# Harvests labelled colour counters from one YouTube match video, keeping
# only the result (a few MB):
#
#   tool/train/harvest_video.sh <youtube id>
#
# 1. Downloads it at 720p (into .ml/youtube/harvest/tmp, deleted after).
# 2. Finds the scoreboard by matching the hand-marked boards in
#    .ml/youtube/harvest/templates (tool/train/find_board.py); skips the
#    video if none is found.
# 3. Follows the board at 1 frame per second (tool/train/track_board.py).
# 4. Labels the counters where the score is known from the frames around
#    them, counting only readings where the font templates and the digit
#    network agree (tool/train/label_sequence_test.dart, READERS=both).
# 5. Cuts the labelled counters in colour (tool/train/colour_counters.py)
#    into .ml/youtube/harvest/out/<id>.npz.
# Each video's outcome is appended to .ml/youtube/harvest/log.tsv.
set -u
ROOT="${0:A:h:h:h}"
H="$ROOT/.ml/youtube/harvest"
PY="$ROOT/.ml/venv/bin/python"
export PATH="$HOME/development/flutter/bin:$PATH"
id=$1
out="$H/out/$id.npz"
[ -f "$out" ] && exit 0
tmp="$H/tmp/$id"
rm -rf "$tmp"; mkdir -p "$tmp" "$H/out"
cd "$ROOT"
log() { print -r -- "$id	$*" >> "$H/log.tsv"; rm -rf "$tmp"; }

if ! "$ROOT/.ml/venv/bin/yt-dlp" -q --no-warnings -f "bv*[height<=720][vcodec^=avc1]/bv*[height<=720]" \
    -o "$tmp/v.%(ext)s" -- "https://www.youtube.com/watch?v=$id" 2>/dev/null; then
  log "download failed"; exit 0
fi
video=$(ls "$tmp"/v.* | head -1)
res=$("$PY" tool/train/find_board.py "$video" "$H/templates" "$tmp/ref.png" 2>/dev/null)
if [[ -z "$res" || "$res" == none ]]; then log "no board"; exit 0; fi
box=${res%% *}
REACH=60 "$PY" tool/train/track_board.py "$video" "$tmp/seq" 1 "$box" "$tmp/ref.png" > /dev/null 2>&1
READERS=both SEQ_DIR="$tmp/seq" FPS=1 SOURCE="kr_$id" OUT="$tmp/lab" \
  flutter test tool/train/label_sequence_test.dart > "$tmp/label.log" 2>&1
if [[ ! -s "$tmp/lab.counters.tsv" ]]; then log "$res	no labels"; exit 0; fi
"$PY" tool/train/colour_counters.py "$video" "$tmp/seq" "$tmp/lab.counters.tsv" 1 "$out" > /dev/null 2>&1
log "$res	$(wc -l < "$tmp/lab.counters.tsv" | tr -d ' ') counters"
