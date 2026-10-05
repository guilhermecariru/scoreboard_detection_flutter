#!/bin/zsh
# Harvests labelled colour counters from one Lars Kriegel match video,
# with the score burned into the video as the labels:
#
#   tool/train/harvest_kriegel/run_one.sh <youtube id> [local video]
#
# 1. Downloads it at 720p into .ml/harvest/kriegel/tmp/<id> (or uses the
#    local video), deleted after.
# 2. Finds the board with the hall's templates (find_board_fast.py; all
#    templates for a video of an unknown hall); skips the video if none.
# 3. One decode at 1 fps (one_pass.py): follows the board, keeps its colour
#    cut-outs, stacks the score text for the OCR.
# 4. OCR (Apple Vision) of the text and of its saturation -> score record
#    (overlay.py).
# 5. Labels the counters from the record (label_kriegel_test.dart,
#    OVERLAY, LAYOUT=fixed, READERS=both, LAG=1: the edited videos cut
#    between points, the board and the text change at the same cut).
# 6. Cuts the counters in colour (cut.py) -> out_raw/<id>.npz and keeps
#    those that look like the others with that label (verify.py) ->
#    out/<id>.npz.
# Appends the outcome to .ml/harvest/kriegel/log.tsv. KEEP_TMP=1 keeps the
# tmp dir; FROM_TMP=1 then redoes steps 4-6 from it (logged again).
set -u
ROOT="${0:A:h:h:h:h}"
K="$ROOT/.ml/harvest/kriegel"
PY="$ROOT/.ml/venv/bin/python"
HK="$ROOT/tool/train/harvest_kriegel"
export PATH="$HOME/development/flutter/bin:$PATH"
id=$1
local_video=${2:-}
case "$id" in PK1UiwEmrgc|UofYbd1f5Xw|-6OLhz2Vejs|OHl1gkNJPMI) exit 0;; esac  # held out
out="$K/out/$id.npz"
tmp="$K/tmp/$id"
mkdir -p "$K/out" "$K/out_raw" "$K/records"
cd "$ROOT"
t0=$(date +%s)
log() { print -r -- "$id	$*	$(( $(date +%s) - t0 ))s" >> "$K/log.tsv"; [ -z "${KEEP_TMP:-}" ] && rm -rf "$tmp"; }

if [ -n "${FROM_TMP:-}" ]; then
  res=$(cat "$tmp/res.txt")
else
  [ -f "$out" ] && exit 0
  grep -q "^$id	" "$K/log.tsv" 2>/dev/null && exit 0
  rm -rf "$tmp"; mkdir -p "$tmp"
  if [ -n "$local_video" ]; then
    video=$local_video
  else
    if ! "$ROOT/.ml/venv/bin/yt-dlp" -q --no-warnings -f "bv*[height<=720][vcodec^=avc1]/bv*[height<=720]" \
        -o "$tmp/v.%(ext)s" -- "https://www.youtube.com/watch?v=$id" 2> "$tmp/dl.err"; then
      if grep -q "not a bot" "$tmp/dl.err"; then
        rm -rf "$tmp"; echo "blocked"; exit 3  # not logged: retry later
      fi
      log "download failed	$(head -c 120 "$tmp/dl.err" | tr '\t\n' '  ')"; exit 0
    fi
    video=$(ls "$tmp"/v.* | head -1)
  fi
  templates=("${(@f)$("$PY" "$HK/templates_for.py" "$id")}")
  res=$("$PY" "$HK/find_board_fast.py" "$video" "$tmp/ref.png" "${templates[@]}" 2>/dev/null)
  if [[ -z "$res" || "$res" == none ]]; then log "no board"; exit 0; fi
  print -r -- "$res" > "$tmp/res.txt"
  box=${res%% *}
  IFS=, read bx0 by0 bx1 by1 <<< "$box"
  bh=$(( by1 - by0 ))
  REACH=$(( bh > 60 ? bh : 60 )) "$PY" "$HK/one_pass.py" "$video" "$tmp" "$box" "$tmp/ref.png" > "$tmp/pass.log" 2>&1
  [ -z "$local_video" ] && rm -f "$video"
fi
"$ROOT/.ml/harvest/ocr_lines" "$tmp/ocr" > "$tmp/ocr.tsv" 2> /dev/null
"$ROOT/.ml/harvest/ocr_lines" "$tmp/ocr_s" > "$tmp/ocr_s.tsv" 2> /dev/null
rec=$("$PY" "$HK/overlay.py" "$tmp/ocr" "$tmp/ocr.tsv,$tmp/ocr_s.tsv" "$tmp/record.tsv" 2>&1 | tail -1)
cp "$tmp/record.tsv" "$K/records/$id.tsv" 2>/dev/null
if [[ ! -s "$tmp/record.tsv" ]]; then log "$res	no record	$rec"; exit 0; fi
rm -f "$tmp/lab.counters.tsv"
OVERLAY="$tmp/record.tsv" LAYOUT=fixed READERS=both FPS=1 LAG=1 SEQ_DIR="$tmp/seq" SOURCE="kr_$id" \
  OUT="$tmp/lab" flutter test "$HK/label_kriegel_test.dart" > "$tmp/label.log" 2>&1
lab=$(grep -E "^record:" "$tmp/label.log" | tail -1)
if [[ ! -s "$tmp/lab.counters.tsv" ]]; then log "$res	no labels	$rec	$lab"; exit 0; fi
"$PY" "$HK/cut.py" "$tmp/boards.npz" "$tmp/lab.counters.tsv" "$K/out_raw/$id.npz" > /dev/null 2>&1
ver=$("$PY" "$HK/verify.py" "$K/out_raw/$id.npz" "$out" 2>&1 | tail -1)
log "$res	$(wc -l < "$tmp/lab.counters.tsv" | tr -d ' ') counters	$ver	$rec	$lab"
