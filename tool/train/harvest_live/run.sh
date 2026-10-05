#!/bin/zsh
# Harvests labelled colour counters of a livestream's umpire-table flip
# board, labelled from the broadcaster's score overlay. Resume-safe: each
# stage leaves a marker in the work dir.
#
#   tool/train/harvest_live/run.sh <youtube id> [stage]
#
# Needs .ml/harvest/live/refs/<id>.json: "ref" still + "box" (the board in
# it, 1280x720), "region" + overlay geometry ("rows"/"sets_bg"/"points_bg",
# or "cells", or "games"; see overlay.py), "style" (glyph library), and
# for the label stage "layout" (counters on the board; label_fixed.py).
# Configs of the same hall/broadcaster are copies with another box
# (find_in_still.py finds the board in a new still). Stages:
#   download  720p avc1 into .ml/harvest/live/tmp/<id>/v.mp4 (-4: YouTube
#             asks IPv6 requests from this machine to sign in)
#   scan      key frames only: track the board, keep its colour box and the
#             overlay region (scan.py); the video is deleted afterwards
#   overlay   read the overlay -> record.tsv (stops on a style's first
#             stream: label its glyphs by eye; later streams' new glyphs
#             are labelled from the nearest known ones)
#   label     label_fixed.py -> .ml/harvest/live/out/<id>.npz; check by eye
#             with check_sheet.py (crop + whole board with the cut outlined).
#             APP_LABELLER=1: per match (chunk.py), the app's labeller with
#             OVERLAY, then colour.py (only if the app can read the board:
#             it found no layout on these small boards)
# Outcomes are appended to .ml/harvest/live/log.tsv.
set -u
ROOT="${0:A:h:h:h:h}"
L="$ROOT/.ml/harvest/live"
PY="$ROOT/.ml/venv/bin/python"
T="$ROOT/tool/train/harvest_live"
export PATH="$HOME/development/flutter/bin:$PATH"
id=$1
only=${2:-all}
cfg="$L/refs/$id.json"
W="$L/tmp/$id"
mkdir -p "$W" "$L/out" "$L/sheets"
cd "$ROOT"
log() { print -r -- "$(date +%H:%M)	$id	$*" >> "$L/log.tsv"; }
want() { [[ $only == all || $only == $1 ]]; }

if want download && [[ ! -f $W/scan.done && ! -f $W/download.done ]]; then
  if ! "$ROOT/.ml/venv/bin/yt-dlp" -q --no-warnings -N 4 \
      -f "bv*[height=720][vcodec^=avc1]/bv*[height=720]" \
      -o "$W/v.%(ext)s" -- "https://www.youtube.com/watch?v=$id" 2> "$W/download.err"; then
    log "download failed: $(tail -1 "$W/download.err" | cut -c1-120)"; exit 1
  fi
  touch "$W/download.done"
fi
[[ $only == download ]] && exit 0

if want scan && [[ ! -f $W/scan.done ]]; then
  video=$(ls "$W"/v.* 2>/dev/null | grep -v part | head -1)
  [[ -z $video ]] && { log "no video"; exit 1; }
  if ! "$PY" "$T/scan.py" "$video" "$cfg" "$W" > "$W/scan.log" 2>&1; then
    log "scan failed: $(tail -1 "$W/scan.log")"; exit 1
  fi
  touch "$W/scan.done"
  rm -f "$W"/v.*
  log "scan: $(tail -1 "$W/scan.log")"
fi

if want overlay && [[ ! -f $W/overlay.done ]]; then
  "$PY" "$T/overlay.py" shapes "$W/cells.npz" "$cfg" "$W/shapes" > "$W/shapes.log" 2>&1
  style=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["style"])' "$cfg")
  if [[ ! -s $L/styles/$style/labels.json ]]; then
    log "first stream of style $style: label $W/shapes/shapes.png into $L/styles/$style/labels.json"; exit 2
  fi
  # New shapes of a known font: labelled from the nearest labelled ones
  # (review sheet: shapes/review.png; unsure ones stay unread).
  (cd "$T" && "$PY" autolabel.py "$style" "$W/shapes/review.png" --write) >> "$W/shapes.log" 2>&1
  "$PY" "$T/overlay.py" read "$W/cells.npz" "$cfg" "$W/record.tsv" > "$W/overlay.log" 2>&1
  touch "$W/overlay.done"
  log "overlay: $(cat "$W/overlay.log")"
fi

if want label && [[ ! -f $W/label.done ]] && [[ -z ${APP_LABELLER:-} ]] && \
    ! grep -q '"layout"' "$cfg"; then
  # Mark the counters first (board_grid.py, centroids.py), then rerun.
  log "needs layout"; exit 3
fi
if want label && [[ ! -f $W/label.done ]]; then
  if [[ -n ${APP_LABELLER:-} ]]; then
    # The app's labeller (needs the app's reader to read the board).
    rm -rf "$W/chunks"
    "$PY" "$T/chunk.py" "$W" 0.6 > "$W/chunk.log" 2>&1
    for d in "$W"/chunks/m*(N/); do print -r -- "$d"; done | \
      xargs -P 2 -I{} zsh -c 'cd "$0"; [ -f "$1/lab.counters.tsv" ] || READERS=both LAYOUT=fixed LAG=1 FPS=1 \
        SEQ_DIR="$1/seq" OVERLAY="$1/overlay.tsv" SOURCE="live_$2_${1:t}" OUT="$1/lab" \
        flutter test tool/train/label_sequence_test.dart > "$1/label.log" 2>&1' "$ROOT" {} "$id"
    cat "$W"/chunks/m*/lab.counters.tsv(N) > "$W/counters.tsv"
    "$PY" "$T/colour.py" "$W" "$W/counters.tsv" "$L/out/$id.npz" > "$W/label.log" 2>&1
  else
    # Fixed layout from the config, sides from the board's changes.
    "$PY" "$T/label_fixed.py" "$W" "$cfg" "live_$id" "$L/out/$id.npz" > "$W/label.log" 2>&1
  fi
  "$PY" "$T/sheet.py" "$L/out/$id.npz" "$L/sheets/$id.png" 36 1 > /dev/null 2>&1
  touch "$W/label.done"
  log "label: $(tail -1 "$W/label.log")"
fi
