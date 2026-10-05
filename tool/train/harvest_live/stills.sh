#!/bin/zsh
# stills.sh <id> ["percent ..."]: 720p stills at 30% and 60% (default) of a video (no download),
# into .ml/harvest/live/stills/<id>_{30,60}.png.
ROOT="${0:A:h:h:h:h}"
FF="$ROOT/.ml/venv/lib/python3.12/site-packages/imageio_ffmpeg/binaries/ffmpeg-macos-aarch64-v7.1"
id=$1
mkdir -p "$ROOT/.ml/harvest/live/stills"
out=$("$ROOT/.ml/venv/bin/yt-dlp" --print duration --print urls -f "bv*[height=720][vcodec^=avc1]/bv*[height=720]" -- "https://www.youtube.com/watch?v=$id" 2>/dev/null)
dur=$(print -r -- "$out" | sed -n 1p | cut -d. -f1); url=$(print -r -- "$out" | sed -n 2p)
[[ -z "$url" || "$dur" != <-> ]] && { echo "$id: no url"; exit 0; }
for q in ${=${2:-30 60}}; do
  "$FF" -v error -y -ss $(( dur * q / 100 )) -i "$url" -frames:v 1 "$ROOT/.ml/harvest/live/stills/${id}_$q.png" 2>/dev/null
done
echo "$id: ok $dur"
