#!/bin/zsh
# scan_when_ready.sh <id>: waits for run.sh's download of <id> to finish
# (or fail), then runs its scan stage. For: ids | xargs -P 2 -n 1 ...
ROOT="${0:A:h:h:h:h}"
W="$ROOT/.ml/harvest/live/tmp/$1"
while [[ ! -f $W/download.done && ! -f $W/scan.done ]]; do
  pgrep -f "run.sh $1 download" > /dev/null || pgrep -f "watch?v=$1" > /dev/null || pgrep -f "harvest_live/run.sh .* download" > /dev/null || exit 1
  sleep 10
done
"$ROOT/tool/train/harvest_live/run.sh" "$1" scan
