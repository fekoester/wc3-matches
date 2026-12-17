#!/bin/bash
# Rebuild the tables from the downloaded pages and redo every analysis and figure.
# Usage: ./run_all.sh   (needs .venv: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt)
# Order: build -> prepare -> {race_balance, heroes, ratings, behaviour, patches, features} in parallel -> predict
# (predict needs the files written by ratings, behaviour and features).
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
LOGS=$(mktemp -d)
trap 'rm -rf "$LOGS"' EXIT
T0=$(date +%s)

run() {  # run one step, keep its output in a log, return its exit status
  local name=$1; shift
  /usr/bin/time -f "    %e s, peak %M KB" $PY "$@" > "$LOGS/$name" 2>&1
}

show() {  # print a step's log without the noise
  echo "=== $1"
  grep -v -e "^wrote" -e "Warning" -e "include_groups" "$LOGS/$1" || true
}

for step in "build:build.py --modes 1,2,4" "prepare:analysis/prepare.py"; do
  name=${step%%:*}
  if ! run "$name" ${step#*:}; then show "$name"; echo "FAILED: $name"; exit 1; fi
  show "$name"
done

pids=()
names=(race_balance heroes ratings behaviour patches race_mmr team_4v4 team_2v2 features)
for name in "${names[@]}"; do
  run "$name" "analysis/$name.py" &
  pids+=($!)
done
failed=0
for i in "${!names[@]}"; do
  if ! wait "${pids[$i]}"; then failed=1; echo "FAILED: ${names[$i]}"; fi
  show "${names[$i]}"
done
[ $failed -eq 0 ] || exit 1

if ! run predict analysis/predict.py; then show predict; echo "FAILED: predict"; exit 1; fi
show predict
echo "=== all done in $(( $(date +%s) - T0 )) s; figures in figures/, numbers in results/"
