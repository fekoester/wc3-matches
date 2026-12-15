#!/bin/bash
# Rebuild the tables from the downloaded pages and redo every analysis and figure.
# Usage: ./run_all.sh   (needs .venv: python3 -m venv .venv && .venv/bin/pip install duckdb pandas pyarrow matplotlib scikit-learn lightgbm scipy)
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
for step in "build.py --modes 1" analysis/prepare.py analysis/race_balance.py analysis/heroes.py \
            analysis/ratings.py analysis/behaviour.py analysis/predict.py; do
  echo "=== $(date +%T) $step"
  /usr/bin/time -f "    %e s, peak %M KB" $PY $step 2>&1 | grep -v "^wrote" | grep -v "Warning" || { echo "FAILED: $step"; exit 1; }
done
echo "=== $(date +%T) all done; figures in figures/, numbers in results/"
