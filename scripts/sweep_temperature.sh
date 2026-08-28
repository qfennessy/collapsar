#!/usr/bin/env bash
# Optional second axis. Only run this if the two main arms are already done.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate

CFG=${CFG:-configs/sweep_temperature.yaml}
TEMPS=${TEMPS:-"0.7 0.85 1.0 1.15"}

RUNS=()
for T in $TEMPS; do
  collapsar run --config "$CFG" --set "name=temp_$T" "sample.temperature=$T"
  RUNS+=("runs/temp_$T")
done

collapsar figures --runs "${RUNS[@]}" --sweep "${RUNS[@]}" --out figures/sweep
