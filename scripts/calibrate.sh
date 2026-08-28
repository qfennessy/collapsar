#!/usr/bin/env bash
# Do this BEFORE the main run. It is the single thing most likely to waste the
# day: under-train and both curves are flat, over-train and you collapse in one
# generation with no dynamics to look at.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate

CFG=${CFG:-configs/base.yaml}
collapsar prepare   --config "$CFG"
collapsar calibrate --config "$CFG" --steps 125 250 500 1000 --n-samples 1500 --clean
