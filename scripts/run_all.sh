#!/usr/bin/env bash
# The main run. Both arms come from ONE config file and differ in exactly one
# field, so they cannot drift apart in some setting nobody noticed.
#
# Order matters: `prepare` builds the corpus and the generation-0 model that both
# arms share. Different M0 per arm would give the two curves different origins
# and there would be nothing to compare.
#
#   STEPS=750 ./scripts/run_all.sh     # after calibrating
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate

CFG=${CFG:-configs/base.yaml}
STEPS=${STEPS:-}
COMMON=()
[[ -n "$STEPS" ]] && COMMON+=("train.steps=$STEPS")

collapsar check   --config "$CFG" --set ${COMMON[@]+"${COMMON[@]}"}
collapsar prepare --config "$CFG" --set ${COMMON[@]+"${COMMON[@]}"}

for ARM in replace accumulate; do
  collapsar run   --config "$CFG" --set "name=$ARM" "arm=$ARM" ${COMMON[@]+"${COMMON[@]}"}
  collapsar embed --config "$CFG" --set "name=$ARM" "arm=$ARM" ${COMMON[@]+"${COMMON[@]}"}
done

collapsar figures --runs runs/replace runs/accumulate --out figures
collapsar report  --runs runs/replace runs/accumulate | tee figures/metrics.md

echo
echo "Deliverable: figures/fig1_headline.png"
