#!/usr/bin/env bash
set -euo pipefail
SIM=/tmp/whatif-push-venv/bin/python
PY=work/stage7/trainenv/bin/python
# 1. Collect Stage 36 new benchmarks (CoPhy CollisionCF + CausalWorld PickAndPlace)
$SIM -m whatif.suite6.collect collisioncf --workers 20
$SIM -m whatif.suite6.collect pickandplace --workers 24
# 2. Train original 9D AND fair MC-geometry baselines on new benchmarks
$PY -m whatif.suite6.baselines both collisioncf pickandplace
# 3. Train & calibrate 7-benchmark single shared world models (2 seeds) + zero-shot unseen PickAndPlace
for kind in mc_shared7_hop3 mc_shared7_hop3_s2 mc_unseen_pickandplace6; do
  $PY -m whatif.suite6.fit "$kind"
  $PY -m whatif.suite6.fit "$kind" --calibrate
done
# 4. Evaluate & plot
$PY -m whatif.suite6.evaluate
$PY -m whatif.suite6.figures
