#!/usr/bin/env bash
set -euo pipefail
cd /NFS/T5/kailais/others/WM/whatif-pushing

# Strictly 0-ECC GPU 0 ONLY (NEVER GPUs 2/4/5/8)
export CUDA_VISIBLE_DEVICES="GPU-6df20086-cca1-dced-616d-455161fbe4f3"
export PYTHONPATH="/tmp/whatif-s65d-sim-overlay:/NFS/T5/kailais/others/WM/whatif-pushing"
PY="/tmp/whatif-s65-venv/bin/python"
LOGDIR="results/stage65i_audit_ctrl/baseline_fixes/logs"
mkdir -p "$LOGDIR"

echo "[$(date '+%F %T')] START isolated Stage 65i P0/P1-fixed baseline retrain queue on 0-ECC GPU 0"

# Priority 1: Fork-JEPA P0-1 (unified SIGReg) + P0-2 (BN running-stats freeze) + independent fork batch (strict Alg. S2 pair01)
$PY -u -m whatif.stage65i_audit_ctrl.aligned_baselines_fix_s65i train \
  --variant fork_s2_shared_fixed --seed 6501 --device cuda:0 \
  > "$LOGDIR/train_fork_s2_shared_fixed_s6501.log" 2>&1

# Priority 2: Fork-JEPA equal-budget coverage (random pair01 / pair02 per root)
$PY -u -m whatif.stage65i_audit_ctrl.aligned_baselines_fix_s65i train \
  --variant fork_h1_pairmix --seed 6501 --device cuda:0 \
  > "$LOGDIR/train_fork_h1_pairmix_s6501.log" 2>&1

# Priority 3: CF-JEPA P0-3 domain-balanced 1/8 loss (matched 5k/128 budget, grad_clip=10)
$PY -u -m whatif.stage65i_audit_ctrl.aligned_baselines_fix_s65i train \
  --variant cf_shared_balanced_5k --seed 6501 --device cuda:0 \
  > "$LOGDIR/train_cf_shared_balanced_5k_s6501.log" 2>&1

# Priority 4: LeWM P1 official arch (smoothed_dim=10, pos_emb std=1.0, lr=5e-5, clip=1.0)
$PY -u -m whatif.stage65i_audit_ctrl.aligned_baselines_fix_s65i train \
  --variant lewm_shared_fixed --seed 6501 --device cuda:0 \
  > "$LOGDIR/train_lewm_shared_fixed_s6501.log" 2>&1

# Priority 5: CF-JEPA P1 official k=1 architecture (linear in/out, fixed reversed sincos, 20k x 256, domain-balanced)
$PY -u -m whatif.stage65i_audit_ctrl.aligned_baselines_fix_s65i train \
  --variant cf_official_k1_20k --seed 6501 --device cuda:0 \
  > "$LOGDIR/train_cf_official_k1_20k_s6501.log" 2>&1

echo "[$(date '+%F %T')] DONE isolated Stage 65i P0/P1-fixed baseline retrain queue"
