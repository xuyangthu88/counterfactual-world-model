#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=GPU-6df20086-cca1-dced-616d-455161fbe4f3
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export MUJOCO_GL=egl
export WHATIF_PY310_PYTHON=/tmp/whatif-py310-venv/bin/python
export PYTHONPATH=/tmp/whatif-s65d-sim-overlay:/NFS/T5/kailais/others/WM/whatif-pushing
cd /NFS/T5/kailais/others/WM/whatif-pushing
PY=/tmp/whatif-s65-venv/bin/python
LOGDIR=results/stage65i_audit_ctrl/logs
mkdir -p "$LOGDIR"

# 4 lightweight parallel workers (~700 MiB VRAM each, ~2.8 GB total out of 23 GB free on 0-ECC GPU 0)
# Worker A: P3 full_ref + E2_noanc (fetch_push + fetch_slide, n_eval=8 matched seeds, exact P=128 E=16 I=4)
(
  $PY -u -m whatif.stage65i_audit_ctrl.eval_ctrl_ablations_s65i p3 --model b1_canon --tag diag_full_ref --domains fetch_push fetch_slide --n-eval 8 --device cuda:0
  $PY -u -m whatif.stage65i_audit_ctrl.eval_ctrl_ablations_s65i p3 --model b1_canon --tag diag_E2_noanc --domains fetch_push fetch_slide --n-eval 8 --no-anchors --device cuda:0
) > "$LOGDIR/diag_p3_workerA.log" 2>&1 &
PID_A=$!

# Worker B: P3 E3_kl0 + E4_kap005
(
  $PY -u -m whatif.stage65i_audit_ctrl.eval_ctrl_ablations_s65i p3 --model b1_canon --tag diag_E3_kl0 --domains fetch_push fetch_slide --n-eval 8 --kl-lambda 0.0 --device cuda:0
  $PY -u -m whatif.stage65i_audit_ctrl.eval_ctrl_ablations_s65i p3 --model b1_canon --tag diag_E4_kap005 --domains fetch_push fetch_slide --n-eval 8 --kappa-gate 0.05 --device cuda:0
) > "$LOGDIR/diag_p3_workerB.log" 2>&1 &
PID_B=$!

# Worker C: P3 E6_notail + prior_center
(
  $PY -u -m whatif.stage65i_audit_ctrl.eval_ctrl_ablations_s65i p3 --model b1_canon --tag diag_E6_notail --domains fetch_push fetch_slide --n-eval 8 --no-hold-tail --device cuda:0
  $PY -u -m whatif.stage65i_audit_ctrl.eval_ctrl_ablations_s65i p3 --model b1_canon --tag diag_prior_center --domains fetch_push fetch_slide --n-eval 8 --init-center-mode prior_mean --kl-center-mode prior_mean --device cuda:0
) > "$LOGDIR/diag_p3_workerC.log" 2>&1 &
PID_C=$!

# Worker D: P3 gmm_cem + prior_center_gmm_cem
(
  $PY -u -m whatif.stage65i_audit_ctrl.eval_ctrl_ablations_s65i p3 --model b1_canon --tag diag_gmm_cem --domains fetch_push fetch_slide --n-eval 8 --sampler-mode gmm_cem --gmm-components 3 --device cuda:0
  $PY -u -m whatif.stage65i_audit_ctrl.eval_ctrl_ablations_s65i p3 --model b1_canon --tag diag_prior_center_gmm_cem --domains fetch_push fetch_slide --n-eval 8 --init-center-mode prior_mean --kl-center-mode prior_mean --sampler-mode gmm_cem --gmm-components 3 --device cuda:0
) > "$LOGDIR/diag_p3_workerD.log" 2>&1 &
PID_D=$!

echo "[DIAG-P3-S65I] Launched 4 workers on 0-ECC GPU 0: PIDs=$PID_A $PID_B $PID_C $PID_D"
wait $PID_A $PID_B $PID_C $PID_D
echo "[DIAG-P3-S65I] ALL 8 P3 PAIRED DIAGNOSTIC ARMS COMPLETED!"
