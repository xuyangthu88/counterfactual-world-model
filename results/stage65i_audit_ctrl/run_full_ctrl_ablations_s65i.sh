#!/usr/bin/env bash
set -euo pipefail
# Stage 65i Full-Budget 8-Domain Controller Ablation Queue (E2/E3/E4/E6 + Prior-Center + GMM-CEM)
# Runs strictly on 0-ECC GPU 0 (`GPU-6df20086-cca1-dced-616d-455161fbe4f3`), ~700 MiB VRAM per job.
# Zero overlap with active Stage 65f/65g jobs; zero edits to Stage 65e/65f/65g code.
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

echo "[$(date '+%F %T')] START Stage 65i Full-Budget Controller Ablation Queue on 0-ECC GPU 0"

# 1. Full 8-domain P2 missing ablations (ev=48, exact P=256 E=32 I=4; E2/E4 already completed in Stage 65f!)
$PY -u -m whatif.stage65i_audit_ctrl.eval_ctrl_ablations_s65i p2 --model b1_canon --tag full_E3_kl0 --n-events 48 --kl-lambda 0.0 --device cuda:0 > "$LOGDIR/full_p2_E3_kl0.log" 2>&1
$PY -u -m whatif.stage65i_audit_ctrl.eval_ctrl_ablations_s65i p2 --model b1_canon --tag full_gmm_cem --n-events 48 --sampler-mode gmm_cem --gmm-components 3 --device cuda:0 > "$LOGDIR/full_p2_gmm_cem.log" 2>&1

# 2. Full 8-domain P3 frozen_wm_swap ablations (n_eval=32, exact P=128 E=16 I=4, phitb=0.15)
#    Covers E2, E3, E4, E6, prior_center, gmm_cem, and prior_center+gmm_cem on all 8 official domains!
$PY -u -m whatif.stage65i_audit_ctrl.eval_ctrl_ablations_s65i p3 --model b1_canon --tag full_prior_center --n-eval 32 --init-center-mode prior_mean --kl-center-mode prior_mean --device cuda:0 > "$LOGDIR/full_p3_prior_center.log" 2>&1
$PY -u -m whatif.stage65i_audit_ctrl.eval_ctrl_ablations_s65i p3 --model b1_canon --tag full_gmm_cem --n-eval 32 --sampler-mode gmm_cem --gmm-components 3 --device cuda:0 > "$LOGDIR/full_p3_gmm_cem.log" 2>&1
$PY -u -m whatif.stage65i_audit_ctrl.eval_ctrl_ablations_s65i p3 --model b1_canon --tag full_prior_center_gmm_cem --n-eval 32 --init-center-mode prior_mean --kl-center-mode prior_mean --sampler-mode gmm_cem --gmm-components 3 --device cuda:0 > "$LOGDIR/full_p3_prior_center_gmm_cem.log" 2>&1
$PY -u -m whatif.stage65i_audit_ctrl.eval_ctrl_ablations_s65i p3 --model b1_canon --tag full_E6_notail --n-eval 32 --no-hold-tail --device cuda:0 > "$LOGDIR/full_p3_E6_notail.log" 2>&1
$PY -u -m whatif.stage65i_audit_ctrl.eval_ctrl_ablations_s65i p3 --model b1_canon --tag full_E3_kl0 --n-eval 32 --kl-lambda 0.0 --device cuda:0 > "$LOGDIR/full_p3_E3_kl0.log" 2>&1
$PY -u -m whatif.stage65i_audit_ctrl.eval_ctrl_ablations_s65i p3 --model b1_canon --tag full_E4_kap005 --n-eval 32 --kappa-gate 0.05 --device cuda:0 > "$LOGDIR/full_p3_E4_kap005.log" 2>&1
$PY -u -m whatif.stage65i_audit_ctrl.eval_ctrl_ablations_s65i p3 --model b1_canon --tag full_E2_noanc --n-eval 32 --no-anchors --device cuda:0 > "$LOGDIR/full_p3_E2_noanc.log" 2>&1

# 3. Full 4-tail-domain P1 E6 ablation + 8-domain P1 E3/E4/GMM ablations (ep=50, exact P=300 E=30 I=6)
$PY -u -m whatif.stage65i_audit_ctrl.eval_ctrl_ablations_s65i p1 --model b1_canon --tag full_E6_notail_tail4 --domains fetch_slide pusht cw_picking cw_stacking2 --n-episodes 50 --no-hold-tail --device cuda:0 > "$LOGDIR/full_p1_E6_notail_tail4.log" 2>&1
$PY -u -m whatif.stage65i_audit_ctrl.eval_ctrl_ablations_s65i p1 --model b1_canon --tag full_E3_kl0 --n-episodes 50 --kl-lambda 0.0 --device cuda:0 > "$LOGDIR/full_p1_E3_kl0.log" 2>&1
$PY -u -m whatif.stage65i_audit_ctrl.eval_ctrl_ablations_s65i p1 --model b1_canon --tag full_E4_kap005 --n-episodes 50 --kappa-gate 0.05 --device cuda:0 > "$LOGDIR/full_p1_E4_kap005.log" 2>&1
$PY -u -m whatif.stage65i_audit_ctrl.eval_ctrl_ablations_s65i p1 --model b1_canon --tag full_gmm_cem --n-episodes 50 --sampler-mode gmm_cem --gmm-components 3 --device cuda:0 > "$LOGDIR/full_p1_gmm_cem.log" 2>&1

echo "[$(date '+%F %T')] DONE Stage 65i Full-Budget Controller Ablation Queue!"
