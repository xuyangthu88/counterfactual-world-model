# Environment Setup, Official Data Sources, and Stage 65 (`ab_v92_no_inv`) Reproduction Guide

This guide covers full reproduction of the **Stage 65c main model `WhatIf-v9.2 (w/o L_inv)` (`ab_v92_no_inv`)** across all 8 official physical manipulation benchmarks (`fetch_push`, `fetch_slide`, `ogbench_single`, `ogbench_double`, `pusht`, `cw_pushing`, `cw_picking`, `cw_stacking2`).

> **Zero raw datasets duplicated in git:** Official upstream datasets (PushT & OGBench) and regenerated multi-hundred-MB split tensors (`data/stage63/`, `data/stage65/`) are intentionally excluded from git. Follow Section 2 below to download official sources and build the exact 7-way/8-way disjoint splits.

---

## 1. Dual-Environment Installation

Stage 65 separates the modern **PyTorch / MuJoCo / Fetch / OGBench / Matplotlib** environment (Python 3.11) from an isolated **Python 3.10 simulator worker** for `CausalWorld` (`gym==0.23.1`, `pybullet==3.2.7`) and upstream `PushT` (`pymunk==6.6.0`, `shapely==1.8.5.post1`).

### 1.1 Main Python 3.11 Environment (Training, Evaluation, Fetch/OGBench, Plotting)

```bash
uv venv --python 3.11 .venv-s65
source .venv-s65/bin/activate
uv pip install -r env/requirements-stage65-train.txt
```

### 1.2 Isolated Python 3.10 Worker Environment (CausalWorld + PushT)

```bash
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python -r env/requirements-py310-sim.txt
uv pip install --python .venv/bin/python --no-deps \
  'git+https://github.com/rr-learning/CausalWorld.git@1045277101a92c506db42704da28f6e7227d401b'
```

### 1.3 Upstream PushT Environment Source (`real-stanford/diffusion_policy`)

The PushT worker imports `diffusion_policy.env.pusht.pusht_env` from the pinned upstream commit:

```bash
mkdir -p work/stage7/upstream
git clone https://github.com/real-stanford/diffusion_policy.git work/stage7/upstream/pusht
git -C work/stage7/upstream/pusht checkout 5ba07ac6661db573af695b419a7947ecb704690f
```

### 1.4 Optional Environment Overrides

By default, `whatif/stage54/official_envs_s54.py` auto-detects `<repo>/.venv/bin/python` for the Py3.10 worker and `<repo>/work/stage7/upstream/pusht` for PushT. You can override either location explicitly:

```bash
export WHATIF_PY310_PYTHON=/path/to/py310/bin/python
export WHATIF_PUSHT_ROOT=/path/to/diffusion_policy
export MUJOCO_GL=egl
```

---

## 2. Official Raw Data Acquisition & Stage 65 Dataset Construction

### 2.1 PushT Official Replay Dataset (`diffusion_policy`)

Download the official `pusht_cchi_v7_replay.zarr` archive from Columbia's Diffusion Policy release and extract the flat `(state, action, episode_ends)` NPZ expected by `whatif/stage63/collect_official_s63.py` and `whatif/stage65/collect_official_s65.py`:

```bash
mkdir -p data/official_raw/pusht
curl -L -o data/official_raw/pusht/pusht.zip \
  https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip
unzip -q data/official_raw/pusht/pusht.zip -d data/official_raw/pusht

python - <<'PY'
from pathlib import Path
import numpy as np
import zarr

root = zarr.open('data/official_raw/pusht/pusht/pusht_cchi_v7_replay.zarr', mode='r')
np.savez_compressed(
    Path('data/official_raw/pusht/pusht_official_states_actions.npz'),
    state=np.asarray(root['data/state'][:], dtype=np.float32),
    action=np.asarray(root['data/action'][:], dtype=np.float32),
    episode_ends=np.asarray(root['meta/episode_ends'][:], dtype=np.int64),
)
print('Wrote data/official_raw/pusht/pusht_official_states_actions.npz')
PY
```

### 2.2 OGBench Official Cube-Single & Cube-Double Datasets

Download the official `cube-single-play-v0` and `cube-double-play-v0` train/val `.npz` files via the `ogbench` package into `data/official_raw/ogbench/`:

```bash
mkdir -p data/official_raw/ogbench
python - <<'PY'
import ogbench

for ds in ('cube-single-play-v0', 'cube-double-play-v0'):
    ogbench.download_datasets([ds], dataset_dir='data/official_raw/ogbench')
print('Downloaded OGBench official datasets into data/official_raw/ogbench/')
PY
```

Expected files in `data/official_raw/ogbench/`:
- `cube-single-play-v0.npz` and `cube-single-play-v0-val.npz`
- `cube-double-play-v0.npz` and `cube-double-play-v0-val.npz`

### 2.3 Build Clean Stage 63 & Stage 65 Disjoint Splits + Evaluation Manifests

```bash
# Step A: Collect clean Fetch / CausalWorld / OGBench-train Stage 63 base splits
# (8,192 train / 256 val / 256 test roots per domain, K=3 branches, H=5 blocks)
python -m whatif.stage63.collect_official_s63 \
  --domains fetch_push fetch_slide cw_pushing cw_picking cw_stacking2 ogbench_single ogbench_double \
  --splits train val test --workers 16

# Step B: Build Stage 65 velocity-bleed-free PushT + strict 7-way/8-way disjoint splits
python -m whatif.stage65.collect_official_s65 --workers 16 --audit-pusht-frame1

# Step C: Build disjoint Protocol 1 (Fork-25), Protocol 2 (CF-Rewind), and Protocol 3 manifests
python -m whatif.stage65.collect_eval_manifests_s65 --n-fork25 32 --n-rewind 48 --n-official 32 --workers 8
```

---

## 3. Reproducing Stage 65c (`ab_v92_no_inv`) Results

> **Fast Path (Zero Retraining):** The main `ab_v92_no_inv` world-model weights (`results/stage65/wm_s65_ab_v92_no_inv.pt`) and all 8 Protocol 3 CAPPO policy checkpoints (`results/stage65/checkpoints/cappo_s65_ab_v92_no_inv_*.pt`) are included directly in this repository; see [`results/stage65_no_inv_package/checkpoints/CHECKPOINTS.md`](../results/stage65_no_inv_package/checkpoints/CHECKPOINTS.md) for SHA256 verification and full baseline weights.

### 3.1 Verify Pre-Training Structural Gates & Loss-Ablation Parity

```bash
python -m whatif.stage65.verify_stage65 --device cuda:0
python -m whatif.stage65.ablation_loss_s65 verify --device cuda:0
```

### 3.2 Train Main Model `ab_v92_no_inv` (and Clean Loss/Structural Ablations)

```bash
# Shared initial state (167/167 tensors shared across Full and all clean loss ablations)
python -m whatif.stage65.train_and_eval_s65 init_ref --seed 6501 --device cuda:0

# Train main 4-term model WhatIf-v9.2 (w/o L_inv, 2.59M active params, 5,000 steps)
python -m whatif.stage65.ablation_loss_s65 train --variant ab_v92_no_inv --steps 5000 --device cuda:0

# Optional comparison/ablation runs (identical batch_sha256 & tf_sha256)
python -m whatif.stage65.train_and_eval_s65 train_whatif --variant whatif_v92_main --steps 5000 --device cuda:0
python -m whatif.stage65.ablation_loss_s65 train --variant ab_v92_no_ms --steps 5000 --device cuda:0
python -m whatif.stage65.ablation_loss_s65 train --variant ab_v92_no_inv_no_ms --steps 5000 --device cuda:0
python -m whatif.stage65.train_and_eval_s65 train_whatif --variant ab_v92_no_switch --steps 5000 --device cuda:0
python -m whatif.stage65.train_and_eval_s65 train_whatif --variant ab_v92_no_graph --steps 5000 --device cuda:0

# External 4-way world-model baselines
for bl in fork_jepa_s65 lewm_s65 cf_jepa_s65; do
  python -m whatif.stage65.train_and_eval_s65 train_baseline --variant "$bl" --steps 5000 --device cuda:0
done
```

### 3.3 Read-Only Evaluation: Prediction, Probes, Physical Laws, Structural Audits & Edge Baselines

```bash
# World-model + M-ID / M-ID-delta probes + clean loss ablations evaluation
python -m whatif.stage65.ablation_loss_s65 eval --device cuda:0

# Read-only physical-law diagnostics, raw margin NPZ & trained-weight structural audits for ab_v92_no_inv
python -m whatif.stage65.eval_no_inv_suite_s65 --device cuda:0

# Paper-spec-aligned 2025-2026 edge baselines (NCII ICLR 2025, SPARTAN NeurIPS 2025, Causal-JEPA ICML 2026)
# Use --eval-only to re-evaluate existing checkpoints strictly read-only without retraining:
python -m whatif.stage65.graph_edge_baselines_s65 --models ncii_paperspec spartan_paperspec cjepa --train-only --device cuda:0
python -m whatif.stage65.graph_edge_baselines_s65 --eval-only --device cuda:0
```

### 3.4 Protocols 1, 2, and 3 Control Evaluation (`ab_v92_no_inv`)

```bash
# Protocol 1: Adapted CEM (256 cases = 32/domain) & Vanilla Upstream CEM (128 cases = 16/domain)
python -m whatif.stage65.eval_3protocols_s65 p1 --model ab_v92_no_inv --solver-mode adapted_cem --n-eps 32 --device cuda:0
python -m whatif.stage65.eval_3protocols_s65 p1 --model ab_v92_no_inv --solver-mode vanilla_upstream_cem --n-eps 16 --device cuda:0
python -m whatif.stage65.eval_3protocols_s65 cem_align --device cuda:0

# Protocol 2: Counterfactual Rewind & Replan (384 events = 48/domain)
python -m whatif.stage65.eval_3protocols_s65 p2 --model ab_v92_no_inv --n-events 48 --device cuda:0

# Protocol 3: Block-CF-CAPPO (600 offline AWR steps + 128 online episodes, 32 eval episodes/domain)
python -m whatif.stage65.block_cf_cappo_s65 --arm ab_v92_no_inv --offline-steps 600 --online-eps 128 --eval-eps 32 --device cuda:0
```

### 3.5 Regenerate All Result Package CSVs, Paper Tables, and Figures (CPU-Only, Zero Simulator Needed)

These scripts run purely from the archived RFC-8259 JSONs and NPZ margin arrays in git:

```bash
# Regenerate curated noInv results package (CSVs + master JSON + verified index check)
python -m whatif.stage65.export_no_inv_results_package

# Regenerate all ICML paper LaTeX tables & vector figures (results_overview.pdf, physical_laws.pdf)
python paper/scripts/generate_v92_tables_and_figs.py

# Regenerate Figure 3 (mechanisms.pdf / mechanisms.png: pre-v9.2 OOD + Stage 65 ab_v92_no_inv)
python paper/scripts/fig_mechanisms_v3_noinv.py
```

---

## 4. Transitive Code Dependency Closure of `whatif/stage65`

All transitive runtime dependencies of `whatif/stage65` are tracked in this repository (verified by AST + subprocess worker audit):

- **Core Stage 65 entry points & model**: `whatif/stage65/*.py` (`whatif_v92_s65.py`, `fast_cuda_graph_v92_s65.py`, `train_and_eval_s65.py`, `ablation_loss_s65.py`, `eval_no_inv_suite_s65.py`, `eval_physical_laws_s65.py`, `graph_edge_baselines_s65.py`, `cjepa_official_predictor.py`, `baselines_s65.py`, `collect_official_s65.py`, `collect_eval_manifests_s65.py`, `eval_3protocols_s65.py`, `block_cf_cappo_s65.py`, `verify_stage65.py`, `render_tables_and_plots_s65.py`, `export_no_inv_results_package.py`).
- **Upstream stage dependencies (tracked)**:
  - `whatif/stage64/` (`block_cf_cappo_s64.py`, `collect_eval_manifests_s64.py`, `eval_3protocols_s64.py`)
  - `whatif/stage63/` (`baselines_s63.py`, `collect_official_s63.py`, `official_py310_worker_s63.py`, `fast_cuda_graph_v9_s63.py`, `train_and_eval_s63.py`, `whatif_v9_s63.py`)
  - `whatif/stage62/` (`official_rewards_s62.py`, `official_py310_worker_s62.py`, `causal_tdmpc_s62.py`, `fast_whatif_v86_s62.py`, `train_and_eval_s62.py`, `verify_stage62.py`, `whatif_v86_s62.py`)
  - `whatif/stage61/`, `whatif/stage60/`, `whatif/stage59/` (incl. `official_envs_s59.py`, `official_py310_worker_s59.py`, `fork_jepa_s59.py`, `planner_s59.py`)
  - `whatif/stage58/`, `whatif/stage57/`, `whatif/stage56/`, `whatif/stage55/`, `whatif/stage54/` (incl. `official_envs_s54.py`, `official_py310_worker_s54..s57.py`), `whatif/stage52/`, `whatif/stage49/`, `whatif/stage48/`
  - Shared utilities: `whatif/effects/`, `whatif/mechanism/`, `whatif/neural_scm/`, `whatif/crossbench/`, `whatif/simulator.py`.
