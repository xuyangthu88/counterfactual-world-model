# Stage 65c Reproducible Results Package & Master Index — `WhatIf-v9.2 (w/o L_inv)` (`ab_v92_no_inv`)

> **Auto-generated & Zero-Error Verified** directly from strict RFC-8259 JSON artifacts under [`results/stage65/`](../stage65/) by [`whatif/stage65/export_no_inv_results_package.py`](../../whatif/stage65/export_no_inv_results_package.py).
> **Main Model**: `ab_v92_no_inv` — 4-term `WhatIf-v9.2` objective **without** inverse-action loss $\mathcal{L}_{\mathrm{inv}}$, retaining $\mathcal{L}_{\mathrm{ms}}$ (`2,593,782` active trainable parameters; `2,634,495` shared-init checkpoint with zero-gradient `inv_act_head`; EMA best step `3200`; seed `6501`).
> **Final Verification Verdict**: Independent read-only Codex Pass 7 **UNCONDITIONAL PASS** ([`codex_s65c_no_inv_and_edge_baselines_pass7.md`](../stage65/codex_s65c_no_inv_and_edge_baselines_pass7.md)).

---

## 0. Provenance & Tier Legend (Zero Impersonation Guarantee)

Every table and CSV in this package carries explicit provenance tags so that **`noInv` main results** are never conflated with **`Full (+L_inv)`**, **archived v1 adapted edge baselines**, or **historical pre-v9.2 OOD physics-suite data**:

| Provenance Tag | Meaning | Primary Source(s) |
|---|---|---|
| `MAIN_NO_INV` | **Current main model**: Stage 65 `WhatIf-v9.2 (w/o L_inv)` (`wm_s65_ab_v92_no_inv.pt`, 2.59M active) | `loss_ablation_eval_s65.json`, `physical_laws_diag_s65_no_inv.json`, `protocol{1,2,3}_*_ab_v92_no_inv*.json`, `graph_edge_baselines_s65.json` |
| `COMP_FULL_PLUS_INV` | Retained 5-term comparison/ablation (`wm_s65_whatif_v92_main.pt`, `lambda_inv=0.05`, 2.63M) — **explicitly labeled, never used in place of `noInv`** | `loss_ablation_eval_s65.json`, `physical_laws_diag_s65.json`, `protocol{1,2,3}_*_whatif_v92_main.json` |
| `ABLATION_CLEAN_LOSS` / `ABLATION_STRUCTURAL` | Clean shared-init ablations (`w/o L_ms`, `w/o L_inv & L_ms`, `w/o switch msg`, `w/o graph`) | `loss_ablation_eval_s65.json`, `loss_ablation_verify_s65.json` |
| `COMP_EXTERNAL_WM` / `COMP_EXTERNAL_MFRL` | Locked Stage 65 external baselines: CF-JEPA (Prospective & Eq.6 Hindsight$^*$), Fork-JEPA, LeWM, SAC+HER | `loss_ablation_eval_s65.json`, `summary_stage65.json`, `protocol{1,2,3}_*.json`, `cem_alignment_s65.json` |
| `COMP_EDGE_V2_PAPERSPEC` | Updated paper-spec-aligned 2025–2026 edge baselines: NCII (ICLR 2025, 3.40M), SPARTAN (NeurIPS 2025, 6.17M, Soft-Path & Hard $\bar{A}$), Causal-JEPA (ICML 2026, 2.93M, official backbone + custom wrapper/probes) | `graph_edge_baselines_s65.json` |
| `ARCHIVED_EDGE_V1_ADAPTED` / `HISTORICAL_TEST_EXPOSURE_DISCLOSURE` | Preserved earlier v1 adapted NCII/SPARTAN runs (`*_adapted_v1`, 2,016/2,016 values at `0.00e+00` parity) + disclosed SPARTAN v1 step-1200 test readout | `graph_edge_baselines_s65.json`, `graph_edge_baselines_s65_v1_adapted_archive.json` |
| `HISTORICAL_PRE_V92_OOD_PHYSICS` | Earlier 9-task pre-v9.2 OOD physics suite (`BallsCF/CollisionCF` & `CoPhy` 5-block towers), used **solely** in Fig. 3 left panels `(a,d)` & `(b,e)` | `paper/data/mech_*_transfer.npz`, `paper/data/mechanism_figure_v3_noinv_stats.json` |

### Quick Navigation

- **ICML 2027 Paper**: [`paper/main.pdf`](../../paper/main.pdf) · [`paper/README.md`](../../paper/README.md) · [`paper/METHOD_V92_ZH.md`](../../paper/METHOD_V92_ZH.md)
- **Environment & Official Data Guide**: [`env/SETUP_AND_DATA.md`](../../env/SETUP_AND_DATA.md)
- **Checkpoints & SHA256 Manifest**: [`checkpoints/CHECKPOINTS.md`](checkpoints/CHECKPOINTS.md) · [`checkpoints/SHA256SUMS.txt`](checkpoints/SHA256SUMS.txt)
- **Machine-Readable CSV Package (`10` files)**: [`csv/`](csv/)
- **Consolidated Machine-Readable JSON**: [`no_inv_master_summary.json`](no_inv_master_summary.json)
- **Stage Chinese Reports**: [`65c`](../../reports/stages/65c-no-inv-switch-mechanisms-and-edge-baselines.md) · [`65b`](../../reports/stages/65b-v92-clean-loss-ablations-and-physical-laws.md) · [`65`](../../reports/stages/65-whatif-v92-audit-hardened-all8.md)
- **Read-Only Codex Audits**: [`Pass 7 (Final PASS)`](../stage65/codex_s65c_no_inv_and_edge_baselines_pass7.md) · [`Pass 6`](../stage65/codex_s65c_no_inv_and_edge_baselines_pass6.md) · [`Pass 5`](../stage65/codex_s65c_no_inv_and_edge_baselines_pass5.md) · [`Pass 4`](../stage65/codex_s65c_no_inv_and_edge_baselines_pass4.md) · [`Pass 3`](../stage65/codex_s65c_no_inv_and_edge_baselines_pass3.md) · [`Recheck`](../stage65/codex_s65c_no_inv_and_edge_baselines_recheck.md) · [`Pass 1`](../stage65/codex_s65c_no_inv_and_edge_baselines_audit.md)

---

## 1. World-Model Prediction, M-ID / M-ID-Δ Probes & RMSE (8-Domain Macro & Per-Domain)

Raw CSVs: [`01_wm_prediction_macro.csv`](csv/01_wm_prediction_macro.csv) · [`02_wm_prediction_per_domain.csv`](csv/02_wm_prediction_per_domain.csv) · [`03_probes_mid_per_domain.csv`](csv/03_probes_mid_per_domain.csv)

### 1.1 Macro Summary — Main 4-Way Comparison + Retained `Full (+L_inv)` Comparison (2,048 Test Roots)

| Horizon | Model | Tier | Active Params | All Disp / Eff $R^2$ (Eff RMSE) | EE Disp / Eff $R^2$ | Proprio Disp / Eff $R^2$ | Passive Disp $R^2$ (RMSE) | Passive Eff $R^2$ (RMSE) | Pass. M-ID / M-ID-Δ | Graph AUROC / AP |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H1 | **WhatIf-v9.2 (w/o L_inv, Main)** | `MAIN_NO_INV` | 2.59M | +90.5% / +89.3% (0.2379) | +93.0% / +92.4% | +89.7% / +84.0% | +68.55% (0.1236) | +53.92% (0.1534) | +76.38% / +42.90% | 0.938 / 0.764 |
| H1 | CF-JEPA (Prospective) | `COMP_EXTERNAL_WM` | 12.95M | +61.7% / +59.7% (0.4252) | +71.5% / +72.6% | +58.7% / +53.7% | +9.68% (0.2307) | -19.07% (0.2503) | +75.73% / -25.35% | — |
| H1 | CF-JEPA (Eq.6 Hindsight*) | `COMP_EXTERNAL_WM_HINDSIGHT` | 12.95M | +62.4% / +59.7% (0.4252) | +72.0% / +72.6% | +59.2% / +53.7% | +25.56% (0.2310) | -19.07% (0.2503) | +67.08% / -25.35% | — |
| H1 | Fork-JEPA (state-space) | `COMP_EXTERNAL_WM` | 13.56M | -28.3% / +42.3% (0.5152) | +42.2% / +59.7% | +28.2% / +24.9% | -444.03% (0.4600) | -93.25% (0.3144) | +10.55% / -2.71% | — |
| H1 | LeWM (state-space) | `COMP_EXTERNAL_WM` | 13.06M | +17.7% / +49.1% (0.4824) | +63.6% / +68.2% | +46.0% / +37.6% | -425.38% (0.4394) | -240.60% (0.3856) | +45.11% / -9.61% | — |
| H1 | WhatIf-v9.2 (+L_inv, Full Comparison) | `COMP_FULL_PLUS_INV` | 2.63M | +90.4% / +89.1% (0.2380) | +92.8% / +92.4% | +89.4% / +83.6% | +68.37% (0.1235) | +53.73% (0.1539) | +73.32% / +43.36% | 0.936 / 0.759 |
| H5 | **WhatIf-v9.2 (w/o L_inv, Main)** | `MAIN_NO_INV` | 2.59M | +92.0% / +41.5% (0.2988) | +96.0% / +58.2% (7-dom†) | +90.1% / +48.4% | +59.33% (0.2843) | +37.17% (0.3679) | -462.28% / +36.69% | 0.899 / 0.567 |
| H5 | CF-JEPA (Prospective) | `COMP_EXTERNAL_WM` | 12.95M | +81.8% / +1.1% (0.4102) | +92.2% / +35.1% (7-dom†) | +82.4% / +19.8% | +21.91% (0.4540) | -6.30% (0.4997) | -2214.56% / -3.64% | — |
| H5 | CF-JEPA (Eq.6 Hindsight*) | `COMP_EXTERNAL_WM_HINDSIGHT` | 12.95M | +81.6% / +2.8% (0.4073) | +92.1% / +34.9% (7-dom†) | +81.7% / +19.5% | +27.60% (0.4477) | -4.30% (0.4956) | -59.38% / -2.21% | — |
| H5 | Fork-JEPA (state-space) | `COMP_EXTERNAL_WM` | 13.56M | +50.9% / +4.2% (0.4071) | +70.7% / +33.5% (7-dom†) | +51.4% / +8.7% | -112.21% (0.6407) | -3.86% (0.4967) | -3089.19% / -8.48% | — |
| H5 | LeWM (state-space) | `COMP_EXTERNAL_WM` | 13.06M | +62.8% / +5.0% (0.4036) | +80.6% / +34.5% (7-dom†) | +57.2% / +6.3% | -125.65% (0.6239) | -5.36% (0.4978) | -2660.23% / -9.91% | — |
| H5 | WhatIf-v9.2 (+L_inv, Full Comparison) | `COMP_FULL_PLUS_INV` | 2.63M | +91.9% / +41.2% (0.3003) | +95.9% / +57.6% (7-dom†) | +90.0% / +48.4% | +58.60% (0.2864) | +36.89% (0.3691) | -4974.32% / +36.57% | 0.914 / 0.575 |

> **Notes**: †At Horizon H5, `EE Eff R²` is reported over the 7 non-degenerate domains (excluding `PushT` where target EE block-5 counterfactual variance collapses near zero; raw 8-domain `Robot_PosEff_R2` values are preserved in [`01_wm_prediction_macro.csv`](csv/01_wm_prediction_macro.csv)). `M-ID` / `M-ID-Δ` follow Fork-JEPA App. C.1 RidgeCV (50/50 root split, H5 `M-ID` includes `CW-Stack2` z-axis). Standardized model-space RMSE is reported above; physical-unit RMSE (`cm` / `px`) is reported below and in [`02_wm_prediction_per_domain.csv`](csv/02_wm_prediction_per_domain.csv).

### 1.2 Per-Domain Prediction & Physical-Unit RMSE — `WhatIf-v9.2 (w/o L_inv)` (`MAIN_NO_INV`)

| Domain (Unit) | Horizon | All Disp / Eff $R^2$ (Eff RMSE) | EE Disp / Eff $R^2$ (Eff RMSE) | Proprio Disp / Eff $R^2$ | Passive Disp $R^2$ (RMSE) | Passive Eff $R^2$ (RMSE) | Pass. M-ID / M-ID-Δ |
|---|---|---:|---:|---:|---:|---:|---:|
| `fetch_push` (cm) | H1 | +94.1% / +93.7% (1.35 cm) | +97.4% / +98.6% (0.80 cm) | +97.5% / +96.0% | +90.01% (1.83 cm) | +74.96% (1.74 cm) | +97.77% / +53.51% |
| `fetch_push` (cm) | H5 | +93.3% / +48.4% (7.34 cm) | +99.6% / +93.6% (1.49 cm) | +99.5% / +90.2% | +68.29% (7.95 cm) | +39.22% (10.28 cm) | +72.94% / +43.27% |
| `fetch_slide` (cm) | H1 | +94.9% / +95.2% (1.11 cm) | +97.9% / +98.6% (0.82 cm) | +95.8% / +93.7% | +92.74% (2.14 cm) | +61.74% (1.34 cm) | +97.56% / +7.22% |
| `fetch_slide` (cm) | H5 | +93.5% / +49.5% (5.45 cm) | +99.6% / +93.8% (1.20 cm) | +99.0% / +87.2% | +85.49% (8.07 cm) | +38.58% (7.61 cm) | +89.39% / +29.23% |
| `ogbench_single` (cm) | H1 | +96.1% / +94.5% (1.07 cm) | +99.2% / +99.1% (0.46 cm) | +97.1% / +95.6% | +91.82% (1.06 cm) | +88.24% (1.44 cm) | +99.88% / +87.99% |
| `ogbench_single` (cm) | H5 | +97.7% / +84.1% (2.25 cm) | +99.5% / +98.1% (0.61 cm) | +97.9% / +75.1% | +94.78% (2.23 cm) | +77.24% (3.12 cm) | +99.36% / +81.84% |
| `ogbench_double` (cm) | H1 | +95.9% / +94.4% (0.87 cm) | +99.1% / +99.0% (0.47 cm) | +97.2% / +95.7% | +91.54% (0.74 cm) | +88.52% (1.02 cm) | +99.52% / +87.05% |
| `ogbench_double` (cm) | H5 | +97.8% / +81.8% (1.92 cm) | +99.6% / +97.8% (0.65 cm) | +97.2% / +69.4% | +94.23% (1.66 cm) | +74.10% (2.30 cm) | +98.88% / +76.44% |
| `pusht` (px) | H1 | +91.9% / +91.3% (22.69 px) | +97.0% / +96.8% (18.00 px) | — (no proprio) | +66.40% (19.79 px) | +60.04% (26.56 px) | +97.01% / +69.76% |
| `pusht` (px) | H5 | +91.3% / +42.6% (25.81 px) | +99.9% / -7.06e+08% (0.15 px) | — (no proprio) | +66.31% (27.02 px) | +42.38% (36.51 px) | +75.33% / +50.49% |
| `cw_pushing` (cm) | H1 | +81.4% / +78.8% (3.22 cm) | +82.0% / +79.4% (3.65 cm) | +77.2% / +65.6% | +35.63% (0.95 cm) | +9.36% (1.25 cm) | +49.85% / +15.37% |
| `cw_pushing` (cm) | H5 | +87.5% / +8.4% (2.45 cm) | +89.5% / +10.0% (2.43 cm) | +78.1% / +6.3% | +22.16% (1.87 cm) | +3.62% (2.51 cm) | -89.88% / +0.03% |
| `cw_picking` (cm) | H1 | +85.1% / +83.1% (2.93 cm) | +85.6% / +83.8% (3.29 cm) | +81.9% / +71.2% | +41.40% (1.04 cm) | +28.55% (1.39 cm) | +47.51% / +10.89% |
| `cw_picking` (cm) | H5 | +88.3% / +9.2% (2.57 cm) | +90.6% / +6.4% (2.39 cm) | +79.6% / +4.1% | +23.84% (2.26 cm) | +13.82% (3.05 cm) | +93.35% / +4.40% |
| `cw_stacking2` (cm) | H1 | +84.7% / +83.2% (2.75 cm) | +85.4% / +84.0% (3.43 cm) | +81.0% / +70.2% | +38.85% (0.83 cm) | +19.99% (1.10 cm) | +21.96% / +11.40% |
| `cw_stacking2` (cm) | H5 | +86.5% / +7.9% (2.33 cm) | +89.4% / +7.5% (2.31 cm) | +79.3% / +6.8% | +19.58% (1.68 cm) | +8.41% (2.35 cm) | -4137.61% / +7.81% |

---

## 2. Clean Loss & Structural Ablations (Shared Init `167/167`, Seed `6501`, 2,048 Test Roots)

Raw CSV: [`04_clean_ablations_summary_and_per_domain.csv`](csv/04_clean_ablations_summary_and_per_domain.csv) · Verification JSON: [`loss_ablation_verify_s65.json`](../stage65/loss_ablation_verify_s65.json)

| Variant | Tier | Active Params | Best Step / Val Score | H1 Pass. PosEff $R^2$ (RMSE) | H1 Pass. PosDisp $R^2$ (RMSE) | H5 Pass. PosEff $R^2$ (RMSE) | H5 Pass. PosDisp $R^2$ (RMSE) | H1 M-ID / M-ID-Δ | H5 M-ID-Δ | H1 / H5 Contact AUROC (AP) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **WhatIf-v9.2 (w/o L_inv, Main)** | `MAIN_NO_INV` | 2.59M | 3200 (ema) / 0.5030 | +53.92% (0.1534) | +68.55% (0.1236) | +37.17% (0.3679) | +59.33% (0.2843) | +76.38% / +42.90% | +36.69% | 0.938 (0.764) / 0.899 (0.567) |
| WhatIf-v9.2 (+L_inv, Full Comparison) | `COMP_FULL_PLUS_INV` | 2.63M | 3200 (ema) / 0.5098 | +53.73% (0.1539) | +68.37% (0.1235) | +36.89% (0.3691) | +58.60% (0.2864) | +73.32% / +43.36% | +36.57% | 0.936 (0.759) / 0.914 (0.575) |
| WhatIf-v9.2 (w/o L_ms) | `ABLATION_CLEAN_LOSS` | 2.63M | 4800 (raw) / 0.4030 | +47.90% (0.1696) | +55.52% (0.1591) | +27.68% (0.4006) | +49.61% (0.3389) | +68.06% / +38.59% | +27.34% | 0.899 (0.729) / 0.878 (0.446) |
| WhatIf-v9.2 (w/o L_inv & L_ms) | `ABLATION_CLEAN_LOSS` | 2.59M | 3600 (ema) / 0.4456 | +49.29% (0.1651) | +59.15% (0.1498) | +32.13% (0.3857) | +53.92% (0.3114) | +74.06% / +39.51% | +31.58% | 0.912 (0.722) / 0.887 (0.487) |
| WhatIf-v9.2 (w/o switch msg) | `ABLATION_STRUCTURAL` | 2.59M | 5000 (ema) / 0.4937 | +51.80% (0.1556) | +67.67% (0.1233) | +35.34% (0.3723) | +58.31% (0.2859) | +80.62% / +42.55% | +34.12% | 0.929 (0.726) / 0.922 (0.538) |
| WhatIf-v9.2 (w/o graph) | `ABLATION_STRUCTURAL` | 1.34M | 5000 (raw) / 0.0273 | -0.25% (0.2559) | +34.99% (0.2023) | -0.36% (0.4901) | +26.69% (0.4699) | +46.06% / -1.08% | -2.73% | 0.500 (0.280) / 0.500 (0.150) |

> **Parity Audit**: All 4 clean loss ablations share `167/167` identical initial tensors (`max_diff = 0.0`), identical `batch_sha256` (`29104094e928ec55`) and `tf_sha256` (`cab34e4b9e3482d9`), and exact `inv_act_head_max_abs_grad = 0.0` when $\mathcal{L}_{\mathrm{inv}}$ is disabled. Removing $\mathcal{L}_{\mathrm{ms}}$ degrades H1/H5 Passive PosEff by `-6.02 pp / -9.49 pp` vs `ab_v92_no_inv` (`-5.82 pp / -9.21 pp` vs `Full`).

---

## 3. H1/H5 Zero-Label Contact-Edge Discovery & Updated NCII / SPARTAN / Causal-JEPA Comparison

Raw CSVs: [`05_edge_baselines_macro.csv`](csv/05_edge_baselines_macro.csv) · [`06_edge_baselines_per_domain.csv`](csv/06_edge_baselines_per_domain.csv) · Source JSONs: [`graph_edge_baselines_s65.json`](../stage65/graph_edge_baselines_s65.json) & [`graph_edge_baselines_s65_v1_adapted_archive.json`](../stage65/graph_edge_baselines_s65_v1_adapted_archive.json)

### 3.1 8-Domain Macro Summary (Paper-Spec v2 Primary Baselines + Explicitly Labeled Archived v1 & Disclosed Step-1200)

| Method | Provenance Tier | Params | H1 AUROC | H1 AP | H1 F1 (val-τ) | H1 Rewire | H5 AUROC | H5 AP | H5 F1 (val-τ) | H1 Pass. Disp / Eff $R^2$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **WhatIf-v9.2 (w/o L_inv, Main)** | `MAIN_NO_INV` | 2.59M | 0.938 | 0.764 | 0.750 | 89.8% | 0.899 | 0.567 | 0.499 | +68.6% / +53.9% |
| WhatIf-v9.2 (+L_inv, Full Comparison) | `COMP_FULL_PLUS_INV` | 2.63M | 0.936 | 0.759 | 0.738 | 90.0% | 0.914 | 0.575 | 0.490 | +68.4% / +53.7% |
| NCII Direct-Null (ICLR 2025, paper-spec v2) | `COMP_EDGE_V2_PAPERSPEC` | 3.40M | 0.730 | 0.477 | 0.512 | 65.4% | 0.610 | 0.256 | 0.247 | +35.2% / +12.9% |
| NCII h_phi (ICLR 2025, paper-spec v2) | `COMP_EDGE_V2_PAPERSPEC` | 3.40M | 0.531 | 0.318 | 0.422 | 53.1% | 0.537 | 0.168 | 0.231 | +35.2% / +12.9% |
| SPARTAN Soft-Path (NeurIPS 2025, paper-spec v2) | `COMP_EDGE_V2_PAPERSPEC` | 6.17M | 0.681 | 0.418 | 0.488 | 56.4% | 0.641 | 0.207 | 0.235 | +52.0% / +33.6% |
| SPARTAN Hard A_bar (NeurIPS 2025, paper-spec v2) (thresh-free $\ge 1$: 0.377/0.194) | `COMP_EDGE_V2_PAPERSPEC` | 6.17M | 0.583 | 0.346 | 0.424 | 13.7% | 0.527 | 0.174 | 0.228 | +52.0% / +33.6% |
| Causal-JEPA Mask-CF (ICML 2026, official backbone + custom) | `COMP_EDGE_V2_PAPERSPEC` | 2.93M | 0.673 | 0.412 | 0.471 | 53.1% | 0.604 | 0.185 | 0.240 | +44.0% / +28.5% |
| Causal-JEPA Attn (ICML 2026, unmasked custom probe) | `COMP_EDGE_V2_PAPERSPEC` | 2.93M | 0.456 | 0.272 | 0.392 | 46.5% | 0.571 | 0.174 | 0.245 | +44.0% / +28.5% |
| NCII Direct-Null (earlier adapted v1, preserved) | `ARCHIVED_EDGE_V1_ADAPTED` | 1.74M | 0.745 | 0.496 | 0.512 | 64.1% | 0.583 | 0.201 | 0.247 | +42.7% / +21.5% |
| NCII h_phi (earlier adapted v1, preserved) | `ARCHIVED_EDGE_V1_ADAPTED` | 1.74M | 0.568 | 0.321 | 0.442 | 50.9% | 0.649 | 0.180 | 0.256 | +42.7% / +21.5% |
| SPARTAN (earlier adapted v1, step 3000, preserved) | `ARCHIVED_EDGE_V1_ADAPTED` | 2.76M | 0.528 | 0.291 | 0.405 | 49.2% | 0.560 | 0.162 | 0.223 | +45.5% / +23.7% |
| SPARTAN v1 (disclosed historical step-1200 test readout) | `HISTORICAL_TEST_EXPOSURE_DISCLOSURE` | 2.76M | 0.555 | 0.321 | 0.403 | — | 0.649 | 0.175 | 0.258 | — |

### 3.2 Per-Domain Contact-Edge AP & AUROC — `WhatIf-v9.2 (w/o L_inv)` vs Paper-Spec v2 Baselines

| Domain | Horizon | WhatIf (w/o L_inv) AUROC / AP / F1 | NCII Direct-Null (v2) AUROC / AP / F1 | SPARTAN Soft-Path (v2) AUROC / AP / F1 | SPARTAN Hard A_bar (v2) AUROC / AP / F1 | Causal-JEPA Mask-CF AUROC / AP / F1 |
|---|---|---:|---:|---:|---:|---:|
| `fetch_push` | H1 | **0.909 / 0.813 / 0.755** | 0.811 / 0.686 / 0.625 | 0.610 / 0.378 / 0.542 | 0.610 / 0.389 / 0.546 | 0.532 / 0.330 / 0.521 |
| `fetch_push` | H5 | **0.946 / 0.756 / 0.677** | 0.422 / 0.068 / 0.128 | 0.506 / 0.067 / 0.147 | 0.497 / 0.075 / 0.134 | 0.674 / 0.117 / 0.145 |
| `fetch_slide` | H1 | **0.950 / 0.636 / 0.719** | 0.762 / 0.364 / 0.386 | 0.627 / 0.168 / 0.328 | 0.646 / 0.186 / 0.329 | 0.653 / 0.223 / 0.260 |
| `fetch_slide` | H5 | **0.962 / 0.255 / 0.273** | 0.501 / 0.019 / 0.035 | 0.591 / 0.030 / 0.000 | 0.547 / 0.019 / 0.044 | 0.461 / 0.017 / 0.000 |
| `ogbench_single` | H1 | **0.972 / 0.972 / 0.938** | 0.841 / 0.795 / 0.814 | 0.740 / 0.755 / 0.719 | 0.615 / 0.653 / 0.676 | 0.834 / 0.784 / 0.791 |
| `ogbench_single` | H5 | **0.954 / 0.923 / 0.850** | 0.570 / 0.416 / 0.542 | 0.595 / 0.534 / 0.538 | 0.557 / 0.458 / 0.538 | 0.616 / 0.480 / 0.577 |
| `ogbench_double` | H1 | **0.988 / 0.971 / 0.905** | 0.913 / 0.732 / 0.746 | 0.803 / 0.645 / 0.633 | 0.639 / 0.430 / 0.445 | 0.801 / 0.595 / 0.589 |
| `ogbench_double` | H5 | **0.961 / 0.905 / 0.859** | 0.748 / 0.499 / 0.505 | 0.654 / 0.400 / 0.428 | 0.578 / 0.292 / 0.355 | 0.657 / 0.341 / 0.436 |
| `pusht` | H1 | **0.883 / 0.948 / 0.885** | 0.591 / 0.788 / 0.830 | 0.597 / 0.790 / 0.838 | 0.551 / 0.738 / 0.834 | 0.636 / 0.808 / 0.830 |
| `pusht` | H5 | **0.833 / 0.800 / 0.765** | 0.518 / 0.461 / 0.639 | 0.585 / 0.518 / 0.644 | 0.535 / 0.495 / 0.658 | 0.494 / 0.460 / 0.651 |
| `cw_pushing` | H1 | **0.908 / 0.561 / 0.580** | 0.538 / 0.150 / 0.246 | 0.620 / 0.191 / 0.257 | 0.510 / 0.141 / 0.241 | 0.611 / 0.202 / 0.247 |
| `cw_pushing` | H5 | **0.914 / 0.377 / 0.417** | 0.604 / 0.062 / 0.090 | 0.660 / 0.073 / 0.092 | 0.500 / 0.046 / 0.087 | 0.468 / 0.040 / 0.082 |
| `cw_picking` | H1 | **0.931 / 0.618 / 0.630** | 0.685 / 0.181 / 0.269 | 0.765 / 0.288 / 0.380 | 0.564 / 0.153 / 0.203 | 0.705 / 0.251 / 0.355 |
| `cw_picking` | H5 | **0.849 / 0.467 / 0.090** | 0.779 / 0.506 / 0.022 | 0.854 / 0.010 / 0.000 | 0.500 / 0.003 / 0.005 | 0.779 / 0.023 / 0.028 |
| `cw_stacking2` | H1 | **0.959 / 0.598 / 0.584** | 0.699 / 0.123 / 0.177 | 0.684 / 0.130 / 0.207 | 0.532 / 0.074 / 0.119 | 0.610 / 0.105 / 0.172 |
| `cw_stacking2` | H5 | **0.772 / 0.049 / 0.061** | 0.741 / 0.014 / 0.018 | 0.680 / 0.023 / 0.031 | 0.500 / 0.003 / 0.006 | 0.688 / 0.005 / 0.000 |

> **Lead Count & Scientific Scope**: Against paper-spec v2 primary baselines, `WhatIf-v9.2 (w/o L_inv)` leads on **8/8 domains in H1 AP** and **7/8 domains in H5 AP** (trailing only paper-spec NCII Direct-Null on sparse `cw_picking` H5 AP `0.467 vs 0.506`, while leading NCII Direct-Null there in AUROC `0.849 vs 0.779` and val-F1 `0.090 vs 0.022`; SPARTAN Soft-Path reaches `0.854` AUROC). When archived v1 adapted baselines are also included, `WhatIf` leads **8/8 H1 AP** and **6/8 H5 AP** (additionally trailing v1 NCII Direct-Null on `cw_stacking2` H5 AP `0.049 vs 0.054`). All per-domain v1 numbers remain preserved in [`06_edge_baselines_per_domain.csv`](csv/06_edge_baselines_per_domain.csv).

---

## 4. Physical-Law Diagnostics & Structural Audits (`ab_v92_no_inv`, Zero Graph Labels, $\lambda_{\mathrm{asym}}=0$)

Raw CSVs: [`07_physical_laws_per_domain.csv`](csv/07_physical_laws_per_domain.csv) · [`10_audits_and_parity.csv`](csv/10_audits_and_parity.csv) · Raw Margin Array: [`physical_laws_margins_s65_no_inv.npz`](../stage65/physical_laws_margins_s65_no_inv.npz)

### 4.1 Per-Domain Stage 65 `ab_v92_no_inv` Physical-Law Diagnostics (`MAIN_NO_INV`)

| Domain | H1 Contact AUROC / AP | H5 Contact AUROC / AP | New / Lost Contact AP | H1 / H5 Rewire Acc (n) | Actuation Orient. (EE→O / O→EE) | One-Way Cut Sel. H1 / H5 | Static Cut Shift (H1) | Block \|Δē\| Switch / Steady-0 | GT ρ (H1) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fetch_push` | 0.909 / 0.813 | 0.946 / 0.756 | 0.421 / 0.679 | 90.3% (248) / 79.7% (64) | 95.5% (0.244 / 0.042) | 31.9× / 36.8× | 3.62 cm | 0.134 / 0.033 | 0.927 |
| `fetch_slide` | 0.950 / 0.636 | 0.962 / 0.255 | 0.173 / 0.639 | 89.1% (64) / 80.0% (20) | 75.4% (0.235 / 0.062) | 18.0× / 30.5× | 4.02 cm | 0.088 / 0.013 | 0.981 |
| `ogbench_single` | 0.972 / 0.972 | 0.954 / 0.923 | 0.398 / 0.743 | 95.8% (144) / 93.5% (215) | 99.3% (0.453 / 0.011) | 90.6× / 130.2× | 1.54 cm | 0.199 / 0.025 | 0.614 |
| `ogbench_double` | 0.988 / 0.971 | 0.961 / 0.905 | 0.430 / 0.687 | 94.6% (168) / 90.1% (242) | 100.0% (0.529 / 0.009) | 75.8× / 109.8× | 0.75 cm | 0.227 / 0.013 | 0.643 |
| `pusht` | 0.883 / 0.948 | 0.833 / 0.800 | 0.574 / 0.679 | 88.1% (270) / 75.9% (266) | 100.0% (0.196 / 0.005) | 61.3× / 79.6× | 6.02 px | 0.109 / 0.043 | 0.347 |
| `cw_pushing` | 0.908 / 0.561 | 0.914 / 0.377 | 0.307 / 0.841 | 84.9% (424) / 57.3% (82) | 88.5% (0.029 / 0.011) | 5.2× / 12.4× | 0.43 cm | 0.016 / 0.003 | 0.344 |
| `cw_picking` | 0.931 / 0.618 | 0.849 / 0.467 | 0.457 / 0.894 | 84.1% (334) / 33.3% (6) | 78.3% (0.049 / 0.025) | 3.8× / 12.0× | 0.37 cm | 0.030 / 0.003 | 0.286 |
| `cw_stacking2` | 0.959 / 0.598 | 0.772 / 0.049 | 0.301 / 0.842 | 91.5% (422) / 50.0% (26) | 70.6% (0.050 / 0.033) | 2.6× / 8.3× | 0.29 cm | 0.031 / 0.002 | 0.321 |
| **8-Dom Summary (`MAIN_NO_INV`)** | **0.938 / 0.764** | **0.899 / 0.567** | **0.383 / 0.751** | **89.8% (n=2074) / 70.0% (n=921)** | **Macro 88.5% / Pooled 94.4% (n=8,217)** | **25.0× / 33.7× (med.)** | **0.29–4.02 cm / 6.02 px** | **0.104 / 0.017** | **0.558** |

- **Stage 65 `ab_v92_no_inv` Multi-Object & Support Corroboration (`MAIN_NO_INV`)**: `cw_stacking2` `OBJ↔OBJ` (`n=147` sim pairs) asymmetry index contracts to **`0.402`** (`1.99×` more symmetric than active actuation); `ogbench_double` (`n=488` geometric vertical-stack steps) achieves **`70.3%`** lower→upper orientation (`1.53×`).
- **Explicit Separation of Historical Pre-v9.2 OOD Physics Suite (`HISTORICAL_PRE_V92_OOD_PHYSICS`)**: In Figure 3 (`paper/figures/mechanisms.pdf`), left panels `(a,d)` (`BallsCF/CollisionCF` elastic collision reciprocity: peak `n=1,946`, histogram `n=2,872`, median `-0.024`) and `(b,e)` (`CoPhy` 5-block gravitational support towers: gap-1/2 peak `n=4,068/2,344`, histogram `n=10,245/10,245` unclipped on `[-0.15, 0.60]`, `97.6%` forward) originate from the earlier pre-v9.2 OOD suite (preserved under `paper/data/mech_*_transfer.npz`), strictly separated from Stage 65 `ab_v92_no_inv` right panels `(c,f)` (`n=8,217` contacting pairs, `94.4%` pooled / `88.5%` macro forward, median margin `+0.209`).
- **Retained `Full (+L_inv)` Physical-Law Diagnostics (`COMP_FULL_PLUS_INV`)**: Preserved side-by-side in [`07_physical_laws_per_domain.csv`](csv/07_physical_laws_per_domain.csv) and [`physical_laws_diag_s65.json`](../stage65/physical_laws_diag_s65.json).

---

## 5. Control Protocols P1, P2, and P3 (Fresh `ab_v92_no_inv` + External Baselines + Retained `Full +L_inv`)

Raw CSVs: [`08_control_p1_p2_p3_macro.csv`](csv/08_control_p1_p2_p3_macro.csv) · [`09_control_p1_p2_p3_per_domain.csv`](csv/09_control_p1_p2_p3_per_domain.csv)

### 5.1 Three-Protocol Macro Comparison

| Model | Tier | P1 Adapted CEM (256 cases: Succ / DistRed) | P1 Vanilla CEM (128 cases) | P2 One-Shot / Retry-2 / Retry-3 / Replan-3 (384 events) | P3 Pure Policy (SubAny / Final, ms/blk) | P3 + H=3 CF-MPPI (SubAny / Final, ms/blk) |
|---|---|---:|---:|---:|---:|---:|
| **WhatIf-v9.2 (w/o L_inv, Main)** | `MAIN_NO_INV` | 55.47% / +65.2% | 28.12% | 52.60% / 61.72% / 64.32% / 39.84% | 5.47% / 4.69% (24.3 ms) | 15.62% / 10.94% (486.3 ms) |
| CF-JEPA (Prospective) | `COMP_EXTERNAL_WM` | 23.05% / +40.3% | 12.50% | 38.54% / 46.35% / 49.74% / 25.00% | 1.56% / 0.78% (4.4 ms) | 1.56% / 0.78% (82.7 ms) |
| CF-JEPA (Eq.6 Hindsight*; Replan-3 Prosp.‡) | `COMP_EXTERNAL_WM_HINDSIGHT` | — | — | 38.54% / 46.61% / 51.82% / 25.00% | — | — |
| LeWM (Native Latent) | `COMP_EXTERNAL_WM` | 19.53% / +35.9% | 14.06% | 39.32% / 45.05% / 48.96% / 23.96% | 1.17% / 0.39% (12.2 ms) | 1.17% / 0.78% (173.9 ms) |
| Fork-JEPA (Native Latent) | `COMP_EXTERNAL_WM` | 19.92% / +36.8% | 9.38% | 33.85% / 42.19% / 45.31% / 21.88% | 1.17% / 0.78% (3.1 ms) | 0.78% / 0.78% (101.3 ms) |
| SAC+HER (Model-Free) | `COMP_EXTERNAL_MFRL` | — | — | — | 3.12% / 0.00% (12.9 ms) | N/A |
| WhatIf-v9.2 (+L_inv, Full Comparison) | `COMP_FULL_PLUS_INV` | 58.20% / +67.0% | 32.03% | 54.95% / 61.98% / 64.58% / 41.15% | 10.16% / 7.42% (20.7 ms) | 22.27% / 16.02% (498.0 ms) |

### 5.2 Per-Domain Control Breakdown — `WhatIf-v9.2 (w/o L_inv)` (`MAIN_NO_INV`)

| Domain | P1 Adapted CEM (Succ / DistRed) | P1 Vanilla CEM | P2 One-Shot / Retry-3 / Replan-3 | P3 Pure Policy (SubAny / Final / Ret) | P3 + H=3 CF-MPPI (SubAny / Final / Ret) |
|---|---:|---:|---:|---:|---:|
| `fetch_push` | 34.4% / +65.3% | 18.8% | 91.7% / 97.9% / 72.9% | 12.5% / 9.4% / -11.62 | 59.4% / 40.6% / -6.16 |
| `fetch_slide` | 71.9% / +78.9% | 50.0% | 89.6% / 97.9% / 56.2% | 3.1% / 0.0% / -24.46 | 15.6% / 0.0% / -21.26 |
| `ogbench_single` | 96.9% / +87.2% | 56.2% | 77.1% / 93.8% / 56.2% | 28.1% / 28.1% / +0.28 | 46.9% / 46.9% / +0.47 |
| `ogbench_double` | 90.6% / +81.2% | 25.0% | 87.5% / 97.9% / 62.5% | 0.0% / 0.0% / +0.00 | 0.0% / 0.0% / +0.00 |
| `pusht` | 34.4% / +49.9% | 0.0% | 14.6% / 29.2% / 14.6% | 0.0% / 0.0% / +1.67 | 0.0% / 0.0% / +4.79 |
| `cw_pushing` | 46.9% / +63.4% | 43.8% | 18.8% / 35.4% / 14.6% | 0.0% / 0.0% / +0.07 | 3.1% / 0.0% / -0.91 |
| `cw_picking` | 37.5% / +48.1% | 25.0% | 22.9% / 25.0% / 18.8% | 0.0% / 0.0% / -0.13 | 0.0% / 0.0% / -0.60 |
| `cw_stacking2` | 31.2% / +47.7% | 6.2% | 18.8% / 37.5% / 22.9% | 0.0% / 0.0% / +1.18 | 0.0% / 0.0% / +2.23 |

---

## 6. Structural, Symmetry, Parity & Read-Only Codex Audits

| Audit Check | Status | Verified Value | Scope | Source |
|---|---|---|---|---|
| `active_trainable_params_no_inv` | **PASS** | `2593782` | ab_v92_no_inv (checkpoint 2,634,495 minus 40,713 zero-grad inv_act_head) | `results/stage65/trained_weight_audit_s65_no_inv.json` |
| `shared_init_alignment_loss_ablations` | **PASS** | `167/167 (max_diff=0.0)` | Full, w/o L_inv, w/o L_ms, w/o L_inv & L_ms | `results/stage65/loss_ablation_verify_s65.json` |
| `inv_act_head_max_abs_grad_no_inv` | **PASS** | `0.0` | ab_v92_no_inv (and ab_v92_no_inv_no_ms = 0.0) | `results/stage65/loss_ablation_verify_s65.json` |
| `batch_and_tf_sha256_exact_match_all6` | **PASS** | `batch=29104094e928ec55 / tf=cab34e4b9e3482d9` | All 6 WhatIf-v9.2 variants (5,000 steps) | `results/stage65/trained_weight_audit_s65_no_inv.json` |
| `zero_shortcut_18d_contact_zeroed` | **PASS** | `0.0` | 2048/2048 test roots (100%), branches k in {0,1,2}, all H=5, all 18D | `results/stage65/trained_weight_audit_s65_no_inv.json` |
| `pro_to_obj_structural_zero` | **PASS** | `0.0` | 1,792 test roots across all 7 proprioceptive domains | `results/stage65/trained_weight_audit_s65_no_inv.json` |
| `pretrain_disjoint_masks_and_gates` | **PASS** | `8/8 gates PASS` | Disjoint masks, zero shortcut, zero dead params, shared init, perm, cond SE(2), mixed hist, CUDA Graph | `results/stage65/verification_stage65.json` |
| `obj_permutation_equivariance_err` | **PASS** | `1.1920928955078125e-07` | Pre-train OGB-Double object swap | `results/stage65/verification_stage65.json` |
| `trained_conditional_se2_max_obj_pos_err` | **PASS** | `0.00014388561248779297` | Diagnostic only (16 test roots/domain, zero actions, selected M_kin heads zeroed, 25 substeps) | `results/stage65/trained_weight_audit_s65_no_inv.json` |
| `cudagraph_infer_speedup_and_fp32_parity` | **PASS** | `7.04x (pose_diff=2.38e-07)` | CEM300 H=5 CUDA Graph vs Eager | `results/stage65/verification_stage65.json` |
| `vanilla_upstream_cem_algorithmic_parity` | **PASS** | `0.0` | I=10 and I=30 vs stable-worldmodel@21446f1e | `results/stage65/cem_alignment_s65.json` |
| `dataset_7way_disjoint_and_pusht_bleed_fix` | **PASS** | `all_invariants_pass=true` | 8 domains x (8,192 train / 256 val / 256 test) + P1/P2/P3 disjoint splits | `results/stage65/dataset_audit_s65.json` |
| `manifest_replay_audit_p1_p2` | **PASS** | `P1=256 cases, P2=384 events` | Full manifest state-restoration & split-disjointness audit | `results/stage65/manifest_replay_audit_s65.json` |
| `readonly_codex_pass7_final_audit` | **PASS** | `0 blocking / 0 minor / 0 numerical regressions` | 474/474 edge table entries, 2,016/2,016 v1 archive parity, 84/84 val records, 22-page PDF | `results/stage65/codex_s65c_no_inv_and_edge_baselines_pass7.md` |

### Complete Read-Only Codex Audit Trail

| Stage / Pass | Verdict | File |
|---|---|---|
| Stage 65c **Pass 7 (Final)** | **UNCONDITIONAL PASS** (0 blocking, 0 minor, 0 numerical regressions) | [`codex_s65c_no_inv_and_edge_baselines_pass7.md`](../stage65/codex_s65c_no_inv_and_edge_baselines_pass7.md) |
| Stage 65c Pass 6 | 1 blocking wording note + 2 minor notes (resolved in Pass 7) | [`codex_s65c_no_inv_and_edge_baselines_pass6.md`](../stage65/codex_s65c_no_inv_and_edge_baselines_pass6.md) |
| Stage 65c Pass 5 | SPARTAN Eq. 7–8 attribution & wording checks | [`codex_s65c_no_inv_and_edge_baselines_pass5.md`](../stage65/codex_s65c_no_inv_and_edge_baselines_pass5.md) |
| Stage 65c Pass 4 | Paper-spec edge baseline & protocol attribution | [`codex_s65c_no_inv_and_edge_baselines_pass4.md`](../stage65/codex_s65c_no_inv_and_edge_baselines_pass4.md) |
| Stage 65c Pass 3 | Full 474/474 table & 2,016/2,016 v1 archive parity verification | [`codex_s65c_no_inv_and_edge_baselines_pass3.md`](../stage65/codex_s65c_no_inv_and_edge_baselines_pass3.md) |
| Stage 65c Pass 2 (Recheck) | Paper-spec NCII & SPARTAN remediation audit | [`codex_s65c_no_inv_and_edge_baselines_recheck.md`](../stage65/codex_s65c_no_inv_and_edge_baselines_recheck.md) |
| Stage 65c Pass 1 | Initial `ab_v92_no_inv` & v1 edge baseline audit | [`codex_s65c_no_inv_and_edge_baselines_audit.md`](../stage65/codex_s65c_no_inv_and_edge_baselines_audit.md) |
| Stage 65b Pass 1 & 2 | Clean loss ablation parity & physical-law calculation PASS | [`pass1`](../stage65/codex_s65_loss_ablation_and_paper_audit.md) · [`pass2`](../stage65/codex_s65_loss_ablation_and_paper_audit_pass2.md) |
| Stage 65 Supervisor | Initial Stage 65 GO verification | [`final_pass`](../stage65/codex_supervisor_s65_final_pass.md) · [`recheck`](../stage65/codex_supervisor_s65_recheck.md) · [`feedback`](../stage65/codex_supervisor_s65_feedback.md) |

---

## 7. Figures & Visual Artifacts Index

| Figure | Provenance Scope | Vector PDF (`paper/`) | Report PNG (`reports/`) | Generator Script |
|---|---|---|---|---|
| Fig. 1 — Causal Graph Conceptual Model | Method illustration | [`paper/figures/causal_model.pdf`](../../paper/figures/causal_model.pdf) | — | [`paper/figures/src/causal_model.tex`](../../paper/figures/src/causal_model.tex) |
| Fig. 2 — `WhatIf-v9.2 (w/o L_inv)` + `Block-CF-CAPPO` Framework | Method illustration | [`paper/figures/framework.pdf`](../../paper/figures/framework.pdf) | — | [`paper/figures/src/framework.tex`](../../paper/figures/src/framework.tex) |
| Fig. 3 — Emergent Zero-Label Physical Laws (2×3) | Left `(a,d),(b,e)`: `HISTORICAL_PRE_V92_OOD_PHYSICS` + Stage 65 pills; Right `(c,f)`: `MAIN_NO_INV` (`n=8,217`) | [`paper/figures/mechanisms.pdf`](../../paper/figures/mechanisms.pdf) | [`65c-mechanisms-no-inv.png`](../../reports/stages/assets/65c-mechanisms-no-inv.png) | [`paper/scripts/fig_mechanisms_v3_noinv.py`](../../paper/scripts/fig_mechanisms_v3_noinv.py) |
| Fig. 4 — 3-Panel Results Overview (WM / Edge Baselines / P1–P3 Control) | `MAIN_NO_INV` vs external & v2 edge baselines | [`paper/figures/results_overview.pdf`](../../paper/figures/results_overview.pdf) | [`65c-results-overview-no-inv.png`](../../reports/stages/assets/65c-results-overview-no-inv.png) | [`paper/scripts/generate_v92_tables_and_figs.py`](../../paper/scripts/generate_v92_tables_and_figs.py) |
| Fig. 5 — Per-Domain Physical-Law Diagnostics (`ab_v92_no_inv`) | `MAIN_NO_INV` across all 8 domains | [`paper/figures/physical_laws.pdf`](../../paper/figures/physical_laws.pdf) | [`65c-physical-laws-no-inv.png`](../../reports/stages/assets/65c-physical-laws-no-inv.png) | [`paper/scripts/generate_v92_tables_and_figs.py`](../../paper/scripts/generate_v92_tables_and_figs.py) |
| Stage 65b Clean Loss Ablation Plot | `MAIN_NO_INV` vs `COMP_FULL_PLUS_INV` & ablations | — | [`65b-v92-loss-ablations-and-physical-laws.png`](../../reports/stages/assets/65b-v92-loss-ablations-and-physical-laws.png) | [`whatif/stage65/render_tables_and_plots_s65.py`](../../whatif/stage65/render_tables_and_plots_s65.py) |

---

## 8. Complete File Inventory (CSV / JSON / NPZ / Paper Tables)

- **Curated CSV Tables** (`results/stage65_no_inv_package/csv/`):
  1. [`01_wm_prediction_macro.csv`](csv/01_wm_prediction_macro.csv) — 8-domain macro prediction, RMSE, M-ID/M-ID-Δ, graph AUROC/AP across all 10 world-model variants × H1/H5.
  2. [`02_wm_prediction_per_domain.csv`](csv/02_wm_prediction_per_domain.csv) — Full 8-domain breakdown (standardized + physical-unit RMSE) across all 10 variants × H1/H5.
  3. [`03_probes_mid_per_domain.csv`](csv/03_probes_mid_per_domain.csv) — Full M-ID & M-ID-Δ RidgeCV probe results (macro + 8 domains × H1/H5).
  4. [`04_clean_ablations_summary_and_per_domain.csv`](csv/04_clean_ablations_summary_and_per_domain.csv) — Clean loss & structural ablations (macro + 8 domains, Δpp vs `noInv` and vs `Full`).
  5. [`05_edge_baselines_macro.csv`](csv/05_edge_baselines_macro.csv) — H1/H5 contact-edge comparison (Main `noInv`, `Full`, paper-spec v2 NCII/SPARTAN/C-JEPA, archived v1, historical SPARTAN v1 step-1200).
  6. [`06_edge_baselines_per_domain.csv`](csv/06_edge_baselines_per_domain.csv) — Full 8-domain contact-edge AUROC/AP/val-F1/precision/recall/threshold/rewire/dynamics.
  7. [`07_physical_laws_per_domain.csv`](csv/07_physical_laws_per_domain.csv) — Full 8-domain physical-law diagnostics (`MAIN_NO_INV` + separate `COMP_FULL_PLUS_INV` comparison rows).
  8. [`08_control_p1_p2_p3_macro.csv`](csv/08_control_p1_p2_p3_macro.csv) — P1 Adapted CEM, P1 Vanilla Upstream CEM, P2 CF Rewind & Replan, P3 Block-CF-CAPPO Pure & +CF-MPPI macro summary.
  9. [`09_control_p1_p2_p3_per_domain.csv`](csv/09_control_p1_p2_p3_per_domain.csv) — Full 8-domain breakdown across all control protocols.
  10. [`10_audits_and_parity.csv`](csv/10_audits_and_parity.csv) — Complete structural, symmetry, parity, replay, and Codex Pass 7 audit summary.
- **Primary Raw JSON & NPZ Artifacts (`results/stage65/`)**:
  - Prediction & clean ablations: `loss_ablation_eval_s65.json`, `loss_ablation_verify_s65.json`, `eval_all_s65.json`, `summary_stage65.json`
  - Edge baselines & preserved v1 archive: `graph_edge_baselines_s65.json`, `graph_edge_baselines_s65_v1_adapted_archive.json`
  - Physical laws & raw margins: `physical_laws_diag_s65_no_inv.json`, `physical_laws_margins_s65_no_inv.npz`, `physical_laws_diag_s65.json` (`COMP_FULL_PLUS_INV`)
  - Control protocols: `protocol1_fork25_ab_v92_no_inv.json`, `protocol1_fork25_ab_v92_no_inv_vanilla_cem.json`, `protocol2_cf_rewind_ab_v92_no_inv.json`, `protocol3_official_cappo_ab_v92_no_inv.json`, `cem_alignment_s65.json`, plus external baseline & `whatif_v92_main` comparison JSONs
  - Audits: `trained_weight_audit_s65_no_inv.json`, `verification_stage65.json`, `dataset_audit_s65.json`, `manifest_replay_audit_s65.json`, `codex_s65c_no_inv_and_edge_baselines_pass7.md`
- **Checkpoints & SHA256 Verification**: [`checkpoints/CHECKPOINTS.md`](checkpoints/CHECKPOINTS.md) · [`checkpoints/SHA256SUMS.txt`](checkpoints/SHA256SUMS.txt)

---

### Verification Anchor (`paper/data/mechanism_figure_v3_noinv_stats.json`)
- `stage65_no_inv_actuation`: `n=8,217`, pooled forward `94.43%`, macro forward `88.45%`, median margin `+0.2085`, one-way cut median selectivity `24.96×` (H1) / `33.66×` (H5).
- `pre_v92_collision` (`HISTORICAL_PRE_V92_OOD_PHYSICS`): `n=2,872`, median `-0.0243`.
- `pre_v92_support` (`HISTORICAL_PRE_V92_OOD_PHYSICS`): `n=10,245`, forward `97.62%`.
