# Stage 65c (`ab_v92_no_inv`) Checkpoints, SHA256 Manifest & Release Packaging

This manifest tracks **all 65 Stage 65 binary checkpoint / array files** (`64` PyTorch `.pt` checkpoints + `1` raw `.npz` margin array), separating:
1. **Directly included in Git (`10` core `MAIN_NO_INV` files, `39.73 MiB` total, max file `20.23 MiB`)** — immediately available upon `git clone` for zero-retraining evaluation of `WhatIf-v9.2 (w/o L_inv)` (`ab_v92_no_inv`) across world-model prediction, physical-law diagnostics, and Protocols 1–3.
2. **Reserved for GitHub Release assets on tag `v9.2-no-inv-stage65c` (`55` comparison / ablation / baseline files, `438.43 MiB` total)** — excluded from Git history because the aggregate size (~440 MiB) and individual external baselines (`wm_s65_fork_jepa_s65.pt` at 52.3 MiB, `wm_s65_lewm_s65.pt` at 50.4 MiB) are unsuitable for Git.

> **GitHub Release Upload Note**: This repository is published via a repo-scoped SSH deploy key (which pushes commits and annotated tags such as `v9.2-no-inv-stage65c`), while the publishing CLI account (`kailaisun`) holds `READ` REST API permission on `xuyangthu88/counterfactual-world-model`. Consequently, the core `ab_v92_no_inv` weights are committed directly in Git, and the repository owner (`xuyangthu88`) can optionally attach the remaining comparison/baseline tarballs to tag `v9.2-no-inv-stage65c` using the commands in Section 3 below. All 55 excluded checkpoints can also be deterministically re-trained from scratch using `env/SETUP_AND_DATA.md` (seed `6501`).

---

## 1. Core `ab_v92_no_inv` Weights Included Directly in Git (`10` Files)

| Path | Tier | Size (MiB) | SHA256 (first 16 hex) | Description |
|---|---|---:|---|---|
| `results/stage65/wm_s65_ab_v92_no_inv.pt` | `MAIN_NO_INV` | 20.23 | `0c01887a65eb4fc9` | Main WhatIf-v9.2 (w/o L_inv) world model (2.59M active / 2.63M shared-init, EMA best step 3200) |
| `results/stage65/physical_laws_margins_s65_no_inv.npz` | `MAIN_NO_INV` | 0.13 | `6ca2771725b659a9` | Raw active-actuation margin arrays (n=8,217 contacting EE-OBJ pairs) for Fig. 3f |
| `results/stage65/checkpoints/cappo_s65_ab_v92_no_inv_cw_picking.pt` | `MAIN_NO_INV` | 2.55 | `af5a9771c6a12342` | Protocol 3 Block-CF-CAPPO policy checkpoint for ab_v92_no_inv on cw_picking |
| `results/stage65/checkpoints/cappo_s65_ab_v92_no_inv_cw_pushing.pt` | `MAIN_NO_INV` | 2.55 | `7a221b89d6a01d67` | Protocol 3 Block-CF-CAPPO policy checkpoint for ab_v92_no_inv on cw_pushing |
| `results/stage65/checkpoints/cappo_s65_ab_v92_no_inv_cw_stacking2.pt` | `MAIN_NO_INV` | 2.68 | `51d1fb42b4493399` | Protocol 3 Block-CF-CAPPO policy checkpoint for ab_v92_no_inv on cw_stacking2 |
| `results/stage65/checkpoints/cappo_s65_ab_v92_no_inv_fetch_push.pt` | `MAIN_NO_INV` | 2.30 | `018f8978d1022561` | Protocol 3 Block-CF-CAPPO policy checkpoint for ab_v92_no_inv on fetch_push |
| `results/stage65/checkpoints/cappo_s65_ab_v92_no_inv_fetch_slide.pt` | `MAIN_NO_INV` | 2.30 | `c4fc26c94830d376` | Protocol 3 Block-CF-CAPPO policy checkpoint for ab_v92_no_inv on fetch_slide |
| `results/stage65/checkpoints/cappo_s65_ab_v92_no_inv_ogbench_double.pt` | `MAIN_NO_INV` | 2.42 | `647bd4f712de1e1a` | Protocol 3 Block-CF-CAPPO policy checkpoint for ab_v92_no_inv on ogbench_double |
| `results/stage65/checkpoints/cappo_s65_ab_v92_no_inv_ogbench_single.pt` | `MAIN_NO_INV` | 2.33 | `306892c6c15e98d1` | Protocol 3 Block-CF-CAPPO policy checkpoint for ab_v92_no_inv on ogbench_single |
| `results/stage65/checkpoints/cappo_s65_ab_v92_no_inv_pusht.pt` | `MAIN_NO_INV` | 2.24 | `aeba8ba8b893af18` | Protocol 3 Block-CF-CAPPO policy checkpoint for ab_v92_no_inv on pusht |

Verify all Git-included weights from repository root:
```bash
grep -E "(wm_s65_ab_v92_no_inv|cappo_s65_ab_v92_no_inv|physical_laws_margins_s65_no_inv)" \
  results/stage65_no_inv_package/checkpoints/SHA256SUMS.txt | sha256sum -c -
```

---

## 2. Comparison, Ablation & Baseline Checkpoints Reserved for GitHub Release (`55` Files, Not in Git)

### 2.1 World-Model, Ablation & Edge-Baseline Checkpoints (`15` Files)

| Path | Tier | Size (MiB) | SHA256 (first 16 hex) | Description |
|---|---|---:|---|---|
| `results/stage65/wm_s65_whatif_v92_main.pt` | `COMP_FULL_PLUS_INV` | 20.23 | `1c8d8ef948c6d327` | Retained 5-term Full (+L_inv, lambda_inv=0.05) comparison world model |
| `results/stage65/wm_s65_ab_v92_no_ms.pt` | `ABLATION_CLEAN_LOSS` | 20.23 | `ba35c9d2de80c1a1` | Clean loss ablation: w/o L_ms |
| `results/stage65/wm_s65_ab_v92_no_inv_no_ms.pt` | `ABLATION_CLEAN_LOSS` | 20.23 | `790a7769a17c5d6e` | Clean loss ablation: w/o L_inv & L_ms |
| `results/stage65/wm_s65_ab_v92_no_switch.pt` | `ABLATION_STRUCTURAL` | 19.93 | `6587583ae4f5bda3` | Structural ablation: w/o switch msg |
| `results/stage65/wm_s65_ab_v92_no_graph.pt` | `ABLATION_STRUCTURAL` | 10.28 | `6c090de0f5fe461c` | Structural ablation: w/o graph |
| `results/stage65/ref_init_sd_v92.pt` | `SHARED_INIT_REF` | 10.11 | `f5bc6588cb0fc09b` | Shared initial state_dict (167 tensors) for clean loss/structural ablations |
| `results/stage65/wm_s65_cf_jepa_s65.pt` | `COMP_EXTERNAL_WM` | 49.42 | `0f1557fe650b1e55` | External baseline: CF-JEPA state-space (12.95M) |
| `results/stage65/wm_s65_fork_jepa_s65.pt` | `COMP_EXTERNAL_WM` | 52.30 | `82b30280ac01eef4` | External baseline: Fork-JEPA state-space (13.56M, >50 MB) |
| `results/stage65/wm_s65_lewm_s65.pt` | `COMP_EXTERNAL_WM` | 50.38 | `9084d7853b9c8b10` | External baseline: LeWM state-space (13.06M, >50 MB) |
| `results/stage65/edge_bl_ncii_paperspec_s65.pt` | `COMP_EDGE_V2_PAPERSPEC` | 12.99 | `d1381ba13a8eb06e` | Paper-spec v2 NCII (ICLR 2025, 3.40M, step 12000) |
| `results/stage65/edge_bl_spartan_paperspec_s65.pt` | `COMP_EDGE_V2_PAPERSPEC` | 23.56 | `30433d5bc4e95d60` | Paper-spec v2 SPARTAN sparse (NeurIPS 2025, 6.17M, step 11500) |
| `results/stage65/edge_bl_spartan_dense_ref_s65.pt` | `COMP_EDGE_V2_PAPERSPEC` | 23.55 | `a004bf79e102b44f` | Paper-spec v2 SPARTAN fully-connected GECO reference (6.17M, step 9500) |
| `results/stage65/edge_bl_cjepa_s65.pt` | `COMP_EDGE_V2_PAPERSPEC` | 11.20 | `80f8db4ee7e03d19` | Causal-JEPA (ICML 2026 official backbone + custom wrapper, 2.93M, step 1800) |
| `results/stage65/edge_bl_ncii_s65.pt` | `ARCHIVED_EDGE_V1_ADAPTED` | 6.64 | `ead607783b462c58` | Preserved earlier adapted v1 NCII (1.74M, step 3000) |
| `results/stage65/edge_bl_spartan_s65.pt` | `ARCHIVED_EDGE_V1_ADAPTED` | 10.55 | `63d614e5c19d645b` | Preserved earlier adapted v1 SPARTAN (2.76M, step 3000) |

### 2.2 Protocol 3 CAPPO Comparison Checkpoints (`40` Files — Full `+L_inv` & External Baselines)

Full per-file SHA256 entries for all 40 comparison CAPPO checkpoints (`whatif_v92_main`, `cf_jepa_s65`, `fork_jepa_s65`, `lewm_s65`, `sac_her` × 8 domains; `2.24–2.68 MiB` each, `96.88 MiB` subtotal) are listed in [`SHA256SUMS.txt`](SHA256SUMS.txt).

---

## 3. Packaging & Publishing Optional GitHub Release Assets (for Repository Owner `xuyangthu88`)

If publishing the 55 comparison/ablation/baseline checkpoints onto the already-pushed git tag `v9.2-no-inv-stage65c`:

```bash
# Package comparison/ablation/baseline weights into clean tarballs (from repo root)
mkdir -p work/release_assets
tar -czf work/release_assets/stage65_ablations_and_full_wm.tar.gz \
  results/stage65/wm_s65_whatif_v92_main.pt \
  results/stage65/wm_s65_ab_v92_no_ms.pt \
  results/stage65/wm_s65_ab_v92_no_inv_no_ms.pt \
  results/stage65/wm_s65_ab_v92_no_switch.pt \
  results/stage65/wm_s65_ab_v92_no_graph.pt \
  results/stage65/ref_init_sd_v92.pt
tar -czf work/release_assets/stage65_external_wm_baselines.tar.gz \
  results/stage65/wm_s65_cf_jepa_s65.pt \
  results/stage65/wm_s65_fork_jepa_s65.pt \
  results/stage65/wm_s65_lewm_s65.pt
tar -czf work/release_assets/stage65_edge_baselines_v2_and_v1.tar.gz \
  results/stage65/edge_bl_ncii_paperspec_s65.pt \
  results/stage65/edge_bl_spartan_paperspec_s65.pt \
  results/stage65/edge_bl_spartan_dense_ref_s65.pt \
  results/stage65/edge_bl_cjepa_s65.pt \
  results/stage65/edge_bl_ncii_s65.pt \
  results/stage65/edge_bl_spartan_s65.pt
tar -czf work/release_assets/stage65_cappo_comparison_policies.tar.gz \
  results/stage65/checkpoints/cappo_s65_whatif_v92_main_*.pt \
  results/stage65/checkpoints/cappo_s65_cf_jepa_s65_*.pt \
  results/stage65/checkpoints/cappo_s65_fork_jepa_s65_*.pt \
  results/stage65/checkpoints/cappo_s65_lewm_s65_*.pt \
  results/stage65/checkpoints/cappo_s65_sac_her_*.pt

# Upload to GitHub Release on tag v9.2-no-inv-stage65c (requires repo write/admin gh token)
gh release create v9.2-no-inv-stage65c \
  work/release_assets/*.tar.gz \
  results/stage65_no_inv_package/checkpoints/SHA256SUMS.txt \
  --repo xuyangthu88/counterfactual-world-model \
  --title "Stage 65c: WhatIf-v9.2 (w/o L_inv) Full Checkpoint Bundle" \
  --notes "Core ab_v92_no_inv weights are tracked directly in git; these Release assets provide the remaining 55 comparison, ablation, edge-baseline, and Protocol 3 baseline checkpoints with SHA256SUMS.txt."
```

After downloading and extracting any Release tarball into the repository root, verify all 65 checksums with:
```bash
sha256sum -c results/stage65_no_inv_package/checkpoints/SHA256SUMS.txt
```
