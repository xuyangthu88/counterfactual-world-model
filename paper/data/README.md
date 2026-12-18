# Provenance Notice: `paper/data/` (Historical Pre-v9.2 OOD Physics-Suite Arrays)

> **IMPORTANT PROVENANCE DISTINCTION — DO NOT CONFUSE WITH STAGE 65 `ab_v92_no_inv`!**

The three `.npz` files in this directory are **historical pre-v9.2 unsupervised 9-task physics-suite OOD outputs** preserved solely to reproduce the left two columns — Panels `(a, d)` and `(b, e)` — of Figure 3 (`paper/figures/mechanisms.pdf`) via `paper/scripts/fig_mechanisms_v3_noinv.py`:

| File | Provenance Tag | Used For |
|---|---|---|
| `mech_ballscf_transfer.npz` | `[HISTORICAL: Pre-v9.2 OOD Physics Suite]` | Fig. 3 Panels `(a, d)` elastic collision reciprocity (`BallsCF` OOD transfer) |
| `mech_collisioncf_transfer.npz` | `[HISTORICAL: Pre-v9.2 OOD Physics Suite]` | Fig. 3 Panels `(a, d)` elastic collision reciprocity (`CollisionCF` OOD transfer) |
| `mech_cophy_cumulativetransfer.npz` | `[HISTORICAL: Pre-v9.2 OOD Physics Suite]` | Fig. 3 Panels `(b, e)` 5-block gravitational support towers (`CoPhy` OOD cumulative transfer; all 10,245 margins unclipped) |
| `mechanism_figure_v3_noinv_stats.json` | `[MIXED: Explicitly Keyed by Provenance]` | Exact numerical summary separating `pre_v92_collision` / `pre_v92_support` from `stage65_no_inv_actuation` & `stage65_no_inv_multi_obj` |

All **Stage 65 `WhatIf-v9.2 (w/o L_inv)` (`ab_v92_no_inv`)** physical-law diagnostics and raw active-actuation margin data (`n = 8,217` contacting EE–OBJ pairs across all 8 official benchmarks, plus `CW-Stack2` and `OGB-Double` corroboration callouts in Fig. 3) are stored separately under:
- `../../results/stage65/physical_laws_diag_s65_no_inv.json`
- `../../results/stage65/physical_laws_margins_s65_no_inv.npz`
