# Pass-2 Re-verification Audit

**Overall Pass-2 Verdict: `PASS_WITH_MINOR_DISCREPANCIES`**

**22/27 items resolved.** All ten numerical corrections match the full-precision JSON. Five items retain documentation, equation, or generator-provenance discrepancies.

The audit was strictly read-only. No files were modified, no generators were executed, and no experiments were run. The excluded `block_cf_cappo_s65.py` comment was not audited.

### Evidence references

Paper paths are relative to `paper_icml/`. The following abbreviations identify the Stage 65 source records under `results/stage65/`.

| Reference | File |
|---|---|
| L | `loss_ablation_eval_s65.json` |
| P | `physical_laws_diag_s65.json` |
| W | `trained_weight_audit_s65.json` |
| V | `verification_stage65.json` |
| G | `scripts/generate_v92_tables_and_figs.py` in the paper directory |
| M | `whatif/stage65/whatif_v92_s65.py` |

## 4A. Numerical discrepancies

All differences were independently recomputed before rounding.

| Item | Status | Verified evidence |
|---|---|---|
| 4A.1 | RESOLVED | `appendix/add_results.tex:9` — PushT H5 EE Disp **+99.8%**. L:13288 |
| 4A.2 | RESOLVED | `content/results.tex:75`, `METHOD_V92_ZH.md:216` — w/o MS H1 PosEff **−5.82 pp**. L:15013,12347 |
| 4A.3 | RESOLVED | `content/results.tex:75` — w/o MS H1 M-ID-Δ **−4.76 pp**. L:25211,24527 |
| 4A.4 | RESOLVED | `content/results.tex:75`, `METHOD_V92_ZH.md:217` — w/o both H1 PosEff **−4.43 pp**. L:16346,12347 |
| 4A.5 | RESOLVED | `content/results.tex:76` — w/o inv H1 PosEff **+0.20 pp**. L:13680,12347 |
| 4A.6 | RESOLVED | `content/results.tex:79` — w/o switch H1 PosEff **−1.92 pp**. L:17679,12347 |
| 4A.7 | RESOLVED | `content/results.tex:79` — CW-Push switch benefit **+3.8 pp**. L:13317,18649 |
| 4A.8 | RESOLVED | `content/results.tex:79` — FetchPush switch benefit **+5.8 pp**. L:12717,18049 |
| 4A.9 | RESOLVED | `appendix/add_results.tex:21` — FetchSlide w/o inv **−1.0 pp**. L:14170,12837 |
| 4A.10 | RESOLVED | `appendix/add_results.tex:21` — OGB-Double w/o inv **+1.8 pp**. L:14410,13077 |

## 4B. Diagnostic definitions and denominators

| Item | Status | Verified evidence |
|---|---|---|
| 4B.1 | RESOLVED | `content/results.tex:53`, `tables/phys_graph.tex:7` — correctly distinguishes macro **90.0%/76.3%** from pooled **1846/2074 = 89.0%**, **778/921 = 84.5%**. P:15–18 |
| 4B.2 | RESOLVED | `content/results.tex:55`, `METHOD_V92_ZH.md:165` — OGB geometric thresholds of 3 cm vertical and 8 cm horizontal, 488 steps, and CW's 147 simulator contacts correctly distinguished. P:500–504,983–992 |
| 4B.3 | RESOLVED | `content/results.tex:56`, `tables/phys_graph.tex:15`, `appendix/add_results.tex:44` — adjacent block-averaged gate changes correctly distinguished from the inter-substep mechanism in `content/method.tex:101–110`. |
| 4B.4 | **REMAINING** | `content/results.tex:56`, `tables/phys_graph.tex:16`, `METHOD_V92_ZH.md:192` — sibling pair `(0,1)` and equal-variance implications **2.26×/2.25×** corrected. The flattening of passive displacement remains unspecified. `eval_physical_laws_s65.py:339–344`, P:38–42 |
| 4B.5 | RESOLVED | `content/abstract.tex:7`, `content/results.tex:11,26` — movable OBJ∪EE and H5 EE Disp **95.9% (8)**, **95.3% (7)**, Eff **57.6% (7)** correctly reported. L:12411,12711–13673 |
| 4B.6 | RESOLVED | `appendix/protocol.tex:54` — prospective branch 0 and hindsight branch 1 explicitly distinguished. L:24543,27621–27920 |
| 4B.7 | RESOLVED | `content/results.tex:31`, `appendix/add_results.tex:34` — acknowledges WhatIf CW-Push **−150.4%**, hindsight CW-Stack2 **+44.3%**, and CW-Pick **−59,244%**. L:24776,27933,27893 |
| 4B.8 | RESOLVED | `appendix/add_results.tex:7,13` — group-specific GT RMS, RMSE and R² coverage agrees with `tables/per_domain_wm_phys.tex:3`. |

## 4C. Equation and implementation discrepancies

| Item | Status | Verified evidence |
|---|---|---|
| 4C.1 | RESOLVED | `appendix/details.tex:44` — `edge_enc` width **487→448→224**. M:77–80,284–286 |
| 4C.2 | RESOLVED | `appendix/details.tex:69` — best steps **3200/4800/3600**, structural **5000**, and capped EMA schedule correctly specified. L:89–129 |
| 4C.3 | **REMAINING** | `content/method.tex:39,60`, `METHOD_V92_ZH.md:19,48` — equations now consistently use a−b and the full context includes the last action. However, both prose descriptions still describe changing a to b, and `content/introduction.tex:8` retains the incomplete context tuple. M:561,1019,1148–1150 |
| 4C.4 | RESOLVED | `content/method.tex:56–59,158`, `METHOD_V92_ZH.md:64–68,162` — prior role/domain features and inverse symlog/domain inputs documented. M:581,1041 |
| 4C.5 | **REMAINING** | `content/method.tex:110–120`, `METHOD_V92_ZH.md:120–129` — steady learned gates and OBJ-only orientation corrected. The displayed impulse equations still omit the scaling and soft clipping applied to the combined world-frame vector. M:874–885,895–896 |
| 4C.6 | RESOLVED | `content/method.tex:124–130`, `METHOD_V92_ZH.md:132` — deterministic evaluation and coincident state, carried velocity and contact latent explicitly required. M:629–645,906–918 |
| 4C.7 | **REMAINING** | `content/method.tex:142–147`, `METHOD_V92_ZH.md:144–151` — pairwise RMS and shared `pro_std` documented, but the general/state-loss description still says per-horizon variance normalization. Implementation uses clamped displacement RMS and shared proprioception standard deviation. M:414–436,1103–1109,1128–1135,1165 |
| 4C.8 | RESOLVED | `content/method.tex:211`, `appendix/details.tex:74`, `METHOD_V92_ZH.md:200–203` — entropy coefficient correctly defined as **0.015 × 0.04 = 0.0006**. |

## 4D. Generator integrity

| Item | Status | Verified evidence |
|---|---|---|
| 4D | **REMAINING** | G:165–171,180–189,236–242 now derive rewiring counts, stacked steps and no-graph contact metrics from JSON. G:555–562 validates tensor and hash parity. However, G:200,565 still hard-code zero inverse-head gradient, G:579–580 retains literal coverage counts, and G:6 still claims zero manual transcription. None of the four specified JSON records contains the gradient measurement. |

## Regenerated table verification

| Table | Status | Independent JSON comparison |
|---|---|---|
| `tables/phys_graph.tex:3–16` | RESOLVED | All reported metrics, counts and derived ratios match. P:4–42,492–505,983–992 and per-domain records. |
| `tables/ablations.tex:7–13` | **REMAINING** | All **102 numerical performance/parameter entries** match L:89–129,12343–19099,24522–26249. Line 8's `0 grad` annotation lacks JSON evidence. |
| `tables/per_domain_phys_laws.tex:5–14` | RESOLVED | All **144 numerical entries** match P:6–42,46–1028, including independently recomputed macro means and cut-selectivity medians. |
| `tables/audits.tex:5–11` | **REMAINING** | All independently checkable measurements and parity assertions match L:2–87, W:2–79,109–212,322–369 and V:2–23,45–48. Line 7's pre-run gradient claim remains unsupported by these records. |

**Final assessment:** All Pass-1 numerical discrepancies are resolved. The remaining five checklist items concern diagnostic precision, mathematical documentation and automatic provenance. No numerical mismatch was found among the independently checkable regenerated table values.