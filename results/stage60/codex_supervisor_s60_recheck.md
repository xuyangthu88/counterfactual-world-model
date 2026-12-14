## Stage 60 rev2 audit — `f905514` vs `69bc52d`

**Overall verdict: FAIL — all seven numerical table corrections pass, but several factual inconsistencies remain.**

I inspected the [commit diff](https://github.com/xuyangthu88/counterfactual-world-model/compare/69bc52d..f905514) through GitHub and cross-checked the local report, implementation, JSON results, and regenerated figure. No files were modified.

Line references use **R** for the report, **P** for `summarize_and_plot_s60.py`, and **T** for `train_and_eval_s60.py`.

### Numerical corrections

| Prior finding | Verdict | Verified rev2 value |
|---|---|---|
| Validation `tr_rot045_d2` weight | PASS | `w_vel=0.65` — R145 |
| LeWM PushT final | PASS | 0.0% (0/32) — R164 |
| LeWM OGB-Single final | PASS | 3.1% (1/32) — R164 |
| LeWM OGB-Double final | PASS | 6.2% (2/32) — R164 |
| Fork-JEPA FetchPush final | PASS | 3.1% (1/32) — R165 |
| Fork-JEPA OGB-Single final | PASS | 3.1% (1/32) — R165 |
| Fork-JEPA OGB-Double final | PASS | 0.0% (0/32) — R165 |
| CT RMSE reduction | PASS | Recomputed **22.5513%**, correctly reported as 22.55% — R16, 96, 228 |
| Stage 59 contact sampling | PASS | `cp=0.60` — R228 |
| PushT improvement | PASS | 12.5% → 37.5% = **3×** — R17, 133 |
| Seven-domain `ep_pro_to_ee` | PASS | H1 mean 0.80803044, eight-domain mean 0.70702664 — R120 |

### Implementation and factual qualifications

| Prior finding | Verdict | Evidence |
|---|---|---|
| FP32 tolerance vs bit-exact | **FAIL** | R15, 39 correctly specify numerical tolerance and missing v8.4 compiled equivalence. P4 still claims “bit-exact”; P178 and the figure state `≤9.5e-7`, below the recorded `9.54e-7`. |
| Sparse aggregation | PASS | `einsum` scatter aggregation — R33 |
| PushT legal edges | PASS | 10 directed edges, including eight wall edges — R29 |
| Track A optimizer vs objective symmetry | PASS | R169 explicitly distinguishes shared optimization from latent MSE and entity-space costs. |
| Joint calibration and refinement | PASS | R132–145 acknowledge joint calibration and disabled test-time refinement. All 26 test configurations record `diff_steps=0`. |
| Trust-region default | PASS | Both refinement configurations correctly specify `trust_w=0.35` — R138, 144–145 |
| JEPA final-hold nuance | PASS | CF-JEPA 2.73% → 2.34% and Fork-JEPA 1.95% → 1.17% correctly disclosed — R169 |
| Expert replay assertion | PASS | R204 correctly states `<1e-4` without claiming a measured zero maximum. |
| OGB-Double horizon | **FAIL** | R177, 186 correctly disclose 400 vs upstream 500. R3, 5, 275–276, 291 retain blanket full-horizon wording, and P256 still labels the figure “Strict Native Reward/Horizon.” |
| Block-endpoint proxy rewards | PASS | R176 correctly distinguishes native evaluation rewards from HER/Dyna/planning approximations and omitted CausalWorld terms. |
| SAC+HER update differences | **FAIL** | R175 correctly identifies the planning and Dyna differences, but its claim of 75/25 replay throughout is inaccurate. `causal_tdmpc_s60.py:493–504` uses offline-only replay below 32 online transitions and enables Dyna from 16 transitions. |
| PushT coverage reward | PASS | Clipped coverage divided by 0.95, success strictly `>0.95` — R187, P261 and regenerated figure |
| CF-JEPA Table 16 | PASS | Third attempt after two retries, with no-disturbance gains of +13–58 pp — R261 |
| CF-JEPA Table 17 | **FAIL** | R265 correctly limits losses to consecutive replanning. R20 and R270 still generalize no-disturbance degradation. |
| Latency runner alignment | PASS | T484–543 now uses Colored-MPPI, matching all nine model labels, budget, `diff_steps=0`, and `ms_mean/ms_std` schema. |
| Historical GPU provenance | **FAIL** | T540–542 adds `gpu_name` for subsequent runs. Both committed benchmark JSONs still lack device identity, leaving R40–42’s hardware attribution unverified. |

**Conclusion:** The seven original table discrepancies and all three derived numerical errors are corrected. The assertion at R297 that every prior factual discrepancy has been resolved remains unsupported.