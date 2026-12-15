# Stage 61 Independent Read-Only Audit

## 1. Overall verdict — `FAIL (Fixes Required)`

**The zero-shortcut architecture, causal history processing, measured acceleration, and locked control comparisons pass inspection.** The report requires corrections to its SE(2) claims, baseline parameter counts, numerical comparisons, reward descriptions, and several scientific conclusions.

All six requested source files, all 17 requested JSON files, the Markdown report, and the PNG were inspected. No files were modified.

## 2. Per-item checklist

References below use `L` for lines in `61-se2-equivariant-v85.md`, `W` for `trained_weight_audit_s61.json`, `S` for `summary_stage61.json`, and `D` for `decomposed_r2_s61.json`.

### A. Scientific and structural integrity

- **[PASS] Pure graph and disjoint masks.** `stage60/whatif_v84_s60.py:53–75` constructs disjoint kinematic and contact masks. Independent inspection of all 2,048 test-root role tensors confirmed zero overlap and zero direct PROPRIO–OBJ connectivity. `verification_stage61.json:2–13` agrees.
- **[PASS] `pro_to_ee_con` bridge.** `whatif_v85_s61.py:699–703` requires an active slot-6 kinematic edge and an EE receiver. The subsequent OBJ-specific selection independently excludes the bridge from OBJ. The sparse implementation preserves both restrictions at `fast_whatif_v85_s61.py:202–210,440`.
- **[PASS] Exact zero shortcut.** `train_and_eval_s61.py:287–321` suppresses contact gates and checks branches 1–2 and 2–3 across all five horizons and 18 channels. `W:31–38` records **2,048/2,048 roots, maximum difference exactly `0.0`**, with H1 PosEff falling from `43.429235%` to `−0.027903%`.
- **[PASS] Neural dynamics and split hygiene.** No benchmark-specific dynamics branches or hardcoded rigid-body response laws were found in the model. Training and checkpoint selection use train/validation data (`train_and_eval_s61.py:76–84,160–197`). Test loading occurs in evaluation and auditing. No evidence of test-set tuning was found.
- **[PASS] Causal NeuralExo and parity.** `whatif_v85_s61.py:514–567,1022–1032,1056–1075` excludes future observations from inference. Teacher forcing uses only preceding states relative to its prediction target (`1191–1228`). Direct checkpoint inspection confirmed exactly 16 additional `neural_exo_*` keys and identical complete batch and teacher-forcing hashes across all five variants, consistent with `W:2–29`.
- **[FAIL] Strict SE(2) claims.** `whatif_v85_s61.py:65–74` falls back to the fixed world direction `(1,0)` when both horizontal displacement and velocity are sufficiently small. This breaks unconditional yaw equivariance. Additionally, the proprioceptive exogenous head consumes world-dependent `h_k` (`962–968`).
- **[FAIL] Gate 6 versus trained-weight interpretation.** The numerical results are correctly transcribed, but the verification scopes differ materially.

| SE(2) maximum error | Initialization | Trained weights |
|---|---:|---:|
| Position | 5.66244e−6 | 2.12312e−3 |
| Rotation 6D | 9.19402e−6 | 1.48898e−3 |
| Velocity | 2.22027e−6 | 1.89960e−3 |
| Edge probability | 1.10269e−6 | 1.80078e−3 |

Gate 6 uses four CW-Push validation roots and explicitly asserts `<1e-5` (`verify_stage61.py:164–198`). The trained audit uses 16 test roots per domain, zero actions, and selected zeroed kinematic heads, with **no acceptance assertion** (`train_and_eval_s61.py:358–393`, `W:296–355`). Neither establishes exact equivariance of the complete trained model.

### B. Acceleration and locked-protocol fairness

- **[PASS] Dense–sparse FP32 parity.** All eight domains satisfy `<1e-5`. Eager maximum is `9.5367431640625e−7`, compiled maximum is `1.430511474609375e−6`. The comparison covers four validation roots per domain and pose outputs (`fast_whatif_v85_s61.py:551–570`, `fast_sparse_v85_verify.json:5–41`).
- **[PASS] Track A.** Both manifests, action statistics, objective weights, planning budgets and `diff_steps=0` match Stage 60 (`controllers_s61.py:103–128`). All ten Stage 61 result files have matching episode seeds and initial distances against their frozen Stage 60 counterparts.
- **[PASS] Track B.** The inherited controller, 600-step offline warm-start, 128 online episodes, 32 evaluation seeds and shared wrapper match Stage 60 (`controllers_s61.py:158–249`, `stage60/causal_tdmpc_s60.py:52–53,646–753`).
- **[PASS] Frozen results and aggregation.** All 17 inherited prediction entries match Stage 60 on both splits. All 18 reused Track A summaries and five Track B baselines match Stage 60 exactly. No cross-unit return averaging was found (`summarize_and_plot_s61.py:87–125`).
- **[FAIL] Reward disclosure.** OGB-Double's 400-step wrapper versus upstream 500 is correctly disclosed. The Fetch and PushT descriptions contain errors detailed below.
- **[NOTE] Reproducibility boundary.** Track B environment seeds match, although stochastic actor sampling uses the global Torch RNG (`causal_tdmpc_s60.py:169–175,576–580`). Complete stochastic-stream identity is unverified. The read-only Git diff approval request failed, so baseline integrity was established through direct artifact comparisons.

### C. Numerical exactness and reporting

| Report section | Result | Finding |
|---|---|---|
| Headlines, L5–9 | **[FAIL]** | Rounding errors and overbroad record claims |
| Table 2, L55–62 | **[FAIL]** | Recorded values match, but SE(2) status and ratio interpretation require qualification |
| Table 3.1, L74–85 | **[FAIL]** | All 204 metric entries match. Three parameter counts are incorrect |
| Table 3.2, L91–98 | **[PASS]** | All 96 metric entries match, including physical units |
| Table 4, L117–126 | **[FAIL]** | Latencies and speedups match. Error bound and benchmark configuration require correction |
| Table 5.1, L138–150 | **[PASS]** | All 104 metric entries match |
| Table 5.2, L158–166 | **[FAIL]** | All 162 numerical entries match. Reward labels are incorrect |
| PNG | **[PASS]** | Exists, readable, **555,754 bytes, 2816 × 1984 pixels** |

**All 566 prediction and control metric entries cross-checked above match their raw JSON values at the displayed precision.**

- **[PASS] Remaining target gap.** Full `43.429235%` and no_delta `44.353197%` correctly yield gaps of `6.57pp` and `5.65pp` (`S:2090,2294`).
- **[PASS] Fetch regressions.** FetchPush `74.29% → 71.21%` and FetchSlide `63.17% → 49.80%` are correctly disclosed (`D:38555,38685,44800,44930`).
- **[PASS] Official failures.** OGB-Single, OGB-Double, CW-Pick and CW-Stack2 each have zero SubAny and Final success (`track_b_s61_whatif_v85_full.json:38–63,90–115`).
- **[PASS] Control headline arithmetic.** `57.81%` earlyStop, `33.59%` finHold, `15.23%` SubAny, `10.94%` Final, `28×` Final advantage, four domains with nonzero SubAny, and five improved returns are supported.

## 3. Required fixes

| # | Location | Exact correction |
|---|---|---|
| 1 | L5, L30–40, L60, L173 and PNG title | Restrict equivariance claims to the conditional contact construction and object-side exogenous correction. Disclose the fixed-axis fallback, fixed-base kinematics, and trained deviations. Remove the unconditional exact-model claim and distinguish the trained diagnostic from Gate 6's thresholded PASS. |
| 2 | L40, L45 | NeuralExo uses the latest transition **plus recurrent history**, including `t−2 → t−1`. Identical shared initialization is established for Full/No-Exo. All five share the seed and sampling hashes, with different module inventories. |
| 3 | L6 | Correct H5 PosEff improvement from `+1.71pp` to **`+1.72pp`** (`S:1630,2140`) and OGB-Double from `+2.72pp` to **`+2.71pp`** (`D:38945,45190`). |
| 4 | L9, L104 | Correct both Track A differences to **`+3.91pp`** and **`−3.91pp`** respectively. The exact magnitude is `3.90625pp` (`S:4860,4904,4921`). |
| 5 | L8, L62 | Label `7.29×` as the **mean of domain-specific ratios**. The ratio of the displayed aggregate probabilities is **`5.20×`** (`W:48–50`, `stage59/train_and_eval_s59.py:403–405,495–501`). |
| 6 | L80, L81, L83 | Correct v8.4 No-Exo to **3.01M** (3,013,081), v8.3.1 Full to **1.73M** (1,734,627), and Fork-JEPA ForksOnly to **13.06M** (13,057,206). Evidence in `trained_weight_audit_s60.json:304–305` and `trained_weight_audit_s59.json:301–302,357–358`. |
| 7 | L9, L118–126, L174 | Replace `≤1.43e−6` with **`≤1.431e−6`** or `≈1.43e−6`. Disclose that the pure rollout benchmark uses BF16 autocast and `exo_weight=0.0` (`fast_whatif_v85_s61.py:572–590`). The FP32 verification uses `exo_weight=1.0`. No end-to-end planner-output parity measurement is recorded. |
| 8 | L154, L158–159, L162 | Fetch uses **dense summed negative goal distance**, not sparse negative step count (`official_envs_s59.py:75–76,652–658`). PushT uses **`diffusion_policy.PushTEnv`**, with cumulative `clip(coverage/0.95,0,1)` and success `coverage > 0.95` (`official_py310_worker_s59.py:103–106,160–167`, upstream `pusht_env.py:131–133,316`). |
| 9 | L20, L107 | Correct CW contact-edge counts to **10/10/19** for Push/Pick/Stack2. Stage 60 used a globally normalized edge mean (`whatif_v84_s60.py:949–958`). Correct the five-step CW duration to **0.20s** (`official_py310_worker_s59.py:13–16`). The reported maximum displacement of 5.75 units is supported. |
| 10 | L6, L103–107, L175 | Qualify record and causal-attribution language. v8.4 No-Exo `43.433655%` slightly exceeds v8.5 Full `43.429235%` (`S:1682,2090`). No-Graph also disables NeuralExo (`verify_stage61.py:50–54`). Its predicted effect difference is zero, while its R² is `−0.027903%`. The stated oracle-probe results lack supporting artifacts in the inspected files. |
| 11 | L179, L183 | Remove the claim that CW-Pick return continues rising. It falls from `+0.30533` to `+0.15467` (`S:5338,5232`). At the reported no_delta five-domain score, a CW mean of exactly `35%` yields `48.99%` overall, and exceeding `50%` requires CW above `37.7053%` with other domains unchanged (`S:4324`). |
| 12 | `summarize_and_plot_s61.py:132,175,250` | Correct the PNG's exact-equivariance title, replace the understated `≤2.1e−3` bound with `≈2.12e−3`, and spell out **25 substeps** and **400 steps** to avoid implying seconds. |

**Final disposition — FAIL (Fixes Required).** The principal measured results are supported. The identified failures concern scientific scope, numerical precision and reporting accuracy.