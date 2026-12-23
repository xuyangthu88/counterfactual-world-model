# Stage 65f Staged Report #2: Q3 8x Scaling Proof, Full Protocol 2 AC-MPC & Direct Causal Contact Ablation, Early P1/P3 & B1 Ablation Curves

- **Date**: `2026-12-23`
- **Seed Policy**: Single-seed `6501` verification first (no multi-seed `6502/6503`).
- **Core Narrative Guardrail**: Causal Graph Construction $\to$ Factual Trajectory Abduction $\to$ Causal-Graph Counterfactual Prediction $\to$ Improved Counterfactual Prediction in Non-Smooth Contact Physics; unified concise AC-MPC strictly tests decision-making gain (zero intent head, zero GAT, zero PPO).
- **Supervision & Verification Disclosure**: Historical pre-logout Claude Code Design (Round 1, `16:19 +08`) and AC-MPC Audits (Pass 1 `FAIL` at `16:49 +08`; Pass 2 `PASS_WITH_CAVEATS` at `17:10 +08`) were completed and all conditions (`N1–N4, N6`) verified (`acmpc_verify_s65f.json`: `ALL 8 COMPREHENSIVE CHECKS PASS`) before launching any control experiment. Per the user's `20:16 +08` directive (*"claude现在退出登录了，不用claude讨论了，但是不要偏离核心叙事线"*), no further Claude calls are made; the failed `19:42` Round 2 call is permanently cancelled and all ongoing functional, interface, budget, and official-metric checks are strictly maintained by AGY.
- **Frozen Assets Verified Untouched**: `whatif/stage65/`, `whatif/stage65d/`, `whatif/stage65e/`, `results/stage65/wm_s65_ab_v92_no_inv.pt`, and `results/stage65d/wm_s65d_tierB1_no_eng_geom_no_inv.pt`.

---

## 1. Q3 Conclusive 8x Scaling Test (`CF-JEPA 20k / eff_bs=256` vs `5k` vs `WhatIf-B1 5k`)

To decisively test whether baseline underperformance on counterfactual dynamics and control was caused by under-training rather than structural lack of a causal contact graph, we trained canonical `cf_jepa_canon_20k` (`seed=6501`, `20,000` steps, `eff_bs=256` — **8× the gradient sample budget** of `WhatIf-B1 5k / eff_bs=128`, `best_val_loss = 0.24627 @ 14,000`, wall time `1h 45m`).

### Table 1: 8× Training Scale Comparison on Counterfactual Dynamics, Unified Contact, E5 Paired Contrast, and Protocol 2 Control (Seed `6501`)

| Model | Train Budget (Samples) | H1 PE $R^2$ | H5 PE $R^2$ | Switch $R^2$ | EE$\to$OBJ AU / AP | OBJ$\leftrightarrow$OBJ AU / AP | E5 $\mathrm{RMSE}_\Delta$ | P2 1S (All) | P2 1S (NT) | P2 T16 Any3 | P2 T17 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`WhatIf-B1` (`b1_canon`, 5k, Prosp)** | `640k` (`1×`) | **`+57.03%`** | **`+40.25%`** | **`+61.80%`** | **`0.908 / 0.741`** (max) / **`0.918 / 0.772`** (mean) | `0.974 / 0.662` | **`0.1429`** | **`64.55%`** | **`52.83%`** | **`70.05%`** | **`50.99%`** |
| `CF-JEPA Canon 5k` (Eq.6 hindsight) | `640k` (`1×`) | `-20.64%` | `-4.87%` | `+9.06%` | `0.825 / 0.598` (`PredProx`) | `0.980 / 0.827` | `0.2473` (prosp) | `42.86%` | `28.59%` | `50.26%` | `29.30%` |
| `CF-JEPA Canon 20k` (Prosp, `8×`) | `5.12M` (`8×`) | `-44.45%` | `-11.38%` | `+8.75%` | `0.814 / 0.586` (`PredProx`) | `0.968 / 0.700` | `0.2494` | *(running)* | *(running)* | *(running)* | *(running)* |
| `CF-JEPA Canon 20k` (Eq.6 hindsight, `8×`) | `5.12M` (`8×`) | `-44.45%` | `-5.18%` | `+8.75%` | `0.829 / 0.612` (`PredProx`) | `0.975 / 0.782` | — | `44.40%` | `32.17%` | `57.03%` | `30.41%` |

**Conclusion on Q3**: Scaling `CF-JEPA` by **8×** drives its latent loss down monotonically (`0.2867 -> 0.2463`), yet its counterfactual passive-object effect $R^2$ (`-44.45%` H1, `+8.75%` Switch), E5 paired-contrast error (`0.2494` vs `0.1429`, **1.75× worse**), and Protocol 2 control (`1S = 44.40%, NT = 32.17%, T17 = 30.41%`) **fail to close the gap** with `1×`-budget prospective `WhatIf-B1` (`1S = 64.55%, NT = 52.83%, T17 = 50.99%`). The performance gap is **structural** (explicit causal contact graph + impulse gating + shared factual abduction), not training scale.

---

## 2. Protocol 2 Full 8-Domain AC-MPC Control & Direct Causal Contact Proof (COMPLETED, 6 Full Arms)

All 6 arms below completed the full Protocol 2 benchmark (**8 domains × 48 manifest counterfactual events = 384 events per arm**, seed `6501`) under the identical unified AC-MPC solver (`num_samples=256`, `num_elites=32`, `n_iters=4`, `kl_lambda=0.02`, `kappa_gate=0.05`, probability-of-success scoring with `val`-calibrated residual scale $\sigma_d$, zero intent head, zero GAT, zero PPO).

![Protocol 2 AC-MPC Full 8-Domain Results and Causal Contact Ablation](assets/65f-fig3-p2-acmpc-all8.png)

### Table 2: Protocol 2 8-Domain Summary (Completed Arms, `n_events = 48` / Domain, Seed `6501`)

| AC-MPC Arm (World Model / Intervention) | Hindsight Eq.6? | 1S Complete (All) | **1S Non-Trivial ($D_{\text{init}} \ge 0.2$)** | T16 Att1 / Att2 / Att3 | **T16 Any-of-3** | **T17 (3-Step Zero-Shot)** | T17 Non-Trivial | 1S Anchor Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`WhatIf-B1` (`b1_canon`, 5k)** | **No (Prosp)** | **`64.55%`** | **`52.83%`** | **`64.0 / 62.5 / 60.9%`** | **`70.05%`** | **`50.99%`** | **`37.50%`** | `32.3%` |
| `CF-JEPA Canon 20k` (`8×` budget) | Yes (Eq.6) | `44.40%` | `32.17%` | `44.1 / 43.7 / 43.7%` | `57.03%` | `30.41%` | `15.44%` | `34.9%` |
| `CF-JEPA Canon 5k` (`1×` budget) | Yes (Eq.6) | `42.86%` | `28.59%` | `36.9 / 42.4 / 37.9%` | `50.26%` | `29.30%` | `13.13%` | `43.0%` |
| `LeWM Canon` (5k) | No | `36.45%` | `21.47%` | `35.3 / 35.9 / 34.8%` | `46.35%` | `29.61%` | `15.37%` | `35.2%` |
| **`WhatIf-B1 --force-zero-contact` ($e_{\text{con}} := 0$)** | No | **`33.42%`** | **`8.77%`** | `33.4 / 33.4 / 33.4%` | **`33.33%`** | **`32.63%`** | **`9.11%`** | **`100.0%`** |
| `Physical Brake A^0` (`semantic_hold_a0`) | — | `33.42%` | `8.77%` | `33.4 / 33.4 / 33.4%` | `33.33%` | `32.63%` | `9.11%` | `100.0%` |

### Table 3: Per-Domain Protocol 2 Breakdown — Non-Trivial 1-Shot ($D_{\text{init}} \ge 0.2$) and Full 1-Shot (`NT / 1S`)

| Domain | `init<0.2` | **`WhatIf-B1` (Prosp)** | `CF-JEPA 20k` (Eq.6) | `CF-JEPA 5k` (Eq.6) | `LeWM` (5k) | **`B1 (e_con:=0)`** | `Brake Hold A^0` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fetch_push` | `18.8%` | **`69.2% / 75.0%`** | `38.5% / 50.0%` | `25.6% / 39.6%` | `25.6% / 39.6%` | `5.1% / 22.9%` | `5.1% / 22.9%` |
| `fetch_slide` | `29.2%` | **`94.1% / 95.8%`** | `70.6% / 77.1%` | `35.3% / 54.2%` | `58.8% / 70.8%` | `17.6% / 41.7%` | `17.6% / 41.7%` |
| `ogbench_single` | `33.3%` | **`83.9% / 87.2%`** | `45.2% / 48.9%` | `61.3% / 57.4%` | `33.3% / 47.8%` | `0.0% / 34.0%` | `0.0% / 34.0%` |
| `ogbench_double` | `39.6%` | **`89.7% / 93.8%`** | `44.8% / 54.2%` | `51.7% / 60.4%` | `6.9% / 41.7%` | `3.4% / 41.7%` | `3.4% / 41.7%` |
| `pusht` | `8.3%` | **`13.6% / 18.8%`** | `6.8% / 12.5%` | `4.5% / 12.5%` | `4.5% / 12.5%` | `0.0% / 8.3%` | `0.0% / 8.3%` |
| `cw_pushing` | `33.3%` | **`28.1% / 50.0%`** | `21.9% / 39.6%` | `25.0% / 43.8%` | `15.6% / 22.9%` | `18.8% / 41.7%` | `18.8% / 41.7%` |
| `cw_picking` | `22.9%` | **`29.7% / 45.8%`** | `18.9% / 33.3%` | `21.6% / 35.4%` | `16.2% / 20.8%` | `21.6% / 37.5%` | `21.6% / 37.5%` |
| `cw_stacking2` | `41.7%` | **`14.3% / 50.0%`** | `10.7% / 39.6%` | `3.6% / 39.6%` | `10.7% / 35.4%` | `3.6% / 39.6%` | `3.6% / 39.6%` |
| **8-Domain Mean** | `28.4%` | **`52.83% / 64.55%`** | `32.17% / 44.40%` | `28.59% / 42.86%` | `21.47% / 36.45%` | **`8.77% / 33.42%`** | `8.77% / 33.42%` |

### Key Causal & Mechanistic Insights from Protocol 2

1. **8/8 Domain Sweep Without Hindsight**: Purely prospective `WhatIf-B1` beats EVERY baseline (`CF-JEPA 20k`, `CF-JEPA 5k`, `LeWM`) and passive Hold on **all 8/8 domains**, including all 3 CausalWorld 3-finger tasks (`cw_pushing 50.0%`, `cw_picking 45.8%`, `cw_stacking2 50.0%`), leading 8×-budget hindsight `CF-JEPA 20k` by **`+20.15 pp`** on 1S, **`+20.66 pp`** on Non-Trivial 1S, **`+13.02 pp`** on T16 Any3, and **`+20.58 pp`** on 3-step zero-shot T17 (`+22.06 pp` on T17 Non-Trivial).
2. **Direct Causal Proof via `--force-zero-contact` ($e_{\text{con}} := 0$)**: Keeping the EXACT same `WhatIf-B1` weights, robot dynamics, abduction history, and AC-MPC solver, but zeroing ONLY the contact-edge gate $e_{\text{con}} := 0$ collapses passive-object counterfactual controllability to zero: every candidate action yields the same passive-object trajectory as Brake Hold $A^0$, so the $\kappa_d$ safety filter executes the anchor on **`100.0%`** of events across all 8 domains (`1S: 64.55% -> 33.42%`, `NT: 52.83% -> 8.77%`, **bit-for-bit identical to Hold**). This directly proves that `WhatIf-B1`'s control gain originates causally from its learned contact impulse graph rather than controller engineering or ego-motion shortcuts.
3. **Early E7 F1′ Retry Abduction Signal (Partial, 5/8 Domains Completed on `--retry-mode factual`)**: On the 5 domains completed so far for `b1_canon --retry-mode factual` (`fetch_push`, `fetch_slide`, `ogbench_single`, `ogbench_double`, `pusht`), F1′ cache-surgery retry (`b1_canon_full`) outperforms `factual` retry on T16 Attempt-2 (`68.8% vs 56.2%` on `fetch_push`, `89.4% vs 85.1%` on `ogbench_single`, `95.8% vs 91.7%` on `ogbench_double`) and T16 Any-of-3 (`79.2% vs 77.1%` `fetch_push`, `97.9% vs 95.8%` `fetch_slide`, `91.7% vs 89.6%` `ogbench_single`). Remaining P2 mechanism ablations (`fork_jepa_canon`, `ret_factual` CW domains, `ret_shuffled`, `kappa=0`, `neg_rms`, `no_anchors`, `b1_oneshot_f1p`, `cf_jepa_20k_prosp`) are actively running.
4. **PushT Bottleneck Diagnosed**: On `pusht`, `val_calib_b1_canon` shows contact residual RMS `0.232` vs non-contact `0.067`; the resulting Gaussian `prob_success` variance penalty triggers `33.3%` Brake abstention (where Hold gets `0.0%` NT). The queued `--kappa-gate 0.0` and `--p2-score-mode neg_rms` arms will isolate this trade-off directly.

---

## 3. Early Protocol 1 & Protocol 3 AC-MPC Results + In-Progress B1 Ablation Curves

![Early Protocol 1 AC-MPC and Active B1 Ablation Validation Curves](assets/65f-fig4-p1-and-b1-ablation-curves.png)

### 3.1 Protocol 1 (Short-Horizon Subgoal Reaching, 50 Episodes/Domain — Partial, In Progress)

- **`semantic_hold_a0` (COMPLETE 8/8)**: `Early = 9.75%`, `Strict = 7.75%`, `FinalDistRed = +11.4%` (`Anc = 100.0%`).
- **`WhatIf-B1` (`b1_canon`, 6/8 domains completed, `cw_picking` & `cw_stacking2` actively running)**:
  - `fetch_push`: **`Early = 68.0%, Strict = 62.0%, FinRed = +69.7%`** (Hold: `6.0% / 6.0%`)
  - `fetch_slide`: **`Early = 70.0%, Strict = 52.0%, FinRed = +70.4%`** (Hold: `56.0% / 44.0%`)
  - `ogbench_single`: **`Early = 92.0%, Strict = 84.0%, FinRed = +85.0%`** (Hold: `2.0% / 0.0%`)
  - `ogbench_double`: **`Early = 92.0%, Strict = 80.0%, FinRed = +79.4%`** (Hold: `8.0% / 8.0%`)
  - `pusht`: **`Early = 50.0%, Strict = 40.0%, FinRed = +53.5%`** (Hold: `0.0% / 0.0%`)
  - `cw_pushing`: **`Early = 76.0%, Strict = 52.0%, FinRed = +64.1%`** (Hold: `2.0% / 2.0%`)
  - **6-domain mean (partial)**: **`Early = 74.7%, Strict = 61.7%, FinRed = +70.4%`** vs Hold's `12.3% / 10.0% / +15.9%` on the exact same 6 domains (`+62.4 pp` Early / `+51.7 pp` Strict gain with zero learned policy or critic!).

### 3.2 Protocol 3 (`frozen_wm_swap`, 32 Official Seeds/Domain — Partial, In Progress)

All 8/8 domain-specific model-agnostic offline `(W_\psi, \pi_\phi)` checkpoints (`st=6000`, `cwcs=1`, `seed=6501`, balanced 3-regime HER) are saved in `results/stage65f/p3_shared_ckpts/`.

- **Completed full 8/8 baselines**:
  - `semantic_hold_a0`: `Fin = 0.78%`, `Nat = 5.26%`, `Ret = -3.88` (`fetch_push 6.2%`, all others `0.0%` Fin).
  - `prior_only` (distilled offline prior $\pi_\phi$, no WM planning): `Fin = 1.17%`, `Nat = 4.37%`, `Ret = -6.97` (`fetch_push 6.2%`, `fetch_slide 3.1%`, all others `0.0%` Fin).
- **Early WM-Swap results (in progress)**:
  - **`fetch_push` (completed for both)**: **`WhatIf-B1` achieves `Fin = 87.5% (Ret = -6.72)`** vs `CF-JEPA 5k` `21.9% (Ret = -9.82)` vs `prior_only` `6.2%` vs Hold `6.2%` — a **`+65.6 pp` gain over `CF-JEPA 5k`** and **`+81.3 pp` gain over `prior_only`** using the exact same frozen `(W_\psi, \pi_\phi)`!
  - `fetch_slide`: `WhatIf-B1` `6.2%` vs `CF-JEPA 5k` `0.0%`.
  - **`ogbench_single` / `pusht` Sparse-Plateau Root Cause Diagnosed**: Both `WhatIf-B1` (`0.0%` on `ogbench_single`) and `CF-JEPA 5k` (`0.0%` on `ogbench_single/double/pusht`) stall on far sparse-goal starts because the offline 5-block residual critic $W_\psi(s, g, \tau = 5) = \mathrm{clamp}(\Phi_d(s, g) + U_\psi(s, g, \tau), 0, 1)$ saturates identically at **`0.0000`** across all 128 candidates when the object is $> 5$ blocks from the goal, providing zero planning gradient. A live diagnostic probe is currently testing a clean, strictly terminal-only, model-agnostic tie-breaker $+ \eta \cdot \mathbb{1}[\tau_{\text{end}} > 0] \cdot \Phi_d(\hat s_{H+L}, g)$ ($\eta = 0.15$), which vanishes identically at $\tau_{\text{end}} = 0$ (zero terminal objective mismatch, zero intermediate shaping).

### 3.3 Q1 & Q5 B1 Independent Ablation Training Progress (Live Val EMA Curves, Seed `6501`, In Progress)

All 4 independent B1 variant training workers on GPUs `{0, 5, 6}` are healthy (`0` ECC errors; frozen `wm_s65d_tierB1_no_eng_geom_no_inv.pt` untouched):

| Variant (Q1 / Q5) | Purpose | Current Step | Latest Val `H1 PE R²` | Latest Val `H5 PE R²` | Latest Val `MP5` | Latest Val `CW H1/H5` | Status |
|---|---|---:|---:|---:|---:|---:|---|
| *Reference: Frozen `b1_canon`* | 13-subterm + dual GRU + `dom_emb` | `5000/5000` (`best@4400`) | `+60.8%@3600` (`+58.6%@5k`) | `+41.5%@4400` (`+40.0%@5k`) | — | — | Frozen Ref |
| **`b1_no_dom_emb`** (Q5) | Remove `dom_emb` cleanly | `3250+/5000` | **`+57.50% @3200`** | **`+38.45% @3200`** | **`+74.35%`** | `+29.43% / +9.18%` | Training (GPU 5, ~2h left) |
| **`b1_l4_true4loss`** (Q1-P0) | True 4-term loss (0 hand-tuned weights) | `2500+/5000` | **`+57.94% @2400`** | **`+36.12% @2400`** | **`+73.77%`** | **`+31.55% / +11.07%`** | Training (GPU 0) |
| **`b1_single_gru`** (Q1-P0) | Merge dual `kin/con` GRU $\to$ single GRU | `1200+/5000` | `+52.34% @1200` | `+30.71% @1200` | `+70.78%` | `+21.60% / +5.06%` | Training (GPU 5, fast `4.75s/st`) |
| **`b1_no_dom_emb_phys_abd`** (Q5) | No `dom_emb` + counterfactual physics abduction | `1250+/5000` | `+52.51% @1200` | `+29.62% @1200` | `+70.02%` | `+23.33% / +6.51%` | Training (GPU 6) |
| `b1_simple_gate_noprior` (Q1-P1) | No `prior_graph_head`, shifted ReLU-sigmoid gate | Queued | — | — | — | — | Queued after `b1_no_dom_emb` |
| `b1_numerics_min` (Q1-P2) | Packed numerics engineering ablation | Queued | — | — | — | — | Queued after `b1_single_gru` |
| `b1_no_dom_emb_hdrop` (Q5) | No `dom_emb` + history dropout | Queued | — | — | — | — | Queued after `phys_abd` |

**Early Q1 & Q5 Takeaway**: Both `b1_l4_true4loss` (true 4-term unweighted loss, `+57.94% @ 2400`, `CW = +31.55%`) and `b1_no_dom_emb` (zero domain embeddings, `+57.50% / +38.45% @ 3200`) already match the convergence trajectory of full 13-subterm `b1_canon`, and `b1_single_gru` (`+52.34% @ 1200`) tracks right alongside dual-GRU B1. Full held-out Unified Contact AP/AUROC (Q4) and de-confounded Exp B v2 hidden-physics abduction evaluations (Q5) will run immediately as each checkpoint reaches step 5,000 and be published in **Staged Report #3**.
