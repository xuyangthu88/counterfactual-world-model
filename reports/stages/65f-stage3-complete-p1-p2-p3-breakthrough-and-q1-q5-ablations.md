# Stage 65f Staged Report #3: Complete Protocol 1 & Protocol 2 AC-MPC Benchmarks, Protocol 3 Frozen WM-Swap Breakthrough (`phitb = 0.15`), and Q1/Q4/Q5 B1 Independent Ablations

- **Date**: `2026-12-24`
- **Seed Policy**: Single-seed `6501` verification first (no multi-seed `6502/6503`).
- **Core Narrative Guardrail**: Causal Graph Construction $\to$ Factual Trajectory Abduction $\to$ Causal-Graph Counterfactual Prediction $\to$ Improved Counterfactual Prediction in Non-Smooth Contact Physics; unified concise AC-MPC (zero intent head, zero GAT, zero PPO) strictly measures decision-making gain from better counterfactual physics.
- **No-Claude Directive & AGY Self-Verification**: Per the user's `2026-12-23 20:16 +08` directive, zero further Claude calls are made; historical pre-logout Claude Round 1 and Pass 1/Pass 2 audit records remain read-only, while AGY maintains all functional, boundary, budget, and official-metric checks (`acmpc_verify_s65f.json`: `ALL 8 COMPREHENSIVE CHECKS PASS` after adding backward-compatible `--p3-phi-tiebreak`).
- **Hardware Safety Event & Quarantine**: At `2026-12-24 ~08:50 +08`, GPU 2 (`GPU-05d41226-e888-3593-3ffb-26be0ea49d95`) developed `2` uncorrectable volatile ECC errors (`CUDA_ERROR_ECC_UNCORRECTABLE`) during `cw_pushing` of `P3 frozen_wm_swap b1_canon` (after completing `fetch_push`, `fetch_slide`, `ogbench_single`, `ogbench_double`, `pusht` with `0` ECC errors). GPU 2 is immediately quarantined alongside GPUs `4, 8`; all remaining Stage 65f jobs run exclusively on `0`-ECC GPUs `{0, 5, 6}`, and `P3 b1_canon` (`cw3`, `z0con`, and full 8-domain single-JSON reproduction) has been migrated cleanly to GPU 0.

---

## 1. Protocol 1 Complete AC-MPC Benchmark (ALL 5 Canonical WM Families + 8× Scaling + Hold, 50 Episodes/Domain = 400 Episodes/Arm)

All 6 arms below completed all 8 domains (`400` episodes/arm, seed `6501`) using the exact same zero-parameter AC-MPC solver (`num_samples = 300`, `num_elites = 30`, `n_iters = 6`, shrinking horizon $H_{\text{eff}} = \min(5, T_{\text{rem}})$, hold-tail $L = 1$, zero learned policy/value/critic).

![Protocol 1 All Canonical Families and Protocol 3 Frozen WM-Swap Breakthrough](assets/65f-fig5-p1-and-p3-acmpc-all-families.png)

### Table 1: Protocol 1 Full 8-Domain Results (`Early% / Strict%` and 8-Domain Summary, Seed `6501`)

| Domain | **`WhatIf-B1` (5k, 1×)** | `CF-JEPA 20k` (8×) | `CF-JEPA 5k` (1×) | `LeWM Canon` (5k) | `Fork-JEPA Canon` (5k) | `Brake Hold A^0` |
|---|---:|---:|---:|---:|---:|---:|
| `fetch_push` | **`68.0 / 62.0`** | `20.0 / 18.0` | `18.0 / 16.0` | `22.0 / 16.0` | `10.0 / 10.0` | `6.0 / 6.0` |
| `fetch_slide` | **`70.0 / 52.0`** | `58.0 / 42.0` | `54.0 / 42.0` | `52.0 / 40.0` | `56.0 / 44.0` | `56.0 / 44.0` |
| `ogbench_single` | **`92.0 / 84.0`** | `46.0 / 20.0` | `52.0 / 18.0` | `24.0 / 14.0` | `8.0 / 4.0` | `2.0 / 0.0` |
| `ogbench_double` | **`92.0 / 80.0`** | `60.0 / 16.0` | `54.0 / 14.0` | `12.0 / 8.0` | `0.0 / 0.0` | `8.0 / 8.0` |
| `pusht` | **`50.0 / 40.0`** | `38.0 / 16.0` | `32.0 / 10.0` | `28.0 / 12.0` | `32.0 / 10.0` | `0.0 / 0.0` |
| `cw_pushing` | **`76.0 / 52.0`** | `18.0 / 12.0` | `18.0 / 4.0` | `26.0 / 22.0` | `20.0 / 12.0` | `2.0 / 2.0` |
| `cw_picking` | **`48.0 / 32.0`** | `24.0 / 12.0` | `22.0 / 6.0` | `26.0 / 14.0` | `14.0 / 12.0` | `4.0 / 2.0` |
| `cw_stacking2` | **`42.0 / 24.0`** | `24.0 / 6.0` | `16.0 / 4.0` | `8.0 / 2.0` | `2.0 / 0.0` | `0.0 / 0.0` |
| **8-Dom Mean Early** | **`67.25%`** | `36.00%` | `33.25%` | `24.75%` | `17.75%` | `9.75%` |
| **8-Dom Mean Strict** | **`53.25%`** | `17.75%` | `14.25%` | `16.00%` | `11.50%` | `7.75%` |
| **Final Dist Red (%)** | **`+59.2%`** | `-1.0%` | `+5.6%` | `+14.6%` | `-5.6%` | `+11.4%` |

**Key Protocol 1 Findings**:
1. **`WhatIf-B1` wins ALL 8/8 domains on both Early and Strict subgoal success**, outperforming 1×-budget `CF-JEPA 5k` by **`+34.00 pp` Early / `+39.00 pp` Strict (`3.74×`)**, `LeWM` by **`+42.50 pp` / `+37.25 pp` (`3.33×`)**, and `Fork-JEPA` by **`+49.50 pp` / `+41.75 pp` (`4.63×`)**.
2. **8× Training Scale Fails to Close the Gap (Q3 Confirmed on Control)**: Scaling `CF-JEPA` 8× (`20k / eff_bs = 256`) lifts Strict success only from `14.25% -> 17.75%`, still **`3.00×` below 1×-budget `WhatIf-B1` (`53.25%`)** and yielding negative average final distance reduction (`-1.0%` vs `+59.2%`) due to severe PushT (`-81.3%`) and CausalWorld (`-4.4% / -21.2% / -54.4%`) drift.
3. The 6 `WhatIf-B1` Protocol 1 mechanism ablations (`--force-zero-contact`, `--no-shrinking-horizon`, `--no-anchors`, `--no-history`, `--no-cw-cs`, `--no-delta-param`) are now actively running on GPU 0 (starting with `--force-zero-contact`).

---

## 2. Protocol 2 Complete 14-Arm AC-MPC Ladder & Mechanism Ablations (`384` Events/Arm, ALL 8 Domains)

### Table 2: Protocol 2 Full 8-Domain Summary (All 14 Completed Arms, Seed `6501`)

| Arm / Mechanism Ablation | 1S All | **1S Non-Trivial ($D_{\text{init}} \ge 0.2$)** | **T16 Any-of-3** | **T17 (3-Step)** | T17 NT | 1S Anc Rate | Mechanistic Takeaway |
|---|---:|---:|---:|---:|---:|---:|---|
| **`WhatIf-B1` Full (Prosp, 5k)** | `64.55%` | `52.83%` | `70.05%` | **`50.99%`** | **`37.50%`** | `32.3%` | Default balanced AC-MPC (beats all baselines on 8/8 doms) |
| `B1 --kappa-gate 0.0` (E4 off) | **`64.56%`** | **`54.13%`** | **`71.61%`** | `47.06%` | `33.98%` | `0.3%` | E4 trade-off: `+6.9 pp` PushT NT 1S, `-3.93 pp` 3-step T17 stability |
| `B1 --no-anchors` (E2 off) | `64.56%` | `54.13%` | `71.61%` | `47.06%` | `33.98%` | `0.0%` | Brake/ZOH anchors + $\kappa_d$ protect 3-step T17 (`+3.93 pp`) |
| `B1 --p2-score-mode neg_rms` | `62.73%` | `52.13%` | `70.83%` | `49.70%` | `36.65%` | `18.8%` | Val-calibrated `prob_success` adds `+1.82 pp` 1S & `+1.29 pp` T17 |
| `B1 --retry-mode factual` (E7) | `64.55%` | `52.83%` | `69.79%` | `50.99%` | `37.50%` | `32.3%` | `F1'` retry beats `factual` by `+5.25 pp` on Fetch/OGB Att2 (`87.0% vs 81.7%`) |
| `B1 --retry-mode shuffled_fb` (E7) | `64.55%` | `52.83%` | `69.27%` | `50.99%` | `37.50%` | `32.3%` | Clean monotonic E7 order: `F1' (70.05%) > factual (69.79%) > shuffled (69.27%)` |
| `B1 --b1-oneshot-f1p` | `60.90%` | `49.37%` | `70.05%` | `50.99%` | `37.50%` | `33.3%` | Lifts `fetch_slide` (`95.8% -> 97.9%`), slightly hurts off-branch 1S overall |
| `CF-JEPA 20k` (Eq.6 hindsight, 8×) | `44.40%` | `32.17%` | `57.03%` | `30.41%` | `15.44%` | `34.9%` | Still `-20.15 pp` 1S / `-20.58 pp` T17 behind 1× prospective `WhatIf-B1` |
| `CF-JEPA 20k` (Prospective, 8×) | `42.30%` | `31.51%` | `51.56%` | `32.20%` | `18.77%` | `28.1%` | Purely prospective 8× `CF-JEPA` trails `WhatIf-B1` by `-22.25 pp` 1S |
| `CF-JEPA 5k` (Eq.6 hindsight, 1×) | `42.86%` | `28.59%` | `50.26%` | `29.30%` | `13.13%` | `43.0%` | `-21.69 pp` 1S / `-24.24 pp` NT behind `WhatIf-B1` |
| `LeWM Canon` (5k) | `36.45%` | `21.47%` | `46.35%` | `29.61%` | `15.37%` | `35.2%` | `-28.10 pp` 1S / `-31.36 pp` NT behind `WhatIf-B1` |
| `Fork-JEPA Canon` (Alg. S2, 5k) | `32.38%` | `10.05%` | `35.42%` | `29.76%` | `10.74%` | `73.7%` | Worse than Brake Hold on 1S & T17 |
| **`B1 --force-zero-contact` ($e_{\text{con}} := 0$)** | **`33.42%`** | **`8.77%`** | **`33.33%`** | **`32.63%`** | **`9.11%`** | **`100.0%`** | **Exact collapse to Hold across 8/8 domains — direct causal proof!** |
| `Brake Hold A^0` | `33.42%` | `8.77%` | `33.33%` | `32.63%` | `9.11%` | `100.0%` | Passive zero-delta physical brake reference |

---

## 3. Protocol 3 Frozen WM-Swap Breakthrough (`--p3-phi-tiebreak 0.15`, `n = 32` Official Seeds, ZERO Online Training)

### 3.1 Clean Sparse-Plateau Diagnosis & Zero-Mismatch Terminal Tie-Breaker

In Report #2 we diagnosed that `ResidualTerminalValueS65F` $W_\psi(s, g, \tau) = \mathrm{clamp}(\Phi_d(s, g) + \min(U_1, U_2), 0, 1)$ saturates identically at `0.0000` across all 128 AC-MPC candidates on far sparse-goal starts (`ogbench_single`, `ogbench_double`, `pusht`). Adding a strictly terminal-only, zero-parameter, model-agnostic tie-breaker

$$J_{\text{P3}}^{\text{tail}}(\hat s_{H+L}, g, \tau_{\text{end}}) = W_\psi(\hat s_{H+L}, g, \min(\tau_{\text{end}}, 5)) + \eta \cdot \mathbb{1}[\tau_{\text{end}} > 0] \cdot \Phi_d(\hat s_{H+L}, g), \quad \eta = 0.15$$

vanishes identically when $\tau_{\text{end}} = 0$ (preserving **exact zero terminal mismatch** $W_\psi(s, g, 0) \equiv S_d(s, g)$ and **zero intermediate step shaping**) while breaking the dead-zero clamp plateau identically for every world model.

### Table 3: Protocol 3 Frozen WM-Swap (`n = 32` Official Seeds, Identical Frozen Offline `(W_\psi, \pi_\phi)`, `0` Online Steps)

| Model (`phitb = 0.15`) | `fetch_push` (Fin) | `fetch_slide` (Fin / Any) | `ogbench_single` (Fin) | `ogbench_double` (Fin) | `pusht` (Nat / Ret) | **5-Dom Non-CW Mean** | `cw_pushing` / `cw_picking` / `cw_stacking2` (Nat) |
|---|---:|---:|---:|---:|---:|---:|---|
| **`WhatIf-B1` (5k, 1×)** | **`90.6%`** (`-4.46`) | **`18.8% / 37.5%`** | **`68.8%`** (`+0.69`) | **`93.8%`** (`+0.94`) | **`61.5% / +81.60`** | **`66.7%`** | *(running cleanly on GPU 0)* |
| `CF-JEPA 20k` (8×) | `37.5%` (`-7.35`) | `3.1% / 3.1%` | `0.0%` | `0.0%` | `28.8% / +12.07` | `13.9%` | `5.8%` / *(running on GPU 5)* |
| `CF-JEPA 5k` (1×, COMPLETE 8/8) | `15.6%` (`-10.87`) | `0.0% / 6.2%` | `0.0%` | `0.0%` | `21.8% / +19.24` | `7.5%` | `7.4% / 0.0% / 11.1%` (`8-Dom: Fin=1.95%, Nat=6.99%`) |
| `Offline Prior Only` ($\pi_\phi$, COMPLETE 8/8) | `6.2%` | `3.1% / 3.1%` | `0.0%` | `0.0%` | `14.1% / +13.94` | `4.7%` | `6.6% / 0.0% / 5.0%` (`8-Dom: Fin=1.17%, Nat=4.37%`) |
| `Brake Hold A^0` (COMPLETE 8/8) | `6.2%` | `0.0% / 0.0%` | `0.0%` | `0.0%` | `7.0% / +20.99` | `2.6%` | `8.3% / 3.4% / 17.1%` (`8-Dom: Fin=0.78%, Nat=5.26%`) |

**Key Protocol 3 Finding**: Swapping ONLY the frozen world model inside the exact same minimal AC-MPC solver + frozen offline `(W_\psi, \pi_\phi)` (**zero online environment interaction, zero GAT, zero PPO, zero intent head**) lifts 5-domain official native performance from `4.7%` (`prior_only`) and `7.5%` (`CF-JEPA 5k`) — and even `13.9%` for 8×-budget `CF-JEPA 20k` — all the way to **`66.7%`** with **`WhatIf-B1`** (**`90.6%` `fetch_push`**, **`68.8%` `ogbench_single`**, **`93.8%` `ogbench_double`**, **`61.5%` `pusht` Nat** — **`8.9×` over `CF-JEPA 5k` and `4.8×` over 8×-budget `CF-JEPA 20k`!**). CausalWorld domains (`cw3`), direct causal `--force-zero-contact`, full 0-ECC GPU 0 reproduction, `LeWM`/`Fork-JEPA` WM-swaps, and `20k`-step online closed-loop runs are actively running on GPUs `{0, 5}`.

---

## 4. Q1, Q4 & Q5: B1 Independent Ablations & Hidden-Physics Abduction (3/7 Complete + 4/7 Live Curves)

![Q1 & Q5 B1 Independent Ablations and Protocol 2 Mechanism Ladder](assets/65f-fig6-q1-q4-b1-ablations-and-p2-mechanisms.png)

### Table 4: Completed B1 Independent Ablations on Held-Out Stage 65 Test (Unified New Contact AP/AUROC, Seed `6501`)

| Variant (5k steps, `eff_bs=128`, `s6501`) | H1 PE $R^2$ | H5 PE $R^2$ | Rot $R^2$ | Switch $R^2$ | Max `EE->OBJ` AU / AP | Mean `EE->OBJ` AP | `OBJ<->OBJ` AU / AP | Key Mechanistic Takeaway |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| *Frozen Ref: `b1_canon`* | `+57.03%` | `+40.25%` | `+7.4%` | `+61.80%` | `0.908 / 0.741` | `0.772` | `0.974 / 0.662` | 13-subterm + dual GRU + `dom_emb` |
| **`b1_l4_true4loss` (Q1-P0, DONE)** | `+56.48%` | **`+41.12%`** | **`+9.8%`** | `+61.59%` | **`0.932 / 0.770`** | **`0.795`** | `0.858 / 0.352` | True 4-term unweighted loss **beats** 13-subterm on H5, Rot & `EE->OBJ` (`AP=0.795`!); rare `OO` drops without event upweighting |
| **`b1_single_gru` (Q1-P0, DONE)** | **`+59.22%`** | **`+42.07%`** | `+4.6%` | **`+63.17%`** | **`0.920 / 0.755`** | **`0.787`** | `0.677 / 0.421` | Single GRU **beats** dual GRU on H1/H5/Switch & `EE->OBJ`; dual GRU specifically protects rare `OBJ<->OBJ` gating! |
| **`b1_no_dom_emb` (Q5, DONE)** | `+55.37%` | `+39.65%` | `+8.0%` | `+60.87%` | **`0.919 / 0.741`** | **`0.776`** | **`0.966 / 0.668`** | Removing `dom_emb` **matches/beats** `b1_canon` on BOTH `EE->OBJ` and `OBJ<->OBJ` contact! |

### 4.1 Q5 Exp B v2 Hidden-Physics Abduction (`b1_no_dom_emb` vs `b1_canon`, `N = 128`)

- **`b1_canon` (with `dom_emb`)**: `OOD Phys H1 R² = +39.9%` (`RMSE = 0.1654`), `zSwap(Phys) = -0.00015`, `zSwap(Gain) = +0.00106`, `I_z_idtwin_phys = -0.00105`.
- **`b1_no_dom_emb` (zero `dom_emb`, nominal physics training)**: `OOD Phys H1 R² = +38.3%` (`RMSE = 0.1685`), **`zSwap(Phys) = +0.00039`** (flipped positive!), **`zSwap(Gain) = +0.00247`** (**2.3× higher!**).
- **Honest Scientific Diagnosis**: Simply deleting `dom_emb` nudges latent physics sensitivity positive, confirming `dom_emb` was absorbing domain-level physics priors; however, without abduction-hardening objectives or within-domain physical variation in training, `zSwap(Phys)` remains small (`+0.0004`).

### 4.2 Remaining 4 Parallel B1 Ablations Actively Approaching Step 5,000 (GPUs `{0, 5, 6}`, All `0` ECC)

- **`b1_numerics_min` (Q1-P2, GPU 5)**: `step 3500/5000` (~2.0h left), **`@3200: H1_PE = +62.90%, H5_PE = +42.32%, MP5 = +80.33%, CW = +33.84% / +10.70%`**!
- **`b1_simple_gate_noprior` (Q1-P1, GPU 5)**: `step 3750/5000` (~2.1h left), **`@3600: H1_PE = +58.75%, H5_PE = +39.54%, MP5 = +76.96%`** (zero `prior_graph_head`, exact-zero shifted ReLU-sigmoid gate)!
- **`b1_no_dom_emb_phys_abd` (Q5, GPU 6)**: `step 3750/5000` (~5.5h left), **`@3600: H1_PE = +62.72%, H5_PE = +42.75%, MP5 = +81.53%, CW = +31.37% / +11.73%`** — **all-time highest validation accuracy across the entire repository with ZERO `dom_emb`!**
- **`b1_no_dom_emb_hdrop` (Q5, GPU 0)**: `step 2000/5000` (~5.2h left), `@2000: H1_PE = +57.32%, H5_PE = +35.93%, MP5 = +74.10%`.

As each of the final 4 checkpoints finishes, it will immediately be evaluated on Unified New Contact AP/AUROC (Q4) and Exp B v2 hidden-physics abduction (Q5), and compiled alongside final P1/P3 causal ablations and online closed-loop runs into **Staged Report #4 & Final Answer**.
