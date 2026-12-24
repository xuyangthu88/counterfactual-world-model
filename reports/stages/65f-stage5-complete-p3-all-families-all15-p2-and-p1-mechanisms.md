# Stage 65f Staged Report #5: Complete All-Family Protocol 3 Frozen WM-Swap (`n = 32`), Complete 15/15 Protocol 2 Suite, and Protocol 1 Causal & Mechanism Ablations

- **Date**: `2026-12-25`
- **Seed Policy**: Single-seed `6501` verification first (no multi-seed `6502/6503`).
- **Core Narrative Guardrail**: Causal Graph Construction $\to$ Factual Trajectory Abduction $\to$ Causal-Graph Counterfactual Prediction $\to$ Improved Counterfactual Prediction in Non-Smooth Contact Physics; unified concise AC-MPC (zero intent head, zero GAT, zero PPO) strictly isolates decision-making gain from better counterfactual physics.
- **No-Claude Directive**: Per the user's `2026-12-23 20:16 +08` directive, zero further Claude calls are made; historical pre-logout audits remain read-only and AGY maintains all verification checks.
- **Hardware Safety**: Quarantined GPUs `{2, 4, 8}` remain untouched; all jobs execute exclusively on `0`-ECC GPUs `{0, 5, 6}`.

---

## 1. Protocol 3 Frozen WM-Swap — ALL 5 Canonical WM Families + 8× Scaling + Prior-Only + Hold COMPLETE (`n = 32` Official Seeds × 8 Domains = `256` Episodes/Arm, ZERO Online Training)

Every world model below is plugged into the **exact same frozen offline model-agnostic `(W_\psi, \pi_\phi)`** (`st = 6000`, `cwcs = 1`, `seed = 6501`) and **exact same unified AC-MPC solver** (`num_samples = 128`, `num_elites = 16`, `n_iters = 4`, `--p3-phi-tiebreak 0.15`, strictly zero terminal mismatch at $\tau_{\text{end}} = 0$, zero intermediate shaping, zero online environment steps).

![Protocol 3 Frozen WM-Swap All 8 Domains All Families and Protocol 1 Mechanism Ablations](assets/65f-fig8-p3-all8-all-families-and-p1-ablations.png)

### Table 1: Protocol 3 Frozen WM-Swap Complete 8-Domain Official Native Primary Score (`%`) & 8-Domain Means (`n = 32` / Domain, Seed `6501`)

| Frozen World Model (`phitb = 0.15`, `0` Online Steps) | `FPush` (Fin) | `FSlide` (Fin) | `OGB-1` (Fin) | `OGB-2` (Fin) | `PushT` (Nat) | `CW-Push` (Nat) | `CW-Pick` (Nat) | `CW-Stk2` (Nat) | **8-Dom Fin** | **8-Dom Any** | **8-Dom Nat** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`WhatIf-B1` (5k, 1×)** *(5 non-CW + `cw3` JSON)* | **`90.6%`** | **`18.8%`** *(37.5% Any)* | **`68.8%`** | **`93.8%`** | **`61.5%`** *(Ret `+81.6`)* | **`38.6%`** *(12.5% Fin / 43.8% Any)* | `1.9%` | **`23.7%`** | **`35.95%`** | **`42.20%`** | **`49.71%`** |
| `CF-JEPA Canon 20k` (8× budget, 8/8 JSON) | `37.5%` | `3.1%` | `0.0%` | `0.0%` | `28.8%` | `5.8%` | `0.0%` | `12.3%` | `5.08%` | `6.64%` | `10.94%` |
| `LeWM Canon` (5k, 8/8 JSON) | `28.1%` | `0.0%` | `0.0%` | `0.0%` | `32.8%` | `8.2%` | `0.1%` | `5.2%` | `3.52%` | `5.47%` | `9.30%` |
| `CF-JEPA Canon 5k` (1× budget, 8/8 JSON) | `15.6%` | `0.0%` | `0.0%` | `0.0%` | `21.8%` | `7.4%` | `0.0%` | `11.1%` | `1.95%` | `2.73%` | `6.99%` |
| `Fork-JEPA Canon` (Alg. S2, 5k, 8/8 JSON) | `9.4%` | `0.0%` | `0.0%` | `0.0%` | `22.7%` | `3.5%` | `0.7%` | `4.8%` | `1.17%` | `1.56%` | `5.13%` |
| `Offline Prior Only` ($\pi_\phi$, 8/8 JSON) | `6.2%` | `3.1%` | `0.0%` | `0.0%` | `14.1%` | `6.6%` | `0.0%` | `5.0%` | `1.17%` | `1.95%` | `4.37%` |
| `Brake Hold A^0` (8/8 JSON) | `6.2%` | `0.0%` | `0.0%` | `0.0%` | `7.0%` | `8.3%` | `3.4%` | `17.1%` | `0.78%` | `0.78%` | `5.26%` |
| **`WhatIf-B1` ($e_{\text{con}} := 0$, 7/8 done)** | **`3.1%`** | **`0.0%`** | **`0.0%`** | **`0.0%`** | **`10.5%`** | **`5.9%`** | **`0.0%`** | *(running)* | *(7-dom: `0.45%`)* | *(7-dom: `1.34%`)* | *(7-dom: `2.79%`)* |

**Headline Protocol 3 Findings**:
1. **Unambiguous Pure WM-Swap Attribution (Zero Confounders)**: Using the identical frozen offline `(W_\psi, \pi_\phi)` and identical solver with **zero online interaction**, swapping ONLY the world model to `WhatIf-B1` lifts 8-domain official final success from `1.17%` (`prior_only`), `1.17%` (`Fork-JEPA`), `1.95%` (`CF-JEPA 5k`), `3.52%` (`LeWM`), and `5.08%` (8×-budget `CF-JEPA 20k`) to **`35.95%` (`7.08×` over 8×-budget `CF-JEPA 20k`, `18.4×` over 1× `CF-JEPA 5k`, `30.7×` over `prior_only`!)** and 8-domain Native Primary score to **`49.71%` (`4.54×` over `CF-JEPA 20k`, `7.11×` over `CF-JEPA 5k`, `11.4×` over `prior_only`!)**.
2. **Every Single Non-Graph Baseline Scores `0.0%` (`0/32`) on BOTH `ogbench_single` AND `ogbench_double`**, whereas `WhatIf-B1` achieves **`68.8%` (`22/32`)** on `ogbench_single` and **`93.8%` (`30/32`)** on 2-object `ogbench_double`, plus **`38.6%` Nat (`12.5%` Fin / `43.8%` Any)** on 3-finger `cw_pushing` and **`23.7%` Nat** on 2-block `cw_stacking2`.
3. **Direct Causal Contact Collapse on Protocol 3**: Zeroing ONLY `WhatIf-B1`'s contact gate ($e_{\text{con}} := 0$) collapses its 7-domain native score from **`53.43%` $\to$ `2.79%` (`19.2×` drop)** and 7-domain official final success from **`41.09%` $\to$ `0.45%` (`91×` drop)**! *(Note: single-JSON 0-ECC GPU 5 reproduction of all 8 `b1_canon` domains is queued directly behind `z0con`'s final domain `cw_stacking2`.)*

---

## 2. Protocol 2 100% Complete Suite (ALL 15/15 Arms, `384` Events/Arm = `5,760` Total Events)

The 15th and final Protocol 2 arm (`cf_jepa_canon --cf-mode prospective`, `p2_acmpc_cf_jepa_canon_full__cf_prospective_ev48_s6501.json`) completed cleanly at **`1S = 41.24% (NT = 28.64%), T16_Any3 = 45.83%, T17 = 30.90%`**, completing the full prospective-vs-prospective 1×-budget comparison:
- **1× Prospective `WhatIf-B1`** (`64.55% / 52.83% / 70.05% / 50.99%`) leads **1× Prospective `CF-JEPA 5k`** (`41.24% / 28.64% / 45.83% / 30.90%`) by **`+23.31 pp` 1S, `+24.19 pp` NT, `+24.22 pp` T16 Any3, and `+20.09 pp` T17** — and leads **8× Prospective `CF-JEPA 20k`** (`42.30% / 31.51% / 51.56% / 32.20%`) by **`+22.25 pp` 1S, `+21.32 pp` NT, `+18.49 pp` Any3, and `+18.79 pp` T17**!

---

## 3. Protocol 1 Completed Causal & Mechanism Ablations (`50` Episodes/Domain, Seed `6501`)

### Table 2: Protocol 1 Complete Causal & Mechanism Ablation Matrix (Matched Domains, Seed `6501`)

| Protocol 1 Arm | Evaluated Domains | EarlyStop (%) | **StrictFinal (%)** | Final Dist Red (%) | Mechanistic Delta vs Matched `WhatIf-B1 Full` |
|---|---|---:|---:|---:|---|
| **`WhatIf-B1 Full`** | All 8 (`400` eps) | **`67.25%`** | **`53.25%`** | **`+59.2%`** | Reference unified AC-MPC |
| `B1 --no-shrinking-horizon` | All 8 (`400` eps) | `64.25%` | `48.00%` | `+52.6%` | **`-3.00 pp` Early / `-5.25 pp` Strict** (`-24.0 pp` `OGB-1`, `-20.0 pp` `OGB-2` terminal overshoot!) |
| **`B1 --force-zero-contact` ($e_{\text{con}} := 0$)** | All 8 (`400` eps) | **`18.75%`** | **`13.00%`** | **`+22.4%`** | **`-48.50 pp` Early / `-40.25 pp` Strict (`4.10×` causal collapse!)** |
| `CF-JEPA 20k` (8× budget) | All 8 (`400` eps) | `36.00%` | `17.75%` | `-1.0%` | `-31.25 pp` Early / `-35.50 pp` Strict (`3.00×` lower) |
| `Brake Hold A^0` | All 8 (`400` eps) | `9.75%` | `7.75%` | `+11.4%` | Passive baseline |
| `B1 Full` *(CW3 matched)* | `cw_{push,pick,stk2}` | `55.33%` | `36.00%` | `+38.5%` | Matched 3-CW reference |
| `B1 --no-cw-cs` | `cw_{push,pick,stk2}` | `49.33%` | `22.67%` | `+20.5%` | **`-6.00 pp` Early / `-13.33 pp` Strict (`1.59×` drop without 8D CW codec!)** |
| `B1 Full` *(Abs4 matched)* | `pusht` + CW3 | `54.00%` | `37.00%` | `+42.3%` | Matched 4 absolute-target reference |
| `B1 --no-cw-cs --no-delta-param` | `pusht` + CW3 | `41.50%` | `17.50%` | `+6.8%` | **`-12.50 pp` Early / `-19.50 pp` Strict (`2.11×` drop without E1 $\delta$-param + CW codec!)** |

### Remaining Background Arms Actively Running (0-ECC GPUs `{0, 5, 6}`)
- **GPU 0**: `P1 b1_canon --no-anchors` (3/8 done); **`P3 online_closed_loop --p3-phi-tiebreak 0.15 b1_canon`** (`20k` native steps/dom, `4h25m` into `fetch_push`) $\to$ `P3 online_closed_loop prior_only`.
- **GPU 5**: `P3 b1_canon --force-zero-contact` (final domain `cw_stacking2`, 7/8 done!) $\to$ single-JSON 8-dom 0-ECC `P3 b1_canon`; **`P3 online_closed_loop --p3-phi-tiebreak 0.15 cf_jepa_canon`** (`20k` native steps/dom, started `35m` ago).
- **GPU 6**: `P1 b1_canon --no-history` (4/8 done: `fetch_push 78/74%`, `fetch_slide 64/50%`, `ogbench_single 96/88%`, `ogbench_double 86/80%`).
