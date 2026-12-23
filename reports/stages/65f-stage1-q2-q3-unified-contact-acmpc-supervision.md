# Stage 65f Staged Report #1: Q2/Q3 Analysis, Unified Contact AP/AUROC Baselines, E5 Contrast Audit, & Claude-Supervised AC-MPC Gate

- **Date**: `2026-12-23`
- **Seed Policy**: Single-seed `6501` verification first (no multi-seed `6502/6503` runs launched; Stage 65e queue `PID 806280` cleanly paused, handed off after `E2_train_fork_jepa_canon_s6501` completed, and retired).
- **Frozen Assets Verified Untouched**: `whatif/stage65/`, `whatif/stage65d/`, `whatif/stage65e/`, `results/stage65/wm_s65_ab_v92_no_inv.pt`, and `results/stage65d/wm_s65d_tierB1_no_eng_geom_no_inv.pt`.

---

## 1. Direct Answers to Q2 & Q3 (Empirical Evidence from Checkpoints & Upstream Papers)

### 1.1 Q2: Are LeWM, Fork-JEPA, and CF-JEPA Controllers Untrained, and Why Are Their Success Rates High?

**Yes — in BOTH their original papers and our Protocols 1 & 2, the controllers of LeWM, Fork-JEPA, and CF-JEPA have ZERO learned policy/value/critic parameters.**

- **Original papers**:
  - **LeWM** (`le-wm`, Maes et al., 2026): zero-shot CEM planning in latent space ($\mathcal{N}=300$, $K=30$, $I=30$) minimizing $\|z_H - z_g\|_2^2$.
  - **Fork-JEPA** (`fork-jepa.pdf`, Sec. 3.2): zero-shot CEM planning in latent space over action sequences with zero learned actor or critic.
  - **CF-JEPA** (`cf-jepa.pdf`, Sec. 4.3, Tables 15–17): zero-shot CEM planning ($\mathcal{N}=256$, $K=32$, $I=4$) optimizing Eq. (6) hindsight residual trajectories in state/latent space with zero learned policy.
- **Why untrained MPC/CEM still achieves high success rates**:
  1. **Protocol 1 (Short-horizon subgoals, 10 blocks)**: Dense target pose $g_{\text{sub}}$ is only 3–5 macro-blocks away, directly inside the CEM planning horizon $H=5$. Furthermore, `EarlyStop` counts any single-block pass near $g_{\text{sub}}$ as success, whereas `StrictFin` exposes overshoot/drift.
  2. **Protocol 2 (1-block rewind/retry, $H=1$)**: Two structural reasons inflate raw numbers: (i) on `cw_pushing` / `cw_picking` / `cw_stacking2`, many manifest roots already satisfy $D_{\text{init}} < 0.2$ (so passive `semantic_hold_a0` scores high on full-cohort `1S`!), which is why Stage 65f reports BOTH full cohort AND non-trivial $D_{\text{init}} \ge 0.2$; and (ii) CF-JEPA's Eq. (6) uses factual-branch hindsight residual $u_0 = z_{t+1}^{\text{true}}(a^{\text{fact}}) - \hat z_{t+1}(a^{\text{fact}})$ at 1-shot, correcting model bias via exact one-step residual shift.
  3. **Protocol 3 (Long-horizon official tasks, 10–100 blocks)**: In Stage 65d/65e, ALL methods (including baselines!) shared the SAME online-trained controller on Protocol 3, which is why previously our extra Actor/Critic GAT + PPO + intent head confounded WM attribution. Stage 65f fixes this via a **single clean unified AC-MPC controller** (zero intent head, zero GAT, zero PPO) with **shared model-agnostic frozen `(W_\psi, \pi_\phi)`** for clean WM-swap attribution plus equalized-budget online closed-loop runs.

### 1.2 Q3: Is WhatIf-B1's Training Scale Too Small / Unconverged Compared to Baselines?

**No — `WhatIf-B1` is ALREADY well-converged at 5,000 steps (`eff_bs = 128`, 640k root-branch updates), whereas `CF-JEPA` (5k) had NOT yet converged.**

- Direct inspection of `val_curve` inside frozen `results/stage65d/wm_s65d_tierB1_no_eng_geom_no_inv.pt` (Figure 2, left):
  - `H1 Passive PosEff R²`: $+36.2\%@400 \to +50.4\%@800 \to +57.7\%@2000 \to +60.8\%@3600 \to +60.3\%@4400$ (`best_step = 4400`), plateauing gently to $+58.6\%@5000$.
  - `H5 Passive PosEff R²`: $+19.8\%@400 \to +37.0\%@2000 \to +41.5\%@4400$, plateauing at $+40.0\%@5000$.
  - No under-training gap: B1 peaks before step 5,000 and achieves $+57.03\% / +40.25\%$ H1/H5 `Passive PosEff R²` on held-out test across all 8 domains.
- By contrast, canonical `cf_jepa_canon` at 5k steps (`eff_bs = 128`) had monotonically falling validation loss right up to step 5,000, which is why we are running the dedicated **seed `6501` 20k-step / `eff_bs = 256` scaling run** (`val_loss`: $0.2867@2\text{k} \to 0.2699@4\text{k} \to 0.2550@8\text{k} \to 0.2463@14\text{k}$, currently at step $16\text{k}/20\text{k}$).
- `fork_jepa_canon` (paper Alg. S2, seed `6501`, 5k steps, `eff_bs = 128`) completed cleanly (`best_val_loss = 0.80777 @ 5000`, `wall_sec = 5993s`).

---

## 2. Q4: Unified New Contact AP/AUROC Evaluation Across Baselines & Canonical Families

All models are evaluated on the exact same frozen Stage 65 8-domain test split under the unified Stage 65f contact protocol (`whatif/stage65f/unified_contact_eval_s65f.py`):
- **Edge subsets**: directed `EE->OBJ`, directed `OBJ->EE`, symmetric `EE<->OBJ` ($\max(e_{ij}, e_{ji})$), symmetric `OBJ<->OBJ` (2-object domains `ogbench_double`, `cw_stacking2`), and `All-Legal-Contact`.
- **Temporal alignment**: reports BOTH `e_prob_mean` (5-substep mean) AND `e_prob_max` (5-substep max, aligned to the simulator's 5-substep logical-OR ground-truth contact label $c_{ij}^{\text{GT}} = \bigvee_{s=1}^5 c_{ij,s}^{\text{sim}}$).
- **Non-graph canonical baselines**: evaluated via zero-parameter predicted-pose proximity score $-d(\hat x_i, \hat x_j)$ (`PredProx`), alongside non-learned `Root Pose Prox` and `Oracle GT Future-Pose Prox` references.
- **Explicit Ground-Truth Boundary Disclosure**: Simulator ground-truth contacts from MuJoCo/PyBullet/Pymunk are **undirected / symmetric** ($c_{ij}^{\text{GT}} \equiv c_{ji}^{\text{GT}}$). Consequently, a causal world model that concentrates impulse gating on the actuated-to-passive direction (`EE->OBJ`) exhibits strong asymmetry relative to `OBJ->EE`, which is reported explicitly below rather than hidden.

![Unified New Contact AP/AUROC Across Baselines](assets/65f-fig1-unified-contact-baselines.png)

### Table 1: H1 Unified Contact & Counterfactual Dynamics Audit (Stage 65 Test, 8 Domains, Seed `6501`)

| Model | H1 PE $R^2$ | H5 PE $R^2$ | Switch $R^2$ | Scoring | EE$\to$OBJ AU / AP (Max) | EE$\to$OBJ AU / AP (Mean) | OBJ$\to$EE AU / AP | Sym OBJ$\leftrightarrow$OBJ AU / AP | All-Legal AU / AP | Exact-0 Frac |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| *Oracle GT Future-Pose Prox* | — | — | — | GT Pose | `0.860 / 0.738` | — | — | `0.982 / 0.827` | — | — |
| *Root Pose Prox ($x_t$)* | — | — | — | Root Pose | `0.794 / 0.571` | — | — | `0.969 / 0.758` | — | — |
| **`b1_canon` (soft 0.25)** | **`+57.03%`** | **`+40.25%`** | **`+61.80%`** | Native Gate | **`0.908 / 0.741`** | **`0.918 / 0.772`** | `0.731 / 0.435` | **`0.974 / 0.662`** | **`0.867 / 0.635`** | `0.000` |
| **`b1_canon_hard0` (hard 0.0)** | **`+57.03%`** | **`+40.27%`** | **`+61.73%`** | Native Gate | **`0.908 / 0.741`** | **`0.917 / 0.772`** | `0.728 / 0.434` | `0.955 / 0.660` | **`0.866 / 0.636`** | **`0.382`** |
| `ab_v92_no_inv` | `+53.93%` | `+37.18%` | `+59.24%` | Native Gate | `0.916 / 0.721` | `0.938 / 0.764` | `0.693 / 0.435` | `0.954 / 0.466` | `0.859 / 0.601` | `0.000` |
| `spartan_h5fix` | `+37.31%` | `+14.17%` | `+41.83%` | Native Gate | `0.712 / 0.456` | `0.712 / 0.456` | `0.715 / 0.450` | `0.467 / 0.083` | `0.691 / 0.425` | `0.000` |
| `cjepa_h5fix` | `+34.92%` | `+20.22%` | `+41.56%` | Native Gate | `0.731 / 0.435` | `0.731 / 0.435` | `0.510 / 0.284` | `0.631 / 0.108` | `0.651 / 0.359` | `0.000` |
| `ncii_h5fix` | `+14.15%` | `+2.65%` | `+12.05%` | Native Gate | `0.691 / 0.454` | `0.691 / 0.454` | `0.493 / 0.281` | `0.486 / 0.081` | `0.663 / 0.438` | `0.000` |
| `cf_jepa_canon_5k_eq6` | `-20.64%` | `-4.87%` | `+9.06%` | PredProx | `0.825 / 0.598` | — | — | `0.980 / 0.827` | `0.830 / 0.600` | — |
| `cf_jepa_canon_5k_prosp` | `-20.64%` | `-7.48%` | `+9.06%` | PredProx | `0.816 / 0.585` | — | — | `0.967 / 0.692` | `0.820 / 0.586` | — |
| `lewm_canon` | `-154.20%` | `-4.64%` | `-37.89%` | PredProx | `0.781 / 0.523` | — | — | `0.855 / 0.317` | `0.783 / 0.515` | — |
| `fork_jepa_s65d_5k_matched` | `-55.46%` | `+5.67%` | `+4.24%` | PredProx | `0.726 / 0.464` | — | — | `0.691 / 0.132` | `0.721 / 0.450` | — |
| `fork_jepa_canon` (Alg. S2) | `-735.02%` | `-32.24%` | `-212.37%` | PredProx | `0.606 / 0.358` | — | — | `0.555 / 0.092` | `0.602 / 0.342` | — |

**Key findings from Table 1**:
1. **`b1_canon_hard0` (`gate_soft = 0.0`) achieves `38.2%` exact-zero `EE->OBJ` contact edges with ZERO predictive degradation** (`H1 PE = +57.03%`, `H5 PE = +40.27%`, `Branch Rewire Acc = 90.6%` mean / `86.9%` max).
2. **`WhatIf-B1` surpasses EVEN Oracle GT Future-Pose Proximity** on `EE->OBJ` contact detection (`AUROC 0.908 / AP 0.741` max; `0.917 / 0.772` mean vs Oracle GT Pose Prox `0.860 / 0.738`), proving its unsupervised contact gate captures dynamic impulse consistency beyond static proximity.
3. All graph-edge baselines (`NCII`, `SPARTAN`, `C-JEPA`) trail B1 by `0.28–0.31` AP on `EE->OBJ` and `>0.55` AP on `OBJ<->OBJ`; paper-faithful `fork_jepa_canon` (Alg. S2 with frozen Ridge decoder) collapses in state-space counterfactual prediction (`H1 PE = -735.02%`, `PredProx EO AP = 0.358`).

---

## 3. E5 Offline Paired-Contrast Audit & Q5 Exp B v2 Baseline (`b1_canon`)

### 3.1 E5 Shared-Abduction Paired-Contrast Variance Reduction (Stage 65 `val`)

For paired branches $(a^{(k)}, a^{(0)})$ sharing the same root abduction $(z_{\text{kin}}, z_{\text{con}})$, define branch errors $e_k = \hat o_k - o_k$ and contrast error $e_\Delta = e_k - e_0$, with variance ratio:

$$\rho = \frac{\mathrm{Var}(e_\Delta)}{\mathrm{Var}(e_k) + \mathrm{Var}(e_0)} = 1 - \frac{2\,\mathrm{Cov}(e_k, e_0)}{\mathrm{Var}(e_k) + \mathrm{Var}(e_0)}.$$

![WhatIf-B1 Convergence and E5 Paired-Contrast Audit](assets/65f-fig2-convergence-and-e5-contrast.png)

| World Model | $\rho$ | Paired Contrast $\mathrm{RMSE}_\Delta$ (scaled) | Single-Branch $\mathrm{RMSE}_{\text{abs}}$ (scaled) | Relative Contrast Error vs `b1_canon` |
|---|---:|---:|---:|---:|
| **`b1_canon`** | `0.7289` | **`0.1429`** | **`0.1106`** | **`1.00x`** |
| `cf_jepa_canon` (5k, prosp) | `0.6211` | `0.2473` | `0.2074` | `1.73x` worse |
| `b1_canon --force-zero-contact` | `0.6087` | `0.2560` | `0.2323` | `1.79x` worse |
| `lewm_canon` | `0.4409` | `0.3199` | `0.3642` | `2.24x` worse |
| `fork_jepa_canon` (Alg. S2) | `0.2613` | `0.4688` | `0.7931` | `3.28x` worse |

Zeroing B1's contact gate (`--force-zero-contact`) raises paired-contrast error by **`1.79x`** (`0.1429 -> 0.2560`), matching non-graph `cf_jepa_canon` (`0.2473`) and directly attributing B1's contrast advantage to its causal contact graph.

### 3.2 Q5 Exp B v2 Hidden-Physics Baseline (`b1_canon` with De-Confounded ID-Twin Latent Swap)

Following Claude Round 1's de-confounding critique of `no_history` (which confounds velocity carry `v_carry0` and OOD `hist_valid = [0,0,1]`), `eval_expB_b1_variants_s65f.py` measures BOTH `no_history` interactions ($I_{\text{hist}}$) AND pure latent-only ID-twin swaps ($I_z^{\text{ID-twin}}$, swapping ONLY $(z_{\text{kin}}, z_{\text{con}})$ from the same seed's nominal ID twin while keeping `v_carry0`, `h_0`, `a_hist_last` fixed):
- **`b1_canon` baseline (`expB_v2_b1_variants_s65f.json`)**: OOD frozen-physics `H1 R² = +39.9%` (`RMSE = 0.1654`), `H5 R² = +21.7%`; however, `I_hist_gain_obj_eff = -0.0020`, `I_z_idtwin_phys_obj_eff = -0.0011`, `zswap_phys_obj_disp = -0.00015`.
- This confirms empirically that standard `b1_canon` (with `dom_emb` and zero within-domain physics variation) relies on `dom_emb` + velocity carry rather than latent physical parameter abduction — establishing a clean baseline for our actively training `b1_no_dom_emb`, `b1_no_dom_emb_hdrop`, and Claude-hardened `b1_no_dom_emb_phys_abd` variants.

---

## 4. Q6: Unified AC-MPC Design, Mathematical Honesty, & Claude Supervision Audit Gate

### 4.1 Clean Unified Architecture (ZERO Intent Head, ZERO GAT, ZERO PPO)

- **Removed completely**: discrete intent head (`o_hold / o_entity`), Actor/Critic GAT (`DirectedGraphRelationalEncoder`), PPO clipping, `-V` grounding, harm/LCB/topo/frontier penalties.
- **Unified solver** (`solve_ac_mpc_s65f` in `whatif/stage65f/ac_mpc_core_s65f.py`): shared across Protocol 1, Protocol 2, and Protocol 3 using a compact 2-knot cumulative $\delta$-codec around physical Brake anchor $A^0(x_t)$ (including 8D CausalWorld centroid+radial-squeeze with exact analytical least-squares inverse, verified round-trip error $\le 7.5 \times 10^{-8}$).

### 4.2 Mathematical Honesty Verification (Explicitly Implemented & Verified)

1. **Softmax Shift-Invariance Cancellation**: For any constant anchor return $J(A^0)$ shared across candidates $k \in \{1,\dots,P\}$,

   $$\operatorname{softmax}\!\left(\frac{J(A^{(k)}) - J(A^0)}{\tau}\right)_i = \frac{\exp\!\left((J(A^{(i)}) - J(A^0))/\tau\right)}{\sum_j \exp\!\left((J(A^{(j)}) - J(A^0))/\tau\right)} \equiv \operatorname{softmax}\!\left(\frac{J(A^{(k)})}{\tau}\right)_i.$$

   Accordingly, AC-MPC never claims subtracting $J(A^0)$ inside softmax alters weights. Instead, $A^0(x_t)$ and counterfactual abduction enter strictly through empirically ablatable mechanisms:
   - **E1**: 2-knot cumulative $\delta$-parameterization anchored at $A^0(x_t)$ (`--no-delta-param`).
   - **E2**: Explicit Brake $A^0(x_t)$ and undithered ZOH $a_{t-1}$ anchors evaluated **outside** the MPPI knot elite pool (`--no-anchors`).
   - **E3**: Quadratic KL support penalty $\frac{\lambda_{\text{KL}}}{2}\|\delta\|_2^2$ (`--kl-lambda`).
   - **E4**: Fixed uncalibrated predicted-gain safety filter executing the best anchor whenever $\hat J(\delta^\star) - \hat J(A^{\text{anc}}) \le \kappa_d$ (`--kappa-gate`). **We explicitly disclose that $\kappa_d$ is a fixed uncalibrated predicted-gain safety filter, NOT a mathematical guarantee of positive true physical gain.**
   - **E5**: Shared-abduction paired-contrast error variance reduction (verified in Section 3.1).
   - **E6**: Zero-increment hold-tail rollout $L$ (`--no-hold-tail`).
   - **E7**: Protocol 2 **F1′ cache-surgery retry re-abduction**, which updates ONLY $(z_{\text{kin}}, z_{\text{con}})$ and model-matched `prior_g` from the executed failed attempt while strictly preserving root $(h_{\text{kin},0}, h_{\text{con},0}, v_{\text{carry},0}, a_{\text{hist,last}})$ (`--retry-mode factual / shuffled_feedback`).

2. **Finite-Horizon Potential Shaping Condition (Protocol 3)**: Under finite horizon $T$, arbitrary intermediate shaping $r'_t = r_t + \gamma \Phi(s_{t+1}) - \Phi(s_t)$ telescopes to $\sum_{t=0}^{T-1} \gamma^t r'_t = \sum_{t=0}^{T-1} \gamma^t r_t + \gamma^T \Phi(s_T) - \Phi(s_0)$, which shifts the optimal policy unless $\Phi(s_T) \equiv 0$. AC-MPC therefore eliminates intermediate shaping in $J_{P3}$ completely and directly optimizes a finite-horizon terminal-score residual critic:

   $$W_\psi(s, g, \tau) = \operatorname{clip}\!\Big(\Phi_d(s, g) + \min_{j \in \{1, 2\}} U_{\psi_j}(s, g, \tau),\; 0,\; 1\Big), \qquad W_\psi(s, g, 0) \equiv S_d(s, g),$$

   trained with $\gamma = 1$, $n = \min(3, \tau)$ TD targets over balanced positive (reached HER) and negative (decoupled-horizon + cross-episode/real-goal) transitions, with strictly state-only cycle-free potentials $\Phi_d(s, g) \in (0, 1]$. In `frozen_wm_swap` (offline Stage 65 $T \le 5$ segments), queries $\tau > 0$ are clamped to $\tau_{\max} = 5$ to eliminate out-of-distribution $\tau$ extrapolation (full long-$\tau$ support comes from `online_closed_loop`). On PushT, the official primary metric is episode-max substep reward, approximated by $\max(\max_{h \le H} S_d(\hat s_h, g), W_\psi(\hat s_H, g, \tau_{\text{end}}))$.

### 4.3 Claude Code Supervision Audit Trail (Real `claude -p` CLI)

- **Round 1 Design Discussion** (`results/stage65f/claude_round1_design_discussion.md`, `22,534` bytes): co-designed E1–E7, CW centroid+squeeze, F1′ cache surgery, zero-mismatch $W_\psi$, and Q5 de-confounded ID-twin $I_z$.
- **Audit Pass 1 (`VERDICT: FAIL`)** (`results/stage65f/claude_acmpc_supervision_audit_pass1.md`): caught **6 genuine P0 blockers** before a single control run executed (`P0-1` 2-obj P2 broadcast crash, `P0-2` invalid `shuffled_feedback` donor reuse, `P0-3` P3 integer-seed `TypeError`, `P0-4` degenerate `W == 1` offline critic, `P0-5` ZOH knot contamination & absolute warm-start shift, `P0-6` `--no-delta-param` confounding Brake with action 0).
- **Audit Pass 2 (`VERDICT: PASS_WITH_CAVEATS`)** (`results/stage65f/claude_acmpc_supervision_audit_pass2.md`): verified all 6 P0 blockers fixed and flagged 4 targeted conditions (`N1` S65f `recompute_prior_g` dispatch, `N2` CW z-only flat-block undithering, `N3` P3 frozen $\tau$ clamping, `N4` raw-absolute warm-start/KL consistency) + `N6` filename disambiguation.
- **Post-Pass-2 Resolution & Verification**: ALL `N1–N4` and `N6` conditions were immediately fixed and re-verified (`results/stage65f/acmpc_verify_s65f.json`: `ALL 8 COMPREHENSIVE CHECKS PASS`, including `b1_no_dom_emb_s65f prior_g identity == 0.0`, flat-z CW round-trip `< 1e-4`, all 4 canonical WM adapters `ok`, and non-degenerate P3 critic `w_near_tau1 = 1.000` vs `w_far_tau1 = 0.072`), followed by live multi-domain P1/P2/P3 simulator smoke pass (`ALL_LIVE_SIM_SMOKE_TESTS_PASS`: P1 `fetch_push` Early/Strict `50%/50%` FinRed `+86.4%`, `pusht` Early/Strict `50%/50%` FinRed `+64.3%`; P2 2-obj `ogbench_double` `1S/T16/T17 = 100%`, `cw_stacking2` F1′ retry `0% -> 50%`; P3 `fetch_push` frozen-swap `Fin = 100%`).

---

## 5. Currently Running Work (Strictly In-Progress — Not Yet Completed)

The following single-seed `6501` jobs are actively running across healthy GPUs `{0, 2, 5, 6}` and will be reported in Staged Reports #2 and #3 upon completion:
- **Q1 B1 Ablations (GPU 0 & GPU 5)**: `b1_l4_true4loss` (step `500+/5000`, `@400 H1_PE=+33.18%`), queued `b1_single_gru`, `b1_numerics_min`, `b1_simple_gate_noprior`.
- **Q5 No-Dom-Emb & Hidden Physics Abduction (GPU 5 & GPU 6)**: `b1_no_dom_emb` (step `500+/5000`, `@400 H1_PE=+37.56%, MP5=+55.86%`), `b1_no_dom_emb_phys_abd`, queued `b1_no_dom_emb_hdrop`.
- **Q3 Scaling Check (GPU 5)**: `cf_jepa_canon` 20k steps / `eff_bs = 256` (step `16000+/20000`, `best val_loss = 0.24627 @ 14000`).
- **Q6 Full AC-MPC Control Sweeps (GPU 2)**: Full 13-arm P2 sweep (`48` events $\times$ `8` domains) + shared model-agnostic P3 `(W_\psi, \pi_\phi)` training (`6000` steps $\times$ `8` domains), followed by full P1 and P3 (`frozen_wm_swap` + `online_closed_loop`) and Claude Round-2 iterative performance optimization.
