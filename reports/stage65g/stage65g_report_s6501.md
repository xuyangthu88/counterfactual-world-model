# Stage 65g Staged Report (Seed `6501`): Terminal Latent Subgoal Distance & 5× Physics-Randomized Scaling

- **Task ID**: `agy_scale_latent_1798017167` (independent Stage 65g addendum to `agy_b1_acmpc_1798012391` / `stage65f`)
- **Updated**: `2026-12-23 20:06 +08` (**Staged Milestone 1**: Part 1 Claude Pass 2 cleared + 4/9 full 400-episode JEPA paired arms complete; Part 2 5× dataset 100% collected & audited + frozen `b1_canon` baseline evaluated; `b1_canon` Part 1 CPU-parallel & Part 2 5× GPU queue active)
- **Strict Scope & Coordination**: Single-seed `6501`; preserves `B1` & `B1-NoDomEmb` mainline (no multi-seed, no unrelated architectures); healthy GPUs `{0, 2, 5, 6}` only (GPUs `4, 8` excluded), strictly yielding to running `stage65f` workers; zero edits to `whatif/stage65f/` or frozen checkpoints.

---

## 1. Part 1 — Terminal Latent-Space Distance vs. Physical Terminal Cost on Subgoal Reachability (`P1`)

### 1.1 Mathematical Formulation & Paired Control Protocol

Under identical frozen world models, identical `P1` subgoal manifests (`data/stage65e/manifest_fork25_50ep_s65e.pt`, $50$ episodes $\times$ $8$ domains $= 400$ paired episodes), identical CEM candidate budgets ($P=300$ candidates, $E=30$ elites, $I=6$ iterations, shrinking horizon $H_k = \min(5, 10 - k)$, identical per-episode RNG seed streams), and **identical physical goal tolerances** (`GOAL_TOL_PHYS_S59` / `_subgoal_reached`), we compare terminal physical cost against terminal latent-space distance:

$$J_{\text{phys\_term}}(\mathbf{a}_{1:H}) = -d_{\text{phys}}\!\left(\hat{x}_{t+H}, g\right), \qquad J_{\text{latent\_term}}(\mathbf{a}_{1:H}) = -\left\|\,W^{1/2}\!\left(\phi(\hat{x}_{t+H}) - \phi(g)\right)\,\right\|_2$$

where:
- **Frozen JEPA models (`fork_jepa_canon`, `lewm_canon`)** compare `native_latent_term` ($\phi = E_{\text{JEPA}}$ directly in native full-state latent space with $W = I$, bypassing the Ridge state decoder) against `phys_term` (Ridge-decoded state scored with exact physical terminal distance $d_{\text{phys}}$). Per Claude Pass 2 attribution discipline, any gain on JEPA models jointly reflects **(a)** switching from physical distance to native latent distance and **(b)** removing per-candidate Ridge decoding error.
- **Frozen `b1_canon` (`AblationWhatIfV92Tier`)** cannot use its internal kinematic/contact node encoders for absolute passive-object subgoal scoring because `ablation_tiers_s65d.py` explicitly masks `x[..., 0:2] * (1.0 - is_obj)` (verified `obj_xy_shift_con_enc_diff == 0.0`, `ee_xy_shift_con_enc_diff == 1.598`). Instead, `b1_canon` compares `phys_term` (and Stage 65f trajectory-shaping `phys_s65f` as secondary reference) against three strictly train/val-fitted full-state latent encoders (zero test-goal access):
  1. `crl_latent_term`: contrastive InfoNCE encoder $\phi_{\text{CRL}}$ fitted strictly on Stage 65 `train` with uniform temporal horizon sampling $\Delta t \in \{1, 2, 3, 4, 5\}$ (~20% each) and episode-disjoint validation (`mean OOS-val Spearman = 0.757`, `Kendall = 0.644`, fit `496s`, `467,968` params across 8 domains).
  2. `crl_latent_valw`: same $\phi_{\text{CRL}}$ with diagonal metric weights $W = \operatorname{diag}(w)$ calibrated strictly on Stage 65 `val_fit` via non-negative ridge regression against $d_{\text{phys}}$ (`val_eval` held out).
  3. `metric_latent_term`: smooth-L1 physical-distance-preserving encoder $\phi_{\text{metric}}$ fitted strictly on Stage 65 `train` (`mean OOS-val Spearman = 0.788`, `Kendall = 0.679`, fit `592s`).

### 1.2 Claude Code Supervision Gate (`VERDICT: PASS_WITH_CAVEATS`, Zero P0 Blockers)

- **Pass 1 (`2026-12-23 17:32 +08`, real `claude -p` CLI)**: `VERDICT: FAIL` — caught 2 P0 blockers prior to any encoder fitting or control runs (`P0-1`: `official_final_score` scored against P1 subgoal instead of env `info`; `P0-2`: `dt=5` had 0% sampling probability). Raw audit: `results/stage65g/claude_part1_audit_pass1.md`.
- **Pass 2 (`2026-12-23 17:38 +08`, real `claude -p` CLI)**: **`VERDICT: PASS_WITH_CAVEATS`** (zero P0 blockers on `whatif/stage65g/latent_subgoal_s65g.py`, audited SHA256 `2130f430e20e52b7ee6539f1079e845df7f2ceb9fb5780b55563966a7f47df4d`; post-polish SHA256 `b6395261cb4e0130206131f158895c077ffa00dec56231c0eaab1996410d8177` applying only cleared non-blocking docstrings + `n_blks_run/terminated/truncated` logging). Raw audit: `results/stage65g/claude_part1_audit_pass2.md`; gate cleared (`passed: true`, `smoke_verified: true`) in `results/stage65g/claude_part1_gate.json`.

### 1.3 Verified 400-Episode Paired Results (Completed JEPA Arms; `b1_canon` Running on CPU)

All 4 completed arms ran strictly hardware-matched (`cpu_8dom_parallel_8t_per_dom`, `CUDA_VISIBLE_DEVICES=""`, MuJoCo `3.3.7` overlay). Statistical significance uses **source-clustered paired bootstrap** ($4,000$ resamples clustered by `source_ep`, $285$ unique source clusters across $400$ episodes, per Claude Pass 2).

![Stage 65g Part 1 Paired Results](fig_part1_latent_vs_phys_p1_s65g.png)

| Frozen Model & Scoring Mode | Ever-Reached (Budget 10 blks) | Strict Final (Block 10) | Best Dist Red. (%) | Final Dist Red. (%) | Official Primary (10-blk P1 window) | Subgoal Native Final | Plan Latency excl. ep0 (ms/blk) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fork_jepa_canon / phys_term` | 16.00% | 10.00% | +33.1% | -8.9% | 0.0688 | 0.1735 | 3997.4 |
| `fork_jepa_canon / native_latent_term` | **18.25%** | **13.75%** | +34.8% | +3.9% | 0.0710 | 0.2111 | **3647.3** (-8.8%) |
| `lewm_canon / phys_term` | 21.00% | 13.50% | +41.6% | +11.0% | 0.0702 | 0.2128 | 4516.9 |
| `lewm_canon / native_latent_term` | **25.50%** | **19.50%** | +43.6% | +12.6% | 0.0812 | 0.2751 | **3520.1** (-22.1%) |

#### Source-Clustered Paired Bootstrap Contrasts ($N=400$ paired episodes, $285$ source clusters)

| Paired Contrast (`Latent - Phys`) | $\Delta$ Ever-Reached (95% CI, $p$) | $\Delta$ Strict Final (95% CI, $p$) | $\Delta$ Official Primary (10-blk P1 window) | Paired W / L / T (Strict Final) |
| :--- | :---: | :---: | :---: | :---: |
| `fork_jepa_canon`: `native_latent_term - phys_term` | $+2.25\text{ pp}$ ($[-1.74, +6.22]$, $p=0.306$) | **$+3.75\text{ pp}$** ($[+0.78, +6.64]$, **$p=0.0155$**) | $+0.21\text{ pp}$ ($[-1.75, +2.13]$, $p=0.800$) | $27 / 12 / 361$ |
| `lewm_canon`: `native_latent_term - phys_term` | **$+4.50\text{ pp}$** ($[+0.26, +8.46]$, **$p=0.0430$**) | **$+6.00\text{ pp}$** ($[+2.51, +9.29]$, **$p<0.0005$**) | $+1.10\text{ pp}$ ($[-0.69, +2.97]$, $p=0.249$) | $44 / 20 / 336$ |

#### Key Verified Findings & Honest Caveats (Part 1 So Far)
1. **Native terminal latent distance significantly improves strict terminal subgoal reachability on BOTH frozen JEPA models** while reducing planning latency by $8.8\%\text{--}22.1\%$ (`fork_jepa_canon`: $+3.75\text{ pp}$ Strict Final, $p=0.0155$; `lewm_canon`: $+4.50\text{ pp}$ Ever-Reached $p=0.0430$ and $+6.00\text{ pp}$ Strict Final $p<0.0005$).
2. **Strong domain heterogeneity (NOT uniformly positive!)**:
   - Large statistically significant gains occur on **OGBench** (`lewm_canon` `ogbench_single`: $+24.0\text{ pp}$ Early / $+18.0\text{ pp}$ Strict, $p \le 0.004$; `ogbench_double`: $+24.0\text{ pp}$ Early / $+18.0\text{ pp}$ Strict, $p \le 0.002$; `fork_jepa_canon` `ogbench_double`: $+16.0\text{ pp}$ Early / $+14.0\text{ pp}$ Strict, $p \le 0.003$) and **PushT** (`lewm_canon`: $+10.0\text{ pp}$ Strict, $p=0.024$).
   - **Degradation on CausalWorld `cw_picking`** (`lewm_canon`: $-14.0\text{ pp}$ Early $p=0.036$, $-10.0\text{ pp}$ Strict $p=0.053$) and `cw_pushing` ($-10.0\text{ pp}$ Early, $p=0.100$), where full-state native latent distance is diluted by 3-finger robot kinematics rather than focusing exclusively on the passive block pose.
3. **Official 10-block P1-window task score** changes are small and statistically indistinguishable from zero ($+0.21\text{ pp}$ / $+1.10\text{ pp}$, $p \ge 0.25$) because P1 targets 5-block manifest subgoals rather than full-horizon task goals.
4. **Pending (`b1_canon` 5 paired arms — NO claims made yet)**: `b1_canon:{phys_term, crl_latent_term, crl_latent_valw, metric_latent_term, phys_s65f}` are currently running on CPU (`PIDs 2024772 / 2024773`, 8-domain parallel) and will directly test whether learned terminal latent distance helps a model that already outputs accurate physical coordinates without a Ridge decoder bottleneck.

---

## 2. Part 2 — Verified 5× Physics-Randomized Data Expansion & Controlled Counterfactual / Exp-B Evaluation

### 2.1 Explicit Budget Accounting (Audited Old Stage 65 vs. Corrected 5× Total Scale)

Direct audit of frozen Stage 65 train (`data/stage65/*_train.pt`) confirmed it already contained $65,536$ roots and **$4,845,155$ (~4.85M) unique native simulator transitions** ($4,910,790$ fork-expanded rollout steps). Per the latest user correction (*"告诉数据不是1M个训练根，在旧集基础上扩大5倍即可"*), Stage 65g expanded total training data to **exact $5.00\times$ of old Stage 65 = $327,680$ independent training roots** ($40,960$ roots/domain $\times$ $8$ domains, stored in `data/stage65g/train_5x/` as $5$ shards $\times$ $8,192$ roots/shard). All 40 shards and 32 isolated eval splits are **100% collected and verified** (`results/stage65g/dataset_5x_manifest_s65g.json`, `results/stage65g/dataset_5x_audit_s65g.json`: `all_checks_pass = true`).

| Dataset Split | Training Roots | Source Episodes | Factual Raw Future Steps | Unique Factual (Hist+Fut) Trans | Unique Fork ($k=1,2$) Trans | Total Unique Native Trans | Fork-Expanded Rollout Steps | Total Env Native Steps | Disk Size |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Old Stage 65 Train ($1\times$ fixed phys)** | 65,536 (8,192/dom) | 11,200 | 1,637,535 | 1,571,900 | 3,273,255 | **4,845,155 (4.85M)** | 4,910,790 (4.91M) | — | 3.15 GB |
| **Stage 65g Matched (`old_phys_65k`, $1\times$)** | 65,536 (8,192/dom) | ~10,855 | ~1.63M | ~1.57M | ~3.27M | ~4.84M | ~4.90M | `shard0` subset | 0.82 GB |
| **Stage 65g Expanded (`phys_5x`, exact $5\times$)** | **327,680 (40,960/dom)** | **54,277** | **8,154,815** | **7,855,395** | **16,361,635** | **24,217,030 (24.22M)** | **24,516,450 (24.52M)** | **41,799,891** (`31.67M` fresh + `10.13M` Fetch) | **4.12 GB** |

#### Verified Physics-Randomization & Isolation Invariants (`part2_pilot_verify_s65g.json` & `dataset_5x_audit_s65g.json`)
- **Genuine live physics effect on all 8 domains**: Scaling passive-object mass + proportional inertia + friction (PushT: moment ratio + shape friction) yields live trajectory divergence $\max \|\Delta p_{\text{obj}}\| \in [0.28, 4.64]$ across all 8 domains, with $100\%$ verified persistence across factual/counterfactual sibling forks ($k=0,1,2$) after fixing PushT `restore()` reset and MuJoCo `mj_setConst` `m.eq_data` drift ($0.00\text{e}+00$ nominal parity under pinned MuJoCo `3.3.7`).
- **Strict isolation & zero leakage**:
  - Zero episode-seed overlap across all 40 `train_5x` shards (`12M+`), all 32 eval splits (`val/test_phys_id` `21M/23M`, `val/test_phys_ood` `22M/24M`), old Stage 65 (`train/val/test`), and frozen held-out Experiment B v2 (`SEED_BASE=9800000`).
  - Parameter support separation: `train_5x` uses $20.3\%$ nominal + $79.7\%$ interior ($m \in [0.75, 1.25]$, $\mu \in [0.60, 1.40]$; PushT $I \in [0.60, 1.60]$, $\mu_{\text{pt}} \in [0.02, 0.25]$), strictly disjoint from `val/test_phys_ood` exterior shells and frozen Experiment B v2 ($m \in \{0.7, 1.3\}$, $\mu \in \{0.5, 1.5\}$).
  - `phys_params` are **never** passed into any model (`assert 'phys_params' not in batch` verified in `CompactShardPoolS65G` for both `old_phys_65k` and `phys_5x`).

### 2.2 Frozen Baseline (`b1_canon`) Evaluation & Pending 5× Factorial Control Matrix

![Stage 65g Part 2 Baseline](fig_part2_scale_phys_expB_s65g.png)

| Arm (`seed=6501`, `eff_bs=128`) | Data Scale & Physics | Steps | Nom Test H1 / H5 PosEff $R^2$ | Unified Contact Max EO AU/AP | Phys-ID H1 / H5 PosEff $R^2$ | Phys-OOD H1 / H5 PosEff $R^2$ | Held-Out Exp B v2 OOD Phys H1 $R^2$ / RMSE | Exp B v2 $I_{\text{hist}}^{\text{phys}}$ / $z\text{Swap}^{\text{phys}}$ | Status |
| :--- | :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `b1_canon` (frozen Stage 65d) | 65,536 (1× fixed) | 5,000 | +57.01% / +40.26% | 0.909 / 0.742 | +41.48% / +15.95% | +31.60% / +9.27% | +39.94% / 0.1654 | +0.0013 / -0.0002 | **Completed** |
| `b1_nodom_oldphys_5k` & `b1_oldphys_5k` | 65,536 (1× phys-rand) | 5,000 | — | — | — | — | — | — | Queued (`gpu_queue_s65g`) |
| `b1_nodom_5xphys_5k` & `b1_5xphys_5k` | 327,680 (5× phys-rand) | 5,000 | — | — | — | — | — | — | Queued (`gpu_queue_s65g`) |
| `b1_nodom_5xphys_20k` & `b1_5xphys_20k` | 327,680 (5× phys-rand) | 20,000 | — | — | — | — | — | — | Queued (`gpu_queue_s65g`) |
| `b1_nodom_oldfixed_20k` & `b1_oldfixed_20k` | 65,536 (1× fixed) | 20,000 | — | — | — | — | — | — | Queued (`gpu_queue_s65g`) |

- **Verified Baseline Vulnerability (`b1_canon`)**: Under passive-object physical parameter changes, `b1_canon` drops by **$-15.5\text{ / }-24.3\text{ pp}$** on `test_phys_id` and **$-25.4\text{ / }-31.0\text{ pp}$** on `test_phys_ood`, with essentially zero hidden-physics abduction on frozen Experiment B v2 ($I_{\text{hist}}^{\text{phys}} = +0.0013$, $I_{z,\text{idtwin}}^{\text{phys}} = -0.0010$, $z\text{Swap}^{\text{phys}} = -0.0002$).
- **No scaling/physics-training performance gains are claimed yet**: All 8 factorial arms are queued cleanly in `gpu_queue_s65g.py` (`PID 2024771`, `data_5x` gate satisfied, automatic progressive post-training evaluation enabled) and will launch on healthy GPUs `{0, 2, 5, 6}` as soon as `stage65f` vacates any healthy GPU.
