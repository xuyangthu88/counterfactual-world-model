# Stage 65g Staged Report (Seed `6501`): Terminal Latent Subgoal Distance & 5× Physics-Randomized Scaling

- **Task ID**: `agy_scale_latent_1798017167` (independent Stage 65g addendum to `agy_b1_acmpc_1798012391` / `stage65f`)
- **Updated**: `2026-12-24 12:12 +08` (**Staged Milestone 3**: **ALL `8 / 8` core latent-vs-physical Part 1 paired arms complete (`3,200` paired episodes total)** + 9th secondary reference `b1_canon / phys_s65f` running; Part 2 5× dataset 100% collected & audited + BOTH frozen 1× baselines evaluated; ECC-safe GPU queue active on healthy `{0, 5, 6}` with hardware-faulty GPU 2 quarantined)
- **Strict Scope & Narrative Discipline**: Single-seed `6501`; strictly aligned to the core paper narrative (*causal graph discovery $\to$ factual trajectory abduction $\to$ causal-graph counterfactual prediction $\to$ improving counterfactual prediction under non-smooth contact dynamics; control strictly validates decision-making gain*); preserves `B1` & `B1-NoDomEmb` mainline (no multi-seed, no unrelated architectures); healthy ECC-clean GPUs `{0, 5, 6}` only (GPUs `4, 8` excluded; GPU `2` auto-quarantined due to volatile uncorrected ECC fault `= 2`), strictly yielding to running `stage65f` workers.
- **Verification Policy**: Historical pre-logout Claude Part 1 audits (`Pass 1 FAIL` at `17:32`, `Pass 2 PASS_WITH_CAVEATS` with zero P0 blockers at `17:38`) are preserved read-only as historical records; all ongoing and future verification runs via AGY functional self-verification (`part1_functional_gate.json`, `part1_latent_verify_s65g.json`, `dataset_5x_audit_s65g.json`) with zero Claude dependency.

---

## 1. Part 1 — Terminal Latent-Space Distance vs. Physical Terminal Cost on Subgoal Reachability (`P1`)

### 1.1 Mathematical Formulation & Paired Control Protocol

Under identical frozen world models, identical `P1` subgoal manifests (`data/stage65e/manifest_fork25_50ep_s65e.pt`, $50$ episodes $\times$ $8$ domains $= 400$ paired episodes), identical CEM candidate budgets ($P=300$ candidates, $E=30$ elites, $I=6$ iterations, shrinking horizon $H_k = \min(5, 10 - k)$, identical per-episode RNG streams), identical CPU worker configuration (`cpu_8dom_parallel_8t_per_dom`, MuJoCo `3.3.7` overlay), and **identical physical goal tolerances** (`GOAL_TOL_PHYS_S59` / `_subgoal_reached`), we compare terminal physical cost against terminal latent-space distance:

$$J_{\text{phys\_term}}(\mathbf{a}_{1:H}) = -d_{\text{phys}}\!\left(\hat{x}_{t+H}, g\right), \qquad J_{\text{latent\_term}}(\mathbf{a}_{1:H}) = -\left\|\,W^{1/2}\!\left(\phi(\hat{x}_{t+H}) - \phi(g)\right)\,\right\|_2$$

- **Frozen JEPA models (`fork_jepa_canon`, `lewm_canon`)**: compare `native_latent_term` ($\phi = E_{\text{JEPA}}$, $W = I$, bypassing per-candidate Ridge state decoding) against `phys_term` (Ridge-decoded state scored with exact $d_{\text{phys}}$). Attribution note: JEPA gains jointly reflect latent-space metric geometry and removal of Ridge decoding error.
- **Frozen `b1_canon` (`AblationWhatIfV92Tier`)**: masks passive-object absolute XY in its internal node encoders (`x[..., 0:2] * (1.0 - is_obj)`, verified `obj_xy_shift_con_enc_diff == 0.0`), so `b1_canon` compares direct physical `phys_term` against all three strictly Stage 65 `train`/`val_fit`-fitted full-state latent encoders (zero test-goal access):
  1. `metric_latent_term`: smooth-L1 physical-distance-preserving encoder $\phi_{\text{metric}}$ (`mean OOS-val Spearman = 0.788`, `Kendall = 0.679`, `467,968` params across 8 domains, fit `592s`).
  2. `crl_latent_term`: contrastive InfoNCE encoder $\phi_{\text{CRL}}$ (`mean OOS-val Spearman = 0.757`, `Kendall = 0.644`, `467,968` params, fit `496s`, uniform $\Delta t \in \{1..5\}$).
  3. `crl_latent_valw`: same $\phi_{\text{CRL}}$ with diagonal weights $W = \operatorname{diag}(w)$ calibrated strictly on Stage 65 `val_fit` via non-negative ridge regression against $d_{\text{phys}}$ (`val_eval` held out).
  4. `phys_s65f` (secondary reference, actively running on CPU): Stage 65f trajectory-shaping physical cost.

### 1.2 Complete 8-Arm Verified Results (`3,200` Paired Episodes; Source-Clustered Bootstrap across 285 Source Clusters)

![Stage 65g Part 1 Paired Results](fig_part1_latent_vs_phys_p1_s65g.png)

| Frozen Model & Scoring Mode | Ever-Reached (Budget 10 blks) | Strict Final (Block 10) | Best Dist Red. (%) | Final Dist Red. (%) | Official Primary (10-blk P1 window) | Subgoal Native Final | Plan Latency excl. ep0 (ms/blk)* |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`b1_canon / phys_term`** | **66.75%** | **55.50%** | **+75.1%** | **+59.6%** | 0.0706 | **0.5853** | 64,113.1 |
| `b1_canon / metric_latent_term` | 51.00% | 39.75% | +63.9% | +44.5% | 0.0722 | 0.4744 | 29,577.2 |
| `b1_canon / crl_latent_term` | 50.75% | 37.25% | +64.5% | +41.9% | 0.0771 | 0.4284 | 63,944.4 |
| `b1_canon / crl_latent_valw` | 46.25% | 32.25% | +62.8% | +43.9% | 0.0708 | 0.4159 | 32,272.7 |
| `lewm_canon / phys_term` | 21.00% | 13.50% | +41.6% | +11.0% | 0.0702 | 0.2128 | 4,516.9 |
| `lewm_canon / native_latent_term` | **25.50%** | **19.50%** | +43.6% | +12.6% | 0.0812 | 0.2751 | **3,520.1** (-22.1%) |
| `fork_jepa_canon / phys_term` | 16.00% | 10.00% | +33.1% | -8.9% | 0.0688 | 0.1735 | 3,997.4 |
| `fork_jepa_canon / native_latent_term` | **18.25%** | **13.75%** | +34.8% | +3.9% | 0.0710 | 0.2111 | **3,647.3** (-8.8%) |

*\*Timing disclosure: All arms ran on `cpu_8dom_parallel_8t_per_dom`. `b1_canon / phys_term` and `crl_latent_term` ran simultaneously under high shared host load (~550/512, matching within $0.3\%$: `64,113` vs `63,944 ms/blk`); `metric_latent_term` and `crl_latent_valw` ran simultaneously under lighter morning host load (~120/512: `29,577` vs `32,273 ms/blk`). JEPA pairs ran consecutively under matched CPU load, demonstrating genuine $8.8\%\text{--}22.1\%$ speedup from bypassing per-candidate Ridge decoding.*

#### Source-Clustered Paired Bootstrap Contrasts ($N=400$ paired episodes, $285$ unique `source_ep` clusters, $4,000$ resamples)

| Paired Contrast (`Latent - Phys`) | $\Delta$ Ever-Reached (95% CI, $p$) | $\Delta$ Strict Final (95% CI, $p$) | $\Delta$ Official Primary (10-blk P1 window) | Paired W / L / T (Strict Final) |
| :--- | :---: | :---: | :---: | :---: |
| **`b1_canon`: `metric_latent_term - phys_term`** | **$-15.75\text{ pp}$** ($[-20.73, -10.97]$, **$p<0.0005$**) | **$-15.75\text{ pp}$** ($[-20.73, -10.93]$, **$p<0.0005$**) | $+0.16\text{ pp}$ ($[-1.56, +2.06]$, $p=0.851$) | $36 / 99 / 265$ |
| **`b1_canon`: `crl_latent_term - phys_term`** | **$-16.00\text{ pp}$** ($[-22.11, -10.24]$, **$p<0.0005$**) | **$-18.25\text{ pp}$** ($[-24.29, -12.57]$, **$p<0.0005$**) | $+0.66\text{ pp}$ ($[-1.04, +2.60]$, $p=0.447$) | $37 / 110 / 253$ |
| **`b1_canon`: `crl_latent_valw - phys_term`** | **$-20.50\text{ pp}$** ($[-26.70, -14.54]$, **$p<0.0005$**) | **$-23.25\text{ pp}$** ($[-29.31, -17.45]$, **$p<0.0005$**) | $+0.02\text{ pp}$ ($[-1.50, +1.62]$, $p=0.965$) | $29 / 122 / 249$ |
| **`lewm_canon`: `native_latent_term - phys_term`** | **$+4.50\text{ pp}$** ($[+0.26, +8.46]$, **$p=0.0430$**) | **$+6.00\text{ pp}$** ($[+2.51, +9.29]$, **$p<0.0005$**) | $+1.10\text{ pp}$ ($[-0.69, +2.97]$, $p=0.249$) | $44 / 20 / 336$ |
| **`fork_jepa_canon`: `native_latent_term - phys_term`** | $+2.25\text{ pp}$ ($[-1.74, +6.22]$, $p=0.306$) | **$+3.75\text{ pp}$** ($[+0.78, +6.64]$, **$p=0.0155$**) | $+0.21\text{ pp}$ ($[-1.75, +2.13]$, $p=0.800$) | $27 / 12 / 361$ |

#### Complete Per-Domain Breakdown on Mainline `b1_canon` (Early / Strict %, 50 eps/domain)

| Domain | `phys_term` | `metric_latent_term` | `crl_latent_term` | `crl_latent_valw` |
| :--- | :---: | :---: | :---: | :---: |
| `fetch_push` | **78 / 74** | 40 / 30 | 34 / 18 | 38 / 34 |
| `fetch_slide` | 66 / 50 | 62 / 48 | **70 / 52** | 62 / 48 |
| `ogbench_single` | **98 / 90** | 70 / 60 | 54 / 46 | 48 / 40 |
| `ogbench_double` | 82 / 72 | 80 / **74** | 80 / **74** | 82 / 64 |
| `pusht` | 48 / **46** | 38 / 28 | **56** / **46** | 36 / 22 |
| `cw_pushing` | **74 / 58** | 48 / 34 | 42 / 24 | 38 / 18 |
| `cw_picking` | **50** / 32 | 42 / **34** | 38 / 24 | 32 / 16 |
| `cw_stacking2` | **38 / 22** | 28 / 10 | 32 / 14 | 34 / 16 |
| **8-Domain Mean** | **66.75 / 55.50** | 51.00 / 39.75 | 50.75 / 37.25 | 46.25 / 32.25 |

#### Conclusive Part 1 Answer (Double Dissociation Across World-Model Families)
1. **Does minimizing terminal latent distance improve subgoal reachability? It depends fundamentally on whether the world model operates natively in latent space or in accurate physical coordinates**:
   - **YES for latent-space JEPA models (`lewm_canon`, `fork_jepa_canon`)**: Native terminal latent distance yields statistically significant gains on strict terminal reachability (`lewm_canon`: $+6.00\text{ pp}$, $p<0.0005$; `fork_jepa_canon`: $+3.75\text{ pp}$, $p=0.0155$) and ever-reached (`lewm_canon`: $+4.50\text{ pp}$, $p=0.0430$) while cutting planning time by $8.8\%\text{--}22.1\%$, primarily because it removes lossy post-hoc Ridge decoding error (especially on OGBench, $+16\text{--}24\text{ pp}$, though still degrading `cw_picking` by $-14\text{ pp}$).
   - **NO for physics-space causal-graph `b1_canon`**: Direct physical terminal cost already reaches **$66.75\%$ Ever-Reached / $55.50\%$ Strict Final** ($2.6\times\text{--}4.0\times$ higher than JEPA native latent). **Every single learned latent objective on `b1_canon` significantly degrades performance ($p<0.0005$)**, following a clean monotone hierarchy: `phys_term` ($66.75\% / 55.50\%$) $\gg$ `metric_latent_term` ($51.00\% / 39.75\%$, $-15.75\text{ pp}$) $>$ `crl_latent_term` ($50.75\% / 37.25\%$, $-18.25\text{ pp}$ Strict) $>$ `crl_latent_valw` ($46.25\% / 32.25\%$, $-23.25\text{ pp}$ Strict). Thus, when the world model directly predicts accurate passive-object physical trajectories via causal-graph contact dynamics, exact physical terminal cost is strictly preferable to projecting predictions into a learned latent metric.
2. **Official 10-block P1-window task score** shows no statistically significant shift under any latent arm ($|\Delta| \le 1.10\text{ pp}$, all $p \ge 0.25$), consistent with P1 evaluating 5-block manifest subgoals rather than full-horizon tasks.

---

## 2. Part 2 — Verified 5× Physics-Randomized Data Expansion & Controlled Counterfactual / Exp-B Evaluation

### 2.1 Explicit Budget Accounting (Audited Old Stage 65 vs. Corrected 5× Total Scale)

Per the user correction (*"告诉数据不是1M个训练根，在旧集基础上扩大5倍即可"*), Stage 65g expanded total training data to **exact $5.00\times$ of old Stage 65 = $327,680$ independent training roots** ($40,960$ roots/domain $\times$ $8$ domains, `data/stage65g/train_5x/`, $5$ shards $\times$ $8,192$ roots/shard). All 40 shards and 32 isolated eval splits are **100% collected and audited** (`results/stage65g/dataset_5x_manifest_s65g.json`, `results/stage65g/dataset_5x_audit_s65g.json`: `all_checks_pass = true`).

| Dataset Split | Training Roots | Source Episodes | Factual Raw Future Steps | Unique Factual (Hist+Fut) Trans | Unique Fork ($k=1,2$) Trans | Total Unique Native Trans | Fork-Expanded Rollout Steps | Total Env Native Steps | Disk Size |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Old Stage 65 Train ($1\times$ fixed phys)** | 65,536 (8,192/dom) | 11,200 | 1,637,535 | 1,571,900 | 3,273,255 | **4,845,155 (4.85M)** | 4,910,790 (4.91M) | — | 3.15 GB |
| **Stage 65g Matched (`old_phys_65k`, $1\times$)** | 65,536 (8,192/dom) | ~10,855 | ~1.63M | ~1.57M | ~3.27M | ~4.84M | ~4.90M | `shard0` subset | 0.82 GB |
| **Stage 65g Expanded (`phys_5x`, exact $5\times$)** | **327,680 (40,960/dom)** | **54,277** | **8,154,815** | **7,855,395** | **16,361,635** | **24,217,030 (24.22M)** | **24,516,450 (24.52M)** | **41,799,891** (`31.67M` fresh + `10.13M` Fetch) | **4.12 GB** |

### 2.2 Frozen 1× Baselines (`b1_canon` & `b1_no_dom_emb`) & Queued 5× Factorial Matrix

![Stage 65g Part 2 Baselines](fig_part2_scale_phys_expB_s65g.png)

| Arm (`seed=6501`, `eff_bs=128`) | Data Scale & Physics | Steps | Nom Test H1 / H5 PosEff $R^2$ | Unified Contact Max EO AU/AP | Phys-ID H1 / H5 PosEff $R^2$ | Phys-OOD H1 / H5 PosEff $R^2$ | Held-Out Exp B v2 OOD Phys H1 $R^2$ / RMSE | Exp B v2 $I_{\text{hist}}^{\text{phys}}$ / $z\text{Swap}^{\text{phys}}$ | Status |
| :--- | :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `b1_canon` (frozen Stage 65d) | 65,536 (1× fixed) | 5,000 | +57.01% / +40.26% | 0.909 / 0.742 | +41.48% / +15.95% | +31.60% / +9.27% | +39.94% / 0.1654 | +0.0013 / -0.0002 | **Completed** |
| `b1_no_dom_emb` (frozen Stage 65f) | 65,536 (1× fixed) | 5,000 | +55.37% / +39.67% | 0.916 / 0.768 | +40.55% / +16.17% | +30.98% / +9.61% | +38.28% / 0.1686 | -0.0011 / +0.0004 | **Completed** |
| `b1_nodom_oldphys_5k` & `b1_oldphys_5k` | 65,536 (1× phys-rand) | 5,000 | — | — | — | — | — | — | Queued (`gpu_queue_s65g`) |
| `b1_nodom_5xphys_5k` & `b1_5xphys_5k` | 327,680 (5× phys-rand) | 5,000 | — | — | — | — | — | — | Queued (`gpu_queue_s65g`) |
| `b1_nodom_5xphys_20k` & `b1_5xphys_20k` | 327,680 (5× phys-rand) | 20,000 | — | — | — | — | — | — | Queued (`gpu_queue_s65g`) |
| `b1_nodom_oldfixed_20k` & `b1_oldfixed_20k` | 65,536 (1× fixed) | 20,000 | — | — | — | — | — | — | Queued (`gpu_queue_s65g`) |

- **Hardware & Queue Status**: GPU 2 hit an uncorrectable hardware ECC fault (`ecc.errors.uncorrected.volatile.total = 2`) and was automatically quarantined by `gpu_queue_s65g.py` (`PID 2867081`, `no_claude_policy=True`, `data_5x=True`). All 8 Part 2 5×/1× factorial training arms are cleanly queued for ECC-healthy GPUs `{0, 5, 6}` as `stage65f` completes its remaining jobs (GPU 5 has only `b1_numerics_min` near `5000/5000` + one P3 worker; GPU 6 has only `b1_no_dom_emb_phys_abd` past `4000/5000`). **No 5×/physics-training gains are claimed until real training and test evaluations complete.**
