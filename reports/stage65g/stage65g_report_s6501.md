# Stage 65g Staged Report (Seed `6501`): Terminal Latent Subgoal Distance & 5× Physics-Randomized Scaling

- **Task ID**: `agy_scale_latent_1798017167` (independent Stage 65g addendum to `agy_b1_acmpc_1798012391` / `stage65f`)
- **Updated**: `2026-12-24 06:40 +08` (**Staged Milestone 2**: `6 / 9` full 400-episode Part 1 paired arms complete including mainline `b1_canon:{phys_term, crl_latent_term}`; Part 2 5× dataset 100% collected & audited + BOTH frozen 1× fixed-physics baselines `b1_canon` and `b1_no_dom_emb` evaluated across all 4 isolated suites)
- **Strict Scope & Narrative Discipline**: Single-seed `6501`; strictly aligned to the core paper narrative (*causal graph discovery $\to$ factual trajectory abduction $\to$ causal-graph counterfactual prediction $\to$ improving counterfactual prediction under non-smooth contact dynamics; control strictly validates decision-making gain*); preserves `B1` & `B1-NoDomEmb` mainline (no multi-seed, no unrelated architectures); healthy GPUs `{0, 2, 5, 6}` only (GPUs `4, 8` excluded), yielding strictly to running `stage65f` workers.
- **Verification Policy**: Historical pre-logout Claude Part 1 audits (`Pass 1 FAIL` at `17:32`, `Pass 2 PASS_WITH_CAVEATS` with zero P0 blockers at `17:38`) are preserved read-only as historical records; all ongoing and future verification runs via AGY functional self-verification (`part1_functional_gate.json`, `part1_latent_verify_s65g.json`, `dataset_5x_audit_s65g.json`) with zero Claude dependency.

---

## 1. Part 1 — Terminal Latent-Space Distance vs. Physical Terminal Cost on Subgoal Reachability (`P1`)

### 1.1 Mathematical Formulation & Paired Control Protocol

Under identical frozen world models, identical `P1` subgoal manifests (`data/stage65e/manifest_fork25_50ep_s65e.pt`, $50$ episodes $\times$ $8$ domains $= 400$ paired episodes), identical CEM candidate budgets ($P=300$ candidates, $E=30$ elites, $I=6$ iterations, shrinking horizon $H_k = \min(5, 10 - k)$, identical per-episode RNG streams), identical CPU hardware (`cpu_8dom_parallel_8t_per_dom`, MuJoCo `3.3.7` overlay), and **identical physical goal tolerances** (`GOAL_TOL_PHYS_S59` / `_subgoal_reached`), we compare terminal physical cost against terminal latent-space distance:

$$J_{\text{phys\_term}}(\mathbf{a}_{1:H}) = -d_{\text{phys}}\!\left(\hat{x}_{t+H}, g\right), \qquad J_{\text{latent\_term}}(\mathbf{a}_{1:H}) = -\left\|\,W^{1/2}\!\left(\phi(\hat{x}_{t+H}) - \phi(g)\right)\,\right\|_2$$

- **Frozen JEPA models (`fork_jepa_canon`, `lewm_canon`)** compare `native_latent_term` ($\phi = E_{\text{JEPA}}$, $W = I$, bypassing per-candidate Ridge decoding) against `phys_term` (Ridge-decoded state scored with exact $d_{\text{phys}}$). Attribution note: JEPA gains jointly reflect latent-space metric geometry and elimination of Ridge decoder error.
- **Frozen `b1_canon` (`AblationWhatIfV92Tier`)** masks passive-object absolute XY in its internal node encoders (`x[..., 0:2] * (1.0 - is_obj)`, verified `obj_xy_shift_con_enc_diff == 0.0`), so `b1_canon` compares direct physical `phys_term` against strictly Stage 65 `train`/`val_fit`-fitted full-state latent encoders (zero test-goal access):
  1. `crl_latent_term` (**completed, 400 eps**): contrastive InfoNCE encoder $\phi_{\text{CRL}}$ (`mean OOS-val Spearman = 0.757`, `467,968` params across 8 domains, fit `496s`).
  2. `crl_latent_valw` (**actively running on CPU**): same $\phi_{\text{CRL}}$ with diagonal weights $W = \operatorname{diag}(w)$ calibrated on Stage 65 `val_fit`.
  3. `metric_latent_term` (**actively running on CPU**): smooth-L1 physical-distance-preserving encoder $\phi_{\text{metric}}$ (`mean OOS-val Spearman = 0.788`, fit `592s`).
  4. `phys_s65f` (**queued on CPU**): Stage 65f trajectory-shaping physical cost reference.

### 1.2 Verified 400-Episode Paired Results (`6 / 9` Complete; Source-Clustered Bootstrap across 285 Source Clusters)

![Stage 65g Part 1 Paired Results](fig_part1_latent_vs_phys_p1_s65g.png)

| Frozen Model & Scoring Mode | Ever-Reached (Budget 10 blks) | Strict Final (Block 10) | Best Dist Red. (%) | Final Dist Red. (%) | Official Primary (10-blk P1 window) | Subgoal Native Final | Plan Latency excl. ep0 (ms/blk) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`b1_canon / phys_term`** | **66.75%** | **55.50%** | **+75.1%** | **+59.6%** | 0.0706 | **0.5853** | 64,113.1 |
| `b1_canon / crl_latent_term` | 50.75% | 37.25% | +64.5% | +41.9% | 0.0771 | 0.4284 | 63,944.4 (-0.3%) |
| `lewm_canon / phys_term` | 21.00% | 13.50% | +41.6% | +11.0% | 0.0702 | 0.2128 | 4,516.9 |
| `lewm_canon / native_latent_term` | **25.50%** | **19.50%** | +43.6% | +12.6% | 0.0812 | 0.2751 | **3,520.1** (-22.1%) |
| `fork_jepa_canon / phys_term` | 16.00% | 10.00% | +33.1% | -8.9% | 0.0688 | 0.1735 | 3,997.4 |
| `fork_jepa_canon / native_latent_term` | **18.25%** | **13.75%** | +34.8% | +3.9% | 0.0710 | 0.2111 | **3,647.3** (-8.8%) |

#### Source-Clustered Paired Bootstrap Contrasts ($N=400$ paired episodes, $285$ unique `source_ep` clusters, $4,000$ resamples)

| Paired Contrast (`Latent - Phys`) | $\Delta$ Ever-Reached (95% CI, $p$) | $\Delta$ Strict Final (95% CI, $p$) | $\Delta$ Official Primary (10-blk P1 window) | Paired W / L / T (Strict Final) |
| :--- | :---: | :---: | :---: | :---: |
| **`b1_canon`: `crl_latent_term - phys_term`** | **$-16.00\text{ pp}$** ($[-22.11, -10.24]$, **$p<0.0005$**) | **$-18.25\text{ pp}$** ($[-24.29, -12.57]$, **$p<0.0005$**) | $+0.66\text{ pp}$ ($[-1.04, +2.60]$, $p=0.447$) | $37 / 110 / 253$ |
| `lewm_canon`: `native_latent_term - phys_term` | **$+4.50\text{ pp}$** ($[+0.26, +8.46]$, **$p=0.0430$**) | **$+6.00\text{ pp}$** ($[+2.51, +9.29]$, **$p<0.0005$**) | $+1.10\text{ pp}$ ($[-0.69, +2.97]$, $p=0.249$) | $44 / 20 / 336$ |
| `fork_jepa_canon`: `native_latent_term - phys_term` | $+2.25\text{ pp}$ ($[-1.74, +6.22]$, $p=0.306$) | **$+3.75\text{ pp}$** ($[+0.78, +6.64]$, **$p=0.0155$**) | $+0.21\text{ pp}$ ($[-1.75, +2.13]$, $p=0.800$) | $27 / 12 / 361$ |

#### Per-Domain Breakdown on Mainline `b1_canon` (`phys_term` vs. `crl_latent_term`, 50 eps/domain)

| Domain | `phys_term` Early / Strict | `crl_latent_term` Early / Strict | $\Delta$ Early ($p$) | $\Delta$ Strict ($p$) |
| :--- | :---: | :---: | :---: | :---: |
| `fetch_push` | 78.0% / 74.0% | 34.0% / 18.0% | $-44.0\text{ pp}$ ($<0.0005$) | $-56.0\text{ pp}$ ($<0.0005$) |
| `fetch_slide` | 66.0% / 50.0% | 70.0% / 52.0% | $+4.0\text{ pp}$ ($0.649$) | $+2.0\text{ pp}$ ($0.875$) |
| `ogbench_single` | 98.0% / 90.0% | 54.0% / 46.0% | $-44.0\text{ pp}$ ($<0.0005$) | $-44.0\text{ pp}$ ($<0.0005$) |
| `ogbench_double` | 82.0% / 72.0% | 80.0% / 74.0% | $-2.0\text{ pp}$ ($0.803$) | $+2.0\text{ pp}$ ($0.841$) |
| `pusht` | 48.0% / 46.0% | 56.0% / 46.0% | $+8.0\text{ pp}$ ($0.238$) | $0.0\text{ pp}$ ($1.000$) |
| `cw_pushing` | 74.0% / 58.0% | 42.0% / 24.0% | $-32.0\text{ pp}$ ($<0.0005$) | $-34.0\text{ pp}$ ($<0.0005$) |
| `cw_picking` | 50.0% / 32.0% | 38.0% / 24.0% | $-12.0\text{ pp}$ ($0.130$) | $-8.0\text{ pp}$ ($0.305$) |
| `cw_stacking2` | 38.0% / 22.0% | 32.0% / 14.0% | $-6.0\text{ pp}$ ($0.484$) | $-8.0\text{ pp}$ ($0.180$) |

#### Key Verified Scientific Finding (Double Dissociation Across World-Model Families)
1. **Latent-space JEPA models benefit from native terminal latent distance, but remain far behind physical causal-graph `b1_canon`**: Scoring directly in native JEPA latent space improves strict terminal reachability (`lewm_canon`: $+6.00\text{ pp}$, $p<0.0005$; `fork_jepa_canon`: $+3.75\text{ pp}$, $p=0.0155$) and cuts planning latency by $8.8\%\text{--}22.1\%$ by avoiding noisy Ridge decoding — with strong gains on OGBench ($+16$ to $+24\text{ pp}$) and PushT ($+10\text{ pp}$ Strict) but drops on `cw_picking` ($-14\text{ pp}$ Early, $p=0.036$). Yet even at their best, JEPA native latent arms reach only $13.75\%\text{--}19.50\%$ Strict Final.
2. **On accurate physics-space causal-graph `b1_canon`, isotropic contrastive latent distance severely degrades precision**: Direct physical terminal cost on `b1_canon` already reaches **$66.75\%$ Ever-Reached / $55.50\%$ Strict Final** ($2.85\times\text{--}4.04\times$ higher than JEPA native latent). Projecting `b1_canon`'s accurate physical predictions through an isotropic InfoNCE latent encoder (`crl_latent_term`) causes a highly significant **$-16.00\text{ pp}$ Ever-Reached / $-18.25\text{ pp}$ Strict Final drop** ($p<0.0005$), concentrated on precision single-object positioning (`fetch_push` $-56\text{ pp}$, `ogbench_single` $-44\text{ pp}$, `cw_pushing` $-34\text{ pp}$) while statistically tying on `fetch_slide`, `ogbench_double`, and `pusht`.
3. **Active Follow-up**: `b1_canon / crl_latent_valw` (val-calibrated diagonal metric $W$) and `b1_canon / metric_latent_term` (physical-metric-preserving encoder) are currently running on CPU (`PIDs 2024772 / 2024773`) to test whether explicit metric calibration recovers or improves upon `phys_term`.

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

- **Verified Baseline Finding**: Both 1× fixed-physics baselines (`b1_canon` and `b1_no_dom_emb`) suffer severe counterfactual accuracy drops under passive-object physics changes (`-15` to `-25 pp` at H1, `-24` to `-31 pp` at H5) and exhibit **zero spontaneous latent physical abduction** on frozen held-out Experiment B v2 ($I_{\text{hist}}^{\text{phys}} \in [-0.0011, +0.0013]$, $z\text{Swap}^{\text{phys}} \in [-0.0002, +0.0004]$). Removing `dom_emb` alone without physical randomization during training does not induce hidden-physics inference.
- **No 5×/physics-training gains claimed yet**: All 8 factorial arms are queued in `gpu_queue_s65g.py` (`PID 2077274`, `no_claude_policy=True`, `data_5x=True`) and will train and auto-evaluate progressively as `stage65f` vacates healthy GPUs `{0, 2, 5, 6}`.
