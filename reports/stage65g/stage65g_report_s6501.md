# Stage 65g Staged Report (Seed `6501`): Terminal Latent Subgoal Distance & 5× Physics-Randomized Scaling

- **Task ID**: `agy_scale_latent_1798017167` (independent Stage 65g addendum to `agy_b1_acmpc_1798012391` / `stage65f`)
- **Updated**: `2026-12-25 04:28 +08` (**Staged Milestone 5**: **Part 1 100% COMPLETE (`9 / 9` arms, `3,600` paired episodes)**; **Part 2 5× dataset 100% collected & audited**; **ALL 3 frozen 1× baselines + 1st Physics-Randomized Trained Arm `b1_nodom_oldphys_5k` COMPLETED & 4-SUITE EVALUATED**; ECC-safe GPU queue restarted as `PID 2654151` with `B1-NoDomEmb`-first ladder (`b1_nodom_5xphys_5k` #1 next!))
- **Strict Scope & Narrative Discipline**: Single-seed `6501`; strictly aligned to the core paper narrative (*causal graph discovery $\to$ factual trajectory abduction $\to$ causal-graph counterfactual prediction $\to$ improving counterfactual prediction under non-smooth contact dynamics; control strictly validates decision-making gain*); preserves `B1` & `B1-NoDomEmb` mainline (no multi-seed, no unrelated architectures); healthy ECC-clean GPUs `{0, 5, 6}` only (GPUs `4, 8` excluded; GPU `2` auto-quarantined due to volatile uncorrected ECC fault `= 2`), strictly yielding to running `stage65f` and `stage65h_combo` workers.
- **Verification Policy**: Historical pre-logout Claude Part 1 audits (`Pass 1 FAIL` at `17:32`, `Pass 2 PASS_WITH_CAVEATS` with zero P0 blockers at `17:38`) are preserved read-only; all ongoing and future verification runs via AGY functional self-verification (`part1_functional_gate.json`, `part1_latent_verify_s65g.json`, `dataset_5x_audit_s65g.json`) with zero Claude dependency.

---

## 1. Part 1 (100% COMPLETE — `9 / 9` Arms, `3,600` Paired Episodes) — Terminal Latent Distance vs. Physical Terminal Cost on Subgoal Reachability (`P1`)

### 1.1 Mathematical Formulation & Paired Control Protocol

Under identical frozen world models, identical `P1` subgoal manifests (`data/stage65e/manifest_fork25_50ep_s65e.pt`, $50$ episodes $\times$ $8$ domains $= 400$ paired episodes), identical CEM candidate budgets ($P=300$ candidates, $E=30$ elites, $I=6$ iterations, shrinking horizon $H_k = \min(5, 10 - k)$, identical per-episode RNG streams), identical CPU worker configuration (`cpu_8dom_parallel_8t_per_dom`, MuJoCo `3.3.7` overlay), and **identical physical goal tolerances** (`GOAL_TOL_PHYS_S59` / `_subgoal_reached`), we compare terminal physical cost against terminal latent-space distance:

$$J_{\text{phys\_term}}(\mathbf{a}_{1:H}) = -d_{\text{phys}}\!\left(\hat{x}_{t+H}, g\right), \qquad J_{\text{latent\_term}}(\mathbf{a}_{1:H}) = -\left\|\,W^{1/2}\!\left(\phi(\hat{x}_{t+H}) - \phi(g)\right)\,\right\|_2$$

- **Frozen JEPA models (`fork_jepa_canon`, `lewm_canon`)**: compare `native_latent_term` ($\phi = E_{\text{JEPA}}$, $W = I$, bypassing per-candidate Ridge state decoding) against `phys_term` (Ridge-decoded state scored with exact $d_{\text{phys}}$). Attribution note: JEPA gains jointly reflect latent-space metric geometry and removal of Ridge decoding error.
- **Frozen `b1_canon` (`AblationWhatIfV92Tier`)**: masks passive-object absolute XY in its internal node encoders (`x[..., 0:2] * (1.0 - is_obj)`, verified `obj_xy_shift_con_enc_diff == 0.0`), so `b1_canon` compares direct physical `phys_term` (plus Stage 65f trajectory-shaping `phys_s65f` as secondary physical reference) against all three strictly Stage 65 `train`/`val_fit`-fitted full-state latent encoders (zero test-goal access): `metric_latent_term` (`OOS-val Spearman = 0.788`), `crl_latent_term` (`Spearman = 0.757`), and `crl_latent_valw` (`val_fit` ridge-calibrated diagonal $W$).

### 1.2 Final 9-Arm Verified Results (`3,600` Paired Episodes; Source-Clustered Bootstrap across 285 Source Clusters)

![Stage 65g Part 1 Paired Results](fig_part1_latent_vs_phys_p1_s65g.png)

| Frozen Model & Scoring Mode | Ever-Reached (Budget 10 blks) | Strict Final (Block 10) | Best Dist Red. (%) | Final Dist Red. (%) | Official Primary (10-blk P1 window) | Subgoal Native Final | Plan Latency excl. ep0 (ms/blk)* |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`b1_canon / phys_term`** | **66.75%** | **55.50%** | **+75.1%** | **+59.6%** | 0.0706 | **0.5853** | 64,113.1 |
| `b1_canon / phys_s65f` *(Stage 65f ref)* | **67.00%** | 51.00% | +75.3% | +58.3% | 0.0746 | 0.5817 | 31,472.6 |
| `b1_canon / metric_latent_term` | 51.00% | 39.75% | +63.9% | +44.5% | 0.0722 | 0.4744 | 29,577.2 |
| `b1_canon / crl_latent_term` | 50.75% | 37.25% | +64.5% | +41.9% | 0.0771 | 0.4284 | 63,944.4 |
| `b1_canon / crl_latent_valw` | 46.25% | 32.25% | +62.8% | +43.9% | 0.0708 | 0.4159 | 32,272.7 |
| `lewm_canon / phys_term` | 21.00% | 13.50% | +41.6% | +11.0% | 0.0702 | 0.2128 | 4,516.9 |
| `lewm_canon / native_latent_term` | **25.50%** | **19.50%** | +43.6% | +12.6% | 0.0812 | 0.2751 | **3,520.1** (-22.1%) |
| `fork_jepa_canon / phys_term` | 16.00% | 10.00% | +33.1% | -8.9% | 0.0688 | 0.1735 | 3,997.4 |
| `fork_jepa_canon / native_latent_term` | **18.25%** | **13.75%** | +34.8% | +3.9% | 0.0710 | 0.2111 | **3,647.3** (-8.8%) |

*\*Timing disclosure: All arms ran on `cpu_8dom_parallel_8t_per_dom`. `b1_canon / phys_term` and `crl_latent_term` ran simultaneously under high shared host load (~550/512: `64,113` vs `63,944 ms/blk`, $-0.3\%$); `metric_latent_term`, `crl_latent_valw`, and `phys_s65f` ran under lighter host load (~120/512: `29,577` / `32,273` / `31,473 ms/blk`). JEPA pairs ran consecutively under matched load, demonstrating genuine $8.8\%\text{--}22.1\%$ speedup from bypassing per-candidate Ridge decoding.*

#### Source-Clustered Paired Bootstrap Contrasts ($N=400$ paired episodes, $285$ unique `source_ep` clusters, $4,000$ resamples)

| Paired Contrast (`Arm A - phys_term`) | $\Delta$ Ever-Reached (95% CI, $p$) | $\Delta$ Strict Final (95% CI, $p$) | $\Delta$ Official Primary (10-blk P1 window) | Paired W / L / T (Strict Final) |
| :--- | :---: | :---: | :---: | :---: |
| **`b1_canon`: `metric_latent_term - phys_term`** | **$-15.75\text{ pp}$** ($[-20.73, -10.97]$, **$p<0.0005$**) | **$-15.75\text{ pp}$** ($[-20.73, -10.93]$, **$p<0.0005$**) | $+0.16\text{ pp}$ ($[-1.56, +2.06]$, $p=0.851$) | $36 / 99 / 265$ |
| **`b1_canon`: `crl_latent_term - phys_term`** | **$-16.00\text{ pp}$** ($[-22.11, -10.24]$, **$p<0.0005$**) | **$-18.25\text{ pp}$** ($[-24.29, -12.57]$, **$p<0.0005$**) | $+0.66\text{ pp}$ ($[-1.04, +2.60]$, $p=0.447$) | $37 / 110 / 253$ |
| **`b1_canon`: `crl_latent_valw - phys_term`** | **$-20.50\text{ pp}$** ($[-26.70, -14.54]$, **$p<0.0005$**) | **$-23.25\text{ pp}$** ($[-29.31, -17.45]$, **$p<0.0005$**) | $+0.02\text{ pp}$ ($[-1.50, +1.62]$, $p=0.965$) | $29 / 122 / 249$ |
| `b1_canon`: `phys_s65f - phys_term` *(ref)* | $+0.25\text{ pp}$ ($[-3.98, +4.52]$, $p=0.987$) | $-4.50\text{ pp}$ ($[-8.97, +0.27]$, $p=0.071$) | $+0.41\text{ pp}$ ($[-0.59, +1.44]$, $p=0.433$) | $40 / 58 / 302$ |
| **`lewm_canon`: `native_latent_term - phys_term`** | **$+4.50\text{ pp}$** ($[+0.26, +8.46]$, **$p=0.0430$**) | **$+6.00\text{ pp}$** ($[+2.51, +9.29]$, **$p<0.0005$**) | $+1.10\text{ pp}$ ($[-0.69, +2.97]$, $p=0.249$) | $44 / 20 / 336$ |
| **`fork_jepa_canon`: `native_latent_term - phys_term`** | $+2.25\text{ pp}$ ($[-1.74, +6.22]$, $p=0.306$) | **$+3.75\text{ pp}$** ($[+0.78, +6.64]$, **$p=0.0155$**) | $+0.21\text{ pp}$ ($[-1.75, +2.13]$, $p=0.800$) | $27 / 12 / 361$ |

#### Final Part 1 Conclusions
1. **Clear Double Dissociation Across World-Model Families**:
   - **Latent-space JEPA models (`lewm_canon`, `fork_jepa_canon`)** gain significantly on strict terminal subgoal reachability when scored in native latent space (`lewm_canon`: $+6.00\text{ pp}$, $p<0.0005$; `fork_jepa_canon`: $+3.75\text{ pp}$, $p=0.0155$) and run $8.8\%\text{--}22.1\%$ faster by eliminating post-hoc Ridge decoding error — with strong gains on OGBench ($+16\text{--}24\text{ pp}$) and PushT ($+10\text{ pp}$ Strict), though degrading on `cw_picking` ($-14\text{ pp}$ Early, $p=0.036$).
   - **Physics-space causal-graph `b1_canon`** already achieves **$66.75\%$ Ever-Reached / $55.50\%$ Strict Final** with direct physical terminal cost (`phys_term`, matching Stage 65f `phys_s65f` on Ever-Reached $67.00\%$ and edging it by $+4.50\text{ pp}$ on Strict Final, $p=0.071$) — **$2.85\times\text{--}4.04\times$ higher than JEPA native latent**. Every learned latent encoder on `b1_canon` significantly degrades performance ($p<0.0005$): `metric_latent_term` ($-15.75\text{ pp}$), `crl_latent_term` ($-16.00 / -18.25\text{ pp}$), and `crl_latent_valw` ($-20.50 / -23.25\text{ pp}$). When the world model directly predicts accurate physical contact dynamics, exact physical terminal scoring is strictly superior to learned latent-distance surrogates.
2. **Official 10-block P1-window task score** shows no statistically significant change across any contrast ($|\Delta| \le 1.10\text{ pp}$, all $p \ge 0.25$).

---

## 2. Part 2 — Verified 5× Physics-Randomized Data Expansion & Controlled Counterfactual / Exp-B Evaluation

### 2.1 Explicit Budget Accounting (Audited Old Stage 65 vs. Corrected 5× Total Scale)

Per the user correction (*"告诉数据不是1M个训练根，在旧集基础上扩大5倍即可"*), Stage 65g expanded total training data to **exact $5.00\times$ of old Stage 65 = $327,680$ independent training roots** ($40,960$ roots/domain $\times$ $8$ domains, `data/stage65g/train_5x/`, $5$ shards $\times$ $8,192$ roots/shard). All 40 shards and 32 isolated eval splits are **100% collected and audited** (`results/stage65g/dataset_5x_manifest_s65g.json`, `results/stage65g/dataset_5x_audit_s65g.json`: `all_checks_pass = true`). Passive-object physical parameters (mass + proportional inertia + friction) are shared identically across sibling factual/counterfactual forks ($k=0,1,2$) and **never fed to any model** (`assert 'phys_params' not in batch`).

| Dataset Split | Training Roots | Source Episodes | Factual Raw Future Steps | Unique Factual (Hist+Fut) Trans | Unique Fork ($k=1,2$) Trans | Total Unique Native Trans | Fork-Expanded Rollout Steps | Total Env Native Steps | Disk Size |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Old Stage 65 Train ($1\times$ fixed phys)** | 65,536 (8,192/dom) | 11,200 | 1,637,535 | 1,571,900 | 3,273,255 | **4,845,155 (4.85M)** | 4,910,790 (4.91M) | — | 3.15 GB |
| **Stage 65g Matched (`old_phys_65k`, $1\times$)** | 65,536 (8,192/dom) | ~10,855 | ~1.63M | ~1.57M | ~3.27M | ~4.84M | ~4.90M | `shard0` subset | 0.82 GB |
| **Stage 65g Expanded (`phys_5x`, exact $5\times$)** | **327,680 (40,960/dom)** | **54,277** | **8,154,815** | **7,855,395** | **16,361,635** | **24,217,030 (24.22M)** | **24,516,450 (24.52M)** | **41,799,891** (`31.67M` fresh + `10.13M` Fetch) | **4.12 GB** |

### 2.2 Factorial Results: All 3 Frozen 1× Fixed Baselines + 1st Completed Physics-Randomized Arm (`b1_nodom_oldphys_5k`)

![Stage 65g Part 2 Results](fig_part2_scale_phys_expB_s65g.png)

| Arm (`seed=6501`, `eff_bs=128`) | Data Scale & Physics | Steps (Best) | Nom Test H1 / H5 PosEff $R^2$ | Unified Contact Max EO AU/AP (All-Legal AP) | Phys-ID H1 / H5 PosEff $R^2$ | Phys-OOD H1 / H5 PosEff $R^2$ | Exp B v2 ID H1 / H5 $R^2$ | Exp B v2 OOD Phys H1 / H5 $R^2$ (RMSE) | Exp B v2 H1 / H5 $I_{\text{hist}}^{\text{phys}}$ & $z\text{Swap}^{\text{phys}}$ | Status |
| :--- | :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `b1_canon` (frozen S65d) | 65,536 (1× fixed) | 5k | +57.01% / +40.26% | 0.909 / 0.742 (0.636) | +41.48% / +15.95% | +31.60% / +9.27% | +40.60% / +18.53% | +39.94% / +21.63% (0.1654 / 0.6192) | H1: +0.0013 / -0.0002<br>H5: -0.0068 / 0.0000 | **Completed** |
| `b1_no_dom_emb` (frozen S65f) | 65,536 (1× fixed) | 5k | +55.37% / +39.67% | 0.919 / 0.742 (0.686) | +40.55% / +16.17% | +30.98% / +9.61% | +41.67% / +18.82% | +38.28% / +19.68% (0.1686 / 0.6252) | H1: -0.0011 / +0.0004<br>H5: -0.0079 / -0.0010 | **Completed** |
| `b1_no_dom_emb_phys_abd` (S65f) | 65,536 (1× fixed) | 5k | **+58.22% / +42.42%** | **0.925** / 0.744 (0.650) | +43.94% / +18.07% | +35.71% / +9.36% | +47.44% / +19.11% | +39.19% / **+21.86%** (0.1656 / 0.6226) | H1: -0.0012 / -0.0004<br>H5: **+0.0087** / -0.0015 | **Completed** |
| **`b1_nodom_oldphys_5k`** | **65,536 (1× phys-rand)** | **5k (@4k)** | +51.01% / +26.54%* | 0.914 / **0.754 (0.711)** | **+49.47% / +29.03%** | **+44.20% / +23.07%** | **+48.66% / +23.26%** | +35.28% / +20.66% (0.1677 / 0.6213) | H1: -0.0012 / +0.0004<br>H5: **+0.0081 / +0.0019** | **Completed (45,995s)** |
| `b1_nodom_5xphys_5k` | 327,680 (5× phys-rand) | 5k | — | — | — | — | — | — | — | **Next #1 (`gpu_queue_s65g`)** |
| `b1_nodom_5xphys_20k` | 327,680 (5× phys-rand) | 20k | — | — | — | — | — | — | — | Queued #2 |
| `b1_nodom_oldfixed_20k` | 65,536 (1× fixed) | 20k | — | — | — | — | — | — | — | Queued #3 |
| `b1_{oldphys_5k, 5xphys_5k, 5xphys_20k, oldfixed_20k}` | Paired `dom_emb=True` | 5k / 20k | — | — | — | — | — | — | — | Queued #4–#7 |

*\*Nominal Test breakdown note: `b1_nodom_oldphys_5k` beats matched `b1_no_dom_emb` on 5/8 nominal domains at H1 (`fetch_push` $+81.6\%$ vs $+78.7\%$, `fetch_slide` $+74.4\%$ vs $+73.4\%$, `pusht` $+62.3\%$ vs $+62.0\%$, `cw_pushing` $+21.9\%$ vs $+5.5\%$ [$+16.4\text{ pp}$], `cw_stacking2` $+29.7\%$ vs $+24.4\%$ [$+5.3\text{ pp}$]). The lower 8-domain Nominal average is concentrated on `ogbench_single/double` ($+56.2\%/+60.9\%$ vs $+87.9\%/+87.8\%$), reflecting an offline-demo vs online contact-play trajectory distribution gap (old Stage 65 OGBench uses offline demos, which cannot be re-simulated with randomized mass/friction).*

### 2.3 Key Verified Findings at Matched 1× Scale (`b1_nodom_oldphys_5k` vs. `b1_no_dom_emb`)
1. **Large Unseen Physics Generalization Gains Even at Matched 1× / 5k Budget**:
   - **`test_phys_id` (8 domains)**: H1 $+40.55\% \to \mathbf{+49.47\%}$ (**$+8.92\text{ pp}$**), H5 $+16.17\% \to \mathbf{+29.03\%}$ (**$+12.86\text{ pp}$**), outperforming all three 1× fixed-physics baselines.
   - **`test_phys_ood` (unseen exterior mass & friction shells, 8 domains)**: H1 $+30.98\% \to \mathbf{+44.20\%}$ (**$+13.22\text{ pp}$**), H5 $+9.61\% \to \mathbf{+23.07\%}$ (**$+13.46\text{ pp}$, $2.40\times$**), outperforming all three fixed-physics baselines on every single domain at H5!
   - **Unified New Contact Detection (Nominal Test)**: achieves the highest `Max EE->OBJ AP = 0.754` ($+1.2\text{ pp}$) and highest `Max All-Legal AP = 0.711` ($+2.5\text{ pp}$ vs `b1_no_dom_emb`, $+7.5\text{ pp}$ vs `b1_canon`).
2. **Honest Frozen Held-Out Experiment B v2 Breakdown (1× / 5k)**:
   - **4-Domain ID** (`fetch_push`, `fetch_slide`, `cw_pushing`, `pusht`): achieves the **highest ID counterfactual $R^2$ of all 4 models** at both H1 (**$+48.66\%$**, RMSE $0.1882$, $+7.0\text{ pp}$ vs `b1_no_dom_emb`) and H5 (**$+23.26\%$**, RMSE $0.6056$, $+4.4\text{ pp}$).
   - **3-Domain Frozen OOD Physics (`×0.5 / ×1.5` friction, `×0.7 / ×1.3` mass)**:
     - **`cw_pushing`**: highest of all 4 models at both H1 ($+18.45\%$, RMSE $0.3292$, $z\text{Swap}_{\text{disp}} = +0.0023$, $z\text{Swap}_{\text{eff}} = +0.0017$) and H5 ($+2.66\%$, RMSE $1.0780$, $z\text{Swap}_{\text{disp}} = +0.0056$, $z\text{Swap}_{\text{eff}} = +0.0034$).
     - **H5 3-Domain Mean**: improves over matched `b1_no_dom_emb` ($+20.66\%$ vs $+19.68\%$, RMSE $0.6213$ vs $0.6252$), with $I_{\text{hist}}^{\text{phys}} = \mathbf{+0.0081}$ (vs $-0.0079$) and the **first positive H5 $z\text{Swap}^{\text{phys}} = +0.0019$** across all 4 models.
     - **H1 3-Domain Mean**: slightly improves RMSE ($0.1677$ vs $0.1686$) but dips in macro $R^2$ ($+35.28\%$ vs $+38.28\%$), driven specifically by `fetch_slide` `frozen_friction_low` ($-14.0\%$ vs $+3.9\%$), where spreading only $8,192$ roots/domain across a wide randomized physics space under-samples extreme low-friction sliding at 5k steps.
3. **Why the Next Two Arms (`b1_nodom_5xphys_5k` & `b1_nodom_5xphys_20k`) Are Decisive**: The reordered ECC-safe queue (`PID 2654151`) will next run **`b1_nodom_5xphys_5k`** ($327,680$ roots, exact $5\times$ data, isolating pure data scale) and **`b1_nodom_5xphys_20k`** ($5\times$ data + $4\times$ steps), directly testing whether $5\times$ physics-randomized coverage + $20\text{k}$ budget closes the `fetch_slide` H1 gap and amplifies Experiment B v2 hidden-physics abduction ($I_{\text{hist}}^{\text{phys}}$ and $z\text{Swap}^{\text{phys}}$). **No gains for the uncompleted 5× or 20k arms are claimed until their evaluations finish.**
