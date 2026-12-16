# Stage 65 technical verification audit

## Overall verdict — `FAIL`

The **clean loss-ablation implementation passes** the static and recorded parity checks. The physical diagnostic aggregates are internally consistent. However, strict code–JSON–paper consistency fails because of incorrect numerical claims, mislabeled statistical denominators, and incomplete equations.

**Audit conditions:** Read-only throughout. No training, experiments, file modifications, or table regeneration. The sandbox prevented Python execution, and escalation failed. I completed the numerical checks using `rg`, `sed`, and in-memory JavaScript instead. All 25 audited files remained unchanged.

## 1. Clean loss-ablation parity — PASS

### Recorded parity

All four arms in `loss_ablation_eval_s65.json:2–87` share the following properties.

| Check | Verified result |
|---|---|
| Seed | `6501` |
| Parameters | `2,634,495` |
| Shared initialization | `167/167`, zero mismatches |
| Initialization difference | Exact `0.0` comparison enforced |
| Training steps | `5000` recorded for every arm |
| Batch hashes | Identical |
| Multi-start hashes | Identical |
| Validation selection | All four scores reproduced exactly |

**`batch_sha256`**
```text
29104094e928ec55fcfcee93e33b8785f1fec093be986c16f5c7803fdb94199b
```

**`tf_sha256`**
```text
cab34e4b9e3482d9ccba1abdd9278982cd7b48260d4140df44ed88e9f6505ea2
```

| Variant | Inv | MS | Selected checkpoint | Validation score | H1/H5 passive PosEff |
|---|---|---|---|---:|---:|
| Full | ✓ | ✓ | 3200 EMA | 0.509758514 | 53.73% / 36.89% |
| w/o \(L_{\rm inv}\) | ✗ | ✓ | 3200 EMA | 0.503023818 | 53.92% / 37.17% |
| w/o \(L_{\rm ms}\) | ✓ | ✗ | 4800 raw | 0.403037781 | 47.90% / 27.68% |
| w/o both | ✗ | ✗ | 3600 EMA | 0.445612510 | 49.29% / 32.13% |

### Implementation verification

- `whatif_v92_s65.py:1070–1281` correctly disables only the corresponding auxiliary loss contributions. The nine primary coefficients remain `(3.5, 2.0, 3.5, 3.5, 5.0, 5.0, 7.5, 1.5, 4.0)`.
- The multi-start coefficients are `(3.0, 3.5, 2.5, 2.0)`. The inverse coefficient is `0.05`.
- `ablation_loss_s65.py:62–134,165–250,260–301,465–550` retains the inverse head, uses common split loaders, samples and hashes TF indices even when disabled, and applies the same evaluation and selection procedure.
- Disabled inverse supervision gives no autograd contribution to `inv_act_head`. The verification routine explicitly checks zero gradient.
- `whatif_v92_s65.py:64–66,854–862,913–915,1023–1035` confirms that **w/o switch msg** removes only the learned transient residual
  \[
  \alpha_{\rm sw}|\Delta e^{\rm con}|m_{\rm sw}.
  \]
  Contact gates and `base_msg` remain. Previous gates update once per substep and persist across blocks. No executable cross-action `delta_msg` exists.

Independent parameter counting reproduces Full `2,634,495 / 167`, w/o switch `2,594,606 / 162`, and w/o graph `1,335,174 / 98` parameters/state-dict tensors.

**Qualification:** The hashes establish matching sampled indices and TF choices. They do not establish identical dropout realizations. Disabling multi-start changes CUDA graph capture and dropout consumption. The supplied JSON also does not contain the standalone gradient-verification report or a count of skipped nonfinite optimizer updates.

## 2. Physical-law diagnostics — Computational checks PASS

All **28 physical summary statistics** reproduce from per-domain JSON values, with maximum absolute aggregation difference \(7.11\times10^{-15}\). All 32 per-domain H1/H5 contact AUROC/AP values agree exactly with the main evaluation JSON.

| Diagnostic | Verified value |
|---|---:|
| H1 contact AUROC / AP | 0.936455 / 0.758781 |
| H5 contact AUROC / AP | 0.913735 / 0.574892 |
| New contact AUROC / AP | 0.931336 / 0.401721 |
| Lost contact AUROC / AP | 0.748959 / 0.754817 |
| New-contact positives / eligible | 1,422 / 48,236 |
| Lost-contact positives / eligible | 2,798 / 7,040 |
| H1 / H5 rewiring, domain macro | 90.0333% / 76.3128% |
| Actuation orientation, domain macro | 93.7697% |
| EE→OBJ / OBJ→EE gates | 0.225756 / 0.023990 |
| Ratio of macro gate means | 9.410602× |
| H1 / H5 median movable cut selectivity | 32.476744× / 46.848209× |
| OGB-Double vertical orientation | 467/488 = 95.6967% |
| OGB-Double lower/upper gate ratio | 3.618681× |
| CW-Stack2 stacked steps | **0** |
| CW-Stack2 OBJ↔OBJ asymmetry | 0.374615 over 147 contacts |
| OGB-Double OBJ↔OBJ asymmetry | 0.579269 over 293 contacts |
| H1 static-cut shift | 0.256727–4.967004 cm, 19.742405 px |
| Switch / steady-0 / steady-1 | 0.105290 / 0.017113 / 0.072683 |
| H1 / H5 sibling \(\rho_{\rm gt}\) | 0.558036 / 0.554929 |

### Metric integrity

`eval_physical_laws_s65.py:39–72,110–161,181–269,273–350` correctly implements directed target/source indexing, valid-step intersections, conditional make/break labels, strict sibling ordering, and directional mask interventions.

The one-way selectivity denominator is reverse-cut RMS over **all movable nodes and XYZ coordinates**, with a \(10^{-8}\) floor. Static-cut RMS is object-only.

No explicit future-contact-label leakage was found. Ground-truth contacts are excluded from forward batches and used for post-hoc scoring.

The interpretation and denominator discrepancies are listed below.

## 3. Numerical and formula consistency — FAIL

### Numerical cross-check

- **1,076/1,076** checked numerical entries across the seven results tables match JSON within displayed precision.
- **570/570** overlapping world-model and probe summary fields match `summary_stage65.json` exactly.
- **1,684/1,684** independently recomputed validation, test, probe and subject-RMSE aggregates pass numerical tolerance.
- The prose and supplementary checks identified **12 incorrect numerical occurrences**, including repeated discrepancies.

### Negative and anomalous values

| Metric | Exact JSON value in percent | Status |
|---|---:|---|
| PushT H5 EE Eff | −777,737,435.1757% | Correct |
| Raw eight-domain H5 EE Eff | −97,217,129.0362% | Correct |
| Seven-domain H5 EE Eff | +57.555129% | Correct |
| CW-Stack2 H5 M-ID Passive | −40,176.470947% | Correct |
| CW-Stack2 H5 M-ID Full | −117,712.707520% | Correct |
| CW-Stack2 H5 M-ID Passive, w/o inv | −4,137.606049% | Correct |
| PushT H5 M-ID-Δ Full | −3,629,467.1875% | Correct |
| PushT H5 M-ID-Δ Passive | +56.320232% | Correct |
| PushT H5 EE Disp | +99.848885% | **Appendix incorrect** |

The CW-Stack2 minimum evaluation target standard deviation is `0.001475140802`. The PushT minimum fit input standard deviation is `0.00005624343248`. Both reported scientific-notation values round correctly.

The aggregate control headlines also match — P1 `58.203125%`, P2 Retry-3 `64.583333%`, P3 pure `10.15625%`, P3 MPPI `22.265625%`, and SAC+HER `3.125%`.

### Equation verification

| Equations | Finding |
|---|---|
| 1–4 | State dimensions and shared causal abduction agree. The abbreviated context and prior inputs omit implementation inputs. |
| 5–8 | Directed indexing, gate application and switch residual agree. The underlying mask constructor is imported from outside the audited files. |
| 9 | Reaction factors `1.0 / 0.15 / 0` agree. Impulse scaling, saturation and the angular-update exception are omitted. |
| 10–12 | Five-term decomposition, coefficients, legal-edge sparsity, ramp and un-ramped prior \(L_2\) agree. Proprioception normalization is described incorrectly. |
| 13–15 | The 50D context, bootstrapped return and LOO advantage agree. |
| 16 | Boltzmann and clipped PPO terms agree. The entropy multiplier is missing from the displayed equation. |

`block_cf_cappo_s65.py:376–405` implements \(K=16\), LOO denominator `15`, sample standard deviation floor `0.05`, advantage clipping `[-4,4]`, temperature `0.25`, PPO clipping `[0.8,1.2]`, and clip weight `0.35`.

## 4. Exact discrepancy list

### A. Numerical discrepancies

Expected values below are calculated from full-precision JSON before rounding. All delta entries are percentage points.

| File and line | Metric | Expected | Found |
|---|---|---:|---:|
| `appendix/add_results.tex:9` | PushT H5 EE Disp | +99.8% | +97.4% |
| `content/results.tex:75`, `METHOD_V92_ZH.md:216` | w/o MS H1 PosEff | −5.82 | −5.83 |
| `content/results.tex:75` | w/o MS H1 M-ID-Δ | −4.76 | −4.77 |
| `content/results.tex:75`, `METHOD_V92_ZH.md:217` | w/o both H1 PosEff | −4.43 | −4.44 |
| `content/results.tex:76` | w/o inv H1 PosEff | +0.20 | +0.19 |
| `content/results.tex:79` | w/o switch H1 PosEff | −1.92 | −1.93 |
| `content/results.tex:79` | Switch benefit, CW-Push H1 | +3.8 | +3.7 |
| `content/results.tex:79` | Switch benefit, FetchPush H1 | +5.8 | +5.9 |
| `appendix/add_results.tex:21` | w/o inv FetchSlide H1 | −1.0 | −1.1 |
| `appendix/add_results.tex:21` | w/o inv OGB-Double H1 | +1.8 | +1.9 |

### B. Diagnostic definitions and denominators

| File and line | Expected versus found |
|---|---|
| `content/results.tex:53`, `tables/phys_graph.tex:7` | **90.0% and 76.3% are domain-macro accuracies.** Pooled eligible comparisons give H1 `1846/2074 = 89.0068%` and H5 `778/921 = 84.4734%`. The prose incorrectly attributes 90.0% directly to 2,074 pairs. |
| `content/results.tex:55`, `METHOD_V92_ZH.md:165` | OGB vertical support uses a geometric selector \(\lvert\Delta z\rvert>3\) cm and \(d_{xy}<8\) cm, without requiring simulator contact. CW's 147 pairs are simulator contacts without an explicit coplanarity filter. `eval_physical_laws_s65.py:285–313`. |
| `content/results.tex:56`, `tables/phys_graph.tex:15`, `appendix/add_results.tex:44` | The diagnostic measures differences between adjacent **block-averaged** gates. Eq. 8 uses inter-substep gates. The diagnostic is an indirect signature and does not directly measure the implemented switch residual. `eval_physical_laws_s65.py:146–179`, `whatif_v92_s65.py:955–993`. |
| `content/results.tex:56`, `tables/phys_graph.tex:16`, `METHOD_V92_ZH.md:192` | The measured correlation uses flattened passive displacement for siblings `(0,1)` only. The reported `2.26×` is the equal-variance implication at H1. H5 gives `2.246832×`. Neither directly measures controller-return variance reduction. |
| `content/abstract.tex:7`, `content/results.tex:26` | Overall means movable OBJ∪EE, not every graph slot. H5 EE Disp `95.9%` uses eight domains, while EE Eff `57.6%` uses seven. The seven-domain EE Disp value is `95.3%`. |
| `appendix/protocol.tex:54` | Hindsight CF-JEPA M-ID uses branch `1`; the text describes branch `0` universally. `ablation_loss_s65.py:542–550`, `loss_ablation_eval_s65.json:27621`. |
| `appendix/add_results.tex:32–34`, `content/results.tex:31` | The anomaly explanation is overgeneralized. Hindsight CF-JEPA H5 Full M-ID is **+44.30%** on CW-Stack2 and **−59,244.08%** on CW-Pick. Full WhatIf also has **−150.35%** passive H5 M-ID on CW-Push. `loss_ablation_eval_s65.json:24776,27893,27933`. |
| `appendix/add_results.tex:7,13` | The physical-unit table claims GT RMS/RMSE/\(R^2\) across every entity group. `tables/per_domain_wm_phys.tex:3` provides GT RMS only for passive objects and only \(R^2\) for proprioception. |

### C. Equation and implementation discrepancies

| File and line | Expected versus found |
|---|---|
| `appendix/details.tex:44` | `edge_enc` input width is **487**, not **495**. `whatif_v92_s65.py:284–286`. The 487D width reproduces the exact recorded parameter count. |
| `appendix/details.tex:69` | Best step 5000 applies to structural ablations. The loss ablations select `3200/4800/3600`. EMA also uses the capped schedule \(\min(0.994,(u+10)/(u+40))\). |
| `content/method.tex:39,60`, `content/introduction.tex:8`, `METHOD_V92_ZH.md:19,48` | The effect sign alternates between \(a-b\) and \(b-a\). The shared context tuple also omits the observed last action used by rollout. `whatif_v92_s65.py:561,1019,1148–1150`. |
| `content/method.tex:56,158`, `METHOD_V92_ZH.md:68,162` | The prior head additionally receives explicit roles and domain embedding. The inverse head consumes symlog-transformed states and a domain embedding. `whatif_v92_s65.py:581,1041`. |
| `content/method.tex:110,115–120`, `METHOD_V92_ZH.md:120,125–129` | Gate changes can occur during steady simulator-contact labels. Decoded impulses undergo isotropic scaling and equivariant soft clipping. Contact orientation updates apply only to OBJ. `whatif_v92_s65.py:858–862,880–903`. |
| `content/method.tex:124–130`, `METHOD_V92_ZH.md:132` | Exact isolation requires coincident carried velocity and relevant incoming state, with deterministic evaluation. The Chinese proposition omits the coincident-state prerequisite entirely. `whatif_v92_s65.py:629–645,906–918`. |
| `content/method.tex:142–148`, `METHOD_V92_ZH.md:144–151` | Pose/effect scales use clamped RMS. Proprioception uses a shared per-domain `pro_std`, including for pairwise effects, instead of per-horizon pairwise-effect scales. `whatif_v92_s65.py:414–436,1135,1165`. |
| `content/method.tex:212`, `METHOD_V92_ZH.md:200` | Eq. 16 requires \(-0.015\alpha_{\rm ent}\mathcal H\), effective coefficient **0.0006**. The displayed formula uses \(-\alpha_{\rm ent}\mathcal H\). `appendix/details.tex:74` correctly describes the multiplier. |
| `block_cf_cappo_s65.py:5,9–11` | Stale documentation describes seven splits and `8.3M/8.2M` seed banks. The executable online base is `9.4M`, and the paper specifies `9.2M` testing. SAC MPPI summary fields duplicate pure-policy values rather than being JSON null. `summary_stage65.json:914–927`. |

### D. Generator integrity

`scripts/generate_v92_tables_and_figs.py:176,180,234,549–561` hard-codes rewiring counts, stacked-step count, no-graph contact metrics, and several audit assertions.

The current hard-coded numerical results agree where independently checkable. However, the generator accepts checkpoint completion as sufficient to print exact parity and zero-gradient claims without validating those individual assertions. Its documentation at lines 3–6 therefore overstates automatic provenance.

## 5. Verification boundaries

The specified files do not independently establish the full trainer's historical split identity, standalone gradient-test output, imported mask and AUROC/AP helper internals, early loss spikes, structural intervention measurements, or per-domain controller returns. Those claims remain **unverified**, rather than confirmed discrepancies.

**Final assessment:** The locked loss switches and saved headline performance are supported. The strict audit fails on manuscript numerical accuracy, physical-diagnostic interpretation, and exact formula correspondence. No files were changed.