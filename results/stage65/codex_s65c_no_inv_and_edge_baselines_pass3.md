# Stage 65c verification audit — Pass 3

## **VERDICT — FAIL**

The numerical remediation is substantially successful. The corrected baseline results, checkpoint selections, AP rankings, four-term main-model results, and 22-page manuscript are supported by the underlying artifacts.

**Four remaining discrepancies prevent unconditional acceptance.**

1. SPARTAN's published architecture specification is still overstated.
2. The changelog incorrectly generalizes validation-only checkpoint selection to all runs.
3. The benchmark table incorrectly classifies CausalWorld observation dimensions as non-goal widths.
4. Figure 3e silently excludes 35 observations from its histogram.

Additional precision and documentation issues remain.

**Read-only status:** No repository file, paper file, checkpoint, JSON, figure, or compiled artifact was modified, created, regenerated, or deleted.

---

## 1. Audit references

Both preceding audits were read before conducting the independent verification.

| Alias | File |
|---|---|
| `G` | `whatif/stage65/graph_edge_baselines_s65.py` |
| `W` | `whatif/stage65/whatif_v92_s65.py` |
| `O` | `whatif/stage65/cjepa_official_predictor.py` |
| `R` | `results/stage65/` |
| `J` | `R/graph_edge_baselines_s65.json` |
| `A` | `R/graph_edge_baselines_s65_v1_adapted_archive.json` |
| `S` | `reports/stages/65c-no-inv-switch-mechanisms-and-edge-baselines.md` |
| `P` | `/NFS/T5/kailais/others/WM/whatif-paper-claude-revision47_20261204/paper_icml` |
| `C` | `P/CHANGELOG_V92_REV4.md` |
| `E` | `whatif/stage59/official_envs_s59.py` |
| `F` | `/home/kailais/whatif_review_20261124/agy_noinv_graph_baselines_fix_20261217_events.jsonl` |
| `B` | `/home/kailais/whatif_review_20261124/agy_noinv_graph_baselines_20261217_events.jsonl` |

Paper-relative paths below use `P` as their root.

---

## 2. Item-by-item verification

| # | Status | Independent verification and evidence |
|---|---|---|
| **1. NCII disclosure** | **PASS** | Confirmed batch-level 20%/80% importance weighting using the 90th percentile of passive NLL on movable nodes. BCE has no positive-class multiplier and retains per-node weighting. Forward prediction uses masked max pooling, interaction classification is pairwise, and EE tokens retain action features while OBJ/STATIC action features are zero. No remaining literal sampling or entirely unweighted BCE claim found in active disclosures. `G:1187–1228,1313–1351,1379–1385`, `J:18–34,80,87`, `S:21,54`, `content/results.tex:73`, `appendix/protocol.tex:52`, `C:10`. |
| **2. SPARTAN disclosure** | **FAIL** | Hard gates, four-head averaging, learned bias, reference aggregation, unpublished 5% allowance, density trajectory and Soft-Path terminology are correct. The remaining error concerns attribution of implementation choices to published Table 3. `G:34–52,155–158,1436–1484,1530–1547,1584–1609,1694–1696,1733–1786`, `J:38–54,95,642–666`, `S:22,55`, `appendix/protocol.tex:53`, `C:13–16`. See Finding 1. |
| **3. Freeze timeline** | **FAIL — disclosure scope** | The operative v2 sequence is supported. Initial 8k/10k train-only runs preceded 12k/20k runs and unified test evaluation. Both recorded unified evaluations have identical printed results. However, the changelog's universal validation-only assertion is contradicted by v1 selection. `G:76–82,126–134,2054–2075`, `J:13–17`, `S:25`, `appendix/protocol.tex:50,57`, `C:8,20`, `F:160–168,192–198,204–205,385–386`. See Finding 2. |
| **4. Causal-JEPA distinction** | **PASS** | Official predictor class bodies match the cached upstream source. The import fallback and custom state/action encoders, future action injection, hybrid loss and probes are distinguishable. Mask-CF replaces source slots at history times 1–2 and computes RMS across all 18 standardized entity-state channels. `O:1–26,252–315`, `G:568–598,644–666,693–728,1073–1091,2157–2158`, `J:104–120`, `S:23,56`, `appendix/protocol.tex:54`, `C:18`. |
| **5. AP leadership and CW-Pick qualification** | **PASS** | Recomputed all eight domain comparisons. Primary baselines yield H1 **8/8**, H5 **7/8**. Including preserved v1 variants yields H1 **8/8**, H5 **6/8**. CW-Pick H5 AUROC is 0.849326 versus NCII Direct-Null 0.779228 and SPARTAN Soft-Path 0.854221. CW-Stack2 AP is 0.049258 versus v1 NCII Direct-Null 0.054196. `J:1690–1692,1731–1733,2728–2730,3074–3076,4917–4919`, `S:24`, `content/results.tex:72`, `appendix/add_results.tex:46`, `C:25`. |
| **6. Seeds and observation dimensions** | **FAIL** | Scripted dataset offsets of 50,000 and control offsets of 10,000 are independently verified. Fetch and OGBench state/full dimensions are correct. CausalWorld retains goal-inclusive widths under the non-goal heading. The compiled benchmark table is Table 7. `appendix/protocol.tex:7,11–20`, `E:232–262,311–328,520–530`, `C:26`, PDF p. 15. See Finding 3. |
| **7. Figure 4c and P1/P2 terminology** | **PASS** | The evaluator explicitly uses `cf_mode='prospective'` for Replan-3. Both CF-JEPA result files give 25.00%. The script, standalone PDF, embedded PDF figure, caption and linked PNG identify this distinction. P1 uses 256/128 cases and P2 uses 384 events. `whatif/stage65/eval_3protocols_s65.py:568–590`, `scripts/generate_v92_tables_and_figs.py:896–903,925`, `appendix/add_results.tex:53`, `content/results.tex:54,93–95`, `S:13–15,29,39–41`, PDF pp. 8,20. |
| **8. Entity-graph round trip** | **PASS with precision caveat** | The false \(10^{-6}\) guarantee has been removed. Float32 scaling, orientation wrapping and external goals are disclosed. The measured maximum PushT coordinate error is \(3.0517578125\times10^{-5}\) px, with 220 wrapped history angles. The one-ULP description needs a scale qualification. `content/method.tex:26`, `appendix/protocol.tex:32–36`, `METHOD_V92_ZH.md:38`, `E:216–222,274–309`, `C:24`. |
| **9. Remaining protocol, script and report fixes** | **PASS** | Confirmed the separate no-graph selector, contact-based F1 calibration and diagnostics, offline and online HER proxy relabeling, five-block comment, physically retained inactive inverse head and retrospective archive disclosure. `appendix/details.tex:69`, `appendix/protocol.tex:37,75`, `scripts/fig_mechanisms_v3_noinv.py:6`, `S:5,17,20,57`, `G:119–123,1904–1950`, `W:1040–1056,1083,1258–1280`. |
| **10. Compiled manuscript and log** | **PASS** | Direct PDF page-tree and text inspection confirms 22 pages, Conclusion on p. 8, AI Use on p. 9 and Appendix pp. 12–22. Zero compilation errors, zero overfull boxes, two `hyperref` warnings, 94 underfull horizontal and nine underfull vertical diagnostics. `main.tex:109–129`, `main.log:827–828,937,1057–1813,1828–1832`, `C:4`. |
| **11. Regression and provenance** | **FAIL — figure discrepancy** | Both edge tables match `J`, v1 numerical parity is exact, and checkpoint preservation is supported by historical metadata. Figure 3's reported population statistics and 1.99× pill are correct, but its support histogram omits observations. `J:144–1405,1406–5284`, `A:138–2560`, `tables/edge_baselines.tex:7–13`, `tables/per_domain_edge_baselines.tex:5–34`, `content/method.tex:201`, `scripts/fig_mechanisms_v3_noinv.py:223–235,340–347`. See Finding 4. |

---

## 3. Remaining blocking findings

### Finding 1 — SPARTAN Table 3 attribution remains inaccurate

**The table number has been corrected successfully.** The associated specification still attributes unpublished settings to Table 3.

I checked the cached original [SPARTAN arXiv v3 paper](https://arxiv.org/abs/2411.06890v3), `/tmp/official_baselines_ref/spartan_2411_06890.pdf.txt:50,246–258,833–841`.

| Hyperparameter | Published Table 3 | Stage 65 implementation |
|---|---|---|
| Embedding dimension | 512 | 512 |
| Transformer layers | 3 | 3 |
| MLP layers | 3 | 3 |
| MLP hidden dimension | 512 Pong / 1024 CREATE | 512 |
| Optimizer | Adam | Adam |
| Learning rate | 5e-5 | 5e-5 |
| Attention heads | Unspecified | 4 |
| GELU activation | Unspecified | GELU |

`G:155` and `J:38` explicitly place `n_heads=4` and GELU inside their Table 3 description. `S:22,55`, `appendix/protocol.tex:53` and `C:13` similarly include four heads in the published specification.

The four-head averaging and learned-bias disclosure is otherwise accurate. The checkpoint's three learned scalar gate biases are approximately 2.07626, 2.06915 and 2.02085.

#### Independent SPARTAN selection reconstruction

All 40 sparse validation records were checked against the saved checkpoint history.

| Selection rule | Eligible checkpoints | Selected step | Validation MSE | Hard path density |
|---|---:|---:|---:|---:|
| Strict dense-reference threshold | 5 | 10,500 | 0.094571 | 0.711736 |
| Minimum validation MSE | — | 10,500 | 0.094571 | 0.711736 |
| Implemented 1.05× allowance | 14 | 11,500 | 0.098483 | 0.153431 |

The underlying reference values are also correct.

- Dense reference best step — 9,500 of 10,000.
- Open-loop reference MSE — `0.0966523782`.
- One-step training reference — `0.3551037863`.
- One-step validation reference — `0.3898294864`.
- GECO target — `0.3898294864`.
- Checkpoint-selection threshold — `0.1014849971`.

| Step | Verified density |
|---:|---:|
| 500 | 2.300365 |
| 3,500 | 3.041276 |
| 6,000 | 2.942754 |
| 11,500 | 0.153431 |

`J:509–519,642–666,711–714,751–754,823–826,839–842`.

The continuous Soft-Path terminology is correct. `J:2865` records a validation threshold of `2.09375`, directly demonstrating that the score can exceed one.

**Required correction:** Identify four heads and GELU as implementation choices and specify that the 512-wide MLP follows the Interventional Pong configuration.

### Finding 2 — The changelog overstates validation-only selection

`C:20` states that:

> all per-run checkpoint selection and F1 threshold calibration remain strictly validation-only.

The v1 SPARTAN implementation contradicts the checkpoint-selection portion.

`G:965–970,984–990` computes sparsity on the training minibatch, then uses that value for checkpoint ranking subject to the validation-MSE constraint.

```python
sp_v = float(sp_path.detach().item())

if step >= 1200 and vmse <= min_val_seen * 1.08 and sp_v < best_sp:
```

The historical execution record independently confirms the change.

| v1 checkpoint | Validation MSE | H1 AUROC/AP/F1 | H5 AUROC/AP/F1 |
|---|---:|---|---|
| Step 1,200 | 0.1078 | 0.555/0.321/0.403 | 0.649/0.175/0.258 |
| Step 3,000 | 0.1117 | 0.528/0.291/0.405 | 0.560/0.162/0.223 |

Evidence includes `B:403,412–415`, `A:69–94`, `J:141,1364–1389`, `S:57` and `appendix/protocol.tex:53,57`.

The v2 timeline itself is substantially supported.

| Execution event | Evidence |
|---|---|
| Architecture instantiated before training | `F:160–161` |
| Initial 8k/10k train-only runs | `F:165–168` |
| Budget revisions and 12k/20k train-only runs | `F:192–198` |
| First unified v2 test evaluation | `F:204–205` |
| Subsequent disclosure and metadata edits | `F:372–379` |
| Repeated unified evaluation | `F:385–386` |

The two unified evaluations have identical printed results across all 11 evaluated methods.

There is also a distinction between the operative frozen rules and the current metadata text. `G:168–172` and `J:54` contain retrospective numerical outcomes, while the saved checkpoint's selection-rule string survives at `J:659`. The criterion agrees, although the literal specification text changed after the first evaluation.

**Required correction:** Scope validation-only checkpoint selection to v2 and the applicable other runs. Explicitly retain the v1 SPARTAN exception and distinguish pre-test operational settings from retrospective metadata revisions.

### Finding 3 — CausalWorld observation dimensions contradict the table caption

`appendix/protocol.tex:7` defines `State Obs` as non-goal physical state widths.

The actual observation layout is:

| Domain | Printed width | Non-goal prefix width | Full width | Result |
|---|---:|---:|---:|---|
| FetchPush | 25 | 25 | 31 | PASS |
| FetchSlide | 25 | 25 | 31 | PASS |
| OGB-Single | 28 | 28 | 56 | PASS |
| OGB-Double | 37 | 37 | 74 | PASS |
| PushT | 5 | 5 | 5 | PASS |
| CW-Pushing | 56 | **45** | 56 | **FAIL** |
| CW-Picking | 56 | **45** | 56 | **FAIL** |
| CW-Stacking2 | 84 | **62** | 84 | **FAIL** |

The physical prefixes above retain the native object-type fields.

Direct inspection of every saved CausalWorld test-history frame confirmed the following goal-record boundaries.

| Dataset | Goal records | Frames confirmed |
|---|---|---:|
| `cw_pushing_test.pt` | `[45:56]` | 768/768 |
| `cw_picking_test.pt` | `[45:56]` | 768/768 |
| `cw_stacking2_test.pt` | `[62:73]`, `[73:84]` | 768/768 |

Each 11-coordinate goal record contains a type indicator, three dimensions, three position coordinates and four quaternion coordinates.

The worker explicitly extracts the corresponding goal poses in `whatif/stage57/official_py310_worker_s57.py:100–111`. The physical-state mapping ends before these records in `E:232–262,311–328`.

The **seed remediation passes** independently.

- Scripted seeds use `domain_id × 50,000`, verified in `whatif/stage63/collect_official_s63.py:612–617` and saved episode IDs.
- Control seeds use `domain_id × 10,000`, verified in `whatif/stage65/collect_eval_manifests_s65.py:285,558,716,765` and `block_cf_cappo_s65.py:57,590`.
- All eight split pools are disjoint within every domain.
- All 256 P3 test-manifest seeds match the expected formula.
- All 640 recorded P1/P2 restoration cases pass.

The compiled PDF also establishes that **Table 6 is the notation table on page 13**, while **Table 7 is the benchmark table on page 15**. `C:26` retains the incorrect table number.

**Required correction:** Use consistent non-goal widths for CausalWorld or explicitly distinguish native goal-inclusive observation widths in the caption. Correct the changelog table reference.

### Finding 4 — Figure 3e omits 35 support margins

The original population counts and physical-law summaries were independently reconstructed from the stored NPZ arrays.

| Figure statistic | Recomputed | Result |
|---|---:|---|
| Collision peak pairs | 1,946 | PASS |
| Collision histogram population | 2,872 | PASS |
| Collision median | −0.024338 | PASS |
| CoPhy gap-1 peak pairs | 4,068 | PASS |
| CoPhy gap-2 peak pairs | 2,344 | PASS |
| CoPhy support population | 10,245 | PASS |
| CoPhy forward orientation | 97.6184% | PASS |
| Stage 65 actuation pairs | 8,217 | PASS |
| Stage 65 pooled orientation | 94.4262% | PASS |
| Stage 65 macro orientation | 88.4545% | PASS |
| CW-Stack2 symmetry ratio | 1.994309× | PASS |
| OGB-Double support | 70.2869%, n=488 | PASS |

The five-block description and `1.99× sym.` pill are correct.

However, `scripts/fig_mechanisms_v3_noinv.py:14` claims unclipped margin ranges. Lines `223–235,340–347` explicitly constrain the support histogram to `[-0.15, 0.40]`.

The raw CoPhy array gives:

| Quantity | Value |
|---|---:|
| Total support margins | 10,245 |
| Maximum margin | 0.553413 |
| Margins above 0.40 | **35** |
| Observations entering displayed histogram | **10,210** |
| Represented population | 99.6584% |

I independently decoded the 35 histogram bars from the compiled PDF. Every bar matches the truncated histogram calculation, confirming that the discrepancy reaches the rendered manuscript.

The reported 97.6% headline remains correct for the full population.

Evidence includes `content/method.tex:201`, `S:19`, `P/data/mechanism_figure_v3_noinv_stats.json:13–28`, `P/data/mech_cophy_cumulativetransfer.npz`, `figures/mechanisms.pdf` and `main.pdf` p. 6.

**Required correction:** Extend the histogram range or explicitly disclose the displayed truncation and the full-population denominator.

---

## 4. Additional minor findings

### 4.1 PushT one-ULP qualification

The revised absolute-error statement is supported.

| Independent test | Result |
|---|---:|
| Saved history frames examined | 768 |
| Position coordinates examined | 3,072 |
| Forward mapping mismatches | 0 |
| Maximum inverse coordinate error | 0.000030517578125 px |
| Wrapped history angles | 220 |
| Coordinates exceeding one local float32 ULP | 27 |

For example, `data/stage65/pusht_test.pt`, `obs_hist[26,0,1]` reconstructs from `456.0898742675781` to `456.08990478515625`, exactly one float32 ULP at that magnitude.

However, `obs_hist[120,1,0]` reconstructs from `29.933979034423828` to `29.933990478515625`, a difference of **six local ULPs**.

`appendix/protocol.tex:32`, `METHOD_V92_ZH.md:38` and `C:24` should qualify the one-ULP equivalence as applying at arena-scale coordinates.

Additionally, `E:289` reconstructs Fetch's achieved-goal coordinates from object position. The desired-goal channels remain excluded. The goal-exclusion wording could distinguish these two fields explicitly.

### 4.2 Residual code documentation inaccuracies

- `G:779,794–801` describes H1+H5 standardized MSE. The implementation aggregates valid rollout positions across all available horizons H1–H5.
- `G:970` describes the v1 sparse-training EMA target as converged dense error.
- `G:988` describes the unpublished v1 8% selection mechanism as exact Eq. 7 selection.
- `whatif/stage65/collect_eval_manifests_s65.py:1–8` retains obsolete seven-way terminology and 8.1M–8.3M seed bases despite the correct executable implementation.

### 4.3 Minor manuscript and report consistency

- `METHOD_V92_ZH.md:1,3,218` still identifies the document as Rev 3.
- `METHOD_V92_ZH.md:165` retains narrower contact-label usage wording than the corrected English protocol.
- `S:6` and `content/results.tex:47` place the seven-domain qualification after both H5 EE metrics. Only EE Effect uses seven domains. EE Displacement uses all eight, as correctly distinguished in `tables/wm_main.tex:15–17` and `scripts/generate_v92_tables_and_figs.py:123–132`.
- `C:25` references `content/results.tex:92` for the Replan-3 qualification, which currently appears at line 94.
- `A:50` preserves historical generic L2-shift wording. The active v2 descriptions correctly specify standardized 18-channel RMS.
- `reports/stages/assets/65c-graph-edge-baselines.png` remains an older v1 visualization. It is unreferenced by the current report, whose three active figures are linked at `S:27–31`.

One further source-attribution qualification applies to NCII. The original paper's Table 5 specifies the learning rate, variance floor, diagonal Gaussian and null threshold. Adam appears in the subsequent reinforcement-learning table, according to `/tmp/official_baselines_ref/ncii_2505_03172.pdf.txt:1335–1351`. The Stage 65 optimizer itself is verified.

---

## 5. Numerical regression and checkpoint provenance

### Independent regression results

| Verification | Result |
|---|---|
| Main edge table | **PASS** |
| Appendix edge table | **PASS** |
| Combined edge-table checks, including step labels | **474/474** |
| Archived v1 numerical result fields | **2,016/2,016** |
| Maximum archived numerical difference | **0.00e+00** |
| Recomputed edge macro discrepancy | **2.22e−16 maximum** |
| Raw contact count and positive-rate comparisons | **176/176** |
| Asymmetric simulator contact entries | **0** |
| H1/H5 sibling rewiring populations | **2,074 / 921** |
| Figure 4 data bars | **78/78** |
| Figure 5 data bars | **40/40** |
| Main against five-term result substitution | **None found** |

The nine additional performance tables contributed 1,357 independently checked numerical entries. The physical-law and structural-audit tables were also checked against their diagnostic sources.

The embedded PDF figure streams match the corresponding standalone PDFs.

### Main checkpoint

Direct checkpoint inspection confirms:

| Property | Verified value |
|---|---:|
| Total parameters | 2,634,495 |
| Retained inactive inverse-head parameters | 40,713 |
| Active parameters | 2,593,782 |
| Selected step | 3,200 |
| Selected source | EMA |
| `use_inv_loss` | False |
| `use_ms_loss` | True |
| Disabled inverse-head maximum gradient | 0.0 |
| Enabled inverse-head maximum gradient | 0.002335264 |

Evidence includes `R/wm_s65_ab_v92_no_inv.pt`, `W:1040–1056,1083,1172,1258–1280`, `R/loss_ablation_verify_s65.json:2–22`, `R/trained_weight_audit_s65_no_inv.json:2–37`, and `J:1390–1395`.

The four-term control results remain **55.47% / 64.32% / 15.62%**. The disclosed five-term comparison remains **58.20% / 64.58% / 22.27%**.

### Original artifact preservation

| Artifact | Observed modification time, Singapore | Bytes |
|---|---|---:|
| `whatif_v92_s65.py` | Dec 16 21:52:55 | 72,461 |
| `wm_s65_ab_v92_no_inv.pt` | Dec 17 00:06:31 | 21,214,311 |
| `edge_bl_ncii_s65.pt` | Dec 17 11:34:43 | 6,965,411 |
| `edge_bl_spartan_s65.pt` | Dec 17 11:47:33 | 11,066,699 |
| `edge_bl_cjepa_s65.pt` | Dec 17 11:19:59 | 11,742,323 |

These agree with historical execution records `B:16`, `F:7,146` and the preceding recheck's preservation records.

**No evidence of overwrite was found.** Historical byte-for-byte identity remains unprovable without pre-remediation cryptographic hashes.

The v1 archive's retrospective metadata corrections are explicitly disclosed. Its numerical result parity is independently established.

---

## 6. Compiled PDF and build diagnostics

| Requirement | Verified result | Status |
|---|---|---|
| Main body | Exactly 8 pages | PASS |
| Conclusion | Page 8 | PASS |
| AI Use Statement | Page 9 | PASS |
| Impact and references | Pages 9–11 | PASS |
| Appendix | Pages 12–22 | PASS |
| Total pages | 22 | PASS |
| Compilation errors | 0 | PASS |
| Overfull hboxes | 0 | PASS |
| Overfull vboxes | 0 | PASS |
| Undefined citations/references | 0 | PASS |
| `hyperref` warnings | 2 | Accurately disclosed |
| Underfull hboxes | 94 | Accurately disclosed |
| Underfull vboxes | 9 | Accurately disclosed |

The two warnings are:

- `main.log:827–828` — a line-break token removed from a PDF string, input line 104.
- `main.log:937` — empty anchor ignored, input line 106.

`main.log:1832` records the 22-page XDV output. The existing `main.pdf` independently confirms the 22-page count and section boundaries.

`C:4` accurately describes the current build diagnostics. No false zero-warning assertion remains.

---

## 7. Audit boundary

This audit used direct read-only inspection of source files, historical execution records, JSON results, checkpoint serialization, raw dataset tensors, NPZ arrays, cached original baseline papers, upstream predictor source, LaTeX tables, PNG assets, compiled PDF content streams and build logs.

The standard Python execution and PDF text-extraction routes were unavailable in this environment. Independent numerical and PDF verification was completed using in-memory JavaScript and read-only binary extraction.

The following boundaries remain:

- No retraining, model inference, simulator replay, figure generation or LaTeX compilation was performed.
- Saved metrics were independently cross-checked and recomputed where the necessary underlying arrays were available.
- Execution records support the observed training and evaluation chronology. They cannot establish the absence of every unrecorded execution.
- Upstream implementation comparisons used locally available source and paper copies. Current public repository availability was not independently re-established.
- Historical artifact preservation is supported by metadata and available execution records, subject to the missing historical hashes.

## Final assessment

**PASS** for the principal numerical results, corrected AP rankings, v2 checkpoint-selection calculations, archive parity, control results and compiled manuscript requirements.

**FAIL** for complete remediation fidelity due to the remaining architecture attribution, selection-provenance overstatement, CausalWorld dimension inconsistency and undisclosed histogram truncation.

# **FINAL VERDICT — FAIL**