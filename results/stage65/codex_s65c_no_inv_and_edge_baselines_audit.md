## A. Verdict — **FAIL**

The Stage 65 four-term main-method switch is numerically consistent. **I found no substitution of old `whatif_v92_main` control or physical-law results for `ab_v92_no_inv`.**

However, material baseline implementation discrepancies, test exposure during SPARTAN development, incorrect protocol descriptions, and several false numerical claims prevent a pass.

## B. Discrepancies found

### B1. Baseline integrity — major

| File and lines | Finding |
|---|---|
| `whatif/stage65/graph_edge_baselines_s65.py:239–240,782,791` | **NCII variance floor is 0.02**, whereas `appendix/protocol.tex:51` and `graph_edge_baselines_s65.json:32,56` specify 0.001. This is a 20× difference from NCII Table 5. |
| Same Python file, `722–732,754–765,797–803` | NCII uses learning rate 0.0003 and capped positive-class weighting. The original paper specifies 0.0001 and approximately 20% low-passive-likelihood sampling. The claimed paper-spec fidelity is overstated. |
| Same Python file, `353–364,421–436,864–880` | SPARTAN uses soft evaluation gates and a mixed log-path/direct-gate sparsity penalty. Its GECO target is 1.06× the step-600 sparse-model EMA. The original Appendix A.2 uses a fully connected reference. `appendix/protocol.tex:52` omits these differences. |
| Same Python file, `888–911` | SPARTAN selects the sparsest training minibatch score within 8% of minimum validation MSE. This contradicts the validation-MSE-only description at lines 32–35. JSON lines 74–75 report selected MSE 0.111683 as `best_val_mse`, although 0.1078 was achieved. |
| Same Python file, `538–570,597–630,977–995` | Causal-JEPA uses an authentic official predictor with custom action conditioning, decoded-state loss, and unmasked attention extraction. It bypasses official `attention_probing()` at `cjepa_official_predictor.py:252–315`. “Replacing only” and “native attention_probing” in `appendix/protocol.tex:53` and `appendix/add_results.tex:45` are inaccurate. |
| `references.bib:267`, baseline Python `22,1257`, baseline JSON `42` | Causal-JEPA's ICML title ends in **Latent Interventions**. These files say **Latent Masking**. |

**SPARTAN test exposure is the most serious finding.** The execution record `/home/kailais/whatif_review_20261124/agy_noinv_graph_baselines_20261217_events.jsonl:403,412–415` shows test evaluation before the checkpoint-selection rule changed.

| SPARTAN checkpoint | Val MSE | H1 AUROC/AP/F1 | H5 AUROC/AP/F1 |
|---|---:|---|---|
| Step 1200, earlier selection | 0.1078 | .555/.321/.403 | .649/.175/.258 |
| Step 3000, reported | 0.1117 | .528/.291/.405 | .560/.162/.223 |

The revised selection lowers AUROC and AP at both horizons. H1 F1 and rewiring improve. The evidence establishes test exposure and a consequential selection change. It does **not** establish deliberate baseline weakening.

The main-method choice is also test-informed, as disclosed in `METHOD_V92_ZH.md:162,213–218`. The five-term arm had the higher validation score, 0.509759 versus 0.503024 (`loss_ablation_eval_s65.json:8,29`).

### B2. Numerical and protocol discrepancies

| File and lines | Exact discrepancy |
|---|---|
| `appendix/add_results.tex:81` | False CW-Push leadership claim. WhatIf MPPI achieves **3.125%**, CF-JEPA **6.25%**, SAC+HER **12.5%**. CW-Stack2 baseline returns span **−8.18 to −1.57**, rather than −8.18 to −2.30. See `tables/p3_per_domain.tex:10,12`. |
| `content/abstract.tex:9`, `introduction.tex:34` | “Leads all three” applies only to reported external baselines. The old five-term arm achieves **58.20%, 64.58%, 22.27%**, exceeding four-term **55.47%, 64.32%, 15.62%**. |
| `appendix/protocol.tex:13–20` | P2 and P3-Test seed bases should be **9.2M and 9.3M**, with domain offsets, per `collect_eval_manifests_s65.py:558,765`. |
| `appendix/protocol.tex:70–71` | P1/P2 cases reuse source episodes. PushT has 5/6 unique source episodes, OGB-Single 10/15, OGB-Double 14/13. See `manifest_replay_audit_s65.json:42–71`. |
| `content/results.tex:92`, `tables/protocols_p1_p2.tex:9` | The 25.00% CF-JEPA Replan-3 entry always uses prospective mode, despite its hindsight label. See `eval_3protocols_s65.py:574–578`. |
| `appendix/protocol.tex:63–65` | M-ID-Δ fits measured future representations and evaluates predicted differences (`train_and_eval_s65.py:134–141,159–160`). |
| `content/method.tex:26`, `appendix/protocol.tex:32` | Full-observation bijection is overstated. The inverse reconstruction omits goal channels (`whatif/stage59/official_envs_s59.py:267–332`). |
| `tables/audits.tex:7` | Only inverse-disabled arms have zero inverse-head gradients. Both enabled arms have **0.00233526** (`loss_ablation_verify_s65.json:16–20`). |
| `content/results.tex:85`, `appendix/add_results.tex:91` | Permutation error **1.19×10⁻⁷** comes from the pre-training verification. The SE(2) error **1.44×10⁻⁴** additionally requires disabled kinematic heads (`verify_stage65.py:56,110–126`, `trained_weight_audit_s65_no_inv.json:342–345`). |
| `appendix/details.tex:69–70` | Removing multi-start from four-term Main leaves **three terms**. The **2.38×10⁻⁷** parity result measures FP32 pose against FP32, with proprioception error **9.54×10⁻⁷** (`verification_stage65.json:61–62`). |
| `content/results.tex:99` | TriFinger H1 maximum **28.5481% → 28.5%**, currently 28.6%. |
| `METHOD_V92_ZH.md:165` | **1.9943088× → 1.99×**, currently 2.00×. |
| `content/introduction.tex:19` | CF-JEPA has **12,948,820** parameters, contradicting the blanket `>13M` claim. |
| `tables/protocol3_cappo.tex:3–5,11` | “Key Solved Domains” includes unsolved OGB-Double. The MPPI domain columns also contain SAC+HER pure-policy results. |

### B3. Physical-law figure and interpretation

- `content/method.tex:201` and `content/results.tex:66–69` match the figure statistics at displayed precision.
- The caption groups peak and histogram populations together. The 2,872 and 10,245 counts describe panels **(d,e)**. Panel (a) uses 1,946 peak observations, and panel (b) uses 4,068/2,344 gap observations (`fig_mechanisms_v3_noinv.py:93–117`, `mechanism_figure_v2_stats.json:6–17`).
- Figure JSON lines 32–34 differ from physical-diagnostic JSON lines 32–34 by at most **2.8×10⁻⁹** due to float64 re-aggregation. All displayed numbers agree.
- `content/results.tex:75` overstates independent establishment of directed causal truth. The diagnostics provide directional evidence. The simulator labels remain symmetric.

## C. Verified checks

| Check | Result |
|---|---|
| All eight requested main-method JSONs | **PASS** |
| Four-term objective and `framework.tex:114` | **PASS** |
| Shared initialization, 167/167 tensors, identical batch/TF hashes | **PASS** |
| Active parameters 2,593,782, checkpoint 2,634,495, EMA step 3200 | **PASS** |
| 1,741 numerical entries across 11 active tables | **PASS** at printed precision |
| 313 numerical entries in 10 unused legacy tables | **PASS** against their original sources |
| Physical-law figure provenance and rendered PNG | **PASS** |
| Frozen split disjointness and 640/640 manifest restorations | **PASS** |
| Contact-label exclusion from training updates | **PASS** |
| Validation-only F1 threshold calibration | **PASS** |
| Identical edge counts and positive rates across 112 method/domain/horizon combinations | **PASS** |
| Official Causal-JEPA predictor classes | **PASS** against [upstream source](https://github.com/galilai-group/cjepa/blob/main/src/cjepa_predictor.py) |

**Verified four-term control totals**

| Protocol | Recomputed result |
|---|---|
| P1 adapted / vanilla | 142/256 = 55.47%, 36/128 = 28.12% |
| P2 one-shot / retry-3 / replan-3 | 202/384 = 52.60%, 247/384 = 64.32%, 153/384 = 39.84% |
| P3 pure SubAny / Final | 5.47% / 4.69% |
| P3 MPPI SubAny / Final | 15.62% / 10.94% |

**Verified Figure 3 provenance**

- **(a,b,d,e)** use pre-v9.2 OOD results.
- **(c,f)** use Stage 65 `ab_v92_no_inv` with 8,217 pairs, 94.4% pooled and 88.5% macro orientation.
- Both corroboration pills use Stage 65 results, including 147 CW-Stack2 contacts and 488 OGB-Double stacked steps.

**Verified citations:** [NCII, ICLR 2025](https://arxiv.org/abs/2505.03172), [SPARTAN, NeurIPS 2025](https://arxiv.org/abs/2411.06890), and [Causal-JEPA, ICML 2026](https://icml.cc/virtual/2026/poster/63623). The venue and arXiv identifiers are correct.

**Audit boundary:** Strictly read-only. No files changed. The independent NumPy artifact check could not run because the sandbox approval request failed. Verification therefore covers implementation, stored JSONs, execution records, figure sources and rendered PNG, without retraining or regenerating the raw experiments.