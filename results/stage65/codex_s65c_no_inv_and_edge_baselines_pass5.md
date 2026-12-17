# Pass 5 verification audit — **FAIL**

All specifically requested Pass 4 corrections are present. Numerical results, checkpoint provenance, PushT precision, figures and compilation pass verification. **One residual published-source attribution issue prevents unconditional acceptance under the strict audit standard.**

## Item-by-item verification

File aliases follow your request. `C` denotes `P/CHANGELOG_V92_REV4.md`, and `R` denotes `results/stage65/`. Citations reflect current line numbers.

| Item | Verdict | Independent verification |
|---|---|---|
| **1. Published-source attribution** | **FAIL** | NCII correctly distinguishes Table 5 from RL Table 6. SPARTAN correctly separates §3.1 Eqs. 3–5, §3.3 Eq. 6, Appendix A.1 Table 3 and Appendix A.2 Eq. 7. Widths, layers, optimizer and implementation choices are correctly disclosed. Residual SPARTAN attribution issue detailed below. `G:35–43,1139–1141,1439–1445,1503,1734–1735,2132–2143`, `J:24,96`, `S:22,55`, `appendix/protocol.tex:52–53`, `C:10,13–15`, PDF p. 16. |
| **2. Checkpoint selection and provenance** | **PASS** | Both v2 model checkpoints store `selection_rule` at the top level, with identical strings under JSON `meta.<method>.selection_rule`. All **84/84** validation records match. The +8% SPARTAN v1 exception, validation-only F1 calibration and retrospective outcome annotations are correctly distinguished. `G:79–85,134–137,172–182,755–756,995–1000,1134,1419–1434,1817–1841,1917–1925,2361–2370`, `J:13,17,54–55,155,660`, `S:25,57`, `appendix/protocol.tex:50,53`, `C:8,20`. |
| **3. PushT replay bound** | **PASS** | Independently recomputed **179/180 training, 7/7 validation and 8/8 test** episodes satisfying ≤\(2^{-15}\) px. Five training episodes attain the bound exactly. Episode 50 remains the sole outlier. The separate coordinate reconstruction maximum and six-local-ULP qualification also reproduce. `R/dataset_audit_s65.json:246–264,524–527,650–653,830–833,1118–1121,1202–1205,1347–1463`, `appendix/protocol.tex:29,32`, `METHOD_V92_ZH.md:38`, `C:24`, PDF pp. 14–15. |
| **4. Regression and compilation** | **PASS** | **2,016/2,016** archived numerical values match exactly, maximum difference `0.00e+00`. **474/474** entries match both LaTeX and compiled tables. Original artifact preservation records agree. PDF contains exactly 22 pages with the requested section boundaries. `J:1406–5285`, `A:138–2561`, `tables/edge_baselines.tex:7–13`, `tables/per_domain_edge_baselines.tex:5–34`, `main.tex:109–129`, `main.log:827–828,937,1682–1729,1790–1834`, `C:4`. |

## Remaining blocking finding

### B1 — SPARTAN implementation choices remain partially attributed to the publication

The original SPARTAN v3 manuscript specifies Bernoulli adjacency sampling, differentiable Gumbel-softmax sampling, multiplicative attention masking and path composition. **It does not prescribe the deterministic \(p>0.5\) evaluation threshold or explicitly specify the straight-through estimator used here.**

Those choices remain grouped inside the §3.1 Eqs. 3–5 attribution at `G:35–37,2132–2133`, `J:96`, `S:22,55`, `appendix/protocol.tex:53`, `C:13` and compiled PDF p. 16. Their actual implementation is directly visible at `G:1479–1490`.

Additionally, `G:1734–1735` still describes “Exact SPARTAN” and “strict validation-only Eq. 7 checkpoint selection.” The published Eq. 7 defines constrained optimization. The implemented checkpoint criterion incorporates an unpublished 5% allowance at `G:1749,1796–1799`, correctly acknowledged elsewhere.

Original-paper evidence comes from `/tmp/official_baselines_ref/spartan_2411_06890.pdf.txt:246–258,294–316,350–360,833–859,870–898`, independently checked against the original PDF pp. 4–5 and 15–16.

**Required correction:** Identify the straight-through estimator and deterministic evaluation threshold as implementation choices, and describe the checkpoint criterion consistently as Eq. 7-inspired validation-only selection with the unpublished allowance.

No numerical change or retraining is indicated by this finding.

## Additional regression evidence

| Check | Verified result |
|---|---:|
| NCII v2 selected step | 12,000 |
| SPARTAN dense reference | 9,500 |
| SPARTAN without allowance | 10,500 |
| SPARTAN with +5% allowance | 11,500 |
| Primary AP leadership, H1 / H5 | 8/8 / 7/8 |
| Including preserved v1, H1 / H5 | 8/8 / 6/8 |
| Four-term control success | 55.47% / 64.32% / 15.62% |
| Embedded histogram bars reproduced | 105/105 |
| CoPhy support observations displayed | 10,245/10,245 |

The compiled PDF has Conclusion on p. 8, AI Use on p. 9, Impact/References on pp. 9–11 and Appendix on pp. 12–22. Compilation diagnostics show **zero errors, zero overfull horizontal or vertical boxes and zero undefined references or citations**. Two `hyperref` warnings, 94 underfull horizontal boxes and nine underfull vertical boxes remain. `C:4` agrees.

**No additional blocking or minor findings were identified.**

## Audit boundary

Strictly read-only throughout. No repository or paper files were created, modified, regenerated or deleted. Verification included serialized checkpoints, historical execution logs, original publication PDFs, JSON records, saved dataset tensors, raw figure arrays, embedded PDF streams and compilation logs.

Original source and checkpoint preservation is supported by matching historical sizes and modification times. Historical file hashes were unavailable, limiting proof of byte-for-byte preservation. Training, inference, simulator replay and compilation were not rerun.

**Final verdict — FAIL, solely for the residual SPARTAN source-attribution issue.**