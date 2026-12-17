# Pass 4 verification audit — **FAIL**

The numerical results, checkpoint selections, observation dimensions, histogram remediation and compiled manuscript pass verification. **Two disclosure inconsistencies remain blocking under the requested strict standard.** One additional numerical precision issue remains in the appendix.

## Verification summary

File aliases follow your request. `C` denotes `P/CHANGELOG_V92_REV4.md`, `R` denotes `results/stage65/`, and paper-relative paths use `P` as their root.

| Item | Verdict | Independent verification |
|---|---|---|
| **1. Published specification attribution** | **FAIL** | SPARTAN's published widths, layers, optimizer and learning rate are correct. Four heads, GELU, averaged Q/K scores and learned bias are explicitly identified as implementation choices. A residual NCII Adam misattribution and SPARTAN equation citation error remain. `G:35–43,157–161,1134–1137,1443–1475`, `J:24,38–42,81,96`, `S:21–22,54–55`, `appendix/protocol.tex:52–53`, `C:10,13`. |
| **2. Selection provenance** | **FAIL** | The operative selection rules, historical SPARTAN v1 exception and validation-only F1 calibration are supported. The reported checkpoint metadata location is incorrect, and residual universal selection wording remains. `G:753,991–998,1415–1430,1812–1836,2354–2364`, `J:12–17,54–55,660`, `S:25,57`, `C:8,20`. |
| **3. Observation dimensions** | **PASS** | All eight domains match the environment implementations and compiled Table 7 on PDF p. 15. Both Fetch domains `25 (31)`, OGB `28 (56)` and `37 (74)`, PushT `5 (5)`, CW `45 (56)` twice and `62 (84)`. Changelog table number correct. `appendix/protocol.tex:7,11–20`, `whatif/stage59/official_envs_s59.py:177–222,232–262,274–328`, `C:26`. |
| **4. Figure 3e clipping** | **PASS** | The extended range and assertion are present. All 105 embedded histogram bars independently reproduce the raw counts, with zero omissions. `scripts/fig_mechanisms_v3_noinv.py:67–90,223–240,267–278,326–368`, `content/method.tex:199–201`, `S:19,27`, `C:23`, PDF p. 6. |
| **5. Pass 3 minor findings** | **PASS** | All requested 4.1–4.3 corrections verified, including coordinate-scale qualification, goal semantics, H1–H5 documentation, v1 heuristic comments, eight-way split documentation, Rev 4 wording and seven-domain EE Eff qualification. `G:786,803–810,977,995–996`, `M:1–8`, `content/method.tex:26`, `appendix/protocol.tex:32`, `METHOD_V92_ZH.md:1,3,38,165,218`, `S:6`, `content/results.tex:47,54,72,94`, `C:24–25`. |
| **6. Regression and compilation** | **PASS** | Exact archive parity, numerical tables, rankings, controls, checkpoint metadata and 21-page layout verified. `J:1406–5285`, `A:138–2561`, `tables/edge_baselines.tex:7–13`, `tables/per_domain_edge_baselines.tex:5–34`, `main.log:827–828,937,1057–1802,1814–1831`, `C:4`. |

## Remaining blocking findings

### B1. Published-source attribution is still inconsistent

- **NCII.** `G:1134–1137` still places “Adam lr=1e-4” under Table 5. The original Table 5 specifies the learning rate, diagonal Gaussian, variance floor and null threshold. Adam appears in RL Table 6. The primary disclosures correctly distinguish these sources.
- **SPARTAN.** `G:35–39,2127–2131`, `J:96`, `S:22,55`, `appendix/protocol.tex:53` and `C:13` group Eqs. 3–6 under §3.1. **Equation 6 appears in §3.3.** Several descriptions also retain training, gating and sparsity details inside the Table 3 parenthesis.

Direct original-paper evidence comes from `/tmp/official_baselines_ref/ncii_2505_03172.pdf.txt:1336–1351` and `/tmp/official_baselines_ref/spartan_2411_06890.pdf.txt:246–258,294–316,350–360,833–841`.

The original four-head/GELU discrepancy itself is resolved.

### B2. Checkpoint selection provenance contains a factual storage error

Both inspected v2 model checkpoints store the operative rule at **`ckpt['selection_rule']`**. Neither contains a `meta` key. The generated results JSON stores it beneath `meta.<method>.selection_rule`.

Consequently, `G:2360`, `J:13`, `S:25` and `C:8` incorrectly describe the checkpoint location. The save operations establish this directly at `G:1415–1430,1812–1836`.

Additional inconsistencies remain.

- `G:753` still universally declares strict validation-dynamics checkpoint selection, contradicting the preserved training-batch sparsity rule at `G:991–998`.
- `S:25,57` acknowledges the v1 exception but omits its explicit +8% allowance.
- `appendix/protocol.tex:50`, `G:81–84` and `J:17` describe the final `FROZEN_SPEC_V2` as pre-test without qualifying its retrospective outcome annotation at `J:54–55`.

**No evidence of test-label leakage was found.** All 84 v2 validation-history records matched the saved metadata.

| Reconstructed selection | Step | Validation MSE | Hard density |
|---|---:|---:|---:|
| NCII v2 | 12,000 | 0.141882 | — |
| SPARTAN dense reference | 9,500 | 0.096652 | — |
| SPARTAN strict threshold | 10,500 | 0.094571 | 0.711736 |
| SPARTAN implemented +5% | 11,500 | 0.098483 | 0.153431 |

Evidence includes `J:150–155,510–519,643–662,824–827,840–843` and the recorded remediation training/evaluation logs.

## Additional minor finding

**PushT replay bound, `appendix/protocol.tex:29`, PDF p. 14.** The literal claim that 179/180 training episodes satisfy error ≤`3.05e-5` px is inaccurate. Exactly **174/180** satisfy that rounded bound. Five additional episodes attain `3.0517578125e-5` px.

Using ≤`2^-15` px or ≤`3.052e-5` px restores the stated 179/180 count. See `R/dataset_audit_s65.json:251–258,524–527,650–653,830–833,1118–1121,1202–1205`.

The separate entity-graph round-trip qualification is correct, including the maximum six local ULPs.

## Direct figure and regression evidence

| Histogram | Raw observations | Embedded PDF observations | Omitted |
|---|---:|---:|---:|
| Collision | 2,872 | 2,872 | 0 |
| CoPhy support | 10,245 | 10,245 | 0 |
| Actuation | 8,217 | 8,217 | 0 |

The support maximum is `0.5534133911`. All 35 previously excluded observations are included in `[-0.15, 0.60]`.

I decoded `main.pdf` p. 6's embedded `/Fm2` object 255 and measured all 105 vector bar heights. Its decompressed figure stream matches `figures/mechanisms.pdf`. The linked report PNG also matches the paper PNG byte-for-byte.

Additional regression checks passed.

- **Archive parity:** 2,016/2,016 values, maximum difference `0.00e+00`.
- **Edge tables:** 474/474 numerical cells matched the source results and compiled tables.
- **AP leadership:** primary H1 8/8, H5 7/8. Including v1 gives H1 8/8, H5 6/8.
- **Four-term controls:** 55.47%, 64.32%, 15.62%. The original inverse head remains physically present and inactive.
- **Compiled manuscript:** exactly 21 pages. Conclusion ends on p. 8, AI Use begins on p. 9, Impact/References occupy pp. 9–11, Appendix pp. 12–21.
- **Compilation diagnostics:** zero errors, overfull horizontal/vertical boxes and undefined citations/references. Two `hyperref` warnings, 94 underfull horizontal boxes and eight underfull vertical boxes remain. `C:4` agrees.

## Audit boundary

Strictly read-only throughout. No repository or paper file was created, modified, regenerated or deleted. Verification used existing raw datasets, checkpoint contents, JSON, historical logs, cached original-paper texts, LaTeX, PNGs and decoded PDF streams.

Original source and checkpoint preservation is supported by recorded sizes and modification times. Historical cryptographic hashes were unavailable, preventing unconditional proof of byte-for-byte preservation. Training, inference and compilation were not rerun.

**Final verdict — FAIL.** The numerical and rendering remediation passes. The remaining attribution and checkpoint-provenance inconsistencies prevent unconditional acceptance.