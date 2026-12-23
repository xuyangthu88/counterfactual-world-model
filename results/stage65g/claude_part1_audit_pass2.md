# Stage 65g Part 1 audit, Pass 2: PASS_WITH_CAVEATS

Both P0 blockers are fixed, and I found no new blocking defect. You can fit encoders and launch P1 from this hash. Run the short smoke test below first, because nothing shows that `eval_p1` or `fit_encoders` has been run yet.

**How I checked:** I read the updated file in full, along with the solver, environment and manifest code it relies on, and compared the claims with the verify JSON. My own CPU script on the real data needed an approval that wasn't given. Runtime numbers below therefore come from your JSON.

## Hashes
| File | SHA256 | Status |
|---|---|---|
| `latent_subgoal_s65g.py` | `2130f430…7df4d` | matches your value |
| `part1_latent_verify_s65g.json` | `8239ab43…ad64b` | matches your value |
| `ac_mpc_core_s65f.py` | `97f72dd7…0b786` | unchanged since Pass 1 |
| `baselines_s65.py`, `eval_3protocols_s64.py`, `ablation_tiers_s65d.py`, 50-episode manifest | – | all unchanged since Pass 1 |

`results/stage65g/` contains no encoder checkpoints or P1 results, so the gate has held.

## Fixes
| Item | Result | Evidence |
|---|---|---|
| **P0-1** official score | **Fixed** | Every domain's environment supplies the official success and fraction keys. The PushT maximum covers all executed substeps against the environment's own goal. The subgoal score is renamed, and `final_x` is saved. |
| **P0-2** `dt=5` | **Fixed** | `rng.integers(1, 6)` includes 5. The audit shows 19.4–20.3% per horizon, and training asserts that all five appear. |
| **P1-1** overwriting | Fixed | The tag covers domains, budget and flags. Existing results raise an error before any compute. |
| **P1-2** encoder config and hashes | Mostly fixed | See caveat 4. |
| **P1-3** `source_ep` | Fixed | Every manifest builder writes it as an integer. |
| **P1-4** same-root calibration | Fixed | Candidates and goal come from one root. Realised spread is logged. |
| **P1-5** held-out `valw` | Fixed | No episode overlap in any of the 8 domains. |
| **P1-7** wording | Fixed | Object shift changes the encoding by 0.0; end-effector shift changes it by 1.598. |
| **P1-8** JEPA bypass | Fixed | Zero difference against the decoder path, for 2 models × 8 domains × 2 history lengths. This was CPU only. |
| **P1-9** timing | Mostly fixed | See caveat 5. |

The pairing is still fair. `phys_s65f` uses the same formula, solver settings and seeds as Stage 65f, and the new logging doesn't touch the random state.

## Before the full launch
1. **Run a smoke test.** `verify` never calls `eval_p1` or `fit_encoders`, so the P0-1 metric code has no recorded run. Use 1–2 episodes on PushT, one CausalWorld, one Fetch and one OGBench domain, with a separate `--tag`. Check the official fields, `final_x` and `source_ep`.
2. **Check `phys_s65f` against Stage 65f.** I found no Stage 65f 50-episode P1 results for seed 6501 to compare with. Run both evaluators on the same few episodes and confirm they agree, allowing for GPU nondeterminism.

## Non-blocking caveats
1. **"Balanced ~20% training weight" is only true of sampling.** The InfoNCE loss is also multiplied by `1/dt` (line 442), so the effective shares for `dt` 1 to 5 are about 44/22/15/11/9%. The distance loss is balanced. This is a valid design choice, but correct the docstring and the paper text.
2. **The validation correlations have limits.**
   - `crl` checkpoint selection uses temporal InfoNCE on all `val` roots, including `val_eval`. `val_eval` is therefore held out for the `valw` weights, but not for checkpoint selection.
   - JEPA calibration uses all `val` roots and different groups, so don't compare its correlations directly with the learned encoders'. The leakage note's "episode-disjoint" wording doesn't apply to it.
   - PushT has only 3 fitting and 4 evaluation trajectories.
   - The Spearman helper breaks ties by position, which can inflate scores when candidates repeat. Prefer Kendall.
3. **KL parity is still approximate.** Calibration groups mix states from blocks 0–5, while planning compares only end states. Report the realised spread for each arm.
4. **Some encoder settings can still slip through.**
   - The learning rate is rounded in the filename, so `2e-3` and `2.4e-3` share a name. Fitting the second would overwrite the first without `--force`, and the loader doesn't check the rate. The defaults are safe.
   - The P1 result filename omits encoder settings other than `latent_dim`. A clash raises an error unless `--force` is used.
5. **Timing is close, not exact.** The "goal encoding" time includes an extra `prepare_root` call in every arm, and that segment has no GPU synchronisation. Use `plan_ms_per_block_excl_ep0` for comparisons.
6. **Early endings aren't recorded.** An episode can stop early when the official task ends, which also cuts the subgoal window short. Add `n_blks_run` and the `term`/`trunc` flags to `ep_records`.
7. **The header docstring is out of date.** It still describes the `val` split as roots `0..127` and `128..255`, but the code splits by episode.

## Reporting requirements
- Use a paired bootstrap clustered by `source_ep`. The effective sample is **5** trajectories for PushT and **15** for each OGBench domain, not 50.
- Call the official metrics "10-block P1 window" scores, not benchmark results.
- Don't credit a `native_latent_term` gain to the metric alone, because that arm also removes the Ridge decoding error.
- Compare latent arms mainly with `phys_term`, since both score only the final state. `phys_s65f` also has a 0.15 weight on intermediate states.

This verdict covers Part 1 at the hashes above. Logging or docstring edits for caveats 1, 6 and 7 don't need another audit if you record the new hash. Changes to scoring, sampling, calibration or the solver do.

VERDICT: PASS_WITH_CAVEATS
