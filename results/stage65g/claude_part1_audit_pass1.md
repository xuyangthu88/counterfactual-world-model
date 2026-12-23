# Stage 65g Part 1 audit: FAIL, two small blocking fixes

The core paired design is sound: I found no test-goal leakage, the pairing is fair, and the JEPA bypass is correct. Two defects should be fixed before launch. One saves a wrong metric that can't be recovered from the saved results. The other means the learned encoders never train on pairs at the horizon P1 plans over. Neither fix invalidates existing work, because no encoder checkpoints or P1 results exist yet.

**How I checked:** I read the code and the existing JSON reports. My own CPU test scripts needed an approval that wasn't given, so I didn't run them. Statements about runtime behaviour come from the code or your verify JSON.

## Verified SHA256

| File | SHA256 |
|---|---|
| `whatif/stage65g/latent_subgoal_s65g.py` | `1eec0cdcdbbb32b6b0c9a18df94589a21c397d33e8be509139bbadcb5ad171b4` (matches) |
| `results/stage65g/part1_latent_verify_s65g.json` | `451b0f776da549145eaf858e44518fae0c6188defc07fa504db2d215ac9073b8` (matches) |
| `whatif/stage65f/ac_mpc_core_s65f.py` | `97f72dd7820d713d8661bf2ed510b3e0bb158099a9cdb014417ae0a92ad0b786` |
| `whatif/stage65/baselines_s65.py` | `5bd38bd8807f19789744ff54e2e4a69ad3431c0f733befb3795f24e4a5ea3419` |
| `whatif/stage64/eval_3protocols_s64.py` | `0fad7dfa3c8187d2136d467c07e7a7b689ebaeb17236853c59c8781f9caffe2c` |
| `whatif/stage65d/ablation_tiers_s65d.py` | `09043167a4d9693c2ea8a3b1e369f7353b3bbc05a3dc0cc4479d9ee5699e55c7` |
| `data/stage65e/manifest_fork25_50ep_s65e.pt` | `f79e3e1e66f7e9ef954ccf32c41a739c4547e9ed7e31fe6d55cc501758008a16` |

Stage 65f is untracked in git, so I can't prove "zero modifications". The hash above is the baseline to compare against from now on.

## P0 blockers

### P0-1: `official_final_score` is not the official score
- **Cause:** `latent_subgoal_s65g.py:695` and `:790` score against `ep['goal_blocks']`. Every manifest builder fills that field from the pose reached after the expert's 5 blocks, which is the **subgoal** (`collect_eval_manifests_s65.py:214-216, 271-273, 331-333`; `manifest_p1_50ep_s65e.py:89-91`).
- **Effect:** It sits next to `official_final_success`, which does use the environment's official goal, so the two "official" columns refer to different goals.
- **PushT:** It also uses only the last block's end state. The official metric is the maximum over substeps, already available as `info['official_substep_max_reward']`.
- **Why it blocks:** The final state and official goal aren't saved, so the correct score can't be recomputed after a run.

**Fix:**
- Read `info['official_frac_success']` for the official score. For PushT, track the episode maximum of `official_substep_max_reward`.
- If you want to keep the current number, rename it `subgoal_native_final_score`.
- State that these are official scores over a 10-block P1 window, not full benchmark results.
- Save the final `x` in `ep_records`.

### P0-2: learned encoders never train on 5-block pairs
- **Cause:** Line 351 uses `floor(rand * dt_max)`, clamped to at least 1. The largest step is therefore never drawn (except when `dt_max = 1`), and `dt = 5` has zero probability.

| Horizon `dt` | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Current (before validity fallback) | 71% | 16% | 9% | 4% | **0%** |
| Corrected | 46% | 26% | 16% | 9% | 4% |

- **Effect:** P1 goals are exactly 5 blocks from the root, and `crl` early stopping is scored on exactly that `t0→t5` pair. The 5-block state enters training only through the monotonic loss.
- **Why it blocks:** Every B1 latent arm depends on these encoders, so the bug could bias the answer to Question 1 against latent distance.

**Fix:** `dt = 1 + (rand * dt_max).long()`, clamped to `dt_max`. Then assert that all five horizons appear.

`native_latent_term`, `phys_term` and `phys_s65f` are not affected by P0-2.

## Checklist results

1. **Leakage: pass.**
   - Encoder fitting and JEPA calibration load only the Stage 65 `train` and `val` splits.
   - The manifest audit reports zero source-episode overlap in all 8 domains.
   - `crl` training and early stopping don't use `Phi_P1`. It is used later for the `val` weights and the scale `c_d`, so "zero `Phi_P1`" is true of the encoder, not the whole arm.

2. **Pairing: pass.**
   - The model, budget, horizon, hold-tail, per-block seeds and success tolerance are the same across arms.
   - `phys_s65f` uses the same scoring formula and solver settings as Stage 65f.
   - `pose=None` is safe: the solver reads poses only through the scorer or a prior policy, and no prior policy is passed.
   - Anchors skip the KL penalty in every arm. That is exact for Brake (zero knots) and a small shared advantage for ZOH.

3. **B1 finding: pass, but narrow the wording.**
   - Both node encoders mask object XY (`ablation_tiers_s65d.py:412, 462`). End-effector XY is not masked, so this is "blind to absolute object XY", not full translation invariance.
   - B1 still sees relative object positions through its edges.
   - Feature slots are correct for two-object domains and PushT `rot6`. Self-distance is exactly zero in your report, though on untrained encoders.

4. **JEPA bypass: pass.**
   - It calls the same rollout as the decoder path, with the same inputs and `hist_valid`.
   - Goal encoding has the right shape, mask and domain ID, and lies in the space the predictor was trained to match.

5. **Metrics: fail on P0-1.** Early success, strict final success and official success are computed correctly.

6. **File hygiene: weak.** See P1-1 and P1-2.

## P1 caveats

**Fix in the same patch**
1. **Result files can overwrite each other.** The filename omits `domains`, `kl_lambda`, `kappa_gate`, sample/elite/iteration counts, `latent_dim`, and the anchor, horizon and tail flags. Running domains on separate GPUs with the default tag would overwrite results. Reuse 65f's effective-tag approach, add domains and budget, and refuse to overwrite.
2. **A smoke-test encoder can be reused silently.** The checkpoint name omits `steps_per_dom`, `hid`, `batch_size` and `lr`, and the skip-if-exists path doesn't check them. Validate the config on load, and save encoder and model checkpoint hashes in each result.
3. **Episode records lack `source_ep`.** The 50 PushT episodes come from only **5** source trajectories, and each OGBench domain from **15**. Use a paired bootstrap clustered by source.

**Disclose or improve**

4. **KL parity is approximate.**
   - `c_d` matches average spread on synthetic groups, and at least 4 of every 16 candidates come from other roots. Real planning candidates are more local.
   - For JEPA, Fetch observations include the task goal, which can inflate those cross-root distances.
   - The impact should be small: the penalty is at most 0.01, and elite weights are normalised by score spread. Log the realised spread ratio, or calibrate on same-root candidates.
5. **`valw` correlations are in-sample.** The weights are fitted and scored on the same `val` groups.
6. **PushT selection is noisy.** Its `val` split has only 7 source trajectories.
7. **The latent goal differs from the success test.** It also matches velocity and end-effector state, while success checks only object pose. The JEPA comparison also changes two things at once: the metric and the removal of Ridge decoding error.
8. **The bypass check is circular.** `verify` compares `rollout_jepa_grouped_s65` with itself. Compare it with `decode_jepa_rollout_s65(...)['h_seq']`, including partial histories. Its JEPA calibration also covers only 3 of 8 domains.
9. **Timing is not a clean comparison.** `plan_ms_per_block` excludes goal encoding, includes warm-up, and adds a CPU round trip to the native arm. Encoder parameters and fit time cover all 8 domains even when only some are run.

## To clear the gate
Fix P0-1 and P0-2, preferably with P1-1 to P1-3, then rerun `verify` and send the new hashes. The re-audit can be limited to the diff. Don't fit encoders or launch P1 control runs from the current hash.

VERDICT: FAIL
