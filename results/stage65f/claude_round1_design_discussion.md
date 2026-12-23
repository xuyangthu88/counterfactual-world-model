# Round 1 review: AC-MPC audit, ICML-Oral blueprint, and B1 hidden-physics abduction

I read every file you listed plus the Stage 65f file being written right now (`b1_ablations_s65f.py`). Antigravity could not run because its MCP permission isn't granted. Every claim below is checked by me against the code unless I mark it **[verify]**.

## 0. Issues most likely capping your numbers today

| # | Issue | Where | Hits |
|---|---|---|---|
| 1 | Vanilla CEM starts at `mean=0, var=1`. In PushT and CW the action is an **absolute target**, so `a=0` means "send the pusher/fingertips to the arena centre". Noise is white per substep. | `stage65/eval_3protocols_s65.py:216-218` | P1 PushT, CW |
| 2 | P2 CEM round 0 samples `uniform[-1,1]` over all of 5×adim. `A^0` (Hold) is never a candidate. It returns the single best of 1024 noisy scores, so it picks whatever the model overrates most. | `eval_control_aligned_s65d.py:887, 905` | P2 CW below Hold, PushT |
| 3 | P1 always plans H=5, even at blocks 8 and 9 of a 10-block episode. The terminal cost lands after the episode ends, while StrictFin scores block 10. | `p1_p2_b1_eval_s65e.py:288-321` | EarlyStop/StrictFin gap |
| 4 | CW `A^0` = **measured** fingertip positions used as absolute targets. During a grasp, "hold" removes the squeeze force, so Hold means release. Keeping the previous command (zero-order hold, ZOH) is the actual "do nothing new". | `block_cf_cappo_simple_s65d.py:209-224` | CW Picking/Stacking2 in all protocols; drops after reaching |
| 5 | P3 MPPI returns the single best of about 512 sequences (`best_seq[0]`), with `sd0=0.45` raw noise on absolute CW targets. That is roughly ±20 cm of jitter between substeps, far outside the WM's training actions. | `:2088, :2160, :2173` | P3 everywhere |
| 6 | The critic uses polyak 0.01 with 600 offline steps, so only ~6 target time-constants. Value can propagate only a few blocks, while CW/OGB need 50–100. It has no time-to-go input, although every native metric depends on the final state. | `:1671, :2297`; `build_goal_state_features_torch` | P3 long-horizon domains |
| 7 | All native P3 scores (final success, final fraction, max coverage) depend on the terminal or best state. The controller instead maximises cumulative dense official reward. For CW that is dominated by the 750·Δd(EE,block) term. | `official_rewards_s62.py:160,182,212` | P3 CW, PushT |
| 8 | Training episodes are mostly collected by the policy. MPPI only explores every 4th episode after episode 16, so the WM barely shapes the data. | `:2361` | P3 |

---

# Part A

## Q1. What $A^0$ actually does (beyond renaming)

Correct: $\mathrm{softmax}((J_k-J_0)/\tau)=\mathrm{softmax}(J_k/\tau)$, and argmax and elite selection are also shift-invariant. One aside: the current CAPPO M-step uses $\sigma_d=\mathrm{RMS}(Q_k-Q_0)$ as a temperature. That is **not** shift-invariant, but it is an artefact (the anchor only sets the temperature), and it disappears with AC-MPC.

Seven mechanisms genuinely change the executed action:

| ID | Mechanism | Why it isn't renaming | Minimal ablation (seed 6501, same CRN seeds) |
|---|---|---|---|
| E1 | **δ-parameterisation** $a=\mathrm{clip}(A^0(x_t)+\delta)$ | Changes where the finite sampler looks. It is the identity in Fetch/OGB ($A^0=0$), so expect effects **only** in PushT and CW. Say this explicitly. | δ-param vs absolute init (μ=0 / dataset mean), same K and iterations. Run on P1 PushT/CW and P2 CW. |
| E2 | **Anchor candidates** δ=0, as both brake ($A^0$) and ZOH ($a_{t-1}$) | With output $=\arg\max\{\hat J(\mu),\hat J(\text{best}),\hat J(0)\}$ you get $\hat J(a_{exec})\ge\hat J(\text{anchor})$: in-model monotone improvement over Hold. | Anchor on vs off. |
| E3 | **KL-control prior** $-\tfrac{\lambda}{2}\sum_h\delta_h^\top\Sigma^{-1}\delta_h$ | This is MPPI's path-integral cost with passive policy $\mathcal N(A^0,\Sigma)$, so $A^0$ is the zero-control point. Set Σ = empirical block-increment covariance of the Stage 65 actions, so the same term doubles as a WM-support (out-of-distribution) penalty. | λ ∈ {0, λ*}. |
| E4 | **Calibrated gate** $\kappa_d$: execute δ* only if $\hat J(\delta^*)-\hat J(0)>\kappa_d$ | This is the only place the contrast value matters, because κ is an absolute threshold. | κ ∈ {0, κ_cal, ∞ = always Hold}. Plot success vs action-rate as α varies (a decision curve). |
| E5 | **Paired evaluation under one shared abduction** (same cache ξ_t, same CEM seeds/noise) | Errors common to both candidates cancel: Var(ê_Δ) < Var(ê_k)+Var(ê_0). **This is where L_cf training should pay off.** | Offline, no control runs needed. On val forks, measure ρ = Var(ê_Δ)/(Var(ê_k)+Var(ê_0)) and κ_d at fixed α for each WM. If B1's ρ and κ are smaller, B1 can act more often at the same risk. |
| E6 | **Hold-tail evaluation**: roll L extra blocks under ZOH after the H planned blocks | Scores what happens if I stop now (slides, drops, settling). Implement as repeating the last planned target (absolute spaces) or 0 (relative spaces), so it is one rollout. **Don't** use $A^0(x_t)$ for the tail. | L ∈ {0, L*} on FetchSlide, PushT, CW-pick. |
| E7 | **Feedback re-abduction (F1′)**, see Q3-P2 | Updates the latent ξ with observed counterfactual evidence. | F1′ vs factual retry vs shuffled-feedback control. |

## Q2a. Honest scope of $\kappa_d$

Recommended calibration is selection-aware: on val roots, run **the same planner**, then use sim restore to execute both δ* and Hold from the same state. Set $\kappa_d$ to the $(1-\alpha)$ quantile of $e=\Delta\hat J-\Delta J_{true}$.

Under exchangeability, split-conformal gives

$$P(\Delta J_{true}\le 0,\ \text{executed})\le P(e>\kappa_d)\le\alpha.$$

This is a **joint** bound. The conditional harm rate is $\le\alpha/P(\text{exec})$, which can be large when the gate rarely fires.

It is a predicted-gain safety filter, not a guarantee of true physical gain. Failure modes:

1. **Selection bias.** Calibrating on random action pairs under-covers, because argmax picks the candidates the model overestimates.
2. **Distribution shift.** Closed-loop test states and Exp-B physics break exchangeability, exactly where you would want the guarantee.
3. **The guarantee covers the H-block J only.** If $\Delta J_{true}$ uses $V$ at the true $s_H$, it calibrates the WM error only; critic error and final success are not covered.
4. It is marginal over states, not conditional on a given state.
5. Over T decisions, the chance of at least one harmful action is bounded only by Tα.
6. **Hold is assumed safe, and sometimes isn't:** CW brake = release, and objects keep moving.

## Q2b. Cleanest P3 objective with no finite-horizon shaping mismatch

Your diagnosis is right. With unshaped V:

$$\sum_{k<H}\gamma^k[r_k+\gamma\Phi_{k+1}-\Phi_k]+\gamma^HV=\sum\gamma^kr_k+\gamma^HV(s_H)+\gamma^H\Phi(s_H)-\Phi(s_0),$$

and the $\gamma^H\Phi(s_H)$ term double-counts.

**Recommendation: no shaping in J at all. Optimise the predicted final native score, and put Φ inside the critic.**

- Let $S_d(s)$ be the native per-state score: Fetch = success at d<5 cm, CW = fractional overlap, PushT = coverage, OGB = success. Use γ=1 and time-to-go τ.
- Then $\sum_{h<H}[S(\hat s_{h+1})-S(\hat s_h)]$ telescopes, so

$$J_{P3}(\delta)=W_\psi(\hat s_{t+H'+L'},\ \tau_t-H'-L') - \tfrac{\lambda}{2}\|\delta\|^2_{\Sigma^{-1}},\qquad H'=\min(H,\tau_t).$$

- The critic is $W(s,\tau)\approx\mathbb E[S(s_T)\mid s,\tau]$, with $W(s,0)\equiv S(s)$ hard-coded. For τ>0, $W_\psi=\Phi(s)+U_\psi(s,\tau)$, where $\Phi=\exp(-d_{\text{task}}(s)/\ell)\in(0,1]$ is on the same scale as S. Use twin U heads and take the min.
- TD target: $W(s_t,\tau)\leftarrow \bar W(s_{t+n},\tau-n)$, with $n=\min(3,\tau)$ and no intermediate rewards. Terminal-on-success states are absorbing: W = S. Time-limit truncation is just τ=0, never "done".
- Why this has zero mismatch: the same W is used in the TD targets and in the planner, and $U^*=W^*-\Phi$ is representable. Early in training (U≈0) the planner effectively maximises $\Phi(\hat s_H)$, which gives dense guidance. It then converges to the real objective.
- This also fixes issue 7 (cumulative vs terminal objective) and makes Ng et al. irrelevant. Report `official_return_mean` but don't optimise it. Give SAC-HER the same S/Φ so the comparison stays fair.

Concrete Φ per domain (distances in task units). Here $u=\widehat{g-p_{obj}}$ is the unit vector from object to goal, and $c$ is the fingertip centroid.

- **Push (Fetch, PushT, CW-push):** $d=\|p_{obj}-g\|+\beta\|p_{ee}-(p_{obj}-r\,u)\|$. The second term is the pre-push point.
- **Pick:** $d=\|p_{obj}-g\|+\beta\|c-p_{obj}\|+\beta_s\cdot$ finger spread.
- **Stack2 / OGB-double:** use the *nearest unsolved object*, with an additive offset per solved object so Φ stays a true potential.
- **FetchSlide:** use the rest-point extrapolation $p_{rest}=p+v\|v\|/(2a_f)$, with $a_f$ fitted on data.

## Q3. AC-MPC blueprint (MLP prior + MLP critic + one planner; no intent head, GAT or PPO)

### Shared spec for P1, P2 and P3

**Inputs to the prior and critic.** Only `build_goal_state_features_torch(x, pro, g)` plus τ. **No z, no graph.** This is required for Q4 attribution.

**Action coordinates** (2 knots per block at substeps 0 and 4, linear interpolation):

| Domain | Coordinates | Dims per block |
|---|---|---|
| Fetch / OGB | raw deltas | 8 / 10 |
| PushT | δ around $A^0$ | 4 |
| CW | centroid δ_c (3) + squeeze s (1), where finger target $i$ = $c_t+\delta_c+s\,\widehat{(c-p_i)}$; optional tangential residual σ=0.03 later | 8 (vs 45 today) |

**Candidates per iteration:**
- brake anchor + ZOH anchor
- the previous plan shifted by one block, with a zero/ZOH block appended
- 32 closed-loop prior rollouts: block by block, with imagined re-abduction by shifted history, exactly as `_eval_cf_candidates_q:1782-1786` already does
- 256 colored-noise samples (β=2 across knots)

**Iterations.** 5 iterations, top 10% elites, MPPI weights with η = elite std. σ0 (normalised): Fetch/OGB 0.5; PushT 0.12; CW centroid 0.12 (xy) / 0.2 (z); squeeze 0.1; σ_min = 0.02.

**Output.** $\arg\max\{\hat J(\mu),\hat J(\text{best elite}),\hat J(\text{anchors})\}$, then the κ_d gate.

**Prior.** Gaussian MLP over first-block knots. Offline: goal-conditioned BC with HER on Stage 65. Online: BC distillation of the executed MPC δ*. No PPO, no Q-gradient actor needed.

**Critic.** W as in Q2b, n=3, polyak 0.005, HER (future + final, ratio 0.8). Half of each batch is stratified on |Δp_obj| > ε. This replaces contact-energy prioritisation and stays model-agnostic, so it doesn't inject B1 into the critic.

### P1 (50 episodes, EarlyStop / StrictFin)

- **Shrinking horizon** $H_{eff}=\min(5,10-b)$. This is the main StrictFin fix.
- δ-param + anchors, so PushT/CW no longer start at the arena centre.
- ZOH anchor and tail for CW-pick/stack, so the object isn't dropped after reaching.
- Use soft $S=\exp(-d^2/2\,\text{tol}^2)$ plus the offline goal-conditioned W (shared across all WMs).
- Keep the aligned vanilla-CEM row for model comparison and add AC-MPC as the method row.

### P2 (1-shot, T16 retry, T17)

**Objective.** P2 success is a threshold (RMS<0.2), so maximise a **success probability**:

$$\hat P(a)=\frac1M\sum_m\mathbf 1[\mathrm{RMS}_{std}(\hat o(a)+\epsilon_m,g)<0.2].$$

The $\epsilon_m$ are val residuals, binned into two groups: predicted EE–OBJ contact vs not.
- Hold automatically wins when D_init<0.2 and the model is uncertain. This is how CW beats Hold: Hold's success is kept, and the controller only acts when $\hat P$ is reliably higher.
- On D_init≥0.2, Hold's $\hat P≈0$, so the controller always acts.
- Gate on $\hat P(\delta^*)-\hat P(0)>\kappa_d$.

**F1′ (T16).** After attempt m from root $x_t$, set

$$z^{(m)}=\mathrm{Abduct}\big([x_{t-1}\!\xrightarrow{a_{t-1}}\!x_t,\ x_t\!\xrightarrow{a^{(m)}}\!o^{(m)}]\big).$$

This keeps the trained window length of 2. Do cache surgery: replace only `z_kin, z_con` and recompute `prior_g`. Keep `h_kin0, h_con0, v_carry0, a_hist_last` from the true root.

Optional local residual (a Gaussian-process posterior mean that is exact at $a^{(m)}$):

$$\hat x'(a)=\hat x(a)+k_\ell(a,a^{(m)})\,[o^{(m)}-\hat x(a^{(m)})].$$

Fit ℓ on val forks from the decay of error correlation with action distance.

**T17** already re-abducts every step, so add only the planner changes.

### P3 (official_final_success and official_native_primary_score)

**Budget.** Equalise native env steps, not episodes. 128 episodes mean 6.4k steps on Fetch but 64k on CW-stack2.

| | Recommendation |
|---|---|
| Offline (identical across arms) | 20k critic + prior updates, batch 256, Stage 65 + HER (τ from `ep_step`) |
| Online | **50k native steps per domain** for single-seed validation (Fetch ≈1000 episodes, PushT ≈166, CW-push/pick ≈200, Stack2 / OGB-double ≈100). Scale to 200k for the final runs. |
| Collection | **All episodes by AC-MPC** (TD-MPC2-style), plus 10% prior-only episodes for diversity |
| Update-to-data ratio | 1 critic + 1 prior update per collected block, identical across arms |
| Eval | 64 episodes (n=32 gives ±8.8% binomial SE at p=0.5) |

**Starting horizons** (H planned blocks + L tail blocks):

| Domain | H + L | Tail type |
|---|---|---|
| FetchPush | 3 + 1 | — |
| FetchSlide | 2 + 6 | slide-out |
| OGB-Single / OGB-Double | 4 + 0 | — |
| PushT | 4 + 1 | — |
| CW-push | 4 + 1 | — |
| CW-pick | 4 + 2 | ZOH |
| CW-Stack2 | 5 + 2 | ZOH |

**Realistic expectations.** FetchPush, OGB-single and CW-push should climb substantially. OGB-Double, CW-Stack2 and PushT *success* (coverage>0.95) may stay low even with a strong model at ≤50k steps. Lead with the native score for PushT and CW, and don't promise "all 8 domains climb sharply" before seeing data.

### Pitfalls in `official_rewards_s62.py` and `semantic_hold_action_block_torch`

- **CW-Stack2 breaks the potential structure.** `torch.where(lower_ok(cur), r_stage2, r_stage1)` (line 212) chooses the stage from the *current* state only. A cycle s→s′→s across the 2 cm boundary earns $[\Phi_2(s')-\Phi_2(s)]+[\Phi_1(s)-\Phi_1(s')]\neq0$. That is a reward loop a WM planner can exploit. If you keep this reward anywhere, use $\Phi=\mathbf 1[\text{lower\_ok}](C+\Phi_2)+(1-\mathbf 1[\cdot])\Phi_1$.
- **CW dense reward ≠ native score.** It is dominated by 750·Δd_ee (line 160); overlap contributes only 0.2·frac per block.
- **OGB is sparse {0,1}** with done = r, so it gives no planning signal without Φ.
- **`jv_pen` uses the difference of `pro[10:19]`**, i.e. Δ joint velocity rather than joint velocity. **[verify]** against upstream CausalWorld.
- **The hold-tail anchor must not be $A^0(x_t)$.** Repeating $A^0(x_t)$ over the planned H blocks is a correct "brake at $x_t$" candidate, but a tail after H blocks needs ZOH of the plan, not "return to $x_t$".

## Q4. Sharpest single-seed protocol showing the counterfactual WM drives control

1. **Swap-the-model with frozen, model-free components.**
   - Train W and π **once** per domain from WM-free features, on offline data plus SAC-HER online data.
   - Freeze them. Change only the dynamics used by the identical planner: {B1, B1-NoDomEmb(+variants), ab_v92, fork_jepa_canon, lewm_canon, cf_jepa_canon (best mode and factual), prior-only, Hold, **oracle-sim**}.
   - Oracle-sim uses restore and is feasible for all of P2 and for the MuJoCo domains in P3.
   - Headline metric: **oracle-gap closed** = (J_WM − J_prior)/(J_oracle − J_prior).
   - Secondary: per-arm training (closed-loop realism).
2. **In-loop interventions on B1:**
   - $e^{con}:=0$ should collapse toward prior-only on contact tasks.
   - $z:=z_{donor}$ (another episode's latent) measures what abduction contributes to control.
   - Also: history off, κ ∈ {0, κ_cal}, anchors off.
3. **Feedback test (P2 T16):** F1′-z, F1′-local, both, factual retry, and shuffled feedback (another event's $o^{(m)}$) as the negative control.
4. **Hidden-physics control.** P2 retry on FetchPush and CW-push under Exp B gain_low and mass_high. This is where F1′ and abduction should pay off.
5. **Dose–response.** Offline paired-contrast error ε_Δ / κ_d (from E5) against control score, across all WMs **and** the B1 ablations (L4, SingleGRU, SimpleGate, NumericsMin). Report Spearman ρ.
6. **Statistics.** Same eval seeds and CEM seeds (common random numbers). McNemar exact test for success, paired bootstrap CIs, primary endpoints pre-registered. Single-seed WM results support "this checkpoint" claims only; you need 3 seeds for the paper.

---

# Part B: B1-NoDomEmb on Exp B v2

## First, the I_hist metric itself is confounded (fix this before changing the architecture)

- **`no_history` removes more than physics evidence.** It also removes `v_carry0`, the finite-difference velocity (`ablation_tiers_s65d.py:491`). It also removes `a_hist_last`, used as `a_prev` in the first substep (`:559`).
- **It is probably out-of-distribution input.** hv=[0,0,1] with zero actions is likely OOD for B1 **[verify]** how often Stage 65 training has partial histories. So Δ_hist includes Markov completion **and** OOD inflation. Both survive fresh disturbance, which explains Δ_fresh ≈ Δ_persistent.
- **Gain evidence enters only through z.** The commanded-action vs motion signal enters only `z_kin/z_con` via the GRU over `a_mean`. `h_kin0/h_con0` encode $x_{curr}$ + v_carry with no action.

Two clean tests that need no new data:
- **Latent swap:** $\Delta_z(c)=\mathrm{Err}(z\leftarrow z_{\text{ID twin, same seed}})-\mathrm{Err}(\text{own})$, keeping h, v_carry and a_prev. All conditions reuse the ID seeds. Then $I_z=\Delta_z^{pers}-\Delta_z^{fresh}$.
- **Frame-preserving action relabel:** replace the history $a_{cmd}$ by the exactly recomputed $a_{exec}$, using `_apply_action_intervention` with block-start states `ent_hist[0]`, `ent_hist[1]`. For fresh noise, replay the deterministic `rng_dist` draws.
- **Also report** a normalised effect: (Err_no − Err_full)/(Err_no − Err_ID). gain_high's +0.0086 is partly low effect size: 1.35×(0.85+noise) saturates at the clip.
- **Success criterion:** the improvement must come from Δ_pers going up with Δ_fresh roughly unchanged, not from Δ_fresh falling.

## (i) Contact-graph-aware abduction: necessary pathway, not sufficient on its own

The diagnosis is correct: `con_abduct_enc` is node-wise. Note that the EE also can't tell "gain" apart from "pushing a heavy object", so the message should feed EE con-nodes too (it does, through M_contact).

Review of the implementation already in `b1_ablations_s65f.py:545-567`:
- **Drop `a_src` (line 557).** It sends EE's commanded-action norm into OBJ's latent, which contradicts the "OBJ never reads action" invariant the same file enforces at :515. EE's observed `dx_src` already carries the impulse information.
- **The gate has no proximity prior and bias −0.5 (:282).** Every M_contact pair sends a message at σ ≈ 0.38, so far pairs dominate. Multiply by $\exp(-d^2/2r^2)$ (reuse `_rbf_prox`) or add an L1 term on the gate.
- **Add a zero-initialised output projection** so the pathway starts silent and the comparison against NoDomEmb is clean.
- **Identifiability caveat.** Stage 65 has **no within-domain mass/friction variation** (no randomisation in `collect_official_s65.py`). Domain identity is also still available through `attr` part geometry and the dom-indexed scale buffers. So (i) can improve contact-state (Markov) completion, but it **cannot learn to infer mass/friction**.
  - Positive I_hist on mass/friction needs a small domain-randomised supplement: 20–25% extra roots, mass/friction ∈ [0.8, 1.25], holding out the Exp B values. The physics worker already exists.
  - This is the one new dataset I'd justify, because otherwise any mass/friction effect is extrapolation from between-domain variation, and a reviewer will notice.

## (ii) Exact action relabeling: correct idea, but the current implementation is too narrow

**Exactness holds when all of these are true:**
- the observation doesn't contain commands (true here);
- the node map is linear (`official_envs_s57.py:156`, verified);
- relabeled commands stay within [-1, 1];
- the same g is applied to history **and** to all K branches;
- for PushT/CW, $a_0$ is recomputed from each block's own true start state: `ent_hist[0/1/2]`, and `ent_fut[k,h-1]` (which is in `BATCH_TRAIN_KEYS_S65`).

Problems in `_apply_persistent_gain_aug_s65f` (:1127-1172):
1. **It only covers Fetch/OGB (:1143),** so 2 of the 4 Exp B domains get no supervision. Add the affine relabel $a'=a_0+(a-a_0)/g$ for PushT/CW. Since $a'$ is a convex combination of $a_0$ and $a$, it is always in bounds for g≥1.
2. **`max_abs` includes the gripper channel,** which is about −1. For g<1, almost every Fetch sample is rejected, so training is skewed to g>1 and to small-command roots (a selection-bias shortcut). FetchPush/Slide use `block_gripper=True` **[verify]**: the gripper action is ignored physically, so exclude it from the check and leave it unchanged. That stays exact.
3. **Saturated coordinates** (a = ±1) allow any $a'\in[1/g,1]$ for g>1. Sampling from that range teaches saturation, which is what gain_high actually is.
4. **g ~ U[0.7, 1.35] contains the test value 1.35.** Train on [0.8, 1.25] and report 0.65/1.35 as extrapolation.
5. **Fresh noise is also exactly relabelable:** $a'=a-\epsilon$. Mix persistent g, persistent bias, and fresh ε so the model learns to tell the two apart. Otherwise it attributes any mismatch to persistent gain, and Δ_fresh may go negative, a bad reason for I_hist to rise. Two history transitions limit discrimination anyway; say so in the paper.
6. **Bundling.** `b1_no_dom_emb_phys_abd` (:123-129) changes three things at once: graph abduction, gain augmentation, and history drop. Run them separately. History drop (raise it to about 0.1) is actually good science: it removes the OOD-inflation part of Δ_hist. But it lowers Δ_hist in every condition, so ablate it on its own.

## Suggested single-seed run order for Part B

1. Latent-swap and relabel diagnostics on the existing B1 and B1-NoDomEmb checkpoints (no training).
2. NoDomEmb + history drop.
3. Step 2 + relabel mixture (with fixes 1–5).
4. Step 3 + graph abduction (with the fixes listed under (i)).
5. Only if mass/friction I_z stays near 0: the held-out domain-randomisation supplement.

Gate each step on Stage 65 ID PosEff R² within noise of B1-NoDomEmb.
