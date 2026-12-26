"""Stage 65l Workstream 2 Core: Fixed & Optimized Unified GMM-CEM Controller (`clean_ac_mpc_v2_s65l.py`).

Directly resolves all controller bugs & limitations identified in the Stage 65i audit:
  1. **Unified Candidate & Anchor Scoring Consistency**:
       Every candidate (Brake anchor, ZOH anchor, GMM component means, prior candidates, random samples,
       final distribution means) is evaluated by the EXACT SAME objective:
           J(A) = S(rollout(A)) - R(A; A_reg)
       where R(A; A_reg) is computed directly in the UNIFIED decoded official action trajectory space
       `[-1, 1]^{H_eff x 5 x d_a}` (blocks 0..H_eff-1) so 4-DoF, 9-DoF native, 4+9 residual, Brake,
       and ZOH anchors are strictly comparable on the exact same physical metric!
  2. **Strict Prediction Horizon Within Training Coverage (`H_eff + L_eff <= H_train = 5`)**:
       Enforces `max_rollout_blocks = 5` universally via runtime assertion so the world model NEVER
       extrapolates beyond its 5-block (25-substep) training horizon!
  3. **Warm-Start Keeps Primary Component; Weak Policy Prior Provides Only Partial Candidates**:
       In K-component GMM-CEM (K=3):
         - Component 0 (highest weight 0.50, sharpest std 0.75*sigma0) ALWAYS tracks the shifted warm-start
           trajectory whenever valid (and zero/brake at step 0), NEVER hijacked by a weak prior!
         - Components 1 & 2 are guaranteed distinct contrasting/broad exploration modes (zero duplicate centers!).
         - Weak policy prior contributes ONLY a small fixed fraction of iteration-0 candidates (`n_prior_rollouts=16`
           out of `128`), evaluated through the exact same world model + unified objective!
  4. **Separated Sampling Center & Regularization Center**:
       `sampling_center_mode` (default `'warm'`) and `reg_center_mode` (default `'brake'`) are completely
       decoupled so GMM-CEM can keep optimizing smoothly across MPC steps without being dragged back to
       a weak policy prior!
"""
from dataclasses import asdict, dataclass
import math
from typing import Callable, Optional

import torch

from whatif.stage60.causal_mppi_diff_s60 import sample_beta_colored_noise
from whatif.stage65d.eval_control_aligned_s65d import select_finite_elites_s65d


@dataclass
class CleanACMPCConfigV2:
    """Explicit, self-documenting config for the fixed unified GMM-CEM controller."""

    # Planning horizon & hold-tail, strictly capped by `max_rollout_blocks` (WM training coverage = 5!)
    horizon: int = 4
    tail_blocks: int = 1
    max_rollout_blocks: int = 5

    # Exact budget parity across all schemes
    num_samples: int = 128
    num_elites: int = 16
    n_iters: int = 4
    beta: float = 2.0

    # Explicit Brake & ZOH anchor arbitration (evaluated with the EXACT SAME unified J = S - R!)
    use_anchors: bool = True
    kappa_gate: float = 0.0

    # Separated Sampling Center vs Regularization Center!
    sampling_center_mode: str = 'warm'   # 'warm' | 'zero' | 'prior_mean'
    reg_center_mode: str = 'brake'       # 'brake' | 'zoh' | 'warm' | 'prior_mean' | 'none'
    reg_lambda: float = 0.02

    # Weak policy prior provides ONLY partial candidates on iteration 0
    n_prior_rollouts: int = 16

    # Best multi-modal optimizer: GMM-CEM (K=3 diagonal Gaussian components with soft-EM refit)
    sampler_mode: str = 'gmm_cem'        # 'gmm_cem' | 'mppi'
    gmm_components: int = 3
    gmm_min_weight: float = 0.10
    gmm_resp_temp: float = 0.50
    ema_alpha: float = 0.75
    min_std: float = 0.02
    max_std: float = 0.85

    def to_dict(self) -> dict:
        return asdict(self)


TRAIN_HORIZON_CAP_S65L = 5


def compute_effective_horizon_s65l(
    h_base: int,
    l_base: int,
    tau_rem: int,
    max_rollout_blocks: int = TRAIN_HORIZON_CAP_S65L,
):
    """Hard-locked horizon cap: `h_eff + l_eff <= min(5, max_rollout_blocks, tau_rem)` (WM training coverage = 5)."""
    cap = min(TRAIN_HORIZON_CAP_S65L, int(max_rollout_blocks), int(tau_rem))
    h_eff = min(int(h_base), cap)
    l_eff = min(int(l_base), max(0, cap - h_eff))
    assert h_eff >= 1 and l_eff >= 0 and (h_eff + l_eff) <= min(TRAIN_HORIZON_CAP_S65L, int(max_rollout_blocks)), (
        f'Horizon violation: h_eff={h_eff}, l_eff={l_eff}, hard_cap={TRAIN_HORIZON_CAP_S65L}, max={max_rollout_blocks}'
    )
    return h_eff, l_eff


def _compute_unified_action_reg(
    actions_seq: torch.Tensor,         # (P, H_eff + L_eff, 5, adim)
    h_eff: int,
    reg_ref_actions: Optional[torch.Tensor],  # (1, H_eff, 5, adim) or None
    reg_lambda: float,
) -> torch.Tensor:
    """Unified quadratic trust-region regularization computed directly in decoded official action space `[-1, 1]`.

    Comparing ALL candidates (Brake, ZOH, 4-DoF, 9-DoF, 4+9 residual, prior, random) in the exact same
    official action coordinate space eliminates BOTH anchor/candidate asymmetry AND codec-dimension bias!
    """
    if float(reg_lambda) <= 0.0 or reg_ref_actions is None:
        return torch.zeros((actions_seq.shape[0],), device=actions_seq.device, dtype=torch.float32)
    a_plan = actions_seq[:, :int(h_eff)].float()
    a_ref = reg_ref_actions[:, :int(h_eff)].to(device=a_plan.device, dtype=torch.float32)
    return 0.5 * float(reg_lambda) * (a_plan - a_ref).pow(2).mean(dim=(1, 2, 3))


def _init_gmm_components_v2(
    k_comp: int,
    h_len: int,
    codec,
    sigma0: torch.Tensor,               # (n_knots, knot_dim)
    warm_knots: Optional[torch.Tensor],
    prior_mean_knots: Optional[torch.Tensor],
    sampling_center_mode: str,
    dev: torch.device,
):
    """Initialize K strictly distinct diagonal Gaussian components with warm-start ALWAYS retaining Component 0
    when `sampling_center_mode == 'warm'` (weak prior NEVER displaces the primary component!)."""
    zero_k = torch.zeros((h_len, codec.n_knots, codec.knot_dim), device=dev, dtype=torch.float32)
    base_sd = sigma0[None].expand(h_len, -1, -1).clone()

    has_warm = (warm_knots is not None and tuple(warm_knots.shape) == (h_len, codec.n_knots, codec.knot_dim))
    has_prior = (prior_mean_knots is not None and tuple(prior_mean_knots.shape) == (h_len, codec.n_knots, codec.knot_dim))

    def _is_distinct(cand: torch.Tensor, existing: list, min_linf: float = 1e-3) -> bool:
        return all(float((cand - e).abs().max().item()) > min_linf for e in existing)

    means = []
    stds = []

    # Component 0: Primary exploitation mode (warm-start keeps primary component under default 'warm'!)
    if sampling_center_mode == 'warm':
        m0 = warm_knots.clone() if has_warm else zero_k.clone()
    elif sampling_center_mode == 'prior_mean' and has_prior:
        m0 = prior_mean_knots.clone()
    else:
        m0 = zero_k.clone()
    means.append(m0.clamp(-1.0, 1.0))
    stds.append((0.75 * base_sd).clamp(0.02, 0.85))

    if k_comp == 1:
        return torch.ones((1,), device=dev, dtype=torch.float32), torch.stack(means, dim=0), torch.stack(stds, dim=0)

    # Component 1: Contrasting neutral/directional mode (strictly distinct from Component 0!)
    cand1_list = []
    if sampling_center_mode == 'prior_mean' and has_warm:
        cand1_list.append(warm_knots.clone())
    cand1_list.extend([
        zero_k.clone(),
        (m0 + 0.35 * base_sd).clamp(-1.0, 1.0),
        (m0 - 0.35 * base_sd).clamp(-1.0, 1.0),
    ])
    m1 = cand1_list[-1]
    for c1 in cand1_list:
        if _is_distinct(c1, means):
            m1 = c1
            break
    means.append(m1.clamp(-1.0, 1.0))
    stds.append(base_sd.clamp(0.02, 0.85))

    # Component 2+: Broad multi-modal exploration modes (guaranteed distinct from existing means!)
    for ci in range(2, k_comp):
        sign = -1.0 if (ci % 2 == 0) else 1.0
        probe_list = [
            (-0.5 * m0).clamp(-1.0, 1.0),
            (sign * 0.35 * base_sd).clamp(-1.0, 1.0),
            (-sign * 0.35 * base_sd).clamp(-1.0, 1.0),
            (m0 + sign * 0.50 * base_sd).clamp(-1.0, 1.0),
        ]
        mc = probe_list[-1]
        for pc in probe_list:
            if _is_distinct(pc, means):
                mc = pc
                break
        means.append(mc.clamp(-1.0, 1.0))
        stds.append((1.25 * base_sd).clamp(0.02, 0.85))

    w_raw = torch.tensor(
        [0.50, 0.28] + [0.22 / max(1, k_comp - 2)] * max(0, k_comp - 2),
        device=dev, dtype=torch.float32,
    )[:k_comp]
    weights = w_raw / w_raw.sum()
    return weights, torch.stack(means, dim=0), torch.stack(stds, dim=0)


@torch.no_grad()
def solve_clean_ac_mpc_v2(
    adapter,
    codec,
    r_ctx: dict,
    score_rollout_fn: Callable,
    cfg: CleanACMPCConfigV2,
    warm_knots: Optional[torch.Tensor] = None,
    prev_action_end: Optional[torch.Tensor] = None,
    prior_knots_override: Optional[torch.Tensor] = None,
    prior_policy=None,
    prior_codec=None,
    goal_blocks_t: Optional[torch.Tensor] = None,
    tau_blocks: int = 5,
    cf_mode: Optional[str] = None,
    seed: int = 0,
) -> dict:
    """Fixed Unified GMM-CEM Controller with:
      - Identical unified objective `J(A) = S(rollout(A)) - R(A; A_reg)` across ALL candidates & anchors,
      - Hard horizon coverage lock `H_eff >= 1, L_eff >= 0, H_eff + L_eff <= min(5, max_rollout_blocks)`,
      - Warm-start retaining primary GMM component & weak prior providing only partial iter-0 candidates,
      - Separated `sampling_center_mode` and `reg_center_mode`,
      - Unified `prior_codec` & `codec` interface for direct `prior_policy` rollouts.
    """
    dev = adapter.dev
    torch.manual_seed(int(seed))
    h_len = int(cfg.horizon)
    l_tail = int(cfg.tail_blocks)
    hard_cap = min(TRAIN_HORIZON_CAP_S65L, int(cfg.max_rollout_blocks))
    assert h_len >= 1 and l_tail >= 0 and (h_len + l_tail) <= hard_cap, (
        f'Rollout horizon H={h_len}, L={l_tail} (H+L={h_len + l_tail}) exceeds hard training coverage cap={hard_cap} '
        f'(TRAIN_HORIZON_CAP_S65L={TRAIN_HORIZON_CAP_S65L}, cfg.max_rollout_blocks={cfg.max_rollout_blocks})!'
    )

    x0 = r_ctx['x0'][0]
    brake_pt = codec.anchor_point_from_state(x0)
    has_zoh = (prev_action_end is not None) and codec.is_abs
    zoh_pt = prev_action_end.to(dev, dtype=torch.float32) if has_zoh else brake_pt

    # 1. Explicit physical Brake & ZOH anchor sequences in official action coordinates [-1, 1]
    a_brake_seq = codec.make_explicit_anchor_seq(x0[None], h_len + l_tail, a_anchor_pt=None)
    a_zoh_seq = codec.make_explicit_anchor_seq(x0[None], h_len + l_tail, a_anchor_pt=zoh_pt[None]) if has_zoh else a_brake_seq
    a_brake_blk0 = a_brake_seq[0, 0]
    a_zoh_blk0 = a_zoh_seq[0, 0]

    # 2. Optional weak policy prior candidates (strictly partial iter-0 proposals, NEVER overriding Comp 0!)
    prior_knots = None
    prior_mean_knots = None
    if prior_knots_override is not None and int(prior_knots_override.shape[0]) > 0:
        prior_knots = prior_knots_override.to(dev, dtype=torch.float32).clamp(-1.0, 1.0)
        prior_mean_knots = prior_knots[0].detach().clone()
    elif prior_policy is not None and goal_blocks_t is not None and int(cfg.n_prior_rollouts) > 0:
        p_codec = prior_codec if prior_codec is not None else codec
        prior_knots = adapter.rollout_closed_loop_prior_knots(
            r_ctx, p_codec, codec, prior_policy, goal_blocks_t, h_len, tau_blocks,
            n_rollouts=int(cfg.n_prior_rollouts), a_anchor_pt=brake_pt,
        )
        prior_mean_knots = prior_knots[0].detach().clone()

    warm_valid = (warm_knots is not None and tuple(warm_knots.shape) == (h_len, codec.n_knots, codec.knot_dim))
    warm_t = warm_knots.to(dev, dtype=torch.float32).clone() if warm_valid else None

    # 3. Resolve Regularization Center `A_reg` in unified official action space (strictly separate from sampling center!)
    if cfg.reg_center_mode == 'none' or float(cfg.reg_lambda) <= 0.0:
        reg_ref_actions = None
    elif cfg.reg_center_mode == 'brake':
        reg_ref_actions = a_brake_seq[:, :h_len]
    elif cfg.reg_center_mode == 'zoh':
        reg_ref_actions = a_zoh_seq[:, :h_len] if has_zoh else a_brake_seq[:, :h_len]
    elif cfg.reg_center_mode == 'warm':
        if warm_t is not None:
            reg_ref_actions = codec.decode_knots(warm_t[None], x0[None], a_anchor_pt=brake_pt[None], tail_blocks=0)
        else:
            reg_ref_actions = a_brake_seq[:, :h_len]
    elif cfg.reg_center_mode == 'prior_mean':
        if prior_mean_knots is not None:
            reg_ref_actions = codec.decode_knots(prior_mean_knots[None], x0[None], a_anchor_pt=brake_pt[None], tail_blocks=0)
        else:
            reg_ref_actions = a_brake_seq[:, :h_len]
    else:
        raise ValueError(f'Unknown reg_center_mode={cfg.reg_center_mode!r}')

    def _eval_unified(out_r: dict, acts: torch.Tensor, knots_or_none: Optional[torch.Tensor]):
        s_phys = score_rollout_fn(out_r, acts, knots_or_none).float()
        reg_c = _compute_unified_action_reg(acts, h_len, reg_ref_actions, cfg.reg_lambda)
        return s_phys - reg_c, s_phys, reg_c

    # 4. Evaluate Brake & ZOH anchors using the EXACT SAME unified objective `J = S - R`!
    j_brake, s_brake, r_brake = -float('inf'), -float('inf'), 0.0
    j_zoh, s_zoh, r_zoh = -float('inf'), -float('inf'), 0.0
    if cfg.use_anchors:
        anc_acts = torch.cat([a_brake_seq, a_zoh_seq], dim=0) if has_zoh else a_brake_seq
        out_anc = adapter.rollout_candidates(r_ctx, anc_acts, cf_mode=cf_mode)
        j_anc_v, s_anc_v, r_anc_v = _eval_unified(out_anc, anc_acts, None)
        if math.isfinite(float(j_anc_v[0].item())):
            j_brake = float(j_anc_v[0].item())
            s_brake = float(s_anc_v[0].item())
            r_brake = float(r_anc_v[0].item())
        if has_zoh and math.isfinite(float(j_anc_v[1].item())):
            j_zoh = float(j_anc_v[1].item())
            s_zoh = float(s_anc_v[1].item())
            r_zoh = float(r_anc_v[1].item())
        else:
            j_zoh, s_zoh, r_zoh = j_brake, s_brake, r_brake

    sigma0 = codec.default_sigma0(dev)
    best_j = -float('inf')
    best_s = -float('inf')
    best_r = 0.0
    best_knots = torch.zeros((h_len, codec.n_knots, codec.knot_dim), device=dev, dtype=torch.float32)
    best_a_blk0 = None

    # 5. Trajectory Optimization (GMM-CEM default; MPPI optional)
    if cfg.sampler_mode == 'gmm_cem':
        k_comp = max(1, int(cfg.gmm_components))
        g_weights, g_means, g_stds = _init_gmm_components_v2(
            k_comp, h_len, codec, sigma0, warm_t, prior_mean_knots, cfg.sampling_center_mode, dev,
        )
        best_knots = g_means[0].clone()
        dim_flat = float(h_len * codec.n_knots * codec.knot_dim)

        for it in range(int(cfg.n_iters)):
            fixed_knots = [g_means.clamp(-1.0, 1.0)]
            fixed_actions = [codec.decode_knots(fixed_knots[0], x0[None], a_anchor_pt=brake_pt[None], tail_blocks=l_tail)]
            n_fixed = k_comp

            # Weak policy prior provides ONLY partial candidates on iteration 0 (respecting exact total budget!)
            if it == 0 and prior_knots is not None:
                max_p = max(0, min(int(cfg.n_prior_rollouts), int(cfg.num_samples) - n_fixed - 4 * k_comp))
                if max_p > 0:
                    pk_use = prior_knots[:max_p]
                    fixed_knots.append(pk_use)
                    fixed_actions.append(codec.decode_knots(pk_use, x0[None], a_anchor_pt=brake_pt[None], tail_blocks=l_tail))
                    n_fixed += int(pk_use.shape[0])

            n_rand = max(4 * k_comp, int(cfg.num_samples) - n_fixed)
            counts = [max(4, int(round(float(g_weights[m].item()) * n_rand))) for m in range(k_comp)]
            diff_c = n_rand - sum(counts)
            top_m = int(torch.argmax(g_weights).item())
            counts[top_m] = max(4, counts[top_m] + diff_c)

            rand_list = []
            for m, cnt_m in enumerate(counts):
                noise_m = sample_beta_colored_noise(
                    1, cnt_m, h_len * codec.n_knots, codec.knot_dim, beta=float(cfg.beta), device=dev,
                ).reshape(cnt_m, h_len, codec.n_knots, codec.knot_dim)
                rand_list.append((g_means[m:m + 1] + g_stds[m:m + 1] * noise_m).clamp(-1.0, 1.0))
            k_rand = torch.cat(rand_list, dim=0)
            a_rand = codec.decode_knots(k_rand, x0[None], a_anchor_pt=brake_pt[None], tail_blocks=l_tail)

            all_knots = torch.cat(fixed_knots + [k_rand], dim=0)
            all_actions = torch.cat(fixed_actions + [a_rand], dim=0)

            out = adapter.rollout_candidates(r_ctx, all_actions, cf_mode=cf_mode)
            j_tot, s_tot, r_tot = _eval_unified(out, all_actions, all_knots)

            el_vals, el_idx, n_fin = select_finite_elites_s65d(j_tot, int(cfg.num_elites), largest=True)
            if n_fin == 0:
                continue

            top_v = float(el_vals[0].item())
            top_i = int(el_idx[0].item())
            if top_v > best_j:
                best_j = top_v
                best_s = float(s_tot[top_i].item())
                best_r = float(r_tot[top_i].item())
                best_knots = all_knots[top_i].clone()
                best_a_blk0 = all_actions[top_i, 0].clone()

            # Dimension-normalized Soft-EM refit over top-E elites
            el_knots = all_knots[el_idx]
            tau_w = max(1e-3, float(el_vals.std(unbiased=False).item()) if int(el_vals.numel()) > 1 else 1e-3)
            w_el = ((el_vals - el_vals.max()) / tau_w).softmax(dim=0)

            diff_em = el_knots[:, None] - g_means[None, :]
            sd_safe = g_stds[None, :].clamp_min(cfg.min_std)
            nll_dim = 0.5 * ((diff_em / sd_safe).pow(2) + 2.0 * sd_safe.log()).sum(dim=(2, 3, 4)) / dim_flat
            log_r = torch.log(g_weights.clamp_min(1e-6))[None, :] - nll_dim
            resp = (log_r / max(0.05, float(cfg.gmm_resp_temp))).softmax(dim=1)

            rw = w_el[:, None] * resp
            mass_k = rw.sum(dim=0)

            w_new = (1.0 - cfg.ema_alpha) * g_weights + cfg.ema_alpha * mass_k
            w_new = w_new.clamp_min(float(cfg.gmm_min_weight))
            g_weights = w_new / w_new.sum()

            active_m = mass_k > 1e-4
            if active_m.any():
                rw_norm = rw / mass_k.clamp_min(1e-6)[None, :]
                mu_em = (rw_norm[:, :, None, None, None] * el_knots[:, None]).sum(dim=0)
                var_em = (rw_norm[:, :, None, None, None] * (el_knots[:, None] - mu_em[None, :]).pow(2)).sum(dim=0)
                sd_em = (var_em + 1e-4).sqrt().clamp(cfg.min_std, cfg.max_std)
                mask_4d = active_m[:, None, None, None]
                g_means = torch.where(mask_4d, (1.0 - cfg.ema_alpha) * g_means + cfg.ema_alpha * mu_em, g_means)
                g_stds = torch.where(mask_4d, (1.0 - cfg.ema_alpha) * g_stds + cfg.ema_alpha * sd_em, g_stds)

            # Maintain pairwise component distinctness after refit so secondary exploration modes never collapse!
            if k_comp > 1:
                base_sd_ref = sigma0[None].expand(h_len, -1, -1)
                for ci in range(1, k_comp):
                    collapsed = any(
                        float((g_means[ci] - g_means[cj]).abs().max().item()) <= 1e-3
                        for cj in range(ci)
                    )
                    if collapsed:
                        sign = -1.0 if (ci % 2 == 0) else 1.0
                        probes = [
                            (g_means[0] + sign * 0.35 * base_sd_ref).clamp(-1.0, 1.0),
                            (g_means[0] - sign * 0.35 * base_sd_ref).clamp(-1.0, 1.0),
                            (-0.5 * g_means[0]).clamp(-1.0, 1.0),
                        ]
                        for pr in probes:
                            if all(float((pr - g_means[cj]).abs().max().item()) > 1e-3 for cj in range(ci)):
                                g_means[ci] = pr
                                g_stds[ci] = base_sd_ref.clamp(cfg.min_std, cfg.max_std)
                                break

        k_fin_cands = g_means.clamp(-1.0, 1.0)
        gmm_entropy = float(-(g_weights * g_weights.clamp_min(1e-8).log()).sum().item())

    elif cfg.sampler_mode == 'mppi':
        if cfg.sampling_center_mode == 'warm' and warm_t is not None:
            cur_mean = warm_t.clone()
        elif cfg.sampling_center_mode == 'prior_mean' and prior_mean_knots is not None:
            cur_mean = prior_mean_knots.clone()
        else:
            cur_mean = torch.zeros((h_len, codec.n_knots, codec.knot_dim), device=dev, dtype=torch.float32)
        cur_std = sigma0[None].expand(h_len, -1, -1).clone()
        best_knots = cur_mean.clone()

        for it in range(int(cfg.n_iters)):
            fixed_knots = [cur_mean[None].clamp(-1.0, 1.0)]
            fixed_actions = [codec.decode_knots(fixed_knots[0], x0[None], a_anchor_pt=brake_pt[None], tail_blocks=l_tail)]
            n_fixed = 1
            if it == 0 and prior_knots is not None:
                max_p = max(0, min(int(cfg.n_prior_rollouts), int(cfg.num_samples) - n_fixed - 8))
                if max_p > 0:
                    pk_use = prior_knots[:max_p]
                    fixed_knots.append(pk_use)
                    fixed_actions.append(codec.decode_knots(pk_use, x0[None], a_anchor_pt=brake_pt[None], tail_blocks=l_tail))
                    n_fixed += int(pk_use.shape[0])

            n_rand = max(8, int(cfg.num_samples) - n_fixed)
            noise = sample_beta_colored_noise(
                1, n_rand, h_len * codec.n_knots, codec.knot_dim, beta=float(cfg.beta), device=dev,
            ).reshape(n_rand, h_len, codec.n_knots, codec.knot_dim)
            k_rand = (cur_mean[None] + cur_std[None] * noise).clamp(-1.0, 1.0)
            a_rand = codec.decode_knots(k_rand, x0[None], a_anchor_pt=brake_pt[None], tail_blocks=l_tail)
            all_knots = torch.cat(fixed_knots + [k_rand], dim=0)
            all_actions = torch.cat(fixed_actions + [a_rand], dim=0)

            out = adapter.rollout_candidates(r_ctx, all_actions, cf_mode=cf_mode)
            j_tot, s_tot, r_tot = _eval_unified(out, all_actions, all_knots)
            el_vals, el_idx, n_fin = select_finite_elites_s65d(j_tot, int(cfg.num_elites), largest=True)
            if n_fin == 0:
                continue
            top_v = float(el_vals[0].item())
            top_i = int(el_idx[0].item())
            if top_v > best_j:
                best_j = top_v
                best_s = float(s_tot[top_i].item())
                best_r = float(r_tot[top_i].item())
                best_knots = all_knots[top_i].clone()
                best_a_blk0 = all_actions[top_i, 0].clone()
            el_knots = all_knots[el_idx]
            tau_w = max(1e-3, float(el_vals.std(unbiased=False).item()) if int(el_vals.numel()) > 1 else 1e-3)
            w = ((el_vals - el_vals.max()) / tau_w).softmax(dim=0)
            n_mu = (w[:, None, None, None] * el_knots).sum(dim=0)
            n_sd = ((w[:, None, None, None] * (el_knots - n_mu[None]).pow(2)).sum(dim=0) + 1e-4).sqrt().clamp(cfg.min_std, cfg.max_std)
            cur_mean = (1.0 - cfg.ema_alpha) * cur_mean + cfg.ema_alpha * n_mu
            cur_std = (1.0 - cfg.ema_alpha) * cur_std + cfg.ema_alpha * n_sd

        k_fin_cands = cur_mean[None].clamp(-1.0, 1.0)
        gmm_entropy = 0.0
    else:
        raise ValueError(f'Unknown sampler_mode={cfg.sampler_mode!r}')

    # 6. Final evaluation of final component mean(s) under the EXACT SAME unified J = S - R
    if best_a_blk0 is None:
        best_a_blk0 = a_brake_blk0.clone()

    a_fin_cands = codec.decode_knots(k_fin_cands, x0[None], a_anchor_pt=brake_pt[None], tail_blocks=l_tail)
    out_fin = adapter.rollout_candidates(r_ctx, a_fin_cands, cf_mode=cf_mode)
    j_fin_v, s_fin_v, r_fin_v = _eval_unified(out_fin, a_fin_cands, k_fin_cands)
    for ci in range(int(j_fin_v.shape[0])):
        jv = float(j_fin_v[ci].item())
        if math.isfinite(jv) and jv > best_j:
            best_j = jv
            best_s = float(s_fin_v[ci].item())
            best_r = float(r_fin_v[ci].item())
            best_knots = k_fin_cands[ci].clone()
            best_a_blk0 = a_fin_cands[ci, 0].clone()

    # 7. Symmetric anchor arbitration using the EXACT SAME unified objective `J = S - R`!
    if cfg.use_anchors:
        if has_zoh and j_zoh > j_brake:
            j_anchor, s_anchor, r_anchor = j_zoh, s_zoh, r_zoh
            a_anchor_blk0 = a_zoh_blk0
            anchor_kind = 'zoh'
        else:
            j_anchor, s_anchor, r_anchor = j_brake, s_brake, r_brake
            a_anchor_blk0 = a_brake_blk0
            anchor_kind = 'brake'
    else:
        j_anchor, s_anchor, r_anchor = -float('inf'), -float('inf'), 0.0
        a_anchor_blk0 = a_brake_blk0
        anchor_kind = 'none'

    delta_j = float(best_j - j_anchor) if (math.isfinite(best_j) and math.isfinite(j_anchor)) else float('inf')

    executed_anchor = False
    if cfg.use_anchors and (not math.isfinite(best_j) or delta_j <= float(cfg.kappa_gate)):
        a_exec = a_anchor_blk0
        executed_anchor = True
    else:
        a_exec = best_a_blk0

    a_exec_clamped = a_exec.clamp(-1.0, 1.0)
    return dict(
        a_exec=a_exec_clamped,
        a_exec_end_undithered=codec.undither_block_end(a_exec_clamped),
        best_knots=best_knots,
        executed_anchor=executed_anchor,
        anchor_kind=(anchor_kind if executed_anchor else 'active'),
        delta_j_best=delta_j,
        j_best=float(best_j),
        s_phys_best=float(best_s),
        reg_cost_best=float(best_r),
        j_anchor=float(j_anchor),
        s_phys_anchor=float(s_anchor),
        reg_cost_anchor=float(r_anchor),
        j_brake=float(j_brake),
        j_zoh=float(j_zoh),
        reg_cost_brake=float(r_brake),
        reg_cost_zoh=float(r_zoh),
        gmm_entropy=gmm_entropy,
        h_eff=h_len,
        l_eff=l_tail,
        total_rollout_blocks=(h_len + l_tail),
    )
