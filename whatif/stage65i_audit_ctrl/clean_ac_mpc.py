"""Clean, Modular, Standalone Unified AC-MPC Controller (Stage 65i).

Design goal:
  Provide ONE crystal-clear, minimal, self-contained controller implementation unifying:
    - E1: 2-knot cumulative delta action codec around physical reference anchor A^0(x_t)
          (+ CausalWorld 4D centroid/squeeze parameterization)
    - E2: Explicit Brake A^0 + ZOH anchor evaluation strictly outside the sampling pool
    - E3: Quadratic KL trust-region support penalty, supporting BOTH zero-centered (`||delta||^2`)
          and policy-prior-mean-centered (`||delta - mu_pi||^2`) trust regions
    - E4: Toggleable fixed uncalibrated predicted-gain safety filter `kappa_gate`
          (explicitly disclosed as an uncalibrated safety filter, NOT a true-gain guarantee)
    - E6: Zero-increment hold-tail rollout (`tail_blocks = L`)
    - Sampler modes:
        * `mppi`: Unimodal Boltzmann-weighted MPPI with optional policy-prior sampling center (`mu_pi`)
        * `gmm_cem`: K-component diagonal Mixture-of-Gaussians CEM with dimension-normalized
          soft-EM responsibilities and component floors (prevents unimodal averaging across
          multi-modal contact approaches while keeping ONE single batched WM rollout per iteration)

Zero legacy clutter: NO GAT, NO discrete intent head, NO PPO clipping, NO intermediate shaping.
Default config (`sampler_mode='mppi', init_center_mode='zero', kl_center_mode='zero'`) preserves
exact numerical parity with `whatif.stage65f.ac_mpc_core_s65f.solve_ac_mpc_s65f`.
"""
from dataclasses import dataclass, asdict
import math
from typing import Callable, Optional

import torch

from whatif.stage60.causal_mppi_diff_s60 import sample_beta_colored_noise
from whatif.stage65d.eval_control_aligned_s65d import select_finite_elites_s65d
from whatif.stage65f.ac_mpc_core_s65f import (
    ActionCodecS65F,
    DistilledPriorPolicyS65F,
    P3_HORIZON_TAIL_S65F,
    ResidualTerminalValueS65F,
    UnifiedWMAdapterS65F,
    native_score_s65f,
    p1_subgoal_potential_s65f,
    task_potential_s65f,
)


@dataclass
class CleanACMPCConfig:
    """Explicit, self-documenting configuration for the clean unified AC-MPC solver."""

    # Planning horizon & E6 hold-tail
    horizon: int = 4
    tail_blocks: int = 0

    # Sample budget & iterations
    num_samples: int = 192
    num_elites: int = 20
    n_iters: int = 5
    beta: float = 2.0

    # E2: Explicit Brake + ZOH anchor evaluation outside candidate pool
    use_anchors: bool = True

    # E3: KL trust-region penalty (`zero` vs `prior_mean`)
    kl_lambda: float = 0.02
    kl_center_mode: str = 'zero'  # 'zero' | 'prior_mean'

    # E4: Fixed uncalibrated predicted-gain safety filter (0.0 disables)
    kappa_gate: float = 0.0

    # Sampling initialization center (`zero` vs `prior_mean`)
    init_center_mode: str = 'zero'  # 'zero' | 'prior_mean'
    prior_warm_blend: float = 0.0   # 0.0 => pure prior_mean init when init_center_mode='prior_mean'; 0.5 => blend with warm_knots
    n_prior_rollouts: int = 24

    # Trajectory optimizer family (`mppi` vs `gmm_cem`)
    sampler_mode: str = 'mppi'      # 'mppi' | 'gmm_cem'
    gmm_components: int = 3
    gmm_min_weight: float = 0.15
    gmm_resp_temp: float = 0.50
    ema_alpha: float = 0.75
    min_std: float = 0.02
    max_std: float = 0.85

    def to_dict(self) -> dict:
        return asdict(self)


def _compute_kl_penalty(
    knots: torch.Tensor,
    codec: ActionCodecS65F,
    brake_pt: torch.Tensor,
    kl_lambda: float,
    kl_center_mode: str,
    prior_mean_knots: Optional[torch.Tensor],
    kl_inv_var: Optional[torch.Tensor],
) -> torch.Tensor:
    """Quadratic trust-region penalty centered at zero (or physical brake in raw-abs) or policy-prior mean `mu_pi`."""
    if kl_lambda <= 0.0:
        return torch.zeros((knots.shape[0],), device=knots.device, dtype=torch.float32)

    if kl_center_mode == 'prior_mean' and prior_mean_knots is not None:
        k_ref = knots - prior_mean_knots.unsqueeze(0)
    elif codec.is_abs and (not codec.use_delta_param):
        k_ref = knots - brake_pt.view(1, 1, 1, -1)
    else:
        k_ref = knots

    if kl_inv_var is not None:
        iv = kl_inv_var.to(device=knots.device, dtype=torch.float32).view(1, 1, 1, -1)
        return 0.5 * float(kl_lambda) * (k_ref.pow(2) * iv).mean(dim=(1, 2, 3))
    return 0.5 * float(kl_lambda) * k_ref.pow(2).mean(dim=(1, 2, 3))


def _init_gmm_components(
    k_comp: int,
    h_len: int,
    codec: ActionCodecS65F,
    sigma0: torch.Tensor,
    warm_knots: Optional[torch.Tensor],
    prior_mean_knots: Optional[torch.Tensor],
    init_center_mode: str,
    dev: torch.device,
):
    """Initialize K distinct diagonal Gaussian components `(weights, means, stds)` for multi-modal search."""
    zero_k = torch.zeros((h_len, codec.n_knots, codec.knot_dim), device=dev, dtype=torch.float32)
    base_sd = sigma0[None].expand(h_len, -1, -1).clone()

    has_warm = (warm_knots is not None and tuple(warm_knots.shape) == (h_len, codec.n_knots, codec.knot_dim))
    has_prior = (prior_mean_knots is not None and tuple(prior_mean_knots.shape) == (h_len, codec.n_knots, codec.knot_dim))

    means = []
    stds = []
    if k_comp == 1:
        if init_center_mode == 'prior_mean' and has_prior:
            means.append(prior_mean_knots.clone())
        elif has_warm:
            means.append(warm_knots.clone())
        else:
            means.append(zero_k.clone())
        stds.append(base_sd.clone())
        weights = torch.ones((1,), device=dev, dtype=torch.float32)
        return weights, torch.stack(means, dim=0), torch.stack(stds, dim=0)

    # Component 0: Primary exploitation mode (prior_mean if requested, else warm_knots, else zero)
    if init_center_mode == 'prior_mean' and has_prior:
        m0 = prior_mean_knots.clone()
    elif has_warm:
        m0 = warm_knots.clone()
    elif has_prior:
        m0 = prior_mean_knots.clone()
    else:
        m0 = zero_k.clone()
    means.append(m0)
    stds.append((0.80 * base_sd).clamp(0.02, 0.85))

    # Component 1: Complementary directional mode (warm if comp0=prior, else prior if exists, else shifted positive probe)
    if init_center_mode == 'prior_mean' and has_warm:
        m1 = warm_knots.clone()
    elif has_prior and (not (init_center_mode == 'prior_mean')):
        m1 = prior_mean_knots.clone()
    else:
        m1 = (m0 + 0.35 * base_sd).clamp(-1.0, 1.0)
    means.append(m1)
    stds.append(base_sd.clone())

    # Component 2+: Broad zero-anchored / opposing-sign exploration modes for multi-modal contact discovery
    for ci in range(2, k_comp):
        if ci == 2:
            m_c = zero_k.clone() if (m0.abs().max().item() > 1e-4) else (-0.35 * base_sd).clamp(-1.0, 1.0)
            s_c = (1.25 * base_sd).clamp(0.02, 0.85)
        else:
            sign = 1.0 if (ci % 2 == 0) else -1.0
            m_c = (sign * 0.40 * base_sd).clamp(-1.0, 1.0)
            s_c = (1.15 * base_sd).clamp(0.02, 0.85)
        means.append(m_c)
        stds.append(s_c)

    w_raw = torch.tensor([0.45, 0.30] + [0.25 / max(1, k_comp - 2)] * max(0, k_comp - 2), device=dev, dtype=torch.float32)[:k_comp]
    weights = w_raw / w_raw.sum()
    return weights, torch.stack(means, dim=0), torch.stack(stds, dim=0)


@torch.no_grad()
def solve_clean_ac_mpc(
    adapter: UnifiedWMAdapterS65F,
    codec: ActionCodecS65F,
    r_ctx: dict,
    score_rollout_fn: Callable,
    cfg: CleanACMPCConfig,
    warm_knots: Optional[torch.Tensor] = None,
    prev_action_end: Optional[torch.Tensor] = None,
    prior_policy: Optional[DistilledPriorPolicyS65F] = None,
    goal_blocks_t: Optional[torch.Tensor] = None,
    tau_blocks: int = 10,
    kl_inv_var: Optional[torch.Tensor] = None,
    cf_mode: Optional[str] = None,
    obs_b0_h1_pad=None,
    a_b0_h1_raw=None,
    custom_u_res_z=None,
    seed: int = 0,
) -> dict:
    """Clean Unified AC-MPC Solver supporting MPPI, Prior-Centered Trust Region, and Mixture-of-Gaussians CEM."""
    dev = adapter.dev
    torch.manual_seed(int(seed))
    h_len = int(cfg.horizon)
    l_tail = int(cfg.tail_blocks)
    x0 = r_ctx['x0'][0]
    brake_pt = codec.anchor_point_from_state(x0)
    has_zoh = (prev_action_end is not None) and codec.is_abs
    zoh_pt = prev_action_end.to(dev, dtype=torch.float32) if has_zoh else brake_pt

    # 1. Explicit Brake & ZOH anchor sequences (always physically valid regardless of E1 delta mode)
    a_brake_seq = codec.make_explicit_anchor_seq(x0[None], h_len + l_tail, a_anchor_pt=None)
    a_zoh_seq = codec.make_explicit_anchor_seq(x0[None], h_len + l_tail, a_anchor_pt=zoh_pt[None]) if has_zoh else a_brake_seq
    a_brake_blk0 = a_brake_seq[0, 0]
    a_zoh_blk0 = a_zoh_seq[0, 0]

    # 2. Closed-loop policy-prior rollouts (index 0 is deterministic policy-prior mean sequence mu_pi!)
    prior_knots = None
    prior_mean_knots = None
    if prior_policy is not None and goal_blocks_t is not None and int(cfg.n_prior_rollouts) > 0:
        prior_knots = adapter.rollout_closed_loop_prior_knots(
            r_ctx, codec, prior_policy, goal_blocks_t, h_len, tau_blocks,
            n_rollouts=int(cfg.n_prior_rollouts), a_anchor_pt=brake_pt,
        )
        prior_mean_knots = prior_knots[0].detach().clone()

    def _kl_pen(k_t: torch.Tensor) -> torch.Tensor:
        return _compute_kl_penalty(
            k_t, codec, brake_pt, cfg.kl_lambda, cfg.kl_center_mode, prior_mean_knots, kl_inv_var,
        )

    # 3. E2: Evaluate Brake & ZOH anchors strictly outside candidate pool WITH SYMMETRIC `_kl_pen`!
    #    (Fixes Stage 65i conservative anchor bias where anchors skipped `_kl_pen` while active candidates paid it!)
    j_brake = -float('inf')
    j_zoh = -float('inf')
    if cfg.use_anchors:
        anc_acts = torch.cat([a_brake_seq, a_zoh_seq], dim=0) if has_zoh else a_brake_seq
        if codec.is_abs and (not codec.use_delta_param):
            k_brake_anc = brake_pt.view(1, 1, 1, -1).expand(1, h_len, codec.n_knots, codec.knot_dim).clone()
            k_zoh_anc = zoh_pt.view(1, 1, 1, -1).expand(1, h_len, codec.n_knots, codec.knot_dim).clone() if has_zoh else k_brake_anc
        else:
            k_brake_anc = torch.zeros((1, h_len, codec.n_knots, codec.knot_dim), device=dev, dtype=torch.float32)
            k_zoh_anc = (
                codec.encode_seq_from_raw(a_zoh_seq[:, :h_len], x0[None], a_anchor_pt=brake_pt[None]).clamp(-1.0, 1.0)
                if has_zoh else k_brake_anc
            )
        anc_knots = torch.cat([k_brake_anc, k_zoh_anc], dim=0) if has_zoh else k_brake_anc
        out_anc = adapter.rollout_candidates(
            r_ctx, anc_acts, cf_mode=cf_mode,
            obs_b0_h1_pad=obs_b0_h1_pad, a_b0_h1_raw=a_b0_h1_raw, custom_u_res_z=custom_u_res_z,
        )
        j_anc_v = score_rollout_fn(out_anc, anc_acts, anc_knots) - _kl_pen(anc_knots)
        jb = float(j_anc_v[0].item())
        if math.isfinite(jb):
            j_brake = jb
        if has_zoh:
            jz = float(j_anc_v[1].item())
            if math.isfinite(jz):
                j_zoh = jz
        else:
            j_zoh = j_brake

    sigma0 = codec.default_sigma0(dev)
    warm_valid = (warm_knots is not None and tuple(warm_knots.shape) == (h_len, codec.n_knots, codec.knot_dim))
    warm_t = warm_knots.to(dev, dtype=torch.float32).clone() if warm_valid else None

    best_j = -float('inf')
    best_knots = torch.zeros((h_len, codec.n_knots, codec.knot_dim), device=dev, dtype=torch.float32)
    best_a_blk0 = None

    # 4A. Unimodal MPPI path (exact parity with Stage 65f when init_center_mode='zero' & kl_center_mode='zero')
    if cfg.sampler_mode == 'mppi':
        if cfg.init_center_mode == 'prior_mean' and prior_mean_knots is not None:
            if warm_t is not None and float(cfg.prior_warm_blend) > 0.0:
                a_b = float(cfg.prior_warm_blend)
                cur_mean = (1.0 - a_b) * prior_mean_knots + a_b * warm_t
            else:
                cur_mean = prior_mean_knots.clone()
        elif warm_t is not None:
            cur_mean = warm_t.clone()
        else:
            cur_mean = torch.zeros((h_len, codec.n_knots, codec.knot_dim), device=dev, dtype=torch.float32)
        cur_std = sigma0[None].expand(h_len, -1, -1).clone()
        best_knots = cur_mean.clone()

        for it in range(int(cfg.n_iters)):
            fixed_knots = [cur_mean[None].clamp(-1.0, 1.0)]
            fixed_actions = [codec.decode_knots(fixed_knots[0], x0[None], a_anchor_pt=brake_pt[None], tail_blocks=l_tail)]
            n_fixed = 1

            if it == 0 and prior_knots is not None:
                fixed_knots.append(prior_knots)
                fixed_actions.append(codec.decode_knots(prior_knots, x0[None], a_anchor_pt=brake_pt[None], tail_blocks=l_tail))
                n_fixed += int(prior_knots.shape[0])

            n_rand = max(8, int(cfg.num_samples) - n_fixed)
            noise = sample_beta_colored_noise(
                1, n_rand, h_len * codec.n_knots, codec.knot_dim, beta=float(cfg.beta), device=dev,
            ).reshape(n_rand, h_len, codec.n_knots, codec.knot_dim)
            k_rand = (cur_mean[None] + cur_std[None] * noise).clamp(-1.0, 1.0)
            a_rand = codec.decode_knots(k_rand, x0[None], a_anchor_pt=brake_pt[None], tail_blocks=l_tail)

            all_knots = torch.cat(fixed_knots + [k_rand], dim=0)
            all_actions = torch.cat(fixed_actions + [a_rand], dim=0)

            out = adapter.rollout_candidates(
                r_ctx, all_actions, cf_mode=cf_mode,
                obs_b0_h1_pad=obs_b0_h1_pad, a_b0_h1_raw=a_b0_h1_raw, custom_u_res_z=custom_u_res_z,
            )
            j_tot = score_rollout_fn(out, all_actions, all_knots) - _kl_pen(all_knots)

            el_vals, el_idx, n_fin = select_finite_elites_s65d(j_tot, int(cfg.num_elites), largest=True)
            if n_fin == 0:
                continue

            top_v = float(el_vals[0].item())
            top_i = int(el_idx[0].item())
            if top_v > best_j:
                best_j = top_v
                best_knots = all_knots[top_i].clone()
                best_a_blk0 = all_actions[top_i, 0].clone()

            el_knots = all_knots[el_idx]
            tau_w = max(1e-3, float(el_vals.std(unbiased=False).item()) if int(el_vals.numel()) > 1 else 1e-3)
            w = ((el_vals - el_vals.max()) / tau_w).softmax(dim=0)
            n_mu = (w[:, None, None, None] * el_knots).sum(dim=0)
            n_sd = ((w[:, None, None, None] * (el_knots - n_mu[None]).pow(2)).sum(dim=0) + 1e-4).sqrt().clamp(cfg.min_std, cfg.max_std)
            cur_mean = (1.0 - cfg.ema_alpha) * cur_mean + cfg.ema_alpha * n_mu
            cur_std = (1.0 - cfg.ema_alpha) * cur_std + cfg.ema_alpha * n_sd

        # Final mean check
        k_fin_cands = cur_mean[None].clamp(-1.0, 1.0)
        gmm_entropy = 0.0

    # 4B. Mixture-of-Gaussians CEM path (K diagonal components, dimension-normalized soft-EM elite refit)
    elif cfg.sampler_mode == 'gmm_cem':
        k_comp = max(1, int(cfg.gmm_components))
        g_weights, g_means, g_stds = _init_gmm_components(
            k_comp, h_len, codec, sigma0, warm_t, prior_mean_knots, cfg.init_center_mode, dev,
        )
        best_knots = g_means[0].clone()
        dim_flat = float(h_len * codec.n_knots * codec.knot_dim)

        for it in range(int(cfg.n_iters)):
            fixed_knots = [g_means.clamp(-1.0, 1.0)]
            fixed_actions = [codec.decode_knots(fixed_knots[0], x0[None], a_anchor_pt=brake_pt[None], tail_blocks=l_tail)]
            n_fixed = k_comp

            if it == 0 and prior_knots is not None:
                fixed_knots.append(prior_knots)
                fixed_actions.append(codec.decode_knots(prior_knots, x0[None], a_anchor_pt=brake_pt[None], tail_blocks=l_tail))
                n_fixed += int(prior_knots.shape[0])

            n_rand = max(4 * k_comp, int(cfg.num_samples) - n_fixed)
            # Allocate samples across K mixture components with guaranteed floor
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

            out = adapter.rollout_candidates(
                r_ctx, all_actions, cf_mode=cf_mode,
                obs_b0_h1_pad=obs_b0_h1_pad, a_b0_h1_raw=a_b0_h1_raw, custom_u_res_z=custom_u_res_z,
            )
            j_tot = score_rollout_fn(out, all_actions, all_knots) - _kl_pen(all_knots)

            el_vals, el_idx, n_fin = select_finite_elites_s65d(j_tot, int(cfg.num_elites), largest=True)
            if n_fin == 0:
                continue

            top_v = float(el_vals[0].item())
            top_i = int(el_idx[0].item())
            if top_v > best_j:
                best_j = top_v
                best_knots = all_knots[top_i].clone()
                best_a_blk0 = all_actions[top_i, 0].clone()

            # Weighted Soft-EM update over top-E elites
            el_knots = all_knots[el_idx]  # (E, H, 2, D)
            tau_w = max(1e-3, float(el_vals.std(unbiased=False).item()) if int(el_vals.numel()) > 1 else 1e-3)
            w_el = ((el_vals - el_vals.max()) / tau_w).softmax(dim=0)  # (E,)

            # Dimension-normalized diagonal Gaussian log-prob (prevents collapse to 1-hot in high D)
            diff_em = el_knots[:, None] - g_means[None, :]  # (E, K, H, 2, D)
            sd_safe = g_stds[None, :].clamp_min(cfg.min_std)
            nll_dim = 0.5 * ((diff_em / sd_safe).pow(2) + 2.0 * sd_safe.log()).sum(dim=(2, 3, 4)) / dim_flat  # (E, K)
            log_r = torch.log(g_weights.clamp_min(1e-6))[None, :] - nll_dim
            resp = (log_r / max(0.05, float(cfg.gmm_resp_temp))).softmax(dim=1)  # (E, K)

            rw = w_el[:, None] * resp  # (E, K)
            mass_k = rw.sum(dim=0)     # (K,)

            # Update weights with floor to maintain multi-modal coverage
            w_new = (1.0 - cfg.ema_alpha) * g_weights + cfg.ema_alpha * mass_k
            w_new = w_new.clamp_min(float(cfg.gmm_min_weight))
            g_weights = w_new / w_new.sum()

            # Update component means & diagonal stds (skip updating starved components with mass < 1e-4)
            active_m = mass_k > 1e-4
            if active_m.any():
                rw_norm = rw / mass_k.clamp_min(1e-6)[None, :]  # (E, K)
                mu_em = (rw_norm[:, :, None, None, None] * el_knots[:, None]).sum(dim=0)  # (K, H, 2, D)
                var_em = (rw_norm[:, :, None, None, None] * (el_knots[:, None] - mu_em[None, :]).pow(2)).sum(dim=0)
                sd_em = (var_em + 1e-4).sqrt().clamp(cfg.min_std, cfg.max_std)
                mask_4d = active_m[:, None, None, None]
                g_means = torch.where(mask_4d, (1.0 - cfg.ema_alpha) * g_means + cfg.ema_alpha * mu_em, g_means)
                g_stds = torch.where(mask_4d, (1.0 - cfg.ema_alpha) * g_stds + cfg.ema_alpha * sd_em, g_stds)

        k_fin_cands = g_means.clamp(-1.0, 1.0)
        gmm_entropy = float(-(g_weights * g_weights.clamp_min(1e-8).log()).sum().item())

    else:
        raise ValueError(f'Unknown sampler_mode={cfg.sampler_mode}')

    # 5. Final evaluation comparing final distribution mean(s) against global best elite and anchors
    if best_a_blk0 is None:
        best_a_blk0 = a_brake_blk0.clone()

    a_fin_cands = codec.decode_knots(k_fin_cands, x0[None], a_anchor_pt=brake_pt[None], tail_blocks=l_tail)
    out_fin = adapter.rollout_candidates(
        r_ctx, a_fin_cands, cf_mode=cf_mode,
        obs_b0_h1_pad=obs_b0_h1_pad, a_b0_h1_raw=a_b0_h1_raw, custom_u_res_z=custom_u_res_z,
    )
    j_fin_v = score_rollout_fn(out_fin, a_fin_cands, k_fin_cands) - _kl_pen(k_fin_cands)
    for ci in range(int(j_fin_v.shape[0])):
        jv = float(j_fin_v[ci].item())
        if math.isfinite(jv) and jv > best_j:
            best_j = jv
            best_knots = k_fin_cands[ci].clone()
            best_a_blk0 = a_fin_cands[ci, 0].clone()

    # 6. E2 + E4: Anchor arbitration & fixed uncalibrated predicted-gain safety filter `kappa_gate`
    if cfg.use_anchors:
        if has_zoh and j_zoh > j_brake:
            j_anchor = j_zoh
            a_anchor_blk0 = a_zoh_blk0
            anchor_kind = 'zoh'
        else:
            j_anchor = j_brake
            a_anchor_blk0 = a_brake_blk0
            anchor_kind = 'brake'
    else:
        j_anchor = -float('inf')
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
        j_anchor=float(j_anchor),
        j_brake=float(j_brake),
        j_zoh=float(j_zoh),
        gmm_entropy=gmm_entropy,
    )
