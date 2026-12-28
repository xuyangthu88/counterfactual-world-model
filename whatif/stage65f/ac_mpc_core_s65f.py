"""Stage 65f Core Unified AC-MPC Controller (Abductive-Contrastive Model Predictive Control).

Designed jointly with Claude Round 1 review (`results/stage65f/claude_round1_design_discussion.md`),
strictly adhering to User Requirement 6:
  - ZERO discrete intent head (`o_hold / o_entity` removed)
  - ZERO Actor/Critic GAT (`DirectedGraphRelationalEncoder` removed — all causal graph structure lives
    strictly inside the World Model so WM-swap cleanly attributes causal gains!)
  - ZERO PPO clipping / `-V` grounding / harm / LCB / topo / frontier shaping
  - ONE unified AC-MPC solver shared across Protocol 1 (subgoal), Protocol 2 (CF rewind/retry/replan),
    and Protocol 3 (full official long-horizon tasks)
  - Honest mathematical accounting:
      1. Softmax shift-invariance (`softmax((J_k - J_0)/tau) == softmax(J_k/tau)`) is explicitly acknowledged;
         $A^0(x_t)$ acts through REAL mechanisms (E1: 2-knot cumulative $\delta$-parameterization around $A^0$,
         E2: explicit Brake $A^0$ + ZOH $a_{t-1}$ anchors evaluated outside the MPPI knot pool, E3: isotropic/weighted
         quadratic KL-control support penalty around $\delta=0$, E4: fixed uncalibrated predicted-gain safety filter
         $\kappa_d$ — explicitly disclosed as an uncalibrated safety filter, NOT val-calibrated and NOT a true-gain
         guarantee!, E5: shared-abduction paired contrast variance reduction, E6: zero-increment hold-tail $L$ rollout,
         E7: P2 F1' cache-surgery retry re-abduction).
      2. Zero finite-horizon potential-shaping mismatch in P3: NO intermediate $\gamma\Phi(s')-\Phi(s)$ in $J_{P3}$!
         Instead, P3 directly maximizes finite-horizon predicted terminal native score $W_\psi(s, g, \tau) \in [0, 1]$
         with hard boundary $W(s, g, 0) \equiv S_d(s, g)$ and residual parameterization
         $W_\psi(s, g, \tau) = \mathrm{clip}(\Phi_d(s, g) + \min_{j=1,2} U_{\psi_j}(s, g, \tau), 0, 1)$,
         trained with $n$-block $\gamma=1$ TD targets ($n=\min(3, \tau)$) and strictly cycle-free potentials $\Phi_d$
         (note: PushT's official primary metric is episode-max substep reward, approximated via max over horizon + $W_\psi$).
"""
import copy
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import DOMAIN_TO_ID, OFFICIAL_DOMAINS_S54
from whatif.stage55.official_rewards_s55 import (
    _cw_aabb_fractional_overlap_torch,
    _pusht_official_iou_reward_torch,
    _rot_geodesic_angle_torch,
)
from whatif.stage57.official_envs_s57 import (
    ACT_DIM_NODE_S57,
    BLOCK_FLAT_DIM_S57,
    N_SLOTS_S57,
    PROPRIO_DIM_S57,
    ROLE_DIM_S57,
    STATE_DIM_S57,
    block_raw_to_pure_graph_node_action,
    pad_act_block_s57,
)
from whatif.stage57.whatif_v8_s57 import extract_attr_s57, symlog
from whatif.stage59.fork_jepa_s59 import PaperAlignedJEPAS59
from whatif.stage59.official_envs_s59 import (
    BLOCK_STEPS_S59,
    GOAL_TOL_PHYS_S59,
    OFFICIAL_SPEC_S59,
    official_obs_to_pure_graph_torch_s59,
)
from whatif.stage60.causal_mppi_diff_s60 import sample_beta_colored_noise
from whatif.stage60.causal_tdmpc_s60 import (
    _domain_obj_ee_slots,
    build_goal_state_features_torch,
    extract_achieved_goal_blocks_torch,
)
from whatif.stage63.baselines_s63 import FrozenRidgeStateDecoderS63
from whatif.stage65.ablation_loss_s65 import load_any_v92_model
from whatif.stage65.baselines_s65 import PaperAlignedCFJEPAS65, decode_jepa_rollout_s65
from whatif.stage65.whatif_v92_s65 import _se2_edge_basis, _world_to_se2
from whatif.stage65d.ablation_tiers_s65d import AblationWhatIfV92Tier
from whatif.stage65d.aligned_baselines_s65d import RES_S65D
from whatif.stage65d.block_cf_cappo_simple_s65d import (
    OFFICIAL_NATIVE_MAX_STEPS_S65D,
    semantic_hold_action_block_torch,
)
from whatif.stage65d.eval_control_aligned_s65d import select_finite_elites_s65d
from whatif.stage65e.canonical_baselines_s65e import ckpt_path_s65e
from whatif.stage65f.b1_ablations_s65f import (
    AblationWhatIfB1S65F,
    B1_ABLATION_SPECS_S65F,
    load_b1_ablation_s65f,
)

# Default P3 (planned horizon H, zero-increment hold-tail L) recommended in Claude Round 1
P3_HORIZON_TAIL_S65F = {
    'fetch_push': (3, 1),
    'fetch_slide': (2, 6),
    'ogbench_single': (4, 0),
    'ogbench_double': (4, 0),
    'pusht': (4, 1),
    'cw_pushing': (4, 1),
    'cw_picking': (4, 2),
    'cw_stacking2': (4, 2),
}


# =============================================================================
# 1. Unified 2-Knot Action Codec (Cumulative delta around A^0 / ZOH + CW Centroid/Squeeze)
# =============================================================================

class ActionCodecS65F:
    """Compact 2-knot block action codec unifying all 8 domains around physical reference anchor A^0(x_t).

    - Each 5-substep macro-block is parameterized by 2 knots (substep 0 and substep 4) linearly interpolated
      across substeps 0..4, slashing search dimension by 2.5x–5.6x while preserving smooth physics!
    - Relative domains (`fetch_push`, `fetch_slide`, `ogbench_single`, `ogbench_double`):
        knots are raw action deltas (`2 * adim` per block); zero knot == hold still (`0`).
    - Absolute 2D domain (`pusht`):
        knots are cumulative increments `delta` (`2 * 2 = 4D` per block) around anchor `a_base` (`A^0` or ZOH);
        zero knots == hold at `a_base`; appending zero-increment blocks automatically yields a ZOH hold-tail!
    - Absolute 9D TriFinger domains (`cw_pushing`, `cw_picking`, `cw_stacking2`):
        when `cw_centroid_squeeze=True` (default), each knot is 4D `(delta_cx, delta_cy, delta_cz, delta_squeeze)`
        (`2 * 4 = 8D` per block vs 45D raw!), translating all 3 fingertips cohesively in meters while opening/closing
        radially toward the fingertip centroid in the horizontal plane! `delta == 0` recovers exact `a_base`
        (plus the +/-2e-4 z-dither on brake anchor `A^0`).
    """

    def __init__(self, domain: str, use_delta_param: bool = True, cw_centroid_squeeze: bool = True):
        self.domain = str(domain)
        self.adim = int(OFFICIAL_SPEC_S59[domain]['act_dim'])
        self.use_delta_param = bool(use_delta_param)
        self.is_abs = domain in ('pusht', 'cw_pushing', 'cw_picking', 'cw_stacking2')
        self.is_cw = domain in ('cw_pushing', 'cw_picking', 'cw_stacking2')
        self.cw_centroid_squeeze = bool(cw_centroid_squeeze and self.is_cw and self.use_delta_param)
        self.n_knots = 2
        if self.cw_centroid_squeeze:
            self.knot_dim = 4  # (dx_m, dy_m, dz_m, radial_squeeze_m) in normalized units
        else:
            self.knot_dim = self.adim
        self.blk_param_dim = self.n_knots * self.knot_dim

    def default_sigma0(self, device, dtype=torch.float32) -> torch.Tensor:
        """Per-knot-dim initial exploration standard deviation in codec coordinates.

        Relative domains (`fetch_*`, `ogbench_*`) keep identical sigma0 regardless of `use_delta_param`
        so the E1 `--no-delta-param` ablation is never confounded by a gripper/action std change!
        """
        if self.domain in ('fetch_push', 'fetch_slide'):
            # Channel 3 is blocked gripper; keep small std on dim 3, 0.55 on XYZ
            s = torch.tensor([0.55, 0.55, 0.55, 0.10], device=device, dtype=dtype)
            return s[None].expand(self.n_knots, -1).clone()
        if self.domain in ('ogbench_single', 'ogbench_double'):
            s = torch.tensor([0.55, 0.55, 0.55, 0.35, 0.55], device=device, dtype=dtype)
            return s[None].expand(self.n_knots, -1).clone()
        if not self.use_delta_param:
            return torch.full((self.n_knots, self.knot_dim), 0.50, device=device, dtype=dtype)
        if self.domain == 'pusht':
            return torch.full((self.n_knots, 2), 0.14, device=device, dtype=dtype)
        if self.cw_centroid_squeeze:
            # (dx, dy, dz, squeeze) in normalized scale (1.0 == 0.5m xy / 0.25m z / 0.12m radial squeeze)
            s = torch.tensor([0.14, 0.14, 0.22, 0.20], device=device, dtype=dtype)
            return s[None].expand(self.n_knots, -1).clone()
        return torch.full((self.n_knots, self.knot_dim), 0.16, device=device, dtype=dtype)

    def _cw_base_m_from_a(self, a_base_9: torch.Tensor):
        """Convert normalized CW 9D action `(-1..1)` to fingertip meters `(..., 3, 3)`."""
        a3 = a_base_9.reshape(*a_base_9.shape[:-1], 3, 3)
        px = a3[..., 0] * 0.5
        py = a3[..., 1] * 0.5
        pz = a3[..., 2] * 0.25 + 0.25
        return torch.stack([px, py, pz], dim=-1)

    def _cw_m_to_a(self, p_m: torch.Tensor):
        ax = (p_m[..., 0] / 0.5).clamp(-1.0, 1.0)
        ay = (p_m[..., 1] / 0.5).clamp(-1.0, 1.0)
        az = ((p_m[..., 2] - 0.25) / 0.25).clamp(-1.0, 1.0)
        return torch.stack([ax, ay, az], dim=-1).reshape(*p_m.shape[:-2], 9)

    def _apply_cw_flat_dither(self, a_seq: torch.Tensor) -> torch.Tensor:
        """Apply +/-2e-4 z-dither strictly to near-constant CW blocks (prevents TriFinger stale-joint quirk)."""
        if not self.is_cw:
            return a_seq
        dev, dt = a_seq.device, a_seq.dtype
        lead = a_seq.shape[:-2]
        dither = torch.tensor(
            [2e-4 if (s % 2 == 0) else -2e-4 for s in range(BLOCK_STEPS_S59)],
            device=dev, dtype=dt,
        )
        a3 = a_seq.reshape(*lead, BLOCK_STEPS_S59, 3, 3)
        z_span = a3[..., :, :, 2].max(dim=-2, keepdim=True).values - a3[..., :, :, 2].min(dim=-2, keepdim=True).values
        is_flat = (z_span < 5e-4).to(dt)
        a3 = a3.clone()
        a3[..., :, :, 2] = (a3[..., :, :, 2] + is_flat * dither.view(*([1] * len(lead)), BLOCK_STEPS_S59, 1)).clamp(-1.0, 1.0)
        return a3.reshape(*lead, BLOCK_STEPS_S59, 9)

    def undither_block_end(self, a_blk: torch.Tensor) -> torch.Tensor:
        """Return undithered block endpoint `(..., adim)` from a 5-substep action block `(..., 5, adim)`.

        Fixes Claude Pass-2 N2: on flat-z CW blocks, averages ONLY channel 2 (`z`) so moving x/y is untouched!
        """
        if not self.is_cw:
            return a_blk[..., -1, :].clone()
        lead = a_blk.shape[:-2]
        a3 = a_blk.reshape(*lead, BLOCK_STEPS_S59, 3, 3)
        z_span = a3[..., :, :, 2].max(dim=-2).values - a3[..., :, :, 2].min(dim=-2).values  # (..., 3)
        is_flat = (z_span < 6e-4)  # (..., 3)
        out3 = a3[..., -1, :, :].clone()
        z_avg = 0.5 * (a3[..., -1, :, 2] + a3[..., -2, :, 2])
        out3[..., 2] = torch.where(is_flat, z_avg, out3[..., 2])
        return out3.reshape(*lead, 9)

    def make_explicit_anchor_seq(
        self,
        x_cur: torch.Tensor,          # (..., 7, 18)
        h_tot: int,
        a_anchor_pt: torch.Tensor = None,  # optional undithered (..., adim) for ZOH anchor
    ) -> torch.Tensor:
        """Build exact physical hold sequence `(..., h_tot, 5, adim)` regardless of `use_delta_param` (fixes P0-6)."""
        lead = x_cur.shape[:-2]
        if a_anchor_pt is None:
            blk = semantic_hold_action_block_torch(self.domain, x_cur, block_steps=BLOCK_STEPS_S59)
            return blk.unsqueeze(-3).expand(*lead, int(h_tot), BLOCK_STEPS_S59, self.adim).clone()
        a_pt = a_anchor_pt.to(device=x_cur.device, dtype=x_cur.dtype)
        while a_pt.ndim < len(lead) + 1:
            a_pt = a_pt.unsqueeze(0)
        a_pt = a_pt.expand(*lead, self.adim)
        seq = a_pt.unsqueeze(-2).unsqueeze(-2).expand(*lead, int(h_tot), BLOCK_STEPS_S59, self.adim).clamp(-1.0, 1.0).clone()
        return self._apply_cw_flat_dither(seq)

    def anchor_point_from_state(self, x_cur: torch.Tensor) -> torch.Tensor:
        """Return single-substep undithered physical brake anchor `a0_pt: (..., adim)` matching `semantic_hold_action_block_torch`."""
        if self.is_cw:
            ee_slots = [2, 3, 4] if self.domain == 'cw_stacking2' else [1, 2, 3]
            p_m = x_cur[..., ee_slots, 0:3] * 0.065
            return self._cw_m_to_a(p_m)
        a0_blk = semantic_hold_action_block_torch(self.domain, x_cur, block_steps=1)
        return a0_blk[..., 0, :]

    def decode_knots(
        self,
        knots: torch.Tensor,          # (..., H, 2, knot_dim)
        x_cur: torch.Tensor,          # (..., 7, 18) or broadcastable
        a_anchor_pt: torch.Tensor = None,  # (..., adim) base anchor point (Brake A^0 or ZOH)
        tail_blocks: int = 0,
    ) -> torch.Tensor:
        """Decode `(..., H, 2, knot_dim)` + optional `tail_blocks` zero-increment hold-tail into `(..., H+L, 5, adim)`."""
        lead = knots.shape[:-3]
        h_len = int(knots.shape[-3])
        dev, dt = knots.device, knots.dtype

        if tail_blocks > 0:
            if (not self.use_delta_param) and self.is_abs:
                # Raw absolute ablation: hold-tail repeats the last knot endpoint cleanly!
                last_k = knots[..., -1:, 1:2, :].expand(*lead, int(tail_blocks), self.n_knots, self.knot_dim)
                knots_full = torch.cat([knots, last_k], dim=-3)
            else:
                z_tail = torch.zeros((*lead, int(tail_blocks), self.n_knots, self.knot_dim), device=dev, dtype=dt)
                knots_full = torch.cat([knots, z_tail], dim=-3)
        else:
            knots_full = knots
        h_tot = h_len + int(tail_blocks)

        w1 = torch.linspace(0.0, 1.0, BLOCK_STEPS_S59, device=dev, dtype=dt).view(1, 1, BLOCK_STEPS_S59, 1)
        w0 = 1.0 - w1

        if (not self.use_delta_param) or (not self.is_abs):
            k0 = knots_full[..., 0:1, :]
            k1 = knots_full[..., 1:2, :]
            a_seq = (w0 * k0 + w1 * k1).clamp(-1.0, 1.0)
            return self._apply_cw_flat_dither(a_seq)

        if a_anchor_pt is None:
            a_anchor_pt = self.anchor_point_from_state(x_cur)
        while a_anchor_pt.ndim < len(lead) + 1:
            a_anchor_pt = a_anchor_pt.unsqueeze(0)
        a_anchor_pt = a_anchor_pt.expand(*lead, self.adim)

        flat_k = knots_full.reshape(*lead, h_tot * self.n_knots, self.knot_dim)
        cum_k = torch.cumsum(flat_k, dim=-2)

        if self.cw_centroid_squeeze:
            p0_m = self._cw_base_m_from_a(a_anchor_pt)  # (..., 3, 3)
            c0_m = p0_m.mean(dim=-2, keepdim=True)
            r_xy = c0_m[..., :2] - p0_m[..., :2]
            u_xy = r_xy / (r_xy.norm(dim=-1, keepdim=True) + 0.015)
            u_in = torch.cat([u_xy, torch.zeros_like(u_xy[..., :1])], dim=-1)  # (..., 3, 3)

            dc_m = torch.stack([
                cum_k[..., 0] * 0.50,
                cum_k[..., 1] * 0.50,
                cum_k[..., 2] * 0.25,
            ], dim=-1).unsqueeze(-2)
            sq_m = (cum_k[..., 3] * 0.12).unsqueeze(-1).unsqueeze(-1)

            p_kn_m = p0_m.unsqueeze(-3) + dc_m + sq_m * u_in.unsqueeze(-3)
            a_kn = self._cw_m_to_a(p_kn_m).reshape(*lead, h_tot, self.n_knots, 9)
        else:
            a_kn = (a_anchor_pt.unsqueeze(-2) + cum_k).clamp(-1.0, 1.0).reshape(*lead, h_tot, self.n_knots, self.adim)

        a_seq = (w0 * a_kn[..., 0:1, :] + w1 * a_kn[..., 1:2, :]).clamp(-1.0, 1.0)
        return self._apply_cw_flat_dither(a_seq)

    def _cw_exact_ls_proj(self, p_target: torch.Tensor, p_ref: torch.Tensor, u_xy: torch.Tensor) -> torch.Tensor:
        """Exact analytical least-squares inverse for `p_target - p_ref = dc + sq * u_in` (handles non-zero mean(u_xy)!)."""
        dp = p_target - p_ref                               # (..., 3, 3)
        dp_mean = dp.mean(dim=-2)                           # (..., 3)
        dp_cent_xy = dp[..., :2] - dp_mean[..., None, :2]   # (..., 3, 2)
        u_mean_xy = u_xy.mean(dim=-2, keepdim=True)         # (..., 1, 2)
        u_cent_xy = u_xy - u_mean_xy                        # (..., 3, 2)
        denom = (u_cent_xy * u_cent_xy).sum(dim=(-1, -2)).clamp_min(1e-8)
        sq_m = (dp_cent_xy * u_cent_xy).sum(dim=(-1, -2)) / denom
        dc_xy = dp_mean[..., :2] - sq_m.unsqueeze(-1) * u_mean_xy.squeeze(-2)
        dc_z = dp_mean[..., 2]
        return torch.stack([dc_xy[..., 0] / 0.50, dc_xy[..., 1] / 0.50, dc_z / 0.25, sq_m / 0.12], dim=-1)

    def encode_seq_from_raw(
        self,
        a_seq_raw: torch.Tensor,      # (..., H, 5, adim)
        x_cur: torch.Tensor,          # (..., 7, 18)
        a_anchor_pt: torch.Tensor = None,
    ) -> torch.Tensor:
        """Inverse map raw multi-block sequence `(..., H, 5, adim)` -> `(..., H, 2, knot_dim)` around `a_anchor_pt`."""
        lead = a_seq_raw.shape[:-3]
        h_len = int(a_seq_raw.shape[-3])
        # Extract undithered block start (t=0) and end (t=4) for every block (N2: average z channel ONLY!)
        if self.is_cw:
            a3 = a_seq_raw.reshape(*lead, h_len, BLOCK_STEPS_S59, 3, 3)
            z_span = a3[..., :, :, 2].max(dim=-2).values - a3[..., :, :, 2].min(dim=-2).values  # (..., H, 3)
            is_flat = (z_span < 6e-4)
            k0_3 = a3[..., 0, :, :].clone()
            k1_3 = a3[..., -1, :, :].clone()
            k0_3[..., 2] = torch.where(is_flat, 0.5 * (a3[..., 0, :, 2] + a3[..., 1, :, 2]), k0_3[..., 2])
            k1_3[..., 2] = torch.where(is_flat, 0.5 * (a3[..., -1, :, 2] + a3[..., -2, :, 2]), k1_3[..., 2])
            a_k0 = k0_3.reshape(*lead, h_len, 9)
            a_k1 = k1_3.reshape(*lead, h_len, 9)
        else:
            a_k0 = a_seq_raw[..., 0, :]
            a_k1 = a_seq_raw[..., -1, :]

        if (not self.use_delta_param) or (not self.is_abs):
            return torch.stack([a_k0, a_k1], dim=-2)

        if a_anchor_pt is None:
            a_anchor_pt = self.anchor_point_from_state(x_cur)
        while a_anchor_pt.ndim < len(lead) + 1:
            a_anchor_pt = a_anchor_pt.unsqueeze(0)
        a_anchor_pt = a_anchor_pt.expand(*lead, self.adim)

        # Interleave `(..., H, 2, adim)` -> `(..., 2*H, adim)`
        a_kn = torch.stack([a_k0, a_k1], dim=-2).reshape(*lead, h_len * self.n_knots, self.adim)
        if not self.cw_centroid_squeeze:
            cum_k = a_kn - a_anchor_pt.unsqueeze(-2)
        else:
            p_anc = self._cw_base_m_from_a(a_anchor_pt)  # (..., 3, 3)
            c_anc = p_anc.mean(dim=-2, keepdim=True)
            r_xy = c_anc[..., :2] - p_anc[..., :2]
            u_xy = r_xy / (r_xy.norm(dim=-1, keepdim=True) + 0.015)  # (..., 3, 2)
            p_kn = self._cw_base_m_from_a(a_kn)  # (..., 2*H, 3, 3)
            cum_k = self._cw_exact_ls_proj(
                p_kn,
                p_anc.unsqueeze(-3).expand_as(p_kn),
                u_xy.unsqueeze(-3).expand(*lead, h_len * self.n_knots, 3, 2),
            )
        # First-difference cumulative knots -> incremental knots
        prev_cum = torch.cat([torch.zeros_like(cum_k[..., :1, :]), cum_k[..., :-1, :]], dim=-2)
        inc_k = (cum_k - prev_cum).reshape(*lead, h_len, self.n_knots, self.knot_dim)
        return inc_k

    def encode_first_block_from_raw(self, a_blk_raw: torch.Tensor, x_cur: torch.Tensor, a_anchor_pt: torch.Tensor = None) -> torch.Tensor:
        """Exact inverse map raw first action block `(..., 5, adim)` -> `(..., 2, knot_dim)` around `brake(x_cur)`."""
        return self.encode_seq_from_raw(a_blk_raw.unsqueeze(-3), x_cur, a_anchor_pt=a_anchor_pt)[..., 0, :, :]

    def pad_warm_knots(self, warm_k: torch.Tensor, h_eff: int) -> torch.Tensor:
        """Resize/pad warm-start knots to `h_eff` consistently across delta and raw-absolute modes (fixes N4!)."""
        if warm_k is None:
            return None
        if int(warm_k.shape[0]) > int(h_eff):
            return warm_k[:int(h_eff)]
        if int(warm_k.shape[0]) == int(h_eff):
            return warm_k
        n_pad = int(h_eff) - int(warm_k.shape[0])
        if self.is_abs and (not self.use_delta_param):
            pad_t = warm_k[-1:, 1:2, :].expand(n_pad, self.n_knots, self.knot_dim).clone()
        else:
            pad_t = torch.zeros((n_pad, self.n_knots, self.knot_dim), device=warm_k.device, dtype=warm_k.dtype)
        return torch.cat([warm_k, pad_t], dim=0)

    def shift_warm_knots(
        self,
        best_knots: torch.Tensor,      # (H, 2, knot_dim)
        executed_anchor: bool,
        x_prev: torch.Tensor,          # (7, 18)
        x_next: torch.Tensor,          # (7, 18)
    ):
        """Coordinate-consistent 1-block warm-start shift (fixes P0-5 & N4!).

        - Resets warm start (`None`) whenever an anchor executed or H <= 1.
        - On raw absolute ablation (`is_abs and not use_delta_param`), repeats the last knot endpoint instead of
          appending absolute 0 (consistent with `decode_knots` hold-tail!).
        - On absolute delta domains (PushT, CW), decodes `best_knots` around `brake(x_prev)`, drops block 0,
          appends a zero-increment hold of the last planned endpoint, and re-encodes around `brake(x_next)` so
          accumulated squeeze / target coordinates are preserved faithfully!
        """
        if executed_anchor or best_knots is None or int(best_knots.shape[0]) <= 1:
            return None
        dev, dt = best_knots.device, best_knots.dtype
        if not self.is_abs:
            z1 = torch.zeros((1, self.n_knots, self.knot_dim), device=dev, dtype=dt)
            return torch.cat([best_knots[1:], z1], dim=0)
        if not self.use_delta_param:
            last_k = best_knots[-1:, 1:2, :].expand(1, self.n_knots, self.knot_dim).clone()
            return torch.cat([best_knots[1:], last_k], dim=0)
        # Decode full sequence around `brake(x_prev)` with 1 zero-increment hold-tail block, drop block 0, re-encode around `brake(x_next)`
        a_old_plus1 = self.decode_knots(best_knots[None], x_prev[None], a_anchor_pt=None, tail_blocks=1)[0]  # (H+1, 5, adim)
        a_shifted = a_old_plus1[1:]  # (H, 5, adim)
        return self.encode_seq_from_raw(a_shifted[None], x_next[None])[0].clamp(-1.0, 1.0)


# =============================================================================
# 2. Per-State Native Score S_d(x, g) & Strictly Cycle-Free Task Potential Phi_d(x, g)
# =============================================================================

def native_score_s65f(domain: str, x: torch.Tensor, goal_blocks: torch.Tensor) -> torch.Tensor:
    """Exact per-state native benchmark score `S_d(x, g) in [0, 1]` matching official task evaluation."""
    sp = OFFICIAL_SPEC_S59[domain]
    if domain in ('fetch_push', 'fetch_slide'):
        dist_m = (x[..., 1, :3] - goal_blocks[..., 0, :3]).norm(dim=-1) / float(sp['scale'])
        return (dist_m <= 0.05).to(x.dtype)
    if domain in ('ogbench_single', 'ogbench_double'):
        k_cubes = int(sp['n_targets'])
        ok = torch.ones(x.shape[:-2], device=x.device, dtype=torch.bool)
        for ci in range(k_cubes):
            dist_m = (x[..., 1 + ci, :3] - goal_blocks[..., ci, :3]).norm(dim=-1) / float(sp['scale'])
            ok = ok & (dist_m <= 0.04)
        return ok.to(x.dtype)
    if domain == 'pusht':
        return _pusht_official_iou_reward_torch(x, goal_blocks).clamp(0.0, 1.0)
    if domain in ('cw_pushing', 'cw_picking'):
        return _cw_aabb_fractional_overlap_torch(x, goal_blocks, n_blocks=1).clamp(0.0, 1.0)
    if domain == 'cw_stacking2':
        return _cw_aabb_fractional_overlap_torch(x, goal_blocks, n_blocks=2).clamp(0.0, 1.0)
    raise ValueError(f'Unknown domain={domain}')


def task_potential_s65f(domain: str, x: torch.Tensor, goal_blocks: torch.Tensor) -> torch.Tensor:
    """Smooth, strictly state-only (cycle-free!) dense task potential `Phi_d(x, g) in (0, 1]`.

    Matches the `[0, 1]` scale of `native_score_s65f` so `W_psi(s, g, tau) = clip(Phi + min(U_1, U_2), 0, 1)`
    gives dense physical guidance from step 0 and converges to exact terminal score `S_d(s_T)` with zero
    finite-horizon shaping mismatch!
    """
    sp = OFFICIAL_SPEC_S59[domain]

    if domain == 'fetch_push':
        sc = float(sp['scale'])  # 4.0 -> meters = scaled / 4.0
        p_ee = x[..., 0, :3] / sc
        p_obj = x[..., 1, :3] / sc
        p_g = goal_blocks[..., 0, :3] / sc
        vec_og = p_g - p_obj
        d_og = vec_og.norm(dim=-1)
        u_og = vec_og / (d_og.unsqueeze(-1) + 1e-4)
        # Pre-push point 4.5 cm behind the object along goal direction
        p_pre = p_obj - 0.045 * u_og
        d_ee = (p_ee - p_pre).norm(dim=-1)
        d_tot = d_og + 0.35 * d_ee
        return torch.exp(-d_tot / 0.16)

    if domain == 'fetch_slide':
        sc = float(sp['scale'])
        p_ee = x[..., 0, :3] / sc
        p_obj = x[..., 1, :3] / sc
        p_g = goal_blocks[..., 0, :3] / sc
        # Exact physical velocity (m/s) from `x[..., 1, 9:12] = v_world * dt * sc` (`dt = 0.04s`)
        v_obj_mps = (x[..., 1, 9:12] / sc) / 0.04
        v_xy = v_obj_mps[..., :2]
        spd = v_xy.norm(dim=-1, keepdim=True)
        # Coulomb friction mu=0.1 -> a_f = 0.981 m/s^2; clamp slide extrapolation to <= 0.80m for stability
        slide_disp_xy = (v_xy * spd / (2.0 * 0.981))
        slide_norm = slide_disp_xy.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        slide_disp_xy = slide_disp_xy * (slide_norm.clamp_max(0.80) / slide_norm)
        p_rest = p_obj.clone()
        p_rest[..., :2] = p_rest[..., :2] + slide_disp_xy
        d_rest = (p_rest - p_g).norm(dim=-1)
        d_now = (p_obj - p_g).norm(dim=-1)
        vec_og = p_g - p_obj
        u_og = vec_og / (d_now.unsqueeze(-1) + 1e-4)
        p_pre = p_obj - 0.055 * u_og
        d_ee = (p_ee - p_pre).norm(dim=-1)
        # Blend rest-point distance + current distance + pre-strike approach
        d_eff = 0.70 * d_rest + 0.30 * d_now + 0.25 * d_ee
        return torch.exp(-d_eff / 0.28)

    if domain == 'ogbench_single':
        sc = float(sp['scale'])
        p_ee = x[..., 0, :3] / sc
        p_obj = x[..., 1, :3] / sc
        p_g = goal_blocks[..., 0, :3] / sc
        d_og = (p_obj - p_g).norm(dim=-1)
        d_ee = (p_ee - p_obj).norm(dim=-1)
        return torch.exp(-(d_og + 0.30 * d_ee) / 0.16)

    if domain == 'ogbench_double':
        sc = float(sp['scale'])
        p_ee = x[..., 0, :3] / sc
        p1 = x[..., 1, :3] / sc
        p2 = x[..., 2, :3] / sc
        g1 = goal_blocks[..., 0, :3] / sc
        g2 = goal_blocks[..., 1, :3] / sc
        d1 = (p1 - g1).norm(dim=-1)
        d2 = (p2 - g2).norm(dim=-1)
        # Strictly state-only potential (zero cycle loop!): average object progress + EE proximity to unsolved cube
        s1 = torch.exp(-d1 / 0.16)
        s2 = torch.exp(-d2 / 0.16)
        # Soft weight toward whichever cube is farther from its goal
        w1 = (d1 / (d1 + d2 + 1e-4)).clamp(0.0, 1.0)
        d_ee_target = w1 * (p_ee - p1).norm(dim=-1) + (1.0 - w1) * (p_ee - p2).norm(dim=-1)
        return 0.42 * s1 + 0.42 * s2 + 0.16 * torch.exp(-d_ee_target / 0.18)

    if domain == 'pusht':
        # Scaled units: 1.0 == 100 px
        p_obj = x[..., 0, :2]
        p_ee = x[..., 1, :2]
        p_g = goal_blocks[..., 0, :2]
        d_og = (p_obj - p_g).norm(dim=-1)
        ang = _rot_geodesic_angle_torch(goal_blocks[..., 0, 3:9], x[..., 0, 3:9])
        vec_og = p_g - p_obj
        u_og = vec_og / (d_og.unsqueeze(-1) + 1e-4)
        p_pre = p_obj - 0.55 * u_og
        d_ee = (p_ee - p_pre).norm(dim=-1)
        iou = _pusht_official_iou_reward_torch(x, goal_blocks).clamp(0.0, 1.0)
        pot_geom = torch.exp(-(d_og + 0.45 * ang + 0.25 * d_ee) / 1.15)
        return (0.45 * iou + 0.55 * pot_geom).clamp(0.0, 1.0)

    if domain == 'cw_pushing':
        p_obj = x[..., 0, :3] * 0.065
        p_ee = x[..., 1:4, :3] * 0.065
        p_g = goal_blocks[..., 0, :3] * 0.065
        d_og = (p_obj - p_g).norm(dim=-1)
        ang = _rot_geodesic_angle_torch(goal_blocks[..., 0, 3:9], x[..., 0, 3:9])
        c_ee = p_ee.mean(dim=-2)
        d_ee = (c_ee - p_obj).norm(dim=-1)
        frac = _cw_aabb_fractional_overlap_torch(x, goal_blocks, n_blocks=1).clamp(0.0, 1.0)
        pot_g = torch.exp(-(d_og + 0.03 * ang + 0.35 * d_ee) / 0.14)
        return (0.50 * frac + 0.50 * pot_g).clamp(0.0, 1.0)

    if domain == 'cw_picking':
        p_obj = x[..., 0, :3] * 0.065
        p_ee = x[..., 1:4, :3] * 0.065
        p_g = goal_blocks[..., 0, :3] * 0.065
        d_og = (p_obj - p_g).norm(dim=-1)
        c_ee = p_ee.mean(dim=-2)
        d_ce = (c_ee - p_obj).norm(dim=-1)
        # Encourage fingers to close around cube (~0.04m radius) when near cube
        spread = (p_ee - c_ee.unsqueeze(-2)).norm(dim=-1).mean(dim=-1)
        d_spread = (spread - 0.038).abs()
        frac = _cw_aabb_fractional_overlap_torch(x, goal_blocks, n_blocks=1).clamp(0.0, 1.0)
        pot_g = torch.exp(-(d_og + 0.40 * d_ce + 0.25 * d_spread) / 0.14)
        return (0.50 * frac + 0.50 * pot_g).clamp(0.0, 1.0)

    if domain == 'cw_stacking2':
        p1 = x[..., 0, :3] * 0.065
        p2 = x[..., 1, :3] * 0.065
        p_ee = x[..., 2:5, :3] * 0.065
        c_ee = p_ee.mean(dim=-2)
        g1 = goal_blocks[..., 0, :3] * 0.065
        g2 = goal_blocks[..., 1, :3] * 0.065
        d1 = (p1 - g1).norm(dim=-1)
        d2 = (p2 - g2).norm(dim=-1)
        # Strictly smooth state-only potential (fixes CW-Stack2 discrete stage-switch loop!)
        gate1 = torch.exp(-d1 / 0.05)
        pot1 = torch.exp(-(d1 + 0.35 * (c_ee - p1).norm(dim=-1)) / 0.14)
        pot2 = torch.exp(-(d2 + 0.35 * (c_ee - p2).norm(dim=-1)) / 0.14)
        frac = _cw_aabb_fractional_overlap_torch(x, goal_blocks, n_blocks=2).clamp(0.0, 1.0)
        pot_g = 0.50 * pot1 + 0.50 * gate1 * pot2
        return (0.45 * frac + 0.55 * pot_g).clamp(0.0, 1.0)

    raise ValueError(f'Unknown domain={domain}')


def p1_subgoal_potential_s65f(domain: str, x: torch.Tensor, x_goal: torch.Tensor) -> torch.Tensor:
    """Smooth P1 subgoal score `Phi_P1(x, g_sub) in (0, 1]` matching official P1 physical tolerances."""
    oi, ei = _domain_obj_ee_slots(domain)
    spec = GOAL_TOL_PHYS_S59[domain]
    tol_scaled = float(spec['pos_tol']) / float(spec['scale_to_phys'])
    if domain == 'pusht':
        dp = (x[..., oi[0], :2] - x_goal[..., oi[0], :2]).norm(dim=-1)
        ang = _rot_geodesic_angle_torch(x_goal[..., oi[0], 3:9], x[..., oi[0], 3:9])
        dee = (x[..., ei[0], :2] - x_goal[..., ei[0], :2]).norm(dim=-1)
        # Combine exact tolerance-scaled soft indicator + gentle linear slope so far states have gradient!
        d_norm = dp / max(tol_scaled, 1e-4) + 0.65 * (ang / 0.35) + 0.12 * (dee / max(tol_scaled, 1e-4))
        return torch.exp(-0.5 * d_norm.pow(2) / 4.0) - 0.15 * d_norm
    else:
        # Match official `_subgoal_reached` max-over-objects criterion cleanly on 2-object domains!
        dp = torch.stack([(x[..., s, :3] - x_goal[..., s, :3]).norm(dim=-1) for s in oi], dim=-1).amax(dim=-1)
        dee = torch.stack([(x[..., s, :3] - x_goal[..., s, :3]).norm(dim=-1) for s in ei], dim=-1).mean(dim=-1)
        d_norm = dp / max(tol_scaled, 1e-4) + 0.12 * (dee / max(tol_scaled, 1e-4))
        return torch.exp(-0.5 * d_norm.pow(2) / 4.0) - 0.15 * d_norm


# =============================================================================
# 3. Clean Model-Agnostic MLP Critic W_psi & Distilled Prior pi_phi (NO GAT, NO Intent, NO PPO!)
# =============================================================================

class _CleanSimBaBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.ln = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.fc2 = nn.Linear(dim * 2, dim)

    def forward(self, x):
        return x + self.fc2(F.silu(self.fc1(self.ln(x))))


class ResidualTerminalValueS65F(nn.Module):
    """Twin-head residual terminal native-score critic `W_psi(s, g, tau) = clip(Phi(s, g) + min(U1, U2), 0, 1)`.

    - Strictly model-agnostic inputs: `build_goal_state_features_torch(dom, x, pro, g)` + normalized `tau`.
    - ZERO graph input, ZERO latent `z` input, ZERO intent head.
    - Hard boundary: when `tau <= 0`, returns exact `S_d(x, g)` identically!
    - Zero-initialized output heads ensure `U_psi ≈ 0` at init, so AC-MPC immediately gets clean dense
      physical guidance `Phi_d(x, g)` from episode 0 without random critic noise!
    """

    def __init__(self, domain: str, state_dim: int, hid: int = 256):
        super().__init__()
        self.domain = str(domain)
        self.state_dim = int(state_dim)
        self.max_blocks = max(1, int(OFFICIAL_NATIVE_MAX_STEPS_S65D[domain]) // BLOCK_STEPS_S59)

        def _make_u():
            net = nn.Sequential(
                nn.Linear(state_dim + 1, hid), nn.LayerNorm(hid), nn.SiLU(),
                _CleanSimBaBlock(hid), nn.LayerNorm(hid), nn.SiLU(),
                nn.Linear(hid, 1),
            )
            nn.init.zeros_(net[-1].weight)
            nn.init.zeros_(net[-1].bias)
            return net

        self.u1 = _make_u()
        self.u2 = _make_u()

    def _u_pair(self, s_feat: torch.Tensor, tau_blocks: torch.Tensor):
        tau_norm = (tau_blocks.clamp_min(0.0) / float(self.max_blocks)).unsqueeze(-1)
        inp = torch.cat([s_feat, tau_norm], dim=-1)
        return self.u1(inp).squeeze(-1), self.u2(inp).squeeze(-1)

    def forward_pair(self, x: torch.Tensor, pro: torch.Tensor, goal_blocks: torch.Tensor, tau_blocks: torch.Tensor):
        s_feat = build_goal_state_features_torch(self.domain, x, pro, goal_blocks)
        phi = task_potential_s65f(self.domain, x, goal_blocks)
        u1, u2 = self._u_pair(s_feat, tau_blocks)
        w1 = (phi + u1).clamp(0.0, 1.0)
        w2 = (phi + u2).clamp(0.0, 1.0)
        is_end = (tau_blocks <= 0.5)
        if is_end.any():
            s_nat = native_score_s65f(self.domain, x, goal_blocks)
            w1 = torch.where(is_end, s_nat, w1)
            w2 = torch.where(is_end, s_nat, w2)
        return w1, w2

    def value(self, x: torch.Tensor, pro: torch.Tensor, goal_blocks: torch.Tensor, tau_blocks: torch.Tensor) -> torch.Tensor:
        w1, w2 = self.forward_pair(x, pro, goal_blocks, tau_blocks)
        return torch.minimum(w1, w2)


class DistilledPriorPolicyS65F(nn.Module):
    """Lightweight Gaussian MLP prior `pi_phi(delta_0 | s, g, tau)` over first-block 2-knot coordinates.

    - Strictly model-agnostic inputs (`build_goal_state_features_torch` + `tau`).
    - Trained by advantage-weighted goal-conditioned BC (`exp(3*adv)` on offline Stage 65 + HER & online AC-MPC).
    - ZERO intent head, ZERO GAT, ZERO PPO!
    """

    def __init__(self, domain: str, state_dim: int, blk_param_dim: int, hid: int = 256):
        super().__init__()
        self.domain = str(domain)
        self.state_dim = int(state_dim)
        self.blk_param_dim = int(blk_param_dim)
        self.max_blocks = max(1, int(OFFICIAL_NATIVE_MAX_STEPS_S65D[domain]) // BLOCK_STEPS_S59)

        self.net = nn.Sequential(
            nn.Linear(state_dim + 1, hid), nn.LayerNorm(hid), nn.SiLU(),
            _CleanSimBaBlock(hid), nn.LayerNorm(hid), nn.SiLU(),
        )
        self.mu_head = nn.Linear(hid, blk_param_dim)
        self.logstd_head = nn.Linear(hid, blk_param_dim)
        nn.init.normal_(self.mu_head.weight, std=1e-3)
        nn.init.zeros_(self.mu_head.bias)
        nn.init.zeros_(self.logstd_head.weight)
        nn.init.constant_(self.logstd_head.bias, -1.2)

    def forward(self, x: torch.Tensor, pro: torch.Tensor, goal_blocks: torch.Tensor, tau_blocks: torch.Tensor):
        s_feat = build_goal_state_features_torch(self.domain, x, pro, goal_blocks)
        tau_norm = (tau_blocks.clamp_min(0.0) / float(self.max_blocks)).unsqueeze(-1)
        h = self.net(torch.cat([s_feat, tau_norm], dim=-1))
        mu = torch.tanh(self.mu_head(h))
        log_std = self.logstd_head(h).clamp(-3.5, 0.2)
        return mu, log_std

    def nll_loss(self, x, pro, goal_blocks, tau_blocks, target_knots_flat, weights=None):
        mu, log_std = self.forward(x, pro, goal_blocks, tau_blocks)
        std = log_std.exp()
        nll = 0.5 * (((target_knots_flat - mu) / (std + 1e-6)).pow(2) + 2.0 * log_std).mean(dim=-1)
        if weights is not None:
            return (nll * weights).sum() / weights.sum().clamp_min(1e-6)
        return nll.mean()


# =============================================================================
# 4. Unified World Model Adapter (B1 + All S65f Variants + 3 Canonical Baselines + Interventions + F1')
# =============================================================================

class UnifiedWMAdapterS65F:
    """Single clean rollout adapter supporting all canonical WMs, B1 ablations, causal interventions & P2 F1'."""

    def __init__(
        self,
        model_name: str,
        seed: int = 6501,
        steps: int = 5000,
        eff_bs: int = 128,
        cf_mode: str = 'prospective',
        device: str = 'cuda:0',
        force_zero_contact_gate: bool = False,
        no_history: bool = False,
    ):
        self.model_name = str(model_name)
        self.seed = int(seed)
        self.steps = int(steps)
        self.eff_bs = int(eff_bs)
        self.cf_mode = str(cf_mode)
        self.dev = torch.device(device)
        self.force_zero_contact_gate = bool(force_zero_contact_gate)
        self.no_history = bool(no_history)
        self._meta_cache = {}

        self.is_hold = (model_name == 'semantic_hold_a0')
        self.is_prior_only = (model_name == 'prior_only')
        self.is_whatif = False
        self.is_cf_jepa = False
        self.is_jepa = False
        self.raw = None
        self.rd = None
        self.ckpt_path = None

        if self.is_hold or self.is_prior_only:
            return

        if model_name == 'b1_canon':
            if int(seed) == 6501:
                p = RES_S65D / 'wm_s65d_tierB1_no_eng_geom_no_inv.pt'
            else:
                p = ckpt_path_s65e('b1_canon', seed=seed, steps=steps, eff_bs=eff_bs)
            ck = torch.load(p, map_location='cpu', weights_only=False)
            m = AblationWhatIfV92Tier(**ck['model_cfg']).to(self.dev)
            m.load_state_dict(ck['state_dict'], strict=True)
            self.raw = m.eval()
            self.is_whatif = True
            self.ckpt_path = str(p)
        elif model_name == 'ab_v92_no_inv':
            m, _, _ = load_any_v92_model('ab_v92_no_inv', self.dev)
            self.raw = m.eval()
            self.is_whatif = True
            self.ckpt_path = str(ROOT / 'results/stage65/wm_s65_ab_v92_no_inv.pt')
        elif model_name in B1_ABLATION_SPECS_S65F:
            m, _ = load_b1_ablation_s65f(model_name, self.dev, seed=seed)
            self.raw = m.eval()
            self.is_whatif = True
            self.ckpt_path = str(ROOT / f'results/stage65f/checkpoints/wm_s65f_{model_name}_s{seed}.pt')
        elif model_name in ('cf_jepa_canon', 'cf_jepa_canon_20k'):
            st_u = 20000 if model_name == 'cf_jepa_canon_20k' else steps
            bs_u = 256 if model_name == 'cf_jepa_canon_20k' else eff_bs
            p = ckpt_path_s65e('cf_jepa_canon', seed=seed, steps=st_u, eff_bs=bs_u)
            ck = torch.load(p, map_location='cpu', weights_only=False)
            m = PaperAlignedCFJEPAS65(act_block_dim=BLOCK_FLAT_DIM_S57).to(self.dev)
            m.load_state_dict(ck['model_state'], strict=True)
            self.raw = m.eval()
            self.is_cf_jepa = True
            self.ckpt_path = str(p)
        elif model_name in ('fork_jepa_canon', 'lewm_canon', 'fork_jepa_s65d_5k_matched'):
            if model_name == 'fork_jepa_s65d_5k_matched':
                p = RES_S65D / 'wm_s65d_fork_jepa_s65d_5k_matched.pt'
                use_fork = True
            else:
                p = ckpt_path_s65e(model_name, seed=seed, steps=steps, eff_bs=eff_bs)
                use_fork = (model_name == 'fork_jepa_canon')
            ck = torch.load(p, map_location='cpu', weights_only=False)
            m = PaperAlignedJEPAS59(act_block_dim=BLOCK_FLAT_DIM_S57, with_lookback=use_fork).to(self.dev)
            m.load_state_dict(ck['model_state'], strict=True)
            rd = FrozenRidgeStateDecoderS63().to(self.dev)
            rd.load_state_dict(ck['ridge_decoder_state'], strict=True)
            self.raw = m.eval()
            self.rd = rd.eval()
            self.is_jepa = True
            self.ckpt_path = str(p)
        else:
            raise ValueError(f'Unknown model_name={model_name}')

        if self.force_zero_contact_gate and self.is_whatif:
            # In-loop causal intervention: zero all dynamic contact gates (e_con := 0) cleanly!
            with torch.no_grad():
                if hasattr(self.raw, 'use_gate_schedule'):
                    self.raw.use_gate_schedule = True
                self.raw.edge_gate.weight.zero_()
                self.raw.edge_gate.bias.fill_(-100.0)

    def _get_static(self, dom: str, obs_d: dict):
        if dom not in self._meta_cache:
            role = torch.as_tensor(obs_d['role'], device=self.dev, dtype=torch.float32)[None]
            parts = torch.as_tensor(obs_d['parts'], device=self.dev, dtype=torch.float32)[None]
            pmask = torch.as_tensor(obs_d['part_mask'], device=self.dev, dtype=torch.float32)[None]
            om = torch.as_tensor(obs_d['obs_mask'], device=self.dev, dtype=torch.float32)[None]
            attr, valid = extract_attr_s57(dict(role=role, parts=parts, part_mask=pmask))
            dom_t = torch.tensor([DOMAIN_TO_ID[dom]], device=self.dev, dtype=torch.long)
            self._meta_cache[dom] = (attr, valid, om, dom_t)
        return self._meta_cache[dom]

    @torch.no_grad()
    def prepare_root(self, dom: str, obs_d: dict, override_z_cache: dict = None):
        attr, valid, om, dom_t = self._get_static(dom, obs_d)
        x0 = torch.as_tensor(obs_d['x'], device=self.dev, dtype=torch.float32)[None]
        p0 = torch.as_tensor(obs_d['proprio'], device=self.dev, dtype=torch.float32)[None]
        obs_hist = torch.as_tensor(obs_d['obs_hist'], device=self.dev, dtype=torch.float32)[None]
        act_hist_raw = torch.as_tensor(obs_d['act_hist_raw'], device=self.dev, dtype=torch.float32)[None]
        hist_valid = torch.as_tensor(obs_d['hist_valid'], device=self.dev, dtype=torch.float32)[None]
        ent_hist = torch.as_tensor(obs_d['ent_hist'], device=self.dev, dtype=torch.float32)[None]
        pro_hist = torch.as_tensor(obs_d['pro_hist'], device=self.dev, dtype=torch.float32)[None]
        act_hist_node = torch.as_tensor(obs_d['act_hist_node'], device=self.dev, dtype=torch.float32)[None]

        if self.no_history:
            obs_hist = obs_hist[:, 2:3].expand(-1, 3, -1).clone()
            ent_hist = ent_hist[:, 2:3].expand(-1, 3, -1, -1).clone()
            pro_hist = pro_hist[:, 2:3].expand(-1, 3, -1).clone()
            act_hist_raw = torch.zeros_like(act_hist_raw)
            act_hist_node = torch.zeros_like(act_hist_node)
            hist_valid = torch.tensor([[0.0, 0.0, 1.0]], device=self.dev, dtype=torch.float32)

        ctx = dict(
            dom=dom, attr=attr, valid=valid, om=om, dom_t=dom_t,
            x0=x0, p0=p0, obs_hist=obs_hist, act_hist_raw=act_hist_raw,
            hist_valid=hist_valid, ent_hist=ent_hist, pro_hist=pro_hist, act_hist_node=act_hist_node,
        )
        if self.is_whatif:
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.dev.type == 'cuda')):
                cache = self.raw.abduct_cached(
                    ent_hist, pro_hist, act_hist_node, attr, valid, dom_t,
                    prev_mem=None, hist_valid=hist_valid,
                )
            if override_z_cache is not None:
                cache = dict(cache)
                cache['z_kin'] = override_z_cache['z_kin'].to(self.dev)
                cache['z_con'] = override_z_cache['z_con'].to(self.dev)
            ctx['cache'] = cache
        return ctx

    def recompute_prior_g(self, x0: torch.Tensor, attr: torch.Tensor, cache: dict) -> torch.Tensor:
        """Exact model-aware `prior_g` recomputation matching BOTH raw (`b1_canon`/S65f) and SE(2) (`ab_v92_no_inv`) paths."""
        b, n = int(x0.shape[0]), N_SLOTS_S57
        if getattr(self.raw, 'prior_graph_head', None) is None or (hasattr(self.raw, 'use_graph') and not self.raw.use_graph):
            return x0.new_zeros((b, n, n))
        pos = x0[:, :, 0:3]
        vel = x0[:, :, 9:12]
        rel_p = pos[:, None, :, :] - pos[:, :, None, :]
        rel_v = vel[:, None, :, :] - vel[:, :, None, :]
        dist = (rel_p * rel_p).sum(dim=-1, keepdim=True).add(1e-6).sqrt()
        speed = (rel_v * rel_v).sum(dim=-1, keepdim=True).add(1e-6).sqrt()
        closing = (rel_p * rel_v).sum(dim=-1, keepdim=True) / (dist + 0.05)
        # Explicit dispatch (fixes Claude Pass-2 N1): AblationWhatIfB1S65F ALWAYS uses raw rel_p/rel_v!
        use_eng = bool(getattr(self.raw, 'use_eng_geom', not isinstance(self.raw, AblationWhatIfB1S65F)))
        if use_eng:
            er_x, er_y = _se2_edge_basis(rel_p, rel_v)
            rel_p_f = _world_to_se2(rel_p, er_x, er_y)
            rel_v_f = _world_to_se2(rel_v, er_x, er_y)
        else:
            rel_p_f, rel_v_f = rel_p, rel_v
        role = attr[..., :ROLE_DIM_S57]
        h_c0 = cache['h_con0']
        z_c = cache['z_con']
        hi = h_c0[:, :, None, :].expand(b, n, n, h_c0.shape[-1])
        hj = h_c0[:, None, :, :].expand(b, n, n, h_c0.shape[-1])
        zi = z_c[:, :, None, :].expand(b, n, n, z_c.shape[-1])
        zj = z_c[:, None, :, :].expand(b, n, n, z_c.shape[-1])
        ri = role[:, :, None, :].expand(b, n, n, ROLE_DIM_S57)
        rj = role[:, None, :, :].expand(b, n, n, ROLE_DIM_S57)
        de_bn = cache['dom_emb_bn']
        if de_bn.shape[-1] > 0:
            de = de_bn[:, :, None, :].expand(b, n, n, de_bn.shape[-1])
            g_in = torch.cat([hi, hj, zi, zj, ri, rj, rel_p_f, rel_v_f, dist, speed, closing, de], dim=-1)
        else:
            g_in = torch.cat([hi, hj, zi, zj, ri, rj, rel_p_f, rel_v_f, dist, speed, closing], dim=-1)
        return torch.sigmoid(self.raw.prior_graph_head(g_in).squeeze(-1)) * cache['m_contact']

    @torch.no_grad()
    def apply_f1_prime_retry_reabduction(
        self,
        root_ctx: dict,
        a_attempt_raw: np.ndarray,
        obs_attempt_next: dict,
    ) -> dict:
        """Claude Round-1 F1' Cache-Surgery Retry Re-Abduction (for P2 Table 16 attempts 2 & 3).

        Constructs the 2-transition feedback window `[x_{t-1} ->(a_{t-1})-> x_t ->(a_att)-> x_att_next]`,
        extracts updated physical latents `(z_kin_fb, z_con_fb)`, and performs exact cache surgery on `root_ctx`:
          - Replaces ONLY `z_kin`, `z_con`, and recomputes `prior_g` at the TRUE root `x_t`;
          - Strictly keeps `h_kin0`, `h_con0`, `v_carry0`, `a_hist_last` from the TRUE root `x_t`!
        """
        if not self.is_whatif:
            return root_ctx
        dom = root_ctx['dom']
        x_next_t = torch.as_tensor(obs_attempt_next['x'], device=self.dev, dtype=torch.float32)[None, None]
        p_next_t = torch.as_tensor(obs_attempt_next['proprio'], device=self.dev, dtype=torch.float32)[None, None]
        a_att_node = torch.from_numpy(
            block_raw_to_pure_graph_node_action(dom, np.asarray(a_attempt_raw, dtype=np.float32)[None])
        ).to(self.dev, dtype=torch.float32)[None]  # (1, 1, 5, 7, 7)

        eh_fb = torch.cat([root_ctx['ent_hist'][:, 1:3], x_next_t], dim=1)  # (1, 3, 7, 18)
        ph_fb = torch.cat([root_ctx['pro_hist'][:, 1:3], p_next_t], dim=1)  # (1, 3, 24)
        ah_fb = torch.cat([root_ctx['act_hist_node'][:, 1:2], a_att_node], dim=1)  # (1, 2, 5, 7, 7)
        hv_fb = torch.stack([
            root_ctx['hist_valid'][:, 1],
            root_ctx['hist_valid'][:, 2],
            torch.ones_like(root_ctx['hist_valid'][:, 2]),
        ], dim=1)

        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.dev.type == 'cuda')):
            fb_cache = self.raw.abduct_cached(
                eh_fb, ph_fb, ah_fb, root_ctx['attr'], root_ctx['valid'], root_ctx['dom_t'],
                prev_mem=None, hist_valid=hv_fb,
            )
            # Cache surgery: keep true root kinematic/velocity state, update ONLY abducted physics latents!
            new_cache = dict(root_ctx['cache'])
            new_cache['z_kin'] = fb_cache['z_kin']
            new_cache['z_con'] = fb_cache['z_con']
            new_cache['prior_g'] = self.recompute_prior_g(root_ctx['x0'], root_ctx['attr'], new_cache)

        out_ctx = dict(root_ctx)
        out_ctx['cache'] = new_cache
        return out_ctx

    @torch.no_grad()
    def predict_cf_jepa_factual_one_step_z(self, root_ctx: dict, a_exec_raw: np.ndarray):
        if not self.is_cf_jepa:
            return None
        adim = int(OFFICIAL_SPEC_S59[root_ctx['dom']]['act_dim'])
        a_np = np.asarray(a_exec_raw, dtype=np.float32)[None, None, None]  # (1, 1, 1, 5, adim)
        a_pad_np, _ = pad_act_block_s57(a_np, adim, flat=False)
        a_pad = torch.from_numpy(a_pad_np).to(self.dev, dtype=torch.float32)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.dev.type == 'cuda')):
            out = self.raw.rollout_cf(
                root_ctx['obs_hist'], root_ctx['act_hist_raw'], a_pad,
                root_ctx['om'], root_ctx['dom_t'], hist_valid=root_ctx['hist_valid'], mode='factual',
            )
        return out['z_seq'][0, 0, 0].float()

    @torch.no_grad()
    def encode_cf_jepa_obs_z(self, root_ctx: dict, obs_pad: np.ndarray):
        if not self.is_cf_jepa:
            return None
        o_t = torch.as_tensor(obs_pad, device=self.dev, dtype=torch.float32)[None]
        return self.raw.encode_frozen(o_t, root_ctx['om'], root_ctx['dom_t'])[0].float()

    @torch.no_grad()
    def rollout_candidates(
        self,
        r_ctx: dict,
        a_cands_ph: torch.Tensor,   # (P, H, 5, adim)
        cf_mode: str = None,
        obs_b0_h1_pad=None,
        a_b0_h1_raw=None,
        custom_u_res_z=None,
    ) -> dict:
        """Roll out `P` candidate action sequences of horizon `H` blocks in one batched pass.

        Returns `dict(pose=(P, H, 7, 18), proprio=(P, H, 24), e_prob_max=(P, H, 7, 7) or None)`.
        """
        dom = r_ctx['dom']
        adim = int(OFFICIAL_SPEC_S59[dom]['act_dim'])
        a_t = a_cands_ph.to(self.dev, dtype=torch.float32)

        if self.is_whatif:
            a_node = block_raw_to_pure_graph_node_action(dom, a_t)[None]
            gs_use = 0.0 if self.force_zero_contact_gate else 0.25
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.dev.type == 'cuda')):
                out = self.raw.rollout_from_cache(
                    r_ctx['x0'], r_ctx['p0'], a_node, r_ctx['attr'], r_ctx['valid'], r_ctx['dom_t'],
                    r_ctx['cache'], gate_soft=gs_use, gate_warmup=False, return_inv=False,
                )
            return dict(
                pose=out['pose'][0].float(),
                proprio=out['proprio'][0].float(),
                e_prob_max=(out['e_prob_max'][0].float() if 'e_prob_max' in out else out['e_prob'][0].float()),
            )

        a_pad, _ = pad_act_block_s57(a_t[None], adim, flat=False)

        if self.is_jepa:
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.dev.type == 'cuda')):
                dec = decode_jepa_rollout_s65(
                    self.raw, self.rd, r_ctx['obs_hist'], r_ctx['act_hist_raw'], a_pad,
                    r_ctx['om'], r_ctx['dom_t'], hist_valid=r_ctx['hist_valid'],
                )
            xp, pp = official_obs_to_pure_graph_torch_s59(dom, dec['obs_seq'][0].float())
            return dict(pose=xp, proprio=pp, e_prob_max=None)

        mode_use = cf_mode if cf_mode is not None else self.cf_mode
        if mode_use == 'eq6_hindsight' and obs_b0_h1_pad is not None and a_b0_h1_raw is not None:
            z_b0_true = self.encode_cf_jepa_obs_z(r_ctx, obs_b0_h1_pad)
            z_b0_hat = self.predict_cf_jepa_factual_one_step_z(r_ctx, a_b0_h1_raw)
            u_use = (z_b0_true - z_b0_hat) * r_ctx['om'][0].float()
            raw_mode = 'factual'
        elif mode_use == 'cached_residual' and custom_u_res_z is not None:
            u_use = custom_u_res_z
            raw_mode = 'factual'
        else:
            u_use = None
            raw_mode = mode_use

        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.dev.type == 'cuda')):
            out = self.raw.rollout_cf(
                r_ctx['obs_hist'], r_ctx['act_hist_raw'], a_pad,
                r_ctx['om'], r_ctx['dom_t'], hist_valid=r_ctx['hist_valid'], mode=raw_mode,
            )
        z_seq = out['z_seq'][0].float()
        if u_use is not None:
            z_seq = z_seq.clone()
            z_seq[:, 0] = z_seq[:, 0] + u_use[None]
            obs_seq = self.raw.decode_frozen(z_seq[None], r_ctx['om'], r_ctx['dom_t'])[0].float()
        else:
            obs_seq = out['obs_seq'][0].float()
        xp, pp = official_obs_to_pure_graph_torch_s59(dom, obs_seq)
        return dict(pose=xp, proprio=pp, e_prob_max=None)

    @torch.no_grad()
    def rollout_closed_loop_prior_knots(
        self,
        r_ctx: dict,
        codec: ActionCodecS65F,
        prior_policy: DistilledPriorPolicyS65F,
        goal_blocks_t: torch.Tensor,
        horizon: int,
        tau_blocks: int,
        n_rollouts: int = 32,
        a_anchor_pt: torch.Tensor = None,
    ) -> torch.Tensor:
        """Generate `n_rollouts` closed-loop policy knot sequences `(n_rollouts, H, 2, knot_dim)` in `brake(x_0)` frame.

        Each step `hi` decodes `prior_policy(x_cur)` relative to `brake(x_cur)` (matching training coordinates!),
        then re-encodes the full imagined action sequence into cumulative knots relative to `brake(x_0)`.
        """
        dev = self.dev
        x_cur = r_ctx['x0'].expand(n_rollouts, -1, -1).clone()
        p_cur = r_ctx['p0'].expand(n_rollouts, -1).clone()
        gb_exp = goal_blocks_t[None].expand(n_rollouts, -1, -1)

        a_seq_so_far = []
        for hi in range(int(horizon)):
            tau_h = torch.full((n_rollouts,), float(max(1, int(tau_blocks) - hi)), device=dev, dtype=torch.float32)
            mu, log_std = prior_policy(x_cur, p_cur, gb_exp, tau_h)
            std = log_std.exp()
            eps = torch.randn_like(mu)
            eps[0].zero_()
            k_flat = (mu + std * eps).clamp(-1.0, 1.0)
            k_h = k_flat.reshape(n_rollouts, codec.n_knots, codec.knot_dim)

            # Decode block `hi` around `brake(x_cur)` (matches prior BC training target frame!)
            a_anc_cur = codec.anchor_point_from_state(x_cur)
            a_blk_h = codec.decode_knots(k_h[:, None], x_cur, a_anchor_pt=a_anc_cur, tail_blocks=0)  # (N, 1, 5, adim)
            a_seq_so_far.append(a_blk_h)
            if hi < int(horizon) - 1:
                a_cat = torch.cat(a_seq_so_far, dim=1)
                out_h = self.rollout_candidates(r_ctx, a_cat)
                x_cur = out_h['pose'][:, -1]
                p_cur = out_h['proprio'][:, -1]

        a_full = torch.cat(a_seq_so_far, dim=1)  # (n_rollouts, H, 5, adim)
        x0_exp = r_ctx['x0'].expand(n_rollouts, -1, -1)
        return codec.encode_seq_from_raw(a_full, x0_exp, a_anchor_pt=a_anchor_pt).clamp(-1.0, 1.0)


# =============================================================================
# 5. Single Unified AC-MPC Solver (Shared Across P1, P2, P3!)
# =============================================================================

@torch.no_grad()
def solve_ac_mpc_s65f(
    adapter: UnifiedWMAdapterS65F,
    codec: ActionCodecS65F,
    r_ctx: dict,
    score_rollout_fn,                 # callable(rollout_out, a_cands_ph, knots_cands) -> J: (P,) HIGHER IS BETTER!
    horizon: int,
    tail_blocks: int = 0,
    num_samples: int = 256,
    num_elites: int = 24,
    n_iters: int = 5,
    beta: float = 2.0,
    warm_knots: torch.Tensor = None,  # (H, 2, knot_dim) or None
    prev_action_end: torch.Tensor = None,  # (adim,) previous command for ZOH anchor (optional)
    prior_policy: DistilledPriorPolicyS65F = None,
    goal_blocks_t: torch.Tensor = None,
    tau_blocks: int = 10,
    n_prior_rollouts: int = 32,
    use_anchors: bool = True,
    kl_lambda: float = 0.0,
    kl_center_mode: str = 'zero',
    kl_inv_var: torch.Tensor = None,
    kappa_gate: float = 0.0,
    cf_mode: str = None,
    obs_b0_h1_pad=None,
    a_b0_h1_raw=None,
    custom_u_res_z=None,
    seed: int = 0,
):
    """Unified AC-MPC Trajectory Optimizer used identically across P1, P2, and P3.

    Returns dict:
      - `a_exec`: `(5, adim)` torch float32 action block to execute
      - `best_knots`: `(H, 2, knot_dim)` best planned knots for warm-starting next step
      - `executed_anchor`: bool (True if anchor won or kappa gate fired)
      - `delta_j_best`: float (`J_best - J_anchor`)
      - `j_best`, `j_anchor`: floats
    """
    dev = adapter.dev
    torch.manual_seed(int(seed))
    h_len = int(horizon)
    l_tail = int(tail_blocks)
    x0 = r_ctx['x0'][0]  # (7, 18)
    brake_pt = codec.anchor_point_from_state(x0)  # (adim,) undithered
    has_zoh = (prev_action_end is not None) and codec.is_abs
    zoh_pt = prev_action_end.to(dev, dtype=torch.float32) if has_zoh else brake_pt

    # Always construct physical Brake and ZOH anchor sequences explicitly regardless of `use_delta_param` (fixes P0-6!)
    a_brake_seq = codec.make_explicit_anchor_seq(x0[None], h_len + l_tail, a_anchor_pt=None)          # (1, H+L, 5, adim)
    a_zoh_seq = codec.make_explicit_anchor_seq(x0[None], h_len + l_tail, a_anchor_pt=zoh_pt[None]) if has_zoh else a_brake_seq
    a_brake_blk0 = a_brake_seq[0, 0]
    a_zoh_blk0 = a_zoh_seq[0, 0]

    sigma0 = codec.default_sigma0(dev)  # (2, knot_dim)
    if warm_knots is not None and tuple(warm_knots.shape) == (h_len, codec.n_knots, codec.knot_dim):
        cur_mean = warm_knots.to(dev, dtype=torch.float32).clone()
    else:
        cur_mean = torch.zeros((h_len, codec.n_knots, codec.knot_dim), device=dev, dtype=torch.float32)
    cur_std = sigma0[None].expand(h_len, -1, -1).clone()

    # Pre-generate closed-loop prior rollouts once at iter 0 (TD-MPC2 style; index 0 is deterministic mu_pi!)
    prior_knots = None
    prior_mean_knots = None
    if prior_policy is not None and goal_blocks_t is not None and int(n_prior_rollouts) > 0:
        prior_knots = adapter.rollout_closed_loop_prior_knots(
            r_ctx, codec, prior_policy, goal_blocks_t, h_len, tau_blocks,
            n_rollouts=int(n_prior_rollouts), a_anchor_pt=brake_pt,
        )
        prior_mean_knots = prior_knots[0].detach().clone()

    def _kl_pen(k_t: torch.Tensor) -> torch.Tensor:
        if kl_lambda <= 0.0:
            return torch.zeros((k_t.shape[0],), device=dev, dtype=torch.float32)
        if str(kl_center_mode) == 'prior_mean' and prior_mean_knots is not None:
            k_ref = k_t - prior_mean_knots[None].to(k_t.device, dtype=k_t.dtype)
        elif codec.is_abs and (not codec.use_delta_param):
            # In raw absolute no-delta mode, center KL on physical brake_pt instead of arena center 0 (fixes N4!)
            k_ref = k_t - brake_pt.view(1, 1, 1, -1)
        else:
            k_ref = k_t
        if kl_inv_var is not None:
            iv = kl_inv_var.to(dev, dtype=torch.float32).view(1, 1, 1, -1)
            return 0.5 * float(kl_lambda) * (k_ref.pow(2) * iv).mean(dim=(1, 2, 3))
        return 0.5 * float(kl_lambda) * k_ref.pow(2).mean(dim=(1, 2, 3))

    # Evaluate Brake & ZOH anchors OUTSIDE the MPPI knot elite/mean pool WITH SYMMETRIC `_kl_pen`!
    # (Matches fixed `clean_ac_mpc.py`: ZOH anchor knots are encoded in the exact codec frame so both Brake
    # and ZOH pay the exact same `_kl_pen` as active candidates, eliminating conservative anchor bias!)
    j_brake = -float('inf')
    j_zoh = -float('inf')
    if use_anchors:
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

    # Track global best active (non-anchor) candidate across all iterations
    best_j = -float('inf')
    best_knots = cur_mean.clone()
    best_a_blk0 = None

    for it in range(int(n_iters)):
        n_fixed = 0
        fixed_knots = []
        fixed_actions = []

        # Current mean candidate (always evaluated directly in its true knot coordinate frame!)
        k_mu = cur_mean[None].clamp(-1.0, 1.0)
        fixed_knots.append(k_mu)
        fixed_actions.append(codec.decode_knots(k_mu, x0[None], a_anchor_pt=brake_pt[None], tail_blocks=l_tail))
        n_fixed += 1

        # Closed-loop prior rollouts on iteration 0
        if it == 0 and prior_knots is not None:
            fixed_knots.append(prior_knots)
            fixed_actions.append(codec.decode_knots(prior_knots, x0[None], a_anchor_pt=brake_pt[None], tail_blocks=l_tail))
            n_fixed += int(prior_knots.shape[0])

        n_rand = max(8, int(num_samples) - n_fixed)
        noise = sample_beta_colored_noise(
            1, n_rand, h_len * codec.n_knots, codec.knot_dim, beta=float(beta), device=dev,
        ).reshape(n_rand, h_len, codec.n_knots, codec.knot_dim)
        k_rand = (cur_mean[None] + cur_std[None] * noise).clamp(-1.0, 1.0)
        a_rand = codec.decode_knots(k_rand, x0[None], a_anchor_pt=brake_pt[None], tail_blocks=l_tail)

        all_knots = torch.cat(fixed_knots + [k_rand], dim=0)
        all_actions = torch.cat(fixed_actions + [a_rand], dim=0)

        out = adapter.rollout_candidates(
            r_ctx, all_actions, cf_mode=cf_mode,
            obs_b0_h1_pad=obs_b0_h1_pad, a_b0_h1_raw=a_b0_h1_raw, custom_u_res_z=custom_u_res_z,
        )
        j_raw = score_rollout_fn(out, all_actions, all_knots)
        j_tot = j_raw - _kl_pen(all_knots)

        # Strictly finite elite selection (MAXIMIZING J!)
        el_vals, el_idx, n_fin = select_finite_elites_s65d(j_tot, int(num_elites), largest=True)
        if n_fin == 0:
            continue

        top_v = float(el_vals[0].item())
        top_i = int(el_idx[0].item())
        if top_v > best_j:
            best_j = top_v
            best_knots = all_knots[top_i].clone()
            best_a_blk0 = all_actions[top_i, 0].clone()

        # MPPI softmax weights over finite elites (note: subtracting max is purely for numerical stability)
        el_knots = all_knots[el_idx]
        tau_w = max(1e-3, float(el_vals.std(unbiased=False).item()) if int(el_vals.numel()) > 1 else 1e-3)
        w = ((el_vals - el_vals.max()) / tau_w).softmax(dim=0)
        n_mu = (w[:, None, None, None] * el_knots).sum(dim=0)
        n_sd = ((w[:, None, None, None] * (el_knots - n_mu[None]).pow(2)).sum(dim=0) + 1e-4).sqrt().clamp(0.02, 0.85)
        cur_mean = 0.25 * cur_mean + 0.75 * n_mu
        cur_std = 0.25 * cur_std + 0.75 * n_sd

    # Final evaluation comparing {cur_mean, best_elite} against exact {Brake anchor, ZOH anchor}
    if best_a_blk0 is None:
        best_a_blk0 = a_brake_blk0.clone()

    k_mu_fin = cur_mean[None].clamp(-1.0, 1.0)
    a_mu_fin = codec.decode_knots(k_mu_fin, x0[None], a_anchor_pt=brake_pt[None], tail_blocks=l_tail)
    out_mu = adapter.rollout_candidates(
        r_ctx, a_mu_fin, cf_mode=cf_mode,
        obs_b0_h1_pad=obs_b0_h1_pad, a_b0_h1_raw=a_b0_h1_raw, custom_u_res_z=custom_u_res_z,
    )
    j_mu_v = float((score_rollout_fn(out_mu, a_mu_fin, k_mu_fin) - _kl_pen(k_mu_fin))[0].item())
    if math.isfinite(j_mu_v) and j_mu_v > best_j:
        best_j = j_mu_v
        best_knots = cur_mean.clamp(-1.0, 1.0).clone()
        best_a_blk0 = a_mu_fin[0, 0].clone()

    # Choose best anchor between Brake and ZOH (when anchors enabled)
    if use_anchors:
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

    # Apply fixed uncalibrated predicted-gain safety filter `kappa_gate` (NOT a true-gain guarantee!)
    executed_anchor = False
    if use_anchors and (not math.isfinite(best_j) or delta_j <= float(kappa_gate)):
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
    )
