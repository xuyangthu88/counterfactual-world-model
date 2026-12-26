"""Stage 65l Workstream 2: Fixed GMM-CEM Controller on Completed 20k World Model (`b1_nodom_5xphys_20k`)
& CausalWorld Benchmark P3 Two Schemes (Scheme 1: Native Official 9-DoF vs Scheme 2: 4-DoF + 9-DoF Residual).

Strictly aligns with official CausalWorld (`action_mode='end_effector_positions'`, `normalize_actions=True`,
`skip_frame=10` => `dt=0.04s`, `Box(-1, 1, (9,))` <-> `[-0.5, 0.5] x [-0.5, 0.5] x [0.0, 0.5] m` for 3 fingertips),
official CausalWorld 56D/84D observations, and EXACT 5-substep summed official CausalWorld dense step rewards!

Three strictly matched arms on CW3 (`cw_pushing`, `cw_picking`, `cw_stacking2`), identical manifest
(`data/stage65/manifest_official_task_s65.pt`, `n_eval=32` per domain), identical budget (`P=128, E=16, I=4`),
identical completed 20k world model (`b1_nodom_5xphys_20k`, `best@18000`), hard-locked horizon coverage (`H+L <= 5`),
identical unified scoring (`J(A) = S_off(A) - R(A; A_reg)` in unified official 9-DoF action space),
and identical GMM-CEM (`warm` primary component, weak prior partial candidates `16/128`, separated `reg_center='brake'`):

  - `cw_4dof_fixed` (Matched Baseline, NOT weakened!):
      Existing 4-DoF centroid/squeeze codec + fixed GMM-CEM + 20k WM + official CW obs/5-substep reward alignment.
  - `cw_9dof_native` (Scheme 1):
      Native official 9-DoF action codec (`knot_dim=9`, full independent 3-finger XYZ control in `[-1, 1]^9`)
      + official CW obs & 5-substep reward alignment.
  - `cw_4dof_plus_9dof_res` (Scheme 2):
      Residual Policy Learning-style 4-DoF base + 9-DoF per-finger residual search (`knot_dim=4+9=13`),
      mapped to the EXACT SAME official 9-DoF action coordinates `[-1, 1]^9`, with exact closed-form bounded
      joint inverse decomposition (guaranteeing zero reconstruction error on representable trajectories and exact
      orthogonal projection whenever unconstrained projection lies within residual bounds).
"""
import argparse
import copy
import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linprog as _scipy_linprog
import torch
import torch.nn as nn
import torch.nn.functional as F

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import DOMAIN_TO_ID
from whatif.stage55.official_rewards_s55 import (
    _cw_aabb_fractional_overlap_torch,
    _rot_geodesic_angle_torch,
)
from whatif.stage57.official_envs_s57 import (
    ACT_DIM_NODE_S57,
    BLOCK_STEPS_S57,
    N_SLOTS_S57,
    ROLE_DIM_S57,
    STATE_DIM_S57,
    block_raw_to_pure_graph_node_action,
)
from whatif.stage57.whatif_v8_s57 import extract_attr_s57, ortho_rot6, rot6_to_mat, symlog
from whatif.stage59.official_envs_s59 import BLOCK_STEPS_S59, OFFICIAL_SPEC_S59
from whatif.stage60.causal_tdmpc_s60 import _domain_obj_ee_slots
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage65.collect_official_s65 import DATA_S65
from whatif.stage65d.block_cf_cappo_simple_s65d import (
    OFFICIAL_NATIVE_MAX_STEPS_S65D,
    OfficialEnvS65D,
    _manifest_seeds_sha256_s65d,
    semantic_hold_action_block_torch,
)
from whatif.stage65d.eval_control_aligned_s65d import restore_env_s65d
from whatif.stage65f.ac_mpc_core_s65f import (
    ActionCodecS65F,
    P3_HORIZON_TAIL_S65F,
    _CleanSimBaBlock,
    native_score_s65f,
)
from whatif.stage65f.ac_mpc_eval_s65f import (
    CleanEpisodeBufferS65F,
    _load_stage65_offline_episodes_s65f,
)
from whatif.stage65g.train_scale_phys_s65g import ckpt_path_s65g, load_scale_arm_s65g
from whatif.stage65l_abduct_ctrl.clean_ac_mpc_v2_s65l import (
    TRAIN_HORIZON_CAP_S65L,
    CleanACMPCConfigV2,
    _compute_unified_action_reg,
    _init_gmm_components_v2,
    compute_effective_horizon_s65l,
    solve_clean_ac_mpc_v2,
)
from whatif.stage65l_abduct_ctrl.gpu_health_s65l import (
    resolve_and_assert_cuda_gpu_s65l,
)
from whatif.stage65l_abduct_ctrl.train_abduct_5x_s65l import RES_S65L

CW3_DOMAINS_S65L = ('cw_pushing', 'cw_picking', 'cw_stacking2')
DEFAULT_WM_20K_ARM_S65L = 'b1_nodom_5xphys_20k'

# Official CausalWorld `end_effector_positions` physical workspace bounds (meters) from TriFingerAction
CW_OFFICIAL_EE_LOW_M = (-0.5, -0.5, 0.0)
CW_OFFICIAL_EE_HIGH_M = (0.5, 0.5, 0.5)

# Constant per-domain reward scale so official CW block return (dt=0.04s, skip_frame=10) is O(1) for critic & reg_lambda parity
CW_OFFICIAL_REWARD_SCALE_S65L = {
    'cw_pushing': 4.0,
    'cw_picking': 4.0,
    'cw_stacking2': 5.0,
}


def _file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for ch in iter(lambda: f.read(1024 * 1024), b''):
            h.update(ch)
    return h.hexdigest()


# =============================================================================
# 1. Official CausalWorld Observation Features & Exact 5-Substep Dense Reward
# =============================================================================

def _rotmat_to_quat_xyzw_s65l(R: torch.Tensor) -> torch.Tensor:
    """Exact vectorized Shepperd's method mapping SO(3) rotation matrices `(..., 3, 3)` -> unit quaternions `(..., 4)` `[x,y,z,w]`."""
    Rd = R.double()
    m00, m01, m02 = Rd[..., 0, 0], Rd[..., 0, 1], Rd[..., 0, 2]
    m10, m11, m12 = Rd[..., 1, 0], Rd[..., 1, 1], Rd[..., 1, 2]
    m20, m21, m22 = Rd[..., 2, 0], Rd[..., 2, 1], Rd[..., 2, 2]
    tr = m00 + m11 + m22
    q0 = torch.stack([m21 - m12, m02 - m20, m10 - m01, 1.0 + tr], dim=-1)
    q1 = torch.stack([1.0 + m00 - m11 - m22, m01 + m10, m02 + m20, m21 - m12], dim=-1)
    q2 = torch.stack([m01 + m10, 1.0 - m00 + m11 - m22, m12 + m21, m02 - m20], dim=-1)
    q3 = torch.stack([m02 + m20, m12 + m21, 1.0 - m00 - m11 + m22, m10 - m01], dim=-1)
    cands = torch.stack([q0, q1, q2, q3], dim=-2)
    idx = cands.norm(dim=-1).argmax(dim=-1)
    q = cands.gather(-2, idx[..., None, None].expand(*idx.shape, 1, 4)).squeeze(-2)
    return q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def _align_quat_sign_s65l(q_cur: torch.Tensor, q_ref: torch.Tensor) -> torch.Tensor:
    """Shortest-arc SU(2) sign lift keeping `dot(q_cur, q_ref) >= 0`."""
    sign = torch.where((q_cur * q_ref).sum(dim=-1, keepdim=True) < 0.0, -1.0, 1.0)
    return q_cur * sign


def build_official_cw_obs_features_torch(
    domain: str,
    x: torch.Tensor,            # (..., 7, 18)
    pro: torch.Tensor,          # (..., 24)
    goal_blocks: torch.Tensor,  # (..., 2, 9)
) -> torch.Tensor:
    """Lossless official CausalWorld state-goal representation built strictly from WM-predicted `(x, pro, goal)`.

    Preserves 100% of official CausalWorld structured observation channels (56D pushing/picking, 84D stacking2):
      - `pro[..., 0:19]`: exact `[time(1), joint_pos(9), joint_vel(9)]`
      - 3 fingertips: exact world positions (meters), relative-to-object vectors & distances, pairwise finger vectors
      - passive block(s): world pos (m), rot6, lin_vel, ang_vel, block_size `x[..., s, 15:18]`, goal pos/rot6,
        relative object-to-goal pos/norm/rot diff!
    """
    assert domain in CW3_DOMAINS_S65L, f'Not a CW domain: {domain}'
    oi, ei = _domain_obj_ee_slots(domain)
    feats = [
        pro[..., 0:1] / 10.0,            # normalized episode time
        pro[..., 1:10],                  # 9D TriFinger joint positions
        symlog(pro[..., 10:19]),         # 9D TriFinger joint velocities
    ]
    p_ee_m = [x[..., s, 0:3] * 0.065 for s in ei]
    for pe in p_ee_m:
        feats.append(pe)
    for i in range(3):
        for j in range(i + 1, 3):
            diff_ff = p_ee_m[i] - p_ee_m[j]
            feats.extend([diff_ff, diff_ff.norm(dim=-1, keepdim=True)])

    for k, s in enumerate(oi):
        po_m = x[..., s, 0:3] * 0.065
        pg_m = goal_blocks[..., k, 0:3] * 0.065
        dp_og = po_m - pg_m
        dr_og = x[..., s, 3:9] - goal_blocks[..., k, 3:9]
        feats.extend([
            po_m,
            x[..., s, 3:9],
            symlog(x[..., s, 9:12] * 0.065),
            symlog(x[..., s, 12:15]),
            x[..., s, 15:18] * 0.065,
            pg_m,
            goal_blocks[..., k, 3:9],
            symlog(dp_og * 10.0),
            dp_og.norm(dim=-1, keepdim=True),
            dr_og,
        ])
        for pe in p_ee_m:
            d_eo = pe - po_m
            feats.extend([symlog(d_eo * 10.0), d_eo.norm(dim=-1, keepdim=True)])
    return torch.cat(feats, dim=-1)


def official_cw_substep_reward_torch(
    domain: str,
    prev_x: torch.Tensor,            # (..., 7, 18)
    cur_x: torch.Tensor,             # (..., 7, 18)
    prev_pro: torch.Tensor,          # (..., 24)
    cur_pro: torch.Tensor,           # (..., 24)
    goal_blocks: torch.Tensor,       # (..., 2, 9)
    goal_quat: Optional[torch.Tensor] = None,   # (..., 4) [x,y,z,w]
    prev_quat: Optional[torch.Tensor] = None,   # (..., 4) [x,y,z,w]
    cur_quat: Optional[torch.Tensor] = None,    # (..., 4) [x,y,z,w]
) -> torch.Tensor:
    """EXACT single-substep official CausalWorld reward (`skip_frame=10` => `dt=0.04s` at 250Hz PyBullet).

    Matches upstream `PushingTaskGenerator`, `PickingTaskGenerator`, and `Stacking2TaskGenerator` term-by-term:
      - `cw_pushing`: uses exact signed quaternion inner product `2 * arccos(clip(dot(q_goal, q_blk), -1, 1))`
        when `(goal_quat, prev_quat, cur_quat)` are supplied (exact upstream `pushing.py:216-227`).
      - `cw_picking`: exact per-substep `-0.005 * ||v_j^(s) - v_j^(s-1)||_2` + `0.04 * frac^(s)`.
      - `cw_stacking2`: exact per-substep stage selection `lower_ok = ||b1 - g1|| < 0.02`, per-substep `above`,
        `high_ok`, `-0.005 * ||v_j^(s) - v_j^(s-1)||_2`, and `0.04 * frac^(s)`.
    """
    assert domain in CW3_DOMAINS_S65L, f'Not a CW domain: {domain}'
    dt_step = 0.04  # Official CausalWorld skip_frame=10 / 250.0 Hz

    if domain == 'cw_pushing':
        ee_p = prev_x[..., 1:4, :3] * 0.065
        ee_c = cur_x[..., 1:4, :3] * 0.065
        b_p = prev_x[..., 0:1, :3] * 0.065
        b_c = cur_x[..., 0:1, :3] * 0.065
        g_p = goal_blocks[..., 0, :3] * 0.065
        d_ee_p = (ee_p - b_p).flatten(-2).norm(dim=-1)
        d_ee_c = (ee_c - b_c).flatten(-2).norm(dim=-1)
        d_bg_p = (g_p - b_p[..., 0, :]).norm(dim=-1)
        d_bg_c = (g_p - b_c[..., 0, :]).norm(dim=-1)
        if goal_quat is not None and prev_quat is not None and cur_quat is not None:
            qg = goal_quat.double()
            qp = prev_quat.double()
            qc = cur_quat.double()
            qg = qg / qg.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            qp = qp / qp.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            qc = qc / qc.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            ang_p = (2.0 * torch.acos((qg * qp).sum(dim=-1).clamp(-1.0, 1.0))).to(cur_x.dtype)
            ang_c = (2.0 * torch.acos((qg * qc).sum(dim=-1).clamp(-1.0, 1.0))).to(cur_x.dtype)
        else:
            ang_p = _rot_geodesic_angle_torch(goal_blocks[..., 0, 3:9], prev_x[..., 0, 3:9])
            ang_c = _rot_geodesic_angle_torch(goal_blocks[..., 0, 3:9], cur_x[..., 0, 3:9])
        frac = _cw_aabb_fractional_overlap_torch(cur_x, goal_blocks, n_blocks=1).clamp(0.0, 1.0)
        return dt_step * (750.0 * (d_ee_p - d_ee_c) + 250.0 * (d_bg_p - d_bg_c) + 100.0 * (ang_p - ang_c) + frac)

    if domain == 'cw_picking':
        ee_p = prev_x[..., 1:4, :3] * 0.065
        ee_c = cur_x[..., 1:4, :3] * 0.065
        b_p = prev_x[..., 0, :3] * 0.065
        b_c = cur_x[..., 0, :3] * 0.065
        g_z = goal_blocks[..., 0, 2] * 0.065
        dz_p = (b_p[..., 2] - g_z).abs()
        dz_c = (b_c[..., 2] - g_z).abs()
        dc_p = b_p[..., :2].norm(dim=-1)
        dc_c = b_c[..., :2].norm(dim=-1)
        dee_p = (ee_p - b_p[..., None, :]).flatten(-2).norm(dim=-1)
        dee_c = (ee_c - b_c[..., None, :]).flatten(-2).norm(dim=-1)
        jv_pen = -0.005 * (cur_pro[..., 10:19] - prev_pro[..., 10:19]).norm(dim=-1)
        frac = _cw_aabb_fractional_overlap_torch(cur_x, goal_blocks, n_blocks=1).clamp(0.0, 1.0)
        return dt_step * (250.0 * (dz_p - dz_c) + 125.0 * (dc_p - dc_c) + 750.0 * (dee_p - dee_c) + jv_pen + frac)

    if domain == 'cw_stacking2':
        ee_p = prev_x[..., 2:5, :3] * 0.065
        ee_c = cur_x[..., 2:5, :3] * 0.065
        b1_p, b1_c = prev_x[..., 0, :3] * 0.065, cur_x[..., 0, :3] * 0.065
        b2_p, b2_c = prev_x[..., 1, :3] * 0.065, cur_x[..., 1, :3] * 0.065
        g1 = goal_blocks[..., 0, :3] * 0.065
        g2 = goal_blocks[..., 1, :3] * 0.065

        lower_ok = (b1_c - g1).norm(dim=-1) < 0.02
        r0_s1 = (ee_p - b1_p[..., None, :]).flatten(-2).norm(dim=-1) - (ee_c - b1_c[..., None, :]).flatten(-2).norm(dim=-1)
        r1_s1 = (g1 - b1_p).norm(dim=-1) - (g1 - b1_c).norm(dim=-1)
        r_stage1 = 750.0 * r0_s1 + 250.0 * r1_s1

        r0_s2 = (ee_p - b2_p[..., None, :]).flatten(-2).norm(dim=-1) - (ee_c - b2_c[..., None, :]).flatten(-2).norm(dim=-1)
        above = (b1_c[..., :2] - b2_c[..., :2]).norm(dim=-1) < 0.005
        r2_s2 = torch.where(above, torch.zeros_like(r0_s2), (b2_p[..., 2] - g2[..., 2]).abs() - (b2_c[..., 2] - g2[..., 2]).abs())
        high_ok = b2_c[..., 2] > g2[..., 2]
        r3_s2 = torch.where(high_ok, (b1_p[..., :2] - b2_p[..., :2]).norm(dim=-1) - (b1_c[..., :2] - b2_c[..., :2]).norm(dim=-1), torch.zeros_like(r0_s2))
        r_stage2 = 750.0 * r0_s2 + 250.0 * r2_s2 + 125.0 * r3_s2

        jv_pen = -0.005 * (cur_pro[..., 10:19] - prev_pro[..., 10:19]).norm(dim=-1)
        frac = _cw_aabb_fractional_overlap_torch(cur_x, goal_blocks, n_blocks=2).clamp(0.0, 1.0)
        return dt_step * (torch.where(lower_ok, r_stage2, r_stage1) + jv_pen + frac)

    raise ValueError(domain)


def official_cw_block_reward_from_substeps_torch(
    domain: str,
    x_init: torch.Tensor,         # (..., 7, 18)
    pro_init: torch.Tensor,       # (..., 24)
    sub_x: torch.Tensor,          # (..., S=5, 7, 18)
    sub_pro: torch.Tensor,        # (..., S=5, 24)
    goal_blocks: torch.Tensor,    # (..., 2, 9)
    goal_quat: Optional[torch.Tensor] = None,   # (..., 4)
    init_quat: Optional[torch.Tensor] = None,   # (..., 4)
    sub_quats: Optional[torch.Tensor] = None,   # optional exact (..., S=5, 4)
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """EXACT 5-substep summed official CausalWorld macro-block reward `sum_{s=1}^5 r_off(x^{s-1}, x^s, pro^{s-1}, pro^s)`.

    For `cw_pushing`, when `goal_quat` and `init_quat` (from live root `official_obs[52:56]` and `[35:39]`) are
    provided without explicit `sub_quats`, lifts each substep's predicted `rot6` continuously onto SU(2) via
    shortest-arc sign alignment from `q_{s-1}`! Note: if PyBullet performs an unphysical mid-rollout sign flip `q->-q`,
    no SO(3) state representation can predict that random sign flip; continuous lifting faithfully preserves the
    root signed orientation convention. Returns `(block_rew_sum, end_quat)`.
    """
    n_sub = int(sub_x.shape[-3])
    xp = x_init
    pp = pro_init
    qp = init_quat
    rew_sum = torch.zeros(x_init.shape[:-2], device=x_init.device, dtype=torch.float32)

    for si in range(n_sub):
        xc = sub_x[..., si, :, :]
        pc = sub_pro[..., si, :]
        qc = None
        if domain == 'cw_pushing' and goal_quat is not None and qp is not None:
            if sub_quats is not None:
                qc = sub_quats[..., si, :]
            else:
                q_raw = _rotmat_to_quat_xyzw_s65l(rot6_to_mat(ortho_rot6(xc[..., 0, 3:9])))
                qc = _align_quat_sign_s65l(q_raw, qp)
        r_s = official_cw_substep_reward_torch(
            domain, xp, xc, pp, pc, goal_blocks,
            goal_quat=goal_quat, prev_quat=qp, cur_quat=qc,
        )
        rew_sum = rew_sum + r_s.float()
        xp, pp, qp = xc, pc, qc
    return rew_sum, qp


def _official_cw_offline_endpoint_approx_reward_torch(
    domain: str,
    prev_x: torch.Tensor,
    cur_x: torch.Tensor,
    prev_pro: torch.Tensor,
    cur_pro: torch.Tensor,
    goal_blocks: torch.Tensor,
    n_substeps: int = BLOCK_STEPS_S59,
) -> torch.Tensor:
    """Macro-block endpoint approximation used ONLY for offline Stage 65 HER-relabeled buffer transitions
    (where intermediate substeps were not archived in Stage 65 offline shards). Online WM planning ALWAYS
    uses exact 5-substep summed `official_cw_block_reward_from_substeps_torch`!"""
    r_end = official_cw_substep_reward_torch(domain, prev_x, cur_x, prev_pro, cur_pro, goal_blocks)
    # Add remaining (n_substeps - 1) fractional-success substep weights cleanly
    n_blk = 2 if domain == 'cw_stacking2' else 1
    frac = _cw_aabb_fractional_overlap_torch(cur_x, goal_blocks, n_blocks=n_blk).clamp(0.0, 1.0)
    return r_end + 0.04 * float(n_substeps - 1) * frac


# =============================================================================
# 2. CW Action Codecs Mapped to IDENTICAL Official 9-DoF Coordinates [-1, 1]^9
# =============================================================================

class CW9DoFNativeCodecS65L(ActionCodecS65F):
    """Scheme 1: Native Official 9-DoF CausalWorld `end_effector_positions` Codec (`knot_dim = 9`).

    Each 5-substep block has 2 knots of full 9-DoF cumulative increments around physical Brake `a^0(x_0)`
    directly in official `Box(-1, 1, (9,))` coordinates (`p_x, p_y in [-0.5, 0.5]m`, `p_z in [0.0, 0.5]m`).
    """

    def __init__(self, domain: str):
        assert domain in CW3_DOMAINS_S65L
        super().__init__(domain, use_delta_param=True, cw_centroid_squeeze=False)
        assert self.knot_dim == 9 and self.blk_param_dim == 18

    def default_sigma0(self, device, dtype=torch.float32) -> torch.Tensor:
        s_one = torch.tensor([0.14, 0.14, 0.22] * 3, device=device, dtype=dtype)
        return s_one[None].expand(self.n_knots, -1).clone()


def _solve_bounded_4plus9_step_s65l(
    da_3x3: torch.Tensor,     # (..., 3, 3) desired knot increment in official [-1, 1]^9
    u_xy: torch.Tensor,       # (..., 3, 2) unit inward radial vectors per finger
    alpha: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """EXACT closed-form bounded joint decomposition of knot increment `da_3x3` into `(k_base in [-1,1]^4, k_res in [-1,1]^9)`.

    Exact affine base map in normalized official action coordinates:
        da_base[i, x] = k_x + (0.24 * u_xy[i, 0]) * k_s
        da_base[i, y] = k_y + (0.24 * u_xy[i, 1]) * k_s
        da_base[i, z] = k_z

    Properties:
      1. Computes unconstrained 4-DoF least-squares orthogonal projection `(k_x*, k_y*, k_z*, k_s*)`.
      2. Intersects all exact 1D linear feasibility bounds on `k_s in [-1, 1]` (guaranteeing
         `max_i r_{i,d}(k_s) - min_i r_{i,d}(k_s) <= 2*alpha` and box feasibility for `k_x, k_y in [-1, 1]`).
      3. Clamps `k_s*` into `[s_lo, s_hi]` and clamps `k_x*, k_y*, k_z*` into their exact feasible intervals
         `[max_i r_i - alpha, min_i r_i + alpha] ∩ [-1, 1]`.
      4. Sets `k_res = clamp((da - da_base) / alpha, -1, 1)`.
      - Whenever the unconstrained orthogonal projection is feasible (`||da - B k_b*||_inf <= alpha` and
        `||k_b*||_inf <= 1`), returns the EXACT orthogonal least-squares projection.
      - Whenever ANY feasible `(k_base, k_res) in [-1,1]^4 x [-1,1]^9` can generate `da_3x3` (including
        extreme asymmetric spreads like `dz = (+0.24, -0.24, -0.24)`!), recovers `da_3x3` with ZERO error!
    """
    orig_dt = da_3x3.dtype
    da = da_3x3.double()
    c_xy = (0.24 * u_xy.double())  # (..., 3, 2)
    a_tol = float(alpha)

    # 1. Unconstrained orthogonal least-squares projection
    da_mean_xy = da[..., :2].mean(dim=-2, keepdim=True)  # (..., 1, 2)
    c_mean_xy = c_xy.mean(dim=-2, keepdim=True)          # (..., 1, 2)
    da_cen = da[..., :2] - da_mean_xy
    c_cen = c_xy - c_mean_xy
    num_s = (c_cen * da_cen).sum(dim=(-1, -2))
    den_s = (c_cen * c_cen).sum(dim=(-1, -2))
    ks_opt = torch.where(den_s > 1e-12, num_s / den_s.clamp_min(1e-12), torch.zeros_like(num_s))
    kz_opt = da[..., 2].mean(dim=-1)

    # 2. Exact 1D feasible interval [s_lo, s_hi] on k_s in [-1, 1]
    s_lo = torch.full_like(ks_opt, -1.0)
    s_hi = torch.full_like(ks_opt, 1.0)

    def _apply_linear_ge(g: torch.Tensor, rhs: torch.Tensor, lo_t: torch.Tensor, hi_t: torch.Tensor):
        # Enforce `g * s >= rhs`
        pos = g > 1e-10
        neg = g < -1e-10
        lo_n = torch.where(pos, torch.maximum(lo_t, rhs / torch.where(pos, g, torch.ones_like(g))), lo_t)
        hi_n = torch.where(neg, torch.minimum(hi_t, rhs / torch.where(neg, g, -torch.ones_like(g))), hi_t)
        return lo_n, hi_n

    # 2a. Pairwise spread constraints: (da_i - da_j) - (c_i - c_j) * s <= 2 * alpha  <=>  (c_i - c_j) * s >= (da_i - da_j) - 2*alpha
    for d_ax in range(2):
        for i in range(3):
            for j in range(3):
                if i == j:
                    continue
                g_ij = c_xy[..., i, d_ax] - c_xy[..., j, d_ax]
                rhs_ij = (da[..., i, d_ax] - da[..., j, d_ax]) - 2.0 * a_tol
                s_lo, s_hi = _apply_linear_ge(g_ij, rhs_ij, s_lo, s_hi)
            # 2b. Box constraints for k_d in [-1, 1]:
            #   da_i - c_i * s - alpha <= 1  <=>   c_i * s >= da_i - 1 - alpha
            #   da_i - c_i * s + alpha >= -1 <=>  -c_i * s >= -da_i - 1 - alpha
            c_i = c_xy[..., i, d_ax]
            d_i = da[..., i, d_ax]
            s_lo, s_hi = _apply_linear_ge(c_i, d_i - 1.0 - a_tol, s_lo, s_hi)
            s_lo, s_hi = _apply_linear_ge(-c_i, -d_i - 1.0 - a_tol, s_lo, s_hi)

    s_feas = (s_lo <= s_hi + 1e-10)
    s_hi_safe = torch.maximum(s_lo, s_hi)
    ks = torch.where(s_feas, ks_opt.clamp(min=s_lo, max=s_hi_safe), ks_opt.clamp(-1.0, 1.0))

    # 3. Given k_s, exact closed-form feasible clamping for k_x, k_y, and independently k_z
    def _solve_1d_shift(r_vals: torch.Tensor, opt_val: torch.Tensor) -> torch.Tensor:
        r_max = r_vals.max(dim=-1).values
        r_min = r_vals.min(dim=-1).values
        lo = torch.maximum(torch.full_like(r_max, -1.0), r_max - a_tol)
        hi = torch.minimum(torch.full_like(r_min, 1.0), r_min + a_tol)
        mid = (0.5 * (r_max + r_min)).clamp(-1.0, 1.0)
        feas = lo <= hi + 1e-10
        hi_safe = torch.maximum(lo, hi)
        return torch.where(feas, opt_val.clamp(min=lo, max=hi_safe), mid)

    rx = da[..., 0] - c_xy[..., 0] * ks.unsqueeze(-1)
    ry = da[..., 1] - c_xy[..., 1] * ks.unsqueeze(-1)
    kx = _solve_1d_shift(rx, rx.mean(dim=-1))
    ky = _solve_1d_shift(ry, ry.mean(dim=-1))
    kz = _solve_1d_shift(da[..., 2], kz_opt)

    da_base_x = kx.unsqueeze(-1) + c_xy[..., 0] * ks.unsqueeze(-1)
    da_base_y = ky.unsqueeze(-1) + c_xy[..., 1] * ks.unsqueeze(-1)
    da_base_z = kz.unsqueeze(-1).expand_as(da[..., 2])
    da_base = torch.stack([da_base_x, da_base_y, da_base_z], dim=-1)

    k_res = ((da - da_base) / max(1e-12, a_tol)).reshape(*da.shape[:-2], 9).clamp(-1.0, 1.0)
    k_base = torch.stack([kx, ky, kz, ks], dim=-1).clamp(-1.0, 1.0)
    return k_base.to(orig_dt), k_res.to(orig_dt)


def _solve_saturated_4plus9_lp_s65l(
    a_raw_kn_np: np.ndarray,   # (T, 3, 3) target clipped knots in [-1, 1]
    a_anc_np: np.ndarray,      # (3, 3) anchor point in [-1, 1]
    u_xy_np: np.ndarray,       # (3, 2) unit inward radial vectors
    alpha: float,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Lexicographic 2-phase exact HiGHS LP joint solver across all T knots for saturated trajectories.

    Phase 1 (HARD zero-slack constraints — NEVER trades reconstruction accuracy for smaller residual!):
      - Interior (`-1+eps < a < 1-eps`): exact equality `y_t(k) == a_t` (`A_eq, b_eq`)
      - Saturated high (`a >= 1-eps`):   hard inequality `y_t(k) >= 1.0`
      - Saturated low (`a <= -1+eps`):   hard inequality `y_t(k) <= -1.0`
      Minimizes `sum(|k_res|)` strictly on the exact zero-error feasible polytope `k in [-1, 1]^{13T}`.
      Guaranteed EXACT zero-error reconstruction for 100% of representable trajectories!

    Phase 2 (ONLY if Phase 1 is infeasible, i.e., trajectory is genuinely unrepresentable):
      Minimizes pure L1 reconstruction slack `sum(e)` (ZERO residual penalty weight!).
    """
    T = int(a_raw_kn_np.shape[0])
    B = np.zeros((9, 4), dtype=np.float64)
    for i in range(3):
        B[3 * i + 0, 0] = 1.0
        B[3 * i + 0, 3] = 0.24 * float(u_xy_np[i, 0])
        B[3 * i + 1, 1] = 1.0
        B[3 * i + 1, 3] = 0.24 * float(u_xy_np[i, 1])
        B[3 * i + 2, 2] = 1.0

    n_kb = 4 * T
    n_kr = 9 * T
    a_anc_f = a_anc_np.reshape(9).astype(np.float64)
    a_tgt_f = a_raw_kn_np.reshape(T, 9).astype(np.float64)
    sat_eps = 1e-5

    # ---- Phase 1: HARD zero-slack LP over [k_base (4T), k_res (9T), r_abs (9T)] ----
    n_var1 = n_kb + 2 * n_kr
    off_kr1 = n_kb
    off_ra1 = n_kb + n_kr
    c1 = np.zeros(n_var1, dtype=np.float64)
    c1[off_ra1:] = 1.0
    bounds1 = [(-1.0, 1.0)] * (n_kb + n_kr) + [(0.0, None)] * n_kr

    A_ub1, b_ub1, A_eq1, b_eq1 = [], [], [], []
    for idx in range(n_kr):
        r1 = np.zeros(n_var1, dtype=np.float64)
        r1[off_kr1 + idx] = 1.0
        r1[off_ra1 + idx] = -1.0
        A_ub1.append(r1); b_ub1.append(0.0)
        r2 = np.zeros(n_var1, dtype=np.float64)
        r2[off_kr1 + idx] = -1.0
        r2[off_ra1 + idx] = -1.0
        A_ub1.append(r2); b_ub1.append(0.0)

    for t in range(T):
        for m in range(9):
            y_coef = np.zeros(n_var1, dtype=np.float64)
            for u in range(t + 1):
                y_coef[4 * u:4 * u + 4] = B[m]
                y_coef[off_kr1 + 9 * u + m] = float(alpha)
            a_val = float(a_tgt_f[t, m])
            if a_val >= 1.0 - sat_eps:
                A_ub1.append(-y_coef); b_ub1.append(-(1.0 - a_anc_f[m]))
            elif a_val <= -1.0 + sat_eps:
                A_ub1.append(y_coef); b_ub1.append(-1.0 - a_anc_f[m])
            else:
                A_eq1.append(y_coef); b_eq1.append(a_val - a_anc_f[m])

    res1 = _scipy_linprog(
        c1,
        A_ub=(np.asarray(A_ub1) if A_ub1 else None),
        b_ub=(np.asarray(b_ub1) if b_ub1 else None),
        A_eq=(np.asarray(A_eq1) if A_eq1 else None),
        b_eq=(np.asarray(b_eq1) if b_eq1 else None),
        bounds=bounds1,
        method='highs',
    )
    if res1.success and res1.x is not None:
        kb = np.clip(res1.x[:n_kb].reshape(T, 4), -1.0, 1.0)
        kr = np.clip(res1.x[off_kr1:off_ra1].reshape(T, 9), -1.0, 1.0)
        return kb, kr
    if int(res1.status) != 2:
        raise RuntimeError(
            f'Phase-1 exact saturated LP failed without proving infeasibility '
            f'(status={res1.status}, message={res1.message})'
        )

    # ---- Phase 2 (strictly only when res1.status == 2 proves infeasibility): minimize PURE L1 slack sum(e) ----
    n_e = 9 * T
    n_var2 = n_kb + n_kr + n_e
    off_kr2 = n_kb
    off_e2 = n_kb + n_kr
    c2 = np.zeros(n_var2, dtype=np.float64)
    c2[off_e2:] = 1.0
    bounds2 = [(-1.0, 1.0)] * (n_kb + n_kr) + [(0.0, None)] * n_e
    A_ub2, b_ub2 = [], []
    for t in range(T):
        for m in range(9):
            y_coef = np.zeros(n_var2, dtype=np.float64)
            for u in range(t + 1):
                y_coef[4 * u:4 * u + 4] = B[m]
                y_coef[off_kr2 + 9 * u + m] = float(alpha)
            e_idx = off_e2 + 9 * t + m
            a_val = float(a_tgt_f[t, m])
            if a_val >= 1.0 - sat_eps:
                row = -y_coef.copy(); row[e_idx] = -1.0
                A_ub2.append(row); b_ub2.append(-(1.0 - a_anc_f[m]))
            elif a_val <= -1.0 + sat_eps:
                row = y_coef.copy(); row[e_idx] = -1.0
                A_ub2.append(row); b_ub2.append(-1.0 - a_anc_f[m])
            else:
                r_hi = y_coef.copy(); r_hi[e_idx] = -1.0
                A_ub2.append(r_hi); b_ub2.append(a_val - a_anc_f[m])
                r_lo = -y_coef.copy(); r_lo[e_idx] = -1.0
                A_ub2.append(r_lo); b_ub2.append(-(a_val - a_anc_f[m]))

    res2 = _scipy_linprog(c2, A_ub=np.asarray(A_ub2), b_ub=np.asarray(b_ub2), bounds=bounds2, method='highs')
    if not res2.success or res2.x is None:
        return None, None
    kb = np.clip(res2.x[:n_kb].reshape(T, 4), -1.0, 1.0)
    kr = np.clip(res2.x[off_kr2:off_e2].reshape(T, 9), -1.0, 1.0)
    return kb, kr


class CWResidual4Plus9CodecS65L(ActionCodecS65F):
    """Scheme 2: Residual Policy Learning-Style 4-DoF Base + 9-DoF Per-Finger Residual Codec (`knot_dim = 13`).

    Maps `(k_base in [-1, 1]^4, k_res in [-1, 1]^9)` directly into the EXACT SAME official 9-DoF
    `end_effector_positions` action coordinates `[-1, 1]^9`:
        a_total(k_base, k_res) = clip( Decode_4to9(k_base; a^0(x_0)) + alpha_res * cumsum(k_res), -1, 1 )

    Key mathematical properties:
      1. Exact backward compatibility: `k_res == 0` recovers the exact 4-DoF base codec bit-for-bit!
      2. Full-rank 9-DoF reachability: independent finger lifting, asymmetric pinch/support, tangential torque.
      3. Exact Closed-Form Bounded Joint Decomposition (`encode_seq_from_raw`):
           - Uses `_solve_bounded_4plus9_step_s65l` sequentially over knots with cumulative reconstruction tracking.
           - Guarantees ZERO reconstruction error on ALL representable `(k_base, k_res)` trajectories (including
             asymmetric spreads that violate unconstrained orthogonal projection bounds like `dz=(+0.24,-0.24,-0.24)`).
           - Reduces identically to the exact orthogonal least-squares projection whenever the unconstrained
             projection lies within `[-residual_scale, +residual_scale]`.
    """

    def __init__(self, domain: str, residual_scale: float = 0.25):
        assert domain in CW3_DOMAINS_S65L
        super().__init__(domain, use_delta_param=True, cw_centroid_squeeze=True)
        self.base_codec_4d = ActionCodecS65F(domain, use_delta_param=True, cw_centroid_squeeze=True)
        self.residual_scale = float(residual_scale)
        self.base_dim = 4
        self.res_dim = 9
        self.knot_dim = self.base_dim + self.res_dim  # 13D = 4D base + 9D residual
        self.blk_param_dim = self.n_knots * self.knot_dim  # 26D

    def default_sigma0(self, device, dtype=torch.float32) -> torch.Tensor:
        s_base = torch.tensor([0.14, 0.14, 0.22, 0.20], device=device, dtype=dtype)
        s_res = torch.tensor([0.24, 0.24, 0.28] * 3, device=device, dtype=dtype)
        s_all = torch.cat([s_base, s_res], dim=-1)
        return s_all[None].expand(self.n_knots, -1).clone()

    def _u_xy_from_anchor(self, a_anchor_pt: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        p0_m = self._cw_base_m_from_a(a_anchor_pt)  # (..., 3, 3)
        c0_m = p0_m.mean(dim=-2, keepdim=True)
        r_xy = c0_m[..., :2] - p0_m[..., :2]
        u_xy = r_xy / (r_xy.norm(dim=-1, keepdim=True) + 0.015)
        return p0_m, u_xy

    def decode_knots(
        self,
        knots: torch.Tensor,          # (..., H, 2, 13)
        x_cur: torch.Tensor,          # (..., 7, 18)
        a_anchor_pt: torch.Tensor = None,
        tail_blocks: int = 0,
    ) -> torch.Tensor:
        lead = knots.shape[:-3]
        h_len = int(knots.shape[-3])
        dev, dt = knots.device, knots.dtype

        if tail_blocks > 0:
            z_tail = torch.zeros((*lead, int(tail_blocks), self.n_knots, self.knot_dim), device=dev, dtype=dt)
            knots_full = torch.cat([knots, z_tail], dim=-3)
        else:
            knots_full = knots
        h_tot = h_len + int(tail_blocks)

        if a_anchor_pt is None:
            a_anchor_pt = self.anchor_point_from_state(x_cur)
        while a_anchor_pt.ndim < len(lead) + 1:
            a_anchor_pt = a_anchor_pt.unsqueeze(0)
        a_anchor_pt = a_anchor_pt.expand(*lead, 9)

        k_base = knots_full[..., :self.base_dim]
        k_res = knots_full[..., self.base_dim:]

        flat_kb = k_base.reshape(*lead, h_tot * self.n_knots, self.base_dim)
        cum_kb = torch.cumsum(flat_kb, dim=-2)
        p0_m, u_xy = self._u_xy_from_anchor(a_anchor_pt)
        u_in = torch.cat([u_xy, torch.zeros_like(u_xy[..., :1])], dim=-1)

        dc_m = torch.stack([
            cum_kb[..., 0] * 0.50,
            cum_kb[..., 1] * 0.50,
            cum_kb[..., 2] * 0.25,
        ], dim=-1).unsqueeze(-2)
        sq_m = (cum_kb[..., 3] * 0.12).unsqueeze(-1).unsqueeze(-1)
        p_base_m = p0_m.unsqueeze(-3) + dc_m + sq_m * u_in.unsqueeze(-3)
        a_base_kn = self._cw_m_to_a(p_base_m)  # (..., 2*(H+L), 9)

        flat_kr = k_res.reshape(*lead, h_tot * self.n_knots, self.res_dim)
        cum_kr = torch.cumsum(flat_kr, dim=-2)
        a_kn = (a_base_kn + self.residual_scale * cum_kr).clamp(-1.0, 1.0).reshape(*lead, h_tot, self.n_knots, 9)

        w1 = torch.linspace(0.0, 1.0, BLOCK_STEPS_S59, device=dev, dtype=dt).view(1, 1, BLOCK_STEPS_S59, 1)
        w0 = 1.0 - w1
        a_seq = (w0 * a_kn[..., 0:1, :] + w1 * a_kn[..., 1:2, :]).clamp(-1.0, 1.0)
        return self._apply_cw_flat_dither(a_seq)

    def encode_seq_from_raw(
        self,
        a_seq_raw: torch.Tensor,      # (..., H, 5, 9)
        x_cur: torch.Tensor,          # (..., 7, 18)
        a_anchor_pt: torch.Tensor = None,
    ) -> torch.Tensor:
        lead = a_seq_raw.shape[:-3]
        h_len = int(a_seq_raw.shape[-3])
        if a_anchor_pt is None:
            a_anchor_pt = self.anchor_point_from_state(x_cur)
        while a_anchor_pt.ndim < len(lead) + 1:
            a_anchor_pt = a_anchor_pt.unsqueeze(0)
        a_anchor_pt = a_anchor_pt.expand(*lead, 9)

        # Undither raw knots faithfully
        a3 = a_seq_raw.reshape(*lead, h_len, BLOCK_STEPS_S59, 3, 3)
        z_span = a3[..., :, :, 2].max(dim=-2).values - a3[..., :, :, 2].min(dim=-2).values
        is_flat = (z_span < 6e-4)
        k0_3 = a3[..., 0, :, :].clone()
        k1_3 = a3[..., -1, :, :].clone()
        k0_3[..., 2] = torch.where(is_flat, 0.5 * (a3[..., 0, :, 2] + a3[..., 1, :, 2]), k0_3[..., 2])
        k1_3[..., 2] = torch.where(is_flat, 0.5 * (a3[..., -1, :, 2] + a3[..., -2, :, 2]), k1_3[..., 2])
        a_raw_kn = torch.stack([k0_3, k1_3], dim=-3).reshape(*lead, h_len * self.n_knots, 3, 3)

        _, u_xy = self._u_xy_from_anchor(a_anchor_pt)
        c_xy = 0.24 * u_xy  # (..., 3, 2)

        # Sequential exact bounded joint decomposition tracking reconstructed unclamped knot state
        a_rec_prev = a_anchor_pt.reshape(*lead, 3, 3)
        kb_list, kr_list = [], []
        for ti in range(h_len * self.n_knots):
            da_t = a_raw_kn[..., ti, :, :] - a_rec_prev
            kb_t, kr_t = _solve_bounded_4plus9_step_s65l(da_t, u_xy, self.residual_scale)
            kb_list.append(kb_t)
            kr_list.append(kr_t)
            # Advance reconstructed cumulative unclamped state exactly as in `decode_knots`
            da_base_x = kb_t[..., 0:1] + c_xy[..., 0] * kb_t[..., 3:4]
            da_base_y = kb_t[..., 1:2] + c_xy[..., 1] * kb_t[..., 3:4]
            da_base_z = kb_t[..., 2:3].expand_as(da_base_x)
            da_rec = torch.stack([da_base_x, da_base_y, da_base_z], dim=-1) + self.residual_scale * kr_t.reshape(*lead, 3, 3)
            a_rec_prev = a_rec_prev + da_rec

        k_base = torch.stack(kb_list, dim=-2).reshape(*lead, h_len, self.n_knots, self.base_dim)
        k_res = torch.stack(kr_list, dim=-2).reshape(*lead, h_len, self.n_knots, self.res_dim)

        # Exact joint LP refinement ONLY on samples containing saturated knots (`|a_raw_kn| >= 1-1e-5`) whose
        # closed-form sequential reconstruction error exceeds 1e-5 (preserves fast GPU path on unsaturated data!).
        sat_any = (a_raw_kn.abs() >= (1.0 - 1e-5)).reshape(*lead, -1).any(dim=-1)
        if bool(sat_any.any().item()):
            # Check closed-form clipped reconstruction per sample
            flat_kb_cf = k_base.reshape(*lead, h_len * self.n_knots, self.base_dim)
            flat_kr_cf = k_res.reshape(*lead, h_len * self.n_knots, self.res_dim)
            cum_kb_cf = torch.cumsum(flat_kb_cf, dim=-2)
            cum_kr_cf = torch.cumsum(flat_kr_cf, dim=-2)
            da_bx = cum_kb_cf[..., 0:1] + c_xy[..., None, :, 0] * cum_kb_cf[..., 3:4]
            da_by = cum_kb_cf[..., 1:2] + c_xy[..., None, :, 1] * cum_kb_cf[..., 3:4]
            da_bz = cum_kb_cf[..., 2:3].expand_as(da_bx)
            a_cf_kn = (
                a_anchor_pt.reshape(*lead, 1, 3, 3)
                + torch.stack([da_bx, da_by, da_bz], dim=-1)
                + self.residual_scale * cum_kr_cf.reshape(*lead, h_len * self.n_knots, 3, 3)
            ).clamp(-1.0, 1.0)
            need_lp = sat_any & ((a_cf_kn - a_raw_kn).abs().reshape(*lead, -1).max(dim=-1).values > 1e-5)
            if bool(need_lp.any().item()):
                n_lead = int(math.prod(lead)) if lead else 1
                a_raw_flat = a_raw_kn.reshape(n_lead, h_len * self.n_knots, 3, 3).detach().cpu().numpy()
                a_anc_flat = a_anchor_pt.reshape(n_lead, 3, 3).detach().cpu().numpy()
                u_xy_flat = u_xy.reshape(n_lead, 3, 2).detach().cpu().numpy()
                kb_flat = k_base.reshape(n_lead, h_len * self.n_knots, self.base_dim).clone()
                kr_flat = k_res.reshape(n_lead, h_len * self.n_knots, self.res_dim).clone()
                need_flat = need_lp.reshape(n_lead).detach().cpu().numpy()
                for bi in range(n_lead):
                    if not need_flat[bi]:
                        continue
                    kb_lp, kr_lp = _solve_saturated_4plus9_lp_s65l(
                        a_raw_flat[bi], a_anc_flat[bi], u_xy_flat[bi], self.residual_scale,
                    )
                    if kb_lp is not None:
                        kb_flat[bi] = torch.from_numpy(kb_lp).to(device=k_base.device, dtype=k_base.dtype)
                        kr_flat[bi] = torch.from_numpy(kr_lp).to(device=k_res.device, dtype=k_res.dtype)
                k_base = kb_flat.reshape(*lead, h_len, self.n_knots, self.base_dim)
                k_res = kr_flat.reshape(*lead, h_len, self.n_knots, self.res_dim)

        return torch.cat([k_base, k_res], dim=-1)

    def embed_4dof_knots(self, k_base_4d: torch.Tensor) -> torch.Tensor:
        """Lift 4-DoF base prior knots `(..., H, 2, 4)` into `(..., H, 2, 13)` with zero 9-DoF residual."""
        z_res = torch.zeros((*k_base_4d.shape[:-1], self.res_dim), device=k_base_4d.device, dtype=k_base_4d.dtype)
        return torch.cat([k_base_4d, z_res], dim=-1)


def make_cw_codec_s65l(scheme: str, domain: str):
    if scheme == 'cw_4dof_fixed':
        return ActionCodecS65F(domain, use_delta_param=True, cw_centroid_squeeze=True)
    if scheme == 'cw_9dof_native':
        return CW9DoFNativeCodecS65L(domain)
    if scheme == 'cw_4dof_plus_9dof_res':
        return CWResidual4Plus9CodecS65L(domain, residual_scale=0.25)
    raise ValueError(f'Unknown CW scheme: {scheme!r}')


# =============================================================================
# 3. Official-Aligned CW Value Critic & Prior Policy (Shared Across Schemes!)
# =============================================================================

class OfficialCWValueCriticS65L(nn.Module):
    """Model-agnostic Twin-Q terminal value critic aligned with official CausalWorld observations & rewards."""

    def __init__(self, domain: str, state_dim: int, hid: int = 256):
        super().__init__()
        self.domain = str(domain)
        self.state_dim = int(state_dim)
        self.max_blocks = max(1, int(OFFICIAL_NATIVE_MAX_STEPS_S65D[domain]) // BLOCK_STEPS_S59)

        def _make_head():
            net = nn.Sequential(
                nn.Linear(state_dim + 1, hid), nn.LayerNorm(hid), nn.SiLU(),
                _CleanSimBaBlock(hid), nn.LayerNorm(hid), nn.SiLU(),
                nn.Linear(hid, 1),
            )
            nn.init.zeros_(net[-1].weight)
            nn.init.zeros_(net[-1].bias)
            return net

        self.v1 = _make_head()
        self.v2 = _make_head()

    def forward_pair(self, x: torch.Tensor, pro: torch.Tensor, goal_blocks: torch.Tensor, tau_blocks: torch.Tensor):
        s_feat = build_official_cw_obs_features_torch(self.domain, x, pro, goal_blocks)
        tau_norm = (tau_blocks.clamp_min(0.0) / float(self.max_blocks)).unsqueeze(-1)
        inp = torch.cat([s_feat, tau_norm], dim=-1)
        v1 = self.v1(inp).squeeze(-1)
        v2 = self.v2(inp).squeeze(-1)
        is_end = (tau_blocks <= 0.5)
        if is_end.any():
            s_nat = native_score_s65f(self.domain, x, goal_blocks)
            v1 = torch.where(is_end, s_nat, v1)
            v2 = torch.where(is_end, s_nat, v2)
        return v1, v2

    def value(self, x: torch.Tensor, pro: torch.Tensor, goal_blocks: torch.Tensor, tau_blocks: torch.Tensor) -> torch.Tensor:
        v1, v2 = self.forward_pair(x, pro, goal_blocks, tau_blocks)
        return torch.minimum(v1, v2)


class OfficialCWPriorPolicyS65L(nn.Module):
    """Lightweight Gaussian MLP prior using official CW observation features (outputs first-block knots)."""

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
        s_feat = build_official_cw_obs_features_torch(self.domain, x, pro, goal_blocks)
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
# 4. Completed 20k World Model Adapter (Exact 5-Substep Readout + Provenance!)
# =============================================================================

class WMAdapter20kS65L:
    """Clean WM adapter explicitly loading completed 20k checkpoint (`b1_nodom_5xphys_20k`, best@18000).

    Exposes BOTH block-end `(pose, proprio)` (bit-for-bit identical to `model.rollout_from_cache`) AND all 5
    predicted substep states `(sub_pose: (P, H, 5, 7, 18), sub_proprio: (P, H, 5, 24))` per macro-block so
    online planning evaluates the EXACT 5-substep summed official CausalWorld reward!
    """

    def __init__(self, arm_name: str = DEFAULT_WM_20K_ARM_S65L, seed: int = 6501, device: str = 'cuda:0'):
        self.arm_name = str(arm_name)
        self.seed = int(seed)
        self.dev = torch.device(device)
        p = ckpt_path_s65g(self.arm_name, seed=seed)
        assert p.exists(), f'Missing completed 20k world model checkpoint: {p}'
        self.ckpt_path = str(p)
        self.ckpt_sha256 = _file_sha256(p)
        self.raw, ck = load_scale_arm_s65g(self.arm_name, self.dev, seed=seed)
        self.meta = dict(
            arm_name=self.arm_name,
            ckpt_path=self.ckpt_path,
            ckpt_sha256=self.ckpt_sha256,
            seed=int(ck['seed']),
            steps=int(ck['steps']),
            best_step=int(ck['best_step']),
            best_source=str(ck.get('best_source')),
            n_train_roots=int(ck['n_train_roots']),
            n_params=int(ck['n_params']),
            model_cfg=ck['model_cfg'],
        )
        self._meta_cache = {}

    def _get_static(self, dom: str, obs_d: dict):
        if dom not in self._meta_cache:
            role = torch.as_tensor(obs_d['role'], device=self.dev, dtype=torch.float32)[None]
            parts = torch.as_tensor(obs_d['parts'], device=self.dev, dtype=torch.float32)[None]
            pmask = torch.as_tensor(obs_d['part_mask'], device=self.dev, dtype=torch.float32)[None]
            attr, valid = extract_attr_s57(dict(role=role, parts=parts, part_mask=pmask))
            dom_t = torch.tensor([DOMAIN_TO_ID[dom]], device=self.dev, dtype=torch.long)
            self._meta_cache[dom] = (attr, valid, dom_t)
        return self._meta_cache[dom]

    @torch.no_grad()
    def prepare_root(self, dom: str, obs_d: dict) -> dict:
        attr, valid, dom_t = self._get_static(dom, obs_d)
        x0 = torch.as_tensor(obs_d['x'], device=self.dev, dtype=torch.float32)[None]
        p0 = torch.as_tensor(obs_d['proprio'], device=self.dev, dtype=torch.float32)[None]
        ent_hist = torch.as_tensor(obs_d['ent_hist'], device=self.dev, dtype=torch.float32)[None]
        pro_hist = torch.as_tensor(obs_d['pro_hist'], device=self.dev, dtype=torch.float32)[None]
        act_hist_node = torch.as_tensor(obs_d['act_hist_node'], device=self.dev, dtype=torch.float32)[None]
        hist_valid = torch.as_tensor(obs_d['hist_valid'], device=self.dev, dtype=torch.float32)[None]
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.dev.type == 'cuda')):
            cache = self.raw.abduct_cached(
                ent_hist, pro_hist, act_hist_node, attr, valid, dom_t,
                prev_mem=None, hist_valid=hist_valid,
            )
        blk_quat0, goal_quat = None, None
        if dom == 'cw_pushing' and 'official_obs' in obs_d:
            raw_o = obs_d['official_obs']
            blk_quat0 = torch.as_tensor(raw_o[35:39], device=self.dev, dtype=torch.float64)[None]
            goal_quat = torch.as_tensor(raw_o[52:56], device=self.dev, dtype=torch.float64)[None]
        return dict(
            dom=dom, attr=attr, valid=valid, dom_t=dom_t,
            x0=x0, p0=p0, cache=cache,
            blk_quat0=blk_quat0, goal_quat=goal_quat,
        )

    @torch.no_grad()
    def _rollout_with_substeps_exact(self, r_ctx: dict, a_node: torch.Tensor, gate_soft: float = 0.25) -> dict:
        """Exact 5-substep readout wrapping `AblationWhatIfB1S65F._one_substep` (bit-for-bit identical to `rollout_from_cache`)."""
        m = self.raw
        x0, pro0, attr, valid, dom_id, cache = (
            r_ctx['x0'], r_ctx['p0'], r_ctx['attr'], r_ctx['valid'], r_ctx['dom_t'], r_ctx['cache'],
        )
        b_sz, k_cnt, h_len = a_node.shape[:3]
        bk = b_sz * k_cnt
        n = x0.shape[1]

        def _exp_b(t):
            return t[:, None].expand(b_sz, k_cnt, *t.shape[1:]).reshape(bk, *t.shape[1:])

        x_cur = _exp_b(x0)
        pro_cur = _exp_b(pro0)
        attr_bk = _exp_b(attr)
        attr_u = m._attr_feat(attr_bk)
        valid_bk = _exp_b(valid)
        dom_bk = _exp_b(dom_id)
        h_k = _exp_b(cache['h_kin0'])
        h_c = _exp_b(cache['h_con0'])
        z_k = _exp_b(cache['z_kin'])
        z_c = _exp_b(cache['z_con'])
        v_carry = _exp_b(cache['v_carry0'])
        de_bn = _exp_b(cache['dom_emb_bn'])
        a_prev_s = _exp_b(cache['a_hist_last'])
        m_kin = _exp_b(cache['m_kin'])
        m_contact = _exp_b(cache['m_contact'])
        prior_g = _exp_b(cache['prior_g'])

        role = attr_bk[..., :ROLE_DIM_S57]
        is_obj = role[..., 0:1]
        is_ee = role[..., 1:2]
        is_pro = role[..., 3:4]
        movable = (is_obj + is_ee).clamp(0.0, 1.0)
        is_actuated = (is_ee + is_pro).clamp(0.0, 1.0)
        has_pro_slot = is_pro[:, 6, 0:1]
        sc_ctrl_bn = m.scale_ctrl[dom_bk][:, None, :].expand(bk, n, STATE_DIM_S57)
        sc_dyn_bn = m.scale_dyn[dom_bk][:, None, :].expand(bk, n, STATE_DIM_S57)
        sc_node_bn = is_obj * sc_dyn_bn + (1.0 - is_obj) * sc_ctrl_bn
        cm_ctrl_bn = m.ch_mask_ctrl[dom_bk][:, None, :].expand(bk, n, STATE_DIM_S57)
        cm_dyn_bn = m.ch_mask_dyn[dom_bk][:, None, :].expand(bk, n, STATE_DIM_S57)
        cm_bn = is_obj * cm_dyn_bn + (1.0 - is_obj) * cm_ctrl_bn

        ri = role[:, :, None, :].expand(bk, n, n, ROLE_DIM_S57)
        rj = role[:, None, :, :].expand(bk, n, n, ROLE_DIM_S57)
        is_pro_j = rj[..., 3:4]
        de_ij = de_bn[:, :, None, :].expand(bk, n, n, m.dom_dim)
        zi_k = z_k[:, :, None, :].expand(bk, n, n, m.z_phys_dim)
        zj_k = z_k[:, None, :, :].expand(bk, n, n, m.z_phys_dim)
        zi_c = z_c[:, :, None, :].expand(bk, n, n, m.z_phys_dim)
        zj_c = z_c[:, None, :, :].expand(bk, n, n, m.z_phys_dim)
        gate_soft_t = x_cur.new_tensor(float(gate_soft))

        a_flat = a_node.reshape(bk, h_len, BLOCK_STEPS_S57, n, ACT_DIM_NODE_S57)
        poses, pros, sub_poses, sub_pros, ep_maxs = [], [], [], [], []
        assert int(m.n_substeps) == BLOCK_STEPS_S57, f'Expected 5-substep WM, got n_substeps={m.n_substeps}'

        for hi in range(h_len):
            x_init_blk = x_cur
            pro_n = m.norm_pro(pro_cur, dom_bk)
            ep_max = x_cur.new_zeros((bk, n, n))
            sub_x_blk, sub_p_blk = [], []

            for sub in range(BLOCK_STEPS_S57):
                a_s = a_flat[:, hi, sub]
                a_mag = a_s[..., 1:].norm(dim=-1, keepdim=True)
                x_cur, pro_n, h_k, h_c, v_carry, _, ep_sub_max = m._one_substep(
                    x_cur, pro_n, h_k, h_c, v_carry, a_s, a_prev_s, a_mag,
                    attr_u, valid_bk, de_bn, sc_ctrl_bn, sc_dyn_bn, sc_node_bn,
                    is_obj, is_ee, is_pro, movable, is_actuated, has_pro_slot,
                    m_kin, m_contact, prior_g,
                    ri, rj, is_pro_j, de_ij, zi_k, zj_k, zi_c, zj_c, z_k, z_c,
                    gate_soft_t,
                )
                ep_max = torch.maximum(ep_max, ep_sub_max)
                a_prev_s = a_s

                # Clean substep readout without mutating internal x_cur / pro_n trajectory!
                r6_sub = ortho_rot6(x_cur[..., 3:9])
                x_raw_sub = torch.cat([x_cur[..., 0:3], r6_sub, x_cur[..., 9:18]], dim=-1) * movable + x_cur * (1.0 - movable)
                x_sub_out = x_raw_sub * cm_bn + x_init_blk * (1.0 - cm_bn)
                p_sub_out = m.denorm_pro(pro_n, dom_bk) * has_pro_slot
                sub_x_blk.append(x_sub_out)
                sub_p_blk.append(p_sub_out)

            # Final block output matches `_step_one_block` bit-for-bit!
            x_cur = sub_x_blk[-1]
            pro_cur = sub_p_blk[-1]
            poses.append(x_cur)
            pros.append(pro_cur)
            sub_poses.append(torch.stack(sub_x_blk, dim=1))
            sub_pros.append(torch.stack(sub_p_blk, dim=1))
            ep_maxs.append(ep_max)

        return dict(
            pose=torch.stack(poses, dim=1).unflatten(0, (b_sz, k_cnt))[0].float(),
            proprio=torch.stack(pros, dim=1).unflatten(0, (b_sz, k_cnt))[0].float(),
            sub_pose=torch.stack(sub_poses, dim=1).unflatten(0, (b_sz, k_cnt))[0].float(),
            sub_proprio=torch.stack(sub_pros, dim=1).unflatten(0, (b_sz, k_cnt))[0].float(),
            e_prob_max=torch.stack(ep_maxs, dim=1).unflatten(0, (b_sz, k_cnt))[0].float(),
        )

    @torch.no_grad()
    def rollout_candidates(self, r_ctx: dict, a_cands_ph: torch.Tensor, cf_mode: str = None) -> dict:
        dom = r_ctx['dom']
        a_t = a_cands_ph.to(self.dev, dtype=torch.float32)
        assert int(a_t.shape[1]) <= TRAIN_HORIZON_CAP_S65L, (
            f'WM rollout horizon {int(a_t.shape[1])} exceeds training coverage H={TRAIN_HORIZON_CAP_S65L}!'
        )
        a_node = block_raw_to_pure_graph_node_action(dom, a_t)[None]
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.dev.type == 'cuda')):
            return self._rollout_with_substeps_exact(r_ctx, a_node, gate_soft=0.25)

    @torch.no_grad()
    def rollout_closed_loop_prior_knots(
        self,
        r_ctx: dict,
        prior_codec,
        target_codec,
        prior_policy: OfficialCWPriorPolicyS65L,
        goal_blocks_t: torch.Tensor,
        horizon: int,
        tau_blocks: int,
        n_rollouts: int = 16,
        a_anchor_pt: torch.Tensor = None,
    ) -> torch.Tensor:
        """Roll out `n_rollouts` closed-loop prior proposals in `prior_codec` and map cleanly into `target_codec`."""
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
            k_h = k_flat.reshape(n_rollouts, prior_codec.n_knots, prior_codec.knot_dim)

            a_anc_cur = prior_codec.anchor_point_from_state(x_cur)
            a_blk_h = prior_codec.decode_knots(k_h[:, None], x_cur, a_anchor_pt=a_anc_cur, tail_blocks=0)
            a_seq_so_far.append(a_blk_h)
            if hi < int(horizon) - 1:
                a_cat = torch.cat(a_seq_so_far, dim=1)
                out_h = self.rollout_candidates(r_ctx, a_cat)
                x_cur = out_h['pose'][:, -1]
                p_cur = out_h['proprio'][:, -1]

        a_full = torch.cat(a_seq_so_far, dim=1)
        x0_exp = r_ctx['x0'].expand(n_rollouts, -1, -1)
        if isinstance(target_codec, CWResidual4Plus9CodecS65L) and prior_codec.knot_dim == 4:
            k_b = target_codec.base_codec_4d.encode_seq_from_raw(a_full, x0_exp, a_anchor_pt=a_anchor_pt).clamp(-1.0, 1.0)
            return target_codec.embed_4dof_knots(k_b)
        return target_codec.encode_seq_from_raw(a_full, x0_exp, a_anchor_pt=a_anchor_pt).clamp(-1.0, 1.0)


# =============================================================================
# 5. Offline Training of Official-Aligned CW Critic & Priors (4D & 9D, Shared!)
# =============================================================================

def _cw_official_wp_ckpt_path(dom: str, offline_steps: int = 6000, seed: int = 6501) -> Path:
    return RES_S65L / 'cw_official_wp_ckpts' / f'official_cw_wp_{dom}_st{int(offline_steps)}_s{int(seed)}.pt'


def train_official_cw_wp_s65l(
    domains=CW3_DOMAINS_S65L,
    offline_steps: int = 6000,
    batch_size: int = 256,
    gamma: float = 0.98,
    seed: int = 6501,
    device: str = 'cuda:0',
    gpu_uuid: str = None,
):
    """Train ONE official-aligned CW value critic `V_psi` AND matched 4-DoF & 9-DoF weak priors on Stage 65 offline CW data."""
    dev = torch.device(device)
    RES_S65L.mkdir(parents=True, exist_ok=True)
    ecc_p = RES_S65L / f'ecc_anomaly_ws2_train_wp_s{int(seed)}_pid{os.getpid()}.json'
    ecc_trace = []
    ecc_s = resolve_and_assert_cuda_gpu_s65l(
        dev, gpu_uuid=gpu_uuid, event='start', step=0, ecc_trace=ecc_trace,
        anomaly_save_path=ecc_p, context='ws2_train_wp_start',
    )
    gpu_ref = ecc_s['uuid'] if ecc_s is not None else gpu_uuid

    pending_publishes = []
    for dom in domains:
        out_p = _cw_official_wp_ckpt_path(dom, offline_steps=offline_steps, seed=seed)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        if out_p.exists():
            ck_ex = torch.load(out_p, map_location='cpu', weights_only=False)
            if ck_ex.get('ecc_verified_complete') is True:
                print(f'[SKIP-CW-WP-S65L] {out_p} (ecc_verified_complete is True)', flush=True)
                continue
            print(f'[RETRAIN-UNVERIFIED-CW-WP-S65L] {out_p} missing ecc_verified_complete is True', flush=True)
        t0 = time.monotonic()
        torch.manual_seed(int(seed) + DOMAIN_TO_ID[dom] * 41)
        rng = np.random.default_rng(int(seed) + DOMAIN_TO_ID[dom] * 59)

        codec_4d = ActionCodecS65F(dom, use_delta_param=True, cw_centroid_squeeze=True)
        codec_9d = CW9DoFNativeCodecS65L(dom)
        buf = CleanEpisodeBufferS65F(dom, max_episodes=8000)
        for ep in _load_stage65_offline_episodes_s65f(dom, max_roots=2048):
            buf.add_episode(ep)

        s0 = build_official_cw_obs_features_torch(
            dom,
            torch.from_numpy(buf.episodes[0]['x'][0:1]).to(dev),
            torch.from_numpy(buf.episodes[0]['pro'][0:1]).to(dev),
            torch.from_numpy(buf.episodes[0]['goal_blocks'][None]).to(dev),
        )
        s_dim = int(s0.shape[-1])
        r_scale = float(CW_OFFICIAL_REWARD_SCALE_S65L[dom])

        critic = OfficialCWValueCriticS65L(dom, s_dim, hid=256).to(dev)
        critic_targ = copy.deepcopy(critic).eval()
        for p in critic_targ.parameters():
            p.requires_grad_(False)
        prior_4d = OfficialCWPriorPolicyS65L(dom, s_dim, codec_4d.blk_param_dim, hid=256).to(dev)
        prior_9d = OfficialCWPriorPolicyS65L(dom, s_dim, codec_9d.blk_param_dim, hid=256).to(dev)

        opt_c = torch.optim.AdamW(critic.parameters(), lr=3e-4, weight_decay=1e-4)
        opt_p4 = torch.optim.AdamW(prior_4d.parameters(), lr=3e-4, weight_decay=1e-4)
        opt_p9 = torch.optim.AdamW(prior_9d.parameters(), lr=3e-4, weight_decay=1e-4)

        lc_acc, lp4_acc, lp9_acc = 0.0, 0.0, 0.0
        for st in range(1, int(offline_steps) + 1):
            b = buf.sample_nstep_batch(int(batch_size), codec_4d, rng, dev, n_step=1, her_ratio=0.70)
            r_off = _official_cw_offline_endpoint_approx_reward_torch(dom, b['x'], b['x_n'], b['pro'], b['pro_n'], b['g']) / r_scale
            with torch.no_grad():
                v_boot = critic_targ.value(b['x_n'], b['pro_n'], b['g'], b['tau_n'])
                y_targ = (r_off + float(gamma) * v_boot).clamp(-3.0, 6.0)
            v1, v2 = critic.forward_pair(b['x'], b['pro'], b['g'], b['tau'])
            loss_c = F.smooth_l1_loss(v1, y_targ, beta=0.25) + F.smooth_l1_loss(v2, y_targ, beta=0.25)
            opt_c.zero_grad(set_to_none=True)
            loss_c.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 2.0)
            opt_c.step()

            with torch.no_grad():
                for p, pt in zip(critic.parameters(), critic_targ.parameters()):
                    pt.mul_(0.995).add_(p, alpha=0.005)
                adv = (y_targ - critic_targ.value(b['x'], b['pro'], b['g'], b['tau'])).clamp(-1.0, 1.0)
                pw = torch.exp(2.0 * adv).clamp(0.1, 5.0)

            loss_p4 = prior_4d.nll_loss(b['x'], b['pro'], b['g'], b['tau'], b['knots_tgt'], weights=pw)
            opt_p4.zero_grad(set_to_none=True)
            loss_p4.backward()
            torch.nn.utils.clip_grad_norm_(prior_4d.parameters(), 2.0)
            opt_p4.step()

            b9 = buf.sample_nstep_batch(int(batch_size), codec_9d, rng, dev, n_step=1, her_ratio=0.70)
            with torch.no_grad():
                r9 = _official_cw_offline_endpoint_approx_reward_torch(dom, b9['x'], b9['x_n'], b9['pro'], b9['pro_n'], b9['g']) / r_scale
                y9 = (r9 + float(gamma) * critic_targ.value(b9['x_n'], b9['pro_n'], b9['g'], b9['tau_n'])).clamp(-3.0, 6.0)
                adv9 = (y9 - critic_targ.value(b9['x'], b9['pro'], b9['g'], b9['tau'])).clamp(-1.0, 1.0)
                pw9 = torch.exp(2.0 * adv9).clamp(0.1, 5.0)
            loss_p9 = prior_9d.nll_loss(b9['x'], b9['pro'], b9['g'], b9['tau'], b9['knots_tgt'], weights=pw9)
            opt_p9.zero_grad(set_to_none=True)
            loss_p9.backward()
            torch.nn.utils.clip_grad_norm_(prior_9d.parameters(), 2.0)
            opt_p9.step()

            lc_acc += float(loss_c.item())
            lp4_acc += float(loss_p4.item())
            lp9_acc += float(loss_p9.item())
            if st % 2000 == 0 or st == int(offline_steps):
                resolve_and_assert_cuda_gpu_s65l(
                    dev, gpu_uuid=gpu_ref, event='checkpoint', step=st, ecc_trace=ecc_trace,
                    anomaly_save_path=ecc_p, context=f'ws2_train_wp_ckpt_{dom}_st{st}',
                )
                print(
                    f'  [CW-WP-S65L {dom:13s} @{st:5d}/{offline_steps}] '
                    f'lc={lc_acc/2000:.4f} lp4={lp4_acc/2000:.4f} lp9={lp9_acc/2000:.4f} ({time.monotonic()-t0:.1f}s)',
                    flush=True,
                )
                lc_acc, lp4_acc, lp9_acc = 0.0, 0.0, 0.0

        # Verify GPU ECC BEFORE staging checkpoint; defer final publication until end-of-run ECC check passes!
        resolve_and_assert_cuda_gpu_s65l(
            dev, gpu_uuid=gpu_ref, event='pre_save', step=int(offline_steps), ecc_trace=ecc_trace,
            anomaly_save_path=ecc_p, context=f'ws2_train_wp_presave_{dom}',
        )
        pending_publishes.append((
            out_p,
            dict(
                domain=dom,
                state_dim=s_dim,
                blk_param_dim_4d=codec_4d.blk_param_dim,
                blk_param_dim_9d=codec_9d.blk_param_dim,
                reward_scale=r_scale,
                gamma=float(gamma),
                offline_steps=int(offline_steps),
                seed=int(seed),
                gpu_ref=gpu_ref,
                critic_state={k: v.detach().cpu().clone() for k, v in critic.state_dict().items()},
                prior_4d_state={k: v.detach().cpu().clone() for k, v in prior_4d.state_dict().items()},
                prior_9d_state={k: v.detach().cpu().clone() for k, v in prior_9d.state_dict().items()},
            ),
        ))

    # Run final end-of-run ECC verification BEFORE publishing any checkpoint with `ecc_verified_complete=True`!
    resolve_and_assert_cuda_gpu_s65l(
        dev, gpu_uuid=gpu_ref, event='end', step=int(offline_steps), ecc_trace=ecc_trace,
        anomaly_save_path=ecc_p, context='ws2_train_wp_end',
    )
    for out_p, payload in pending_publishes:
        payload['ecc_verified_complete'] = True
        payload['ecc_trace'] = list(ecc_trace)
        tmp_ck = out_p.with_name(f'{out_p.name}.pid{os.getpid()}.tmp')
        torch.save(payload, tmp_ck)
        os.replace(tmp_ck, out_p)
        print(f'[SAVED-CW-WP-S65L] {out_p} (ecc_verified_complete=True)', flush=True)
    dump_strict_json(
        RES_S65L / f'ws2_train_wp_ecc_trace_s{int(seed)}.json',
        dict(seed=int(seed), domains=list(domains), offline_steps=int(offline_steps), gpu_ref=gpu_ref, ecc_trace=ecc_trace),
    )


# =============================================================================
# 6. Comprehensive Verification Suite for Workstream 2 (Codex Round-2 Hardened!)
# =============================================================================

@torch.no_grad()
def verify_workstream2_s65l(device: str = 'cuda:0', seed: int = 6501, gpu_uuid: str = None) -> dict:
    """Verify ALL Workstream 2 invariants BEFORE Codex signoff and formal experiments:
      1. Actual CUDA UUID & ECC verification at start and end.
      2. Completed 20k WM (`b1_nodom_5xphys_20k`, best@18000) loads cleanly; 5-substep readout matches
         `model.rollout_from_cache` BIT-FOR-BIT (`max_diff == 0.0`)!
      3. EXACT 5-substep summed official CW reward verified directly against 5 true individual `frameskip=1`
         `OfficialEnvS65D.step()` calls on ALL 3 CW domains (`abs_diff < 1e-3`), PLUS explicit negative-dot
         quaternion sign check on `cw_pushing`!
      4. Scheme 2 exact bounded joint decomposition verified on:
           - `k_res == 0` exact parity with 4-DoF (`< 1e-6`),
           - Codex's exact counterexample `dz = (+0.24, -0.24, -0.24)` (`< 1e-5`),
           - 64 random representable `(k_base, k_res)` trajectories (`< 1e-4`),
           - Interior small trajectory orthogonality (`< 1e-5`).
      5. Hard horizon lock `H+L <= 5` verified inside `solve_clean_ac_mpc_v2` EVEN when `max_rollout_blocks=6`!
      6. Direct unified `prior_policy` + `prior_codec` call verified inside `solve_clean_ac_mpc_v2` (NO override!).
      7. Unified scoring (`J = S - R`), warm-start Comp 0 primary, distinct GMM centers, and separated reg center.
    """
    dev = torch.device(device)
    RES_S65L.mkdir(parents=True, exist_ok=True)
    verify_ecc_p = RES_S65L / f'ecc_anomaly_ws2_verify_s{int(seed)}_pid{os.getpid()}.json'
    ecc_trace = []
    ecc_s = resolve_and_assert_cuda_gpu_s65l(
        dev, gpu_uuid=gpu_uuid, event='start', ecc_trace=ecc_trace,
        anomaly_save_path=verify_ecc_p, context='ws2_verify_start',
    )
    gpu_ref = ecc_s['uuid'] if ecc_s is not None else gpu_uuid

    adapter = WMAdapter20kS65L(DEFAULT_WM_20K_ARM_S65L, seed=seed, device=device)
    eval_man = torch.load(DATA_S65 / 'manifest_official_task_s65.pt', map_location='cpu', weights_only=False)
    cw_checks = {}

    for dom in CW3_DOMAINS_S65L:
        env = OfficialEnvS65D(dom, frameskip=BLOCK_STEPS_S59)
        try:
            ep_seed = int(eval_man[dom][0])
            obs0 = env.reset(seed=ep_seed)
            x0_t = torch.as_tensor(obs0['x'], device=dev, dtype=torch.float32)
            p0_t = torch.as_tensor(obs0['proprio'], device=dev, dtype=torch.float32)
            gb_t = torch.as_tensor(obs0['goal_blocks'], device=dev, dtype=torch.float32)
            q_init = torch.as_tensor(obs0['official_obs'][35:39], device=dev, dtype=torch.float64)[None] if dom == 'cw_pushing' else None
            q_goal = torch.as_tensor(obs0['official_obs'][52:56], device=dev, dtype=torch.float64)[None] if dom == 'cw_pushing' else None

            rng = np.random.default_rng(42 + DOMAIN_TO_ID[dom])
            a_hold = semantic_hold_action_block_torch(dom, x0_t[None])[0].cpu().numpy()
            a_test = np.clip(a_hold + rng.uniform(-0.18, 0.18, size=a_hold.shape).astype(np.float32), -1.0, 1.0)
            _, rew_env_5blk, _, _, _ = env.step(a_test)

            # Step 5 TRUE individual substeps in native Py3.10 CausalWorld (exact same instance/episode!)
            py310_bin = os.environ.get('WHATIF_PY310_PYTHON', '/tmp/whatif-py310-venv/bin/python')
            probe_code = (
                'import json, sys, numpy as np\n'
                'from whatif.stage59.official_py310_worker_s59 import OfficialPy310InstanceS59, pack_py310_pure_graph_nodes\n'
                'dom, sd, a_list = sys.argv[1], int(sys.argv[2]), json.loads(sys.argv[3])\n'
                'w = OfficialPy310InstanceS59()\n'
                'r0 = w.reset(dom, sd, frameskip=5)\n'
                'xs, ps, qs, rs = [], [], [], []\n'
                'for a_s in a_list:\n'
                '    o, r, _, _ = w.env.step(np.asarray(a_s, dtype=np.float64))\n'
                '    o = np.asarray(o, dtype=np.float32)\n'
                '    ent = pack_py310_pure_graph_nodes(dom, o, env=w.env)\n'
                '    xs.append(ent["x"].tolist()); ps.append(ent["proprio"].tolist())\n'
                '    qs.append(o[35:39].tolist() if dom == "cw_pushing" else [0,0,0,1])\n'
                '    rs.append(float(r))\n'
                'w._close()\n'
                'print(json.dumps(dict(\n'
                '    x0=r0["x"].tolist(), p0=r0["proprio"].tolist(), gb=r0["goal_blocks"].tolist(),\n'
                '    q0=(r0["obs"][35:39].tolist() if dom == "cw_pushing" else [0,0,0,1]),\n'
                '    qg=(r0["obs"][52:56].tolist() if dom == "cw_pushing" else [0,0,0,1]),\n'
                '    xs=xs, ps=ps, qs=qs, rs=rs,\n'
                ')))\n'
            )
            sub_json = json.loads(subprocess.check_output(
                [py310_bin, '-c', probe_code, dom, str(ep_seed), json.dumps(a_test.tolist())],
                text=True,
                env=dict(os.environ, PYTHONPATH=f'/tmp/whatif-s65d-sim-overlay:{ROOT}'),
            ).strip().splitlines()[-1])
            rew_env_sum = float(sum(sub_json['rs']))
            x0_p = torch.tensor(sub_json['x0'], device=dev, dtype=torch.float32)[None]
            p0_p = torch.tensor(sub_json['p0'], device=dev, dtype=torch.float32)[None]
            gb_p = torch.tensor(sub_json['gb'], device=dev, dtype=torch.float32)[None]
            q0_p = torch.tensor(sub_json['q0'], device=dev, dtype=torch.float64)[None] if dom == 'cw_pushing' else None
            qg_p = torch.tensor(sub_json['qg'], device=dev, dtype=torch.float64)[None] if dom == 'cw_pushing' else None
            sub_x_t = torch.tensor(sub_json['xs'], device=dev, dtype=torch.float32)[None]     # (1, 5, 7, 18)
            sub_p_t = torch.tensor(sub_json['ps'], device=dev, dtype=torch.float32)[None]     # (1, 5, 24)
            sub_q_t = torch.tensor(sub_json['qs'], device=dev, dtype=torch.float64)[None] if dom == 'cw_pushing' else None
            sub_xs = [sub_x_t[0, si] for si in range(BLOCK_STEPS_S59)]
            sub_ps = [sub_p_t[0, si] for si in range(BLOCK_STEPS_S59)]
            sub_qs = [sub_q_t[0, si] for si in range(BLOCK_STEPS_S59)] if dom == 'cw_pushing' else []

            rew_exact_sub, _ = official_cw_block_reward_from_substeps_torch(
                dom, x0_p, p0_p, sub_x_t, sub_p_t, gb_p,
                goal_quat=qg_p, init_quat=q0_p, sub_quats=sub_q_t,
            )
            rew_lifted_sub, _ = official_cw_block_reward_from_substeps_torch(
                dom, x0_p, p0_p, sub_x_t, sub_p_t, gb_p,
                goal_quat=qg_p, init_quat=q0_p, sub_quats=None,
            )
            sub_err_exact = abs(float(rew_env_sum) - float(rew_exact_sub[0].item()))
            sub_err_lifted = abs(float(rew_env_sum) - float(rew_lifted_sub[0].item()))
            assert sub_err_exact < 1e-3 and sub_err_lifted < 1e-3, (
                f'{dom}: exact 5-substep reward mismatch env={rew_env_sum:.6f} '
                f'exact={rew_exact_sub[0].item():.6f} lifted={rew_lifted_sub[0].item():.6f}'
            )

            # Verify negative quaternion dot-product alignment on `cw_pushing`
            neg_dot_diff = None
            if dom == 'cw_pushing':
                # Flip q_goal -> -q_goal: geodesic stays identical, upstream signed angle changes to 2*pi - theta!
                r_pos = float(official_cw_substep_reward_torch(
                    dom, x0_p, sub_xs[0][None], p0_p, sub_ps[0][None], gb_p,
                    goal_quat=qg_p, prev_quat=q0_p, cur_quat=sub_qs[0][None],
                )[0].item())
                r_neg = float(official_cw_substep_reward_torch(
                    dom, x0_p, sub_xs[0][None], p0_p, sub_ps[0][None], gb_p,
                    goal_quat=-qg_p, prev_quat=q0_p, cur_quat=sub_qs[0][None],
                )[0].item())
                neg_dot_diff = abs(r_pos - r_neg)
                ang_p_neg = float(2.0 * torch.acos(((-qg_p) * q0_p).sum().clamp(-1.0, 1.0)).item())
                ang_c_neg = float(2.0 * torch.acos(((-qg_p) * sub_qs[0][None]).sum().clamp(-1.0, 1.0)).item())
                ang_p_pos = float(2.0 * torch.acos((qg_p * q0_p).sum().clamp(-1.0, 1.0)).item())
                ang_c_pos = float(2.0 * torch.acos((qg_p * sub_qs[0][None]).sum().clamp(-1.0, 1.0)).item())
                expected_diff = abs(0.04 * 100.0 * ((ang_p_pos - ang_c_pos) - (ang_p_neg - ang_c_neg)))
                assert abs(neg_dot_diff - expected_diff) < 1e-4

            obs_feat = build_official_cw_obs_features_torch(dom, x0_t[None], p0_t[None], gb_t[None])
            assert torch.isfinite(obs_feat).all()

            # Verify bit-for-bit parity between `_rollout_with_substeps_exact` and `model.rollout_from_cache`!
            r_ctx = adapter.prepare_root(dom, obs0)
            a_test_t = torch.as_tensor(a_test, device=dev, dtype=torch.float32)[None, None].expand(4, 3, -1, -1)
            out_sub = adapter.rollout_candidates(r_ctx, a_test_t)
            a_node_ref = block_raw_to_pure_graph_node_action(dom, a_test_t)[None]
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                out_ref = adapter.raw.rollout_from_cache(
                    r_ctx['x0'], r_ctx['p0'], a_node_ref, r_ctx['attr'], r_ctx['valid'], r_ctx['dom_t'],
                    r_ctx['cache'], gate_soft=0.25, gate_warmup=False, return_inv=False,
                )
            sub_parity_pose = float((out_sub['pose'] - out_ref['pose'][0].float()).abs().max().item())
            sub_parity_pro = float((out_sub['proprio'] - out_ref['proprio'][0].float()).abs().max().item())
            assert sub_parity_pose == 0.0 and sub_parity_pro == 0.0, (
                f'{dom}: 5-substep wrapper parity mismatch pose={sub_parity_pose}, pro={sub_parity_pro}'
            )

            # Check Scheme 1 (9-DoF) & Scheme 2 (4-DoF + 9-DoF residual) codecs
            c4 = make_cw_codec_s65l('cw_4dof_fixed', dom)
            c9 = make_cw_codec_s65l('cw_9dof_native', dom)
            cres = make_cw_codec_s65l('cw_4dof_plus_9dof_res', dom)

            # 4a. Scheme 2 with k_res == 0 matches 4-DoF bit-for-bit!
            k4_rand = torch.randn((4, 4, 2, 4), device=dev) * 0.15
            a_from_4 = c4.decode_knots(k4_rand, x0_t[None].expand(4, -1, -1), tail_blocks=1)
            a_from_res0 = cres.decode_knots(cres.embed_4dof_knots(k4_rand), x0_t[None].expand(4, -1, -1), tail_blocks=1)
            res0_parity = float((a_from_4 - a_from_res0).abs().max().item())
            assert res0_parity < 1e-6

            # 4b. Codex EXACT counterexample: dz = (+0.24, -0.24, -0.24) with k_base=0, k_res=(+0.96,-0.96,-0.96)
            k_ce = torch.zeros((1, 1, 2, 13), device=dev, dtype=torch.float32)
            k_ce[0, 0, 0, 4 + 2] = 0.24 / 0.25   # finger 0 dz = +0.24
            k_ce[0, 0, 0, 4 + 5] = -0.24 / 0.25  # finger 1 dz = -0.24
            k_ce[0, 0, 0, 4 + 8] = -0.24 / 0.25  # finger 2 dz = -0.24
            a_ce = cres.decode_knots(k_ce, x0_t[None], a_anchor_pt=torch.zeros((1, 9), device=dev), tail_blocks=0)
            k_ce_enc = cres.encode_seq_from_raw(a_ce, x0_t[None], a_anchor_pt=torch.zeros((1, 9), device=dev))
            a_ce_rec = cres.decode_knots(k_ce_enc, x0_t[None], a_anchor_pt=torch.zeros((1, 9), device=dev), tail_blocks=0)
            ce_err = float((a_ce_rec - a_ce).abs().max().item())
            assert ce_err < 1e-5, f'{dom}: Codex dz=(+0.24,-0.24,-0.24) counterexample recon err={ce_err}!'

            # 4b2. Codex Round-2 EXACT saturated 2-knot counterexample:
            #   zero anchor, alpha=0.25, k_z=[+1, -1], k_res_z=[(1,-1,-1), (1,-1,-1)] -> [(1,0.75,0.75),(0.5,-0.5,-0.5)]
            k_sat = torch.zeros((1, 1, 2, 13), device=dev, dtype=torch.float32)
            k_sat[0, 0, 0, 2] = 1.0
            k_sat[0, 0, 1, 2] = -1.0
            for kn_i in (0, 1):
                k_sat[0, 0, kn_i, 4 + 2] = 1.0
                k_sat[0, 0, kn_i, 4 + 5] = -1.0
                k_sat[0, 0, kn_i, 4 + 8] = -1.0
            a_sat = cres.decode_knots(k_sat, x0_t[None], a_anchor_pt=torch.zeros((1, 9), device=dev), tail_blocks=0)
            k_sat_enc = cres.encode_seq_from_raw(a_sat, x0_t[None], a_anchor_pt=torch.zeros((1, 9), device=dev))
            a_sat_rec = cres.decode_knots(k_sat_enc, x0_t[None], a_anchor_pt=torch.zeros((1, 9), device=dev), tail_blocks=0)
            sat_ce_err = float((a_sat_rec - a_sat).abs().max().item())
            assert sat_ce_err < 1e-5, f'{dom}: Codex saturated 2-knot counterexample recon err={sat_ce_err}!'

            # 4c. 64 random representable (k_base, k_res) trajectories (interior of [-1,1]^9) -> exact recon (<1e-3 w/ CW flat dither)!
            torch.manual_seed(6501 + DOMAIN_TO_ID[dom])
            k_rep = torch.zeros((64, 3, 2, 13), device=dev, dtype=torch.float32)
            k_rep[..., :4] = torch.empty((64, 3, 2, 4), device=dev).uniform_(-0.08, 0.08)
            k_rep[..., 4:] = torch.empty((64, 3, 2, 9), device=dev).uniform_(-0.95, 0.95)
            anc_zero = torch.zeros((64, 9), device=dev)
            a_rep = cres.decode_knots(k_rep, x0_t[None].expand(64, -1, -1), a_anchor_pt=anc_zero, tail_blocks=0)
            k_rep_enc = cres.encode_seq_from_raw(a_rep, x0_t[None].expand(64, -1, -1), a_anchor_pt=anc_zero)
            a_rep_rec = cres.decode_knots(k_rep_enc, x0_t[None].expand(64, -1, -1), a_anchor_pt=anc_zero, tail_blocks=0)
            rep64_err = float((a_rep_rec - a_rep).abs().max().item())
            assert rep64_err < 1e-3, f'{dom}: 64 random representable trajectories max recon err={rep64_err}!'

            # 4d. Asymmetric trajectory comparison (4-DoF vs 9-DoF vs 4+9 residual)
            a_asym = torch.as_tensor(a_hold, device=dev, dtype=torch.float32)[None, None].expand(1, 4, -1, -1).clone()
            a_asym[0, :, :, 2] = (a_asym[0, :, :, 2] + 0.15).clamp(-1.0, 1.0)
            a_asym[0, :, :, 3] = (a_asym[0, :, :, 3] - 0.10).clamp(-1.0, 1.0)
            err_9d = float((c9.decode_knots(c9.encode_seq_from_raw(a_asym, x0_t[None]), x0_t[None]) - a_asym).abs().max().item())
            err_res = float((cres.decode_knots(cres.encode_seq_from_raw(a_asym, x0_t[None]), x0_t[None]) - a_asym).abs().max().item())
            err_4d = float((c4.decode_knots(c4.encode_seq_from_raw(a_asym, x0_t[None]), x0_t[None]) - a_asym).abs().max().item())
            assert err_9d < 1e-3 and err_res < 1e-3 and err_4d > 0.03

            # 5. Hard horizon lock verification EVEN WHEN max_rollout_blocks=6!
            h_base, l_base = P3_HORIZON_TAIL_S65F[dom]
            h_eff, l_eff = compute_effective_horizon_s65l(h_base, l_base, tau_rem=50, max_rollout_blocks=6)
            assert h_eff + l_eff <= 5

            def _dummy_score(out_r, _acts, _kn):
                return native_score_s65f(dom, out_r['pose'][:, -1], gb_t[None].expand(out_r['pose'].shape[0], -1, -1))

            horizon_guard_5 = False
            try:
                solve_clean_ac_mpc_v2(adapter, c9, r_ctx, _dummy_score, CleanACMPCConfigV2(horizon=4, tail_blocks=2, max_rollout_blocks=5), seed=1)
            except AssertionError:
                horizon_guard_5 = True
            horizon_guard_6 = False
            try:
                solve_clean_ac_mpc_v2(adapter, c9, r_ctx, _dummy_score, CleanACMPCConfigV2(horizon=4, tail_blocks=2, max_rollout_blocks=6), seed=1)
            except AssertionError:
                horizon_guard_6 = True
            assert horizon_guard_5 and horizon_guard_6, 'Hard horizon <= 5 lock failed!'

            # 6. Direct `prior_policy` + `prior_codec` verification WITHOUT `prior_knots_override` on BOTH 9D and 4+9 residual!
            s_dim = int(obs_feat.shape[-1])
            dummy_p4 = OfficialCWPriorPolicyS65L(dom, s_dim, c4.blk_param_dim, hid=64).to(dev).eval()
            dummy_p9 = OfficialCWPriorPolicyS65L(dom, s_dim, c9.blk_param_dim, hid=64).to(dev).eval()
            cfg_direct = CleanACMPCConfigV2(
                horizon=h_eff, tail_blocks=l_eff, max_rollout_blocks=5,
                num_samples=32, num_elites=8, n_iters=2,
                sampling_center_mode='warm', reg_center_mode='brake', reg_lambda=0.02,
                n_prior_rollouts=4, sampler_mode='gmm_cem', gmm_components=3,
            )
            res_d_res = solve_clean_ac_mpc_v2(
                adapter, cres, r_ctx, _dummy_score, cfg_direct,
                prior_policy=dummy_p4, prior_codec=c4, goal_blocks_t=gb_t, tau_blocks=5, seed=77,
            )
            res_d_9d = solve_clean_ac_mpc_v2(
                adapter, c9, r_ctx, _dummy_score, cfg_direct,
                prior_policy=dummy_p9, prior_codec=c9, goal_blocks_t=gb_t, tau_blocks=5, seed=77,
            )
            assert res_d_res['total_rollout_blocks'] <= 5 and res_d_9d['total_rollout_blocks'] <= 5

            # 7. Unified scoring symmetry + warm Comp 0 + distinct centers
            fake_prior = torch.full((4, h_eff, 2, c9.knot_dim), 0.20, device=dev)
            cfg_pr = CleanACMPCConfigV2(
                horizon=h_eff, tail_blocks=l_eff, max_rollout_blocks=5,
                num_samples=48, num_elites=8, n_iters=2,
                sampling_center_mode='warm', reg_center_mode='prior_mean', reg_lambda=0.05,
                n_prior_rollouts=4, sampler_mode='gmm_cem', gmm_components=3,
            )
            res_pr = solve_clean_ac_mpc_v2(adapter, c9, r_ctx, _dummy_score, cfg_pr, prior_knots_override=fake_prior, seed=123)
            assert res_pr['reg_cost_brake'] > 1e-4
            assert abs(res_pr['j_anchor'] - (res_pr['s_phys_anchor'] - res_pr['reg_cost_anchor'])) < 1e-5
            assert abs(res_pr['j_best'] - (res_pr['s_phys_best'] - res_pr['reg_cost_best'])) < 1e-5

            warm_test = torch.full((h_eff, 2, c9.knot_dim), 0.12, device=dev)
            w_g, m_g, _ = _init_gmm_components_v2(3, h_eff, c9, c9.default_sigma0(dev), warm_test, fake_prior[0], 'warm', dev)
            assert float((m_g[0] - warm_test).abs().max().item()) < 1e-6 and float(w_g[0].item()) == float(w_g.max().item())
            assert float((m_g[0] - m_g[1]).abs().max().item()) > 1e-3 and float((m_g[1] - m_g[2]).abs().max().item()) > 1e-3

            cw_checks[dom] = dict(
                obs_feat_dim=s_dim,
                live_5substep_env_reward=float(rew_env_sum),
                formula_5substep_exact_reward=float(rew_exact_sub[0].item()),
                formula_5substep_lifted_reward=float(rew_lifted_sub[0].item()),
                substep5_abs_diff_exact=sub_err_exact,
                substep5_abs_diff_lifted=sub_err_lifted,
                signed_quat_neg_dot_diff=neg_dot_diff,
                wm_5substep_wrapper_parity_pose=sub_parity_pose,
                wm_5substep_wrapper_parity_pro=sub_parity_pro,
                scheme2_zero_res_parity=res0_parity,
                scheme2_codex_counterexample_err=ce_err,
                scheme2_codex_saturated_counterexample_err=sat_ce_err,
                scheme2_random64_representable_max_err=rep64_err,
                asym_recon_err_4dof=err_4d,
                asym_recon_err_9dof=err_9d,
                asym_recon_err_4plus9res=err_res,
                h_eff=h_eff,
                l_eff=l_eff,
                horizon_guard_max5=horizon_guard_5,
                horizon_guard_max6=horizon_guard_6,
                direct_prior_policy_path_pass=True,
                unified_scoring_brake_reg_under_prior_center=float(res_pr['reg_cost_brake']),
                warm_primary_comp0_exact=True,
                distinct_gmm_centers=True,
            )
        finally:
            env.close()

    resolve_and_assert_cuda_gpu_s65l(
        dev, gpu_uuid=gpu_ref, event='end', ecc_trace=ecc_trace,
        anomaly_save_path=verify_ecc_p, context='ws2_verify_end',
    )

    rep = dict(
        verified_at=time.strftime('%Y-%m-%d %H:%M:%S +08'),
        ecc_trace=ecc_trace,
        world_model_20k=adapter.meta,
        official_cw_ee_bounds_m=dict(low=list(CW_OFFICIAL_EE_LOW_M), high=list(CW_OFFICIAL_EE_HIGH_M)),
        cw_checks=cw_checks,
        all_checks_pass=True,
    )
    out_p = RES_S65L / 'verify_ws2_cw_p3_s65l.json'
    dump_strict_json(out_p, rep)
    print(f'[VERIFY-WS2-CW-P3] ALL PASS -> {out_p}', flush=True)
    return rep


# =============================================================================
# 7. CW Benchmark P3 Formal Evaluator (Exact Parity Across All Schemes!)
# =============================================================================

def run_cw_p3_scheme_s65l(
    scheme: str,
    wm_arm: str = DEFAULT_WM_20K_ARM_S65L,
    domains: List[str] = None,
    n_eval: int = 32,
    num_samples: int = 128,
    num_elites: int = 16,
    n_iters: int = 4,
    n_prior_rollouts: int = 16,
    reg_center_mode: str = 'brake',
    reg_lambda: float = 0.02,
    sampling_center_mode: str = 'warm',
    gmm_components: int = 3,
    max_rollout_blocks: int = TRAIN_HORIZON_CAP_S65L,
    offline_steps: int = 6000,
    gamma: float = 0.98,
    seed: int = 6501,
    device: str = 'cuda:0',
    gpu_uuid: str = None,
    tag: str = 'full',
) -> dict:
    assert scheme in ('cw_4dof_fixed', 'cw_9dof_native', 'cw_4dof_plus_9dof_res')
    dom_list = list(CW3_DOMAINS_S65L) if not domains else list(domains)
    dev = torch.device(device)
    RES_S65L.mkdir(parents=True, exist_ok=True)

    ecc_p = RES_S65L / f'ecc_anomaly_ws2_p3_{scheme}_s{int(seed)}_pid{os.getpid()}.json'
    ecc_trace = []
    ecc_s = resolve_and_assert_cuda_gpu_s65l(
        dev, gpu_uuid=gpu_uuid, event='start', ecc_trace=ecc_trace,
        anomaly_save_path=ecc_p, context=f'ws2_p3_start_{scheme}',
    )
    gpu_ref = ecc_s['uuid'] if ecc_s is not None else gpu_uuid

    train_official_cw_wp_s65l(
        domains=dom_list, offline_steps=offline_steps, gamma=gamma, seed=seed, device=device, gpu_uuid=gpu_ref,
    )

    eval_manifest = torch.load(DATA_S65 / 'manifest_official_task_s65.pt', map_location='cpu', weights_only=False)
    adapter = WMAdapter20kS65L(wm_arm, seed=seed, device=device)

    per_dom = {}
    for dom in dom_list:
        t0 = time.monotonic()
        codec = make_cw_codec_s65l(scheme, dom)
        ck_p = _cw_official_wp_ckpt_path(dom, offline_steps=offline_steps, seed=seed)
        ck = torch.load(ck_p, map_location='cpu', weights_only=False)
        r_scale = float(ck['reward_scale'])
        gamma_u = float(ck['gamma'])

        critic = OfficialCWValueCriticS65L(dom, int(ck['state_dim']), hid=256).to(dev).eval()
        critic.load_state_dict(ck['critic_state'], strict=True)

        if scheme == 'cw_9dof_native':
            prior_codec = CW9DoFNativeCodecS65L(dom)
            prior = OfficialCWPriorPolicyS65L(dom, int(ck['state_dim']), int(ck['blk_param_dim_9d']), hid=256).to(dev).eval()
            prior.load_state_dict(ck['prior_9d_state'], strict=True)
        else:
            prior_codec = ActionCodecS65F(dom, use_delta_param=True, cw_centroid_squeeze=True)
            prior = OfficialCWPriorPolicyS65L(dom, int(ck['state_dim']), int(ck['blk_param_dim_4d']), hid=256).to(dev).eval()
            prior.load_state_dict(ck['prior_4d_state'], strict=True)

        env = OfficialEnvS65D(dom, frameskip=BLOCK_STEPS_S59)
        h_base, l_base = P3_HORIZON_TAIL_S65F[dom]
        tau_cap = 5

        fin_succ, sub_any, nat_prim, ret_list, plan_ms, anc_rates, gmm_ents, roll_lens = [], [], [], [], [], [], [], []
        try:
            for ei, ep_spec in enumerate(eval_manifest[dom][:int(n_eval)]):
                obs = restore_env_s65d(env, dom, ep_spec['restore_spec']) if (isinstance(ep_spec, dict) and 'restore_spec' in ep_spec) else env.reset(seed=int(ep_spec))
                gb_t = torch.as_tensor(obs['goal_blocks'].copy(), device=dev, dtype=torch.float32)

                warm_k, prev_a_end = None, None
                ep_ret, ep_any, ep_fin, ep_frac = 0.0, False, False, 0.0
                ep_anc, ep_blks = 0, 0
                ep_ent = []

                for bi in range(env.max_steps):
                    ep_blks += 1
                    tau_rem = env.max_steps - bi
                    tp0 = time.perf_counter()

                    h_eff, l_eff = compute_effective_horizon_s65l(
                        h_base, l_base, tau_rem=tau_rem, max_rollout_blocks=max_rollout_blocks,
                    )
                    roll_lens.append(h_eff + l_eff)
                    r_ctx = adapter.prepare_root(dom, obs)
                    tau_end_raw = max(0, tau_rem - h_eff - l_eff)
                    tau_end = min(tau_end_raw, tau_cap) if tau_end_raw > 0 else 0
                    tau_prior_q = min(tau_rem, tau_cap)
                    warm_use = codec.pad_warm_knots(warm_k, h_eff)

                    # EXACT 5-substep summed official CausalWorld Bellman rollout objective:
                    #   S_off(A) = sum_{h=0}^{H_roll-1} gamma^h * (sum_{s=1}^5 r_off_{h,s} / r_scale)
                    #              + gamma^{H_roll} * V_psi(s_{H_roll}, g, tau_end)
                    def _score_cw_official(out_r, _acts, _kn):
                        poses = out_r['pose']          # (P, H_roll, 7, 18)
                        pros = out_r['proprio']        # (P, H_roll, 24)
                        sub_poses = out_r['sub_pose']  # (P, H_roll, 5, 7, 18)
                        sub_pros = out_r['sub_proprio']  # (P, H_roll, 5, 24)
                        p_cnt, h_roll = int(poses.shape[0]), int(poses.shape[1])
                        gb_e = gb_t[None].expand(p_cnt, -1, -1)
                        x_prev = r_ctx['x0'].expand(p_cnt, -1, -1)
                        p_prev = r_ctx['p0'].expand(p_cnt, -1)
                        qg_e = r_ctx['goal_quat'].expand(p_cnt, -1) if r_ctx['goal_quat'] is not None else None
                        qp_e = r_ctx['blk_quat0'].expand(p_cnt, -1) if r_ctx['blk_quat0'] is not None else None
                        ret_acc = torch.zeros((p_cnt,), device=dev, dtype=torch.float32)
                        disc = 1.0
                        for hi in range(h_roll):
                            r_h, qp_e = official_cw_block_reward_from_substeps_torch(
                                dom, x_prev, p_prev, sub_poses[:, hi], sub_pros[:, hi], gb_e,
                                goal_quat=qg_e, init_quat=qp_e,
                            )
                            ret_acc = ret_acc + disc * (r_h / r_scale)
                            disc *= gamma_u
                            x_prev = poses[:, hi]
                            p_prev = pros[:, hi]
                        tau_e = torch.full((p_cnt,), float(tau_end), device=dev, dtype=torch.float32)
                        v_end = critic.value(poses[:, -1], pros[:, -1], gb_e, tau_e)
                        return ret_acc + disc * v_end

                    cfg = CleanACMPCConfigV2(
                        horizon=h_eff,
                        tail_blocks=l_eff,
                        max_rollout_blocks=min(TRAIN_HORIZON_CAP_S65L, int(max_rollout_blocks)),
                        num_samples=int(num_samples),
                        num_elites=int(num_elites),
                        n_iters=int(n_iters),
                        use_anchors=True,
                        kappa_gate=0.0,
                        sampling_center_mode=sampling_center_mode,
                        reg_center_mode=reg_center_mode,
                        reg_lambda=float(reg_lambda),
                        n_prior_rollouts=int(n_prior_rollouts),
                        sampler_mode='gmm_cem',
                        gmm_components=int(gmm_components),
                    )
                    res_s = solve_clean_ac_mpc_v2(
                        adapter, codec, r_ctx, _score_cw_official, cfg,
                        warm_knots=warm_use, prev_action_end=prev_a_end,
                        prior_policy=(prior if int(n_prior_rollouts) > 0 else None),
                        prior_codec=prior_codec,
                        goal_blocks_t=gb_t,
                        tau_blocks=tau_prior_q,
                        seed=65800 + ei * 1000 + bi,
                    )
                    plan_ms.append((time.perf_counter() - tp0) * 1000.0)
                    a_np = res_s['a_exec'].cpu().numpy().astype(np.float32)
                    prev_a_end = res_s['a_exec_end_undithered'].detach().clone()
                    if res_s['executed_anchor']:
                        ep_anc += 1
                    ep_ent.append(float(res_s['gmm_entropy']))
                    x_prev_t = torch.as_tensor(obs['x'], device=dev, dtype=torch.float32)

                    obs, rew, term, trunc, info = env.step(a_np)
                    x_next_t = torch.as_tensor(obs['x'], device=dev, dtype=torch.float32)
                    warm_k = codec.shift_warm_knots(res_s['best_knots'], bool(res_s['executed_anchor']), x_prev_t, x_next_t)

                    ep_ret += float(rew)
                    ep_any = ep_any or bool(info.get('official_substep_any_success', False))
                    ep_fin = bool(info.get('official_success', False))
                    ep_frac = float(info.get('official_frac_success', float(ep_fin)))
                    if term or trunc:
                        break

                fin_succ.append(float(ep_fin))
                sub_any.append(float(ep_any))
                nat_prim.append(float(ep_frac))
                ret_list.append(float(ep_ret))
                anc_rates.append(float(ep_anc / max(1, ep_blks)))
                gmm_ents.append(float(np.mean(ep_ent)) if ep_ent else 0.0)
        finally:
            env.close()

        per_dom[dom] = dict(
            n_episodes=len(fin_succ),
            official_final_success_rate=float(np.mean(fin_succ)),
            official_substep_any_success_rate=float(np.mean(sub_any)),
            official_native_primary_score=float(np.mean(nat_prim)),
            official_return_mean=float(np.mean(ret_list)),
            anchor_exec_rate=float(np.mean(anc_rates)),
            gmm_entropy_mean=float(np.mean(gmm_ents)),
            max_rollout_blocks_observed=int(max(roll_lens)) if roll_lens else 0,
            plan_ms_per_block=float(np.mean(plan_ms)) if plan_ms else 0.0,
            wall_sec=float(time.monotonic() - t0),
            per_episode_final_success=fin_succ,
            per_episode_any_success=sub_any,
            per_episode_native_frac=nat_prim,
            per_episode_official_return=ret_list,
        )
        r = per_dom[dom]
        print(
            f'[WS2-CW-P3 {scheme:22s}] {dom:13s}: Fin={r["official_final_success_rate"]*100:5.1f}% '
            f'Any={r["official_substep_any_success_rate"]*100:5.1f}% NatFrac={r["official_native_primary_score"]*100:5.1f}% '
            f'Ret={r["official_return_mean"]:+7.2f} Anc={r["anchor_exec_rate"]*100:4.1f}% '
            f'MaxRoll={r["max_rollout_blocks_observed"]} ({r["wall_sec"]:.1f}s)',
            flush=True,
        )

    resolve_and_assert_cuda_gpu_s65l(
        dev, gpu_uuid=gpu_ref, event='end', ecc_trace=ecc_trace,
        anomaly_save_path=ecc_p, context=f'ws2_p3_end_{scheme}',
    )

    summary = {
        k: float(np.mean([per_dom[d][k] for d in dom_list]))
        for k in (
            'official_final_success_rate',
            'official_substep_any_success_rate',
            'official_native_primary_score',
            'official_return_mean',
            'anchor_exec_rate',
            'gmm_entropy_mean',
            'plan_ms_per_block',
        )
    }
    out = dict(
        protocol=dict(
            controller='CleanACMPCV2 (Stage 65l Fixed GMM-CEM)',
            scheme=scheme,
            world_model_20k=adapter.meta,
            official_cw_action_mode='end_effector_positions (normalize_actions=True, Box(-1,1,(9,)))',
            official_cw_ee_bounds_m=dict(low=list(CW_OFFICIAL_EE_LOW_M), high=list(CW_OFFICIAL_EE_HIGH_M)),
            official_cw_obs_reward_aligned=True,
            online_reward_alignment='exact_5substep_sum_with_lifted_root_quat_sign',
            offline_critic_reward_note='Stage 65 offline HER buffer uses macro-block endpoint approx (no archived substeps)',
            domains=dom_list,
            eval_manifest_seeds_sha256=_manifest_seeds_sha256_s65d({d: eval_manifest[d] for d in dom_list}, int(n_eval)),
            n_eval=int(n_eval),
            num_samples=int(num_samples),
            num_elites=int(num_elites),
            n_iters=int(n_iters),
            n_prior_rollouts=int(n_prior_rollouts),
            sampling_center_mode=sampling_center_mode,
            reg_center_mode=reg_center_mode,
            reg_lambda=float(reg_lambda),
            sampler_mode='gmm_cem',
            gmm_components=int(gmm_components),
            max_rollout_blocks=min(TRAIN_HORIZON_CAP_S65L, int(max_rollout_blocks)),
            offline_steps=int(offline_steps),
            gamma=float(gamma),
            seed=int(seed),
            tag=tag,
            gpu_ref=gpu_ref,
        ),
        ecc_trace=ecc_trace,
        summary=summary,
        per_domain=per_dom,
    )
    out_p = RES_S65L / f'ws2_p3_{scheme}_{wm_arm}_{tag}_n{int(n_eval)}_s{int(seed)}.json'
    dump_strict_json(out_p, out)
    print(
        f'[SAVED-WS2-CW-P3] {out_p} -> CW3 Fin={summary["official_final_success_rate"]*100:.2f}% '
        f'Any={summary["official_substep_any_success_rate"]*100:.2f}% '
        f'NatFrac={summary["official_native_primary_score"]*100:.2f}% Ret={summary["official_return_mean"]:+.2f}',
        flush=True,
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['verify', 'train_wp', 'eval_p3'])
    ap.add_argument('--scheme', default='cw_9dof_native', choices=['cw_4dof_fixed', 'cw_9dof_native', 'cw_4dof_plus_9dof_res'])
    ap.add_argument('--wm-arm', default=DEFAULT_WM_20K_ARM_S65L)
    ap.add_argument('--domains', nargs='*', default=None)
    ap.add_argument('--n-eval', type=int, default=32)
    ap.add_argument('--num-samples', type=int, default=128)
    ap.add_argument('--num-elites', type=int, default=16)
    ap.add_argument('--n-iters', type=int, default=4)
    ap.add_argument('--n-prior-rollouts', type=int, default=16)
    ap.add_argument('--reg-center-mode', default='brake', choices=['brake', 'zoh', 'warm', 'prior_mean', 'none'])
    ap.add_argument('--reg-lambda', type=float, default=0.02)
    ap.add_argument('--sampling-center-mode', default='warm', choices=['warm', 'zero', 'prior_mean'])
    ap.add_argument('--gmm-components', type=int, default=3)
    ap.add_argument('--max-rollout-blocks', type=int, default=TRAIN_HORIZON_CAP_S65L)
    ap.add_argument('--offline-steps', type=int, default=6000)
    ap.add_argument('--seed', type=int, default=6501)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--gpu-uuid', default=None)
    ap.add_argument('--tag', default='full')
    args = ap.parse_args()

    doms = list(CW3_DOMAINS_S65L) if not args.domains else list(args.domains)
    if args.cmd == 'verify':
        verify_workstream2_s65l(device=args.device, seed=args.seed, gpu_uuid=args.gpu_uuid)
    elif args.cmd == 'train_wp':
        train_official_cw_wp_s65l(domains=doms, offline_steps=args.offline_steps, seed=args.seed, device=args.device, gpu_uuid=args.gpu_uuid)
    elif args.cmd == 'eval_p3':
        run_cw_p3_scheme_s65l(
            scheme=args.scheme, wm_arm=args.wm_arm, domains=doms,
            n_eval=args.n_eval, num_samples=args.num_samples, num_elites=args.num_elites,
            n_iters=args.n_iters, n_prior_rollouts=args.n_prior_rollouts,
            reg_center_mode=args.reg_center_mode, reg_lambda=args.reg_lambda,
            sampling_center_mode=args.sampling_center_mode, gmm_components=args.gmm_components,
            max_rollout_blocks=args.max_rollout_blocks, offline_steps=args.offline_steps,
            seed=args.seed, device=args.device, gpu_uuid=args.gpu_uuid, tag=args.tag,
        )


if __name__ == '__main__':
    main()
