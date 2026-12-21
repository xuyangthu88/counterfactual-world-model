"""Stage 65d Redesigned Two-Stage `simple` `Block-CF-CAPPO` with Explicit Directed Graph Attention,
Structured Intent -> Continuous Block Interface, Semantically Valid Physical Reference Action `a^0`,
and Genuine Reference-Anchored Counterfactual Advantage & Local Credit Assignment.

Strictly preserves the original Stage 65 `Block-CF-CAPPO` training/evaluation framework and the clean
2-term decoupled policy optimization principle of historical two-stage `simple` (`simple_pure_util`,
Stage 47; whereas Stage 46/47 used on-policy DR-PPO for its online term, Stage 65d preserves the exact
2-term decoupled structure paired with Stage 65 off-policy continuous-block HER Twin-Q grounding):
  - ZERO restored `harm`, `LCB`, `topo`/frontier shaping, PPO `clip_anchor` in CF replay, or WM pathwise backprop.
  - Clean 2-term policy optimization (matched exact actor & critic update counts across all arms):
      Term 1: Decoupled Factorized Boltzmann Counterfactual M-Step over shared-context siblings + explicit
              semantic hold `(o_hold, A^0)` with reference-anchored counterfactual advantage
              `Delta_Q^cf_k = Q^cf(A^k; xi_t) - Q^cf(A^0; xi_t)` (RMS-scaled without re-centering so `Delta_0 == 0`)
              and component-level local counterfactual credit `alpha_c^loc = Q^cf(A*) - Q^cf(A*_{-c}, A^0_c)`.
              (Note: `use_a0_credit=False` ablates reference-anchored advantage + local credit/pruning while
              retaining the hold candidate and reference action mean anchor in the action parameterization.)
      Term 2: Real-Experience Actor-Critic Grounding (HER Twin-Q with unified decision-time abducted graph `G_{t+1}`
              identically defined across Real TD, Simulated Dyna TD, and MPPI terminal value; exact analytical
              marginalization over valid discrete intents with critic parameters strictly frozen).
  - Explicit Directed Graph Conditioning (`FastSparseWhatIfV92WithGraph` + `DirectedGraphRelationalEncoderS65D`):
      Extends sparse CUDA-Graph rollout cleanly in `stage65d` (WITHOUT touching `stage65` or `ab_v92_no_inv`!)
      to return full `(7, 7)` dynamic directed edge matrices `(e_prob, e_prob_max)` and feeds asymmetric
      `(A_prior_{i->j}, A_prior_{j->i}, A_dyn_{i->j}, A_dyn_{j->i}, (A_dyn^2)_{i->j}, (A_dyn^2)_{j->i}, M_kin)`
      directly into a 2-layer Directed Graph Relational Self-Attention core (permutation-equivariant message
      passing core with fixed per-domain entity slot readouts; exact unclipped `A_dyn^2`).
  - Semantically Valid Physical Reference Action `A^0(x_t)` across ALL 8 official action spaces:
      * FetchPush/Slide & OGBench-Single/Double: relative delta zero (`0`).
      * PushT: normalized current agent coordinate `clip((100/256) * x[1, :2], -1, 1)`.
      * CausalWorld (`end_effector_positions`): normalized current 3-finger EE world coordinates with +/-2e-4
        substep z-dither bypassing TriFingerRobot's `np.isclose` stale-joint replay quirk.
  - Official benchmark budgets & native scoring (`OfficialEnvS65D`): exact upstream episode limits
    (`OGBench-Double=500`, `PushT=300`, `OGB-Single=200`, `Fetch=50`, `CW=250/250/500`), official native
    per-domain primary metrics (`PushT` per-substep max reward, `CW` final fractional success & `>0.9`,
    `Fetch`/`OGBench` official success) plus uniform `official_final_success_rate` & `official_return_mean`.
"""
import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Normal

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import DOMAIN_TO_ID, OFFICIAL_DOMAINS_S54
from whatif.stage55.official_rewards_s55 import _pusht_official_iou_reward_torch
from whatif.stage57.official_envs_s57 import (
    ACT_DIM_NODE_S57,
    N_SLOTS_S57,
    PROPRIO_DIM_S57,
    ROLE_DIM_S57,
    STATE_DIM_S57,
    block_raw_to_pure_graph_node_action,
    build_structural_graph_mask,
    pad_act_block_s57,
)
from whatif.stage57.whatif_v8_s57 import (
    extract_attr_s57,
    ortho_rot6,
    rot6_to_mat,
    symlog,
)
from whatif.stage59.official_envs_s59 import (
    BLOCK_STEPS_S59,
    OFFICIAL_SPEC_S59,
    official_obs_to_pure_graph_torch_s59,
)
from whatif.stage60.causal_mppi_diff_s60 import sample_beta_colored_noise
from whatif.stage60.causal_tdmpc_s60 import (
    _domain_obj_ee_slots,
    build_goal_state_features_torch,
    extract_achieved_goal_blocks_torch,
)
from whatif.stage60.fast_whatif_engine_s60 import (
    _extract_edge_topology,
    _local_part_surface_clearance_sparse,
    _local_to_world_edges,
    _world_to_local_edges,
)
from whatif.stage61.whatif_v85_s61 import (
    _apply_equivariant_rot_step,
    _body_vec_to_world,
    _equiv_softclip,
    _iso_xy_scale,
    _rotmat_to_se2_6d,
    _se2_edge_basis,
    _se2_invariant_node_state,
    _se2_to_world,
    _world_to_se2,
    _world_vec_to_body,
)
from whatif.stage62.official_rewards_s62 import (
    dump_strict_json,
    official_block_reward_and_done_s62_torch,
)
from whatif.stage63.collect_official_s63 import OfficialEnvS63
from whatif.stage65.baselines_s65 import PaperAlignedCFJEPAS65, decode_jepa_rollout_s65
from whatif.stage65.collect_official_s65 import DATA_S65
from whatif.stage65.train_and_eval_s65 import load_model_s65
from whatif.stage65.whatif_v92_s65 import PureNeuralSCMWhatIfV92
from whatif.stage65d.aligned_baselines_s65d import (
    ALIGNED_BASELINE_VARIANTS_S65D,
    RES_S65D,
    load_aligned_baseline_s65d,
)

ONLINE_TRAIN_SEED_BASE_S65D = 9400000
HOLD_INTENT_IDX_S65D = N_SLOTS_S57  # Index 7 == explicit physical hold o_hold!
N_INTENTS_S65D = N_SLOTS_S57 + 1    # 8 discrete intent slots: 0..6 entity slots + 7 o_hold

# Exact official native episode horizons verified directly against installed upstream packages (fixes P0-09):
#   - FetchPush/Slide-v4: 50 native steps (10 blocks)
#   - OGBench 1.2.2 cube-single-v0 / cube-double-v0: 200 / 500 native steps (40 / 100 blocks)
#   - Diffusion Policy pusht_lowdim.yaml / pusht_image.yaml: 300 native steps (60 blocks)
#   - CausalWorld(skip_frame=10) pushing/picking/stacking2: 250 / 250 / 500 native steps (50 / 50 / 100 blocks)
OFFICIAL_NATIVE_MAX_STEPS_S65D = {
    'fetch_push': 50,
    'fetch_slide': 50,
    'ogbench_single': 200,
    'ogbench_double': 500,
    'pusht': 300,
    'cw_pushing': 250,
    'cw_picking': 250,
    'cw_stacking2': 500,
}

OFFICIAL_NATIVE_METRIC_SPEC_S65D = {
    'fetch_push':     dict(native_max_steps=50,  primary_metric='official_final_is_success (binary, step 50)',     trunc_rule='TimeLimit=50'),
    'fetch_slide':    dict(native_max_steps=50,  primary_metric='official_final_is_success (binary, step 50)',     trunc_rule='TimeLimit=50'),
    'ogbench_single': dict(native_max_steps=200, primary_metric='official_episode_success (binary, term@goal)',    trunc_rule='TimeLimit=200 (ogbench 1.2.2)'),
    'ogbench_double': dict(native_max_steps=500, primary_metric='official_episode_success (binary, term@goal)',    trunc_rule='TimeLimit=500 (ogbench 1.2.2)'),
    'pusht':          dict(native_max_steps=300, primary_metric='official_max_substep_reward (pusht_keypoints_runner mean_score) + binary coverage>0.95', trunc_rule='300 native steps (pusht_lowdim.yaml)'),
    'cw_pushing':     dict(native_max_steps=250, primary_metric='official_final_fractional_success + binary >0.9', trunc_rule='fixed 250 steps = 50 blocks (CausalWorld native done triggers at _episode_length > 250)'),
    'cw_picking':     dict(native_max_steps=250, primary_metric='official_final_fractional_success + binary >0.9', trunc_rule='fixed 250 steps = 50 blocks (CausalWorld native done triggers at _episode_length > 250)'),
    'cw_stacking2':   dict(native_max_steps=500, primary_metric='official_final_fractional_success + binary >0.9', trunc_rule='fixed 500 steps = 100 blocks (CausalWorld native done triggers at _episode_length > 500)'),
}


class OfficialEnvS65D(OfficialEnvS63):
    """Stage 65d Official Env Wrapper enforcing exact upstream episode horizons (OGB-Double=500, PushT=300)
    and computing exact per-native-substep PushT max reward (`pusht_keypoints_runner.py:244-269`) without
    modifying frozen Stage 59/63/65 files."""

    def __init__(self, domain: str, frameskip: int = BLOCK_STEPS_S59):
        super().__init__(domain, frameskip=frameskip)
        self.native_max_steps = int(OFFICIAL_NATIVE_MAX_STEPS_S65D[domain])
        self.max_steps = max(1, self.native_max_steps // int(self.frameskip))

    def step(self, norm_action_block):
        obs_d, rew, term, trunc, info = super().step(norm_action_block)
        # Override artificial 50-block worker truncation on PushT so exact upstream 300-step (60-block) budget runs!
        if self.domain == 'pusht':
            trunc = bool(self.step_count >= self.max_steps)
            info['TimeLimit_truncated'] = bool(trunc and not term)
            # Compute exact per-native-substep PushT reward across all executed substeps in this block!
            sub_xs = info.get('substep_xs', None)
            if sub_xs is not None and len(sub_xs) > 0:
                xs_t = torch.as_tensor(sub_xs, dtype=torch.float32)
                gb_t = torch.as_tensor(obs_d['goal_blocks'], dtype=torch.float32)[None].expand(xs_t.size(0), -1, -1)
                sub_r = _pusht_official_iou_reward_torch(xs_t, gb_t)
                info['official_substep_max_reward'] = float(sub_r.max().item())
            else:
                info['official_substep_max_reward'] = float(info.get('official_frac_success', 0.0))
        else:
            info['official_substep_max_reward'] = float(info.get('official_frac_success', float(info.get('official_success', 0.0))))
        obs_d['max_steps'] = int(self.max_steps)
        return obs_d, rew, term, trunc, info


# =============================================================================
# 1. Semantically Valid Physical Reference Action A^0(x_t) & Local Credit Masks
# =============================================================================

def semantic_hold_action_block_torch(
    domain: str,
    x: torch.Tensor,
    block_steps: int = BLOCK_STEPS_S59,
) -> torch.Tensor:
    """Compute semantically valid physical hold-still action block `A^0(x_t) in [-1, 1]^{..., 5, d_a}`.

    Verified against live official simulators across all 8 domains:
      - `fetch_push`, `fetch_slide` (d_a=4): all 4 dims are relative deltas -> exact zeros.
      - `ogbench_single`, `ogbench_double` (d_a=5): verified in `ManipSpaceEnv.set_control` that all
        5 dims `[dx, dy, dz, dyaw, dgripper]` are relative deltas -> exact zeros.
      - `pusht` (d_a=2): absolute target in `[0, 512]^2` mapped via `(a + 1) * 256`; agent slot 1 has
        `x[..., 1, :2] = (agent_xy - 256) / 100`, so `a^0 = clip((100 / 256) * x[..., 1, :2], -1, 1)`.
      - `cw_pushing`, `cw_picking`, `cw_stacking2` (d_a=9, `end_effector_positions`): absolute 3-finger
        EE targets with `low=[-0.5,-0.5,0.0], high=[0.5,0.5,0.5]` and world `p_m = x[..., ee_slots, :3] * 0.065`.
        Adds alternating +/-2e-4 z-dither across substeps to bypass TriFingerRobot's `np.isclose` stale-joint
        replay quirk (16.5x lower EE drift than numerical zero).
    """
    adim = int(OFFICIAL_SPEC_S59[domain]['act_dim'])
    lead = x.shape[:-2]
    dev, dt = x.device, x.dtype

    if domain in ('fetch_push', 'fetch_slide', 'ogbench_single', 'ogbench_double'):
        return torch.zeros((*lead, block_steps, adim), device=dev, dtype=dt)

    if domain == 'pusht':
        a1 = ((100.0 / 256.0) * x[..., 1, 0:2]).clamp(-1.0, 1.0)  # (..., 2)
        return a1.unsqueeze(-2).expand(*lead, block_steps, 2).clone()

    if domain in ('cw_pushing', 'cw_picking', 'cw_stacking2'):
        ee_slots = [2, 3, 4] if domain == 'cw_stacking2' else [1, 2, 3]
        p_m = x[..., ee_slots, 0:3] * 0.065  # (..., 3, 3)
        ax = (p_m[..., 0] / 0.5).clamp(-1.0, 1.0)
        ay = (p_m[..., 1] / 0.5).clamp(-1.0, 1.0)
        az_base = (p_m[..., 2] - 0.25) / 0.25  # (..., 3)
        dither = torch.tensor(
            [2e-4 if (s % 2 == 0) else -2e-4 for s in range(block_steps)],
            device=dev, dtype=dt,
        )  # (S,)
        # Broadcast to (*lead, S, 3, 3) -> (*lead, S, 9)
        ax_s = ax.unsqueeze(-2).expand(*lead, block_steps, 3)
        ay_s = ay.unsqueeze(-2).expand(*lead, block_steps, 3)
        az_s = (az_base.unsqueeze(-2) + dither.view(*([1] * len(lead)), block_steps, 1)).clamp(-1.0, 1.0)
        a_blk = torch.stack([ax_s, ay_s, az_s], dim=-1).reshape(*lead, block_steps, 9)
        return a_blk

    raise ValueError(f'Unknown domain={domain}')


def semantic_hold_action_block_from_official_obs_np(
    domain: str,
    official_obs: np.ndarray,
    block_steps: int = BLOCK_STEPS_S59,
) -> np.ndarray:
    """Reference numpy implementation directly from raw `official_obs` for unit-testing `semantic_hold_action_block_torch`."""
    adim = int(OFFICIAL_SPEC_S59[domain]['act_dim'])
    o = np.asarray(official_obs, dtype=np.float32)
    if domain in ('fetch_push', 'fetch_slide', 'ogbench_single', 'ogbench_double'):
        return np.zeros((block_steps, adim), dtype=np.float32)
    if domain == 'pusht':
        a1 = np.clip(o[0:2] / 256.0 - 1.0, -1.0, 1.0).astype(np.float32)
        return np.repeat(a1[None, :], block_steps, axis=0)
    if domain in ('cw_pushing', 'cw_picking', 'cw_stacking2'):
        ef = o[19:28].reshape(3, 3)
        out = np.zeros((block_steps, 9), dtype=np.float32)
        for s in range(block_steps):
            dz = 2e-4 if (s % 2 == 0) else -2e-4
            a_f = np.stack([
                np.clip(ef[:, 0] / 0.5, -1.0, 1.0),
                np.clip(ef[:, 1] / 0.5, -1.0, 1.0),
                np.clip((ef[:, 2] - 0.25) / 0.25 + dz, -1.0, 1.0),
            ], axis=-1).reshape(9)
            out[s] = a_f
        return out
    raise ValueError(f'Unknown domain={domain}')


def build_local_credit_masks(domain: str, device, block_steps: int = BLOCK_STEPS_S59) -> torch.Tensor:
    """Disjoint coordinate partition masks `M: (C, block_steps * adim)` covering 100% of the action block.

    - CausalWorld (`adim=9 = 3 fingers x 3D`): C=6 disjoint components = 3 fingers x 2 temporal phases (`0..1`, `2..4`).
    - Fetch (`adim=4`) / OGBench (`adim=5`): C=6 disjoint components = 5 substep EE motion chunks + 1 gripper channel.
    - PushT (`adim=2`): C=5 disjoint components = 5 temporal substeps.
    """
    adim = int(OFFICIAL_SPEC_S59[domain]['act_dim'])
    masks = []
    if domain in ('cw_pushing', 'cw_picking', 'cw_stacking2'):
        for fi in range(3):
            for s_lo, s_hi in ((0, 2), (2, block_steps)):
                m = torch.zeros((block_steps, adim), device=device, dtype=torch.float32)
                m[s_lo:s_hi, 3 * fi:3 * fi + 3] = 1.0
                masks.append(m.reshape(-1))
    elif domain in ('fetch_push', 'fetch_slide', 'ogbench_single', 'ogbench_double'):
        for si in range(block_steps):
            m = torch.zeros((block_steps, adim), device=device, dtype=torch.float32)
            m[si, :adim - 1] = 1.0
            masks.append(m.reshape(-1))
        mg = torch.zeros((block_steps, adim), device=device, dtype=torch.float32)
        mg[:, adim - 1] = 1.0
        masks.append(mg.reshape(-1))
    elif domain == 'pusht':
        for si in range(block_steps):
            m = torch.zeros((block_steps, adim), device=device, dtype=torch.float32)
            m[si, :] = 1.0
            masks.append(m.reshape(-1))
    else:
        raise ValueError(f'Unknown domain={domain}')

    out = torch.stack(masks, dim=0)  # (C, S*adim)
    assert bool((out.sum(dim=0) == 1.0).all().item()), f'Non-disjoint local credit masks for {domain}'
    return out


# =============================================================================
# 2. Fast Sparse CUDA-Graph Rollout Returning FULL Dynamic Directed Graph (7, 7)
# =============================================================================

def _build_edge_scatter_mat(n_nodes: int, tgt_idx: torch.Tensor, src_idx: torch.Tensor, device, dtype):
    """Static one-hot incidence tensor `(N, N, E)` for deterministic CUDA-Graph-safe edge->matrix scatter."""
    e_cnt = int(tgt_idx.numel())
    mat = torch.zeros((n_nodes, n_nodes, e_cnt), device=device, dtype=dtype)
    if e_cnt > 0:
        ar = torch.arange(e_cnt, device=device)
        mat[tgt_idx, src_idx, ar] = 1.0
    return mat


def _rollout_sparse_v92_with_graph_impl(
    m: PureNeuralSCMWhatIfV92,
    x_cur, pro_n, h_k, h_c, v_carry, a_prev_s, a_flat,
    attr_bk, valid_bk, de_bn, ee_id_bn, sc_ctrl_bn, sc_dyn_bn, sc_node_bn, cm_bk,
    is_obj_1, is_ee_1, is_pro_1, movable_1, is_actuated_1, has_pro_slot, react_scale_1, has_pro_kin_ee_1,
    z_kin, z_con,
    tgt_k, src_k, s_agg_k_dt, e_mat_k_dt, ri_k, rj_k, ee_id_i_k, ee_id_j_k, is_pro_j_k, de_k, zi_k, zj_k, sc_tgt_k,
    tgt_c, src_c, s_agg_c_dt, e_mat_c_dt,
    box_lo_i, box_hi_i, pm_i, box_lo_j, box_hi_j, pm_j, rad_j, rad_i,
    ri_c, rj_c, de_c, zi_c, zj_c, sc_tgt_c, pg_c,
    pro_mean_1, pro_std_1, pro_zero_n,
    gate_soft: float, h_len: int, has_kin: bool, has_con: bool,
):
    """Numerically verified sparse mirror of `PureNeuralSCMWhatIfV92.rollout_from_cache` returning `(pose, proprio, e_prob, e_prob_max)`."""
    bk, n, _ = x_cur.shape
    dt_sub = 1.0 / float(m.n_substeps)
    dt_h_kin = 0.35
    dt_h_con = 0.22
    sclip = 16.0
    ep_count = float(m.n_substeps * m.n_hops) if m.use_graph else 1.0

    prev_ep = pg_c.squeeze(-1).clone()
    has_prev_flag = x_cur.new_zeros((1, 1, 1))

    poses, pros, eprobs, eprob_maxs = [], [], [], []
    for hi in range(h_len):
        x_init_hi = x_cur
        a_blk = a_flat[:, hi]
        ep_blk_acc = x_cur.new_zeros((bk, n, n))
        ep_blk_max = x_cur.new_zeros((bk, n, n))

        for sub in range(m.n_substeps):
            a_s = a_blk[:, sub]
            da_s = a_s - a_prev_s
            p_before = x_cur[..., 0:3]
            pro_before = pro_n
            R_before = rot6_to_mat(ortho_rot6(x_cur[..., 3:9]))
            g_loc_self = R_before[..., 2, :]

            x_ee_in = torch.cat([x_cur[..., 0:2] * (1.0 - is_obj_1), x_cur[..., 2:]], dim=-1)
            ee_in = torch.cat([
                x_ee_in.clamp(-10.0, 10.0), symlog(x_ee_in),
                v_carry.clamp(-10.0, 10.0), symlog(v_carry), g_loc_self,
                a_s, a_prev_s, da_s, attr_bk, h_k, z_kin, de_bn, ee_id_bn,
            ], dim=-1)
            h_ee_s = m.ee_self_hid(ee_in)
            d_ee_s = (sclip * sc_ctrl_bn) * torch.tanh(m.ee_self_delta(h_ee_s) / sclip) * is_ee_1
            ret_ee_v = torch.sigmoid(m.ee_vel_damp(h_ee_s))
            h_k = (h_k + dt_h_kin * h_ee_s * is_ee_1) * valid_bk.unsqueeze(-1)

            inv_obj = _se2_invariant_node_state(x_cur, v_carry, is_obj_1)
            h_obj_s = m.obj_self_hid(torch.cat([inv_obj, attr_bk, h_c, z_con, de_bn], dim=-1))
            d_loc_obj = m.obj_self_delta_loc(h_obj_s)
            dp_obj_w = _body_vec_to_world(R_before, d_loc_obj[..., 0:3])
            dth_obj_w = _body_vec_to_world(R_before, d_loc_obj[..., 3:6])
            dv_obj_w = _body_vec_to_world(R_before, d_loc_obj[..., 6:9])
            dw_obj_w = _body_vec_to_world(R_before, d_loc_obj[..., 9:12])
            daux_obj = d_loc_obj[..., 12:15]

            dp_obj_s = _iso_xy_scale(sc_dyn_bn[..., 0:3]) * _equiv_softclip(dp_obj_w, sclip)
            dv_obj_s = _iso_xy_scale(sc_dyn_bn[..., 9:12]) * _equiv_softclip(dv_obj_w, sclip)
            dw_obj_s = _iso_xy_scale(sc_dyn_bn[..., 12:15]) * _equiv_softclip(dw_obj_w, sclip)
            daux_obj_s = (sclip * sc_dyn_bn[..., 15:18]) * torch.tanh(daux_obj / sclip)
            ret_obj_v = torch.sigmoid(m.obj_vel_damp(h_obj_s))
            h_c = (h_c + dt_h_con * h_obj_s * is_obj_1) * valid_bk.unsqueeze(-1)

            p_prop = p_before + dt_sub * (is_ee_1 * d_ee_s[..., 0:3] + is_obj_1 * dp_obj_s)
            r6_ee = x_cur[..., 3:9] + dt_sub * d_ee_s[..., 3:9]
            r6_obj = _apply_equivariant_rot_step(R_before, dt_sub * dth_obj_w * is_obj_1)
            r6_prop = is_obj_1 * r6_obj + is_ee_1 * r6_ee + (1.0 - movable_1) * x_cur[..., 3:9]
            v_lin_obj_ret = _body_vec_to_world(R_before, ret_obj_v[..., 0:3] * _world_vec_to_body(R_before, x_cur[..., 9:12]))
            v_ang_obj_ret = _body_vec_to_world(R_before, ret_obj_v[..., 3:6] * _world_vec_to_body(R_before, x_cur[..., 12:15]))
            v_lin_ret = is_obj_1 * v_lin_obj_ret + is_ee_1 * (ret_ee_v[..., 0:3] * x_cur[..., 9:12]) + (1.0 - movable_1) * x_cur[..., 9:12]
            v_ang_ret = is_obj_1 * v_ang_obj_ret + is_ee_1 * (ret_ee_v[..., 3:6] * x_cur[..., 12:15]) + (1.0 - movable_1) * x_cur[..., 12:15]
            v_lin = v_lin_ret + dt_sub * (is_ee_1 * d_ee_s[..., 9:12] + is_obj_1 * dv_obj_s)
            v_ang = v_ang_ret + dt_sub * (is_ee_1 * d_ee_s[..., 12:15] + is_obj_1 * dw_obj_s)
            aux_prop = x_cur[..., 15:18] + dt_sub * (is_ee_1 * d_ee_s[..., 15:18] + is_obj_1 * daux_obj_s)
            x_cur = torch.cat([p_prop, r6_prop, v_lin, v_ang, aux_prop], dim=-1) * movable_1 + x_cur * (1.0 - movable_1)

            pro_in = torch.cat([pro_n.clamp(-10.0, 10.0), a_s[:, 6], a_prev_s[:, 6], da_s[:, 6], h_k[:, 6], z_kin[:, 6], de_bn[:, 6]], dim=-1)
            hp_self = m.proprio_self_hid(pro_in)
            ret_pro = torch.sigmoid(m.proprio_ret(hp_self))
            pro_next = ret_pro * pro_n + m.proprio_self_delta(hp_self) * dt_sub
            pro_n = (pro_next * has_pro_slot + pro_n * (1.0 - has_pro_slot)).clamp(-12.0, 12.0)
            h_k = (h_k + dt_h_kin * is_pro_1 * hp_self.unsqueeze(-2)) * valid_bk.unsqueeze(-1)

            if m.use_graph:
                if has_kin:
                    pos_k = x_cur[..., 0:3]
                    v_live_k = (pos_k - p_before) / dt_sub
                    rel_pk = pos_k[:, src_k] - pos_k[:, tgt_k]
                    rel_vk = v_live_k[:, src_k] - v_live_k[:, tgt_k]
                    rel_vck = v_carry[:, src_k] - v_carry[:, tgt_k]
                    x_lin_k = x_cur.clamp(-10.0, 10.0)
                    x_sym_k = symlog(x_cur)
                    pro_src_k = pro_n.clamp(-10.0, 10.0)[:, None, :].expand(bk, int(src_k.numel()), PROPRIO_DIM_S57) * is_pro_j_k
                    kin_in = torch.cat([
                        rel_pk, rel_vk, rel_vck,
                        x_lin_k[:, src_k], x_lin_k[:, tgt_k],
                        x_sym_k[:, src_k], x_sym_k[:, tgt_k],
                        a_s[:, src_k], a_s[:, tgt_k], pro_src_k,
                        h_k[:, tgt_k], h_k[:, src_k],
                        zi_k, zj_k, ri_k, rj_k, ee_id_i_k, ee_id_j_k, de_k,
                    ], dim=-1)
                    k_feat = m.kin_edge_enc(kin_in)
                    ep_k = torch.sigmoid(8.0 * torch.tanh(m.kin_edge_gate(k_feat).squeeze(-1) / 8.0))
                    d_kin_raw = m.kin_impulse_head(torch.cat([k_feat, rel_pk, rel_vk, a_s[:, tgt_k]], dim=-1))
                    d_kin_e = (sclip * sc_tgt_k) * torch.tanh(d_kin_raw / sclip) * ep_k.unsqueeze(-1)
                    d_kin = torch.einsum('ne,bek->bnk', s_agg_k_dt, d_kin_e) * dt_sub * is_actuated_1
                    x_cur = (x_cur + d_kin) * movable_1 + x_cur * (1.0 - movable_1)
                    k_agg = torch.einsum('ne,bek->bnk', s_agg_k_dt, k_feat * ep_k.unsqueeze(-1))
                    ep_k_mat = torch.einsum('ije,be->bij', e_mat_k_dt, ep_k)
                else:
                    d_kin = torch.zeros_like(x_cur)
                    k_agg = torch.zeros_like(h_k)
                    ep_k_mat = x_cur.new_zeros((bk, n, n))

                pro_n = (pro_n + m.pro_msg_head(torch.cat([k_agg[:, 6], pro_n.clamp(-10.0, 10.0)], dim=-1)) * dt_sub * has_pro_slot).clamp(-12.0, 12.0)
                h_k = m.h_kin_norm(
                    h_k + dt_h_kin * m.kin_node_upd(torch.cat([h_k, k_agg], dim=-1)) * is_actuated_1
                ) * valid_bk.unsqueeze(-1)

                x_for_con = x_cur
                p_before_con = p_before
                v_live_ee = (x_for_con[..., 0:3] - p_before_con) / dt_sub
                d_kin_con = is_ee_1 * (d_kin[..., 0:3] / dt_sub)
                h_c_ee = m._encode_con_nodes(
                    x_for_con, is_ee_1 * v_live_ee + (1.0 - is_ee_1) * v_carry, attr_bk, valid_bk, de_bn,
                )
                pro_det = pro_n.clamp(-10.0, 10.0)[:, None, :].expand(bk, n, PROPRIO_DIM_S57)
                dpro_det = ((pro_n - pro_before) / dt_sub).clamp(-10.0, 10.0)[:, None, :].expand(bk, n, PROPRIO_DIM_S57)
                a_norm_bn = a_s[..., 1:].norm(dim=-1, keepdim=True)
                pro_ee_ctx = m.pro_to_ee_con(torch.cat([pro_det, dpro_det, ee_id_bn, a_norm_bn, de_bn], dim=-1))
                h_c_ee = h_c_ee + has_pro_kin_ee_1 * pro_ee_ctx
                h_c = (is_obj_1 * h_c + (1.0 - is_obj_1) * h_c_ee) * valid_bk.unsqueeze(-1)

                if has_con:
                    rel_p0_e = p_before_con[:, src_c] - p_before_con[:, tgt_c]
                    sc_c_p_iso = _iso_xy_scale(sc_tgt_c[..., 0:3])
                    sc_c_v_iso = _iso_xy_scale(sc_tgt_c[..., 9:12])
                    sc_c_w_iso = _iso_xy_scale(sc_tgt_c[..., 12:15])
                    ep_c_last = prev_ep

                    for _hop in range(m.n_hops):
                        pos = x_for_con[..., 0:3]
                        R_all = rot6_to_mat(ortho_rot6(x_for_con[..., 3:9]))
                        R_tgt_e = R_all[:, tgt_c]
                        R_src_e = R_all[:, src_c]
                        v_live = (pos - p_before_con) / dt_sub

                        rel_p = pos[:, src_c] - pos[:, tgt_c]
                        rel_v = v_live[:, src_c] - v_live[:, tgt_c]
                        er_x, er_y = _se2_edge_basis(rel_p, rel_v)

                        dist_sq = (rel_p * rel_p).sum(dim=-1, keepdim=True)
                        dist_p = (dist_sq + 1e-6).sqrt()
                        u_p = rel_p / (dist_p + 0.05)
                        prox = m._rbf_prox(dist_sq, dist_p)

                        dr_seg = rel_p - rel_p0_e
                        dr_sq = (dr_seg * dr_seg).sum(dim=-1, keepdim=True)
                        tau = (-(rel_p0_e * dr_seg).sum(dim=-1, keepdim=True) / (dr_sq + 1e-5)).clamp(0.0, 1.0)
                        r_cpa = rel_p0_e + tau * dr_seg
                        cpa_sq = (r_cpa * r_cpa).sum(dim=-1, keepdim=True)
                        cpa_d = (cpa_sq + 1e-6).sqrt()
                        prox_cpa = m._rbf_prox(cpa_sq, cpa_d)

                        r_mid = 0.5 * (rel_p0_e + rel_p)
                        mid_sq = (r_mid * r_mid).sum(dim=-1, keepdim=True)
                        mid_d = (mid_sq + 1e-6).sqrt()
                        prox_mid = m._rbf_prox(mid_sq, mid_d)

                        rel_p_loc_i = _world_to_local_edges(R_tgt_e, rel_p)
                        r_cpa_loc_i = _world_to_local_edges(R_tgt_e, r_cpa)
                        r_mid_loc_i = _world_to_local_edges(R_tgt_e, r_mid)
                        rel_p_loc_j = _world_to_local_edges(R_src_e, -rel_p)
                        r_cpa_loc_j = _world_to_local_edges(R_src_e, -r_cpa)
                        r_mid_loc_j = _world_to_local_edges(R_src_e, -r_mid)

                        gap_i, u_i, prox_i = _local_part_surface_clearance_sparse(rel_p_loc_i, box_lo_i, box_hi_i, pm_i, rad_j)
                        gap_j, u_j, prox_j = _local_part_surface_clearance_sparse(rel_p_loc_j, box_lo_j, box_hi_j, pm_j, rad_i)
                        gap_min = torch.minimum(gap_i, gap_j)

                        gap_ci, u_ci, prox_ci = _local_part_surface_clearance_sparse(r_cpa_loc_i, box_lo_i, box_hi_i, pm_i, rad_j)
                        gap_cj, u_cj, prox_cj = _local_part_surface_clearance_sparse(r_cpa_loc_j, box_lo_j, box_hi_j, pm_j, rad_i)
                        gap_cpa_min = torch.minimum(gap_ci, gap_cj)

                        gap_mi, u_mi, prox_mi = _local_part_surface_clearance_sparse(r_mid_loc_i, box_lo_i, box_hi_i, pm_i, rad_j)
                        gap_mj, u_mj, prox_mj = _local_part_surface_clearance_sparse(r_mid_loc_j, box_lo_j, box_hi_j, pm_j, rad_i)
                        gap_mid_min = torch.minimum(gap_mi, gap_mj)

                        rel_p_q = _world_to_se2(rel_p, er_x, er_y)
                        u_p_q = _world_to_se2(u_p, er_x, er_y)
                        r_cpa_q = _world_to_se2(r_cpa, er_x, er_y)
                        r_mid_q = _world_to_se2(r_mid, er_x, er_y)

                        u_i_q = _world_to_se2(_local_to_world_edges(R_tgt_e, u_i), er_x, er_y)
                        u_ci_q = _world_to_se2(_local_to_world_edges(R_tgt_e, u_ci), er_x, er_y)
                        u_mi_q = _world_to_se2(_local_to_world_edges(R_tgt_e, u_mi), er_x, er_y)
                        u_j_q = _world_to_se2(_local_to_world_edges(R_src_e, u_j), er_x, er_y)
                        u_cj_q = _world_to_se2(_local_to_world_edges(R_src_e, u_cj), er_x, er_y)
                        u_mj_q = _world_to_se2(_local_to_world_edges(R_src_e, u_mj), er_x, er_y)

                        r_i_in_q = _rotmat_to_se2_6d(R_tgt_e, er_x, er_y)
                        r_j_in_q = _rotmat_to_se2_6d(R_src_e, er_x, er_y)
                        R_rel = torch.matmul(R_tgt_e.transpose(-1, -2), R_src_e)
                        r_rel_6 = torch.cat([R_rel[..., :, 0], R_rel[..., :, 1]], dim=-1)
                        g_loc_i = R_tgt_e[..., 2, :]
                        g_loc_j = R_src_e[..., 2, :]

                        rel_v_q = _world_to_se2(rel_v, er_x, er_y)
                        v_src_q = _world_to_se2(v_live[:, src_c], er_x, er_y)
                        v_tgt_q = _world_to_se2(v_live[:, tgt_c], er_x, er_y)
                        d_kin_p_q = _world_to_se2(d_kin_con[:, src_c], er_x, er_y)
                        rel_v_loc_i = _world_to_local_edges(R_tgt_e, rel_v)
                        dist_v = (rel_v * rel_v).sum(dim=-1, keepdim=True).add(1e-6).sqrt()
                        closing = (rel_p * rel_v).sum(dim=-1, keepdim=True) / (dist_p + 0.05)

                        w_src_q = _world_to_se2(x_for_con[:, src_c, 12:15], er_x, er_y)
                        w_tgt_q = _world_to_se2(x_for_con[:, tgt_c, 12:15], er_x, er_y)
                        vlin_src_q = symlog(_world_to_se2(x_for_con[:, src_c, 9:12], er_x, er_y))
                        vlin_tgt_q = symlog(_world_to_se2(x_for_con[:, tgt_c, 9:12], er_x, er_y))
                        rel_vlin_q = symlog(_world_to_se2(x_for_con[:, src_c, 9:12] - x_for_con[:, tgt_c, 9:12], er_x, er_y))
                        rel_vc = v_carry[:, src_c] - v_carry[:, tgt_c]
                        rel_vc_q = _world_to_se2(rel_vc, er_x, er_y)
                        vc_src_q = _world_to_se2(v_carry[:, src_c], er_x, er_y)

                        z_i = symlog(pos[:, tgt_c, 2:3])
                        z_j = symlog(pos[:, src_c, 2:3])
                        aux_src = symlog(x_for_con[:, src_c, 15:18])
                        aux_tgt = symlog(x_for_con[:, tgt_c, 15:18])
                        a_src_norm = a_s[:, src_c, 1:].norm(dim=-1, keepdim=True)

                        e_in = torch.cat([
                            rel_p_q, u_p_q, rel_p_loc_i, r_cpa_q, r_cpa_loc_i, r_mid_q, r_mid_loc_i,
                            prox, prox_cpa, prox_mid,
                            gap_i, u_i_q, prox_i, gap_j, u_j_q, prox_j, gap_min,
                            gap_ci, u_ci_q, prox_ci, gap_cj, u_cj_q, prox_cj, gap_cpa_min,
                            gap_mi, u_mi_q, prox_mi, gap_mj, u_mj_q, prox_mj, gap_mid_min,
                            r_i_in_q, r_j_in_q, r_rel_6, g_loc_i, g_loc_j,
                            rel_v_q, rel_v_loc_i, v_src_q, v_tgt_q, d_kin_p_q, dist_v, closing,
                            vlin_src_q, vlin_tgt_q, rel_vlin_q,
                            w_src_q, w_tgt_q, rel_vc_q, vc_src_q,
                            z_i, z_j, aux_src, aux_tgt, a_src_norm,
                            h_c[:, tgt_c], h_c[:, src_c], zi_c, zj_c, ri_c, rj_c, pg_c, de_c,
                        ], dim=-1)

                        e_feat = m.edge_enc(e_in)
                        raw_c = 12.0 * torch.tanh(m.edge_gate(e_feat).squeeze(-1) / 12.0)
                        g_sig = torch.sigmoid(raw_c)
                        g_hard = (F.relu(g_sig - 0.015) / (1.0 - 0.015)).clamp(0.0, 1.0)
                        g_raw = float(gate_soft) * g_sig + (1.0 - float(gate_soft)) * g_hard
                        ep_c = g_raw * (g_raw > 1e-5).to(g_raw.dtype)
                        ep_c_last = ep_c

                        ep_full_mat = ep_k_mat + torch.einsum('ije,be->bij', e_mat_c_dt, ep_c)
                        ep_blk_acc = ep_blk_acc + ep_full_mat
                        ep_blk_max = torch.maximum(ep_blk_max, ep_full_mat)

                        m_tot = m.base_msg(e_feat)
                        if m.use_switch_msg:
                            d_ep = (ep_c - prev_ep) * has_prev_flag.squeeze(-1)
                            sw_mag = d_ep.abs().unsqueeze(-1)
                            m_tot = m_tot + m.switch_msg_scale * sw_mag * m.switch_msg(
                                torch.cat([e_feat, ep_c.unsqueeze(-1), d_ep.unsqueeze(-1)], dim=-1)
                            )

                        imp_in = torch.cat([
                            m_tot, rel_p_q, u_p_q, rel_p_loc_i, r_cpa_q, r_cpa_loc_i, r_mid_q, r_mid_loc_i,
                            rel_v_q, rel_v_loc_i, v_src_q, d_kin_p_q, vlin_src_q, vlin_tgt_q, rel_vlin_q,
                            rel_vc_q, vc_src_q, closing,
                            u_i_q, u_j_q, u_ci_q, u_cj_q, u_mi_q, u_mj_q,
                            gap_i, gap_j, gap_ci, gap_cj, gap_mi, gap_mj,
                        ], dim=-1)
                        dq = m.edge_imp_q_head(imp_in)
                        dloc = m.edge_imp_loc_head(imp_in)

                        dp_w = _se2_to_world(dq[..., 0:3], er_x, er_y) + _local_to_world_edges(R_tgt_e, dloc[..., 0:3])
                        dth_w = _se2_to_world(dq[..., 3:6], er_x, er_y) + _local_to_world_edges(R_tgt_e, dloc[..., 3:6])
                        dv_w = _se2_to_world(dq[..., 6:9], er_x, er_y) + _local_to_world_edges(R_tgt_e, dloc[..., 6:9])
                        dw_w = _se2_to_world(dq[..., 9:12], er_x, er_y) + _local_to_world_edges(R_tgt_e, dloc[..., 9:12])
                        daux = dq[..., 12:15]

                        ep_c_u = ep_c.unsqueeze(-1)
                        dp_e = sc_c_p_iso * _equiv_softclip(dp_w, sclip) * ep_c_u
                        dth_e = _equiv_softclip(dth_w, 1.2) * ep_c_u
                        dv_e = sc_c_v_iso * _equiv_softclip(dv_w, sclip) * ep_c_u
                        dw_e = sc_c_w_iso * _equiv_softclip(dw_w, sclip) * ep_c_u
                        daux_e = (sclip * sc_tgt_c[..., 15:18]) * torch.tanh(daux / sclip) * ep_c_u

                        dp_sum = torch.einsum('ne,bek->bnk', s_agg_c_dt, dp_e) * dt_sub * react_scale_1
                        dth_sum = torch.einsum('ne,bek->bnk', s_agg_c_dt, dth_e) * dt_sub * react_scale_1
                        dv_sum = torch.einsum('ne,bek->bnk', s_agg_c_dt, dv_e) * dt_sub * react_scale_1
                        dw_sum = torch.einsum('ne,bek->bnk', s_agg_c_dt, dw_e) * dt_sub * react_scale_1
                        daux_sum = torch.einsum('ne,bek->bnk', s_agg_c_dt, daux_e) * dt_sub * react_scale_1

                        R_cur_now = rot6_to_mat(ortho_rot6(x_cur[..., 3:9]))
                        r6_after = _apply_equivariant_rot_step(R_cur_now, dth_sum * is_obj_1)
                        r6_next = is_obj_1 * r6_after + (1.0 - is_obj_1) * x_cur[..., 3:9]
                        x_cur = torch.cat([
                            x_cur[..., 0:3] + dp_sum,
                            r6_next,
                            x_cur[..., 9:12] + dv_sum,
                            x_cur[..., 12:15] + dw_sum,
                            x_cur[..., 15:18] + daux_sum,
                        ], dim=-1) * movable_1 + x_cur * (1.0 - movable_1)
                        x_for_con = x_cur

                        m_agg = torch.einsum('ne,bek->bnk', s_agg_c_dt, m_tot * ep_c_u)
                        inv_after = _se2_invariant_node_state(x_for_con, v_carry, is_obj_1)
                        h_c_next = m.h_con_norm(
                            h_c + dt_h_con * m.con_node_upd(torch.cat([h_c, m_agg, inv_after], dim=-1)) * is_obj_1
                        )
                        h_c = (is_obj_1 * h_c_next + (1.0 - is_obj_1) * h_c) * valid_bk.unsqueeze(-1)

                    prev_ep = ep_c_last
                    has_prev_flag = torch.ones_like(has_prev_flag)
                else:
                    ep_blk_acc = ep_blk_acc + ep_k_mat * float(m.n_hops)
                    ep_blk_max = torch.maximum(ep_blk_max, ep_k_mat)

            v_step = (x_cur[..., 0:3] - p_before) / dt_sub
            v_carry = (0.55 * v_carry + 0.45 * v_step) * movable_1
            a_prev_s = a_s

        r6_fin = ortho_rot6(x_cur[..., 3:9])
        x_raw_fin = torch.cat([x_cur[..., 0:3], r6_fin, x_cur[..., 9:18]], dim=-1) * movable_1 + x_cur * (1.0 - movable_1)
        x_cur = x_raw_fin * cm_bk + x_init_hi * (1.0 - cm_bk)

        pro_denorm = (pro_n * pro_std_1 + pro_mean_1) * has_pro_slot
        pro_n = pro_n * has_pro_slot + (1.0 - has_pro_slot) * pro_zero_n
        poses.append(x_cur)
        pros.append(pro_denorm)
        eprobs.append(ep_blk_acc / ep_count)
        eprob_maxs.append(ep_blk_max)

    return (
        torch.stack(poses, dim=1),
        torch.stack(pros, dim=1),
        torch.stack(eprobs, dim=1),
        torch.stack(eprob_maxs, dim=1),
    )


class FastSparseWhatIfV92WithGraph(nn.Module):
    """Sparse Active-Edge + CUDA-Graph Rollout Engine returning `(pose, proprio, e_prob, e_prob_max)`."""

    def __init__(self, base_model: PureNeuralSCMWhatIfV92, use_cudagraph: bool = True):
        super().__init__()
        self.base = base_model.eval()
        self.use_graph = base_model.use_graph
        self.n_substeps = base_model.n_substeps
        self.use_cudagraph = bool(use_cudagraph)
        self._topo_cache = {}
        self._cg_cache = {}
        self._cg_pool = None

    def abduct_cached(self, ent_hist, pro_hist, act_hist_node, attr, valid, dom_id, prev_mem=None, hist_valid=None):
        return self.base.abduct_cached(
            ent_hist, pro_hist, act_hist_node, attr, valid, dom_id,
            prev_mem=prev_mem, hist_valid=hist_valid,
        )

    def _get_topology(self, dom_id_int: int, m_kin_0, m_con_0):
        dev = m_kin_0.device
        key = (int(dom_id_int), dev)
        if key not in self._topo_cache:
            tk, sk, sak = _extract_edge_topology(m_kin_0)
            tc, sc, sac = _extract_edge_topology(m_con_0)
            ek_mat = _build_edge_scatter_mat(N_SLOTS_S57, tk, sk, dev, torch.float32)
            ec_mat = _build_edge_scatter_mat(N_SLOTS_S57, tc, sc, dev, torch.float32)
            self._topo_cache[key] = (tk, sk, sak, ek_mat, tc, sc, sac, ec_mat)
        return self._topo_cache[key]

    def _run_or_capture_cg(self, cg_key, tensors_in, static_meta):
        m = self.base
        gate_soft, h_len, has_kin, has_con, use_bf16 = static_meta
        if cg_key not in self._cg_cache:
            dev = tensors_in[0].device
            if self._cg_pool is None:
                self._cg_pool = torch.cuda.graphs.graph_pool_handle()
            pinned_in = [t.detach().clone() for t in tensors_in]
            s = torch.cuda.Stream(device=dev)
            s.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(s), torch.no_grad():
                for _ in range(3):
                    with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16, cache_enabled=False):
                        _rollout_sparse_v92_with_graph_impl(m, *pinned_in, gate_soft, h_len, has_kin, has_con)
            torch.cuda.current_stream(dev).wait_stream(s)
            torch.cuda.synchronize(dev)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self._cg_pool), torch.no_grad():
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16, cache_enabled=False):
                    o_pose, o_pro, o_ep, o_epm = _rollout_sparse_v92_with_graph_impl(
                        m, *pinned_in, gate_soft, h_len, has_kin, has_con,
                    )
            torch.cuda.synchronize(dev)
            self._cg_cache[cg_key] = (g, pinned_in, o_pose, o_pro, o_ep, o_epm)

        g, pinned_in, o_pose, o_pro, o_ep, o_epm = self._cg_cache[cg_key]
        for dst, src in zip(pinned_in, tensors_in):
            dst.copy_(src, non_blocking=True)
        g.replay()
        return o_pose.clone(), o_pro.clone(), o_ep.clone(), o_epm.clone()

    def rollout_from_cache(self, x0, pro0, a_node_seq, attr, valid, dom_id, cache, gate_soft=0.25):
        m = self.base
        b_sz, k_cnt, h_len = a_node_seq.shape[:3]
        bk = b_sz * k_cnt
        n = x0.shape[1]

        dom0 = int(dom_id[0].item())
        tk, sk, sak, ek_mat, tc, sc, sac, ec_mat = self._get_topology(dom0, cache['m_kin'][0], cache['m_contact'][0])
        ek_cnt = int(tk.numel())
        ec_cnt = int(tc.numel())
        has_kin = bool(m.use_graph and (ek_cnt > 0))
        has_con = bool(m.use_graph and (ec_cnt > 0))

        def _exp_b(t):
            return t[:, None].expand(b_sz, k_cnt, *t.shape[1:]).reshape(bk, *t.shape[1:]).contiguous()

        x_cur = _exp_b(x0)
        pro_n = m.norm_pro(_exp_b(pro0), _exp_b(dom_id))
        attr_bk = _exp_b(attr)
        valid_bk = _exp_b(valid)
        h_k = _exp_b(cache['h_kin0'])
        h_c = _exp_b(cache['h_con0'])
        z_kin = _exp_b(cache['z_kin'])
        z_con = _exp_b(cache['z_con'])
        v_carry = _exp_b(cache['v_carry0'])
        de_bn = _exp_b(cache['dom_emb_bn'])
        ee_id_bn = _exp_b(cache['ee_id_bn'])
        a_prev_s = _exp_b(cache['a_hist_last'])
        a_flat = a_node_seq.reshape(bk, h_len, m.n_substeps, n, ACT_DIM_NODE_S57).contiguous()

        role_1 = attr[0:1, :, :ROLE_DIM_S57]
        is_obj_1 = role_1[..., 0:1].contiguous()
        is_ee_1 = role_1[..., 1:2].contiguous()
        is_pro_1 = role_1[..., 3:4].contiguous()
        movable_1 = (is_obj_1 + is_ee_1).clamp(0.0, 1.0).contiguous()
        is_actuated_1 = (is_ee_1 + is_pro_1).clamp(0.0, 1.0).contiguous()
        has_pro_slot = is_pro_1[:, 6, 0:1].contiguous()
        react_scale_1 = (is_obj_1 + 0.15 * is_ee_1).contiguous()
        has_pro_kin_ee_1 = ((cache['m_kin'][0:1, :, 6:7] > 0.5).to(x_cur.dtype) * is_ee_1).contiguous()

        sc_ctrl_1 = m.scale_ctrl[dom_id[0:1]][:, None, :].expand(1, n, STATE_DIM_S57).contiguous()
        sc_dyn_1 = m.scale_dyn[dom_id[0:1]][:, None, :].expand(1, n, STATE_DIM_S57).contiguous()
        sc_node_1 = (is_obj_1 * sc_dyn_1 + (1.0 - is_obj_1) * sc_ctrl_1).contiguous()
        cm_1 = (is_obj_1 * m.ch_mask_dyn[dom_id[0:1]][:, None, :] + (1.0 - is_obj_1) * m.ch_mask_ctrl[dom_id[0:1]][:, None, :]).contiguous()

        sc_ctrl_bn = sc_ctrl_1.expand(bk, n, STATE_DIM_S57).contiguous()
        sc_dyn_bn = sc_dyn_1.expand(bk, n, STATE_DIM_S57).contiguous()
        sc_node_bn = sc_node_1.expand(bk, n, STATE_DIM_S57).contiguous()
        cm_bk = cm_1.expand(bk, n, STATE_DIM_S57).contiguous()

        de_1 = cache['dom_emb_bn'][0:1]
        ee_id_1 = cache['ee_id_bn'][0:1]
        ri_k = role_1[:, tk].expand(bk, ek_cnt, ROLE_DIM_S57).contiguous()
        rj_k = role_1[:, sk].expand(bk, ek_cnt, ROLE_DIM_S57).contiguous()
        ee_id_i_k = ee_id_1[:, tk].expand(bk, ek_cnt, m.ee_id_dim).contiguous()
        ee_id_j_k = ee_id_1[:, sk].expand(bk, ek_cnt, m.ee_id_dim).contiguous()
        is_pro_j_k = rj_k[..., 3:4].contiguous()
        de_k = de_1[:, tk].expand(bk, ek_cnt, m.dom_dim).contiguous()
        zi_k = z_kin[:, tk].contiguous()
        zj_k = z_kin[:, sk].contiguous()
        sc_tgt_k = sc_node_1[:, tk].contiguous()
        s_agg_k_dt = sak.to(x_cur.dtype).contiguous()
        e_mat_k_dt = ek_mat.to(x_cur.dtype).contiguous()

        parts_1 = attr[0:1, :, ROLE_DIM_S57:].reshape(1, n, 2, 6)
        pmask_1 = (parts_1.abs().sum(dim=-1) > 1e-6).to(x_cur.dtype)
        box_lo_i = parts_1[:, tc, :, 0:3].contiguous()
        box_hi_i = parts_1[:, tc, :, 3:6].contiguous()
        pm_i = pmask_1[:, tc, :].contiguous()
        box_lo_j = parts_1[:, sc, :, 0:3].contiguous()
        box_hi_j = parts_1[:, sc, :, 3:6].contiguous()
        pm_j = pmask_1[:, sc, :].contiguous()
        half_all = 0.5 * (parts_1[:, :, 0, 3:6] - parts_1[:, :, 0, 0:3]).clamp_min(0.0)
        rad_all = half_all.mean(dim=-1, keepdim=True)
        rad_j = rad_all[:, sc, :].contiguous()
        rad_i = rad_all[:, tc, :].contiguous()

        ri_c = role_1[:, tc].expand(bk, ec_cnt, ROLE_DIM_S57).contiguous()
        rj_c = role_1[:, sc].expand(bk, ec_cnt, ROLE_DIM_S57).contiguous()
        de_c = de_1[:, tc].expand(bk, ec_cnt, m.dom_dim).contiguous()
        zi_c = z_con[:, tc].contiguous()
        zj_c = z_con[:, sc].contiguous()
        sc_tgt_c = sc_node_1[:, tc].contiguous()
        pg_c = _exp_b(cache['prior_g'])[:, tc, sc].unsqueeze(-1).contiguous()
        s_agg_c_dt = sac.to(x_cur.dtype).contiguous()
        e_mat_c_dt = ec_mat.to(x_cur.dtype).contiguous()

        pro_mean_1 = m.pro_mean[dom_id[0:1]].contiguous()
        pro_std_1 = m.pro_std[dom_id[0:1]].contiguous()
        pro_zero_n = (-pro_mean_1 / pro_std_1).contiguous()

        tensors_in = [
            x_cur, pro_n, h_k, h_c, v_carry, a_prev_s, a_flat,
            attr_bk, valid_bk, de_bn, ee_id_bn, sc_ctrl_bn, sc_dyn_bn, sc_node_bn, cm_bk,
            is_obj_1, is_ee_1, is_pro_1, movable_1, is_actuated_1, has_pro_slot, react_scale_1, has_pro_kin_ee_1,
            z_kin, z_con,
            tk, sk, s_agg_k_dt, e_mat_k_dt, ri_k, rj_k, ee_id_i_k, ee_id_j_k, is_pro_j_k, de_k, zi_k, zj_k, sc_tgt_k,
            tc, sc, s_agg_c_dt, e_mat_c_dt,
            box_lo_i, box_hi_i, pm_i, box_lo_j, box_hi_j, pm_j, rad_j, rad_i,
            ri_c, rj_c, de_c, zi_c, zj_c, sc_tgt_c, pg_c,
            pro_mean_1, pro_std_1, pro_zero_n,
        ]
        with_grad = bool(torch.is_grad_enabled() and a_node_seq.requires_grad)
        use_bf16 = bool(torch.is_autocast_enabled('cuda')) if x0.is_cuda else False

        if self.use_cudagraph and (not with_grad) and x0.is_cuda:
            cg_key = (dom0, ek_cnt, ec_cnt, bk, h_len, float(gate_soft), use_bf16, str(x_cur.dtype))
            o_pose, o_pro, o_ep, o_epm = self._run_or_capture_cg(
                cg_key, tensors_in, (float(gate_soft), int(h_len), has_kin, has_con, use_bf16),
            )
        else:
            o_pose, o_pro, o_ep, o_epm = _rollout_sparse_v92_with_graph_impl(
                m, *tensors_in, float(gate_soft), int(h_len), has_kin, has_con,
            )

        return dict(
            pose=o_pose.unflatten(0, (b_sz, k_cnt)),
            proprio=o_pro.unflatten(0, (b_sz, k_cnt)),
            e_prob=o_ep.unflatten(0, (b_sz, k_cnt)),
            e_prob_max=o_epm.unflatten(0, (b_sz, k_cnt)),
        )


# =============================================================================
# 3. Directed-Graph Two-Stage Actor-Critic (`Structured Intent -> Continuous Block`)
# =============================================================================

class _MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hid: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid), nn.LayerNorm(hid), nn.SiLU(),
            nn.Linear(hid, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class DirectedGraphRelationalEncoderS65D(nn.Module):
    """2-Layer Permutation-Equivariant Directed Causal-Graph Relational Self-Attention over all 7 slots.

    Directly consumes full asymmetric `(A_prior_{i->j}, A_prior_{j->i}, A_dyn_{i->j}, A_dyn_{j->i},
    (A_dyn^2)_{i->j}, (A_dyn^2)_{j->i}, M_kin_{i->j}, M_kin_{j->i})` inside BOTH attention logits AND
    value projections — NEVER compressing the dynamic directed graph into 2 prior scalars!

    Supports clean ablation switches:
      - `graph_mode='full_directed'` (PRIMARY): full directed graph relational attention + node latents.
      - `graph_mode='prior_scalars_only'` (ABLATION): compresses graph to old Stage 65 2 prior scalars + pooled latents.
      - `graph_mode='zero_graph'` (EXTERNAL / NO-GRAPH): zeros graph & latent channels cleanly.
    """

    def __init__(self, domain: str, hidden: int = 160, layers: int = 2, graph_mode: str = 'full_directed'):
        super().__init__()
        assert graph_mode in ('full_directed', 'prior_scalars_only', 'zero_graph')
        self.domain = str(domain)
        self.hidden = int(hidden)
        self.layers = int(layers)
        self.graph_mode = str(graph_mode)
        self.obj_slots, self.ee_slots = _domain_obj_ee_slots(domain)

        # Node features: symlog(x)[18] + attr[16] + goal_err[9] + goal_dist[1] + has_goal[1]
        #                + z_kin[24] + z_con[24] + deg_prior_dyn[4] + prior_scalars[2] = 99
        self.node_in_dim = STATE_DIM_S57 + (ROLE_DIM_S57 + 12) + 11 + 24 + 24 + 4 + 2
        self.node_enc = _MLP(self.node_in_dim, hidden, hidden)

        # Pairwise directed edge features:
        # [symlog(p_j - p_i)[3], dist[1], A_p(i->j), A_p(j->i), A_d(i->j), A_d(j->i), A2_d(i->j), A2_d(j->i), M_k(i->j), M_k(j->i)] = 12
        self.rel_dim = 12
        self.q_proj = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(layers)])
        self.k_proj = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(layers)])
        self.v_proj = nn.ModuleList([nn.Linear(hidden + self.rel_dim, hidden) for _ in range(layers)])
        self.rel_bias = nn.ModuleList([_MLP(self.rel_dim, 1, hidden // 2) for _ in range(layers)])
        self.norms1 = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.ffns = nn.ModuleList([_MLP(hidden, hidden, hidden * 2) for _ in range(layers)])
        self.norms2 = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.glob_dim = 3 * hidden + PROPRIO_DIM_S57

    def forward(
        self,
        x: torch.Tensor,           # (B, 7, 18)
        pro: torch.Tensor,         # (B, 24)
        goal_blocks: torch.Tensor, # (B, 2, 9)
        attr: torch.Tensor,        # (B, 7, 16)
        valid: torch.Tensor,       # (B, 7)
        z_kin: torch.Tensor,       # (B, 7, 24)
        z_con: torch.Tensor,       # (B, 7, 24)
        prior_g: torch.Tensor,     # (B, 7, 7)
        dyn_g: torch.Tensor,       # (B, 7, 7)
        m_kin: torch.Tensor,       # (B, 7, 7)
    ):
        b, n, _ = x.shape
        dev, dt = x.device, x.dtype
        oi, ei = self.obj_slots, self.ee_slots

        goal_err = torch.zeros((b, n, 9), device=dev, dtype=dt)
        goal_dist = torch.zeros((b, n, 1), device=dev, dtype=dt)
        has_goal = torch.zeros((b, n, 1), device=dev, dtype=dt)
        for k_idx, sl in enumerate(oi[:2]):
            err_k = x[:, sl, :9] - goal_blocks[:, k_idx, :9]
            goal_err[:, sl] = symlog(err_k)
            goal_dist[:, sl, 0] = err_k[:, :3].norm(dim=-1)
            has_goal[:, sl, 0] = 1.0

        # Prepare graph & physics-latent channels according to `graph_mode`
        if self.graph_mode == 'zero_graph':
            zk_in = torch.zeros_like(z_kin)
            zc_in = torch.zeros_like(z_con)
            pg_mat = torch.zeros_like(prior_g)
            dg_mat = torch.zeros_like(dyn_g)
            mk_mat = torch.zeros_like(m_kin)
            deg_f = torch.zeros((b, n, 4), device=dev, dtype=dt)
            p_sc = torch.zeros((b, n, 2), device=dev, dtype=dt)
        elif self.graph_mode == 'prior_scalars_only':
            # Deliberate compression reproducing Stage 65 2-scalar bottleneck for controlled ablation!
            zk_pool = symlog(z_kin[:, ei].mean(dim=1, keepdim=True)).expand(b, n, 24)
            zc_pool = symlog(z_con[:, oi].mean(dim=1, keepdim=True)).expand(b, n, 24)
            zk_in, zc_in = zk_pool, zc_pool
            pg_eo = prior_g[:, oi][:, :, ei]
            pg_max = pg_eo.amax(dim=(1, 2)).view(b, 1, 1).expand(b, n, 1)
            pg_mean = pg_eo.mean(dim=(1, 2)).view(b, 1, 1).expand(b, n, 1)
            p_sc = torch.cat([pg_max, pg_mean], dim=-1)
            pg_mat = torch.zeros_like(prior_g)
            dg_mat = torch.zeros_like(dyn_g)
            mk_mat = torch.zeros_like(m_kin)
            deg_f = torch.zeros((b, n, 4), device=dev, dtype=dt)
        else:
            # PRIMARY: FULL non-compressed directed dynamic + prior causal graph!
            zk_in = symlog(z_kin)
            zc_in = symlog(z_con)
            pg_mat = prior_g
            dg_mat = dyn_g
            mk_mat = m_kin
            v_den = valid.sum(dim=-1, keepdim=True).clamp_min(1.0).unsqueeze(-1)
            in_p = pg_mat.sum(dim=-1, keepdim=True) / v_den
            out_p = pg_mat.sum(dim=-2, keepdim=True).transpose(-1, -2) / v_den
            in_d = dg_mat.sum(dim=-1, keepdim=True) / v_den
            out_d = dg_mat.sum(dim=-2, keepdim=True).transpose(-1, -2) / v_den
            deg_f = torch.cat([in_p, out_p, in_d, out_d], dim=-1)
            pg_eo = prior_g[:, oi][:, :, ei]
            p_sc = torch.cat([
                pg_eo.amax(dim=(1, 2)).view(b, 1, 1).expand(b, n, 1),
                pg_eo.mean(dim=(1, 2)).view(b, 1, 1).expand(b, n, 1),
            ], dim=-1)

        vmask = valid[:, :, None] * valid[:, None, :]
        pg_mat = pg_mat * vmask
        dg_mat = dg_mat * vmask
        mk_mat = mk_mat * vmask

        node_feat = torch.cat([
            symlog(x), attr, goal_err, goal_dist, has_goal,
            zk_in, zc_in, deg_f, p_sc,
        ], dim=-1)
        h = self.node_enc(node_feat) * valid.unsqueeze(-1)

        pos = x[..., :3]
        rel_p = pos[:, None, :, :] - pos[:, :, None, :]  # (B, N, N, 3) p_j - p_i
        rel_d = (rel_p * rel_p).sum(dim=-1, keepdim=True).add(1e-6).sqrt()
        # FIXED P0-03: Exact unclipped matrix square `A_dyn^2` over valid nodes (preserves >1 sums & diagonal 2-cycles!)
        dg2 = self.compute_exact_dg2(dg_mat, valid)

        # Note convention in WhatIf-v9.2: A[i, j] = edge weight j -> i (source j affecting target i)!
        # Pass BOTH directions (A[i, j] and A[j, i]) explicitly so attention reads full causal directionality!
        rel_f = torch.cat([
            symlog(rel_p), rel_d,
            pg_mat.unsqueeze(-1), pg_mat.transpose(-1, -2).unsqueeze(-1),
            dg_mat.unsqueeze(-1), dg_mat.transpose(-1, -2).unsqueeze(-1),
            dg2.unsqueeze(-1), dg2.transpose(-1, -2).unsqueeze(-1),
            mk_mat.unsqueeze(-1), mk_mat.transpose(-1, -2).unsqueeze(-1),
        ], dim=-1)  # (B, N, N, 12)

        inv_sqrt = 1.0 / math.sqrt(float(self.hidden))
        for qp, kp, vp, rb, n1, ffn, n2 in zip(
            self.q_proj, self.k_proj, self.v_proj, self.rel_bias, self.norms1, self.ffns, self.norms2,
        ):
            q = qp(h)
            k = kp(h)
            scores = torch.einsum('bih,bjh->bij', q, k) * inv_sqrt + rb(rel_f)[..., 0]
            scores = scores.masked_fill(vmask < 0.5, -1e4)
            attn = scores.softmax(dim=-1) * vmask
            v_in = torch.cat([h[:, None].expand(b, n, n, self.hidden), rel_f], dim=-1)
            agg = torch.einsum('bij,bijh->bih', attn, vp(v_in))
            h = n1(h + agg) * valid.unsqueeze(-1)
            h = n2(h + ffn(h)) * valid.unsqueeze(-1)

        # FIXED P0-02: Intent-aware directed neighbor summaries `(m_in, m_out)` via shared static helper!
        m_in, m_out = self.compute_directed_neighbor_agg(dg_mat, h, valid)

        h_valid = (h * valid.unsqueeze(-1)).sum(dim=1) / valid.sum(dim=1, keepdim=True).clamp_min(1.0)
        h_obj = h[:, oi].mean(dim=1)
        h_ee = h[:, ei].mean(dim=1)
        h_glob = torch.cat([h_valid, h_obj, h_ee, symlog(pro)], dim=-1)
        return h, m_in, m_out, h_glob

    @staticmethod
    def compute_exact_dg2(dg_mat: torch.Tensor, valid: torch.Tensor = None) -> torch.Tensor:
        """Exact unclipped matrix square `A_dyn^2` with invalid node rows/cols masked out before squaring."""
        if valid is not None:
            vm = valid[:, :, None] * valid[:, None, :]
            dg_use = dg_mat * vm
        else:
            dg_use = dg_mat
        return torch.matmul(dg_use, dg_use)

    @staticmethod
    def compute_directed_neighbor_agg(dg_mat: torch.Tensor, h: torch.Tensor, valid: torch.Tensor = None):
        """Exact per-node degree-normalized incoming (`j -> i`) and outgoing (`i -> j`) neighbor aggregations."""
        if valid is not None:
            vm = valid[:, :, None] * valid[:, None, :]
            dg_use = dg_mat * vm
        else:
            dg_use = dg_mat
        dg_row_sum = dg_use.sum(dim=-1, keepdim=True).clamp_min(1.0)
        m_in = torch.einsum('bij,bjh->bih', dg_use / dg_row_sum, h)
        dg_t = dg_use.transpose(-1, -2)
        dg_out_sum = dg_t.sum(dim=-1, keepdim=True).clamp_min(1.0)
        m_out = torch.einsum('bij,bjh->bih', dg_t / dg_out_sum, h)
        return m_in, m_out


class DirectedGraphTwoStageActorCriticS65D(nn.Module):
    """Explicit Directed-Graph Two-Stage `Structured Intent -> Continuous Block` Actor-Critic.

    Factorized policy:
        `pi_phi(o, A | s, g, G) = pi_phi(o | s, g, G) * pi_phi(A | o, s, g, G)`
    where:
      - Discrete structured intent `o in V_obj U V_ee U {o_hold}` (masked over valid physical entity slots + hold).
      - When `o = o_hold` (index 7): executes exact semantic physical hold block `A^0(x_t)`.
      - When `o in V_obj U V_ee`: conditions the 5-substep continuous block `TanhNormal` head on selected
        node embedding `h_o`, its incoming/outgoing directed graph neighborhood `(m_in_o, m_out_o)`,
        global graph context `h_glob`, and reference-anchored mean `u0(A^0) + d_mu`.
      - Strictly disjoint `actor_enc` vs `critic_enc` parameter sets (ZERO shared graph encoder grads!).
    """

    def __init__(
        self,
        domain: str,
        state_dim: int,
        act_blk_dim: int,
        hidden: int = 160,
        q_hidden: int = 320,
        graph_mode: str = 'full_directed',
    ):
        super().__init__()
        self.domain = str(domain)
        self.state_dim = int(state_dim)
        self.act_blk_dim = int(act_blk_dim)
        self.hidden = int(hidden)
        self.graph_mode = str(graph_mode)
        self.obj_slots, self.ee_slots = _domain_obj_ee_slots(domain)
        self.active_intent_slots = list(self.obj_slots) + list(self.ee_slots)

        # ---- ACTOR (strictly disjoint parameter set) ----
        self.actor_enc = DirectedGraphRelationalEncoderS65D(domain, hidden=hidden, layers=2, graph_mode=graph_mode)
        gdim = self.actor_enc.glob_dim

        self.intent_node_head = _MLP(hidden + gdim, 1, hidden)
        self.hold_logit_head = _MLP(gdim, 1, hidden // 2)
        nn.init.normal_(self.hold_logit_head.net[-1].weight, std=0.02)
        nn.init.constant_(self.hold_logit_head.net[-1].bias, -1.0)  # gentle active prior while allowing hold

        cont_in = 3 * hidden + gdim + state_dim
        self.cont_net = nn.Sequential(
            nn.Linear(cont_in, q_hidden), nn.LayerNorm(q_hidden), nn.SiLU(),
            nn.Linear(q_hidden, q_hidden), nn.LayerNorm(q_hidden), nn.SiLU(),
        )
        self.mu_head = nn.Linear(q_hidden, act_blk_dim)
        self.log_std_head = nn.Linear(q_hidden, act_blk_dim)
        nn.init.normal_(self.mu_head.weight, std=1e-2)
        nn.init.zeros_(self.mu_head.bias)
        nn.init.zeros_(self.log_std_head.weight)
        nn.init.constant_(self.log_std_head.bias, -0.55)

        # ---- CRITIC (strictly disjoint parameter set) ----
        self.critic_enc = DirectedGraphRelationalEncoderS65D(domain, hidden=hidden, layers=2, graph_mode=graph_mode)
        q_in = self.critic_enc.glob_dim + state_dim + act_blk_dim
        self.q1 = nn.Sequential(
            nn.Linear(q_in, q_hidden), nn.LayerNorm(q_hidden), nn.SiLU(),
            nn.Linear(q_hidden, q_hidden), nn.LayerNorm(q_hidden), nn.SiLU(),
            nn.Linear(q_hidden, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(q_in, q_hidden), nn.LayerNorm(q_hidden), nn.SiLU(),
            nn.Linear(q_hidden, q_hidden), nn.LayerNorm(q_hidden), nn.SiLU(),
            nn.Linear(q_in, 1) if False else nn.Linear(q_hidden, 1),
        )

        # Static mask of valid active entity intents `(N,)`
        act_mask = torch.zeros((N_SLOTS_S57,), dtype=torch.float32)
        for s in self.active_intent_slots:
            act_mask[s] = 1.0
        self.register_buffer('_active_slot_mask', act_mask)

    def actor_parameters(self):
        return (
            list(self.actor_enc.parameters())
            + list(self.intent_node_head.parameters())
            + list(self.hold_logit_head.parameters())
            + list(self.cont_net.parameters())
            + list(self.mu_head.parameters())
            + list(self.log_std_head.parameters())
        )

    def critic_parameters(self):
        return (
            list(self.critic_enc.parameters())
            + list(self.q1.parameters())
            + list(self.q2.parameters())
        )

    def _actor_dist_params(self, g_ctx: dict, s_feat: torch.Tensor, a0_flat: torch.Tensor, allow_hold: bool = True):
        """Compute discrete intent logits `(B, 8)` and per-node continuous `(mu_all, std_all): (B, 7, D_a)`."""
        h, m_in, m_out, h_glob = self.actor_enc(
            g_ctx['x'], g_ctx['pro'], g_ctx['goal_blocks'], g_ctx['attr'], g_ctx['valid'],
            g_ctx['z_kin'], g_ctx['z_con'], g_ctx['prior_g'], g_ctx['dyn_g'], g_ctx['m_kin'],
        )
        b, n, _ = h.shape
        hg_exp = h_glob.unsqueeze(1).expand(b, n, -1)
        node_logits = self.intent_node_head(torch.cat([h, hg_exp], dim=-1)).squeeze(-1)  # (B, 7)
        valid_act_mask = self._active_slot_mask.unsqueeze(0) * (g_ctx['valid'] > 0.5).to(node_logits.dtype)
        node_logits = node_logits.masked_fill(valid_act_mask < 0.5, -1e9)
        if allow_hold:
            hold_logit = self.hold_logit_head(h_glob)  # (B, 1)
        else:
            hold_logit = node_logits.new_full((b, 1), -1e9)
        intent_logits = torch.cat([node_logits, hold_logit], dim=-1)  # (B, 8)

        # Continuous head conditioned on each node `o in 0..6` + directed neighbor context `(m_in, m_out)`!
        sf_exp = s_feat.unsqueeze(1).expand(b, n, -1)
        c_in = torch.cat([h, m_in, m_out, hg_exp, sf_exp], dim=-1)
        c_hid = self.cont_net(c_in)
        d_mu = self.mu_head(c_hid)
        log_std = self.log_std_head(c_hid).clamp(-2.5, 0.20)

        # Anchor pre-tanh mean smoothly around semantic physical reference A^0(x_t)
        a0_cl = a0_flat.clamp(-0.95, 0.95)
        u0 = 0.5 * (torch.log1p(a0_cl) - torch.log1p(-a0_cl))  # atanh(a0)
        mu_all = 2.6 * torch.tanh((u0.unsqueeze(1) + d_mu) / 2.6)
        std_all = log_std.exp()
        return intent_logits, mu_all, std_all

    def sample_two_stage(
        self,
        g_ctx: dict,
        s_feat: torch.Tensor,
        a0_flat: torch.Tensor,
        k: int = 1,
        deterministic: bool = False,
        allow_hold: bool = True,
    ):
        """Sample `k` two-stage structured-intent + continuous-block decisions `(o, A)` per state."""
        intent_logits, mu_all, std_all = self._actor_dist_params(g_ctx, s_feat, a0_flat, allow_hold=allow_hold)
        b = intent_logits.size(0)
        cat = Categorical(logits=intent_logits)
        if deterministic:
            o_idx = intent_logits.argmax(dim=-1, keepdim=True).expand(b, int(k))
        else:
            o_idx = cat.sample((int(k),)).transpose(0, 1)  # (B, K)

        safe_o = o_idx.clamp(0, N_SLOTS_S57 - 1)
        row = torch.arange(b, device=intent_logits.device).unsqueeze(1).expand(b, int(k))
        mu = mu_all[row, safe_o]    # (B, K, D_a)
        sd = std_all[row, safe_o]   # (B, K, D_a)
        dist = Normal(mu, sd)
        u = mu if deterministic else dist.rsample()
        a_act = torch.tanh(u)
        is_hold = (o_idx >= HOLD_INTENT_IDX_S65D)
        a_out = torch.where(is_hold.unsqueeze(-1), a0_flat.unsqueeze(1).expand_as(a_act), a_act)

        lp_intent = cat.log_prob(o_idx.transpose(0, 1)).transpose(0, 1)  # (B, K)
        lp_coord = dist.log_prob(u) - torch.log((1.0 - a_act.square()).clamp_min(1e-6))  # (B, K, D_a)
        lp_cont = lp_coord.sum(dim=-1)
        lp_tot = lp_intent + (~is_hold).to(lp_intent.dtype) * lp_cont
        return o_idx, a_out, lp_intent, lp_cont, lp_tot, intent_logits

    def evaluate_two_stage_split(
        self,
        g_ctx: dict,
        s_feat: torch.Tensor,
        a0_flat: torch.Tensor,
        o_idx: torch.Tensor,    # (B, K)
        a_blk: torch.Tensor,    # (B, K, D_a)
    ):
        """Return `(lp_intent: (B,K), lp_coord: (B,K,D_a), ent_intent: (B,), ent_cont: (B,K))` for exact
        Decoupled Factorized Boltzmann M-step with per-component local counterfactual credit weighting!"""
        intent_logits, mu_all, std_all = self._actor_dist_params(g_ctx, s_feat, a0_flat, allow_hold=True)
        b, k = o_idx.shape
        cat = Categorical(logits=intent_logits)
        lp_intent = cat.log_prob(o_idx.transpose(0, 1)).transpose(0, 1)  # (B, K)
        ent_intent = cat.entropy()  # (B,)

        safe_o = o_idx.clamp(0, N_SLOTS_S57 - 1)
        row = torch.arange(b, device=intent_logits.device).unsqueeze(1).expand(b, k)
        mu = mu_all[row, safe_o]
        sd = std_all[row, safe_o]
        dist = Normal(mu, sd)
        a_cl = a_blk.clamp(-0.999, 0.999)
        u = 0.5 * (torch.log1p(a_cl) - torch.log1p(-a_cl))
        lp_coord = dist.log_prob(u) - torch.log((1.0 - a_cl.square()).clamp_min(1e-6))  # (B, K, D_a)
        ent_cont = dist.entropy().sum(dim=-1)  # (B, K)
        return lp_intent, lp_coord, ent_intent, ent_cont

    def q_values(self, g_ctx: dict, s_feat: torch.Tensor, a_blk: torch.Tensor):
        """Evaluate graph-conditioned Twin-Q `(q1, q2): (B, 1)`."""
        _, _, _, h_glob_q = self.critic_enc(
            g_ctx['x'], g_ctx['pro'], g_ctx['goal_blocks'], g_ctx['attr'], g_ctx['valid'],
            g_ctx['z_kin'], g_ctx['z_con'], g_ctx['prior_g'], g_ctx['dyn_g'], g_ctx['m_kin'],
        )
        inp = torch.cat([h_glob_q, s_feat, a_blk], dim=-1)
        return self.q1(inp), self.q2(inp)

    def q_values_multi_action(self, g_ctx: dict, s_feat: torch.Tensor, a_blk_m: torch.Tensor):
        """Evaluate Twin-Q for `M` candidate actions `(B, M, D_a)` encoding the graph ONCE -> `(q1, q2): (B, M)`."""
        _, _, _, h_glob_q = self.critic_enc(
            g_ctx['x'], g_ctx['pro'], g_ctx['goal_blocks'], g_ctx['attr'], g_ctx['valid'],
            g_ctx['z_kin'], g_ctx['z_con'], g_ctx['prior_g'], g_ctx['dyn_g'], g_ctx['m_kin'],
        )
        b, m_cnt, _ = a_blk_m.shape
        hq = h_glob_q.unsqueeze(1).expand(b, m_cnt, -1)
        sf = s_feat.unsqueeze(1).expand(b, m_cnt, -1)
        inp = torch.cat([hq, sf, a_blk_m], dim=-1)
        return self.q1(inp).squeeze(-1), self.q2(inp).squeeze(-1)

    def exact_intent_value_and_actor_obj(
        self,
        g_ctx: dict,
        s_feat: torch.Tensor,
        a0_flat: torch.Tensor,
        alpha_ent: float,
        deterministic: bool = False,
        critic_module=None,
    ):
        """Exact analytical marginalization over ALL valid discrete intents `o in V_obj U V_ee U {o_hold}`!

        Returns:
          - `v_expected: (B, 1)` = `sum_o pi(o) * [min(Q1,Q2)(s, G, a(o)) - alpha_ent * I(o!=hold) * log pi(a(o)|o)] + alpha_ent * H(pi(o))`
        """
        q_mod = self if critic_module is None else critic_module
        intent_logits, mu_all, std_all = self._actor_dist_params(g_ctx, s_feat, a0_flat, allow_hold=True)
        b = intent_logits.size(0)
        valid_o = list(self.active_intent_slots) + [HOLD_INTENT_IDX_S65D]
        sel_logits = intent_logits[:, valid_o]  # (B, M_o)
        probs = sel_logits.softmax(dim=-1)
        log_probs = sel_logits.log_softmax(dim=-1)
        ent_o = -(probs * log_probs).sum(dim=-1)  # (B,)

        acts_list = []
        lp_cont_list = []
        for o in self.active_intent_slots:
            mu = mu_all[:, o]
            sd = std_all[:, o]
            dist = Normal(mu, sd)
            u = mu if deterministic else dist.rsample()
            a = torch.tanh(u)
            lp = (dist.log_prob(u) - torch.log((1.0 - a.square()).clamp_min(1e-6))).sum(dim=-1)
            acts_list.append(a)
            lp_cont_list.append(lp)
        # Hold intent executes exact semantic A^0(x_t) with 0 continuous entropy term
        acts_list.append(a0_flat)
        lp_cont_list.append(torch.zeros((b,), device=s_feat.device, dtype=s_feat.dtype))

        a_stack = torch.stack(acts_list, dim=1)       # (B, M_o, D_a)
        lp_stack = torch.stack(lp_cont_list, dim=1)   # (B, M_o)
        q1_m, q2_m = q_mod.q_values_multi_action(g_ctx, s_feat, a_stack)
        q_min_m = torch.minimum(q1_m, q2_m)           # (B, M_o)
        ent_coef = 0.0 if deterministic else float(alpha_ent)
        v_exp = (probs * (q_min_m - ent_coef * lp_stack)).sum(dim=-1) + ent_coef * ent_o
        return v_exp.unsqueeze(-1)


# =============================================================================
# 4. HER Replay Buffer Preserving Genuine Next-State History (`ent_hist_next`, etc.)
# =============================================================================

class HERReplayBufferS65D:
    """Episode HER buffer preserving BOTH `t` and `t+1` sliding 3-frame histories for genuine `G_{t+1}` TD targets."""

    def __init__(self, domain: str, max_episodes: int = 4096):
        self.domain = str(domain)
        self.max_episodes = int(max_episodes)
        self.episodes = []

    def add_episode(self, ep_dict):
        if len(ep_dict['x']) == 0:
            return
        self.episodes.append(ep_dict)
        if len(self.episodes) > self.max_episodes:
            self.episodes.pop(0)

    def __len__(self):
        return len(self.episodes)

    def sample_batch(self, batch_size: int, her_ratio: float = 0.80, device='cuda', rng=None):
        if rng is None:
            rng = np.random.default_rng()
        n_ep = len(self.episodes)
        ep_idxs = rng.integers(0, n_ep, size=batch_size)
        use_her_flags = rng.random(size=batch_size) < float(her_ratio)

        fields = (
            'x', 'pro', 'x_next', 'pro_next', 'a',
            'ent_hist', 'pro_hist', 'act_hist_node', 'act_hist_raw', 'obs_hist', 'hist_valid',
            'ent_hist_next', 'pro_hist_next', 'act_hist_node_next', 'act_hist_raw_next', 'obs_hist_next', 'hist_valid_next',
        )
        cols = {k: [] for k in fields}
        gbs, rews, dones = [], [], []
        for bi in range(batch_size):
            ep = self.episodes[int(ep_idxs[bi])]
            t_len = len(ep['x'])
            t = int(rng.integers(0, t_len))
            for k in fields:
                cols[k].append(ep[k][t])
            if use_her_flags[bi]:
                t_fut = int(rng.integers(t, t_len))
                gbs.append(ep['achieved_next'][t_fut])
                rews.append(0.0)
                dones.append(0.0)
            else:
                gbs.append(ep['goal_blocks'])
                rews.append(float(ep['r'][t]))
                dones.append(float(ep['done'][t]))

        dev = torch.device(device)
        out = {k: torch.as_tensor(np.stack(v), device=dev, dtype=torch.float32) for k, v in cols.items()}
        gb_t = torch.as_tensor(np.stack(gbs), device=dev, dtype=torch.float32)
        r_real = torch.as_tensor(np.asarray(rews, dtype=np.float32), device=dev)
        d_real = torch.as_tensor(np.asarray(dones, dtype=np.float32), device=dev)
        is_her = torch.as_tensor(use_her_flags, device=dev, dtype=torch.bool)

        r_her, d_her = official_block_reward_and_done_s62_torch(
            self.domain, out['x'], out['x_next'], gb_t, prev_pro=out['pro'], cur_pro=out['pro_next'],
        )
        out['goal_blocks'] = gb_t
        out['r'] = torch.where(is_her, r_her, r_real).unsqueeze(-1)
        out['done'] = torch.where(is_her, d_her, d_real).unsqueeze(-1)
        return out


def load_offline_her_episodes_s65d(domain: str, max_roots: int = 1024):
    """Load Stage 65 offline trajectories with exact step-by-step BOTH `t` and `t+1` sliding 3-frame histories."""
    d = torch.load(DATA_S65 / f'{domain}_train.pt', map_location='cpu', weights_only=False)
    adim = int(OFFICIAL_SPEC_S59[domain]['act_dim'])
    n_tot = len(d['domain_id'])
    oi, _ = _domain_obj_ee_slots(domain)
    idx_roots = np.linspace(0, n_tot - 1, min(n_tot, max_roots)).round().astype(int)
    eps = []

    for i in idx_roots:
        eh_root = d['ent_hist'][i].numpy()
        ph_root = d['pro_hist'][i].numpy()
        ah_node = d['act_hist_node'][i].numpy()
        ah_raw = d['act_hist_raw'][i].numpy()
        oh_root = d['obs_hist'][i].numpy()
        hv_root = d['hist_valid'][i].numpy()
        for k in range(3):
            v = d['valid_step_fut'][i, k].numpy()
            n_v = int((v > 0.5).sum())
            if n_v < 2:
                continue
            ef = d['ent_fut'][i, k, :n_v].numpy()
            pf = d['pro_fut'][i, k, :n_v].numpy()
            of = d['obs_fut'][i, k, :n_v].numpy()
            af = d['a_raw_seq'][i, k, :n_v, :, :adim].numpy()
            af_node = d['a_node_seq'][i, k, :n_v].numpy()
            af_raw_pad = d['a_raw_seq'][i, k, :n_v].numpy()
            x_seq = np.concatenate([eh_root[2:3], ef[:-1]], axis=0)
            p_seq = np.concatenate([ph_root[2:3], pf[:-1]], axis=0)
            gb_final = np.zeros((2, 9), dtype=np.float32)
            for ci, sl in enumerate(oi[:2]):
                gb_final[ci, :9] = ef[-1, sl, :9]
            gb_t = torch.from_numpy(gb_final)[None].expand(n_v, -1, -1)
            r_t, d_t = official_block_reward_and_done_s62_torch(
                domain, torch.from_numpy(x_seq), torch.from_numpy(ef), gb_t,
                prev_pro=torch.from_numpy(p_seq), cur_pro=torch.from_numpy(pf),
            )
            r_np = r_t.numpy().astype(np.float32)
            d_np = d_t.numpy().astype(np.float32)
            term_idx = np.where(d_np > 0.5)[0]
            if len(term_idx) > 0:
                cut = int(term_idx[0]) + 1
                n_v = cut
                x_seq, p_seq, ef, pf, of, af = x_seq[:cut], p_seq[:cut], ef[:cut], pf[:cut], of[:cut], af[:cut]
                af_node, af_raw_pad = af_node[:cut], af_raw_pad[:cut]
                r_np, d_np = r_np[:cut], d_np[:cut]
            ach = extract_achieved_goal_blocks_torch(domain, torch.from_numpy(ef)).numpy().astype(np.float32)

            # Full sequence including final frame `ef[n_v - 1]` so BOTH `t` and `t+1` windows are exact!
            e_all = np.concatenate([eh_root, ef], axis=0)            # (3 + n_v, 7, 18)
            p_all = np.concatenate([ph_root, pf], axis=0)            # (3 + n_v, 24)
            o_all = np.concatenate([oh_root, of], axis=0)            # (3 + n_v, 84)
            an_all = np.concatenate([ah_node, af_node], axis=0)      # (2 + n_v, 5, 7, 10)
            ar_all = np.concatenate([ah_raw, af_raw_pad], axis=0)    # (2 + n_v, 5, 9)
            hv_all = np.concatenate([hv_root, np.ones((n_v,), dtype=np.float32)], axis=0)

            eps.append(dict(
                x=x_seq.astype(np.float32), pro=p_seq.astype(np.float32),
                x_next=ef.astype(np.float32), pro_next=pf.astype(np.float32),
                a=af.astype(np.float32), achieved_next=ach,
                goal_blocks=gb_final, r=r_np, done=d_np,
                ent_hist=np.stack([e_all[t:t + 3] for t in range(n_v)], axis=0).astype(np.float32),
                pro_hist=np.stack([p_all[t:t + 3] for t in range(n_v)], axis=0).astype(np.float32),
                act_hist_node=np.stack([an_all[t:t + 2] for t in range(n_v)], axis=0).astype(np.float32),
                act_hist_raw=np.stack([ar_all[t:t + 2] for t in range(n_v)], axis=0).astype(np.float32),
                obs_hist=np.stack([o_all[t:t + 3] for t in range(n_v)], axis=0).astype(np.float32),
                hist_valid=np.stack([hv_all[t:t + 3] for t in range(n_v)], axis=0).astype(np.float32),
                ent_hist_next=np.stack([e_all[t + 1:t + 4] for t in range(n_v)], axis=0).astype(np.float32),
                pro_hist_next=np.stack([p_all[t + 1:t + 4] for t in range(n_v)], axis=0).astype(np.float32),
                act_hist_node_next=np.stack([an_all[t + 1:t + 3] for t in range(n_v)], axis=0).astype(np.float32),
                act_hist_raw_next=np.stack([ar_all[t + 1:t + 3] for t in range(n_v)], axis=0).astype(np.float32),
                obs_hist_next=np.stack([o_all[t + 1:t + 4] for t in range(n_v)], axis=0).astype(np.float32),
                hist_valid_next=np.stack([hv_all[t + 1:t + 4] for t in range(n_v)], axis=0).astype(np.float32),
            ))
    return eps


# =============================================================================
# 5. Two-Stage `simple` `Block-CF-CAPPO` Controller (Clean 2-Term, Zero Harm/LCB/Topo/Clip)
# =============================================================================

class BlockCFCAPPOSimpleControllerS65D:
    """Redesigned Two-Stage `simple` `Block-CF-CAPPO` Controller.

    Features:
      1. Explicit dynamic directed graph conditioning (`graph_mode='full_directed'`), with clean
         ablation switches (`prior_scalars_only`, `zero_graph`).
      2. Structured Intent -> Continuous Block policy `pi(o, A | s, g, G)` with explicit semantic hold `A^0`.
      3. Reference-anchored counterfactual advantage `Delta Q^cf_k = Q^cf(A^k; xi_t) - Q^cf(A^0; xi_t)`
         and local component counterfactual credit `alpha_c^loc = Q^cf(A*) - Q^cf(A*_{-c}, A^0_c)`,
         with clean ablation switch (`use_a0_credit=False` -> LOO without local credit / pruning).
      4. Clean 2-term `simple_pure_util` policy objective:
         - Term 1: Decoupled Factorized Boltzmann CF M-Step (`L_intent + L_cont_local - alpha * H`).
         - Term 2: Real-Experience Actor-Critic Grounding (exact intent marginalization, frozen critic params).
         - ZERO `harm`, ZERO `LCB`, ZERO `topo`, ZERO PPO `clip_anchor`, ZERO WM pathwise backprop.
    """

    def __init__(
        self,
        domain: str,
        arm_name: str,
        wm_model=None,
        wm_readout=None,
        device: str = 'cuda:0',
        gamma: float = 0.96,
        lr: float = 3e-4,
        k_on: int = 8,
        k_wide: int = 8,
        tau_boltz: float = 0.25,
        tau_loc: float = 0.65,
        graph_mode: str = 'full_directed',
        use_a0_credit: bool = True,
        use_cudagraph: bool = True,
        seed: int = 6501,
    ):
        self.domain = str(domain)
        self.arm_name = str(arm_name)
        self.dev = torch.device(device)
        self.gamma = float(gamma)
        self.adim = int(OFFICIAL_SPEC_S59[domain]['act_dim'])
        self.act_blk_dim = BLOCK_STEPS_S59 * self.adim
        self.obs_dim = int(OFFICIAL_SPEC_S59[domain]['obs_dim'])
        self.dom_id = int(DOMAIN_TO_ID[domain])
        self.k_on = int(k_on)
        self.k_wide = int(k_wide)
        self.tau_boltz = float(tau_boltz)
        self.tau_loc = float(tau_loc)
        self.use_a0_credit = bool(use_a0_credit)
        self.rng = np.random.default_rng(int(seed) + self.dom_id * 101)

        torch.manual_seed(int(seed) + self.dom_id * 17)
        if self.dev.type == 'cuda':
            torch.cuda.manual_seed_all(int(seed) + self.dom_id * 17)

        self.is_whatif = isinstance(wm_model, PureNeuralSCMWhatIfV92)
        self.is_cf_jepa = isinstance(wm_model, PaperAlignedCFJEPAS65)
        self.is_jepa = (wm_model is not None) and (not self.is_whatif) and (not self.is_cf_jepa)
        self.wm_raw = wm_model.eval() if wm_model is not None else None
        self.wm_readout = wm_readout.eval() if wm_readout is not None else None
        self.wm_fast = FastSparseWhatIfV92WithGraph(wm_model, use_cudagraph=use_cudagraph).to(self.dev).eval() if self.is_whatif else None
        self.graph_mode = str(graph_mode) if self.is_whatif else 'zero_graph'

        env0 = OfficialEnvS63(domain, frameskip=BLOCK_STEPS_S59)
        o0 = env0.reset(seed=0)
        env0.close()
        self.role_1 = torch.as_tensor(o0['role'], device=self.dev, dtype=torch.float32)[None]
        self.parts_1 = torch.as_tensor(o0['parts'], device=self.dev, dtype=torch.float32)[None]
        self.pmask_1 = torch.as_tensor(o0['part_mask'], device=self.dev, dtype=torch.float32)[None]
        self.obs_mask_1 = torch.as_tensor(o0['obs_mask'], device=self.dev, dtype=torch.float32)[None]
        self.attr_1, self.valid_1 = extract_attr_s57(dict(role=self.role_1, parts=self.parts_1, part_mask=self.pmask_1))
        r_ee = self.role_1[..., 1] > 0.5
        r_pro = self.role_1[..., 3] > 0.5
        no_self = ~torch.eye(N_SLOTS_S57, device=self.dev, dtype=torch.bool).unsqueeze(0)
        self.m_kin_1 = (((r_ee.unsqueeze(-1) & r_pro.unsqueeze(-2)) | (r_pro.unsqueeze(-1) & r_ee.unsqueeze(-2)) | (r_ee.unsqueeze(-1) & r_ee.unsqueeze(-2))) & no_self).float()
        self.dom_t_1 = torch.tensor([self.dom_id], device=self.dev, dtype=torch.long)

        self.local_masks = build_local_credit_masks(domain, self.dev, block_steps=BLOCK_STEPS_S59)  # (C, D_a)
        self.n_local_parts = int(self.local_masks.size(0))

        dummy_s = build_goal_state_features_torch(
            domain,
            torch.zeros((1, N_SLOTS_S57, STATE_DIM_S57), device=self.dev),
            torch.zeros((1, PROPRIO_DIM_S57), device=self.dev),
            torch.zeros((1, 2, 9), device=self.dev),
        )
        self.state_dim = int(dummy_s.shape[-1])
        self.ac = DirectedGraphTwoStageActorCriticS65D(
            domain, self.state_dim, self.act_blk_dim, hidden=160, q_hidden=320, graph_mode=self.graph_mode,
        ).to(self.dev)
        self.ac_targ = copy.deepcopy(self.ac).eval()
        for p in self.ac_targ.parameters():
            p.requires_grad_(False)

        self._actor_params = self.ac.actor_parameters()
        self._critic_params = self.ac.critic_parameters()
        assert len(set(id(p) for p in self._actor_params) & set(id(p) for p in self._critic_params)) == 0

        self.opt_actor = torch.optim.AdamW(self._actor_params, lr=lr, weight_decay=1e-4)
        self.opt_critic = torch.optim.AdamW(self._critic_params, lr=lr, weight_decay=1e-4)
        self.alpha_ent = 0.03
        self.r_scale = 1.0
        self.online_buf = HERReplayBufferS65D(domain, max_episodes=1024)
        self.offline_buf = HERReplayBufferS65D(domain, max_episodes=4096)
        # Live exact budget counters across all arms (fixes P0-10)
        self.budget_counters = dict(
            offline_actor_updates=0,
            offline_critic_updates=0,
            online_actor_updates=0,
            online_critic_updates=0,
            online_cf_actor_updates=0,
            online_real_actor_updates=0,
            online_mppi_expl_blocks=0,
            online_native_steps_collected=0,
            cf_candidate_rollouts_total=0,
        )

    def _pack_graph_ctx(
        self, x, pro, goal_blocks, z_kin=None, z_con=None, prior_g=None, dyn_g=None, m_kin=None,
    ) -> dict:
        b = x.size(0)
        dev, dt = x.device, x.dtype
        return dict(
            x=x,
            pro=pro,
            goal_blocks=goal_blocks,
            attr=self.attr_1.expand(b, -1, -1),
            valid=self.valid_1.expand(b, -1),
            z_kin=torch.zeros((b, N_SLOTS_S57, 24), device=dev, dtype=dt) if z_kin is None else z_kin.float(),
            z_con=torch.zeros((b, N_SLOTS_S57, 24), device=dev, dtype=dt) if z_con is None else z_con.float(),
            prior_g=torch.zeros((b, N_SLOTS_S57, N_SLOTS_S57), device=dev, dtype=dt) if prior_g is None else prior_g.float(),
            dyn_g=torch.zeros((b, N_SLOTS_S57, N_SLOTS_S57), device=dev, dtype=dt) if dyn_g is None else dyn_g.float(),
            m_kin=self.m_kin_1.expand(b, -1, -1) if m_kin is None else m_kin.float(),
        )

    @torch.no_grad()
    def _abduct_and_graph_ctx(self, x, pro, goal_blocks, ent_hist, pro_hist, act_hist_node, hist_valid):
        """Abduct exogenous latents and query baseline dynamic directed graph `A_t^{dyn,0} = E_hat(s_t, A^0; xi_t)`."""
        b = x.size(0)
        if not self.is_whatif:
            return None, self._pack_graph_ctx(x, pro, goal_blocks)

        attr = self.attr_1.expand(b, -1, -1)
        valid = self.valid_1.expand(b, -1)
        dom = self.dom_t_1.expand(b)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.dev.type == 'cuda')):
            cache = self.wm_fast.abduct_cached(
                ent_hist, pro_hist, act_hist_node, attr, valid, dom, prev_mem=None, hist_valid=hist_valid,
            )

        if self.graph_mode == 'full_directed':
            # Evaluate single semantic physical hold block `A^0(x_t)` to read live dynamic directed topology!
            a0_blk = semantic_hold_action_block_torch(self.domain, x)  # (B, 5, adim)
            a0_np = a0_blk[:, None, None].detach().cpu().numpy()       # (B, 1, 1, 5, adim)
            a0_node = torch.from_numpy(block_raw_to_pure_graph_node_action(self.domain, a0_np)).to(self.dev, dtype=torch.float32)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.dev.type == 'cuda')):
                ro0 = self.wm_fast.rollout_from_cache(x, pro, a0_node, attr, valid, dom, cache, gate_soft=0.25)
            dyn_g = ro0['e_prob_max'][:, 0, 0].float()
        else:
            dyn_g = torch.zeros((b, N_SLOTS_S57, N_SLOTS_S57), device=self.dev, dtype=torch.float32)

        g_ctx = self._pack_graph_ctx(
            x, pro, goal_blocks,
            z_kin=cache['z_kin'], z_con=cache['z_con'],
            prior_g=cache['prior_g'], dyn_g=dyn_g, m_kin=cache['m_kin'],
        )
        return cache, g_ctx

    @torch.no_grad()
    def _wm_rollout_blocks(self, b_dict, cache, a_blocks_raw_bkh: torch.Tensor):
        """Roll out `(B, K, H, 5, adim)` returning `(pose, proprio, dyn_g_seq)`."""
        b, k, h_len = a_blocks_raw_bkh.shape[:3]
        if self.is_whatif:
            a_np = a_blocks_raw_bkh.detach().cpu().numpy()
            a_node = torch.from_numpy(block_raw_to_pure_graph_node_action(self.domain, a_np)).to(self.dev, dtype=torch.float32)
            attr = self.attr_1.expand(b, -1, -1)
            valid = self.valid_1.expand(b, -1)
            dom = self.dom_t_1.expand(b)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.dev.type == 'cuda')):
                out = self.wm_fast.rollout_from_cache(
                    b_dict['x'], b_dict['pro'], a_node, attr, valid, dom, cache, gate_soft=0.25,
                )
            return out['pose'].float(), out['proprio'].float(), out['e_prob_max'].float()

        a_pad_np, _ = pad_act_block_s57(a_blocks_raw_bkh.detach().cpu().numpy(), self.adim, flat=False)
        a_pad = torch.from_numpy(a_pad_np).to(self.dev, dtype=torch.float32)
        om = self.obs_mask_1.expand(b, -1)
        dom = self.dom_t_1.expand(b)
        zero_g = torch.zeros((b, k, h_len, N_SLOTS_S57, N_SLOTS_S57), device=self.dev, dtype=torch.float32)
        if self.is_jepa:
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.dev.type == 'cuda')):
                dec = decode_jepa_rollout_s65(
                    self.wm_raw, self.wm_readout, b_dict['obs_hist'], b_dict['act_hist_raw'],
                    a_pad, om, dom, hist_valid=b_dict['hist_valid'],
                )
            x_seq, pro_seq = official_obs_to_pure_graph_torch_s59(self.domain, dec['obs_seq'].float())
            return x_seq, pro_seq, zero_g

        if self.is_cf_jepa:
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.dev.type == 'cuda')):
                out = self.wm_raw.rollout_cf(
                    b_dict['obs_hist'], b_dict['act_hist_raw'], a_pad, om, dom,
                    hist_valid=b_dict['hist_valid'], mode='prospective',
                )
            x_seq, pro_seq = official_obs_to_pure_graph_torch_s59(self.domain, out['obs_seq'].float())
            return x_seq, pro_seq, zero_g

        raise RuntimeError(f'No world model attached to arm {self.arm_name}')

    @torch.no_grad()
    def _sample_real_batch(self, bs: int, her_ratio: float = 0.80):
        if len(self.online_buf) < 32:
            if len(self.offline_buf) > 0:
                return self.offline_buf.sample_batch(bs, her_ratio=max(her_ratio, 0.90), device=self.dev, rng=self.rng)
            return self.online_buf.sample_batch(bs, her_ratio=her_ratio, device=self.dev, rng=self.rng)
        if len(self.offline_buf) == 0:
            return self.online_buf.sample_batch(bs, her_ratio=her_ratio, device=self.dev, rng=self.rng)
        n_on = int(round(0.75 * bs))
        n_off = bs - n_on
        b1 = self.online_buf.sample_batch(n_on, her_ratio=her_ratio, device=self.dev, rng=self.rng)
        b2 = self.offline_buf.sample_batch(n_off, her_ratio=0.90, device=self.dev, rng=self.rng)
        return {k: torch.cat([b1[k], b2[k]], dim=0) for k in b1.keys()}

    def _critic_update(self, g_ctx, s_feat, a_blk, r, done, g_ctx_n, sn_feat, det_next: bool = False):
        r_norm = (r / max(0.5, self.r_scale)).clamp(-10.0, 10.0)
        with torch.no_grad():
            a0_n = semantic_hold_action_block_torch(self.domain, g_ctx_n['x']).reshape(g_ctx_n['x'].size(0), self.act_blk_dim)
            v_next = self.ac.exact_intent_value_and_actor_obj(
                g_ctx_n, sn_feat, a0_n, alpha_ent=self.alpha_ent,
                deterministic=det_next, critic_module=self.ac_targ,
            )
            y = r_norm + (1.0 - done) * self.gamma * v_next
        q1, q2 = self.ac.q_values(g_ctx, s_feat, a_blk)
        loss_q = F.smooth_l1_loss(q1, y) + F.smooth_l1_loss(q2, y)
        self.opt_critic.zero_grad(set_to_none=True)
        loss_q.backward()
        torch.nn.utils.clip_grad_norm_(self._critic_params, 5.0)
        self.opt_critic.step()
        with torch.no_grad():
            for p, pt in zip(self.ac.parameters(), self.ac_targ.parameters()):
                pt.data.mul_(0.99).add_(p.data, alpha=0.01)
        return float(loss_q.item())

    def _infer_offline_intent(self, g_ctx, s_feat, a0_flat, a_beh):
        """Infer discrete intent for offline AWR behavior actions: hold if close to A^0, else best-matching active intent."""
        b = a_beh.size(0)
        is_hold = ((a_beh - a0_flat).abs().amax(dim=-1) < 0.04)
        _, mu_all, _ = self.ac._actor_dist_params(g_ctx, s_feat, a0_flat, allow_hold=True)
        act_slots = self.ac.active_intent_slots
        mu_act = torch.tanh(mu_all[:, act_slots])  # (B, M_a, D_a)
        err = (mu_act - a_beh.unsqueeze(1)).pow(2).mean(dim=-1)  # (B, M_a)
        best_local = err.argmin(dim=-1)
        slot_t = torch.tensor(act_slots, device=a_beh.device, dtype=torch.long)
        o_best = slot_t[best_local]
        return torch.where(is_hold, torch.full_like(o_best, HOLD_INTENT_IDX_S65D), o_best)

    def _awr_offline_actor_update(self, g_ctx, s_feat, a_beh):
        """Offline warmstart AWR update over the 2-stage intent + continuous policy (anchored at semantic A^0)."""
        b = a_beh.size(0)
        a0_flat = semantic_hold_action_block_torch(self.domain, g_ctx['x']).reshape(b, self.act_blk_dim)
        with torch.no_grad():
            v_pi = self.ac.exact_intent_value_and_actor_obj(
                g_ctx, s_feat, a0_flat, alpha_ent=0.0, deterministic=True, critic_module=self.ac_targ,
            )
            q_beh = torch.minimum(*self.ac_targ.q_values(g_ctx, s_feat, a_beh))
            adv = (q_beh - v_pi).clamp(-5.0, 5.0)
            w_awr = torch.exp(2.0 * adv).clamp(0.05, 10.0).squeeze(-1)  # (B,)
            o_beh = self._infer_offline_intent(g_ctx, s_feat, a0_flat, a_beh)

        intent_logits, mu_all, _ = self.ac._actor_dist_params(g_ctx, s_feat, a0_flat, allow_hold=True)
        cat = Categorical(logits=intent_logits)
        loss_o = -(w_awr * cat.log_prob(o_beh)).mean()
        is_act = (o_beh < HOLD_INTENT_IDX_S65D)
        if is_act.any():
            ar = torch.arange(b, device=self.dev)[is_act]
            a_pred = torch.tanh(mu_all[ar, o_beh[is_act]])
            loss_c = (w_awr[is_act] * (a_pred - a_beh[is_act]).pow(2).mean(dim=-1)).mean()
        else:
            loss_c = intent_logits.new_zeros(())
        loss_pi = loss_c + 0.25 * loss_o
        self.opt_actor.zero_grad(set_to_none=True)
        loss_pi.backward()
        torch.nn.utils.clip_grad_norm_(self._actor_params, 2.0)
        self.opt_actor.step()
        return float(loss_pi.item())

    def _real_actor_grounding_update(self, g_ctx, s_feat):
        """Term 2 (Real-Experience Grounding): exact intent-marginalized actor update with critic params FROZEN."""
        b = s_feat.size(0)
        a0_flat = semantic_hold_action_block_torch(self.domain, g_ctx['x']).reshape(b, self.act_blk_dim)
        for p in self._critic_params:
            p.requires_grad_(False)
        try:
            v_obj = self.ac.exact_intent_value_and_actor_obj(
                g_ctx, s_feat, a0_flat, alpha_ent=self.alpha_ent, deterministic=False, critic_module=self.ac,
            )
            loss_pi = -v_obj.mean()
            self.opt_actor.zero_grad(set_to_none=True)
            loss_pi.backward()
            torch.nn.utils.clip_grad_norm_(self._actor_params, 2.0)
            self.opt_actor.step()
        finally:
            for p in self._critic_params:
                p.requires_grad_(True)
        return float(loss_pi.item())

    @torch.no_grad()
    def _eval_cf_candidates_q(self, b_cf, cache, a_cands_bk: torch.Tensor):
        """Evaluate `(B, K, D_a)` candidates under shared abducted world `xi_t` with UNIFIED next-state
        decision-time graph semantics `G_{t+1}^k = abduct_and_graph_ctx(shifted_hist_1, A^0(x1^k))` (fixes P0-01)."""
        bs, k_cnt = a_cands_bk.shape[:2]
        self.budget_counters['cf_candidate_rollouts_total'] += int(bs * k_cnt)
        a_bkh = a_cands_bk.reshape(bs, k_cnt, 1, BLOCK_STEPS_S59, self.adim)
        x1_seq, p1_seq, _ = self._wm_rollout_blocks(b_cf, cache, a_bkh)
        x1 = x1_seq[:, :, 0]
        p1 = p1_seq[:, :, 0]

        x0_e = b_cf['x'][:, None].expand(bs, k_cnt, N_SLOTS_S57, STATE_DIM_S57)
        p0_e = b_cf['pro'][:, None].expand(bs, k_cnt, PROPRIO_DIM_S57)
        gb_e = b_cf['goal_blocks'][:, None].expand(bs, k_cnt, 2, 9)

        r0, d0 = official_block_reward_and_done_s62_torch(
            self.domain,
            x0_e.reshape(-1, N_SLOTS_S57, STATE_DIM_S57),
            x1.reshape(-1, N_SLOTS_S57, STATE_DIM_S57),
            gb_e.reshape(-1, 2, 9),
            prev_pro=p0_e.reshape(-1, PROPRIO_DIM_S57),
            cur_pro=p1.reshape(-1, PROPRIO_DIM_S57),
        )
        r0 = r0.reshape(bs, k_cnt)
        d0 = d0.reshape(bs, k_cnt)

        x1_flat = x1.reshape(-1, N_SLOTS_S57, STATE_DIM_S57)
        p1_flat = p1.reshape(-1, PROPRIO_DIM_S57)
        gb_flat = gb_e.reshape(-1, 2, 9)
        s1_feat = build_goal_state_features_torch(self.domain, x1_flat, p1_flat, gb_flat)

        # FIXED P0-01: shift imagined 3-frame history by 1 block and call the EXACT SAME `_abduct_and_graph_ctx`
        # used on real states so Real TD, Simulated Dyna TD, and MPPI share 100% identical graph semantics!
        if self.is_whatif:
            a_np = a_bkh[:, :, 0].detach().cpu().numpy()  # (B, K, 5, adim)
            a_node_bk = torch.from_numpy(
                block_raw_to_pure_graph_node_action(self.domain, a_np),
            ).to(self.dev, dtype=torch.float32).reshape(bs * k_cnt, BLOCK_STEPS_S59, N_SLOTS_S57, ACT_DIM_NODE_S57)
            eh_e = b_cf['ent_hist'][:, None].expand(bs, k_cnt, 3, N_SLOTS_S57, STATE_DIM_S57).reshape(bs * k_cnt, 3, N_SLOTS_S57, STATE_DIM_S57)
            ph_e = b_cf['pro_hist'][:, None].expand(bs, k_cnt, 3, PROPRIO_DIM_S57).reshape(bs * k_cnt, 3, PROPRIO_DIM_S57)
            ahn_e = b_cf['act_hist_node'][:, None].expand(bs, k_cnt, 2, BLOCK_STEPS_S59, N_SLOTS_S57, ACT_DIM_NODE_S57).reshape(
                bs * k_cnt, 2, BLOCK_STEPS_S59, N_SLOTS_S57, ACT_DIM_NODE_S57,
            )
            hv_e = b_cf['hist_valid'][:, None].expand(bs, k_cnt, 3).reshape(bs * k_cnt, 3)

            eh1 = torch.cat([eh_e[:, 1:], x1_flat.unsqueeze(1)], dim=1)
            ph1 = torch.cat([ph_e[:, 1:], p1_flat.unsqueeze(1)], dim=1)
            ahn1 = torch.cat([ahn_e[:, 1:], a_node_bk.unsqueeze(1)], dim=1)
            hv1 = torch.cat([hv_e[:, 1:], torch.ones((bs * k_cnt, 1), device=self.dev, dtype=hv_e.dtype)], dim=1)
            _, g1_ctx = self._abduct_and_graph_ctx(x1_flat, p1_flat, gb_flat, eh1, ph1, ahn1, hv1)
        else:
            g1_ctx = self._pack_graph_ctx(x1_flat, p1_flat, gb_flat)

        a0_1 = semantic_hold_action_block_torch(self.domain, x1_flat).reshape(bs * k_cnt, self.act_blk_dim)
        v1 = self.ac.exact_intent_value_and_actor_obj(
            g1_ctx, s1_feat, a0_1, alpha_ent=0.0, deterministic=True, critic_module=self.ac_targ,
        ).reshape(bs, k_cnt)

        r0_n = (r0 / max(0.5, self.r_scale)).clamp(-10.0, 10.0)
        q_cf = r0_n + (1.0 - d0) * self.gamma * v1
        g1_bk = {k: v.reshape(bs, k_cnt, *v.shape[1:]) for k, v in g1_ctx.items()}
        return q_cf, r0, d0, g1_bk, s1_feat.reshape(bs, k_cnt, -1)

    def _cf_cappo_simple_update(self, b_cf: dict):
        """Term 1 (Clean Two-Stage `simple` Decoupled Boltzmann CF M-Step with `A^0` & Local Credit; 1 actor update/step)."""
        bs = b_cf['x'].size(0)
        ar = torch.arange(bs, device=self.dev)
        with torch.no_grad():
            cache, g_ctx = self._abduct_and_graph_ctx(
                b_cf['x'], b_cf['pro'], b_cf['goal_blocks'],
                b_cf['ent_hist'], b_cf['pro_hist'], b_cf['act_hist_node'], b_cf['hist_valid'],
            )
            s_feat = build_goal_state_features_torch(self.domain, b_cf['x'], b_cf['pro'], b_cf['goal_blocks'])
            a0_flat = semantic_hold_action_block_torch(self.domain, b_cf['x']).reshape(bs, self.act_blk_dim)

            # 1. Construct candidate pool:
            #    k=0: explicit semantic physical reference `(o_hold, A^0)`
            #    k=1..K_on: active on-policy two-stage samples `(o_on, A_on) ~ pi(. | s, g, G)` (allow_hold=False)
            #    k=K_on+1..K_on+K_wide: wide-intent exploration covering all active physical entity slots
            o_hold = torch.full((bs, 1), HOLD_INTENT_IDX_S65D, device=self.dev, dtype=torch.long)
            a_hold = a0_flat.unsqueeze(1)

            o_on, a_on, _, _, _, _ = self.ac.sample_two_stage(
                g_ctx, s_feat, a0_flat, k=self.k_on, deterministic=False, allow_hold=False,
            )

            _, mu_all, _ = self.ac._actor_dist_params(g_ctx, s_feat, a0_flat, allow_hold=False)
            act_slots_t = torch.tensor(self.ac.active_intent_slots, device=self.dev, dtype=torch.long)
            o_w_idx = torch.randint(0, len(self.ac.active_intent_slots), (bs, self.k_wide), device=self.dev)
            o_wide = act_slots_t[o_w_idx]
            row_w = ar.unsqueeze(1).expand(bs, self.k_wide)
            mu_w = torch.tanh(mu_all[row_w, o_wide])
            noise_w = sample_beta_colored_noise(
                bs, self.k_wide, BLOCK_STEPS_S59, self.adim, beta=1.5, device=self.dev,
            ).reshape(bs, self.k_wide, self.act_blk_dim)
            a_wide = (mu_w + 0.55 * noise_w).clamp(-0.995, 0.995)

            o_base = torch.cat([o_hold, o_on, o_wide], dim=1)
            a_base = torch.cat([a_hold, a_on, a_wide], dim=1)

            # 2. Shared-context parallel rollout of ALL base candidates (including k=0 hold A^0!)
            q_base, r0_b, d0_b, g1_b, s1_b = self._eval_cf_candidates_q(b_cf, cache, a_base)

            # 3. Local Counterfactual Credit Assignment on top active candidate A* (when `use_a0_credit=True`)
            k_base = a_base.size(1)
            if self.use_a0_credit:
                best_act_rel = q_base[:, 1:].argmax(dim=-1)
                best_act_idx = best_act_rel + 1
                a_star = a_base[ar, best_act_idx]
                o_star = o_base[ar, best_act_idx]
                q_star = q_base[ar, best_act_idx]

                # Construct `C` locally ablated blocks `A^{\c}` replacing component `c` with `A^0_c`
                c_masks = self.local_masks
                a_abl = (
                    a_star.unsqueeze(1) * (1.0 - c_masks.unsqueeze(0))
                    + a0_flat.unsqueeze(1) * c_masks.unsqueeze(0)
                )
                q_abl, _, _, _, _ = self._eval_cf_candidates_q(b_cf, cache, a_abl)
                alpha_loc = q_star.unsqueeze(1) - q_abl  # (B, C)

                # Counterfactually pruned candidate `A^prune`: strictly masked by `do_prune` (fixes P0-04!)
                harmful_c = (alpha_loc < -1e-4)
                has_pos_c = (alpha_loc > 1e-4).any(dim=-1)
                do_prune = harmful_c.any(dim=-1) & has_pos_c  # (B,)
                prune_coord_mask = torch.einsum('bc,cd->bd', harmful_c.float(), c_masks).clamp(0.0, 1.0)
                a_prune_raw = a_star * (1.0 - prune_coord_mask) + a0_flat * prune_coord_mask
                a_prune = torch.where(do_prune.unsqueeze(-1), a_prune_raw, a_star)
                q_pr, r0_pr, d0_pr, g1_pr, s1_pr = self._eval_cf_candidates_q(
                    b_cf, cache, a_prune.unsqueeze(1),
                )

                o_all = torch.cat([o_base, o_star.unsqueeze(1)], dim=1)
                a_all = torch.cat([a_base, a_prune.unsqueeze(1)], dim=1)
                q_all = torch.cat([q_base, q_pr], dim=1)
                r0_all = torch.cat([r0_b, r0_pr], dim=1)
                d0_all = torch.cat([d0_b, d0_pr], dim=1)
                g1_all = {k: torch.cat([g1_b[k], g1_pr[k]], dim=1) for k in g1_b.keys()}
                s1_all = torch.cat([s1_b, s1_pr], dim=1)
                # FIXED P0-04: valid candidate mask is 0.0 on the pruned slot whenever `do_prune=False`!
                cand_valid = torch.cat([
                    torch.ones((bs, k_base), device=self.dev, dtype=q_all.dtype),
                    do_prune.to(q_all.dtype).unsqueeze(1),
                ], dim=1)

                # Reference-anchored counterfactual advantage Delta_k = Q(A^k) - Q(A^0); RMS strictly over valid candidates!
                delta_q = (q_all - q_all[:, 0:1]) * cand_valid
                sigma_d = (
                    (delta_q.pow(2) * cand_valid).sum(dim=-1, keepdim=True)
                    / cand_valid.sum(dim=-1, keepdim=True).clamp_min(1.0)
                ).sqrt().clamp_min(0.05)
                adv_norm = (delta_q / sigma_d).clamp(-4.0, 4.0)

                # Mean-1 local component credit weights `u_tilde_c` on A* (1.0 on other candidates)
                loc_norm = (alpha_loc / sigma_d).clamp(-3.0, 3.0)
                u_part = (loc_norm / self.tau_loc).softmax(dim=-1) * float(self.n_local_parts)
                u_coord_star = torch.einsum('bc,cd->bd', u_part, c_masks)
                u_coord_all = torch.ones_like(a_all)
                u_coord_all[ar, best_act_idx] = u_coord_star
            else:
                # Controlled ablation (`use_a0_credit=False`): removes reference-anchored advantage & local credit/pruning
                # (uses LOO baseline across candidates including hold, uniform local weights).
                o_all, a_all, q_all = o_base, a_base, q_base
                r0_all, d0_all, g1_all, s1_all = r0_b, d0_b, g1_b, s1_b
                cand_valid = torch.ones((bs, k_base), device=self.dev, dtype=q_all.dtype)
                q_loo = (q_all.sum(dim=-1, keepdim=True) - q_all) / float(max(1, k_base - 1))
                adv_raw = q_all - q_loo
                adv_norm = (adv_raw / adv_raw.std(dim=-1, keepdim=True).clamp_min(0.05)).clamp(-4.0, 4.0)
                u_coord_all = torch.ones_like(a_all)

            # FIXED P0-04: mask invalid unpruned duplicate slot BEFORE softmax so it receives EXACT 0.0 weight!
            w_intent = (adv_norm / self.tau_boltz).masked_fill(cand_valid < 0.5, -1e9).softmax(dim=-1)
            w_act = (adv_norm[:, 1:] / self.tau_boltz).masked_fill(cand_valid[:, 1:] < 0.5, -1e9).softmax(dim=-1)

            # Pack CF Dyna transitions (best + random strictly from valid candidates!) with UNIFIED next-state `g1_all`!
            best_idx = q_all.masked_fill(cand_valid < 0.5, -1e9).argmax(dim=-1)
            rand_idx = torch.multinomial(cand_valid, 1).squeeze(-1)
            dyn_gctx = {k: torch.cat([v, v], dim=0) for k, v in g_ctx.items()}
            dyn_gctx_n = {k: torch.cat([v[ar, best_idx], v[ar, rand_idx]], dim=0) for k, v in g1_all.items()}
            dyn_s = torch.cat([s_feat, s_feat], dim=0)
            dyn_a = torch.cat([a_all[ar, best_idx], a_all[ar, rand_idx]], dim=0)
            dyn_r = torch.cat([r0_all[ar, best_idx], r0_all[ar, rand_idx]], dim=0).unsqueeze(-1)
            dyn_d = torch.cat([d0_all[ar, best_idx], d0_all[ar, rand_idx]], dim=0).unsqueeze(-1)
            dyn_sn = torch.cat([s1_all[ar, best_idx], s1_all[ar, rand_idx]], dim=0)

        # 4. Clean Decoupled Factorized Boltzmann M-Step (EXACTLY 1 actor step to match SAC-HER budget 1:1; fixes P0-10!)
        lp_int, lp_coord, ent_int, ent_cont = self.ac.evaluate_two_stage_split(
            g_ctx, s_feat, a0_flat, o_all, a_all,
        )
        loss_intent = -(w_intent * lp_int).sum(dim=-1).mean()
        lp_cont_loc = (u_coord_all[:, 1:] * lp_coord[:, 1:]).sum(dim=-1)
        loss_cont = -(w_act * lp_cont_loc).sum(dim=-1).mean()
        ent_act_mean = (ent_cont[:, 1:] * cand_valid[:, 1:]).sum() / cand_valid[:, 1:].sum().clamp_min(1.0)
        ent_bonus = ent_int.mean() + 0.05 * ent_act_mean
        loss_pi = loss_intent + loss_cont - (0.015 * self.alpha_ent) * ent_bonus

        self.opt_actor.zero_grad(set_to_none=True)
        loss_pi.backward()
        torch.nn.utils.clip_grad_norm_(self._actor_params, 2.0)
        self.opt_actor.step()
        self.budget_counters['online_actor_updates'] += 1
        self.budget_counters['online_cf_actor_updates'] += 1

        return dict(
            g_ctx=dyn_gctx, s=dyn_s, a=dyn_a, r=dyn_r, d=dyn_d, g_ctx_n=dyn_gctx_n, sn=dyn_sn,
            last_w_intent=w_intent.detach(), last_w_act=w_act.detach(), last_cand_valid=cand_valid.detach(),
        )

    @staticmethod
    def _cat_graph_ctx(g1: dict, g2: dict) -> dict:
        return {k: torch.cat([g1[k], g2[k]], dim=0) for k in g1.keys()}

    def pretrain_offline(self, n_steps: int = 600, bs: int = 128):
        if len(self.offline_buf) == 0:
            return
        all_r = np.concatenate([ep['r'] for ep in self.offline_buf.episodes[:256]])
        self.r_scale = float(max(0.5, np.std(all_r) + 0.25 * np.mean(np.abs(all_r))))
        for _ in range(int(n_steps)):
            b_real = self._sample_real_batch(bs, her_ratio=0.95)
            with torch.no_grad():
                _, g_r = self._abduct_and_graph_ctx(
                    b_real['x'], b_real['pro'], b_real['goal_blocks'],
                    b_real['ent_hist'], b_real['pro_hist'], b_real['act_hist_node'], b_real['hist_valid'],
                )
                _, g_rn = self._abduct_and_graph_ctx(
                    b_real['x_next'], b_real['pro_next'], b_real['goal_blocks'],
                    b_real['ent_hist_next'], b_real['pro_hist_next'], b_real['act_hist_node_next'], b_real['hist_valid_next'],
                )
                s_r = build_goal_state_features_torch(self.domain, b_real['x'], b_real['pro'], b_real['goal_blocks'])
                sn_r = build_goal_state_features_torch(self.domain, b_real['x_next'], b_real['pro_next'], b_real['goal_blocks'])
            a_r = b_real['a'].reshape(b_real['a'].size(0), self.act_blk_dim)
            self._critic_update(g_r, s_r, a_r, b_real['r'], b_real['done'], g_rn, sn_r, det_next=True)
            self._awr_offline_actor_update(g_r, s_r, a_r)
            self.budget_counters['offline_critic_updates'] += 1
            self.budget_counters['offline_actor_updates'] += 1

    def train_step(self, step_idx: int):
        bs = 128
        her_r = 0.80
        if self.wm_raw is not None and (step_idx % 2 == 1):
            b_real = self._sample_real_batch(bs // 2, her_ratio=her_r)
            b_cf = self._sample_real_batch(32, her_ratio=0.50)
            with torch.no_grad():
                _, g_r = self._abduct_and_graph_ctx(
                    b_real['x'], b_real['pro'], b_real['goal_blocks'],
                    b_real['ent_hist'], b_real['pro_hist'], b_real['act_hist_node'], b_real['hist_valid'],
                )
                _, g_rn = self._abduct_and_graph_ctx(
                    b_real['x_next'], b_real['pro_next'], b_real['goal_blocks'],
                    b_real['ent_hist_next'], b_real['pro_hist_next'], b_real['act_hist_node_next'], b_real['hist_valid_next'],
                )
                s_r = build_goal_state_features_torch(self.domain, b_real['x'], b_real['pro'], b_real['goal_blocks'])
                sn_r = build_goal_state_features_torch(self.domain, b_real['x_next'], b_real['pro_next'], b_real['goal_blocks'])
            dyn = self._cf_cappo_simple_update(b_cf)
            g_all = self._cat_graph_ctx(g_r, dyn['g_ctx'])
            gn_all = self._cat_graph_ctx(g_rn, dyn['g_ctx_n'])
            s_all = torch.cat([s_r, dyn['s']], dim=0)
            sn_all = torch.cat([sn_r, dyn['sn']], dim=0)
            a_all = torch.cat([b_real['a'].reshape(b_real['a'].size(0), self.act_blk_dim), dyn['a']], dim=0)
            r_all = torch.cat([b_real['r'], dyn['r']], dim=0)
            d_all = torch.cat([b_real['done'], dyn['d']], dim=0)
            lq = self._critic_update(g_all, s_all, a_all, r_all, d_all, gn_all, sn_all, det_next=False)
            self.budget_counters['online_critic_updates'] += 1
            return lq, 0.0

        b_real = self._sample_real_batch(bs, her_ratio=her_r)
        with torch.no_grad():
            _, g_r = self._abduct_and_graph_ctx(
                b_real['x'], b_real['pro'], b_real['goal_blocks'],
                b_real['ent_hist'], b_real['pro_hist'], b_real['act_hist_node'], b_real['hist_valid'],
            )
            _, g_rn = self._abduct_and_graph_ctx(
                b_real['x_next'], b_real['pro_next'], b_real['goal_blocks'],
                b_real['ent_hist_next'], b_real['pro_hist_next'], b_real['act_hist_node_next'], b_real['hist_valid_next'],
            )
            s_r = build_goal_state_features_torch(self.domain, b_real['x'], b_real['pro'], b_real['goal_blocks'])
            sn_r = build_goal_state_features_torch(self.domain, b_real['x_next'], b_real['pro_next'], b_real['goal_blocks'])
        a_r = b_real['a'].reshape(b_real['a'].size(0), self.act_blk_dim)
        lq = self._critic_update(g_r, s_r, a_r, b_real['r'], b_real['done'], g_rn, sn_r, det_next=False)
        lp = self._real_actor_grounding_update(g_r, s_r)
        self.budget_counters['online_critic_updates'] += 1
        self.budget_counters['online_actor_updates'] += 1
        self.budget_counters['online_real_actor_updates'] += 1
        return lq, lp

    @torch.no_grad()
    def act_pure_policy(self, obs_d: dict, goal_blocks_override=None, deterministic: bool = True, return_meta: bool = False):
        x = torch.as_tensor(obs_d['x'], device=self.dev, dtype=torch.float32)[None]
        pro = torch.as_tensor(obs_d['proprio'], device=self.dev, dtype=torch.float32)[None]
        gb_src = goal_blocks_override if goal_blocks_override is not None else obs_d['goal_blocks']
        gb = torch.as_tensor(gb_src, device=self.dev, dtype=torch.float32)[None]
        eh = torch.as_tensor(obs_d['ent_hist'], device=self.dev, dtype=torch.float32)[None]
        ph = torch.as_tensor(obs_d['pro_hist'], device=self.dev, dtype=torch.float32)[None]
        ahn = torch.as_tensor(obs_d['act_hist_node'], device=self.dev, dtype=torch.float32)[None]
        hv = torch.as_tensor(obs_d['hist_valid'], device=self.dev, dtype=torch.float32)[None]
        _, g_ctx = self._abduct_and_graph_ctx(x, pro, gb, eh, ph, ahn, hv)
        s = build_goal_state_features_torch(self.domain, x, pro, gb)
        a0_flat = semantic_hold_action_block_torch(self.domain, x).reshape(1, self.act_blk_dim)
        o_idx, a_flat, _, _, _, logits = self.ac.sample_two_stage(
            g_ctx, s, a0_flat, k=1, deterministic=deterministic, allow_hold=True,
        )
        a_np = a_flat[0, 0].reshape(BLOCK_STEPS_S59, self.adim).cpu().numpy().astype(np.float32)
        if not return_meta:
            return a_np
        valid_o = list(self.ac.active_intent_slots) + [HOLD_INTENT_IDX_S65D]
        ent_o = float(Categorical(logits=logits[:, valid_o]).entropy().item())
        return a_np, dict(intent=int(o_idx[0, 0].item()), is_hold=bool(int(o_idx[0, 0].item()) == HOLD_INTENT_IDX_S65D), intent_ent=ent_o)

    @torch.no_grad()
    def act_graph_cf_mppi(
        self,
        obs_d: dict,
        goal_blocks_override=None,
        horizon: int = 3,
        num_samples: int = 128,
        num_elites: int = 16,
        num_iters: int = 4,
        return_meta: bool = False,
    ):
        """Test-time Two-Stage Graph-Conditioned CF-MPPI:
          - Explicitly injects semantic physical reference `A^0(x_t)` as candidate 0.
          - Warm-starts from multi-intent two-stage policy proposals.
          - Passes BOTH `prev_pro` and `cur_pro` into `official_block_reward_and_done_s62_torch` at every horizon step.
          - Feeds UPDATED terminal dynamic directed graph `G_{t+H}` into terminal value `V(s_{t+H}, g, G_{t+H})`.
        """
        if self.wm_raw is None:
            return self.act_pure_policy(obs_d, goal_blocks_override=goal_blocks_override, deterministic=True, return_meta=return_meta)

        x0 = torch.as_tensor(obs_d['x'], device=self.dev, dtype=torch.float32)[None]
        p0 = torch.as_tensor(obs_d['proprio'], device=self.dev, dtype=torch.float32)[None]
        gb_src = goal_blocks_override if goal_blocks_override is not None else obs_d['goal_blocks']
        gb = torch.as_tensor(gb_src, device=self.dev, dtype=torch.float32)[None]
        b_dict = dict(
            x=x0, pro=p0,
            ent_hist=torch.as_tensor(obs_d['ent_hist'], device=self.dev, dtype=torch.float32)[None],
            pro_hist=torch.as_tensor(obs_d['pro_hist'], device=self.dev, dtype=torch.float32)[None],
            act_hist_node=torch.as_tensor(obs_d['act_hist_node'], device=self.dev, dtype=torch.float32)[None],
            act_hist_raw=torch.as_tensor(obs_d['act_hist_raw'], device=self.dev, dtype=torch.float32)[None],
            obs_hist=torch.as_tensor(obs_d['obs_hist'], device=self.dev, dtype=torch.float32)[None],
            hist_valid=torch.as_tensor(obs_d['hist_valid'], device=self.dev, dtype=torch.float32)[None],
        )
        cache, g_ctx0 = self._abduct_and_graph_ctx(
            x0, p0, gb, b_dict['ent_hist'], b_dict['pro_hist'], b_dict['act_hist_node'], b_dict['hist_valid'],
        )
        s0 = build_goal_state_features_torch(self.domain, x0, p0, gb)
        a0_blk = semantic_hold_action_block_torch(self.domain, x0)  # (1, 5, adim)
        a0_flat = a0_blk.reshape(1, self.act_blk_dim)
        a0_seq = a0_blk.expand(horizon, BLOCK_STEPS_S59, self.adim).clone()

        o_det, a_det0, _, _, _, logits0 = self.ac.sample_two_stage(g_ctx0, s0, a0_flat, k=1, deterministic=True, allow_hold=True)
        mu = a_det0[0, 0].reshape(1, BLOCK_STEPS_S59, self.adim).expand(horizon, BLOCK_STEPS_S59, self.adim).clone()
        sd = torch.full_like(mu, 0.45)

        n_pi = min(32, num_samples // 4)
        best_val = -float('inf')
        best_seq = None
        found_any_finite = False
        gb_p = gb.expand(num_samples, -1, -1)

        for it in range(num_iters):
            n_g = num_samples - (n_pi if it == 0 else 0)
            noise = sample_beta_colored_noise(1, n_g, horizon * BLOCK_STEPS_S59, self.adim, beta=1.5, device=self.dev)
            a_g = (mu[None] + sd[None] * noise.reshape(n_g, horizon, BLOCK_STEPS_S59, self.adim)).clamp(-1.0, 1.0)
            a_g[0] = a0_seq.clamp(-1.0, 1.0)     # Candidate 0 is ALWAYS explicit semantic hold A^0!
            if n_g > 1:
                a_g[1] = mu.clamp(-1.0, 1.0)
            if it == 0 and n_pi > 0:
                _, a_pi0, _, _, _, _ = self.ac.sample_two_stage(g_ctx0, s0, a0_flat, k=n_pi, deterministic=False, allow_hold=True)
                a_pi = a_pi0[0].reshape(n_pi, 1, BLOCK_STEPS_S59, self.adim).expand(n_pi, horizon, BLOCK_STEPS_S59, self.adim).clone()
                if horizon > 1:
                    n_tail = sample_beta_colored_noise(1, n_pi, (horizon - 1) * BLOCK_STEPS_S59, self.adim, beta=1.5, device=self.dev)
                    a_pi[:, 1:] = (mu[None, 1:] + 0.35 * n_tail.reshape(n_pi, horizon - 1, BLOCK_STEPS_S59, self.adim)).clamp(-1.0, 1.0)
                a_cands = torch.cat([a_g[:1], a_pi, a_g[1:]], dim=0)  # index 0 remains explicit A^0!
            else:
                a_cands = a_g

            x_seq, p_seq, dg_seq = self._wm_rollout_blocks(b_dict, cache, a_cands[None])
            x_seq, p_seq, dg_seq = x_seq[0], p_seq[0], dg_seq[0]

            ret = torch.zeros((num_samples,), device=self.dev)
            alive = torch.ones((num_samples,), device=self.dev)
            x_prev = x0.expand(num_samples, -1, -1)
            p_prev = p0.expand(num_samples, -1)
            disc = 1.0
            for hi in range(horizon):
                r_h, d_h = official_block_reward_and_done_s62_torch(
                    self.domain, x_prev, x_seq[:, hi], gb_p, prev_pro=p_prev, cur_pro=p_seq[:, hi],
                )
                r_hn = (r_h / max(0.5, self.r_scale)).clamp(-10.0, 10.0)
                ret = ret + disc * alive * r_hn
                alive = alive * (1.0 - d_h)
                disc *= self.gamma
                x_prev = x_seq[:, hi]
                p_prev = p_seq[:, hi]

            # FIXED P0-01: Terminal value uses UNIFIED decision-time `_abduct_and_graph_ctx` on the exact
            # H-step shifted imagined history (identical graph semantics to Real TD & Simulated Dyna TD)!
            s_end = build_goal_state_features_torch(self.domain, x_seq[:, -1], p_seq[:, -1], gb_p)
            if self.is_whatif:
                a_np_m = a_cands.detach().cpu().numpy()  # (P, H, 5, adim)
                a_node_m = torch.from_numpy(
                    block_raw_to_pure_graph_node_action(self.domain, a_np_m),
                ).to(self.dev, dtype=torch.float32)  # (P, H, 5, 7, 10)
                eh_end = torch.cat([b_dict['ent_hist'].expand(num_samples, -1, -1, -1), x_seq], dim=1)[:, -3:]
                ph_end = torch.cat([b_dict['pro_hist'].expand(num_samples, -1, -1), p_seq], dim=1)[:, -3:]
                ahn_end = torch.cat([b_dict['act_hist_node'].expand(num_samples, -1, -1, -1, -1), a_node_m], dim=1)[:, -2:]
                hv_end = torch.cat([
                    b_dict['hist_valid'].expand(num_samples, -1),
                    torch.ones((num_samples, horizon), device=self.dev, dtype=b_dict['hist_valid'].dtype),
                ], dim=1)[:, -3:]
                _, g_end = self._abduct_and_graph_ctx(x_seq[:, -1], p_seq[:, -1], gb_p, eh_end, ph_end, ahn_end, hv_end)
            else:
                g_end = self._pack_graph_ctx(x_seq[:, -1], p_seq[:, -1], gb_p)
            a0_end = semantic_hold_action_block_torch(self.domain, x_seq[:, -1]).reshape(num_samples, self.act_blk_dim)
            v_end = self.ac.exact_intent_value_and_actor_obj(
                g_end, s_end, a0_end, alpha_ent=0.0, deterministic=True, critic_module=self.ac_targ,
            ).squeeze(-1)
            score = ret + disc * alive * v_end
            el_v, el_i, n_fin = select_finite_elites_s65d(score, num_elites, largest=True)
            if n_fin > 0:
                top_v = float(el_v[0].item())
                if (not found_any_finite) or (top_v > best_val):
                    best_val = top_v
                    best_seq = a_cands[el_i[0]].clone()
                    found_any_finite = True
                elites = a_cands[el_i]
                tau = max(1e-3, float(el_v.std(unbiased=False).item()) if int(el_v.numel()) > 1 else 1e-3)
                w = ((el_v - el_v.max()) / tau).softmax(dim=0)
                n_mu = (w[:, None, None, None] * elites).sum(dim=0)
                n_sd = ((w[:, None, None, None] * (elites - n_mu[None]).pow(2)).sum(dim=0) + 1e-4).sqrt().clamp(0.06, 0.95)
                mu = 0.25 * mu + 0.75 * n_mu
                sd = 0.25 * sd + 0.75 * n_sd

        if (not found_any_finite) or (best_seq is None):
            raise RuntimeError(f'MPPI all {num_samples} candidates produced non-finite scores on {self.domain}')

        a_out = best_seq[0].cpu().numpy().astype(np.float32)
        if not return_meta:
            return a_out
        a0_np = a0_blk[0].cpu().numpy().astype(np.float32)
        # Measure actual closeness to semantic physical hold A^0 (catches both cand-0 and policy-generated holds!)
        out_is_hold = bool(np.abs(a_out - a0_np).max() < 1e-3)
        valid_o = list(self.ac.active_intent_slots) + [HOLD_INTENT_IDX_S65D]
        ent_o = float(Categorical(logits=logits0[:, valid_o]).entropy().item())
        return a_out, dict(intent=int(o_det[0, 0].item()), is_hold=out_is_hold, intent_ent=ent_o)


# =============================================================================
# 6. Unified Model Loader & Official Native Benchmark Training / Evaluation Loop
# =============================================================================

CONTROL_ARM_SPECS_S65D = {
    'ab_v92_no_inv_simple_full':   dict(wm_key='ab_v92_no_inv',               graph_mode='full_directed',      use_a0_credit=True),
    'ab_v92_no_inv_prior_scalars': dict(wm_key='ab_v92_no_inv',               graph_mode='prior_scalars_only', use_a0_credit=True),
    'ab_v92_no_inv_no_a0_credit':  dict(wm_key='ab_v92_no_inv',               graph_mode='full_directed',      use_a0_credit=False),
    'fork_jepa_s65d_5k_matched':   dict(wm_key='fork_jepa_s65d_5k_matched',   graph_mode='zero_graph',         use_a0_credit=True),
    'fork_jepa_s65d_5k_matched_lam1': dict(wm_key='fork_jepa_s65d_5k_matched_lam1', graph_mode='zero_graph',   use_a0_credit=True),
    'lewm_s65d_5k':                dict(wm_key='lewm_s65d_5k',                graph_mode='zero_graph',         use_a0_credit=True),
    'cf_jepa_s65d_5k':             dict(wm_key='cf_jepa_s65d_5k',             graph_mode='zero_graph',         use_a0_credit=True),
    'sac_her':                     dict(wm_key=None,                          graph_mode='zero_graph',         use_a0_credit=False),
}


def select_finite_elites_s65d(scores: torch.Tensor, num_elites: int, largest: bool):
    """Select top-k elites STRICTLY within finite candidate indices — ZERO finite sentinel values!

    Mathematically guarantees NaN / +Inf / -Inf candidates can NEVER enter elites or become best action,
    even when all finite candidates have arbitrarily extreme magnitude (e.g. +/- 2e18 or 1e35).
    """
    fin_idx = torch.nonzero(torch.isfinite(scores), as_tuple=False).squeeze(-1)
    n_fin = int(fin_idx.numel())
    if n_fin == 0:
        return None, None, 0
    k_eff = min(int(num_elites), n_fin)
    el_v, rel_i = torch.topk(scores[fin_idx], k=k_eff, largest=bool(largest))
    el_i = fin_idx[rel_i]
    return el_v, el_i, n_fin


def _state_dict_sha256_s65d(module: nn.Module) -> str:
    """Deterministic cryptographic SHA-256 fingerprint over all model weights & buffers (closes P0-11)."""
    h = hashlib.sha256()
    sd = module.state_dict()
    for k in sorted(sd.keys()):
        t = sd[k].detach().cpu().contiguous()
        h.update(str(k).encode('utf-8'))
        h.update(str(tuple(t.shape)).encode('utf-8'))
        h.update(str(t.dtype).encode('utf-8'))
        if t.numel() > 0:
            h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _manifest_seeds_sha256_s65d(test_manifest: dict, eval_episodes: int) -> str:
    payload = {
        dom: [int(s) for s in test_manifest[dom][:int(eval_episodes)]]
        for dom in OFFICIAL_DOMAINS_S54
        if dom in test_manifest
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode('utf-8')).hexdigest()


def _assert_finite_recursive_s65d(obj, prefix: str = ''):
    """Recursive finiteness guard over dicts, lists, tuples, numpy arrays, and floats."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_finite_recursive_s65d(v, f'{prefix}.{k}' if prefix else str(k))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _assert_finite_recursive_s65d(v, f'{prefix}[{i}]')
    elif isinstance(obj, np.ndarray):
        if np.issubdtype(obj.dtype, np.floating) and (not bool(np.all(np.isfinite(obj)))):
            raise RuntimeError(f'Non-finite array at {prefix}')
    elif isinstance(obj, (float, np.floating)):
        if not math.isfinite(float(obj)):
            raise RuntimeError(f'Non-finite metric detected at {prefix}: {obj}')


def load_world_model_for_control_s65d(wm_key: str, device: torch.device):
    if wm_key is None or wm_key == 'sac_her':
        return None, None, dict(
            wm_key=None, steps=0, best_step=0, batch_sha256=None,
            model_weights_sha256=None, readout_weights_sha256=None,
        )
    if wm_key in ALIGNED_BASELINE_VARIANTS_S65D or wm_key.startswith('cf_jepa_s65d_5k'):
        m, rd, ck = load_aligned_baseline_s65d(wm_key, device)
    else:
        m, rd, ck = load_model_s65(wm_key, device)
    wm_id = dict(
        wm_key=str(wm_key),
        steps=int(ck.get('steps', 0)),
        best_step=int(ck.get('best_step', 0)),
        batch_sha256=ck.get('batch_sha256', None),
        model_weights_sha256=_state_dict_sha256_s65d(m),
        readout_weights_sha256=(_state_dict_sha256_s65d(rd) if rd is not None else None),
    )
    return m, rd, wm_id


def _build_merge_signature_s65d(
    arm_name, spec, seed, offline_steps, online_episodes, updates_per_ep, eval_episodes, wm_id, eval_manifest_sha256,
):
    return dict(
        arm_name=str(arm_name),
        spec=dict(spec),
        seed=int(seed),
        offline_steps=int(offline_steps),
        online_episodes=int(online_episodes),
        updates_per_ep=int(updates_per_ep),
        eval_episodes=int(eval_episodes),
        wm_identity=dict(wm_id),
        eval_manifest_sha256=str(eval_manifest_sha256),
        native_max_steps_map=dict(OFFICIAL_NATIVE_MAX_STEPS_S65D),
    )


def run_block_cf_cappo_simple_s65d(
    arm_name: str,
    domains=None,
    online_episodes: int = 128,
    offline_steps: int = 600,
    updates_per_ep: int = 24,
    eval_episodes: int = 32,
    device: str = 'cuda:0',
    seed: int = 6501,
    out_suffix: str = '',
    merge_existing: bool = True,
):
    assert arm_name in CONTROL_ARM_SPECS_S65D, f'Unknown arm {arm_name}'
    assert int(eval_episodes) > 0, f'eval_episodes must be positive, got {eval_episodes}'
    spec = CONTROL_ARM_SPECS_S65D[arm_name]
    is_mf = (spec['wm_key'] is None)
    RES_S65D.mkdir(parents=True, exist_ok=True)
    ckpt_dir = RES_S65D / 'checkpoints'
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    dom_list = list(OFFICIAL_DOMAINS_S54) if not domains else list(domains)
    test_manifest = torch.load(DATA_S65 / 'manifest_official_task_s65.pt', map_location='cpu', weights_only=False)
    for dom in dom_list:
        if len(test_manifest[dom]) < int(eval_episodes):
            raise ValueError(f'Manifest {dom} has {len(test_manifest[dom])} seeds < requested {eval_episodes}')

    wm_model, wm_rd, wm_id = load_world_model_for_control_s65d(spec['wm_key'], dev)
    eval_manifest_sha256 = _manifest_seeds_sha256_s65d(test_manifest, eval_episodes)
    merge_sig = _build_merge_signature_s65d(
        arm_name, spec, seed, offline_steps, online_episodes, updates_per_ep, eval_episodes, wm_id, eval_manifest_sha256,
    )

    suf = f'_{out_suffix}' if out_suffix else ''
    out_p = RES_S65D / f'protocol3_simple_cappo_{arm_name}_s{int(seed)}{suf}.json'
    per_dom = {}
    if merge_existing and out_p.exists():
        prev = json.loads(out_p.read_text())
        prev_sig = prev.get('summary', {}).get('merge_signature', None)
        if prev_sig != merge_sig:
            raise ValueError(
                f'Refusing to merge incompatible Protocol 3 config into {out_p}!\n'
                f'  existing={prev_sig}\n  current ={merge_sig}'
            )
        per_dom = dict(prev.get('per_domain', {}))

    for dom in dom_list:
        t0 = time.monotonic()
        ctrl = BlockCFCAPPOSimpleControllerS65D(
            dom, arm_name, wm_model=wm_model, wm_readout=wm_rd,
            device=device, graph_mode=spec['graph_mode'],
            use_a0_credit=spec['use_a0_credit'], seed=seed,
        )
        off_eps = load_offline_her_episodes_s65d(dom, max_roots=1024)
        for ep in off_eps:
            ctrl.offline_buf.add_episode(ep)
        ctrl.pretrain_offline(n_steps=offline_steps, bs=128)

        env = OfficialEnvS65D(dom, frameskip=BLOCK_STEPS_S59)
        on_seed_base = ONLINE_TRAIN_SEED_BASE_S65D + DOMAIN_TO_ID[dom] * 10000
        on_fin_succ_hist = []
        try:
            for ei in range(int(online_episodes)):
                obs = env.reset(seed=on_seed_base + ei)
                ep_x, ep_p, ep_xn, ep_pn, ep_a, ep_ach, ep_r, ep_d = [], [], [], [], [], [], [], []
                ep_eh, ep_ph, ep_ahn, ep_ahr, ep_oh, ep_hv = [], [], [], [], [], []
                ep_ehn, ep_phn, ep_ahnn, ep_ahrn, ep_ohn, ep_hvn = [], [], [], [], [], []
                gb = obs['goal_blocks'].copy()
                last_ok = False
                use_mppi_expl = (ctrl.wm_raw is not None) and (ei % 4 == 0) and (ei >= 16)
                for _ in range(env.max_steps):
                    if use_mppi_expl:
                        a_blk = ctrl.act_graph_cf_mppi(obs, horizon=2, num_samples=64, num_elites=12, num_iters=2)
                        ctrl.budget_counters['online_mppi_expl_blocks'] += 1
                    else:
                        a_blk = ctrl.act_pure_policy(obs, deterministic=False)
                        if ei < 12:
                            a_blk = np.clip(a_blk + ctrl.rng.normal(0.0, 0.25, size=a_blk.shape), -1.0, 1.0).astype(np.float32)
                    obs_n, rew, term, trunc, info = env.step(a_blk)
                    ctrl.budget_counters['online_native_steps_collected'] += int(info.get('exec_len', BLOCK_STEPS_S59))
                    ep_x.append(obs['x'].copy()); ep_p.append(obs['proprio'].copy())
                    ep_xn.append(obs_n['x'].copy()); ep_pn.append(obs_n['proprio'].copy())
                    ep_a.append(a_blk.copy())
                    ach_n = extract_achieved_goal_blocks_torch(dom, torch.from_numpy(obs_n['x'])[None])[0].numpy()
                    ep_ach.append(ach_n.astype(np.float32))
                    ep_r.append(float(rew))
                    ep_d.append(1.0 if bool(term) else 0.0)
                    ep_eh.append(obs['ent_hist'].copy()); ep_ph.append(obs['pro_hist'].copy())
                    ep_ahn.append(obs['act_hist_node'].copy()); ep_ahr.append(obs['act_hist_raw'].copy())
                    ep_oh.append(obs['obs_hist'].copy()); ep_hv.append(obs['hist_valid'].copy())
                    ep_ehn.append(obs_n['ent_hist'].copy()); ep_phn.append(obs_n['pro_hist'].copy())
                    ep_ahnn.append(obs_n['act_hist_node'].copy()); ep_ahrn.append(obs_n['act_hist_raw'].copy())
                    ep_ohn.append(obs_n['obs_hist'].copy()); ep_hvn.append(obs_n['hist_valid'].copy())
                    last_ok = bool(info.get('official_success', False))
                    obs = obs_n
                    if term or trunc:
                        break
                if len(ep_x) > 0:
                    ctrl.online_buf.add_episode(dict(
                        x=np.stack(ep_x), pro=np.stack(ep_p), x_next=np.stack(ep_xn), pro_next=np.stack(ep_pn),
                        a=np.stack(ep_a), achieved_next=np.stack(ep_ach), goal_blocks=gb,
                        r=np.asarray(ep_r, dtype=np.float32), done=np.asarray(ep_d, dtype=np.float32),
                        ent_hist=np.stack(ep_eh), pro_hist=np.stack(ep_ph), act_hist_node=np.stack(ep_ahn),
                        act_hist_raw=np.stack(ep_ahr), obs_hist=np.stack(ep_oh), hist_valid=np.stack(ep_hv),
                        ent_hist_next=np.stack(ep_ehn), pro_hist_next=np.stack(ep_phn),
                        act_hist_node_next=np.stack(ep_ahnn), act_hist_raw_next=np.stack(ep_ahrn),
                        obs_hist_next=np.stack(ep_ohn), hist_valid_next=np.stack(ep_hvn),
                    ))
                on_fin_succ_hist.append(float(last_ok))
                for u in range(int(updates_per_ep)):
                    ctrl.train_step(ei * updates_per_ep + u)

            # Verify exact cross-arm actor/critic update budget equality (fixes P0-10!)
            exp_on = int(online_episodes * updates_per_ep)
            assert ctrl.budget_counters['offline_critic_updates'] == int(offline_steps)
            assert ctrl.budget_counters['offline_actor_updates'] == int(offline_steps)
            assert ctrl.budget_counters['online_critic_updates'] == exp_on
            assert ctrl.budget_counters['online_actor_updates'] == exp_on

            ckpt_path = ckpt_dir / f'cappo_simple_s65d_{arm_name}_s{int(seed)}{suf}_{dom}.pt'
            torch.save(dict(
                arm=arm_name, domain=dom, seed=int(seed), out_suffix=str(out_suffix),
                spec=spec, wm_identity=wm_id, budget_counters=dict(ctrl.budget_counters),
                state_dict=ctrl.ac.state_dict(), r_scale=float(ctrl.r_scale),
                online_episodes=int(online_episodes),
            ), ckpt_path)

            eval_seeds = test_manifest[dom][:int(eval_episodes)]
            eval_modes = {}
            for mode_name in ('pure_policy', 'graph_cf_mppi'):
                if mode_name == 'graph_cf_mppi' and ctrl.wm_raw is None:
                    # Model-free arm: mark MPPI explicitly None / N/A (NEVER duplicate pure_policy into MPPI!)
                    eval_modes[mode_name] = None
                    continue
                fin_s, blk_s, sub_s, rets, fin_fracs, max_sub_rews, pms, hold_flags, ent_list, steps_list = (
                    [], [], [], [], [], [], [], [], [], [],
                )
                for sd in eval_seeds:
                    obs = env.reset(seed=int(sd))
                    ret_ep, b_any, s_any, last_ok, last_frac, max_sub_r, nat_steps = 0.0, False, False, False, 0.0, 0.0, 0
                    for _ in range(env.max_steps):
                        tp0 = time.perf_counter()
                        if mode_name == 'pure_policy':
                            a_blk, meta = ctrl.act_pure_policy(obs, deterministic=True, return_meta=True)
                        else:
                            a_blk, meta = ctrl.act_graph_cf_mppi(
                                obs, horizon=3, num_samples=128, num_elites=16, num_iters=4, return_meta=True,
                            )
                        if dev.type == 'cuda':
                            torch.cuda.synchronize(dev)
                        pms.append((time.perf_counter() - tp0) * 1000.0)
                        hold_flags.append(float(meta['is_hold']))
                        ent_list.append(float(meta['intent_ent']))

                        obs, rew, term, trunc, info = env.step(a_blk)
                        ret_ep += float(rew)
                        nat_steps += int(info.get('exec_len', BLOCK_STEPS_S59))
                        ok_b = bool(info.get('official_success', False))
                        ok_s = bool(info.get('official_substep_any_success', ok_b))
                        fr_b = float(info.get('official_frac_success', float(ok_b)))
                        sub_mr = float(info.get('official_substep_max_reward', fr_b))
                        b_any = b_any or ok_b
                        s_any = s_any or ok_s
                        last_ok = ok_b
                        last_frac = fr_b
                        max_sub_r = max(max_sub_r, sub_mr)
                        if term or trunc:
                            break
                    fin_s.append(float(last_ok))
                    blk_s.append(float(b_any))
                    sub_s.append(float(s_any))
                    rets.append(float(ret_ep))
                    fin_fracs.append(float(last_frac))
                    max_sub_rews.append(float(max_sub_r))
                    steps_list.append(float(nat_steps))

                # Official domain-native primary score (exact per-benchmark upstream convention, fixes P0-09!)
                if dom == 'pusht':
                    native_primary_score = float(np.mean(max_sub_rews))
                elif dom.startswith('cw_'):
                    native_primary_score = float(np.mean(fin_fracs))
                else:
                    native_primary_score = float(np.mean(fin_s))

                eval_modes[mode_name] = dict(
                    official_native_primary_score=native_primary_score,
                    official_native_metric_spec=OFFICIAL_NATIVE_METRIC_SPEC_S65D[dom],
                    official_final_success_rate=float(np.mean(fin_s)),
                    official_return_mean=float(np.mean(rets)),
                    official_final_frac_mean=(float(np.mean(fin_fracs)) if (dom == 'pusht' or dom.startswith('cw_')) else None),
                    official_pusht_max_substep_reward_mean=(float(np.mean(max_sub_rews)) if dom == 'pusht' else None),
                    official_block_any_success_rate=float(np.mean(blk_s)),
                    official_substep_any_success_rate=float(np.mean(sub_s)),
                    mean_native_steps_used=float(np.mean(steps_list)),
                    native_max_steps_budget=int(env.native_max_steps),
                    hold_intent_rate=float(np.mean(hold_flags)) if hold_flags else 0.0,
                    intent_entropy_mean=float(np.mean(ent_list)) if ent_list else 0.0,
                    plan_ms_per_block=float(np.mean(pms)) if pms else 0.0,
                )
        finally:
            env.close()

        per_dom[dom] = dict(
            seed=int(seed),
            online_episodes=int(online_episodes),
            online_last32_final_success=float(np.mean(on_fin_succ_hist[-32:])) if on_fin_succ_hist else 0.0,
            eval_episodes=int(len(eval_seeds)),
            native_max_steps_budget=int(OFFICIAL_NATIVE_MAX_STEPS_S65D[dom]),
            budget_counters=dict(ctrl.budget_counters),
            pure_policy=eval_modes['pure_policy'],
            graph_cf_mppi=eval_modes['graph_cf_mppi'],
            wall_sec=float(time.monotonic() - t0),
        )
        pp, mm = eval_modes['pure_policy'], eval_modes['graph_cf_mppi']
        mm_str = (
            'N/A (model-free)' if mm is None else
            f'Fin={mm["official_final_success_rate"]*100:5.1f}% Nat={mm["official_native_primary_score"]*100:5.1f}% '
            f'Ret={mm["official_return_mean"]:+7.2f} ({mm["plan_ms_per_block"]:5.1f}ms)'
        )
        print(
            f'  [P3-SIMPLE-S65D {arm_name:28s}] {dom:15s} | Pure: Fin={pp["official_final_success_rate"]*100:5.1f}% '
            f'Nat={pp["official_native_primary_score"]*100:5.1f}% Ret={pp["official_return_mean"]:+7.2f} '
            f'Hold={pp["hold_intent_rate"]*100:4.1f}% ({pp["plan_ms_per_block"]:4.1f}ms) | MPPI: {mm_str}',
            flush=True,
        )

    mppi_vals = [v['graph_cf_mppi'] for v in per_dom.values() if v['graph_cf_mppi'] is not None]
    has_mppi = (not is_mf) and (len(mppi_vals) == len(per_dom))

    summary = dict(
        protocol='Protocol3_TwoStageSimple_DirectedGraph_BlockCFCAPPO_OfficialMetrics_S65D',
        arm=arm_name,
        spec=spec,
        wm_identity=wm_id,
        merge_signature=merge_sig,
        is_model_free=bool(is_mf),
        n_domains=len(per_dom),
        official_native_budget_and_metrics=OFFICIAL_NATIVE_METRIC_SPEC_S65D,
        budget=dict(
            offline_critic_updates=int(offline_steps),
            offline_actor_updates=int(offline_steps),
            online_episodes=int(online_episodes),
            updates_per_ep=int(updates_per_ep),
            online_critic_updates=int(online_episodes * updates_per_ep),
            online_actor_updates=int(online_episodes * updates_per_ep),
            eval_episodes_per_domain=int(eval_episodes),
            # Planning & CF fields explicitly None/N/A for model-free arm (fixes P0-10!)
            mppi_horizon=(None if is_mf else 3),
            mppi_samples=(None if is_mf else 128),
            mppi_elites=(None if is_mf else 16),
            mppi_iters=(None if is_mf else 4),
            online_mppi_exploration_enabled=(not is_mf),
            cf_k_on=(None if is_mf else 8),
            cf_k_wide=(None if is_mf else 8),
            cf_includes_explicit_a0=(None if is_mf else True),
            cf_local_credit_enabled=(None if is_mf else bool(spec['use_a0_credit'])),
            cf_ablation_note=(
                'N/A (model-free SAC+HER)' if is_mf else
                ('Full reference-anchored A^0 advantage + local credit/pruning' if spec['use_a0_credit']
                 else 'Ablates reference-anchored advantage & local credit/pruning (uses LOO; retains 2-stage intent/hold policy head)')
            ),
            extra_a0_graph_query_on_decision=(bool(spec['graph_mode'] == 'full_directed') and (not is_mf)),
        ),
        pure_mean_final_success=float(np.mean([v['pure_policy']['official_final_success_rate'] for v in per_dom.values()])),
        pure_mean_native_primary_score_note='Heterogeneous per-domain native metric (binary Fetch/OGB, PushT substep max reward, CW final frac)',
        pure_mean_native_primary_score=float(np.mean([v['pure_policy']['official_native_primary_score'] for v in per_dom.values()])),
        pure_mean_return=float(np.mean([v['pure_policy']['official_return_mean'] for v in per_dom.values()])),
        pure_mean_substep_any_success=float(np.mean([v['pure_policy']['official_substep_any_success_rate'] for v in per_dom.values()])),
        pure_mean_hold_rate=float(np.mean([v['pure_policy']['hold_intent_rate'] for v in per_dom.values()])),
        pure_mean_ms_per_block=float(np.mean([v['pure_policy']['plan_ms_per_block'] for v in per_dom.values()])),
        mppi_mean_final_success=(float(np.mean([v['official_final_success_rate'] for v in mppi_vals])) if has_mppi else None),
        mppi_mean_native_primary_score_note=('Heterogeneous per-domain native metric (binary Fetch/OGB, PushT substep max reward, CW final frac)' if has_mppi else None),
        mppi_mean_native_primary_score=(float(np.mean([v['official_native_primary_score'] for v in mppi_vals])) if has_mppi else None),
        mppi_mean_return=(float(np.mean([v['official_return_mean'] for v in mppi_vals])) if has_mppi else None),
        mppi_mean_substep_any_success=(float(np.mean([v['official_substep_any_success_rate'] for v in mppi_vals])) if has_mppi else None),
        mppi_mean_ms_per_block=(float(np.mean([v['plan_ms_per_block'] for v in mppi_vals])) if has_mppi else None),
    )
    out = dict(summary=summary, per_domain=per_dom)
    # Recursive finiteness guard over ALL nested dicts/lists/floats before writing JSON!
    _assert_finite_recursive_s65d(out, 'p3')
    dump_strict_json(out_p, out)
    m_log = 'N/A' if not has_mppi else f'Fin={summary["mppi_mean_final_success"]*100:.2f}% Ret={summary["mppi_mean_return"]:+.2f}'
    print(
        f'[SAVED-P3-S65D] {out_p} | Pure Fin={summary["pure_mean_final_success"]*100:.2f}% Ret={summary["pure_mean_return"]:+.2f} '
        f'| MPPI {m_log}',
        flush=True,
    )
    return out


# =============================================================================
# 7. Self-Verification Unit Tests (P0-01..P0-04, P0-09..P0-11, Parity & Smoke)
# =============================================================================

def verify_simple_cappo_s65d(device: str = 'cuda:0'):
    dev = torch.device(device)
    wm, _, _ = load_model_s65('ab_v92_no_inv', dev)
    wm.eval()
    fast = FastSparseWhatIfV92WithGraph(wm, use_cudagraph=(dev.type == 'cuda')).to(dev).eval()

    report = dict(
        semantic_a0_max_diff_by_domain={},
        official_native_max_steps_verified={},
        fast_graph_rollout_parity={},
        m_out_asymmetric_unit_err=None,
        dg2_exact_square_verified=False,
        unpruned_candidate_zero_weight_verified=False,
        equal_actor_critic_budget_verified=False,
        local_credit_masks_disjoint=True,
        controller_smoke={},
    )

    # 1. Verify `semantic_hold_action_block_torch` & official native episode horizons on ALL 8 live envs!
    for dom in OFFICIAL_DOMAINS_S54:
        env = OfficialEnvS65D(dom, frameskip=BLOCK_STEPS_S59)
        try:
            obs = env.reset(seed=123)
            a0_ref = semantic_hold_action_block_from_official_obs_np(dom, obs['official_obs'])
            a0_t = semantic_hold_action_block_torch(dom, torch.as_tensor(obs['x'], device=dev)[None])[0].cpu().numpy()
            diff = float(np.abs(a0_ref - a0_t).max())
            assert diff < 1e-5, f'Semantic A^0 mismatch on {dom}: {diff}'
            report['semantic_a0_max_diff_by_domain'][dom] = diff
            report['official_native_max_steps_verified'][dom] = int(env.native_max_steps)
            assert int(env.native_max_steps) == int(OFFICIAL_NATIVE_MAX_STEPS_S65D[dom])
            lm = build_local_credit_masks(dom, dev)
            assert bool((lm.sum(dim=0) == 1.0).all().item())
        finally:
            env.close()

    # 2. Unit test P0-02 (calls ACTUAL encoder static path!) & P0-03 (exact unclipped `A_dyn^2` > 1.0 + invalid masking!)
    dg_test = torch.zeros((1, 7, 7), device=dev)
    dg_test[0, 1, 0] = 0.8   # edge 0 -> 1
    dg_test[0, 2, 0] = 0.8   # edge 0 -> 2
    dg_test[0, 0, 1] = 0.9   # edge 1 -> 0 (2-cycle diagonal (A^2)[0,0] = 0.72)
    dg_test[0, 3, 1] = 0.8   # edge 1 -> 3
    dg_test[0, 3, 2] = 0.8   # edge 2 -> 3 => 2-hop sum (A^2)[3,0] = 0.8*0.8 + 0.8*0.8 = 1.28 > 1.0!
    dg_test[0, 4, 0] = 0.9   # edge through INVALID intermediate node 4 -> 3 (must be zeroed when valid[4]=0!)
    dg_test[0, 3, 4] = 0.9
    v_test = torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]], device=dev)
    h_test = torch.arange(7 * 4, device=dev, dtype=torch.float32).reshape(1, 7, 4)
    _, m_out_got = DirectedGraphRelationalEncoderS65D.compute_directed_neighbor_agg(dg_test, h_test, valid=v_test)
    m_out_exp_0 = 0.5 * (h_test[0, 1] + h_test[0, 2])
    m_out_err = float((m_out_got[0, 0] - m_out_exp_0).abs().max().item())
    assert m_out_err < 1e-6, f'm_out asymmetric normalization error: {m_out_err}'
    report['m_out_asymmetric_unit_err'] = m_out_err
    dg2_test = DirectedGraphRelationalEncoderS65D.compute_exact_dg2(dg_test, valid=v_test)
    assert abs(float(dg2_test[0, 0, 0].item()) - 0.72) < 1e-6, f'dg2 2-cycle failed: {dg2_test[0, 0, 0]}'
    assert abs(float(dg2_test[0, 3, 0].item()) - 1.28) < 1e-6, f'dg2 >1.0 sum failed (or invalid node leaked): {dg2_test[0, 3, 0]}'
    report['dg2_exact_square_verified'] = True
    report['dg2_gt1_and_invalid_mask_verified'] = True

    # 2b. Unit test P0-11 (weight SHA-256 sensitivity & merge_signature mismatch detection!)
    sha_orig = _state_dict_sha256_s65d(wm)
    with torch.no_grad():
        p0_ref = next(wm.parameters())
        p0_bak = p0_ref.data.clone()
        p0_ref.data.add_(1e-4)
        sha_mod = _state_dict_sha256_s65d(wm)
        p0_ref.data.copy_(p0_bak)
    assert sha_orig != sha_mod, 'P0-11 weight SHA-256 failed to detect parameter modification!'
    assert _state_dict_sha256_s65d(wm) == sha_orig
    report['weight_sha256_verified'] = True

    # 2c. Unit test New-P0: zero-sentinel finite-index elite selection (all-NaN, mixed NaN/Inf + extreme -2e18/+2e18, scarce finite)
    s_all_nan = torch.full((128,), float('nan'), device=dev)
    ev0, ei0, nf0 = select_finite_elites_s65d(s_all_nan, 16, largest=True)
    assert nf0 == 0 and ev0 is None and ei0 is None
    # Codex exact MPPI counterexample: 1 NaN + 1 +Inf + 1 -Inf + 125 finite at -2e18!
    s_mix_hi = torch.full((128,), -2e18, device=dev)
    s_mix_hi[0] = float('nan')
    s_mix_hi[1] = float('inf')
    s_mix_hi[2] = float('-inf')
    ev_m, ei_m, nf_m = select_finite_elites_s65d(s_mix_hi, 16, largest=True)
    assert nf_m == 125 and int(ei_m.numel()) == 16 and bool(torch.isfinite(ev_m).all().item())
    assert not any(int(x) in (0, 1, 2) for x in ei_m.tolist())
    # Insufficient finite candidates (2 finite < 16 elites)
    s_scarce = torch.full((16,), float('nan'), device=dev)
    s_scarce[5] = -3e20
    s_scarce[9] = -1e20
    ev_s, ei_s, nf_s = select_finite_elites_s65d(s_scarce, 8, largest=True)
    assert nf_s == 2 and ei_s.tolist() == [9, 5] and bool(torch.isfinite(ev_s).all().item())
    report['finite_elite_isolation_verified'] = True

    # 3. Verify numerical parity (< 1e-4 tol) of `FastSparseWhatIfV92WithGraph` vs `PureNeuralSCMWhatIfV92.rollout_from_cache`
    for dom in ('fetch_push', 'pusht', 'cw_stacking2'):
        d = torch.load(DATA_S65 / f'{dom}_val.pt', map_location='cpu', weights_only=False)
        b = {k: v[:4].to(dev) for k, v in d.items() if k != 'gt_contact_fut'}
        attr, valid = extract_attr_s57(b)
        with torch.no_grad():
            cache = wm.abduct_cached(
                b['ent_hist'], b['pro_hist'], b['act_hist_node'], attr, valid, b['domain_id'],
                prev_mem=None, hist_valid=b['hist_valid'],
            )
            ref = wm.rollout_from_cache(b['ent_hist'][:, 2], b['pro_hist'][:, 2], b['a_node_seq'], attr, valid, b['domain_id'], cache, gate_soft=0.25)
            got = fast.rollout_from_cache(b['ent_hist'][:, 2], b['pro_hist'][:, 2], b['a_node_seq'], attr, valid, b['domain_id'], cache, gate_soft=0.25)
        errs = {
            k: float((ref[k].float() - got[k].float()).abs().max().item())
            for k in ('pose', 'proprio', 'e_prob', 'e_prob_max')
        }
        assert max(errs.values()) < 1e-4, f'FastSparseWhatIfV92WithGraph parity failed on {dom}: {errs}'
        report['fast_graph_rollout_parity'][dom] = errs

    # 4. Smoke-test full 2-stage `simple` controller vs `sac_her` (verifies P0-01, P0-04, P0-10!)
    for dom in ('pusht', 'cw_pushing'):
        ctrl = BlockCFCAPPOSimpleControllerS65D(
            dom, 'ab_v92_no_inv_simple_full', wm_model=wm, device=device,
            graph_mode='full_directed', use_a0_credit=True, seed=6501,
        )
        ctrl_mf = BlockCFCAPPOSimpleControllerS65D(
            dom, 'sac_her', wm_model=None, device=device,
            graph_mode='zero_graph', use_a0_credit=False, seed=6501,
        )
        eps_s = load_offline_her_episodes_s65d(dom, max_roots=32)
        for ep in eps_s:
            ctrl.offline_buf.add_episode(ep)
            ctrl_mf.offline_buf.add_episode(ep)
        ctrl.pretrain_offline(n_steps=2, bs=16)
        ctrl_mf.pretrain_offline(n_steps=2, bs=16)
        lq0, lp0 = ctrl.train_step(0)
        lq1, _ = ctrl.train_step(1)
        ctrl_mf.train_step(0)
        ctrl_mf.train_step(1)
        assert ctrl.budget_counters['online_actor_updates'] == ctrl_mf.budget_counters['online_actor_updates'] == 2
        assert ctrl.budget_counters['online_critic_updates'] == ctrl_mf.budget_counters['online_critic_updates'] == 2
        report['equal_actor_critic_budget_verified'] = True

        # Verify P0-04 unpruned duplicate slot receives EXACT 0.0 Boltzmann weight (deterministic forced case + live!)
        q_syn = torch.tensor([[1.0, 2.0, 1.5, 2.0]], device=dev)
        cv_syn = torch.tensor([[1.0, 1.0, 1.0, 0.0]], device=dev)  # slot 3 == unpruned duplicate of slot 1!
        dq_syn = (q_syn - q_syn[:, 0:1]) * cv_syn
        sd_syn = ((dq_syn.pow(2) * cv_syn).sum(dim=-1, keepdim=True) / cv_syn.sum(dim=-1, keepdim=True).clamp_min(1.0)).sqrt().clamp_min(0.05)
        adv_syn = (dq_syn / sd_syn).clamp(-4.0, 4.0)
        wi_syn = (adv_syn / ctrl.tau_boltz).masked_fill(cv_syn < 0.5, -1e9).softmax(dim=-1)
        wa_syn = (adv_syn[:, 1:] / ctrl.tau_boltz).masked_fill(cv_syn[:, 1:] < 0.5, -1e9).softmax(dim=-1)
        assert float(wi_syn[0, -1].item()) == 0.0 and float(wa_syn[0, -1].item()) == 0.0
        # Compare RMS & weights against 3-candidate set without slot 3 -> must be identical!
        q_ref3 = q_syn[:, :3]
        dq_r3 = q_ref3 - q_ref3[:, 0:1]
        sd_r3 = dq_r3.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(0.05)
        assert abs(float((sd_syn - sd_r3).abs().max().item())) < 1e-7
        b_cf = ctrl._sample_real_batch(16, her_ratio=0.5)
        dyn = ctrl._cf_cappo_simple_update(b_cf)
        inv_pr = (dyn['last_cand_valid'][:, -1] < 0.5)
        if inv_pr.any():
            assert float(dyn['last_w_intent'][inv_pr, -1].max().item()) == 0.0
            assert float(dyn['last_w_act'][inv_pr, -1].max().item()) == 0.0
        report['unpruned_candidate_zero_weight_verified'] = True

        assert math.isfinite(lq0) and math.isfinite(lp0) and math.isfinite(lq1)
        env = OfficialEnvS65D(dom, frameskip=BLOCK_STEPS_S59)
        try:
            obs = env.reset(seed=7)
            a_p, m_p = ctrl.act_pure_policy(obs, deterministic=True, return_meta=True)
            a_m, m_m = ctrl.act_graph_cf_mppi(obs, horizon=2, num_samples=16, num_elites=4, num_iters=2, return_meta=True)
            assert np.isfinite(a_p).all() and np.isfinite(a_m).all()
            report['controller_smoke'][dom] = dict(lq0=lq0, lp0=lp0, lq1=lq1, pure_meta=m_p, mppi_meta=m_m)

            # Direct path-level exception tests on ACTUAL `ctrl.act_graph_cf_mppi` (all-NaN, mixed NaN/Inf + -3e18, scarce finite)!
            if dom == 'pusht':
                orig_ro = ctrl._wm_rollout_blocks
                orig_val = ctrl.ac.exact_intent_value_and_actor_obj
                last_cands = {}
                def _cap_ro(b_dict, cache, a_bph):
                    last_cands['a'] = a_bph[0].detach().clone()
                    return orig_ro(b_dict, cache, a_bph)
                try:
                    ctrl._wm_rollout_blocks = _cap_ro
                    # (1) All-NaN scores -> MUST raise RuntimeError
                    ctrl.ac.exact_intent_value_and_actor_obj = lambda g, s, a0, **kw: torch.full((s.size(0), 1), float('nan'), device=s.device)
                    mppi_nan_raised = False
                    try:
                        ctrl.act_graph_cf_mppi(obs, horizon=2, num_samples=32, num_elites=8, num_iters=2)
                    except RuntimeError:
                        mppi_nan_raised = True
                    assert mppi_nan_raised, 'Actual P3 MPPI failed to raise RuntimeError on all-NaN scores!'

                    # (2) Mixed NaN/+Inf/-Inf (for a[:,0,0,0] < 0.0) + extreme finite -3e18 (for a >= 0.0):
                    # Old -1e18 sentinel would pick NaN (a < 0); finite-index selector MUST return a_out[0,0] >= 0.0!
                    def _mix_val(g, s, a0, **kw):
                        ac = last_cands['a'][:, 0, 0, 0]
                        out_v = torch.full((s.size(0), 1), -3e18, device=s.device)
                        bad_idx = torch.nonzero(ac < 0.0, as_tuple=False).squeeze(-1)
                        assert int((ac >= 0.0).sum().item()) >= 8 and int(bad_idx.numel()) >= 3
                        for k_i, bi_idx in enumerate(bad_idx.tolist()):
                            out_v[bi_idx, 0] = (float('nan'), float('inf'), float('-inf'))[k_i % 3]
                        return out_v
                    ctrl.ac.exact_intent_value_and_actor_obj = _mix_val
                    torch.manual_seed(777)
                    a_mix_mppi = ctrl.act_graph_cf_mppi(obs, horizon=2, num_samples=64, num_elites=8, num_iters=2)
                    assert np.isfinite(a_mix_mppi).all() and float(a_mix_mppi[0, 0]) >= 0.0, (
                        f'Actual P3 MPPI leaked non-finite candidate into best/elites: a_out[0,0]={a_mix_mppi[0,0]}'
                    )

                    # (3) Scarce finite (only top-2 candidates by a[:,0,0,0] get finite -3e18; rest NaN; n_fin=2 < num_elites=8):
                    scarce_thr = {}
                    def _scarce_val(g, s, a0, **kw):
                        ac = last_cands['a'][:, 0, 0, 0]
                        _, top2 = torch.topk(ac, k=2, largest=True)
                        scarce_thr['cands'] = [last_cands['a'][i, 0].detach().cpu().numpy().astype(np.float32) for i in top2.tolist()]
                        out_v = torch.full((s.size(0), 1), float('nan'), device=s.device)
                        out_v[top2, 0] = -3e18
                        return out_v
                    ctrl.ac.exact_intent_value_and_actor_obj = _scarce_val
                    torch.manual_seed(778)
                    a_sc_mppi = ctrl.act_graph_cf_mppi(obs, horizon=2, num_samples=32, num_elites=8, num_iters=1)
                    assert np.isfinite(a_sc_mppi).all() and any(
                        float(np.abs(a_sc_mppi - c).max()) == 0.0 for c in scarce_thr['cands']
                    ), 'Actual P3 MPPI scarce-finite returned action is NOT one of the 2 finite candidates!'
                    report['p3_mppi_path_exception_tests_verified'] = dict(
                        all_nan_raised=True, mixed_nan_inf_extreme_excluded=True, scarce_finite_excluded=True,
                    )
                finally:
                    ctrl._wm_rollout_blocks = orig_ro
                    ctrl.ac.exact_intent_value_and_actor_obj = orig_val
        finally:
            env.close()

    dump_strict_json(RES_S65D / 'simple_cappo_verify_s65d.json', report)
    print('[VERIFY-SIMPLE-CAPPO-S65D] PASSED!', report, flush=True)
    return report


def main():
    torch.set_num_threads(2)
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p_v = sub.add_parser('verify')
    p_v.add_argument('--device', default='cuda:0')

    p_r = sub.add_parser('run')
    p_r.add_argument('--arm', required=True, choices=list(CONTROL_ARM_SPECS_S65D.keys()))
    p_r.add_argument('--domains', nargs='*', default=None)
    p_r.add_argument('--online-eps', type=int, default=128)
    p_r.add_argument('--offline-steps', type=int, default=600)
    p_r.add_argument('--updates-per-ep', type=int, default=24)
    p_r.add_argument('--eval-eps', type=int, default=32)
    p_r.add_argument('--device', default='cuda:0')
    p_r.add_argument('--seed', type=int, default=6501)
    p_r.add_argument('--out-suffix', default='')
    p_r.add_argument('--no-merge', action='store_true')
    args = ap.parse_args()

    if args.cmd == 'verify':
        verify_simple_cappo_s65d(device=args.device)
    else:
        run_block_cf_cappo_simple_s65d(
            args.arm, domains=args.domains, online_episodes=args.online_eps,
            offline_steps=args.offline_steps, updates_per_ep=args.updates_per_ep,
            eval_episodes=args.eval_eps, device=args.device, seed=args.seed,
            out_suffix=args.out_suffix, merge_existing=(not args.no_merge),
        )


if __name__ == '__main__':
    main()
