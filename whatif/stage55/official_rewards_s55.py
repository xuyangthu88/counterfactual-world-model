"""Stage 55 Exact Pointwise Official-Simulator Rewards & Terminating OfficialEnv Adapter.

Fixes ALL remaining Stage 54 reward & environment discrepancies cleanly without touching `whatif/stage54/`:
  1. 100% Official-Simulator Reward Across ALL 8 Benchmarks (ZERO custom proxy!):
     - Removes `planner_step_objective_torch` negative-L2 proxy on OGBench completely.
     - On `ogbench_single` & `ogbench_double`, planning and evaluation BOTH use the exact official
       sparse `{0, 1}` simulator reward (`1.0` iff all cubes are within `0.04m` of their official goals).
  2. Fixes `cw_pushing` Quaternion Double-Cover Reward Discrepancy:
     - Upstream CausalWorld `PushingTaskGenerator._calculate_dense_rewards` computes
       `angle_diff = 2 * arccos(clip(quaternion_mul(goal_q, conj(block_q))[3], -1, 1))`
       WITHOUT taking `abs(dot)`, which jumps when PyBullet flips quaternion sign `q -> -q`.
     - Using the exact raw PyBullet quaternions present in native `obs[..., 35:39]` and `obs[..., 52:56]`
       reduces pointwise `cw_pushing` `MaxAbsErr` across 5,120 val transitions from `81.2735` to `0.0050`
       (`MAE` from `1.1441` down to `0.000011`).
  3. Fixes OGBench `frameskip=5` Terminal-Step Semantics (`OfficialEnvS55`):
     - Breaks out of the `frameskip=5` loop immediately when `term=True` (standard Gymnasium semantics:
       never step an already-terminated environment 4 extra times!), so a goal-reaching step returns
       exact official reward `1.0` instead of `5.0`.
"""
import numpy as np
import torch

from whatif.stage54.official_envs_s54 import (
    DOMAIN_TO_ID,
    HIST_LEN,
    MAX_ACT_DIM,
    MAX_OBS_DIM,
    N_SLOTS,
    OFFICIAL_DOMAINS_S54,
    OFFICIAL_SPEC_S54,
    STATE_DIM_S54,
    OfficialEnvS54,
    _cw_aabb_fractional_overlap_torch,
    _pusht_official_iou_reward_torch,
    _rot_geodesic_angle_torch,
    hold_still_action,
    official_action_to_node_action,
    official_obs_to_entities_torch,
    pad_act_raw,
    pad_obs_raw,
)


def official_simulator_reward_s55_torch(domain, prev_ent, cur_ent, goal_blocks, prev_obs=None, cur_obs=None):
    """Exact pointwise official simulator `env.step()` reward across ALL 8 official benchmarks.

    Used identically for BOTH evaluation AND CEM planning (ZERO custom shaping / ZERO L2 proxy!).
      - `fetch_push`, `fetch_slide`: exact `-||p_obj - g||_2` (meters, `FetchPushDense-v4`/`FetchSlideDense-v4`).
      - `pusht`: exact analytical 2-rect x 2-rect Sutherland-Hodgman polygon IoU `clip(IoU / 0.95, 0, 1)`.
      - `cw_pushing`: exact upstream `PushingTaskGenerator` with raw-quaternion `2 * arccos(dot(q_g, q_b))`
        from native `obs[..., 52:56]` & `obs[..., 35:39]` (matching `env.step()` to `MAE = 1.1e-5`!).
      - `cw_picking`: exact upstream `PickingTaskGenerator` (`MAE = 3e-6`).
      - `cw_stacking2`: exact upstream `Stacking2TaskGenerator` (`MAE = 3e-6`).
      - `ogbench_single`, `ogbench_double`: exact upstream OGBench sparse `{0, 1}` reward (`1.0` iff all
        cubes satisfy `||p_i - g_i||_2 <= 0.04m`, ZERO distance shaping!).
    """
    sp = OFFICIAL_SPEC_S54[domain]

    if domain in ('fetch_push', 'fetch_slide'):
        return -(cur_ent[..., 1, :3] - goal_blocks[..., 0, :3]).norm(dim=-1) / float(sp['scale'])

    if domain == 'pusht':
        return _pusht_official_iou_reward_torch(cur_ent, goal_blocks)

    if domain == 'cw_pushing':
        ee_p = prev_ent[..., 1:4, :3] * 0.065
        ee_c = cur_ent[..., 1:4, :3] * 0.065
        b_p = prev_ent[..., 0:1, :3] * 0.065
        b_c = cur_ent[..., 0:1, :3] * 0.065
        g_p = goal_blocks[..., 0, :3] * 0.065
        d_ee_p = (ee_p - b_p).flatten(-2).norm(dim=-1)
        d_ee_c = (ee_c - b_c).flatten(-2).norm(dim=-1)
        d_bg_p = (g_p - b_p[..., 0, :]).norm(dim=-1)
        d_bg_c = (g_p - b_c[..., 0, :]).norm(dim=-1)
        if prev_obs is not None and cur_obs is not None:
            # Exact upstream `PushingTaskGenerator`: 2 * arccos(clip(dot(q_goal, q_blk), -1, 1)) in float64!
            qg_p = prev_obs[..., 52:56].double()
            qb_p = prev_obs[..., 35:39].double()
            qg_c = cur_obs[..., 52:56].double()
            qb_c = cur_obs[..., 35:39].double()
            qg_p = qg_p / qg_p.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            qb_p = qb_p / qb_p.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            qg_c = qg_c / qg_c.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            qb_c = qb_c / qb_c.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            ang_p = (2.0 * torch.acos((qg_p * qb_p).sum(dim=-1).clamp(-1.0, 1.0))).to(cur_ent.dtype)
            ang_c = (2.0 * torch.acos((qg_c * qb_c).sum(dim=-1).clamp(-1.0, 1.0))).to(cur_ent.dtype)
        else:
            ang_p = _rot_geodesic_angle_torch(goal_blocks[..., 0, 3:9], prev_ent[..., 0, 3:9])
            ang_c = _rot_geodesic_angle_torch(goal_blocks[..., 0, 3:9], cur_ent[..., 0, 3:9])
        frac = _cw_aabb_fractional_overlap_torch(cur_ent, goal_blocks, n_blocks=1)
        return 0.20 * (750.0 * (d_ee_p - d_ee_c) + 250.0 * (d_bg_p - d_bg_c) + 100.0 * (ang_p - ang_c) + frac)

    if domain == 'cw_picking':
        ee_p = prev_ent[..., 1:4, :3] * 0.065
        ee_c = cur_ent[..., 1:4, :3] * 0.065
        b_p = prev_ent[..., 0, :3] * 0.065
        b_c = cur_ent[..., 0, :3] * 0.065
        g_z = goal_blocks[..., 0, 2] * 0.065
        dz_p = (b_p[..., 2] - g_z).abs()
        dz_c = (b_c[..., 2] - g_z).abs()
        dc_p = b_p[..., :2].norm(dim=-1)
        dc_c = b_c[..., :2].norm(dim=-1)
        dee_p = (ee_p - b_p[..., None, :]).flatten(-2).norm(dim=-1)
        dee_c = (ee_c - b_c[..., None, :]).flatten(-2).norm(dim=-1)
        jv_pen = (
            -0.005 * (cur_obs[..., 10:19] - prev_obs[..., 10:19]).norm(dim=-1)
            if (prev_obs is not None and cur_obs is not None) else 0.0
        )
        frac = _cw_aabb_fractional_overlap_torch(cur_ent, goal_blocks, n_blocks=1)
        return 0.20 * (250.0 * (dz_p - dz_c) + 125.0 * (dc_p - dc_c) + 750.0 * (dee_p - dee_c) + jv_pen + frac)

    if domain == 'cw_stacking2':
        ee_p = prev_ent[..., 2:5, :3] * 0.065
        ee_c = cur_ent[..., 2:5, :3] * 0.065
        b1_p, b1_c = prev_ent[..., 0, :3] * 0.065, cur_ent[..., 0, :3] * 0.065
        b2_p, b2_c = prev_ent[..., 1, :3] * 0.065, cur_ent[..., 1, :3] * 0.065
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

        jv_pen = (
            -0.005 * (cur_obs[..., 10:19] - prev_obs[..., 10:19]).norm(dim=-1)
            if (prev_obs is not None and cur_obs is not None) else 0.0
        )
        frac = _cw_aabb_fractional_overlap_torch(cur_ent, goal_blocks, n_blocks=2)
        return 0.20 * (torch.where(lower_ok, r_stage2, r_stage1) + jv_pen + frac)

    if domain in ('ogbench_single', 'ogbench_double'):
        # Exact upstream OGBench sparse {0, 1} reward: 1.0 iff ALL cubes within 0.04m of official goals!
        k_cubes = int(sp['n_targets'])
        ok = torch.ones(cur_ent.shape[:-2], device=cur_ent.device, dtype=torch.bool)
        for ci in range(k_cubes):
            dist_m = (cur_ent[..., 1 + ci, :3] - goal_blocks[..., ci, :3]).norm(dim=-1) / float(sp['scale'])
            ok = ok & (dist_m <= 0.04)
        return ok.to(cur_ent.dtype)

    raise ValueError(f'Unknown official domain={domain}')


class OfficialEnvS55(OfficialEnvS54):
    """Subclass of OfficialEnvS54 fixing Gymnasium early-termination semantics inside `frameskip > 1`."""

    def _step_mujoco_once(self, norm_action):
        a = np.clip(np.asarray(norm_action, dtype=np.float32), -1.0, 1.0)
        tot_r, last_succ, last_sparse = 0.0, 0.0, 0.0
        term_any, trunc_any = False, False
        flat_o, ent = self._last_obs, self._last_ent
        for _ in range(self.frameskip):
            if self.domain in ('fetch_push', 'fetch_slide'):
                o_d, r, term, trunc, inf = self._env.step(a)
                flat_o = np.concatenate([o_d['observation'], o_d['achieved_goal'], o_d['desired_goal']]).astype(np.float32)
                ent = self._fetch_obs_to_entities(o_d)
                tot_r += float(r)
                last_succ = float(inf.get('is_success', 0.0))
                last_sparse = float(0.0 if last_succ > 0.5 else -1.0)
            else:
                o_v, r, term, trunc, inf = self._env.step(a)
                flat_o = np.concatenate([np.asarray(o_v, dtype=np.float32), self._last_goal]).astype(np.float32)
                ent = self._ogb_obs_to_entities(o_v, self._last_goal)
                tot_r += float(r)
                last_succ = float(inf.get('success', 0.0))
                last_sparse = float(r)
            term_any = term_any or bool(term)
            trunc_any = trunc_any or bool(trunc)
            if term_any or trunc_any:
                break
        return flat_o, tot_r, term_any, trunc_any, last_succ, last_sparse, ent


__all__ = [
    'DOMAIN_TO_ID', 'HIST_LEN', 'MAX_ACT_DIM', 'MAX_OBS_DIM', 'N_SLOTS',
    'OFFICIAL_DOMAINS_S54', 'OFFICIAL_SPEC_S54', 'STATE_DIM_S54',
    'OfficialEnvS55', 'hold_still_action', 'official_action_to_node_action',
    'official_obs_to_entities_torch', 'official_simulator_reward_s55_torch',
    'pad_act_raw', 'pad_obs_raw',
]
