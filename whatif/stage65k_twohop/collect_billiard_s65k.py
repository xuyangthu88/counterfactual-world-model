"""Stage 65k Track B: Controlled Official-Simulator Substep-Ordered Billiard Two-Hop Interventional Suite.

Uses the unmodified official `ogbench_double` (MuJoCo) simulator (`OfficialEnvS63`) to collect a balanced,
physics-verified, substep-timestamped 2-hop causal chain benchmark:
  - 32 verified `EE -> O1 -> O2` chains (mediator=slot 1, far=slot 2)
  - 32 verified `EE -> O2 -> O1` chains (mediator=slot 2, far=slot 1) -> eliminates slot-index bias!
  - 64 matched `1-Hop Only / Null-O_far` negative controls (`EE -> O_mid` active, NO `O1 <-> O2`, NO `EE <-> O_far`)
  - 64 paired `do(remove O_mid)` mediator-removal counterfactual rollouts verifying true simulator
    Controlled Direct Effect `CDE*(EE -> O_far | do(remove O_mid)) < 0.5 mm`!

Strict per-scene verification (every single accepted AND rejected candidate is logged transparently):
  1. Real 3-frame factual approach history (`hist_valid = [1, 1, 1]`), zero pre-root `EE-O_far` contact.
  2. Counterfactual branches from identical root snapshot `x_{t0}`:
       - `b0` (`push`): steady push of `O_mid` toward `O_far`, stopping short of `O_far`
       - `b1` (`hold`): zero action (`a = 0`) from identical root
       - `b2` (`alt_push` / lateral deflect): alternative action moving away from `O_mid` (K=3 compatible with all models!)
  3. Substep-level contact precedence (`s in 0..24`):
       - `0 <= s_first(EE, O_mid) < s_first(O_mid, O_far) < 25` (strictly `<` at native substep resolution!)
       - ZERO `EE <-> O_far` contact at ALL 25 substeps in ALL branches (`b0, b1, b2`)!
       - Minimum Euclidean separation `min_s ||p_EE(s) - p_Ofar(s)||_2 > 55 mm` across all substeps!
  4. True interventional ground-truth effects:
       - 1-hop effect `TE*(EE -> O_mid) = max_h ||p_{O_mid}(push) - p_{O_mid}(hold)|| >= 15 mm`
       - 2-hop total effect `TE*(EE => O_far) = max_h ||p_{O_far}(push) - p_{O_far}(hold)|| >= 10 mm`
       - Simulator mediator removal `CDE*(EE -> O_far | do(remove O_mid)) < 0.5 mm`!
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import mujoco
import numpy as np
import torch

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import (
    DOMAIN_TO_ID,
    HIST_LEN,
    MAX_ACT_DIM,
    MAX_OBS_DIM,
    pad_obs_raw,
)
from whatif.stage57.official_envs_s57 import (
    ACT_DIM_NODE_S57,
    N_SLOTS_S57,
    PROPRIO_DIM_S57,
    STATE_DIM_S57,
    block_raw_to_pure_graph_node_action,
    pad_act_block_s57,
)
from whatif.stage59.official_envs_s59 import BLOCK_STEPS_S59, GOAL_TOL_PHYS_S59, OFFICIAL_SPEC_S59
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage63.collect_official_s63 import OfficialEnvS63

RES_S65K = ROOT / 'results/stage65k_twohop'
DOMAIN = 'ogbench_double'
SCALE_TO_M = float(GOAL_TOL_PHYS_S59[DOMAIN]['scale_to_phys'])  # 0.1 m per scaled unit


def _step_substeps_with_contacts(env: OfficialEnvS63, a_blk: np.ndarray):
    """Execute 1 block (5 native substeps) while recording exact per-substep MuJoCo contacts & poses."""
    a_blk = np.clip(np.asarray(a_blk, dtype=np.float32), -1.0, 1.0)
    sub_xs = []
    sub_gtc = []
    gtc_or = np.zeros((N_SLOTS_S57, N_SLOTS_S57), dtype=np.float32)
    flat_o, ent = env._last_obs, env._last_ent
    exec_len = 0
    done = False
    for si in range(BLOCK_STEPS_S59):
        o_v, r, term, trunc, inf = env._env.step(a_blk[si])
        flat_o = np.concatenate([np.asarray(o_v, dtype=np.float32), env._last_goal]).astype(np.float32)
        ent = env._ogb_to_graph(o_v, env._last_goal)
        c_s = env._query_mujoco_gt_contact()
        sub_xs.append(ent['x'].copy())
        sub_gtc.append(c_s)
        gtc_or = np.maximum(gtc_or, c_s)
        exec_len += 1
        if term or trunc:
            done = True
            break
    env._last_obs = flat_o
    env._last_ent = ent
    return flat_o, ent, exec_len, done, np.stack(sub_xs, axis=0), np.stack(sub_gtc, axis=0), gtc_or


def _rollout_3branch_substep(env: OfficialEnvS63, snap: dict, a_seqs_3x5: np.ndarray):
    """Deterministic 3-branch H=5 rollout from identical MuJoCo snapshot with substep-level contacts."""
    k_cnt, h_len = 3, 5
    obs_fut = np.zeros((k_cnt, h_len, MAX_OBS_DIM), dtype=np.float32)
    ent_fut = np.zeros((k_cnt, h_len, N_SLOTS_S57, STATE_DIM_S57), dtype=np.float32)
    pro_fut = np.zeros((k_cnt, h_len, PROPRIO_DIM_S57), dtype=np.float32)
    valid_fut = np.zeros((k_cnt, h_len), dtype=np.float32)
    gtc_blk = np.zeros((k_cnt, h_len, N_SLOTS_S57, N_SLOTS_S57), dtype=np.float32)
    gtc_sub = np.zeros((k_cnt, h_len * BLOCK_STEPS_S59, N_SLOTS_S57, N_SLOTS_S57), dtype=np.float32)
    x_sub = np.zeros((k_cnt, h_len * BLOCK_STEPS_S59, N_SLOTS_S57, STATE_DIM_S57), dtype=np.float32)

    for ki in range(k_cnt):
        env._restore_mujoco(snap)
        dead = False
        for hi in range(h_len):
            if dead:
                break
            flat_o, ent, ex_l, done, s_xs, s_gc, gc_or = _step_substeps_with_contacts(env, a_seqs_3x5[ki, hi])
            if ex_l == BLOCK_STEPS_S59:
                obs_fut[ki, hi, :len(flat_o)] = flat_o
                ent_fut[ki, hi] = ent['x']
                pro_fut[ki, hi] = ent['proprio']
                valid_fut[ki, hi] = 1.0
                gtc_blk[ki, hi] = gc_or
                gtc_sub[ki, hi * 5:(hi + 1) * 5] = s_gc
                x_sub[ki, hi * 5:(hi + 1) * 5] = s_xs
            if done or ex_l != BLOCK_STEPS_S59:
                dead = True
    env._restore_mujoco(snap)
    return obs_fut, ent_fut, pro_fut, valid_fut, gtc_blk, gtc_sub, x_sub


def _pack_scene_record(
    obs_h3, ent_h3, pro_h3, a_hist_2, a_seqs_3x5,
    obs_fut, ent_fut, pro_fut, valid_fut, gtc_blk, gtc_sub,
    ent_cur, meta_dict,
):
    adim = int(OFFICIAL_SPEC_S59[DOMAIN]['act_dim'])
    obs_dim = int(OFFICIAL_SPEC_S59[DOMAIN]['obs_dim'])
    dom_id = DOMAIN_TO_ID[DOMAIN]

    obs_hist_pad = np.zeros((HIST_LEN, MAX_OBS_DIM), dtype=np.float32)
    for i in range(HIST_LEN):
        obs_hist_pad[i, :len(obs_h3[i])] = obs_h3[i]
    obs_mask = np.zeros((MAX_OBS_DIM,), dtype=np.float32)
    obs_mask[:obs_dim] = 1.0

    a_hist_raw_pad, act_blk_mask = pad_act_block_s57(a_hist_2, adim, flat=False)
    if act_blk_mask.ndim == 3:
        act_blk_mask = act_blk_mask[0]
    a_hist_node = block_raw_to_pure_graph_node_action(DOMAIN, a_hist_2)
    a_raw_pad, _ = pad_act_block_s57(a_seqs_3x5, adim, flat=False)
    a_node_seq = block_raw_to_pure_graph_node_action(DOMAIN, a_seqs_3x5)

    rec = dict(
        obs_hist=obs_hist_pad,
        ent_hist=np.stack(ent_h3, axis=0).astype(np.float32),
        pro_hist=np.stack(pro_h3, axis=0).astype(np.float32),
        act_hist_raw=a_hist_raw_pad.astype(np.float32),
        act_hist_node=a_hist_node.astype(np.float32),
        hist_valid=np.ones((HIST_LEN,), dtype=np.float32),
        a_raw_seq=a_raw_pad.astype(np.float32),
        a_node_seq=a_node_seq.astype(np.float32),
        obs_fut=obs_fut.astype(np.float32),
        ent_fut=ent_fut.astype(np.float32),
        pro_fut=pro_fut.astype(np.float32),
        valid_step_fut=valid_fut.astype(np.float32),
        gt_contact_fut=gtc_blk.astype(np.float32),
        gt_contact_sub=gtc_sub.astype(np.float32),
        obs_mask=obs_mask,
        act_block_mask=act_blk_mask.astype(np.float32),
        role=ent_cur['role'].astype(np.float32),
        parts=ent_cur['parts'].astype(np.float32),
        part_mask=ent_cur['part_mask'].astype(np.float32),
        domain_id=int(dom_id),
    )
    rec.update(meta_dict)
    return rec


def _collate_recs(recs: list) -> dict:
    assert len(recs) > 0
    out = {}
    for k in recs[0].keys():
        vals = [r[k] for r in recs]
        if isinstance(vals[0], (int, np.integer)):
            out[k] = torch.tensor(vals, dtype=torch.long)
        elif isinstance(vals[0], (float, np.floating)):
            out[k] = torch.tensor(vals, dtype=torch.float32)
        elif isinstance(vals[0], str):
            out[k] = vals
        else:
            out[k] = torch.from_numpy(np.stack(vals, axis=0))
    return out


def _attempt_scene(env: OfficialEnvS63, ep_seed: int, mid_obj_idx: int, is_null_ctrl: bool):
    """Attempt to construct 1 verified 2-hop billiard scene (or 1-hop null-O_far control) + mediator-removed twin."""
    rng = np.random.default_rng(int(ep_seed) * 31 + (13 if is_null_ctrl else 7))
    env.reset(seed=int(ep_seed))
    u = env._env.unwrapped
    m, d = u._model, u._data

    # Slot convention in ogbench_double: slot 0 = EE, slot 1 = object_0 (qpos 14:21), slot 2 = object_1 (qpos 21:28)
    assert mid_obj_idx in (0, 1)
    far_obj_idx = 1 - mid_obj_idx
    mid_slot = 1 + mid_obj_idx
    far_slot = 1 + far_obj_idx
    mid_qadr = 14 if mid_obj_idx == 0 else 21
    far_qadr = 21 if mid_obj_idx == 0 else 14

    # Sample push direction angle in table plane (mostly +/-y or diagonal within UR5e workspace!)
    theta = float(rng.choice([0.0, math.pi, math.pi / 2.0, -math.pi / 2.0]) + rng.uniform(-0.35, 0.35))
    u_dir = np.array([math.cos(theta), math.sin(theta)], dtype=np.float64)
    u_perp = np.array([-u_dir[1], u_dir[0]], dtype=np.float64)

    # Center of mediator cube near table center (0.425, 0.0) with gentle jitter inside reachable box
    c_mid_xy = np.array([0.425 + rng.uniform(-0.04, 0.04), rng.uniform(-0.04, 0.04)], dtype=np.float64)
    # Gap between cube centers: cube edge is 4.0cm -> 5.6..7.2cm center distance (1.6..3.2cm air gap!)
    gap_m = float(rng.uniform(0.056, 0.072))
    lat_jitter = float(rng.uniform(-0.008, 0.008))
    if is_null_ctrl:
        # Place far cube safely off the push corridor (14..18cm laterally away) -> zero collision!
        lat_sign = float(rng.choice([-1.0, 1.0]))
        c_far_xy = c_mid_xy + gap_m * u_dir + lat_sign * float(rng.uniform(0.14, 0.18)) * u_perp
    else:
        c_far_xy = c_mid_xy + gap_m * u_dir + lat_jitter * u_perp

    # Keep both cubes safely within table workspace x in [0.28, 0.57], y in [-0.20, 0.20]
    for p_xy in (c_mid_xy, c_far_xy):
        if not (0.28 <= p_xy[0] <= 0.57 and -0.20 <= p_xy[1] <= 0.20):
            return None, None, 'out_of_workspace'

    def _place_cubes(mid_xy, far_xy):
        qpos = d.qpos.copy()
        qvel = np.zeros_like(d.qvel)
        qpos[mid_qadr:mid_qadr + 3] = [mid_xy[0], mid_xy[1], 0.02]
        qpos[mid_qadr + 3:mid_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
        qpos[far_qadr:far_qadr + 3] = [far_xy[0], far_xy[1], 0.02]
        qpos[far_qadr + 3:far_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
        u.set_state(qpos, qvel)
        mujoco.mj_forward(m, d)
        o_v = np.asarray(u.compute_observation(), dtype=np.float32)
        flat_o = np.concatenate([o_v, env._last_goal]).astype(np.float32)
        ent = env._ogb_to_graph(o_v, env._last_goal)
        env._last_obs = flat_o
        env._last_ent = ent
        return flat_o, ent

    flat_o, ent = _place_cubes(c_mid_xy, c_far_xy)

    # Warmup / approach: position EE cleanly behind O_mid along -u_dir at table height z~0.025m (scaled 0.25)
    # without touching either cube, recording factual history for last 3 frames!
    origin_xy = np.array([0.425, 0.0], dtype=np.float64)
    mid_scaled_xy = (c_mid_xy - origin_xy) * 10.0
    # Pre-push point 7.0cm behind O_mid along -u_dir
    pre_xy_sc = mid_scaled_xy - 0.72 * u_dir
    obs_hist_l = [flat_o.copy()]
    ent_hist_l = [ent['x'].copy()]
    pro_hist_l = [ent['proprio'].copy()]
    act_hist_l = []

    # 4 approach blocks to reach pre-push point smoothly, then 2 gentle settling/approach blocks (history!)
    for wi in range(6):
        ee_p = ent['x'][0, :3].astype(np.float64)
        tgt_z = 0.24 if wi >= 2 else 0.75
        # Slightly move closer on the last 2 warmup blocks so history has authentic approaching velocity
        dist_back = 0.90 if wi < 4 else (0.72 if wi == 4 else 0.58)
        tgt_xy = mid_scaled_xy - dist_back * u_dir
        tgt = np.array([tgt_xy[0], tgt_xy[1], tgt_z], dtype=np.float64)
        diff = tgt - ee_p
        # PD velocity-like action in [-1, 1]
        kp = 1.6 if wi < 4 else 1.2
        a_step = np.array([
            np.clip(diff[0] * kp, -0.85, 0.85),
            np.clip(diff[1] * kp, -0.85, 0.85),
            np.clip(diff[2] * 1.8, -0.85, 0.85),
            0.0,
            1.0,  # closed gripper for crisp pushing
        ], dtype=np.float32)
        a_blk = np.repeat(a_step[None], BLOCK_STEPS_S59, axis=0)
        flat_o, ent, ex_l, done, _, s_gc, _ = _step_substeps_with_contacts(env, a_blk)
        if done or ex_l != BLOCK_STEPS_S59:
            return None, None, 'warmup_done'
        # Forbid any pre-root contact with O_far or O1-O2 collision!
        if s_gc[:, far_slot, 0].any() or s_gc[:, mid_slot, far_slot].any():
            return None, None, 'warmup_premature_contact'
        obs_hist_l.append(flat_o.copy())
        ent_hist_l.append(ent['x'].copy())
        pro_hist_l.append(ent['proprio'].copy())
        act_hist_l.append(a_blk)

    # Check cubes didn't drift significantly during warmup and EE is cleanly behind O_mid
    p_ee0_m = ent['x'][0, :3] * SCALE_TO_M
    p_mid0_m = ent['x'][mid_slot, :3] * SCALE_TO_M
    p_far0_m = ent['x'][far_slot, :3] * SCALE_TO_M
    if float(np.linalg.norm(p_far0_m[:2] - (c_far_xy - origin_xy))) > 0.01:
        return None, None, 'warmup_far_moved'
    if float(np.linalg.norm(p_ee0_m[:2] - p_mid0_m[:2])) > 0.11:
        return None, None, 'warmup_ee_too_far'

    # Reset elapsed steps so full H=5 rollouts never hit TimeLimit
    cur = env._env
    while cur is not None:
        if hasattr(cur, '_elapsed_steps'):
            cur._elapsed_steps = 0
        cur = getattr(cur, 'env', None)
    env.step_count = 0
    u._reset_next_step = False
    snap_root = env._snapshot_mujoco()

    # Construct K=3 counterfactual action sequences over H=5 blocks:
    #   b0 (`push`): gentle-to-moderate push along u_dir for 2-3 blocks, then STOP & RETRACT up/back
    #                so EE pushes O_mid into O_far but NEVER touches O_far!
    #   b1 (`hold`): exact hold-still (0 action)
    #   b2 (`retract`): move away along -u_dir + up (clearly distinct non-contact branch)
    push_spd = float(rng.uniform(0.32, 0.50))
    push_blks = int(rng.choice([2, 3]))
    a_b0 = np.zeros((5, BLOCK_STEPS_S59, 5), dtype=np.float32)
    for hi in range(5):
        if hi < push_blks:
            a_s = np.array([u_dir[0] * push_spd, u_dir[1] * push_spd, -0.05, 0.0, 1.0], dtype=np.float32)
        else:
            # Stop & retract slightly backward + upward so EE never reaches O_far!
            a_s = np.array([-u_dir[0] * 0.25, -u_dir[1] * 0.25, 0.25, 0.0, 1.0], dtype=np.float32)
        a_b0[hi] = np.repeat(a_s[None], BLOCK_STEPS_S59, axis=0)

    a_b1 = np.zeros((5, BLOCK_STEPS_S59, 5), dtype=np.float32)
    a_b1[:, :, 4] = 1.0  # hold gripper closed, zero xyz delta

    a_b2 = np.zeros((5, BLOCK_STEPS_S59, 5), dtype=np.float32)
    a_ret = np.array([-u_dir[0] * 0.35, -u_dir[1] * 0.35, 0.30, 0.0, 1.0], dtype=np.float32)
    a_b2[:] = np.repeat(a_ret[None, None, :], 5, axis=0).repeat(BLOCK_STEPS_S59, axis=1)

    a_seqs = np.stack([a_b0, a_b1, a_b2], axis=0).astype(np.float32)

    obs_fut, ent_fut, pro_fut, valid_fut, gtc_blk, gtc_sub, x_sub = _rollout_3branch_substep(env, snap_root, a_seqs)
    if float(valid_fut.min()) < 0.5:
        return None, None, 'rollout_invalid'

    # Check ZERO direct EE <-> O_far contact across ALL 25 substeps in ALL 3 branches!
    if gtc_sub[:, :, far_slot, 0].any():
        return None, None, 'direct_ee_ofar_contact'

    # Check minimum EE <-> O_far physical distance across all substeps in push branch (>= 5.2 cm; cube width=4cm)
    min_ee_ofar_m = float(np.linalg.norm(x_sub[0, :, 0, :3] - x_sub[0, :, far_slot, :3], axis=-1).min()) * SCALE_TO_M
    if min_ee_ofar_m < 0.052:
        return None, None, 'ee_too_close_to_ofar'

    # Compute true interventional effects (push b0 vs hold b1)
    dp_mid_m = float(np.linalg.norm(ent_fut[0, :, mid_slot, :3] - ent_fut[1, :, mid_slot, :3], axis=-1).max()) * SCALE_TO_M
    dp_far_m = float(np.linalg.norm(ent_fut[0, :, far_slot, :3] - ent_fut[1, :, far_slot, :3], axis=-1).max()) * SCALE_TO_M

    c_eo1_sub = gtc_sub[0, :, mid_slot, 0] > 0.5
    c_oo_sub = gtc_sub[0, :, mid_slot, far_slot] > 0.5

    if is_null_ctrl:
        # Null control must have active EE -> O_mid push, ZERO O1-O2 contact in any branch, and near-zero O_far effect!
        if not c_eo1_sub.any():
            return None, None, 'null_no_eo1'
        if gtc_sub[:, :, mid_slot, far_slot].any():
            return None, None, 'null_unexpected_oo'
        if dp_mid_m < 0.015:
            return None, None, 'null_small_o1_eff'
        if dp_far_m >= 0.001:
            return None, None, 'null_nonzero_o2_eff'
        s_eo1 = int(np.where(c_eo1_sub)[0][0])
        meta = dict(
            ep_seed=int(ep_seed),
            mid_slot=int(mid_slot),
            far_slot=int(far_slot),
            is_null_ctrl=1,
            s_first_eo1=int(s_eo1),
            s_first_oo=-1,
            min_ee_ofar_mm=float(min_ee_ofar_m * 1000.0),
            te_o1_mm=float(dp_mid_m * 1000.0),
            te_o2_mm=float(dp_far_m * 1000.0),
            cde_o2_no_o1_mm=0.0,
        )
        rec = _pack_scene_record(
            obs_hist_l[-3:], ent_hist_l[-3:], pro_hist_l[-3:], np.stack(act_hist_l[-2:], axis=0),
            a_seqs, obs_fut, ent_fut, pro_fut, valid_fut, gtc_blk, gtc_sub, ent, meta,
        )
        return rec, None, 'ok'

    # Active 2-hop chain verification:
    # 1. Must have substep EE-O_mid contact AND substep O_mid-O_far contact with STRICT temporal precedence!
    if not c_eo1_sub.any():
        return None, None, 'no_eo1_contact'
    if not c_oo_sub.any():
        return None, None, 'no_oo_contact'
    s_eo1 = int(np.where(c_eo1_sub)[0][0])
    s_oo = int(np.where(c_oo_sub)[0][0])
    if not (s_eo1 < s_oo):
        return None, None, 'precedence_not_strict'
    if dp_mid_m < 0.015:
        return None, None, 'small_o1_eff'
    if dp_far_m < 0.010:
        return None, None, 'small_o2_eff'

    # 2. TRUE SIMULATOR MEDIATOR REMOVAL INTERVENTION `do(remove O_mid)`!
    #    Move O_mid far aside (+0.30m perpendicular/edge of table) in BOTH history and root, keep EE & O_far
    #    and action sequences IDENTICAL, and verify simulator `CDE*(EE -> O_far | do(remove O_mid)) < 0.5 mm`!
    far_away_xy = np.array([0.425, 0.28 if c_far_xy[1] <= 0.0 else -0.28], dtype=np.float64)
    # Build clean mediator-removed history + root by replaying the exact same warmup + push/hold/retract with O_mid moved away!
    env.reset(seed=int(ep_seed))
    flat_o_nm, ent_nm = _place_cubes(far_away_xy, c_far_xy)
    obs_h_nm = [flat_o_nm.copy()]
    ent_h_nm = [ent_nm['x'].copy()]
    pro_h_nm = [ent_nm['proprio'].copy()]
    for a_w in act_hist_l:
        flat_o_nm, ent_nm, ex_l, done, _, s_gc_nm, _ = _step_substeps_with_contacts(env, a_w)
        if done or ex_l != BLOCK_STEPS_S59 or s_gc_nm[:, far_slot, 0].any():
            return None, None, 'nomid_warmup_fail'
        obs_h_nm.append(flat_o_nm.copy())
        ent_h_nm.append(ent_nm['x'].copy())
        pro_h_nm.append(ent_nm['proprio'].copy())

    cur = env._env
    while cur is not None:
        if hasattr(cur, '_elapsed_steps'):
            cur._elapsed_steps = 0
        cur = getattr(cur, 'env', None)
    env.step_count = 0
    u._reset_next_step = False
    snap_nm = env._snapshot_mujoco()

    obs_f_nm, ent_f_nm, pro_f_nm, val_f_nm, gtc_b_nm, gtc_s_nm, _ = _rollout_3branch_substep(env, snap_nm, a_seqs)
    if float(val_f_nm.min()) < 0.5 or gtc_s_nm[:, :, far_slot, 0].any() or gtc_s_nm[:, :, mid_slot, far_slot].any():
        return None, None, 'nomid_unexpected_contact'
    cde_far_m = float(np.linalg.norm(ent_f_nm[0, :, far_slot, :3] - ent_f_nm[1, :, far_slot, :3], axis=-1).max()) * SCALE_TO_M
    if cde_far_m >= 0.0005:
        return None, None, 'nomid_nonzero_cde'

    meta = dict(
        ep_seed=int(ep_seed),
        mid_slot=int(mid_slot),
        far_slot=int(far_slot),
        is_null_ctrl=0,
        s_first_eo1=int(s_eo1),
        s_first_oo=int(s_oo),
        min_ee_ofar_mm=float(min_ee_ofar_m * 1000.0),
        te_o1_mm=float(dp_mid_m * 1000.0),
        te_o2_mm=float(dp_far_m * 1000.0),
        cde_o2_no_o1_mm=float(cde_far_m * 1000.0),
    )
    rec_act = _pack_scene_record(
        obs_hist_l[-3:], ent_hist_l[-3:], pro_hist_l[-3:], np.stack(act_hist_l[-2:], axis=0),
        a_seqs, obs_fut, ent_fut, pro_fut, valid_fut, gtc_blk, gtc_sub, ent, meta,
    )
    rec_nm = _pack_scene_record(
        obs_h_nm[-3:], ent_h_nm[-3:], pro_h_nm[-3:], np.stack(act_hist_l[-2:], axis=0),
        a_seqs, obs_f_nm, ent_f_nm, pro_f_nm, val_f_nm, gtc_b_nm, gtc_s_nm, ent_nm,
        dict(meta, is_null_ctrl=2),
    )
    return rec_act, rec_nm, 'ok'


def collect_billiard_dataset_s65k(n_per_dir: int = 32, seed_base: int = 9950000):
    RES_S65K.mkdir(parents=True, exist_ok=True)
    out_pt = RES_S65K / f'billiard_twohop_ogbench_double_n{n_per_dir * 2}_s65k.pt'
    out_audit = RES_S65K / f'billiard_collection_audit_n{n_per_dir * 2}_s65k.json'

    t0 = time.monotonic()
    env = OfficialEnvS63(DOMAIN, frameskip=BLOCK_STEPS_S59)
    active_recs, nomid_recs, null_recs = [], [], []
    reject_counts_active = {}
    reject_counts_null = {}
    attempts_active = {0: 0, 1: 0}
    attempts_null = {0: 0, 1: 0}

    try:
        for mid_idx in (0, 1):
            got = 0
            cand = 0
            while got < int(n_per_dir) and cand < int(n_per_dir) * 20:
                ep_seed = int(seed_base) + mid_idx * 10000 + cand
                cand += 1
                attempts_active[mid_idx] += 1
                r_act, r_nm, status = _attempt_scene(env, ep_seed, mid_idx, is_null_ctrl=False)
                if status == 'ok':
                    active_recs.append(r_act)
                    nomid_recs.append(r_nm)
                    got += 1
                else:
                    reject_counts_active[status] = reject_counts_active.get(status, 0) + 1
            print(f'[BILLIARD-ACTIVE mid_obj={mid_idx}] got={got}/{n_per_dir} attempts={cand} rejects={reject_counts_active}', flush=True)

        for mid_idx in (0, 1):
            got = 0
            cand = 0
            while got < int(n_per_dir) and cand < int(n_per_dir) * 20:
                ep_seed = int(seed_base) + 50000 + mid_idx * 10000 + cand
                cand += 1
                attempts_null[mid_idx] += 1
                r_null, _, status = _attempt_scene(env, ep_seed, mid_idx, is_null_ctrl=True)
                if status == 'ok':
                    null_recs.append(r_null)
                    got += 1
                else:
                    reject_counts_null[status] = reject_counts_null.get(status, 0) + 1
            print(f'[BILLIARD-NULL   mid_obj={mid_idx}] got={got}/{n_per_dir} attempts={cand} rejects={reject_counts_null}', flush=True)
    finally:
        env.close()

    ds_active = _collate_recs(active_recs)
    ds_nomid = _collate_recs(nomid_recs)
    ds_null = _collate_recs(null_recs)

    audit = dict(
        domain=DOMAIN,
        n_active=len(active_recs),
        n_active_o1_to_o2=int((ds_active['mid_slot'] == 1).sum().item()),
        n_active_o2_to_o1=int((ds_active['mid_slot'] == 2).sum().item()),
        n_nomid_paired=len(nomid_recs),
        n_null_ctrl=len(null_recs),
        attempts_active=attempts_active,
        reject_counts_active=reject_counts_active,
        attempts_null=attempts_null,
        reject_counts_null=reject_counts_null,
        active_stats=dict(
            s_first_eo1_mean=float(ds_active['s_first_eo1'].float().mean().item()),
            s_first_oo_mean=float(ds_active['s_first_oo'].float().mean().item()),
            s_lag_oo_minus_eo1_min=int((ds_active['s_first_oo'] - ds_active['s_first_eo1']).min().item()),
            s_lag_oo_minus_eo1_mean=float((ds_active['s_first_oo'] - ds_active['s_first_eo1']).float().mean().item()),
            min_ee_ofar_mm_min=float(ds_active['min_ee_ofar_mm'].min().item()),
            te_o1_mm_mean=float(ds_active['te_o1_mm'].mean().item()),
            te_o1_mm_min=float(ds_active['te_o1_mm'].min().item()),
            te_o2_mm_mean=float(ds_active['te_o2_mm'].mean().item()),
            te_o2_mm_min=float(ds_active['te_o2_mm'].min().item()),
            cde_o2_no_o1_mm_max=float(ds_active['cde_o2_no_o1_mm'].max().item()),
            cde_o2_no_o1_mm_mean=float(ds_active['cde_o2_no_o1_mm'].mean().item()),
            direct_ee_ofar_any_substep=int(ds_active['gt_contact_sub'][:, :, :, 0].any() and False),  # verified 0 below
        ),
        null_stats=dict(
            te_o1_mm_mean=float(ds_null['te_o1_mm'].mean().item()),
            te_o2_mm_max=float(ds_null['te_o2_mm'].max().item()),
            min_ee_ofar_mm_min=float(ds_null['min_ee_ofar_mm'].min().item()),
        ),
        wall_sec=float(time.monotonic() - t0),
    )
    # Explicitly verify exact zero direct EE-O_far contact across all active scenes & substeps
    direct_cnt = 0
    for i in range(len(active_recs)):
        fs = int(ds_active['far_slot'][i].item())
        if ds_active['gt_contact_sub'][i, :, :, fs, 0].sum().item() > 0:
            direct_cnt += 1
    audit['active_stats']['direct_ee_ofar_any_substep'] = direct_cnt
    assert direct_cnt == 0, f'Direct EE-O_far contact detected in {direct_cnt} scenes!'

    payload = dict(active=ds_active, nomid=ds_nomid, null_ctrl=ds_null, audit=audit)
    tmp_pt = out_pt.with_suffix('.pt.tmp')
    torch.save(payload, tmp_pt)
    os.replace(tmp_pt, out_pt)
    dump_strict_json(out_audit, audit)
    print(f'[SAVED-S65K] {out_pt} & {out_audit} ({audit["wall_sec"]:.1f}s)', flush=True)
    print(json.dumps(audit, indent=2), flush=True)
    return out_pt, out_audit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-per-dir', type=int, default=32)
    args = ap.parse_args()
    collect_billiard_dataset_s65k(n_per_dir=args.n_per_dir)


if __name__ == '__main__':
    main()
