"""Stage 57 Unified `frameskip=5` All-8-Domain Adapter & Pure `{PROPRIO + EE + OBJ + STATIC}` Graph Schema.

Directly implements ALL THREE user specifications cleanly without modifying Stage 48–56:
  1. Unified `frameskip = 5` Independent Native Action Blocks Across ALL 8 Benchmarks:
       - `fetch_push`:     `5 × 4D = 20D` (`FetchPushDense-v4`, 10 blocks = 50 native steps)
       - `fetch_slide`:    `5 × 4D = 20D` (`FetchSlideDense-v4`, 10 blocks = 50 native steps)
       - `ogbench_single`: `5 × 5D = 25D` (`cube-single-play-v0`, 40 blocks = 200 native steps)
       - `ogbench_double`: `5 × 5D = 25D` (`cube-double-play-v0`, 80 blocks = 400 native steps)
       - `pusht`:          `5 × 2D = 10D` (`PushTEnv`, 50 blocks = 250 native steps)
       - `cw_pushing`:     `5 × 9D = 45D` (`CausalWorld(skip_frame=50)`, 10 blocks = 50 native steps)
       - `cw_picking`:     `5 × 9D = 45D` (`CausalWorld(skip_frame=50)`, 10 blocks = 50 native steps)
       - `cw_stacking2`:   `5 × 9D = 45D` (`CausalWorld(skip_frame=50)`, 20 blocks = 100 native steps)
     ALL 8 domains share `H = 5` blocks = **25 native steps** (exact 1:1 horizon match to Fork-JEPA!).
  2. Lossless Pure-Graph Node Partition (`N_SLOTS_S57 = 7`, `STATE_DIM_S57 = 18`, `PROPRIO_DIM_S57 = 24`):
       - `role = [is_obj (passive dyn), is_ee (effector), is_static, is_proprio]`
       - Every single native observation channel (UR5e 6D joint pos/vel, TriFinger 9D joint pos/vel,
         Fetch grip/obj linear & angular vel + finger pos/vel, PushT 5D) sits losslessly on its true
         physical node (`OBJ`, `EE`, or `PROPRIO` Slot 6) — ZERO monolithic global `g_obs` shortcut!
  3. Structural Anti-Shortcut Mask (`build_structural_graph_mask`):
       - Allows `PROPRIO <-> EE`, `EE <-> EE`, `EE <-> OBJ`, `OBJ <-> OBJ`, `STATIC -> {EE, OBJ}`.
       - STRICTLY FORBIDS (`0.0`) `PROPRIO -> OBJ`, `OBJ -> PROPRIO`, `STATIC -> PROPRIO`, and `* -> STATIC`!
       - Guarantees robot proprioception / raw actions on `PROPRIO` can NEVER bypass `EE -> OBJ` contact!
"""
import math
import os
import subprocess

import numpy as np
import torch

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import (
    ACT_DIM_NODE,
    DOMAIN_TO_ID,
    HIST_LEN,
    MAX_ACT_DIM,
    MAX_OBS_DIM,
    OFFICIAL_DOMAINS_S54,
    OFFICIAL_SPEC_S54,
    PY310_PYTHON,
    _euler_xyz_to_rot6,
    _euler_xyz_to_rot6_torch,
    _id_rot6,
    _quat_wxyz_to_rot6,
    _quat_wxyz_to_rot6_torch,
    _quat_xyzw_to_rot6_torch,
    _recv_ipc,
    _send_ipc,
    pad_obs_raw,
    seed_hash31,
)
from whatif.stage57.official_py310_worker_s57 import (
    ACT_DIM_NODE_S57,
    N_SLOTS_S57,
    PROPRIO_DIM_S57,
    ROLE_DIM_S57,
    STATE_DIM_S57,
    pack_py310_pure_graph_nodes,
)

BLOCK_STEPS_S57 = 5                                  # UNIFIED frameskip=5 across ALL 8 domains!
BLOCK_FLAT_DIM_S57 = BLOCK_STEPS_S57 * MAX_ACT_DIM   # 5 * 9 = 45D
EVAL_SEEDS_S57_DISJOINT = [9000000 + i for i in range(32)]

_ENV_IDS_S57 = {
    'fetch_push': 'FetchPushDense-v4',
    'fetch_slide': 'FetchSlideDense-v4',
    'ogbench_single': 'cube-single-play-v0',
    'ogbench_double': 'cube-double-play-v0',
    'pusht': 'PushTEnv',
    'cw_pushing': 'pushing',
    'cw_picking': 'picking',
    'cw_stacking2': 'stacking2',
}

# Unified all-8-domain F=5 specification (preserving exact official env IDs, scales & native budgets!)
OFFICIAL_SPEC_S57 = {
    dom: {
        **OFFICIAL_SPEC_S54[dom],
        'env_id': _ENV_IDS_S57[dom],
        'frameskip': BLOCK_STEPS_S57,
        'native_max_steps': int(OFFICIAL_SPEC_S54[dom]['frameskip']) * int(OFFICIAL_SPEC_S54[dom]['max_steps']),
        'max_steps': max(1, (int(OFFICIAL_SPEC_S54[dom]['frameskip']) * int(OFFICIAL_SPEC_S54[dom]['max_steps'])) // BLOCK_STEPS_S57),
    }
    for dom in OFFICIAL_DOMAINS_S54
}


def block_act_dim_s57(domain):
    return BLOCK_STEPS_S57 * int(OFFICIAL_SPEC_S57[domain]['act_dim'])


def build_structural_graph_mask(role):
    """Exact pure-graph structural edge mask `M[b, i, j]` (directed edge `j -> i`, target `i`, source `j`).

    Role channels: `[0: OBJ(dyn), 1: EE(ctrl), 2: STATIC, 3: PROPRIO]`.
    STRICT ANTI-SHORTCUT TOPOLOGY:
      - `PROPRIO <-> EE` allowed
      - `EE <-> EE`, `EE <-> OBJ`, `OBJ <-> OBJ` allowed
      - `STATIC -> {EE, OBJ}` allowed
      - `PROPRIO -> OBJ = 0`, `OBJ -> PROPRIO = 0`, `STATIC -> PROPRIO = 0`, `* -> STATIC = 0`, self-loop = 0!
    """
    valid = (role.sum(dim=-1) > 0.5)
    is_obj = role[..., 0] > 0.5
    is_ee = role[..., 1] > 0.5
    is_sta = role[..., 2] > 0.5
    is_pro = role[..., 3] > 0.5

    # Target i (dim -2), Source j (dim -1)
    obj_i, ee_i, pro_i = is_obj.unsqueeze(-1), is_ee.unsqueeze(-1), is_pro.unsqueeze(-1)
    obj_j, ee_j, sta_j, pro_j = is_obj.unsqueeze(-2), is_ee.unsqueeze(-2), is_sta.unsqueeze(-2), is_pro.unsqueeze(-2)

    allow = (
        (pro_i & ee_j) | (ee_i & pro_j)          # PROPRIO <-> EE
        | (ee_i & ee_j)                          # EE <-> EE
        | (obj_i & ee_j) | (ee_i & obj_j)        # EE <-> OBJ
        | (obj_i & obj_j)                        # OBJ <-> OBJ
        | ((ee_i | obj_i) & sta_j)               # STATIC -> {EE, OBJ}
    )
    n = role.size(-2)
    no_self = ~torch.eye(n, device=role.device, dtype=torch.bool)
    pair_valid = valid.unsqueeze(-1) & valid.unsqueeze(-2) & no_self
    return (allow & pair_valid).to(role.dtype)


def pad_act_block_s57(a_block, act_dim, flat=False):
    """Pad `(..., 5, act_dim)` (flat=False) or `(..., 5*act_dim)` (flat=True) -> `(..., 5, 9)` + mask."""
    adim = int(act_dim)
    if torch.is_tensor(a_block):
        a = a_block.float()
        if flat:
            assert a.shape[-1] == BLOCK_STEPS_S57 * adim, f'Expected {BLOCK_STEPS_S57 * adim}, got {a.shape}'
            a = a.unflatten(-1, (BLOCK_STEPS_S57, adim))
        else:
            assert a.ndim >= 2 and a.shape[-2:] == (BLOCK_STEPS_S57, adim), f'Expected (...,5,{adim}), got {a.shape}'
        out = a.new_zeros((*a.shape[:-2], BLOCK_STEPS_S57, MAX_ACT_DIM))
        mask = a.new_zeros((*a.shape[:-2], BLOCK_STEPS_S57, MAX_ACT_DIM))
        out[..., :adim] = a.clamp(-1.0, 1.0)
        mask[..., :adim] = 1.0
        return out, mask

    a = np.asarray(a_block, dtype=np.float32)
    if flat:
        assert a.shape[-1] == BLOCK_STEPS_S57 * adim, f'Expected {BLOCK_STEPS_S57 * adim}, got {a.shape}'
        a = a.reshape(*a.shape[:-1], BLOCK_STEPS_S57, adim)
    else:
        assert a.ndim >= 2 and a.shape[-2:] == (BLOCK_STEPS_S57, adim), f'Expected (...,5,{adim}), got {a.shape}'
    out = np.zeros((*a.shape[:-2], BLOCK_STEPS_S57, MAX_ACT_DIM), dtype=np.float32)
    mask = np.zeros((*a.shape[:-2], BLOCK_STEPS_S57, MAX_ACT_DIM), dtype=np.float32)
    out[..., :adim] = np.clip(a, -1.0, 1.0)
    mask[..., :adim] = 1.0
    return out, mask


def block_raw_to_pure_graph_node_action(domain, a_block, flat=False):
    """Map action block `(..., 5, act_dim)` or flat `(..., 5*act_dim)` -> `(..., 5, 7, 10)` node actions.

    Actions apply ONLY to actuated robot nodes (`EE` and `PROPRIO` Slot 6); passive `OBJ` and `STATIC`
    nodes ALWAYS receive exact zero action (`0.0`). All 9D CausalWorld actions fit losslessly on `PROPRIO`!
    """
    adim = int(OFFICIAL_SPEC_S57[domain]['act_dim'])
    is_t = torch.is_tensor(a_block)
    if is_t:
        a = a_block.float()
        if flat:
            a = a.unflatten(-1, (BLOCK_STEPS_S57, adim))
        out = a.new_zeros((*a.shape[:-1], N_SLOTS_S57, ACT_DIM_NODE_S57))
    else:
        a = np.asarray(a_block, dtype=np.float32)
        if flat:
            a = a.reshape(*a.shape[:-1], BLOCK_STEPS_S57, adim)
        out = np.zeros((*a.shape[:-1], N_SLOTS_S57, ACT_DIM_NODE_S57), dtype=np.float32)

    if domain in ('fetch_push', 'fetch_slide'):
        out[..., 0, 0] = 1.0; out[..., 0, 1:5] = a[..., :4]
        out[..., 6, 0] = 1.0; out[..., 6, 1:5] = a[..., :4]
    elif domain in ('ogbench_single', 'ogbench_double'):
        out[..., 0, 0] = 1.0; out[..., 0, 1:6] = a[..., :5]
        out[..., 6, 0] = 1.0; out[..., 6, 1:6] = a[..., :5]
    elif domain == 'pusht':
        out[..., 1, 0] = 1.0; out[..., 1, 1:3] = a[..., :2]
    elif domain in ('cw_pushing', 'cw_picking'):
        for fi in range(3):
            out[..., 1 + fi, 0] = 1.0; out[..., 1 + fi, 1:4] = a[..., 3 * fi:3 * fi + 3]
        out[..., 6, 0] = 1.0; out[..., 6, 1:10] = a[..., :9]
    elif domain == 'cw_stacking2':
        for fi in range(3):
            out[..., 2 + fi, 0] = 1.0; out[..., 2 + fi, 1:4] = a[..., 3 * fi:3 * fi + 3]
        out[..., 6, 0] = 1.0; out[..., 6, 1:10] = a[..., :9]
    else:
        raise ValueError(f'Unknown domain={domain}')
    return out


def official_obs_to_pure_graph_torch(domain, obs_padded):
    """Differentiable lossless partition of raw `official_obs (..., 84)` -> `(x: (..., 7, 18), proprio: (..., 24))`!"""
    sp = OFFICIAL_SPEC_S57[domain]
    lead = obs_padded.shape[:-1]
    dev, dt = obs_padded.device, obs_padded.dtype
    x = torch.zeros((*lead, N_SLOTS_S57, STATE_DIM_S57), device=dev, dtype=dt)
    pro = torch.zeros((*lead, PROPRIO_DIM_S57), device=dev, dtype=dt)
    id6 = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], device=dev, dtype=dt)

    if domain in ('fetch_push', 'fetch_slide'):
        orig = torch.tensor(sp['origin'], device=dev, dtype=dt)
        sc = float(sp['scale'])
        x[..., 0, :3] = (obs_padded[..., 0:3] - orig) * sc
        x[..., 0, 3:9] = id6
        x[..., 0, 9:12] = obs_padded[..., 20:23] * sc
        x[..., 0, 15:17] = obs_padded[..., 9:11] * 10.0
        x[..., 1, :3] = (obs_padded[..., 3:6] - orig) * sc
        x[..., 1, 3:9] = _euler_xyz_to_rot6_torch(obs_padded[..., 11:14])
        x[..., 1, 9:12] = obs_padded[..., 14:17] * sc
        x[..., 1, 12:15] = obs_padded[..., 17:20]          # native obj angular velocity directly on OBJ node!
        x[..., 2, 2] = -0.05; x[..., 2, 3:9] = id6
        # PROPRIO Slot 6: full Fetch gripper pos/vel + finger pos/vel
        x[..., 6, :3] = x[..., 0, :3]; x[..., 6, 3:9] = id6
        pro[..., 0:3] = obs_padded[..., 0:3] - orig
        pro[..., 3:5] = obs_padded[..., 9:11] * 10.0
        pro[..., 5:8] = obs_padded[..., 20:23] * sc
        pro[..., 8:10] = obs_padded[..., 23:25] * 10.0
        return x, pro

    if domain in ('ogbench_single', 'ogbench_double'):
        k_cubes = int(sp['n_targets'])
        x[..., 0, :3] = obs_padded[..., 12:15]
        c_e, s_e = obs_padded[..., 15], obs_padded[..., 16]
        z0 = torch.zeros_like(c_e)
        x[..., 0, 3:9] = torch.stack([c_e, s_e, z0, -s_e, c_e, z0], dim=-1)
        x[..., 0, 15:17] = obs_padded[..., 17:19]
        for ci in range(k_cubes):
            off = 19 + 9 * ci
            x[..., 1 + ci, :3] = obs_padded[..., off:off + 3]
            x[..., 1 + ci, 3:9] = _quat_wxyz_to_rot6_torch(obs_padded[..., off + 3:off + 7])
            x[..., 1 + ci, 15:17] = obs_padded[..., off + 7:off + 9]  # native cube yaw cos/sin!
        x[..., 5, 2] = -0.10; x[..., 5, 3:9] = id6
        # PROPRIO Slot 6: ALL 6D UR5e joint pos + 6D joint vel + gripper state/vel!
        x[..., 6, :3] = obs_padded[..., 12:15]; x[..., 6, 3:9] = id6
        pro[..., 0:12] = obs_padded[..., 0:12]
        pro[..., 12:14] = obs_padded[..., 17:19]
        return x, pro

    if domain == 'pusht':
        x[..., 0, 0:2] = (obs_padded[..., 2:4] - 256.0) / 100.0
        ang = obs_padded[..., 4]
        ca, sa, z0 = torch.cos(ang), torch.sin(ang), torch.zeros_like(ang)
        x[..., 0, 3:9] = torch.stack([ca, sa, z0, -sa, ca, z0], dim=-1)
        x[..., 1, 0:2] = (obs_padded[..., 0:2] - 256.0) / 100.0
        x[..., 1, 3:9] = id6
        walls = [((256.0, 5.0), 0.0), ((5.0, 256.0), math.pi / 2.0),
                 ((507.0, 256.0), -math.pi / 2.0), ((256.0, 507.0), math.pi)]
        for wi, ((wx, wy), wang) in enumerate(walls):
            x[..., 2 + wi, 0] = (wx - 256.0) / 100.0
            x[..., 2 + wi, 1] = (wy - 256.0) / 100.0
            cw, sw = math.cos(wang), math.sin(wang)
            x[..., 2 + wi, 3:9] = torch.tensor([cw, sw, 0.0, -sw, cw, 0.0], device=dev, dtype=dt)
        return x, pro

    if domain in ('cw_pushing', 'cw_picking', 'cw_stacking2'):
        sc = float(sp['scale'])
        ef = obs_padded[..., 19:28].unflatten(-1, (3, 3)) * sc
        pro[..., 0] = obs_padded[..., 0]
        pro[..., 1:10] = obs_padded[..., 1:10]
        pro[..., 10:19] = obs_padded[..., 10:19]
        x[..., 6, :3] = ef.mean(dim=-2); x[..., 6, 3:9] = id6
        if domain == 'cw_stacking2':
            x[..., 0, :3] = obs_padded[..., 32:35] * sc
            x[..., 0, 3:9] = _quat_xyzw_to_rot6_torch(obs_padded[..., 35:39])
            x[..., 0, 9:12] = obs_padded[..., 39:42] * sc
            x[..., 0, 12:15] = obs_padded[..., 42:45]
            x[..., 0, 15:18] = obs_padded[..., 29:32] * sc
            x[..., 1, :3] = obs_padded[..., 49:52] * sc
            x[..., 1, 3:9] = _quat_xyzw_to_rot6_torch(obs_padded[..., 52:56])
            x[..., 1, 9:12] = obs_padded[..., 56:59] * sc
            x[..., 1, 12:15] = obs_padded[..., 59:62]
            x[..., 1, 15:18] = obs_padded[..., 46:49] * sc
            for fi in range(3):
                x[..., 2 + fi, :3] = ef[..., fi, :]; x[..., 2 + fi, 3:9] = id6
            x[..., 5, 3:9] = id6
        else:
            x[..., 0, :3] = obs_padded[..., 32:35] * sc
            x[..., 0, 3:9] = _quat_xyzw_to_rot6_torch(obs_padded[..., 35:39])
            x[..., 0, 9:12] = obs_padded[..., 39:42] * sc
            x[..., 0, 12:15] = obs_padded[..., 42:45]
            x[..., 0, 15:18] = obs_padded[..., 29:32] * sc
            for fi in range(3):
                x[..., 1 + fi, :3] = ef[..., fi, :]; x[..., 1 + fi, 3:9] = id6
            x[..., 4, 3:9] = id6
        return x, pro

    raise ValueError(f'Unknown domain={domain}')


def _rot6_to_mat_torch(r6):
    """Gram-Schmidt 6D rotation `[c0(3), c1(3)]` -> exact `SO(3)` matrix `(..., 3, 3)`."""
    c0 = r6[..., 0:3]
    c0 = c0 / c0.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    c1 = r6[..., 3:6]
    c1 = c1 - (c0 * c1).sum(dim=-1, keepdim=True) * c0
    c1 = c1 / c1.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    c2 = torch.cross(c0, c1, dim=-1)
    return torch.stack([c0, c1, c2], dim=-1)


def _rot6_to_euler_xyz_torch(r6):
    """Exact inverse of `_euler_xyz_to_rot6_torch` (`R = Rz(rz) @ Ry(ry) @ Rx(rx)`) -> `(rx, ry, rz)`."""
    R = _rot6_to_mat_torch(r6)
    sy = (-R[..., 2, 0]).clamp(-1.0, 1.0)
    ry = torch.asin(sy)
    cy = torch.cos(ry)
    non_sing = cy.abs() > 1e-6
    rx = torch.where(non_sing, torch.atan2(R[..., 2, 1], R[..., 2, 2]), torch.zeros_like(ry))
    rz = torch.where(non_sing, torch.atan2(R[..., 1, 0], R[..., 0, 0]), torch.atan2(-R[..., 0, 1], R[..., 1, 1]))
    return torch.stack([rx, ry, rz], dim=-1)


def _rot6_to_quat_wxyz_torch(r6):
    """Exact Shepperd-method inverse of `_quat_wxyz_to_rot6_torch` -> unit quaternion `[w, x, y, z]` (unique up to ±q in SO(3))."""
    R = _rot6_to_mat_torch(r6)
    r00, r01, r02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
    r10, r11, r12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
    r20, r21, r22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]
    t0 = (1.0 + r00 + r11 + r22).clamp_min(1e-12).sqrt() * 2.0
    q0 = torch.stack([0.25 * t0, (r21 - r12) / t0, (r02 - r20) / t0, (r10 - r01) / t0], dim=-1)
    t1 = (1.0 + r00 - r11 - r22).clamp_min(1e-12).sqrt() * 2.0
    q1 = torch.stack([(r21 - r12) / t1, 0.25 * t1, (r01 + r10) / t1, (r02 + r20) / t1], dim=-1)
    t2 = (1.0 + r11 - r00 - r22).clamp_min(1e-12).sqrt() * 2.0
    q2 = torch.stack([(r02 - r20) / t2, (r01 + r10) / t2, 0.25 * t2, (r12 + r21) / t2], dim=-1)
    t3 = (1.0 + r22 - r00 - r11).clamp_min(1e-12).sqrt() * 2.0
    q3 = torch.stack([(r10 - r01) / t3, (r02 + r20) / t3, (r12 + r21) / t3, 0.25 * t3], dim=-1)
    scores = torch.stack([r00 + r11 + r22, r00, r11, r22], dim=-1)
    best = scores.argmax(dim=-1)
    cand = torch.stack([q0, q1, q2, q3], dim=-2)
    idx = best[..., None, None].expand(*best.shape, 1, 4)
    q = cand.gather(-2, idx).squeeze(-2)
    return q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def pure_graph_to_official_obs_torch(domain, x, pro):
    """Inverse map from pure-graph `(x: (..., 7, 18), pro: (..., 24))` back to native dynamics `obs_padded (..., 84)`.

    Reconstructs ALL non-goal physical dynamics channels directly in native units & native rotation parameterizations
    (Euler XYZ on Fetch, unit quat wxyz on OGBench, unit quat xyzw on CausalWorld, angle theta on PushT).
    External task-goal tails (`Fetch desired_goal[28:31]`, `OGB inf['goal']`, `CW goal_block` & const `block_type`)
    are intentionally excluded from the dynamics graph and remain 0.0 here.
    """
    sp = OFFICIAL_SPEC_S57[domain]
    lead = x.shape[:-2]
    dev, dt = x.device, x.dtype
    obs = torch.zeros((*lead, MAX_OBS_DIM), device=dev, dtype=dt)

    if domain in ('fetch_push', 'fetch_slide'):
        orig = torch.tensor(sp['origin'], device=dev, dtype=dt)
        sc = float(sp['scale'])
        grip_pos = x[..., 0, :3] / sc + orig
        obj_pos = x[..., 1, :3] / sc + orig
        obs[..., 0:3] = grip_pos
        obs[..., 3:6] = obj_pos
        obs[..., 6:9] = obj_pos - grip_pos
        obs[..., 9:11] = pro[..., 3:5] / 10.0
        obs[..., 11:14] = _rot6_to_euler_xyz_torch(x[..., 1, 3:9])
        obs[..., 14:17] = x[..., 1, 9:12] / sc
        obs[..., 17:20] = x[..., 1, 12:15]
        obs[..., 20:23] = pro[..., 5:8] / sc
        obs[..., 23:25] = pro[..., 8:10] / 10.0
        obs[..., 25:28] = obj_pos  # achieved_goal == obj_pos
        return obs

    if domain in ('ogbench_single', 'ogbench_double'):
        k_cubes = int(sp['n_targets'])
        obs[..., 0:12] = pro[..., 0:12]
        obs[..., 12:15] = x[..., 0, :3]
        obs[..., 15:17] = x[..., 0, 3:5]
        obs[..., 17:19] = pro[..., 12:14]
        for ci in range(k_cubes):
            off = 19 + 9 * ci
            obs[..., off:off + 3] = x[..., 1 + ci, :3]
            obs[..., off + 3:off + 7] = _rot6_to_quat_wxyz_torch(x[..., 1 + ci, 3:9])
            obs[..., off + 7:off + 9] = x[..., 1 + ci, 15:17]
        return obs

    if domain == 'pusht':
        obs[..., 0:2] = x[..., 1, :2] * 100.0 + 256.0
        obs[..., 2:4] = x[..., 0, :2] * 100.0 + 256.0
        obs[..., 4] = torch.atan2(x[..., 0, 4], x[..., 0, 3])
        return obs

    if domain in ('cw_pushing', 'cw_picking', 'cw_stacking2'):
        sc = float(sp['scale'])
        n_obj = 2 if domain == 'cw_stacking2' else 1
        ef_start = 2 if domain == 'cw_stacking2' else 1
        obs[..., 0] = pro[..., 0]
        obs[..., 1:10] = pro[..., 1:10]
        obs[..., 10:19] = pro[..., 10:19]
        for fi in range(3):
            obs[..., 19 + 3 * fi:22 + 3 * fi] = x[..., ef_start + fi, :3] / sc
        for oi in range(n_obj):
            off = 28 + 17 * oi
            obs[..., off + 1:off + 4] = x[..., oi, 15:18] / sc
            obs[..., off + 4:off + 7] = x[..., oi, :3] / sc
            qwxyz = _rot6_to_quat_wxyz_torch(x[..., oi, 3:9])
            obs[..., off + 7:off + 11] = torch.cat([qwxyz[..., 1:4], qwxyz[..., 0:1]], dim=-1)  # xyzw
            obs[..., off + 11:off + 14] = x[..., oi, 9:12] / sc
            obs[..., off + 14:off + 17] = x[..., oi, 12:15]
        return obs

    raise ValueError(f'Unknown domain={domain}')


class OfficialEnvS57:
    """Unified `frameskip=5` Official 8-Benchmark Adapter exporting Pure `{PROPRIO + EE + OBJ + STATIC}` Nodes."""

    def __init__(self, domain, frameskip=BLOCK_STEPS_S57):
        assert domain in OFFICIAL_SPEC_S57, f'Unknown domain={domain}'
        self.domain = str(domain)
        self.domain_id = int(DOMAIN_TO_ID[domain])
        self.spec = OFFICIAL_SPEC_S57[domain]
        self.act_dim = int(self.spec['act_dim'])
        self.frameskip = int(frameskip)
        self.native_max_steps = int(self.spec['native_max_steps'])
        self.max_steps = max(1, self.native_max_steps // self.frameskip)
        self.scale = float(self.spec['scale'])
        self.origin = np.asarray(self.spec['origin'], dtype=np.float32)
        self.step_count = 0
        self._env = None
        self._proc = None
        self._last_obs = None
        self._last_ent = None
        self._last_goal = None

        if domain in ('fetch_push', 'fetch_slide'):
            import gymnasium as gym
            import gymnasium_robotics  # noqa: F401
            self._env = gym.make(self.spec['env_id'], max_episode_steps=self.native_max_steps)
        elif domain in ('ogbench_single', 'ogbench_double'):
            import ogbench
            self._env = ogbench.make_env_and_datasets(self.spec['env_id'], env_only=True)
        else:
            env_vars = dict(
                os.environ,
                PYTHONPATH=f"{ROOT / 'work/stage7/upstream/pusht'}{os.pathsep}{ROOT}",
                OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                SDL_VIDEODRIVER='dummy', PYGAME_HIDE_SUPPORT_PROMPT='1',
            )
            self._proc = subprocess.Popen(
                [PY310_PYTHON, '-u', '-m', 'whatif.stage57.official_py310_worker_s57'],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                env=env_vars, cwd=str(ROOT),
            )

    def close(self):
        if self._env is not None:
            try:
                self._env.close()
            except Exception:
                pass
            self._env = None
        if self._proc is not None:
            try:
                _send_ipc(self._proc, ('quit',))
                self._proc.wait(timeout=3.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None

    def _fetch_to_graph(self, o_dict):
        ob = np.asarray(o_dict['observation'], dtype=np.float32)
        dg = np.asarray(o_dict['desired_goal'], dtype=np.float32)
        x = np.zeros((N_SLOTS_S57, STATE_DIM_S57), dtype=np.float32)
        pro = np.zeros((PROPRIO_DIM_S57,), dtype=np.float32)
        x[0, :3] = (ob[0:3] - self.origin) * self.scale; x[0, 3:9] = _id_rot6()
        x[0, 9:12] = ob[20:23] * self.scale; x[0, 15:17] = ob[9:11] * 10.0
        x[1, :3] = (ob[3:6] - self.origin) * self.scale; x[1, 3:9] = _euler_xyz_to_rot6(ob[11:14])
        x[1, 9:12] = ob[14:17] * self.scale; x[1, 12:15] = ob[17:20]  # native obj ang_vel!
        x[2, :3] = [0.0, 0.0, -0.05]; x[2, 3:9] = _id_rot6()
        x[6, :3] = x[0, :3]; x[6, 3:9] = _id_rot6()
        pro[0:3] = ob[0:3] - self.origin
        pro[3:5] = ob[9:11] * 10.0
        pro[5:8] = ob[20:23] * self.scale
        pro[8:10] = ob[23:25] * 10.0

        role = np.zeros((N_SLOTS_S57, ROLE_DIM_S57), dtype=np.float32)
        role[0] = [0, 1, 0, 0]; role[1] = [1, 0, 0, 0]; role[2] = [0, 0, 1, 0]; role[6] = [0, 0, 0, 1]
        geom = np.zeros((N_SLOTS_S57, 6), dtype=np.float32)
        geom[0] = [-0.15, -0.15, -0.15, 0.15, 0.15, 0.15]
        geom[1] = [-0.15, -0.15, -0.12, 0.15, 0.15, 0.12]
        geom[2] = [-2.5, -2.5, -0.1, 2.5, 2.5, 0.0]
        geom[6] = [-0.30, -0.30, -0.30, 0.30, 0.30, 0.30]
        parts = np.zeros((N_SLOTS_S57, 2, 6), dtype=np.float32); parts[:, 0] = geom
        pmask = np.zeros((N_SLOTS_S57, 2), dtype=np.float32); pmask[[0, 1, 2, 6], 0] = 1.0
        ctrl = np.zeros((N_SLOTS_S57,), dtype=np.float32); ctrl[[0, 6]] = 1.0
        goal_blocks = np.zeros((2, 9), dtype=np.float32)
        goal_blocks[0, :3] = (dg - self.origin) * self.scale; goal_blocks[0, 3:9] = _id_rot6()
        return dict(
            x=x, proprio=pro, role=role, geom=geom, parts=parts, part_mask=pmask,
            ctrl_mask=ctrl, goal_blocks=goal_blocks, n_targets=1, goal=goal_blocks[0].copy(),
        )

    def _ogb_to_graph(self, o_vec, g_vec):
        ob = np.asarray(o_vec, dtype=np.float32)
        gv = np.asarray(g_vec, dtype=np.float32)
        k_cubes = int(self.spec['n_targets'])
        x = np.zeros((N_SLOTS_S57, STATE_DIM_S57), dtype=np.float32)
        pro = np.zeros((PROPRIO_DIM_S57,), dtype=np.float32)
        x[0, :3] = ob[12:15]
        c_e, s_e = float(ob[15]), float(ob[16])
        x[0, 3:9] = [c_e, s_e, 0.0, -s_e, c_e, 0.0]
        x[0, 15:17] = ob[17:19]
        x[6, :3] = ob[12:15]; x[6, 3:9] = _id_rot6()
        pro[0:12] = ob[0:12]     # ALL 6D joint pos + 6D joint vel!
        pro[12:14] = ob[17:19]   # gripper opening + vel/contact!

        role = np.zeros((N_SLOTS_S57, ROLE_DIM_S57), dtype=np.float32)
        geom = np.zeros((N_SLOTS_S57, 6), dtype=np.float32)
        role[0] = [0, 1, 0, 0]; geom[0] = [-0.25, -0.25, -0.25, 0.25, 0.25, 0.25]
        role[6] = [0, 0, 0, 1]; geom[6] = [-0.50, -0.50, -0.50, 0.50, 0.50, 0.50]
        goal_blocks = np.zeros((2, 9), dtype=np.float32)
        for ci in range(k_cubes):
            off = 19 + 9 * ci
            x[1 + ci, :3] = ob[off:off + 3]
            x[1 + ci, 3:9] = _quat_wxyz_to_rot6(ob[off + 3:off + 7])
            x[1 + ci, 15:17] = ob[off + 7:off + 9]
            role[1 + ci] = [1, 0, 0, 0]; geom[1 + ci] = [-0.20, -0.20, -0.20, 0.20, 0.20, 0.20]
            goal_blocks[ci, :3] = gv[off:off + 3]
            goal_blocks[ci, 3:9] = _quat_wxyz_to_rot6(gv[off + 3:off + 7])
        x[5, :3] = [0.0, 0.0, -0.10]; x[5, 3:9] = _id_rot6()
        role[5] = [0, 0, 1, 0]; geom[5] = [-3.0, -3.0, -0.1, 3.0, 3.0, 0.0]
        present = (role.sum(axis=-1) > 0.5).astype(np.float32)
        parts = np.zeros((N_SLOTS_S57, 2, 6), dtype=np.float32); parts[:, 0] = geom
        pmask = np.zeros((N_SLOTS_S57, 2), dtype=np.float32); pmask[:, 0] = present
        ctrl = np.zeros((N_SLOTS_S57,), dtype=np.float32); ctrl[[0, 6]] = 1.0
        return dict(
            x=x, proprio=pro, role=role, geom=geom, parts=parts, part_mask=pmask,
            ctrl_mask=ctrl, goal_blocks=goal_blocks, n_targets=k_cubes, goal=goal_blocks[0].copy(),
        )

    def _unpack_block(self, action_block):
        a = np.asarray(action_block, dtype=np.float32)
        if a.ndim == 1:
            if a.size == self.frameskip * self.act_dim:
                a = a.reshape(self.frameskip, self.act_dim)
            else:
                raise ValueError(f'Strict F={self.frameskip} block required for {self.domain}, got {a.shape}')
        elif a.ndim == 2:
            assert a.shape == (self.frameskip, self.act_dim), f'Expected {(self.frameskip, self.act_dim)}, got {a.shape}'
        else:
            raise ValueError(f'Invalid action block ndim={a.ndim}')
        return np.clip(a, -1.0, 1.0)

    def reset(self, seed=0):
        rng_st = np.random.get_state()
        self.step_count = 0
        try:
            h_seed = seed_hash31(seed)
            if self.domain in ('fetch_push', 'fetch_slide'):
                o_d, _ = self._env.reset(seed=h_seed)
                flat_o = np.concatenate([o_d['observation'], o_d['achieved_goal'], o_d['desired_goal']]).astype(np.float32)
                ent = self._fetch_to_graph(o_d)
                self._last_goal = o_d['desired_goal'].astype(np.float32)
            elif self.domain in ('ogbench_single', 'ogbench_double'):
                task_id = 1 + (int(seed) % 5)
                o_v, inf = self._env.reset(seed=h_seed, options=dict(task_id=task_id))
                g_v = np.asarray(inf['goal'], dtype=np.float32)
                flat_o = np.concatenate([np.asarray(o_v, dtype=np.float32), g_v]).astype(np.float32)
                ent = self._ogb_to_graph(o_v, g_v)
                self._last_goal = g_v
            else:
                _send_ipc(self._proc, ('reset', self.domain, int(h_seed), self.frameskip))
                r = _recv_ipc(self._proc)
                flat_o = np.asarray(r['obs'], dtype=np.float32)
                ent = {
                    k: (int(r[k]) if k == 'n_targets' else np.asarray(r[k], dtype=np.float32))
                    for k in ('x', 'proprio', 'role', 'geom', 'parts', 'part_mask', 'ctrl_mask', 'goal_blocks', 'n_targets', 'goal')
                }
                self._last_goal = ent['goal_blocks']
            self._last_obs = flat_o
            self._last_ent = ent
        finally:
            np.random.set_state(rng_st)

        obs_pad, _ = pad_obs_raw(flat_o)
        self._obs_hist = np.repeat(obs_pad[None], HIST_LEN, axis=0)
        self._ent_hist = np.repeat(ent['x'][None], HIST_LEN, axis=0)
        self._pro_hist = np.repeat(ent['proprio'][None], HIST_LEN, axis=0)
        self._act_hist_raw = np.zeros((HIST_LEN - 1, BLOCK_STEPS_S57, MAX_ACT_DIM), dtype=np.float32)
        self._act_hist_node = np.zeros((HIST_LEN - 1, BLOCK_STEPS_S57, N_SLOTS_S57, ACT_DIM_NODE_S57), dtype=np.float32)
        self._hist_valid = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        return self._pack_obs(flat_o, ent)

    def _pack_obs(self, flat_o, ent):
        obs_pad, obs_mask = pad_obs_raw(flat_o)
        _, act_block_mask = pad_act_block_s57(np.zeros((self.frameskip, self.act_dim), dtype=np.float32), self.act_dim)
        return dict(
            domain=self.domain,
            domain_id=int(self.domain_id),
            block_steps=int(self.frameskip),
            official_obs=flat_o.copy(),
            obs_pad=obs_pad,
            obs_mask=obs_mask,
            act_block_mask=act_block_mask,
            obs_hist=self._obs_hist.copy(),
            ent_hist=self._ent_hist.copy(),
            pro_hist=self._pro_hist.copy(),
            act_hist_raw=self._act_hist_raw.copy(),
            act_hist_node=self._act_hist_node.copy(),
            hist_valid=self._hist_valid.copy(),
            x=ent['x'].copy(),
            proprio=ent['proprio'].copy(),
            role=ent['role'].copy(),
            geom=ent['geom'].copy(),
            parts=ent['parts'].copy(),
            part_mask=ent['part_mask'].copy(),
            ctrl_mask=ent['ctrl_mask'].copy(),
            goal=ent['goal'].copy(),
            goal_blocks=ent['goal_blocks'].copy(),
            n_targets=int(ent['n_targets']),
            step_count=int(self.step_count),
            max_steps=int(self.max_steps),
        )

    def _push_history(self, flat_o, ent, a_block):
        obs_pad, _ = pad_obs_raw(flat_o)
        a_blk_pad, _ = pad_act_block_s57(a_block, self.act_dim)
        a_blk_node = block_raw_to_pure_graph_node_action(self.domain, a_block)
        self._obs_hist = np.concatenate([self._obs_hist[1:], obs_pad[None]], axis=0)
        self._ent_hist = np.concatenate([self._ent_hist[1:], ent['x'][None]], axis=0)
        self._pro_hist = np.concatenate([self._pro_hist[1:], ent['proprio'][None]], axis=0)
        self._act_hist_raw = np.concatenate([self._act_hist_raw[1:], a_blk_pad[None]], axis=0)
        self._act_hist_node = np.concatenate([self._act_hist_node[1:], a_blk_node[None]], axis=0)
        self._hist_valid = np.concatenate([self._hist_valid[1:], np.array([1.0], dtype=np.float32)], axis=0)

    def _snapshot_mujoco(self):
        uw = self._env.unwrapped
        snap = dict(
            qpos=uw.data.qpos.copy(), qvel=uw.data.qvel.copy(),
            ctrl=uw.data.ctrl.copy() if hasattr(uw.data, 'ctrl') else None,
            mocap_pos=uw.data.mocap_pos.copy() if uw.model.nmocap > 0 else None,
            mocap_quat=uw.data.mocap_quat.copy() if uw.model.nmocap > 0 else None,
            elapsed=getattr(self._env, '_elapsed_steps', 0),
            last_obs=self._last_obs.copy(),
            last_ent={k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in self._last_ent.items()},
            step_count=int(self.step_count),
            obs_hist=self._obs_hist.copy(), ent_hist=self._ent_hist.copy(), pro_hist=self._pro_hist.copy(),
            act_hist_raw=self._act_hist_raw.copy(), act_hist_node=self._act_hist_node.copy(),
            hist_valid=self._hist_valid.copy(),
        )
        return snap

    def _restore_mujoco(self, snap):
        import mujoco
        uw = self._env.unwrapped
        uw.data.qpos[:] = snap['qpos']
        uw.data.qvel[:] = snap['qvel']
        if snap['ctrl'] is not None:
            uw.data.ctrl[:] = snap['ctrl']
        if snap['mocap_pos'] is not None:
            uw.data.mocap_pos[:] = snap['mocap_pos']
            uw.data.mocap_quat[:] = snap['mocap_quat']
        mujoco.mj_forward(uw.model, uw.data)
        if hasattr(self._env, '_elapsed_steps'):
            self._env._elapsed_steps = int(snap['elapsed'])
        self._last_obs = snap['last_obs'].copy()
        self._last_ent = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in snap['last_ent'].items()}
        self.step_count = int(snap['step_count'])
        self._obs_hist = snap['obs_hist'].copy(); self._ent_hist = snap['ent_hist'].copy(); self._pro_hist = snap['pro_hist'].copy()
        self._act_hist_raw = snap['act_hist_raw'].copy(); self._act_hist_node = snap['act_hist_node'].copy()
        self._hist_valid = snap['hist_valid'].copy()

    def snapshot_state(self):
        if self._proc is None:
            return ('mujoco', self._snapshot_mujoco())
        _send_ipc(self._proc, ('snapshot',))
        w_snap = _recv_ipc(self._proc)
        return ('py310', dict(
            w_snap=w_snap, last_obs=self._last_obs.copy(),
            last_ent={k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in self._last_ent.items()},
            step_count=int(self.step_count),
            obs_hist=self._obs_hist.copy(), ent_hist=self._ent_hist.copy(), pro_hist=self._pro_hist.copy(),
            act_hist_raw=self._act_hist_raw.copy(), act_hist_node=self._act_hist_node.copy(),
            hist_valid=self._hist_valid.copy(),
        ))

    def restore_state(self, snap_pair):
        kind, snap = snap_pair
        if kind == 'mujoco':
            self._restore_mujoco(snap)
        else:
            _send_ipc(self._proc, ('restore', snap['w_snap']))
            _ = _recv_ipc(self._proc)
            self._last_obs = snap['last_obs'].copy()
            self._last_ent = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in snap['last_ent'].items()}
            self.step_count = int(snap['step_count'])
            self._obs_hist = snap['obs_hist'].copy(); self._ent_hist = snap['ent_hist'].copy(); self._pro_hist = snap['pro_hist'].copy()
            self._act_hist_raw = snap['act_hist_raw'].copy(); self._act_hist_node = snap['act_hist_node'].copy()
            self._hist_valid = snap['hist_valid'].copy()
        return self._pack_obs(self._last_obs, self._last_ent)

    def _step_mujoco_once(self, a_blk):
        tot_r, last_succ, last_sparse = 0.0, 0.0, 0.0
        term_any, trunc_any = False, False
        flat_o, ent = self._last_obs, self._last_ent
        for si in range(self.frameskip):
            a = a_blk[si]
            if self.domain in ('fetch_push', 'fetch_slide'):
                o_d, r, term, trunc, inf = self._env.step(a)
                flat_o = np.concatenate([o_d['observation'], o_d['achieved_goal'], o_d['desired_goal']]).astype(np.float32)
                ent = self._fetch_to_graph(o_d)
                tot_r += float(r)
                last_succ = float(inf.get('is_success', 0.0))
                last_sparse = float(0.0 if last_succ > 0.5 else -1.0)
            else:
                o_v, r, term, trunc, inf = self._env.step(a)
                flat_o = np.concatenate([np.asarray(o_v, dtype=np.float32), self._last_goal]).astype(np.float32)
                ent = self._ogb_to_graph(o_v, self._last_goal)
                tot_r += float(r)
                last_succ = float(inf.get('success', 0.0))
                last_sparse = float(r)
            term_any = term_any or bool(term)
            trunc_any = trunc_any or bool(trunc)
            if term_any or trunc_any:
                break
        return flat_o, tot_r, term_any, trunc_any, last_succ, last_sparse, ent

    def step(self, norm_action_block):
        a_blk = self._unpack_block(norm_action_block)
        if self._proc is None:
            flat_o, off_r, term, trunc_n, succ, sp_r, ent = self._step_mujoco_once(a_blk)
            self._last_obs = flat_o
            self._last_ent = ent
            self._push_history(flat_o, ent, a_blk)
            self.step_count += 1
            trunc = bool(trunc_n or (self.step_count >= self.max_steps))
            info = dict(
                official_reward=float(off_r), official_sparse_reward=float(sp_r),
                official_success=float(succ), official_frac_success=float(succ),
                step_count=int(self.step_count), TimeLimit_truncated=bool(trunc and not term),
            )
            return self._pack_obs(flat_o, ent), float(off_r), bool(term), trunc, info

        _send_ipc(self._proc, ('step', a_blk))
        res_d, off_r, term, trunc, info = _recv_ipc(self._proc)
        flat_o = np.asarray(res_d['obs'], dtype=np.float32)
        ent = {
            k: (int(res_d[k]) if k == 'n_targets' else np.asarray(res_d[k], dtype=np.float32))
            for k in ('x', 'proprio', 'role', 'geom', 'parts', 'part_mask', 'ctrl_mask', 'goal_blocks', 'n_targets', 'goal')
        }
        self._last_obs = flat_o
        self._last_ent = ent
        self._push_history(flat_o, ent, a_blk)
        self.step_count += 1
        info['official_sparse_reward'] = float(info['official_success'])
        return self._pack_obs(flat_o, ent), float(off_r), bool(term), bool(trunc), info

    def rollout_fork_trajectories(self, norm_seqs_khfa):
        seqs = np.clip(np.asarray(norm_seqs_khfa, dtype=np.float32), -1.0, 1.0)
        if seqs.ndim == 3 and seqs.shape[-1] == self.frameskip * self.act_dim:
            seqs = seqs.reshape(seqs.shape[0], seqs.shape[1], self.frameskip, self.act_dim)
        assert seqs.ndim == 4 and seqs.shape[2:] == (self.frameskip, self.act_dim), f'Bad fork shape {seqs.shape}'
        k_cnt, h_len = seqs.shape[:2]
        obs_pad_out = np.zeros((k_cnt, h_len, MAX_OBS_DIM), dtype=np.float32)
        if self._proc is not None:
            _send_ipc(self._proc, ('fork_traj', seqs))
            obs_kh, ent_kh, pro_kh, rew_kh, frac_kh, succ_kh = _recv_ipc(self._proc)
            obs_kh = np.asarray(obs_kh, dtype=np.float32)
            obs_pad_out[:, :, :obs_kh.shape[-1]] = obs_kh
            return (
                obs_pad_out, np.asarray(ent_kh, dtype=np.float32), np.asarray(pro_kh, dtype=np.float32),
                np.asarray(rew_kh, dtype=np.float32), np.asarray(frac_kh, dtype=np.float32), np.asarray(succ_kh, dtype=np.float32),
            )

        snap = self._snapshot_mujoco()
        ent_out = np.zeros((k_cnt, h_len, N_SLOTS_S57, STATE_DIM_S57), dtype=np.float32)
        pro_out = np.zeros((k_cnt, h_len, PROPRIO_DIM_S57), dtype=np.float32)
        rew_out = np.zeros((k_cnt, h_len), dtype=np.float32)
        frac_out = np.zeros((k_cnt, h_len), dtype=np.float32)
        succ_out = np.zeros((k_cnt, h_len), dtype=np.float32)
        for ki in range(k_cnt):
            self._restore_mujoco(snap)
            for ti in range(h_len):
                flat_o, off_r, _, _, succ, _, ent = self._step_mujoco_once(seqs[ki, ti])
                self._last_obs = flat_o
                self._last_ent = ent
                obs_pad_out[ki, ti, :len(flat_o)] = flat_o
                ent_out[ki, ti] = ent['x']
                pro_out[ki, ti] = ent['proprio']
                rew_out[ki, ti] = off_r
                frac_out[ki, ti] = succ
                succ_out[ki, ti] = succ
        self._restore_mujoco(snap)
        return obs_pad_out, ent_out, pro_out, rew_out, frac_out, succ_out
