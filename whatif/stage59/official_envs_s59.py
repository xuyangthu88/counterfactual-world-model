"""Stage 59 Bug-Fixed Official 8-Benchmark Adapter & Lossless `{PROPRIO + EE + OBJ + STATIC}` Graph Schema.

Fixes EVERY environment/schema/termination bug identified in `background_audit_20261214_041339_report.json`
cleanly in `whatif/stage59/` without modifying Stage 48–58 files:
  1. Fetch Euler Angle Convention (`gymnasium_robotics.utils.rotations.euler2mat` = `R_x(rx) @ R_y(ry) @ R_z(rz)`):
     - Fixes Stage 54–58's `R_z @ R_y @ R_x` mismatch (which caused up to `1.91` rot6 element error on FetchPush/Slide!).
     - Both forward (`_fetch_euler_to_rot6`, `_fetch_euler_to_rot6_torch`) and inverse (`_rot6_to_fetch_euler_torch`)
       match `gymnasium_robotics.utils.rotations` to `< 1e-5`!
  2. Fetch World-Frame Passive-Object Velocity:
     - Upstream Fetch `obs[14:17] = obj_velp_world * dt - grip_velp_world * dt` (`obs[20:23] = grip_velp_world * dt`).
     - Stage 59 stores TRUE world-frame object velocity `x[1, 9:12] = (obs[14:17] + obs[20:23]) * sc` on the passive
       `OBJ` node (zero when object is untouched instead of `-grip_velp`!), and losslessly inverts back to native
       relative `obs[14:17] = (x[1, 9:12] - pro[5:8]) / sc` (`< 1e-6` exact roundtrip!).
  3. Exact Programmatic `scale_to_phys = 1.0 / OFFICIAL_SPEC_S59[dom]['scale']`:
     - Fixes Stage 57/58's FetchSlide `1/5` vs `1/4` scale bug permanently across metrics, CEM, and goal collection!
  4. Strict Early-Termination Tracking (`exec_len`, `valid_step`, NO Post-Termination Stepping):
     - Both MuJoCo (`OGBench`, `Fetch`) and Py3.10 (`PushT`, `CausalWorld`) record `exec_len` (`0..5`) and
       `valid_step` (`1.0` ONLY when `exec_len == frameskip` on a live branch); terminated/truncated branches
       halt immediately and mark all subsequent blocks `valid_step = 0.0`.
  5. Official CausalWorld Default `skip_frame=10` (`dt=0.04s`, 25 Hz -> `5`-action block = `0.20s`):
     - Resolves the Stage 54->57 accidental double-frameskip (`skip_frame=50 × frameskip=5 = 250` PyBullet ticks = `1.00s`);
       restores official `CausalWorld(skip_frame=10)` so all 8 domains have consistent `0.20s–0.50s` 5-step blocks.
  6. Per-Substep + Block-Endpoint Success & Read-Only Simulator `gt_contact (7, 7)`:
     - Records per-substep `substep_xs` and `official_substep_any_success`, plus exact simulator `gt_contact (7, 7)`
       from MuJoCo/Pymunk/PyBullet strictly for post-hoc causal graph AUROC/AP evaluation (NEVER exposed to training!).
"""
import math
import os
import subprocess

import numpy as np
import torch

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import (
    DOMAIN_TO_ID,
    HIST_LEN,
    MAX_ACT_DIM,
    MAX_OBS_DIM,
    OFFICIAL_DOMAINS_S54,
    OFFICIAL_SPEC_S54,
    PY310_PYTHON,
    _id_rot6,
    _quat_wxyz_to_rot6,
    _quat_wxyz_to_rot6_torch,
    _quat_xyzw_to_rot6_torch,
    _recv_ipc,
    _send_ipc,
    pad_obs_raw,
    seed_hash31,
)
from whatif.stage57.official_envs_s57 import (
    BLOCK_FLAT_DIM_S57,
    BLOCK_STEPS_S57,
    EVAL_SEEDS_S57_DISJOINT,
    _rot6_to_mat_torch,
    _rot6_to_quat_wxyz_torch,
    block_raw_to_pure_graph_node_action,
    build_structural_graph_mask,
    pad_act_block_s57,
)
from whatif.stage57.official_py310_worker_s57 import (
    ACT_DIM_NODE_S57,
    N_SLOTS_S57,
    PROPRIO_DIM_S57,
    ROLE_DIM_S57,
    STATE_DIM_S57,
)

BLOCK_STEPS_S59 = BLOCK_STEPS_S57
BLOCK_FLAT_DIM_S59 = BLOCK_FLAT_DIM_S57
EVAL_SEEDS_S59_DISJOINT = EVAL_SEEDS_S57_DISJOINT

_ENV_IDS_S59 = {
    'fetch_push': 'FetchPushDense-v4',
    'fetch_slide': 'FetchSlideDense-v4',
    'ogbench_single': 'cube-single-play-v0',
    'ogbench_double': 'cube-double-play-v0',
    'pusht': 'PushTEnv',
    'cw_pushing': 'pushing',
    'cw_picking': 'picking',
    'cw_stacking2': 'stacking2',
}

# Official native episode lengths under upstream defaults (`CausalWorld` restored to official `skip_frame=10`!)
_NATIVE_MAX_STEPS_S59 = {
    'fetch_push': 50,
    'fetch_slide': 50,
    'ogbench_single': 200,
    'ogbench_double': 400,
    'pusht': 250,
    'cw_pushing': 250,    # Official CausalWorld(skip_frame=10): 10s / 0.04s = 250 native steps = 50 blocks
    'cw_picking': 250,    # Official CausalWorld(skip_frame=10): 10s / 0.04s = 250 native steps = 50 blocks
    'cw_stacking2': 500,  # Official CausalWorld(skip_frame=10): 20s / 0.04s = 500 native steps = 100 blocks
}

OFFICIAL_SPEC_S59 = {
    dom: {
        **OFFICIAL_SPEC_S54[dom],
        'env_id': _ENV_IDS_S59[dom],
        'frameskip': BLOCK_STEPS_S59,
        'native_max_steps': int(_NATIVE_MAX_STEPS_S59[dom]),
        'max_steps': int(_NATIVE_MAX_STEPS_S59[dom]) // BLOCK_STEPS_S59,
        'cw_skip_frame': (10 if dom.startswith('cw_') else None),
    }
    for dom in OFFICIAL_DOMAINS_S54
}

# Programmatic physical scale factors (`scale_to_phys = 1.0 / OFFICIAL_SPEC_S59[dom]['scale']`) — ZERO manual drift!
GOAL_TOL_PHYS_S59 = {
    'fetch_push':     dict(pos_tol=0.05, unit='m',  scale_to_phys=1.0 / float(OFFICIAL_SPEC_S59['fetch_push']['scale'])),     # 1/5 = 0.20 -> 5 cm
    'fetch_slide':    dict(pos_tol=0.05, unit='m',  scale_to_phys=1.0 / float(OFFICIAL_SPEC_S59['fetch_slide']['scale'])),    # 1/4 = 0.25 -> EXACT 5 cm!
    'ogbench_single': dict(pos_tol=0.04, unit='m',  scale_to_phys=1.0 / float(OFFICIAL_SPEC_S59['ogbench_single']['scale'])), # 0.10 -> 4 cm
    'ogbench_double': dict(pos_tol=0.04, unit='m',  scale_to_phys=1.0 / float(OFFICIAL_SPEC_S59['ogbench_double']['scale'])), # 0.10 -> 4 cm
    'pusht':          dict(pos_tol=20.0, ang_tol=0.35, unit='px', scale_to_phys=1.0 / float(OFFICIAL_SPEC_S59['pusht']['scale'])),  # 100.0 -> 20 px & 20 deg
    'cw_pushing':     dict(pos_tol=0.03, unit='m',  scale_to_phys=1.0 / float(OFFICIAL_SPEC_S59['cw_pushing']['scale'])),     # 0.065 -> 3 cm
    'cw_picking':     dict(pos_tol=0.03, unit='m',  scale_to_phys=1.0 / float(OFFICIAL_SPEC_S59['cw_picking']['scale'])),     # 0.065 -> 3 cm
    'cw_stacking2':   dict(pos_tol=0.03, unit='m',  scale_to_phys=1.0 / float(OFFICIAL_SPEC_S59['cw_stacking2']['scale'])),   # 0.065 -> 3 cm
}


def block_act_dim_s59(domain):
    return BLOCK_STEPS_S59 * int(OFFICIAL_SPEC_S59[domain]['act_dim'])


def fetch_euler_to_rot6_np(eul):
    """Exact upstream `gymnasium_robotics.utils.rotations.euler2mat` (`R = R_x(rx) @ R_y(ry) @ R_z(rz)`) -> `[col0, col1]`."""
    rx, ry, rz = float(eul[0]), float(eul[1]), float(eul[2])
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    # R = Rx(rx) @ Ry(ry) @ Rz(rz)
    c0 = [cy * cz, sx * sy * cz + cx * sz, -cx * sy * cz + sx * sz]
    c1 = [-cy * sz, -sx * sy * sz + cx * cz, cx * sy * sz + sx * cz]
    return np.array(c0 + c1, dtype=np.float32)


def fetch_euler_to_rot6_torch(eul):
    """Differentiable exact match to `gymnasium_robotics.utils.rotations.euler2mat` (`R_x @ R_y @ R_z`)."""
    rx, ry, rz = eul[..., 0], eul[..., 1], eul[..., 2]
    cx, sx = torch.cos(rx), torch.sin(rx)
    cy, sy = torch.cos(ry), torch.sin(ry)
    cz, sz = torch.cos(rz), torch.sin(rz)
    return torch.stack([
        cy * cz, sx * sy * cz + cx * sz, -cx * sy * cz + sx * sz,
        -cy * sz, -sx * sy * sz + cx * cz, cx * sy * sz + sx * cz,
    ], dim=-1)


def rot6_to_fetch_euler_torch(r6):
    """Exact inverse of `fetch_euler_to_rot6_torch`, matching `gymnasium_robotics.utils.rotations.mat2euler`!"""
    R = _rot6_to_mat_torch(r6)
    cy = torch.sqrt((R[..., 2, 2] * R[..., 2, 2] + R[..., 1, 2] * R[..., 1, 2]).clamp_min(1e-16))
    cond = cy > 1e-6
    ez = torch.where(
        cond,
        -torch.atan2(R[..., 0, 1], R[..., 0, 0]),
        -torch.atan2(-R[..., 1, 0], R[..., 1, 1]),
    )
    ey = -torch.atan2(-R[..., 0, 2], cy)
    ex = torch.where(cond, -torch.atan2(R[..., 1, 2], R[..., 2, 2]), torch.zeros_like(cy))
    return torch.stack([ex, ey, ez], dim=-1)


def official_obs_to_pure_graph_torch_s59(domain, obs_padded):
    """Stage 59 Differentiable Lossless Partition `official_obs (..., 84)` -> `(x: (..., 7, 18), pro: (..., 24))`!

    Fixes Fetch Euler convention (`R_x @ R_y @ R_z`) and Fetch world-frame object velocity `(obs[14:17] + obs[20:23]) * sc`.
    """
    sp = OFFICIAL_SPEC_S59[domain]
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
        # FIXED: exact upstream `gymnasium_robotics.utils.rotations.euler2mat` (`R_x @ R_y @ R_z`)!
        x[..., 1, 3:9] = fetch_euler_to_rot6_torch(obs_padded[..., 11:14])
        # FIXED: true WORLD-FRAME object linear velocity (`obj_rel_velp + grip_velp = site_xvelp_obj * dt`)!
        x[..., 1, 9:12] = (obs_padded[..., 14:17] + obs_padded[..., 20:23]) * sc
        x[..., 1, 12:15] = obs_padded[..., 17:20]
        x[..., 2, 2] = -0.05; x[..., 2, 3:9] = id6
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
            x[..., 1 + ci, 15:17] = obs_padded[..., off + 7:off + 9]
        x[..., 5, 2] = -0.10; x[..., 5, 3:9] = id6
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


def pure_graph_to_official_obs_torch_s59(domain, x, pro):
    """Exact Stage 59 Inverse Map `(x: (..., 7, 18), pro: (..., 24))` -> native dynamics `obs_padded (..., 84)`."""
    sp = OFFICIAL_SPEC_S59[domain]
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
        obs[..., 11:14] = rot6_to_fetch_euler_torch(x[..., 1, 3:9])
        # Lossless inverse back to native relative velocity `obs[14:17] = obj_velp_world*dt - grip_velp_world*dt`!
        obs[..., 14:17] = (x[..., 1, 9:12] - pro[..., 5:8]) / sc
        obs[..., 17:20] = x[..., 1, 12:15]
        obs[..., 20:23] = pro[..., 5:8] / sc
        obs[..., 23:25] = pro[..., 8:10] / 10.0
        obs[..., 25:28] = obj_pos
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
            obs[..., off + 7:off + 11] = torch.cat([qwxyz[..., 1:4], qwxyz[..., 0:1]], dim=-1)
            obs[..., off + 11:off + 14] = x[..., oi, 9:12] / sc
            obs[..., off + 14:off + 17] = x[..., oi, 12:15]
        return obs

    raise ValueError(f'Unknown domain={domain}')


class OfficialEnvS59:
    """Stage 59 Bug-Fixed Official 8-Benchmark Adapter (`frameskip=5` independent native actions)."""

    def __init__(self, domain, frameskip=BLOCK_STEPS_S59):
        assert domain in OFFICIAL_SPEC_S59, f'Unknown domain={domain}'
        self.domain = str(domain)
        self.domain_id = int(DOMAIN_TO_ID[domain])
        self.spec = OFFICIAL_SPEC_S59[domain]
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
        self._mj_robot_geoms = set()
        self._mj_obj_geoms = {}

        if domain in ('fetch_push', 'fetch_slide'):
            import gymnasium as gym
            import gymnasium_robotics  # noqa: F401
            import mujoco
            self._env = gym.make(self.spec['env_id'], max_episode_steps=self.native_max_steps)
            m = self._env.unwrapped.model
            for gi in range(m.ngeom):
                gn = str(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gi) or '')
                if gn.startswith('robot0:'):
                    self._mj_robot_geoms.add(gi)
                elif gn == 'object0':
                    self._mj_obj_geoms[gi] = 1
        elif domain in ('ogbench_single', 'ogbench_double'):
            import mujoco
            import ogbench
            self._env = ogbench.make_env_and_datasets(self.spec['env_id'], env_only=True)
            m = self._env.unwrapped._model
            for gi in range(m.ngeom):
                gn = str(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gi) or '')
                if gn.startswith('ur5e/'):
                    self._mj_robot_geoms.add(gi)
                elif gn == 'object_0':
                    self._mj_obj_geoms[gi] = 1
                elif gn == 'object_1':
                    self._mj_obj_geoms[gi] = 2
        else:
            env_vars = dict(
                os.environ,
                PYTHONPATH=f"{ROOT / 'work/stage7/upstream/pusht'}{os.pathsep}{ROOT}",
                OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                SDL_VIDEODRIVER='dummy', PYGAME_HIDE_SUPPORT_PROMPT='1',
            )
            self._proc = subprocess.Popen(
                [PY310_PYTHON, '-u', '-m', 'whatif.stage59.official_py310_worker_s59'],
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

    def _query_mujoco_gt_contact(self):
        """Exact MuJoCo ground-truth undirected contact matrix `(7, 7)` (read-only post-hoc eval metadata)."""
        cmat = np.zeros((N_SLOTS_S57, N_SLOTS_S57), dtype=np.float32)
        uw = self._env.unwrapped
        data = uw.data if hasattr(uw, 'data') else uw._data
        for ci in range(int(data.ncon)):
            c = data.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            s1 = 0 if g1 in self._mj_robot_geoms else self._mj_obj_geoms.get(g1, -1)
            s2 = 0 if g2 in self._mj_robot_geoms else self._mj_obj_geoms.get(g2, -1)
            if s1 >= 0 and s2 >= 0 and s1 != s2:
                cmat[s1, s2] = 1.0
                cmat[s2, s1] = 1.0
        return cmat

    def _fetch_to_graph(self, o_dict):
        ob = np.asarray(o_dict['observation'], dtype=np.float32)
        dg = np.asarray(o_dict['desired_goal'], dtype=np.float32)
        x = np.zeros((N_SLOTS_S57, STATE_DIM_S57), dtype=np.float32)
        pro = np.zeros((PROPRIO_DIM_S57,), dtype=np.float32)
        x[0, :3] = (ob[0:3] - self.origin) * self.scale; x[0, 3:9] = _id_rot6()
        x[0, 9:12] = ob[20:23] * self.scale; x[0, 15:17] = ob[9:11] * 10.0
        x[1, :3] = (ob[3:6] - self.origin) * self.scale
        # FIXED: exact Fetch Euler convention (`R_x @ R_y @ R_z`)!
        x[1, 3:9] = fetch_euler_to_rot6_np(ob[11:14])
        # FIXED: true WORLD-FRAME object linear velocity (`ob[14:17] + ob[20:23] = site_xvelp_obj * dt`)!
        x[1, 9:12] = (ob[14:17] + ob[20:23]) * self.scale
        x[1, 12:15] = ob[17:20]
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
        pro[0:12] = ob[0:12]
        pro[12:14] = ob[17:19]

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
        self._act_hist_raw = np.zeros((HIST_LEN - 1, BLOCK_STEPS_S59, MAX_ACT_DIM), dtype=np.float32)
        self._act_hist_node = np.zeros((HIST_LEN - 1, BLOCK_STEPS_S59, N_SLOTS_S57, ACT_DIM_NODE_S57), dtype=np.float32)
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
        data = uw.data if hasattr(uw, 'data') else uw._data
        model = uw.model if hasattr(uw, 'model') else uw._model
        return dict(
            qpos=data.qpos.copy(), qvel=data.qvel.copy(),
            ctrl=data.ctrl.copy() if hasattr(data, 'ctrl') else None,
            mocap_pos=data.mocap_pos.copy() if model.nmocap > 0 else None,
            mocap_quat=data.mocap_quat.copy() if model.nmocap > 0 else None,
            elapsed=getattr(self._env, '_elapsed_steps', 0),
            ogb_step=getattr(uw, '_step', 0),
            ogb_reset_next=getattr(uw, '_reset_next_step', False),
            last_obs=self._last_obs.copy(),
            last_ent={k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in self._last_ent.items()},
            step_count=int(self.step_count),
            obs_hist=self._obs_hist.copy(), ent_hist=self._ent_hist.copy(), pro_hist=self._pro_hist.copy(),
            act_hist_raw=self._act_hist_raw.copy(), act_hist_node=self._act_hist_node.copy(),
            hist_valid=self._hist_valid.copy(),
        )

    def _restore_mujoco(self, snap):
        import mujoco
        uw = self._env.unwrapped
        data = uw.data if hasattr(uw, 'data') else uw._data
        model = uw.model if hasattr(uw, 'model') else uw._model
        data.qpos[:] = snap['qpos']
        data.qvel[:] = snap['qvel']
        if snap['ctrl'] is not None:
            data.ctrl[:] = snap['ctrl']
        if snap['mocap_pos'] is not None:
            data.mocap_pos[:] = snap['mocap_pos']
            data.mocap_quat[:] = snap['mocap_quat']
        mujoco.mj_forward(model, data)
        if hasattr(self._env, '_elapsed_steps'):
            self._env._elapsed_steps = int(snap['elapsed'])
        if hasattr(uw, '_step'):
            uw._step = int(snap['ogb_step'])
        if hasattr(uw, '_reset_next_step'):
            uw._reset_next_step = bool(snap['ogb_reset_next'])
        self._last_obs = snap['last_obs'].copy()
        self._last_ent = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in snap['last_ent'].items()}
        self.step_count = int(snap['step_count'])
        self._obs_hist = snap['obs_hist'].copy(); self._ent_hist = snap['ent_hist'].copy(); self._pro_hist = snap['pro_hist'].copy()
        self._act_hist_raw = snap['act_hist_raw'].copy(); self._act_hist_node = snap['act_hist_node'].copy()
        self._hist_valid = snap['hist_valid'].copy()

    def _step_mujoco_once(self, a_blk):
        tot_r, last_succ, sub_any_succ, last_sparse = 0.0, 0.0, 0.0, 0.0
        term_any, trunc_any = False, False
        exec_len = 0
        flat_o, ent = self._last_obs, self._last_ent
        sub_xs = []
        gt_c = np.zeros((N_SLOTS_S57, N_SLOTS_S57), dtype=np.float32)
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
            exec_len += 1
            sub_any_succ = max(sub_any_succ, last_succ)
            sub_xs.append(ent['x'].copy())
            gt_c = np.maximum(gt_c, self._query_mujoco_gt_contact())
            term_any = term_any or bool(term)
            trunc_any = trunc_any or bool(trunc)
            if term_any or trunc_any:
                break
        return flat_o, tot_r, term_any, trunc_any, last_succ, sub_any_succ, last_sparse, exec_len, ent, np.stack(sub_xs, axis=0), gt_c

    def step(self, norm_action_block):
        a_blk = self._unpack_block(norm_action_block)
        if self._proc is None:
            flat_o, off_r, term, trunc_n, succ, sub_succ, sp_r, ex_l, ent, sub_xs, gtc = self._step_mujoco_once(a_blk)
            self._last_obs = flat_o
            self._last_ent = ent
            self._push_history(flat_o, ent, a_blk)
            self.step_count += 1
            trunc = bool(trunc_n or (self.step_count >= self.max_steps))
            info = dict(
                official_reward=float(off_r), official_sparse_reward=float(sp_r),
                official_success=float(succ), official_substep_any_success=float(sub_succ),
                official_frac_success=float(succ), exec_len=int(ex_l),
                substep_xs=sub_xs, gt_contact=gtc,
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
        if 'substep_xs' in info:
            info['substep_xs'] = np.asarray(info['substep_xs'], dtype=np.float32)
        if 'gt_contact' in info:
            info['gt_contact'] = np.asarray(info['gt_contact'], dtype=np.float32)
        return self._pack_obs(flat_o, ent), float(off_r), bool(term), bool(trunc), info

    def rollout_fork_trajectories(self, norm_seqs_khfa):
        """Roll out `(K, H, 5, d_a)` from restored state, strictly halting dead branches & returning `(exec_len, valid_step, gt_contact)`."""
        seqs = np.clip(np.asarray(norm_seqs_khfa, dtype=np.float32), -1.0, 1.0)
        if seqs.ndim == 3 and seqs.shape[-1] == self.frameskip * self.act_dim:
            seqs = seqs.reshape(seqs.shape[0], seqs.shape[1], self.frameskip, self.act_dim)
        assert seqs.ndim == 4 and seqs.shape[2:] == (self.frameskip, self.act_dim), f'Bad fork shape {seqs.shape}'
        k_cnt, h_len = seqs.shape[:2]
        obs_pad_out = np.zeros((k_cnt, h_len, MAX_OBS_DIM), dtype=np.float32)
        if self._proc is not None:
            _send_ipc(self._proc, ('fork_traj', seqs))
            obs_kh, ent_kh, pro_kh, rew_kh, frac_kh, succ_kh, exl_kh, val_kh, gtc_kh = _recv_ipc(self._proc)
            obs_kh = np.asarray(obs_kh, dtype=np.float32)
            obs_pad_out[:, :, :obs_kh.shape[-1]] = obs_kh
            return (
                obs_pad_out, np.asarray(ent_kh, dtype=np.float32), np.asarray(pro_kh, dtype=np.float32),
                np.asarray(rew_kh, dtype=np.float32), np.asarray(frac_kh, dtype=np.float32), np.asarray(succ_kh, dtype=np.float32),
                np.asarray(exl_kh, dtype=np.int32), np.asarray(val_kh, dtype=np.float32), np.asarray(gtc_kh, dtype=np.float32),
            )

        snap = self._snapshot_mujoco()
        ent_out = np.zeros((k_cnt, h_len, N_SLOTS_S57, STATE_DIM_S57), dtype=np.float32)
        pro_out = np.zeros((k_cnt, h_len, PROPRIO_DIM_S57), dtype=np.float32)
        rew_out = np.zeros((k_cnt, h_len), dtype=np.float32)
        frac_out = np.zeros((k_cnt, h_len), dtype=np.float32)
        succ_out = np.zeros((k_cnt, h_len), dtype=np.float32)
        exec_len_out = np.zeros((k_cnt, h_len), dtype=np.int32)
        valid_out = np.zeros((k_cnt, h_len), dtype=np.float32)
        gt_c_out = np.zeros((k_cnt, h_len, N_SLOTS_S57, N_SLOTS_S57), dtype=np.float32)

        for ki in range(k_cnt):
            self._restore_mujoco(snap)
            dead = False
            last_o = self._last_obs.copy()
            last_ent = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in self._last_ent.items()}
            for ti in range(h_len):
                if dead:
                    obs_pad_out[ki, ti, :len(last_o)] = last_o
                    ent_out[ki, ti] = last_ent['x']
                    pro_out[ki, ti] = last_ent['proprio']
                    exec_len_out[ki, ti] = 0
                    valid_out[ki, ti] = 0.0
                    continue
                flat_o, off_r, term, trunc, succ, _sub_s, _sp_r, ex_l, ent, _sxs, gtc = self._step_mujoco_once(seqs[ki, ti])
                self._last_obs = flat_o
                self._last_ent = ent
                obs_pad_out[ki, ti, :len(flat_o)] = flat_o
                ent_out[ki, ti] = ent['x']
                pro_out[ki, ti] = ent['proprio']
                rew_out[ki, ti] = off_r
                frac_out[ki, ti] = succ
                succ_out[ki, ti] = succ
                exec_len_out[ki, ti] = int(ex_l)
                # STRICT VALIDITY: 1.0 ONLY when all `frameskip` native actions executed before termination!
                valid_out[ki, ti] = 1.0 if (ex_l == self.frameskip) else 0.0
                gt_c_out[ki, ti] = gtc
                last_o = flat_o
                last_ent = ent
                if term or trunc:
                    dead = True
        self._restore_mujoco(snap)
        return obs_pad_out, ent_out, pro_out, rew_out, frac_out, succ_out, exec_len_out, valid_out, gt_c_out
