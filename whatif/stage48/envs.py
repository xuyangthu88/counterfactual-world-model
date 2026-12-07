"""Stage 48 Official 4-Benchmark State-Space Suite:
  1. `fetch_push`   : Official MuJoCo `FetchPush-v4` with hidden friction/mass OOD & contact switching
  2. `fetch_slide`  : Official MuJoCo `FetchSlide-v4` with hidden icy/sticky slip friction & mass OOD
  3. `ogbench_cube` : Official MuJoCo `OGBench cube-{single,double,triple}-play-v0`
                      (ID: 1-2 cubes -> OOD: UNSEEN 3-cube multi-body compositional extrapolation!)
  4. `tworoom`      : State-Space Two-Room Physics with hidden cross-zone dynamics switching
                      (ID: 1 obstacle, |theta|<=35 deg -> OOD: 3 obstacles + |theta| in {55,70} deg!)

ALL 4 expose:
  - Identical universal object-centric tensor layout `(N=6, D=9, A=7)` compatible directly with
    `DirectedNeuralOpWhatIf`, `NeuralOpWhatIf`, `EGNN`, `CF-JEPA`, `Fork-JEPA`, and `Simple CF-CAPPO`.
  - Exact deterministic state snapshot/restore for bit-exact paired counterfactual branches (`B=4`)
    under identical hidden physics parameters!
  - Standard `gymnasium.Env` wrapper (`Stage48GymEnv`) so 100% official unmodified RL libraries
    (`TD-MPC2`, `CrossQ`, `TQC`, `SAC`, `PPO`, `FastTD3`) run directly on the EXACT same episodes!
"""
import math
import os
import warnings

os.environ.setdefault('MUJOCO_GL', 'egl')
warnings.filterwarnings('ignore')

import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np
import ogbench
from gymnasium import spaces

gym.register_envs(gymnasium_robotics)

N_SLOTS = 6
STATE_DIM = 9
ACT_DIM = 7
NEW4_DOMAINS = ('fetch_push', 'fetch_slide', 'ogbench_cube', 'tworoom')
NEW4_HORIZON = {
    'fetch_push': 6,
    'fetch_slide': 6,
    'ogbench_cube': 6,
    'tworoom': 6,
}

# Universal per-domain action bounds in normalized [-1, 1] space mapped to (dx, dy, dz, vx, vy, vz)
NEW4_ACT_BOUNDS = {
    'fetch_push':   np.array([1.0, 1.0, 0.5, 0.0, 0.0, 0.0], np.float32),
    'fetch_slide':  np.array([1.0, 1.0, 0.4, 0.0, 0.0, 0.0], np.float32),
    'ogbench_cube': np.array([1.0, 1.0, 0.6, 0.5, 0.0, 0.0], np.float32),  # dim3 = gripper open/close
    'tworoom':      np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0], np.float32),
}


def _quat_to_rot6(q):
    """Convert MuJoCo quaternion [w, x, y, z] -> 6D continuous rotation (first 2 columns of R)."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-8:
        return np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    w, x, y, z = w / n, x / n, y / n, z / n
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r10 = 2.0 * (x * y + w * z)
    r20 = 2.0 * (x * z - w * y)
    r01 = 2.0 * (x * y - w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r21 = 2.0 * (y * z + w * x)
    return np.array([r00, r10, r20, r01, r11, r21], dtype=np.float32)


def _id_rot6():
    return np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)


def _planar_rot6(ang):
    c, s = math.cos(ang), math.sin(ang)
    return np.array([c, s, 0.0, -s, c, 0.0], dtype=np.float32)


def _universal_reward(prev_x, next_x, goal_pos, target_idx, coll_mask):
    """Exact same domain-agnostic goal-progress + proximity - collateral disturbance utility."""
    d_prev = float(np.linalg.norm(prev_x[target_idx, :3] - goal_pos))
    d_next = float(np.linalg.norm(next_x[target_idx, :3] - goal_pos))
    progress = d_prev - d_next
    prox = 0.25 * math.exp(-d_next)
    if coll_mask.any():
        disp = np.linalg.norm(next_x[:, :3] - prev_x[:, :3], axis=-1)
        coll = float((disp * coll_mask).sum())
    else:
        coll = 0.0
    r = progress + prox - 0.12 * coll
    return float(r), d_prev, d_next, coll


def _build_static_meta(domain, n_dyn):
    """Build universal (role, geom, parts, part_mask, ctrl_mask, coll_mask, target_idx)."""
    role = np.zeros((N_SLOTS, 3), np.float32)
    geom = np.zeros((N_SLOTS, 6), np.float32)
    parts = np.zeros((N_SLOTS, 2, 6), np.float32)
    pmask = np.zeros((N_SLOTS, 2), np.float32)
    ctrl = np.zeros((N_SLOTS,), np.float32)
    coll = np.zeros((N_SLOTS,), np.float32)

    if domain in ('fetch_push', 'fetch_slide'):
        # 0: gripper actuator, 1: object block/puck (target), 2: table (static)
        role[0] = [0, 1, 0]; geom[0] = [-0.15, -0.15, -0.15, 0.15, 0.15, 0.15]; ctrl[0] = 1.0
        role[1] = [1, 0, 0]; geom[1] = [-0.15, -0.15, -0.12, 0.15, 0.15, 0.12]
        role[2] = [0, 0, 1]; geom[2] = [-2.5, -2.5, -0.1, 2.5, 2.5, 0.0]
        target_idx = 1
    elif domain == 'ogbench_cube':
        # 0: gripper actuator, 1..n_dyn: cubes (slot 1 is target, slots 2..n_dyn are collateral!), 5: table
        role[0] = [0, 1, 0]; geom[0] = [-0.15, -0.15, -0.15, 0.15, 0.15, 0.15]; ctrl[0] = 1.0
        for ci in range(n_dyn):
            s = 1 + ci
            role[s] = [1, 0, 0]
            geom[s] = [-0.12, -0.12, -0.12, 0.12, 0.12, 0.12]
            if ci >= 1:
                coll[s] = 1.0
        role[5] = [0, 0, 1]; geom[5] = [-2.5, -2.5, -0.1, 2.5, 2.5, 0.0]
        target_idx = 1
    elif domain == 'tworoom':
        # 0: controllable agent disc (target navigating across doorway), 1..n_dyn: movable obstacle discs, 4,5: walls
        role[0] = [0, 1, 0]; geom[0] = [-0.12, -0.12, -0.10, 0.12, 0.12, 0.10]; ctrl[0] = 1.0
        for oi in range(n_dyn):
            s = 1 + oi
            role[s] = [1, 0, 0]
            geom[s] = [-0.14, -0.14, -0.10, 0.14, 0.14, 0.10]
            coll[s] = 1.0
        role[4] = [0, 0, 1]; geom[4] = [-0.05, -0.56, -0.2, 0.05, 0.56, 0.2]
        role[5] = [0, 0, 1]; geom[5] = [-0.05, -0.56, -0.2, 0.05, 0.56, 0.2]
        target_idx = 0
    else:
        raise ValueError(f'Unknown domain {domain}')

    present = role.sum(axis=-1) > 0.5
    parts[:, 0] = geom
    pmask[:, 0] = present.astype(np.float32)
    return role, geom, parts, pmask, ctrl, coll, target_idx


# =============================================================================
# 1. Official MuJoCo FetchPush-v4 & FetchSlide-v4 Adapter
# =============================================================================
class FetchMacroEnv:
    """Official MuJoCo FetchPush-v4 / FetchSlide-v4 with hidden friction/mass OOD & exact state cloning."""

    def __init__(self, domain):
        assert domain in ('fetch_push', 'fetch_slide')
        self.domain = domain
        gym_id = 'FetchPush-v4' if domain == 'fetch_push' else 'FetchSlide-v4'
        self.env = gym.make(gym_id, max_episode_steps=500)
        self.u = self.env.unwrapped
        self.obj_body_id = mujoco.mj_name2id(self.u.model, mujoco.mjtObj.mjOBJ_BODY, 'object0')
        self.grip_body_id = mujoco.mj_name2id(self.u.model, mujoco.mjtObj.mjOBJ_BODY, 'robot0:gripper_link')
        self.table_body_id = mujoco.mj_name2id(self.u.model, mujoco.mjtObj.mjOBJ_BODY, 'table0')
        self.obj_geom_ids = [
            i for i in range(self.u.model.ngeom) if self.u.model.geom_bodyid[i] == self.obj_body_id
        ]
        self.table_geom_ids = [
            i for i in range(self.u.model.ngeom) if self.u.model.geom_bodyid[i] == self.table_body_id
        ]
        self.base_mass = float(self.u.model.body_mass[self.obj_body_id])
        self.base_obj_fric = self.u.model.geom_friction[self.obj_geom_ids].copy()
        self.base_tab_fric = self.u.model.geom_friction[self.table_geom_ids].copy()

        self.origin = np.array([1.30, 0.75, 0.42], dtype=np.float32)
        self.scale = 5.0 if domain == 'fetch_push' else 4.0
        self.substeps_per_frame = 2
        self.n_frames = 5
        self.role, self.geom, self.parts, self.part_mask, self.ctrl_mask, self.coll_mask, self.target_idx = _build_static_meta(domain, 1)
        self.act_scale = NEW4_ACT_BOUNDS[domain].copy()
        self.goal = np.zeros(9, np.float32)
        self.fact = np.zeros((6, N_SLOTS, STATE_DIM), np.float32)
        self.fa = np.zeros((N_SLOTS, ACT_DIM), np.float32)
        self.init_dist = 1.0
        self.step_count = 0

    def _read_state(self):
        x = np.zeros((N_SLOTS, STATE_DIM), np.float32)
        gp = (self.u.data.xpos[self.grip_body_id] - self.origin) * self.scale
        op = (self.u.data.xpos[self.obj_body_id] - self.origin) * self.scale
        oq = self.u.data.xquat[self.obj_body_id]
        tp = (self.u.data.xpos[self.table_body_id] - self.origin) * self.scale
        x[0, :3] = gp; x[0, 3:9] = _id_rot6()
        x[1, :3] = op; x[1, 3:9] = _quat_to_rot6(oq)
        x[2, :3] = tp; x[2, 3:9] = _id_rot6()
        return x

    def snapshot(self):
        return dict(
            qpos=self.u.data.qpos.copy(),
            qvel=self.u.data.qvel.copy(),
            mocap_pos=self.u.data.mocap_pos.copy(),
            mocap_quat=self.u.data.mocap_quat.copy(),
            act=self.u.data.act.copy() if self.u.model.na > 0 else None,
            ctrl=self.u.data.ctrl.copy(),
        )

    def restore(self, snap):
        self.u.data.qpos[:] = snap['qpos']
        self.u.data.qvel[:] = snap['qvel']
        self.u.data.mocap_pos[:] = snap['mocap_pos']
        self.u.data.mocap_quat[:] = snap['mocap_quat']
        if snap['act'] is not None:
            self.u.data.act[:] = snap['act']
        self.u.data.ctrl[:] = snap['ctrl']
        mujoco.mj_forward(self.u.model, self.u.data)

    def _apply_macro(self, act_7):
        """Execute a universal (6, 7) action over 5 coarse frames (10 MuJoCo steps) and return (5, 6, 9) poses."""
        active = float(act_7[0, 0]) > 0.5
        if active:
            u = np.clip(act_7[0, 1:4], -1.0, 1.0)
            a4 = np.array([u[0], u[1], u[2], -1.0], dtype=np.float32)  # closed gripper for pushing/sliding
        else:
            a4 = np.array([0.0, 0.0, 0.0, -1.0], dtype=np.float32)
        frames = []
        for f in range(self.n_frames):
            for _ in range(self.substeps_per_frame):
                # In FetchSlide, strike during first 3 frames then let puck slide freely!
                a_step = a4 if (self.domain == 'fetch_push' or f < 3) else np.array([0.0, 0.0, 0.0, -1.0], np.float32)
                self.env.step(a_step)
            frames.append(self._read_state())
        return np.stack(frames, axis=0)

    def _set_physics(self, rng, split):
        if self.domain == 'fetch_push':
            if split == 'transfer':
                mass_mul = float(rng.choice([0.35, 3.8]))
                fric_mul = float(rng.choice([0.20, 2.4]))
            else:
                mass_mul = float(rng.uniform(0.7, 1.8))
                fric_mul = float(rng.uniform(0.6, 1.5))
        else:  # fetch_slide
            if split == 'transfer':
                mass_mul = float(rng.choice([0.35, 3.2]))
                fric_mul = float(rng.choice([0.25, 3.0]))
            else:
                mass_mul = float(rng.uniform(0.7, 1.6))
                fric_mul = float(rng.uniform(0.6, 1.5))
        self.u.model.body_mass[self.obj_body_id] = self.base_mass * mass_mul
        self.u.model.geom_friction[self.obj_geom_ids] = self.base_obj_fric * fric_mul
        self.u.model.geom_friction[self.table_geom_ids] = self.base_tab_fric * fric_mul

    def reset(self, split='train', seed=0):
        rng = np.random.default_rng(seed)
        self._set_physics(rng, split)
        o, _ = self.env.reset(seed=int(seed % 100000))
        # Bring gripper closer to object plane on the OUTWARD side (away from table center)
        # so the factual probe nudges INWARD toward the table center (never off the table cliff!)
        # while still exposing hidden OOD friction/mass cleanly in `fact`!
        obj_p = self.u.data.xpos[self.obj_body_id].copy()
        t_id = self.table_geom_ids[0]
        t_pos = self.u.data.geom_xpos[t_id].copy()
        t_size = self.u.model.geom_size[t_id].copy()
        outward = obj_p[:2] - t_pos[:2]
        out_n = float(np.linalg.norm(outward))
        base_out_ang = math.atan2(outward[1], outward[0]) if out_n > 0.03 else float(rng.uniform(-math.pi, math.pi))
        offset_ang = base_out_ang + float(rng.uniform(-0.35, 0.35))
        r_off = 0.065
        start_grip = obj_p + np.array([r_off * math.cos(offset_ang), r_off * math.sin(offset_ang), 0.0])
        self.u.data.mocap_pos[0] = start_grip
        for _ in range(8):
            self.env.step(np.array([0.0, 0.0, 0.0, -1.0], np.float32))

        # Execute 1 inward factual probe step so `fact` observes live friction/mass & contact response!
        x_before = self._read_state()
        fa = np.zeros((N_SLOTS, ACT_DIM), np.float32)
        fa[0, 0] = 1.0
        dir_xy = (self.u.data.xpos[self.obj_body_id, :2] - self.u.data.xpos[self.grip_body_id, :2])
        dir_n = dir_xy / max(float(np.linalg.norm(dir_xy)), 1e-4)
        ang_j = float(rng.uniform(-0.20, 0.20))
        ca, sa = math.cos(ang_j), math.sin(ang_j)
        mag_lo, mag_hi = (0.36, 0.52) if self.domain == 'fetch_push' else (0.27, 0.39)
        probe_xy = np.array([ca * dir_n[0] - sa * dir_n[1], sa * dir_n[0] + ca * dir_n[1]]) * float(rng.uniform(mag_lo, mag_hi))
        fa[0, 1:4] = [probe_xy[0], probe_xy[1], float(rng.uniform(-0.08, 0.02))]
        frames = self._apply_macro(fa)
        self.fact = np.concatenate([x_before[None], frames], axis=0)
        self.fa = fa
        self.step_count = 0

        # Sample physically reachable ON-TABLE goal strictly inside official MuJoCo table0 surface!
        x_now = self.fact[-1]
        margin = 0.075 if self.domain == 'fetch_push' else 0.11
        lo_xy = (t_pos[:2] - t_size[:2] + margin - self.origin[:2]) * self.scale
        hi_xy = (t_pos[:2] + t_size[:2] - margin - self.origin[:2]) * self.scale
        g_rad_lo, g_rad_hi = (0.50, 1.05) if self.domain == 'fetch_push' else (0.75, 1.45)
        best_g = None
        for _ in range(32):
            g_ang = float(rng.uniform(-math.pi, math.pi))
            g_rad = float(rng.uniform(g_rad_lo, g_rad_hi))
            cand = np.clip(x_now[1, :2] + g_rad * np.array([math.cos(g_ang), math.sin(g_ang)]), lo_xy, hi_xy)
            if float(np.linalg.norm(cand - x_now[1, :2])) >= 0.45:
                best_g = cand
                break
        if best_g is None:
            best_g = np.clip((lo_xy + hi_xy) * 0.5, lo_xy, hi_xy)
        self.goal = np.zeros(9, np.float32)
        self.goal[:2] = best_g
        self.goal[2] = x_now[1, 2]
        self.goal[3:9] = _id_rot6()
        self.init_dist = float(np.linalg.norm(x_now[1, :3] - self.goal[:3]))
        return self._make_obs()

    def _make_obs(self):
        return dict(
            domain=self.domain,
            is_retro=False,
            x=self.fact[-1].copy(),
            fact=self.fact.copy(),
            fa=self.fa.copy(),
            role=self.role.copy(),
            goal=self.goal.copy(),
            geom=self.geom.copy(),
            parts=self.parts.copy(),
            part_mask=self.part_mask.copy(),
            ctrl_mask=self.ctrl_mask.copy(),
            coll_mask=self.coll_mask.copy(),
            act_scale=self.act_scale.copy(),
            target_idx=int(self.target_idx),
            init_dist=float(self.init_dist),
        )

    def step(self, act_7):
        prev_x = self.fact[-1].copy()
        frames = self._apply_macro(act_7)
        self.fact = np.concatenate([prev_x[None], frames], axis=0)
        self.fa = np.asarray(act_7, dtype=np.float32).copy()
        self.step_count += 1
        next_x = self.fact[-1]
        r, d_prev, d_next, coll = _universal_reward(prev_x, next_x, self.goal[:3], self.target_idx, self.coll_mask)
        done = self.step_count >= NEW4_HORIZON[self.domain]
        gdr_pct = 100.0 * (self.init_dist - d_next) / max(self.init_dist, 1e-4)
        info = dict(
            init_dist=self.init_dist, dist_prev=d_prev, dist_next=d_next,
            gdr_pct=gdr_pct, collateral=coll, harm=float(d_next > self.init_dist + 1e-4),
        )
        return self._make_obs(), r, done, info

    def rollout_paired_branches(self, acts_k):
        """Given (K, 6, 7) candidate actions from CURRENT exact MuJoCo state, return exact (K, 5, 6, 9) poses!"""
        snap = self.snapshot()
        out = []
        for k in range(len(acts_k)):
            self.restore(snap)
            out.append(self._apply_macro(acts_k[k]))
        self.restore(snap)
        return np.stack(out, axis=0)

    def close(self):
        self.env.close()


# =============================================================================
# 2. Official MuJoCo OGBench-Cube (ID: 1-2 cubes -> OOD: UNSEEN 3-cube compositional!)
# =============================================================================
class OGBenchCubeMacroEnv:
    """Official MuJoCo OGBench cube-{single,double,triple}-play-v0 with multi-body OOD extrapolation!"""

    def __init__(self):
        self.domain = 'ogbench_cube'
        self.envs = {
            1: ogbench.make_env_and_datasets('cube-single-play-v0', env_only=True),
            2: ogbench.make_env_and_datasets('cube-double-play-v0', env_only=True),
            3: ogbench.make_env_and_datasets('cube-triple-play-v0', env_only=True),
        }
        self.meta_cache = {}
        for k, e in self.envs.items():
            e.reset(seed=0)
            u = e.unwrapped
            bids = [mujoco.mj_name2id(u._model, mujoco.mjtObj.mjOBJ_BODY, f'object_{i}') for i in range(k)]
            gids = [[gi for gi in range(u._model.ngeom) if u._model.geom_bodyid[gi] == b] for b in bids]
            self.meta_cache[k] = dict(
                bids=bids,
                gids=gids,
                base_masses=[float(u._model.body_mass[b]) for b in bids],
                base_frics=[u._model.geom_friction[gs].copy() for gs in gids],
            )
        self.k_cubes = 1
        self.env = self.envs[1]
        self.u = self.env.unwrapped
        self.origin = np.array([0.42, 0.00, 0.02], dtype=np.float32)
        self.scale = 5.0
        self.substeps_per_frame = 3
        self.n_frames = 5
        self.act_scale = NEW4_ACT_BOUNDS['ogbench_cube'].copy()
        self.goal = np.zeros(9, np.float32)
        self.fact = np.zeros((6, N_SLOTS, STATE_DIM), np.float32)
        self.fa = np.zeros((N_SLOTS, ACT_DIM), np.float32)
        self.init_dist = 1.0
        self.step_count = 0
        self._refresh_meta(1)

    def _refresh_meta(self, k_cubes):
        self.k_cubes = int(k_cubes)
        self.env = self.envs[self.k_cubes]
        self.u = self.env.unwrapped
        self.role, self.geom, self.parts, self.part_mask, self.ctrl_mask, self.coll_mask, self.target_idx = _build_static_meta('ogbench_cube', self.k_cubes)

    def _read_state(self):
        x = np.zeros((N_SLOTS, STATE_DIM), np.float32)
        # Read effector + cubes directly from MuJoCo data
        ef_p = (self.u._data.site_xpos[self.u._model.site('ur5e/robotiq/pinch').id] - self.origin) * self.scale
        x[0, :3] = ef_p; x[0, 3:9] = _id_rot6()
        mc = self.meta_cache[self.k_cubes]
        for ci, bid in enumerate(mc['bids']):
            cp = (self.u._data.xpos[bid] - self.origin) * self.scale
            cq = self.u._data.xquat[bid]
            x[1 + ci, :3] = cp; x[1 + ci, 3:9] = _quat_to_rot6(cq)
        x[5, :3] = [0.0, 0.0, -0.05]; x[5, 3:9] = _id_rot6()
        return x

    def snapshot(self):
        return dict(
            qpos=self.u._data.qpos.copy(),
            qvel=self.u._data.qvel.copy(),
            ctrl=self.u._data.ctrl.copy(),
            mocap_pos=self.u._data.mocap_pos.copy() if self.u._model.nmocap > 0 else None,
            mocap_quat=self.u._data.mocap_quat.copy() if self.u._model.nmocap > 0 else None,
        )

    def restore(self, snap):
        self.u._data.qpos[:] = snap['qpos']
        self.u._data.qvel[:] = snap['qvel']
        self.u._data.ctrl[:] = snap['ctrl']
        if snap['mocap_pos'] is not None:
            self.u._data.mocap_pos[:] = snap['mocap_pos']
            self.u._data.mocap_quat[:] = snap['mocap_quat']
        mujoco.mj_forward(self.u._model, self.u._data)

    def _apply_macro(self, act_7):
        active = float(act_7[0, 0]) > 0.5
        if active:
            u = np.clip(act_7[0, 1:5], -1.0, 1.0)
            a5 = np.array([u[0], u[1], u[2], 0.0, u[3]], dtype=np.float32)
        else:
            a5 = np.array([0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
        frames = []
        for _ in range(self.n_frames):
            for _ in range(self.substeps_per_frame):
                self.env.step(a5)
            frames.append(self._read_state())
        return np.stack(frames, axis=0)

    def reset(self, split='train', seed=0):
        rng = np.random.default_rng(seed)
        # ID: 1 or 2 cubes; OOD transfer: UNSEEN 3-cube compositional extrapolation!
        k_cubes = 3 if split == 'transfer' else (1 if (seed % 2 == 0) else 2)
        self._refresh_meta(k_cubes)
        mc = self.meta_cache[k_cubes]
        for ci, (bid, gids, bm, bf) in enumerate(zip(mc['bids'], mc['gids'], mc['base_masses'], mc['base_frics'])):
            if split == 'transfer':
                mm = float(rng.choice([0.4, 3.6]))
                fm = float(rng.choice([0.22, 2.3]))
            else:
                mm = float(rng.uniform(0.7, 1.7))
                fm = float(rng.uniform(0.6, 1.4))
            self.u._model.body_mass[bid] = bm * mm
            self.u._model.geom_friction[gids] = bf * fm

        self.env.reset(seed=int(seed % 100000))
        # Bring end-effector down to cube plane near cube 0 so 6-step contact manipulation is rich!
        c0_p = self.u._data.xpos[mc['bids'][0]].copy()
        ang_s = float(rng.uniform(-math.pi, math.pi))
        target_ef = c0_p + np.array([0.055 * math.cos(ang_s), 0.055 * math.sin(ang_s), 0.005])
        for _ in range(24):
            ef_p = self.u._data.site_xpos[self.u._model.site('ur5e/robotiq/pinch').id]
            d = np.clip((target_ef - ef_p) * 8.0, -1.0, 1.0)
            self.env.step(np.array([d[0], d[1], d[2], 0.0, 1.0], np.float32))  # closed fingers for crisp pushing

        x_before = self._read_state()
        fa = np.zeros((N_SLOTS, ACT_DIM), np.float32)
        fa[0, 0] = 1.0
        # Probe nudges toward cube 0 so factual history reveals live cube mass & friction!
        ef_p = self.u._data.site_xpos[self.u._model.site('ur5e/robotiq/pinch').id]
        dir_xy = (self.u._data.xpos[mc['bids'][0], :2] - ef_p[:2])
        dir_n = dir_xy / max(float(np.linalg.norm(dir_xy)), 1e-4)
        aj = float(rng.uniform(-0.5, 0.5))
        ca, sa = math.cos(aj), math.sin(aj)
        pxy = np.array([ca * dir_n[0] - sa * dir_n[1], sa * dir_n[0] + ca * dir_n[1]]) * float(rng.uniform(0.4, 0.85))
        fa[0, 1:5] = [pxy[0], pxy[1], float(rng.uniform(-0.15, 0.05)), 0.5]
        frames = self._apply_macro(fa)
        self.fact = np.concatenate([x_before[None], frames], axis=0)
        self.fa = fa
        self.step_count = 0

        x_now = self.fact[-1]
        g_ang = float(rng.uniform(-math.pi, math.pi))
        g_rad = float(rng.uniform(0.60, 1.25))
        self.goal = np.zeros(9, np.float32)
        self.goal[:2] = np.clip(x_now[1, :2] + g_rad * np.array([math.cos(g_ang), math.sin(g_ang)]), -1.2, 1.2)
        self.goal[2] = x_now[1, 2]
        self.goal[3:9] = _id_rot6()
        self.init_dist = float(np.linalg.norm(x_now[1, :3] - self.goal[:3]))
        return self._make_obs()

    def _make_obs(self):
        return dict(
            domain=self.domain,
            is_retro=False,
            x=self.fact[-1].copy(),
            fact=self.fact.copy(),
            fa=self.fa.copy(),
            role=self.role.copy(),
            goal=self.goal.copy(),
            geom=self.geom.copy(),
            parts=self.parts.copy(),
            part_mask=self.part_mask.copy(),
            ctrl_mask=self.ctrl_mask.copy(),
            coll_mask=self.coll_mask.copy(),
            act_scale=self.act_scale.copy(),
            target_idx=int(self.target_idx),
            init_dist=float(self.init_dist),
        )

    def step(self, act_7):
        prev_x = self.fact[-1].copy()
        frames = self._apply_macro(act_7)
        self.fact = np.concatenate([prev_x[None], frames], axis=0)
        self.fa = np.asarray(act_7, dtype=np.float32).copy()
        self.step_count += 1
        next_x = self.fact[-1]
        r, d_prev, d_next, coll = _universal_reward(prev_x, next_x, self.goal[:3], self.target_idx, self.coll_mask)
        done = self.step_count >= NEW4_HORIZON[self.domain]
        gdr_pct = 100.0 * (self.init_dist - d_next) / max(self.init_dist, 1e-4)
        info = dict(
            init_dist=self.init_dist, dist_prev=d_prev, dist_next=d_next,
            gdr_pct=gdr_pct, collateral=coll, harm=float(d_next > self.init_dist + 1e-4),
        )
        return self._make_obs(), r, done, info

    def rollout_paired_branches(self, acts_k):
        snap = self.snapshot()
        out = []
        for k in range(len(acts_k)):
            self.restore(snap)
            out.append(self._apply_macro(acts_k[k]))
        self.restore(snap)
        return np.stack(out, axis=0)

    def close(self):
        for e in self.envs.values():
            e.close()


# =============================================================================
# 3. State-Space TwoRoom with Hidden Cross-Zone Dynamics Switching + Multi-Body Obstacles
# =============================================================================
class TwoRoomHiddenZoneEnv:
    """State-Space Two-Room Physics directly targeting Fork-JEPA's flagship hidden-zone benchmark:
      - Arena [-1.5, 1.5]^2 split by a solid wall at x=0 with doorway y in [-0.38, +0.38].
      - Hidden Cross-Zone Dynamics Switch at x >= 0 (Room B):
          * Hidden actuator deflection angle theta_R (ID: [-35, +35] deg -> OOD: +-55 / +-70 deg!)
          * Hidden lateral drift/wind (w_x, w_y) & hidden damping gamma_R
      - Compositional Multi-Body Extrapolation:
          * ID: 1 movable obstacle disc in Room B
          * OOD: 3 movable obstacle discs in Room B (collateral avoidance + cross-talk test!)
    """

    def __init__(self):
        self.domain = 'tworoom'
        self.door_half = 0.38
        self.wall_half_x = 0.05
        self.arena = 1.48
        self.r_agent = 0.12
        self.r_obs = 0.14
        self.dt = 0.02
        self.substeps_per_frame = 5
        self.n_frames = 5
        self.act_scale = NEW4_ACT_BOUNDS['tworoom'].copy()

        self.k_obs = 1
        self.pos = np.zeros((4, 2), np.float64)
        self.vel = np.zeros((4, 2), np.float64)
        self.mass = np.ones(4, np.float64)
        self.theta_r = 0.0
        self.wind_r = np.zeros(2, np.float64)
        self.damp_l = 0.85
        self.damp_r = 0.85
        self.goal = np.zeros(9, np.float32)
        self.fact = np.zeros((6, N_SLOTS, STATE_DIM), np.float32)
        self.fa = np.zeros((N_SLOTS, ACT_DIM), np.float32)
        self.init_dist = 1.0
        self.step_count = 0
        self._refresh_meta(1)

    def _refresh_meta(self, k_obs):
        self.k_obs = int(k_obs)
        self.role, self.geom, self.parts, self.part_mask, self.ctrl_mask, self.coll_mask, self.target_idx = _build_static_meta('tworoom', self.k_obs)

    def _read_state(self):
        x = np.zeros((N_SLOTS, STATE_DIM), np.float32)
        n_act = 1 + self.k_obs
        for i in range(n_act):
            x[i, 0:2] = self.pos[i]
            x[i, 2] = 0.10
            ang = math.atan2(self.vel[i, 1], self.vel[i, 0]) if np.linalg.norm(self.vel[i]) > 1e-3 else 0.0
            x[i, 3:9] = _planar_rot6(ang)
        # Static walls at slots 4 (upper) & 5 (lower)
        x[4, :3] = [0.0, 0.94, 0.10]; x[4, 3:9] = _id_rot6()
        x[5, :3] = [0.0, -0.94, 0.10]; x[5, 3:9] = _id_rot6()
        return x

    def snapshot(self):
        return dict(pos=self.pos.copy(), vel=self.vel.copy())

    def restore(self, snap):
        self.pos[:] = snap['pos']
        self.vel[:] = snap['vel']

    def _substep(self, u_xy):
        n_act = 1 + self.k_obs
        # Apply force to agent (node 0) with SHARP HIDDEN CROSS-ZONE DYNAMICS SWITCH at x >= 0!
        in_room_b = self.pos[0, 0] >= 0.0
        if in_room_b:
            c, s = math.cos(self.theta_r), math.sin(self.theta_r)
            f_ag = np.array([c * u_xy[0] - s * u_xy[1], s * u_xy[0] + c * u_xy[1]]) * 5.2 + self.wind_r
            damp_0 = self.damp_r
        else:
            f_ag = u_xy * 5.2
            damp_0 = self.damp_l

        self.vel[0] = self.vel[0] * math.exp(-damp_0 * self.dt) + (f_ag / self.mass[0]) * self.dt
        for i in range(1, n_act):
            di = self.damp_r if self.pos[i, 0] >= 0.0 else self.damp_l
            wi = self.wind_r * 0.35 if self.pos[i, 0] >= 0.0 else 0.0
            self.vel[i] = self.vel[i] * math.exp(-di * self.dt) + (wi / self.mass[i]) * self.dt

        self.pos[:n_act] += self.vel[:n_act] * self.dt

        # Elastic disc-disc collisions
        radii = [self.r_agent] + [self.r_obs] * self.k_obs
        for i in range(n_act):
            for j in range(i + 1, n_act):
                diff = self.pos[j] - self.pos[i]
                dist = float(np.linalg.norm(diff))
                min_d = radii[i] + radii[j]
                if dist < min_d:
                    nrm = diff / max(dist, 1e-6)
                    pen = min_d - dist
                    inv_m = (1.0 / self.mass[i]) + (1.0 / self.mass[j])
                    self.pos[i] -= nrm * (pen * (1.0 / self.mass[i]) / inv_m)
                    self.pos[j] += nrm * (pen * (1.0 / self.mass[j]) / inv_m)
                    rv = float(np.dot(self.vel[j] - self.vel[i], nrm))
                    if rv < 0.0:
                        imp = -(1.0 + 0.72) * rv / inv_m
                        self.vel[i] -= (imp / self.mass[i]) * nrm
                        self.vel[j] += (imp / self.mass[j]) * nrm

        # Central wall (x=0, |y| > door_half) and outer boundary walls
        for i in range(n_act):
            ri = radii[i]
            # Outer box
            for ax in (0, 1):
                lim = self.arena - ri
                if self.pos[i, ax] > lim:
                    self.pos[i, ax] = lim
                    self.vel[i, ax] = -0.55 * abs(self.vel[i, ax])
                elif self.pos[i, ax] < -lim:
                    self.pos[i, ax] = -lim
                    self.vel[i, ax] = 0.55 * abs(self.vel[i, ax])
            # Central dividing wall segments (y >= door_half or y <= -door_half)
            if abs(self.pos[i, 1]) > self.door_half - 0.04:
                wx = self.wall_half_x + ri
                if abs(self.pos[i, 0]) < wx:
                    if self.pos[i, 0] >= 0.0:
                        self.pos[i, 0] = wx
                        self.vel[i, 0] = 0.55 * abs(self.vel[i, 0])
                    else:
                        self.pos[i, 0] = -wx
                        self.vel[i, 0] = -0.55 * abs(self.vel[i, 0])

    def _apply_macro(self, act_7):
        active = float(act_7[0, 0]) > 0.5
        u_xy = np.clip(act_7[0, 1:3], -1.0, 1.0).astype(np.float64) if active else np.zeros(2, np.float64)
        frames = []
        for _ in range(self.n_frames):
            for _ in range(self.substeps_per_frame):
                self._substep(u_xy)
            frames.append(self._read_state())
        return np.stack(frames, axis=0)

    def reset(self, split='train', seed=0):
        rng = np.random.default_rng(seed)
        k_obs = 3 if split == 'transfer' else 1
        self._refresh_meta(k_obs)
        if split == 'transfer':
            deg = float(rng.choice([-70.0, -55.0, 55.0, 70.0]))
            self.wind_r = rng.uniform(-1.3, 1.3, size=2)
            self.damp_r = float(rng.choice([0.30, 2.20]))
        else:
            deg = float(rng.uniform(-35.0, 35.0))
            self.wind_r = rng.uniform(-0.7, 0.7, size=2)
            self.damp_r = float(rng.uniform(0.55, 1.45))
        self.theta_r = math.radians(deg)
        self.damp_l = 0.90
        self.mass = np.ones(4, np.float64)
        for oi in range(k_obs):
            self.mass[1 + oi] = float(rng.uniform(0.7, 2.2))

        self.pos[:] = 0.0
        self.vel[:] = 0.0
        # Place agent near doorway in Room B or crossing into Room B so factual probe exposes hidden Room B dynamics!
        start_in_b = (seed % 2 == 0)
        if start_in_b:
            self.pos[0] = [float(rng.uniform(0.18, 0.45)), float(rng.uniform(-0.35, 0.35))]
        else:
            self.pos[0] = [float(rng.uniform(-0.32, -0.15)), float(rng.uniform(-0.22, 0.22))]

        # Place movable obstacle discs inside Room B (well separated)
        for oi in range(k_obs):
            for _ in range(100):
                cand = np.array([float(rng.uniform(0.45, 1.25)), float(rng.uniform(-1.15, 1.15))])
                if all(np.linalg.norm(cand - self.pos[j]) >= 0.38 for j in range(1 + oi)):
                    self.pos[1 + oi] = cand
                    break

        # Execute 1 factual probe step crossing into / moving inside Room B so closed-loop abduction sees Room B!
        x_before = self._read_state()
        fa = np.zeros((N_SLOTS, ACT_DIM), np.float32)
        fa[0, 0] = 1.0
        fa[0, 1:3] = [float(rng.uniform(0.45, 0.85)), float(rng.uniform(-0.45, 0.45))]
        frames = self._apply_macro(fa)
        self.fact = np.concatenate([x_before[None], frames], axis=0)
        self.fa = fa
        self.step_count = 0

        # Goal in Room B (or across doorway in Room A if started deep in B)
        self.goal = np.zeros(9, np.float32)
        if self.pos[0, 0] > 0.55 and (seed % 3 == 0):
            self.goal[:2] = [float(rng.uniform(-1.15, -0.45)), float(rng.uniform(-0.85, 0.85))]
        else:
            self.goal[:2] = [float(rng.uniform(0.65, 1.25)), float(rng.uniform(-1.05, 1.05))]
        self.goal[2] = 0.10
        self.goal[3:9] = _id_rot6()
        self.init_dist = float(np.linalg.norm(self.fact[-1, 0, :3] - self.goal[:3]))
        return self._make_obs()

    def _make_obs(self):
        return dict(
            domain=self.domain,
            is_retro=False,
            x=self.fact[-1].copy(),
            fact=self.fact.copy(),
            fa=self.fa.copy(),
            role=self.role.copy(),
            goal=self.goal.copy(),
            geom=self.geom.copy(),
            parts=self.parts.copy(),
            part_mask=self.part_mask.copy(),
            ctrl_mask=self.ctrl_mask.copy(),
            coll_mask=self.coll_mask.copy(),
            act_scale=self.act_scale.copy(),
            target_idx=int(self.target_idx),
            init_dist=float(self.init_dist),
        )

    def step(self, act_7):
        prev_x = self.fact[-1].copy()
        frames = self._apply_macro(act_7)
        self.fact = np.concatenate([prev_x[None], frames], axis=0)
        self.fa = np.asarray(act_7, dtype=np.float32).copy()
        self.step_count += 1
        next_x = self.fact[-1]
        r, d_prev, d_next, coll = _universal_reward(prev_x, next_x, self.goal[:3], self.target_idx, self.coll_mask)
        done = self.step_count >= NEW4_HORIZON[self.domain]
        gdr_pct = 100.0 * (self.init_dist - d_next) / max(self.init_dist, 1e-4)
        info = dict(
            init_dist=self.init_dist, dist_prev=d_prev, dist_next=d_next,
            gdr_pct=gdr_pct, collateral=coll, harm=float(d_next > self.init_dist + 1e-4),
        )
        return self._make_obs(), r, done, info

    def rollout_paired_branches(self, acts_k):
        snap = self.snapshot()
        out = []
        for k in range(len(acts_k)):
            self.restore(snap)
            out.append(self._apply_macro(acts_k[k]))
        self.restore(snap)
        return np.stack(out, axis=0)

    def close(self):
        pass


def make_stage48_env(domain):
    if domain in ('fetch_push', 'fetch_slide'):
        return FetchMacroEnv(domain)
    if domain == 'ogbench_cube':
        return OGBenchCubeMacroEnv()
    if domain == 'tworoom':
        return TwoRoomHiddenZoneEnv()
    raise ValueError(f'Unknown Stage 48 domain: {domain}')


# =============================================================================
# 4. Standard Gymnasium Wrapper for 100% Official RL Baselines (TD-MPC2, CrossQ, TQC, SAC, PPO, FastTD3)
# =============================================================================
class Stage48GymEnv(gym.Env):
    """Exact Gymnasium wrapper around any Stage 48 benchmark for 100% official unmodified RL libraries!

    Provides the EXACT same observation information (all 6 node poses + factual velocity + last action +
    goal + masks) as a flat float32 vector, and maps continuous Box action [-1, 1]^{A_active} directly
    into the exact universal (6, 7) tensor (including optional abstention threshold? No: pure continuous
    control matching standard Gym continuous-control benchmarks!).
    """
    metadata = {'render_modes': []}

    def __init__(self, domain, split='train', seed_base=700000):
        super().__init__()
        self.domain = domain
        self.split = split
        self.seed_base = int(seed_base)
        self.ep_counter = 0
        self.core = make_stage48_env(domain)
        self.act_scale = NEW4_ACT_BOUNDS[domain].copy()
        self.active_dims = np.where(self.act_scale > 1e-4)[0]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(len(self.active_dims),), dtype=np.float32)
        # Flat obs: x[54] + (x - goal)[54] + v_fact[54] + (fact[-1]-fact[0])[54] + fa_0[7] + role[18] + masks[12] + goal[9] = 262
        self.observation_space = spaces.Box(low=-50.0, high=50.0, shape=(262,), dtype=np.float32)
        self._last_obs_dict = None

    @staticmethod
    def flatten_obs(o):
        x = o['x']                           # (6, 9)
        fact = o['fact']                     # (6, 6, 9)
        goal = o['goal']                     # (9,)
        v = fact[-1] - fact[-2]
        df = fact[-1] - fact[0]
        rel_g = x - goal[None, :]
        vec = np.concatenate([
            x.reshape(-1),
            rel_g.reshape(-1),
            v.reshape(-1),
            df.reshape(-1),
            o['fa'][0].reshape(-1),
            o['role'].reshape(-1),
            o['ctrl_mask'].reshape(-1),
            o['coll_mask'].reshape(-1),
            goal.reshape(-1),
        ], axis=0).astype(np.float32)
        return np.clip(vec, -50.0, 50.0)

    def reset(self, *, seed=None, options=None):
        if seed is None:
            s = self.seed_base + self.ep_counter
            self.ep_counter += 1
        else:
            s = int(seed)
        self._last_obs_dict = self.core.reset(split=self.split, seed=s)
        return self.flatten_obs(self._last_obs_dict), dict(obs_dict=self._last_obs_dict)

    def step(self, action):
        act_7 = np.zeros((N_SLOTS, ACT_DIM), np.float32)
        u = np.clip(np.asarray(action, dtype=np.float32).reshape(-1), -1.0, 1.0)
        act_7[0, 0] = 1.0
        for idx, d in enumerate(self.active_dims):
            act_7[0, 1 + d] = u[idx] * self.act_scale[d]
        o, r, done, info = self.core.step(act_7)
        self._last_obs_dict = o
        info['obs_dict'] = o
        return self.flatten_obs(o), float(r), bool(done), False, info

    def close(self):
        self.core.close()
