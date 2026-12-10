"""Stage 52 Fixed Environments & MDP-Correct Gymnasium Wrapper.

Fixes verified Stage 48-51 defects WITHOUT touching historical Stage 48-51 code:
  1. Eliminates `seed % 100000` MuJoCo reset collisions across train/val/confirm via deterministic
     31-bit Knuth hash `seed_hash31(seed)`.
  2. Restores Markovian finite-horizon MDP for all RL baselines:
       - Appends normalized step progress `t_norm = step_count / horizon` to flat obs (`263` dims).
       - Returns `terminated=False, truncated=bool(done)` with `info['TimeLimit.truncated']` so
         off-policy & PPO baselines do NOT zero out Bellman bootstrap on 16.7%-20% of transitions.
  3. Saves and restores global `np.random` state around `core.reset()` so RL/SPU replay RNG is
     NEVER perturbed by MuJoCo/OGBench resets.
  4. Reports TRUE official API rewards vs non-official distance proxies cleanly:
       - FetchPush/FetchSlide: BOTH official `Fetch*Dense-v4` (`-dist_phys`) AND official sparse
         `Fetch*-v4` (`compute_reward()` in {-1, 0}) + `_is_success` (0.05m).
       - OGBench-Cube: TRUE official sparse reward `sum(succ) - len(succ)` via `_compute_successes()`
         (0.04m) + both `cube0_target_success` and `all3_keep_success`; `-dist_phys` is explicitly
         isolated as `neg_dist_phys_proxy` (NEVER mislabeled as OGBench official reward!).
"""
import math
import os

os.environ.setdefault('MUJOCO_GL', 'egl')

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from whatif.stage48.envs import (
    ACT_DIM,
    N_SLOTS,
    NEW4_ACT_BOUNDS,
    NEW4_DOMAINS,
    NEW4_HORIZON,
    FetchMacroEnv,
    OGBenchCubeMacroEnv,
    TwoRoomHiddenZoneEnv,
    _id_rot6,
)
from whatif.stage49.manifest import NATIVE_SCALE, NATIVE_SUCCESS_THRESH


def seed_hash31(seed):
    """Deterministic 31-bit Knuth multiplicative hash eliminating `seed % 100000` split collisions."""
    return int(((int(seed) + 1) * 2654435761) & 0x7FFFFFFF)


class FetchMacroEnvS52(FetchMacroEnv):
    """Collision-free FetchMacroEnv preserving exact physics while using 31-bit hashed MuJoCo reset seeds."""

    def reset(self, split='train', seed=0):
        rng = np.random.default_rng(seed)
        self._set_physics(rng, split)
        self.env.reset(seed=seed_hash31(seed))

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


class OGBenchCubeMacroEnvS52(OGBenchCubeMacroEnv):
    """Collision-free OGBenchCubeMacroEnv using 31-bit hashed reset seeds (no `seed % 100000`)."""

    def reset(self, split='train', seed=0):
        rng = np.random.default_rng(seed)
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

        self.env.reset(seed=seed_hash31(seed))
        c0_p = self.u._data.xpos[mc['bids'][0]].copy()
        ang_s = float(rng.uniform(-math.pi, math.pi))
        target_ef = c0_p + np.array([0.055 * math.cos(ang_s), 0.055 * math.sin(ang_s), 0.005])
        for _ in range(24):
            ef_p = self.u._data.site_xpos[self.u._model.site('ur5e/robotiq/pinch').id]
            d = np.clip((target_ef - ef_p) * 8.0, -1.0, 1.0)
            self.env.step(np.array([d[0], d[1], d[2], 0.0, 1.0], np.float32))

        x_before = self._read_state()
        fa = np.zeros((N_SLOTS, ACT_DIM), np.float32)
        fa[0, 0] = 1.0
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


def make_stage52_env(domain):
    if domain in ('fetch_push', 'fetch_slide'):
        return FetchMacroEnvS52(domain)
    if domain == 'ogbench_cube':
        return OGBenchCubeMacroEnvS52()
    if domain == 'tworoom':
        return TwoRoomHiddenZoneEnv()
    raise ValueError(f'Unknown Stage 52 domain: {domain}')


def compute_audited_step_metrics_s52(core, dist_scaled, init_cube_phys=None):
    """Compute TRUE upstream API rewards & success metrics with zero mislabeling.

    Explicitly separates:
      - `official_api_reward`:
          * `fetch_push` / `fetch_slide`: official `FetchPushDense-v4` / `FetchSlideDense-v4` dense
            reward (`-dist_phys` in meters); sparse `FetchPush-v4` (`compute_reward()` in {-1, 0})
            is ALSO logged in `official_sparse_reward`.
          * `ogbench_cube`: TRUE official OGBench sparse reward `sum(succ) - len(succ)` from
            `env.unwrapped._compute_successes()`! `-dist_phys` is ONLY logged separately as
            `neg_dist_phys_proxy` (non-official diagnostic proxy).
          * `tworoom`: custom non-official benchmark (`neg_dist_phys_proxy = -dist_phys`).
      - `official_success`: `_is_success` (Fetch 0.05m), `_compute_successes()[0]` (OGBench single-target
        cube_0 0.04m adaptation), or `dist < 0.25` (TwoRoom custom).
      - `ogbench_all_cubes_keep`: 1.0 iff ALL cubes satisfy `<= 0.04m` (cube 0 at target & bystanders intact).
    """
    dom = core.domain
    dist_phys = float(dist_scaled) / NATIVE_SCALE[dom]

    if dom in ('fetch_push', 'fetch_slide'):
        achieved = core.u.data.xpos[core.obj_body_id].copy()
        desired = core.origin.astype(np.float64) + core.goal[:3].astype(np.float64) / float(core.scale)
        api_succ = float(core.u._is_success(achieved, desired))
        api_sparse = float(core.u.compute_reward(achieved, desired, {}))
        dist_m = float(np.linalg.norm(achieved - desired))
        return dict(
            dist_phys=dist_m,
            neg_dist_phys_proxy=-dist_m,
            official_api_reward=-dist_m,            # Official Fetch*Dense-v4 reward = -dist(m)
            official_sparse_reward=api_sparse,      # Official Fetch*-v4 sparse reward in {-1, 0}
            official_success=api_succ,              # Official Fetch _is_success (0.05m)
            goal_thresh_success=api_succ,
            ogbench_all_cubes_keep=api_succ,
            api_sparse_reward=api_sparse,
            native_dense_r=-dist_m,
        )

    if dom == 'ogbench_cube':
        desired_0 = core.origin.astype(np.float64) + core.goal[:3].astype(np.float64) / float(core.scale)
        core.u._data.mocap_pos[core.u._cube_target_mocap_ids[0]] = desired_0
        if init_cube_phys is not None:
            for ci in range(1, core.k_cubes):
                core.u._data.mocap_pos[core.u._cube_target_mocap_ids[ci]] = init_cube_phys[ci]
        succ_list = core.u._compute_successes()
        target_succ = float(bool(succ_list[0]))
        all_keep = float(all(bool(s) for s in succ_list))
        api_sparse = float(sum(bool(s) for s in succ_list) - len(succ_list))
        return dict(
            dist_phys=dist_phys,
            neg_dist_phys_proxy=-dist_phys,         # Non-official diagnostic proxy ONLY!
            official_api_reward=api_sparse,         # TRUE OGBench official sparse reward!
            official_sparse_reward=api_sparse,
            official_success=target_succ,           # Single-cube-0 target adaptation (0.04m)
            goal_thresh_success=target_succ,
            ogbench_all_cubes_keep=all_keep,        # All-3-cube keep success (0.04m)
            api_sparse_reward=api_sparse,
            native_dense_r=-dist_phys,              # Legacy proxy field name kept for audit diff
        )

    # Custom TwoRoom state-space extension (NOT an official third-party benchmark)
    succ = float(dist_phys < NATIVE_SUCCESS_THRESH['tworoom'])
    return dict(
        dist_phys=dist_phys,
        neg_dist_phys_proxy=-dist_phys,
        official_api_reward=-dist_phys,
        official_sparse_reward=float(-1.0 if succ < 0.5 else 0.0),
        official_success=succ,
        goal_thresh_success=succ,
        ogbench_all_cubes_keep=succ,
        api_sparse_reward=float(-1.0 if succ < 0.5 else 0.0),
        native_dense_r=-dist_phys,
    )


class Stage52GymEnv(gym.Env):
    """MDP-fixed Gymnasium wrapper for Stage 52 RL baselines (terminated=False, truncated=True, +t_norm, safe RNG)."""
    metadata = {'render_modes': []}

    def __init__(self, domain, split='train', seed_base=700000):
        super().__init__()
        self.domain = domain
        self.split = split
        self.seed_base = int(seed_base)
        self.ep_counter = 0
        self.core = make_stage52_env(domain)
        self.horizon = int(NEW4_HORIZON[domain])
        self.act_scale = NEW4_ACT_BOUNDS[domain].copy()
        self.active_dims = np.where(self.act_scale > 1e-4)[0]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(len(self.active_dims),), dtype=np.float32)
        # 262 base obs + 1 normalized step progress t / H = 263 dims
        self.observation_space = spaces.Box(low=-50.0, high=50.0, shape=(263,), dtype=np.float32)
        self._last_obs_dict = None

    def flatten_obs(self, o):
        x = o['x']
        fact = o['fact']
        goal = o['goal']
        v = fact[-1] - fact[-2]
        df = fact[-1] - fact[0]
        rel_g = x - goal[None, :]
        t_norm = np.array([float(self.core.step_count) / max(1.0, float(self.horizon))], dtype=np.float32)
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
            t_norm,
        ], axis=0).astype(np.float32)
        return np.clip(vec, -50.0, 50.0)

    def reset(self, *, seed=None, options=None):
        if seed is None:
            s = self.seed_base + self.ep_counter
            self.ep_counter += 1
        else:
            s = int(seed)
        rng_state = np.random.get_state()
        try:
            np.random.seed(seed_hash31(s))
            self._last_obs_dict = self.core.reset(split=self.split, seed=s)
        finally:
            np.random.set_state(rng_state)
        return self.flatten_obs(self._last_obs_dict), dict(obs_dict=self._last_obs_dict)

    def step(self, action):
        act_7 = np.zeros((N_SLOTS, ACT_DIM), np.float32)
        u = np.clip(np.asarray(action, dtype=np.float32).reshape(-1), -1.0, 1.0)
        # Support clean zero-norm abstention if RL outputs near-zero command (||u|| < 0.02)
        if float(np.linalg.norm(u)) >= 0.02:
            act_7[0, 0] = 1.0
            for idx, d in enumerate(self.active_dims):
                act_7[0, 1 + d] = u[idx] * self.act_scale[d]
        o, r, done, info = self.core.step(act_7)
        self._last_obs_dict = o
        info['obs_dict'] = o
        info['TimeLimit.truncated'] = bool(done)
        # Finite-horizon time limit is TRUNCATION, NOT absorbing termination!
        return self.flatten_obs(o), float(r), False, bool(done), info

    def close(self):
        self.core.close()
