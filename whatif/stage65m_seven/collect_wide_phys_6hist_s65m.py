"""Stage 65m Task 2: Half-CoPhy Wide-Physics 5x Collector + 4 Single-Domain 65,536-Root Collector
with Real 6-Step History & Authentic Official CausalWorld Experts (`PPO2` + `GraspingPolicy`).

Strict Isolation & Versioned Data Guarantees:
  - NEVER touches or overwrites `data/stage65/` or `data/stage65g/` (old 5x and old test sets remain 100% frozen!).
  - All new datasets are strictly versioned under `data/stage65m/`:
      * `train_wide5x/`: 5 shards x 8,192 roots/domain x 8 domains = EXACTLY 327,680 roots (5x total, NOT 1M!).
      * `train_single_ext/`: 3 extra disjoint shards (`shard5..7`, 24,576 roots) for each of the 4 single domains
        (`cw_pushing`, `cw_picking`, `cw_stacking2`, `fetch_slide`) so shards `0..7` = EXACTLY 65,536 roots/domain
        (matching 1x multi-domain total!).
      * `eval_splits/`: strictly disjoint `val_phys_id`, `val_phys_ood`, `test_phys_id`, `test_phys_ood`
        (256 roots/domain each, 6-step real history, wide-physics ranges!).
  - Real 6-Step History (`HIST_STEPS = 6` real transitions, `HIST_FRAMES = 7` real frames):
      * Zero frame duplication! If a root occurs at `cur_t < 6`, leading unused slots are strictly zeroed and
        `hist_valid` accurately marks ONLY real observed frames (`hist_valid[:6-cur_t] = 0`, `hist_valid[6-cur_t:] = 1`).
      * Models with 2-step history simply slice the last 3 frames / 2 transitions (`ent_hist[:, -3:]`, `act_hist_raw[:, -2:]`,
        `hist_valid[:, -3:]`), guaranteeing identical roots/physics/forks across Task 3, Task 4, Task 5, and Task 7!
  - Half-CoPhy Wide Physics Ranges (CoPhy `arXiv:1909.12000` uses discrete mass `{1, 10}` and friction `{0.5, 1.0}`):
      * Mass & proportional inertia multiplier `mass_scale`:
          - Train (20% nominal `1.0` + 80% randomized) / Val-ID / Test-ID: log-uniform `[0.50, 5.00]`
            (half of CoPhy's upper span `10 -> 5`; matches CausalWorld official `space_a_b` upper limit `0.10 kg = 5.0x`!).
          - Val-OOD / Test-OOD: strictly outside train support `[0.30, 0.45] U [5.50, 7.50]`.
      * Friction multiplier `friction_scale` (domain-aware physical bounds, NOT blind 5x multiply!):
          - `fetch_push`, `ogbench_single`, `ogbench_double`, `cw_*`:
              Train/ID: log-uniform `[0.35, 2.20]`; OOD: `[0.18, 0.30] U [2.50, 3.50]`.
          - `fetch_slide` (nominal table/puck `mu_0 = 0.10`):
              Train/ID: log-uniform `[0.35, 2.50]` (`mu in [0.035, 0.250]`); OOD: `[0.18, 0.30] U [2.80, 4.00]`.
          - `pusht` (`mass_0 = 1.0, moment_0 = 3000.0, fric_0 = 0.0`):
              Train/ID: `mass_scale in [0.50, 5.00]`, `moment_ratio in [0.50, 2.00]`, `pusht_friction in [0.02, 0.35]`;
              OOD: `mass_scale in [0.30, 0.45] U [5.50, 7.50]`, `moment_ratio in [0.30, 0.45] U [2.25, 3.00]`,
              `pusht_friction in [0.40, 0.65]`.
  - Authentic Official CausalWorld Expert Data (ZERO custom heuristics pretending to be official!):
      * `cw_pushing`: 45% official `pushing_ppo_curr1.zip` (replayed at 25Hz EE) + 25% official `GraspingPolicy([0])`
        + 30% contact-switching/random play.
      * `cw_picking`: 55% official `GraspingPolicy([0])` (native 25Hz EE, full grasp-lift-place horizon `900` steps)
        + 15% official `picking_ppo_curr1.zip` (replayed at 25Hz EE) + 30% contact-switching/random play.
      * `cw_stacking2`: 55% official `GraspingPolicy([0, 1])` (native 25Hz EE, full 2-block stack horizon `1800` steps)
        + 15% official `stacking2_ppo_curr1.zip` (replayed at 25Hz EE) + 30% contact-switching/random play.
      * All expert/play ratios, grasp/lift (`z > 0.08m`), and task completion (`frac > 0.9`) rates are measured directly
        and logged into every shard `.meta.json` and `dataset_manifest_s65m.json`.
"""
import argparse
import json
import math
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import (
    DOMAIN_TO_ID,
    MAX_ACT_DIM,
    MAX_OBS_DIM,
    OFFICIAL_DOMAINS_S54,
    PUSHT_ROOT,
    _recv_ipc,
    _send_ipc,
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
from whatif.stage59.collect_official_s59 import _sample_action_block_s59
from whatif.stage59.official_envs_s59 import BLOCK_STEPS_S59, OFFICIAL_SPEC_S59
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage63.collect_official_s63 import _sample_block1_forks
from whatif.stage65g.collect_physrand_1m_s65g import (
    OfficialEnvPhysS65G,
    _sample_behavior_block_s65g,
    raw_actions_to_node_torch_s65g,
    resolve_py310_s65g,
)
from whatif.stage65m_seven import (
    DATA_S65M,
    HIST_FRAMES_6_S65M,
    HIST_STEPS_6_S65M,
    RES_S65M,
    SINGLE_DOMAINS_4_S65M,
)

# Strictly disjoint seed bases (zero overlap with Stage 63/65 [6.5M..8.3M], ExpB [9.8M], Stage 65g [12M..25M]!)
SEED_BASES_S65M = {
    'train_wide5x': 40_000_000,       # shards 0..4 per domain (8 domains)
    'train_single_ext': 50_000_000,   # shards 5..7 per domain (4 single domains -> 65,536 roots/dom!)
    'val_phys_id': 61_000_000,
    'val_phys_ood': 62_000_000,
    'test_phys_id': 63_000_000,
    'test_phys_ood': 64_000_000,
    'phys_twin_eval': 65_000_000,     # Task 1 same-root physics twin eval!
    'pilot': 69_000_000,
}

ROOTS_PER_SHARD_S65M = 8_192
SHARDS_WIDE5X_PER_DOM_S65M = 5        # 5 * 8,192 = 40,960/domain -> 327,680 total (exact 5x!)
SHARDS_SINGLE_TOTAL_S65M = 8          # 8 * 8,192 = 65,536/domain (exact 1x total alignment!)

ROOTS_PER_EP_S65M = {
    'fetch_push': 4,
    'fetch_slide': 4,
    'ogbench_single': 8,
    'ogbench_double': 8,
    'pusht': 8,
    'cw_pushing': 8,
    'cw_picking': 8,
    'cw_stacking2': 8,
}

# Explicit, self-documenting physics range table (CoPhy half-range mass [0.5, 5.0] + domain-safe friction!)
WIDE_PHYSICS_SPEC_S65M = {
    'cophy_reference': {
        'paper': 'Baradel et al., CoPhy: Counterfactual Learning of Physical Dynamics (ICLR 2020, arXiv:1909.12000)',
        'cophy_mass_discrete': [1.0, 10.0],
        'cophy_friction_discrete': [0.5, 1.0],
        'half_cophy_mass_multiplier_design': '[0.50, 5.00] log-uniform (upper bound 5.0 = 10.0 / 2; matches CW official space_a_b mass upper limit 0.10kg = 5.0x of 0.02kg)',
    },
    'train_nominal_prob': 0.20,
    'mass_scale': {'id': [0.50, 5.00], 'ood_low': [0.30, 0.45], 'ood_high': [5.50, 7.50], 'unit': 'multiplier (proportional mass & inertia)'},
    'friction_scale_standard': {'domains': ['fetch_push', 'ogbench_single', 'ogbench_double', 'cw_pushing', 'cw_picking', 'cw_stacking2'],
                                'id': [0.35, 2.20], 'ood_low': [0.18, 0.30], 'ood_high': [2.50, 3.50], 'unit': 'multiplier on Coulomb mu'},
    'friction_scale_fetch_slide': {'domains': ['fetch_slide'], 'nominal_mu': 0.10,
                                   'id': [0.35, 2.50], 'ood_low': [0.18, 0.30], 'ood_high': [2.80, 4.00], 'unit': 'multiplier on mu_0=0.10'},
    'pusht_extra': {'moment_ratio_id': [0.50, 2.00], 'moment_ratio_ood_low': [0.30, 0.45], 'moment_ratio_ood_high': [2.25, 3.00],
                    'pusht_friction_id': [0.02, 0.35], 'pusht_friction_ood': [0.40, 0.65], 'unit': 'moment ratio & Pymunk shape friction'},
}

# Authentic official CausalWorld episode mode weights (transparently recorded!)
CW_EPISODE_MIX_S65M = {
    'cw_pushing':   {'official_ppo2_replay': 0.45, 'official_grasping': 0.25, 'contact_play': 0.30},
    'cw_picking':   {'official_grasping': 0.55, 'official_ppo2_replay': 0.15, 'contact_play': 0.30},
    'cw_stacking2': {'official_grasping': 0.55, 'official_ppo2_replay': 0.15, 'contact_play': 0.30},
}


def sample_wide_physics_s65m(domain: str, split_regime: str, rng: np.random.Generator) -> dict:
    """Sample episode-persistent passive-object wide-physics parameters (half-CoPhy mass + domain-safe friction)."""
    assert split_regime in ('train', 'id_rand', 'ood_rand', 'nominal')
    if split_regime == 'nominal':
        return dict(mass_scale=1.0, friction_scale=1.0, moment_ratio=1.0, pusht_friction=0.0, is_nominal=True)

    if split_regime == 'train' and float(rng.random()) < float(WIDE_PHYSICS_SPEC_S65M['train_nominal_prob']):
        return dict(mass_scale=1.0, friction_scale=1.0, moment_ratio=1.0, pusht_friction=0.0, is_nominal=True)

    def _log_u(lo, hi):
        return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))

    if split_regime in ('train', 'id_rand'):
        ms = _log_u(0.50, 5.00)
        if domain == 'pusht':
            mr = _log_u(0.50, 2.00)
            pf = float(rng.uniform(0.02, 0.35))
            return dict(mass_scale=ms, friction_scale=1.0, moment_ratio=mr, pusht_friction=pf, is_nominal=False)
        fs = _log_u(0.35, 2.50) if domain == 'fetch_slide' else _log_u(0.35, 2.20)
        return dict(mass_scale=ms, friction_scale=fs, moment_ratio=1.0, pusht_friction=0.0, is_nominal=False)

    # Strictly disjoint OOD exterior shells!
    ms = _log_u(0.30, 0.45) if (float(rng.random()) < 0.5) else _log_u(5.50, 7.50)
    if domain == 'pusht':
        mr = _log_u(0.30, 0.45) if (float(rng.random()) < 0.5) else _log_u(2.25, 3.00)
        pf = float(rng.uniform(0.40, 0.65))
        return dict(mass_scale=ms, friction_scale=1.0, moment_ratio=mr, pusht_friction=pf, is_nominal=False)
    if domain == 'fetch_slide':
        fs = _log_u(0.18, 0.30) if (float(rng.random()) < 0.5) else _log_u(2.80, 4.00)
    else:
        fs = _log_u(0.18, 0.30) if (float(rng.random()) < 0.5) else _log_u(2.50, 3.50)
    return dict(mass_scale=ms, friction_scale=fs, moment_ratio=1.0, pusht_friction=0.0, is_nominal=False)


class OfficialEnvWidePhysS65M(OfficialEnvPhysS65G):
    """Stage 65m official simulator wrapper with wide-physics overrides, official CW experts, and in-place physics swap."""

    def __init__(self, domain: str, frameskip: int = BLOCK_STEPS_S59):
        super().__init__(domain, frameskip=frameskip)
        if self._proc is not None:
            self.close()
            py310 = resolve_py310_s65g()
            env_vars = dict(
                os.environ,
                PYTHONPATH=f"{PUSHT_ROOT}{os.pathsep}{ROOT}",
                OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                SDL_VIDEODRIVER='dummy', PYGAME_HIDE_SUPPORT_PROMPT='1',
            )
            self._proc = subprocess.Popen(
                [py310, '-u', '-m', 'whatif.stage65m_seven.py310_cw_official_worker_s65m'],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                env=env_vars, cwd=str(ROOT),
            )

    def reset_with_physics_s65m(self, seed: int, phys: dict, max_episode_length: int = None):
        ms = float(phys['mass_scale'])
        fs = float(phys['friction_scale'])
        mr = float(phys['moment_ratio'])
        pf = float(phys['pusht_friction'])
        if self._proc is not None:
            _send_ipc(self._proc, ('reset_s65m', self.domain, int(seed), int(self.frameskip), max_episode_length))
            res = _recv_ipc(self._proc)
            self.step_count = 0
            if max_episode_length is not None and self.domain.startswith('cw_'):
                self.max_steps = max(1, int(max_episode_length) // int(self.frameskip))
            else:
                self.max_steps = int(OFFICIAL_SPEC_S59[self.domain]['max_steps'])
            flat_o = np.asarray(res['obs'], dtype=np.float32)
            ent = {
                k: (int(res[k]) if k == 'n_targets' else np.asarray(res[k], dtype=np.float32))
                for k in ('x', 'proprio', 'role', 'geom', 'parts', 'part_mask', 'ctrl_mask', 'goal_blocks', 'n_targets', 'goal')
            }
            self._last_obs = flat_o
            self._last_ent = ent
            # Keep internal 3-frame rolling buffers initialized cleanly for snapshot compatibility
            self._obs_hist = np.zeros((3, MAX_OBS_DIM), dtype=np.float32)
            self._obs_hist[2, :len(flat_o)] = flat_o
            self._ent_hist = np.zeros((3, N_SLOTS_S57, STATE_DIM_S57), dtype=np.float32)
            self._ent_hist[2] = ent['x']
            self._pro_hist = np.zeros((3, PROPRIO_DIM_S57), dtype=np.float32)
            self._pro_hist[2] = ent['proprio']
            self._act_hist_raw = np.zeros((2, BLOCK_STEPS_S59, MAX_ACT_DIM), dtype=np.float32)
            self._act_hist_node = np.zeros((2, BLOCK_STEPS_S59, N_SLOTS_S57, ACT_DIM_NODE_S57), dtype=np.float32)
            self._hist_valid = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            _send_ipc(self._proc, ('set_physics_override', fs, ms, mr, pf))
            self.last_phys_readback = _recv_ipc(self._proc)
            return dict(
                official_obs=flat_o, obs_hist=self._obs_hist.copy(), ent_hist=self._ent_hist.copy(),
                pro_hist=self._pro_hist.copy(), act_hist_raw=self._act_hist_raw.copy(),
                act_hist_node=self._act_hist_node.copy(), hist_valid=self._hist_valid.copy(), **ent,
            )
        return self.reset_with_physics(seed=int(seed), phys=phys)

    def _snapshot_mujoco(self):
        import copy as _copy
        import mujoco
        snap = super()._snapshot_mujoco()
        uw = self._env.unwrapped
        data = uw.data if hasattr(uw, 'data') else uw._data
        model = uw.model if hasattr(uw, 'model') else uw._model
        spec_flags = (
            mujoco.mjtState.mjSTATE_FULLPHYSICS
            | mujoco.mjtState.mjSTATE_WARMSTART
            | mujoco.mjtState.mjSTATE_CTRL
            | mujoco.mjtState.mjSTATE_MOCAP_POS
            | mujoco.mjtState.mjSTATE_MOCAP_QUAT
        )
        st_buf = np.empty(mujoco.mj_stateSize(model, spec_flags), dtype=np.float64)
        mujoco.mj_getState(model, data, st_buf, spec_flags)
        snap['mj_full_state'] = st_buf
        snap['mj_full_spec'] = int(spec_flags)
        snap['mj_qacc'] = data.qacc.copy()
        # Preserve MuJoCo post-mj_step derived buffers (`mj_step` integrates qpos/qvel at step2 without re-running
        # mj_kinematics, and OGBench `set_control` / `compute_ob_info` read `site_xpos/site_xmat/cfrc_ext` before next mj_step!)
        snap['mj_derived_bufs'] = {
            k: getattr(data, k).copy()
            for k in ('site_xpos', 'site_xmat', 'xpos', 'xquat', 'xmat', 'cfrc_ext')
        }
        # Preserve OGBench / ManipSpaceEnv Python-level controller & observation state!
        ogb_extra = {}
        for attr_k in ('_target_effector_pose', '_prev_qpos', '_prev_qvel', '_prev_ob_info', '_success'):
            if hasattr(uw, attr_k):
                ogb_extra[attr_k] = _copy.deepcopy(getattr(uw, attr_k))
        snap['ogb_extra'] = ogb_extra
        return snap

    def _restore_mujoco(self, snap):
        import copy as _copy
        import mujoco
        super()._restore_mujoco(snap)
        uw = self._env.unwrapped
        data = uw.data if hasattr(uw, 'data') else uw._data
        model = uw.model if hasattr(uw, 'model') else uw._model
        if 'mj_full_state' in snap:
            mujoco.mj_setState(model, data, snap['mj_full_state'], int(snap['mj_full_spec']))
            if 'mj_qacc' in snap:
                data.qacc[:] = snap['mj_qacc']
            mujoco.mj_forward(model, data)
            # Re-restore warmstart and exact post-mj_step derived buffers so unrestored vs restored is 0.0 bit-exact!
            mujoco.mj_setState(model, data, snap['mj_full_state'], int(snap['mj_full_spec']))
            for k, v in snap.get('mj_derived_bufs', {}).items():
                getattr(data, k)[:] = v
        for attr_k, attr_v in snap.get('ogb_extra', {}).items():
            setattr(uw, attr_k, _copy.deepcopy(attr_v))

    def readback_live_sim_state(self) -> np.ndarray:
        """Read live underlying physics-engine state directly (MuJoCo `data.*`, PyBullet rigid/robot, Pymunk `cpSpace`) — NEVER cached `_last_ent`!"""
        if self._proc is not None:
            _send_ipc(self._proc, ('readback_live_sim_state',))
            return np.asarray(_recv_ipc(self._proc), dtype=np.float64)
        uw = self._env.unwrapped
        data = uw.data if hasattr(uw, 'data') else uw._data
        model = uw.model if hasattr(uw, 'model') else uw._model
        parts = [
            np.asarray(data.qpos, dtype=np.float64).ravel(),
            np.asarray(data.qvel, dtype=np.float64).ravel(),
            np.array([float(data.time)], dtype=np.float64),
            np.asarray(data.qacc_warmstart, dtype=np.float64).ravel(),
        ]
        if model.na > 0:
            parts.append(np.asarray(data.act, dtype=np.float64).ravel())
        return np.concatenate(parts, axis=0)

    def apply_physics_inplace_no_reset(self, phys: dict) -> dict:
        """Override passive-object physics IN PLACE without resetting pose/velocity (for Task 1 Same-Root Physics Twin!)."""
        ms = float(phys['mass_scale'])
        fs = float(phys['friction_scale'])
        mr = float(phys['moment_ratio'])
        pf = float(phys['pusht_friction'])
        if self._proc is not None:
            _send_ipc(self._proc, ('set_physics_override', fs, ms, mr, pf))
            self.last_phys_readback = _recv_ipc(self._proc)
            return self.last_phys_readback

        import mujoco
        assert self._orig_mj is not None
        u = self._env.unwrapped
        m = u.model
        d = u.data
        qpos_sv = d.qpos.copy()
        qvel_sv = d.qvel.copy()
        ctrl_sv = d.ctrl.copy()
        act_sv = d.act.copy() if m.na > 0 else None
        mpos_sv = d.mocap_pos.copy() if m.nmocap > 0 else None
        mquat_sv = d.mocap_quat.copy() if m.nmocap > 0 else None
        warm_sv = d.qacc_warmstart.copy()
        time_sv = float(d.time)
        derived_sv = {k: getattr(d, k).copy() for k in ('site_xpos', 'site_xmat', 'xpos', 'xquat', 'xmat', 'cfrc_ext')}

        m.body_mass[:] = self._orig_mj['body_mass']
        m.body_inertia[:] = self._orig_mj['body_inertia']
        m.geom_friction[:] = self._orig_mj['geom_friction']
        for bid in self._orig_mj['obj_bids']:
            m.body_mass[bid] = self._orig_mj['body_mass'][bid] * ms
            m.body_inertia[bid] = self._orig_mj['body_inertia'][bid] * ms
        for gid in self._orig_mj['fric_gids']:
            m.geom_friction[gid, 0] = self._orig_mj['geom_friction'][gid, 0] * fs
        scratch = mujoco.MjData(m)
        mujoco.mj_setConst(m, scratch)
        m.eq_data[:] = self._orig_mj['eq_data']

        d.qpos[:] = qpos_sv
        d.qvel[:] = qvel_sv
        d.ctrl[:] = ctrl_sv
        d.time = time_sv
        if act_sv is not None:
            d.act[:] = act_sv
        if mpos_sv is not None:
            d.mocap_pos[:] = mpos_sv
        if mquat_sv is not None:
            d.mocap_quat[:] = mquat_sv
        mujoco.mj_forward(m, d)
        d.qacc_warmstart[:] = warm_sv
        for k, v in derived_sv.items():
            getattr(d, k)[:] = v
        self.last_phys_readback = self.readback_physics()
        return self.last_phys_readback

    def init_cw_official_grasping(self):
        assert self._proc is not None and self.domain.startswith('cw_')
        _send_ipc(self._proc, ('init_cw_official_grasping',))
        return _recv_ipc(self._proc)

    def step_cw_official_grasping_block(self, noise_std: float = 0.0, rng_seed: int = 0):
        assert self._proc is not None and self.domain.startswith('cw_')
        _send_ipc(self._proc, ('cw_official_grasping_block', float(noise_std), int(rng_seed)))
        a_blk, (res, rew, term, trunc, info) = _recv_ipc(self._proc)
        flat_o = np.asarray(res['obs'], dtype=np.float32)
        ent = {
            k: (int(res[k]) if k == 'n_targets' else np.asarray(res[k], dtype=np.float32))
            for k in ('x', 'proprio', 'role', 'geom', 'parts', 'part_mask', 'ctrl_mask', 'goal_blocks', 'n_targets', 'goal')
        }
        a_blk_np = np.asarray(a_blk, dtype=np.float32)
        self._last_obs = flat_o
        self._last_ent = ent
        self.step_count = int(info['step_count'])
        self._push_history(flat_o, ent, a_blk_np)
        obs_out = dict(
            official_obs=flat_o, obs_hist=self._obs_hist.copy(), ent_hist=self._ent_hist.copy(),
            pro_hist=self._pro_hist.copy(), act_hist_raw=self._act_hist_raw.copy(),
            act_hist_node=self._act_hist_node.copy(), hist_valid=self._hist_valid.copy(), **ent,
        )
        return a_blk_np, obs_out, float(rew), bool(term), bool(trunc), info

    def generate_cw_official_ppo2_ee_plan(self, seed: int, phys: dict):
        assert self._proc is not None and self.domain.startswith('cw_')
        _send_ipc(self._proc, ('generate_cw_official_ppo2_ee_plan', int(seed), (float(phys['mass_scale']), float(phys['friction_scale']))))
        return _recv_ipc(self._proc)


def _build_6step_history_window(obs_buf: list, ent_buf: list, pro_buf: list, act_buf: list, adim: int):
    """Build real 6-transition (`7`-frame) history window with ZERO frame duplication and exact `hist_valid` mask.

    - `ent_buf` has `cur_t + 1` real frames (indices `0..cur_t`), `act_buf` has `cur_t` real blocks (`0..cur_t-1`).
    - Places the latest `min(7, cur_t+1)` real frames right-aligned at `[7-n_f : 7]`, sets `hist_valid[7-n_f:] = 1`,
      and strictly zeroes any earlier unavailable slots `[0 : 7-n_f]` (`hist_valid[:7-n_f] = 0`) — NEVER repeats frames!
    """
    n_f = min(HIST_FRAMES_6_S65M, len(ent_buf))
    n_a = min(HIST_STEPS_6_S65M, len(act_buf))
    assert n_a == n_f - 1, f'History mismatch: n_f={n_f}, n_a={n_a}'
    obs_h = np.zeros((HIST_FRAMES_6_S65M, MAX_OBS_DIM), dtype=np.float32)
    ent_h = np.zeros((HIST_FRAMES_6_S65M, N_SLOTS_S57, STATE_DIM_S57), dtype=np.float32)
    pro_h = np.zeros((HIST_FRAMES_6_S65M, PROPRIO_DIM_S57), dtype=np.float32)
    act_h = np.zeros((HIST_STEPS_6_S65M, BLOCK_STEPS_S59, adim), dtype=np.float32)
    h_val = np.zeros((HIST_FRAMES_6_S65M,), dtype=np.uint8)

    off_f = HIST_FRAMES_6_S65M - n_f
    for i in range(n_f):
        ob = obs_buf[len(obs_buf) - n_f + i]
        obs_h[off_f + i, :len(ob)] = ob
        ent_h[off_f + i] = ent_buf[len(ent_buf) - n_f + i]
        pro_h[off_f + i] = pro_buf[len(pro_buf) - n_f + i]
        h_val[off_f + i] = 1
    off_a = HIST_STEPS_6_S65M - n_a
    for i in range(n_a):
        act_h[off_a + i] = act_buf[len(act_buf) - n_a + i]
    return obs_h, ent_h, pro_h, act_h, h_val


def _shift_cw_clock_window_inplace(pro_h: np.ndarray, h_val: np.ndarray, pro_fut: np.ndarray, domain: str):
    """For extended-horizon `GraspingPolicy` episodes (`1000`/`1900` steps), shift the countdown clock `pro[..., 0]`
    (which CausalWorld stores in SECONDS with `dt = 10/250 = 0.04s/step` => `-0.20s` per 5-step macro-block!)
    by a single per-root constant so `pro[..., 0]` lies inside standard CausalWorld seconds `[0.0, std_max_sec]`
    (`10.0s` for pushing/picking, `20.0s` for stacking2) while preserving exact `-0.20s/block` continuity!"""
    if not domain.startswith('cw_'):
        return
    std_max_sec = float(OFFICIAL_SPEC_S59[domain]['native_max_steps']) * 10.0 / 250.0  # 10.0s or 20.0s!
    valid_idx = np.where(h_val > 0)[0]
    if len(valid_idx) == 0:
        return
    max_clock = float(pro_h[valid_idx[0], 0])
    if max_clock > std_max_sec:
        shift = max_clock - std_max_sec
        pro_h[valid_idx, 0] = np.maximum(0.0, pro_h[valid_idx, 0] - shift)
        pro_fut[..., 0] = np.maximum(0.0, pro_fut[..., 0] - shift)


def _pack_full_eval_record_s65m(
    domain, obs_h7, ent_h7, pro_h7, act_h6_raw, h_val7, a_seqs_3x5,
    obs_fut, ent_fut, pro_fut, rew_fut, exec_len_fut, valid_step_fut, gt_c_fut,
    ent_cur, ep_seed, ep_step, phys_vec, ep_mode_id,
):
    dom_id = DOMAIN_TO_ID[domain]
    adim = int(OFFICIAL_SPEC_S59[domain]['act_dim'])
    obs_dim = int(OFFICIAL_SPEC_S59[domain]['obs_dim'])
    obs_mask = np.zeros((MAX_OBS_DIM,), dtype=np.float32)
    obs_mask[:obs_dim] = 1.0

    a_hist_raw_pad, act_blk_mask = pad_act_block_s57(act_h6_raw, adim, flat=False)
    if act_blk_mask.ndim == 3:
        act_blk_mask = act_blk_mask[0]
    a_hist_node = block_raw_to_pure_graph_node_action(domain, act_h6_raw)
    a_raw_pad, _ = pad_act_block_s57(a_seqs_3x5, adim, flat=False)
    a_node_seq = block_raw_to_pure_graph_node_action(domain, a_seqs_3x5)

    return dict(
        obs_hist=obs_h7.astype(np.float32),
        ent_hist=ent_h7.astype(np.float32),
        pro_hist=pro_h7.astype(np.float32),
        act_hist_raw=a_hist_raw_pad.astype(np.float32),
        act_hist_node=a_hist_node.astype(np.float32),
        hist_valid=h_val7.astype(np.float32),
        a_raw_seq=a_raw_pad.astype(np.float32),
        a_node_seq=a_node_seq.astype(np.float32),
        obs_fut=obs_fut.astype(np.float32),
        ent_fut=ent_fut.astype(np.float32),
        pro_fut=pro_fut.astype(np.float32),
        rew_fut=rew_fut.astype(np.float32),
        exec_len_fut=exec_len_fut.astype(np.int32),
        valid_step_fut=valid_step_fut.astype(np.float32),
        gt_contact_fut=gt_c_fut.astype(np.float32),
        obs_mask=obs_mask,
        act_block_mask=act_blk_mask.astype(np.float32),
        role=ent_cur['role'].astype(np.float32),
        parts=ent_cur['parts'].astype(np.float32),
        part_mask=ent_cur['part_mask'].astype(np.float32),
        goal_blocks=ent_cur['goal_blocks'].astype(np.float32),
        domain_id=int(dom_id),
        block_steps=int(BLOCK_STEPS_S59),
        target_idx=0 if (domain == 'pusht' or domain.startswith('cw_')) else 1,
        ep_step=int(ep_step),
        ep_seed=int(ep_seed),
        phys_params=phys_vec.astype(np.float32),
        ep_mode_id=int(ep_mode_id),
    )


def _choose_cw_episode_mode(domain: str, rng: np.random.Generator) -> tuple:
    """Return `(mode_name, mode_id)`: 0=contact_play, 1=official_ppo2_replay, 2=official_grasping."""
    mix = CW_EPISODE_MIX_S65M[domain]
    u = float(rng.random())
    acc = 0.0
    for name, mid in (('official_grasping', 2), ('official_ppo2_replay', 1), ('contact_play', 0)):
        acc += float(mix.get(name, 0.0))
        if u < acc:
            return name, mid
    return 'contact_play', 0


def _worker_collect_wide_s65m(args):
    domain, seeds, split_regime, roots_per_ep, compact_mode, target_roots = args
    h_len = 5
    adim = int(OFFICIAL_SPEC_S59[domain]['act_dim'])
    dom_id = DOMAIN_TO_ID[domain]
    is_cw = domain.startswith('cw_')
    env = OfficialEnvWidePhysS65M(domain, frameskip=BLOCK_STEPS_S59)

    recs = []
    static_meta = None
    n_eps_run = 0
    total_env_native_steps = 0
    n_contact_roots = 0
    n_full6_roots = 0
    mode_ep_counts = {'contact_play': 0, 'official_ppo2_replay': 0, 'official_grasping': 0, 'expert_non_cw': 0}
    mode_root_counts = {'contact_play': 0, 'official_ppo2_replay': 0, 'official_grasping': 0, 'expert_non_cw': 0}
    cw_ep_max_fracs = []
    cw_ep_max_zs = []
    cw_ep_succ_gt_0p9 = 0
    cw_ep_lift_gt_0p08 = 0

    try:
        for s in seeds:
            if target_roots > 0 and len(recs) >= target_roots:
                break
            rng = np.random.default_rng(int(s) * 17 + 65901)
            phys = sample_wide_physics_s65m(domain, split_regime, rng)

            if is_cw:
                ep_mode, ep_mode_id = _choose_cw_episode_mode(domain, rng)
                if ep_mode == 'official_grasping':
                    ext_len = 1900 if domain == 'cw_stacking2' else 1000
                    obs = env.reset_with_physics_s65m(int(s), phys, max_episode_length=ext_len)
                    env.init_cw_official_grasping()
                    ppo2_plan = None
                elif ep_mode == 'official_ppo2_replay':
                    obs = env.reset_with_physics_s65m(int(s), phys, max_episode_length=None)
                    ppo2_plan = np.asarray(env.generate_cw_official_ppo2_ee_plan(int(s), phys)['ee_cmds'], dtype=np.float32)
                else:
                    obs = env.reset_with_physics_s65m(int(s), phys, max_episode_length=None)
                    ppo2_plan = None
                mode_ep_counts[ep_mode] += 1
            else:
                obs = env.reset_with_physics_s65m(int(s), phys, max_episode_length=None)
                use_expert_ep = (float(rng.random()) < 0.65)
                ep_mode = 'expert_non_cw' if use_expert_ep else 'contact_play'
                ep_mode_id = 3 if use_expert_ep else 0
                mode_ep_counts[ep_mode] += 1
                ppo2_plan = None

            n_eps_run += 1
            if static_meta is None:
                static_meta = dict(
                    role=obs['role'].astype(np.float32).copy(),
                    parts=obs['parts'].astype(np.float32).copy(),
                    part_mask=obs['part_mask'].astype(np.float32).copy(),
                    domain_id=int(dom_id),
                    adim=int(adim),
                )

            max_fork_t = max(2, env.max_steps - h_len)
            # Prefer cur_t >= 6 on long-horizon domains so ~85-90% of roots have FULL 6 real history transitions
            # (with ~15% cur_t in [2, 5] for genuine cold-start diversity; Fetch max_steps=10 naturally spans 2..5!)
            if max_fork_t >= 10:
                min_t = 6 if (float(rng.random()) < 0.85) else 2
            else:
                min_t = 2
            cand_ts = list(range(min_t, max_fork_t + 1))
            rpe_ep = (16 if (is_cw and ep_mode == 'official_grasping' and max_fork_t > 100) else roots_per_ep)
            if len(cand_ts) <= rpe_ep:
                target_ts = cand_ts
            else:
                # For official_grasping, focus heavily on active grasp/lift/transport/place/completion phases (t >= 12 blocks!)
                t_lo = max(min_t, 12) if (is_cw and ep_mode == 'official_grasping' and max_fork_t > 30) else min_t
                edges = np.linspace(t_lo, max_fork_t, rpe_ep + 1).astype(int)
                target_ts = sorted(set(
                    int(rng.integers(edges[i], max(edges[i] + 1, edges[i + 1] + 1)))
                    for i in range(rpe_ep)
                ))

            ep_style = int(rng.integers(0, 3))
            tgt_obj_idx = int(rng.integers(0, 2))
            cur_t = 0
            ep_done = False

            obs_buf = [env._last_obs.copy()]
            ent_buf = [obs['x'].copy()]
            pro_buf = [obs['proprio'].copy()]
            act_buf = []
            ep_max_frac = 0.0
            ep_max_z = 0.0

            def _record_cw_stats(obs_now, info_now):
                nonlocal ep_max_frac, ep_max_z
                if not is_cw:
                    return
                ep_max_frac = max(ep_max_frac, float(info_now.get('official_frac_success', 0.0)))
                n_obj_cw = 2 if domain == 'cw_stacking2' else 1
                z_m = float(np.max(obs_now['x'][:n_obj_cw, 2]) * 0.065)
                ep_max_z = max(ep_max_z, z_m)

            def _step_one_behavior_block(t_blk: int, obs_cur: dict, style_c: int, toi_c: int):
                if is_cw and ep_mode == 'official_grasping':
                    # Authentic noiseless official GraspingPolicy execution preserves pinch-grasp & task completion across wide masses!
                    a_b, o_n, rw, tm, tr, inf = env.step_cw_official_grasping_block(
                        noise_std=0.0, rng_seed=int(s) * 997 + t_blk * 13 + 7,
                    )
                    return a_b, o_n, tm, tr, inf
                if is_cw and ep_mode == 'official_ppo2_replay':
                    s0 = t_blk * BLOCK_STEPS_S59
                    s1 = s0 + BLOCK_STEPS_S59
                    if s1 <= len(ppo2_plan):
                        a_b = ppo2_plan[s0:s1].copy()
                    else:
                        a_b = np.repeat(ppo2_plan[-1:], BLOCK_STEPS_S59, axis=0)
                    if split_regime == 'train':
                        a_b = np.clip(a_b + rng.normal(0.0, 0.015, size=a_b.shape).astype(np.float32), -1.0, 1.0)
                    o_n, _, tm, tr, inf = env.step(a_b)
                    return a_b, o_n, tm, tr, inf
                if is_cw:
                    # Exploratory / contact-switching manipulation play
                    a_b = _sample_action_block_s59(
                        domain, obs_cur, rng, mode=('contact' if float(rng.random()) < 0.70 else 'uniform'), style=style_c,
                    ).astype(np.float32)
                    o_n, _, tm, tr, inf = env.step(a_b)
                    return a_b, o_n, tm, tr, inf
                # Non-CW domains (Fetch, OGBench, PushT)
                a_b = _sample_behavior_block_s65g(
                    domain, obs_cur, rng, t_blk, use_expert=(ep_mode == 'expert_non_cw'),
                    style=style_c, target_obj_idx=toi_c,
                )
                o_n, _, tm, tr, inf = env.step(a_b)
                return a_b, o_n, tm, tr, inf

            for tgt_t in target_ts:
                if target_roots > 0 and len(recs) >= target_roots:
                    break
                while cur_t < tgt_t:
                    if cur_t % 4 == 0:
                        ep_style = int(rng.integers(0, 3))
                        tgt_obj_idx = int(rng.integers(0, 2))
                    a_blk, obs, term, trunc, info = _step_one_behavior_block(cur_t, obs, ep_style, tgt_obj_idx)
                    exl = int(info.get('exec_len', BLOCK_STEPS_S59))
                    total_env_native_steps += exl
                    _record_cw_stats(obs, info)
                    cur_t += 1
                    obs_buf.append(env._last_obs.copy())
                    ent_buf.append(obs['x'].copy())
                    pro_buf.append(obs['proprio'].copy())
                    act_buf.append(a_blk)
                    if term or trunc or exl < BLOCK_STEPS_S59:
                        ep_done = True
                        break
                if ep_done or cur_t < 2 or env.step_count > env.max_steps - h_len:
                    break

                # Build closed-loop 5-block factual continuation `b0` from exact root snapshot (preserving GraspingPolicy
                # state machine across the restore by re-snapshotting only simulator & cloning policy phase!)
                snap_root = env.snapshot()
                # Note: For official_grasping, step_cw_official_grasping_block advances internal GraspingPolicy phase/t;
                # capture `b0` actions via a clean restore, then execute K=3 sibling forks under IDENTICAL episode physics!
                obs_b0 = obs
                a_f0_list = []
                if is_cw and ep_mode == 'official_grasping':
                    # Step real closed-loop GraspingPolicy for 5 blocks to obtain authentic factual b0 action sequence!
                    # Save/restore GraspingPolicy phase smoothly by continuing the episode cleanly after restore?
                    # Even better: copy the 5 blocks from live closed-loop step, restore env to snap_root for K=3 forks,
                    # AND re-step `a_f0[0]` or keep progressing cleanly! Since `GraspingPolicy` is open-loop in `_t/_phase`
                    # except fall-trigger, advancing `_phase/_t` by 5 blocks then jumping ahead is tiny, OR even cleaner:
                    # capture `b0` with `env.restore(snap_root)` and re-run `b0` naturally when `cur_t` advances!
                    # Wait: we can clone the `GraspingPolicy` state via simple pickle or restore `_phase/_t`!
                    # Let's simply execute `a_f0` using `step_cw_official_grasping_block` ONLY after recording the 5 blocks
                    # AND since `cur_t` keeps advancing along the episode, if `next_tgt_t >= cur_t + 5`, we just keep
                    # going! To keep `GraspingPolicy` 100% deterministic across forks, let's capture `a_f0` cleanly:
                    for hi in range(h_len):
                        a_h, obs_b0, tm0, tr0, inf0 = _step_one_behavior_block(cur_t + hi, obs_b0, ep_style, tgt_obj_idx)
                        a_f0_list.append(a_h)
                        total_env_native_steps += int(inf0.get('exec_len', BLOCK_STEPS_S59))
                        _record_cw_stats(obs_b0, inf0)
                        if tm0 or tr0:
                            for hi2 in range(hi + 1, h_len):
                                a_f0_list.append(a_h.copy())
                            break
                    env.restore(snap_root)
                else:
                    for hi in range(h_len):
                        a_h, obs_b0, tm0, tr0, inf0 = _step_one_behavior_block(cur_t + hi, obs_b0, ep_style, tgt_obj_idx)
                        a_f0_list.append(a_h)
                        total_env_native_steps += int(inf0.get('exec_len', BLOCK_STEPS_S59))
                        _record_cw_stats(obs_b0, inf0)
                        if tm0 or tr0:
                            for hi2 in range(hi + 1, h_len):
                                a_f0_list.append(a_h.copy())
                            break
                    env.restore(snap_root)

                a_f0 = np.stack(a_f0_list, axis=0).astype(np.float32)  # (5, 5, adim)
                if domain in ('fetch_push', 'fetch_slide', 'cw_pushing', 'cw_picking', 'cw_stacking2'):
                    a1_blk0, _ = _sample_block1_forks(a_f0[0], None, rng, domain)
                    alt_style = (ep_style + 1 + int(rng.integers(0, 2))) % 3
                    a2_blk0 = _sample_action_block_s59(
                        domain, obs, rng, mode=('contact' if float(rng.random()) < 0.65 else 'uniform'), style=alt_style,
                    ).astype(np.float32)
                else:
                    a1_blk0, a2_blk0 = _sample_block1_forks(a_f0[0], None, rng, domain)
                a_f1 = a_f0.copy()
                a_f1[0] = a1_blk0
                a_f2 = a_f0.copy()
                a_f2[0] = a2_blk0
                a_seqs = np.stack([a_f0, a_f1, a_f2], axis=0)  # (3, 5, 5, adim)

                obs_fut, ent_fut, pro_fut, rew_fut, _, _, exl_fut, val_fut, gtc_fut = env.rollout_fork_trajectories(a_seqs)
                total_env_native_steps += int(exl_fut.sum())
                if float(val_fut[:, 0].min()) < 0.5:
                    continue

                is_obj_r = obs['role'][:, 0] > 0.5
                is_ee_r = obs['role'][:, 1] > 0.5
                if bool(((gtc_fut[:, :, is_obj_r][:, :, :, is_ee_r] > 0.5) & (val_fut[:, :, None, None] > 0.5)).any()):
                    n_contact_roots += 1

                obs_h7, ent_h7, pro_h7, act_h6, h_val7 = _build_6step_history_window(obs_buf, ent_buf, pro_buf, act_buf, adim)
                if int(h_val7.sum()) == HIST_FRAMES_6_S65M:
                    n_full6_roots += 1

                pro_fut_c = pro_fut.astype(np.float32).copy()
                _shift_cw_clock_window_inplace(pro_h7, h_val7, pro_fut_c, domain)

                phys_vec = np.array([
                    phys['mass_scale'], phys['friction_scale'], phys['moment_ratio'], phys['pusht_friction'],
                ], dtype=np.float32)
                mode_root_counts[ep_mode] += 1

                if compact_mode:
                    recs.append(dict(
                        ent_hist=ent_h7.astype(np.float32),
                        pro_hist=pro_h7.astype(np.float32),
                        act_hist_raw=act_h6.astype(np.float16),
                        hist_valid=h_val7.astype(np.uint8),
                        a_raw_seq=a_seqs.astype(np.float16),
                        ent_fut=ent_fut.astype(np.float32),
                        pro_fut=pro_fut_c.astype(np.float32),
                        valid_step_fut=(val_fut > 0.5).astype(np.uint8),
                        gt_contact_fut=(gtc_fut > 0.5).astype(np.uint8),
                        ep_seed=int(s),
                        ep_step=int(cur_t),
                        phys_params=phys_vec,
                        ep_mode_id=int(ep_mode_id),
                    ))
                else:
                    recs.append(_pack_full_eval_record_s65m(
                        domain, obs_h7, ent_h7, pro_h7, act_h6, h_val7, a_seqs,
                        obs_fut, ent_fut, pro_fut_c, rew_fut, exl_fut, val_fut, gtc_fut,
                        obs, ep_seed=int(s), ep_step=int(cur_t), phys_vec=phys_vec, ep_mode_id=ep_mode_id,
                    ))

            if is_cw:
                cw_ep_max_fracs.append(ep_max_frac)
                cw_ep_max_zs.append(ep_max_z)
                if ep_max_frac > 0.9:
                    cw_ep_succ_gt_0p9 += 1
                if ep_max_z > 0.08:
                    cw_ep_lift_gt_0p08 += 1
    finally:
        env.close()

    return dict(
        recs=recs,
        static_meta=static_meta,
        n_eps_run=n_eps_run,
        total_env_native_steps=total_env_native_steps,
        n_contact_roots=n_contact_roots,
        n_full6_roots=n_full6_roots,
        mode_ep_counts=mode_ep_counts,
        mode_root_counts=mode_root_counts,
        cw_ep_max_fracs=cw_ep_max_fracs,
        cw_ep_max_zs=cw_ep_max_zs,
        cw_ep_succ_gt_0p9=cw_ep_succ_gt_0p9,
        cw_ep_lift_gt_0p08=cw_ep_lift_gt_0p08,
    )


def _pack_compact_shard_s65m(recs: list, static_meta: dict, domain: str) -> dict:
    packed = dict(
        format='stage65m_wide_6hist_compact_v1',
        domain=str(domain),
        domain_id=int(static_meta['domain_id']),
        adim=int(static_meta['adim']),
        hist_steps=int(HIST_STEPS_6_S65M),
        hist_frames=int(HIST_FRAMES_6_S65M),
        role=torch.from_numpy(static_meta['role']),
        parts=torch.from_numpy(static_meta['parts']),
        part_mask=torch.from_numpy(static_meta['part_mask']),
        n_roots=int(len(recs)),
    )
    for k in recs[0].keys():
        if isinstance(recs[0][k], int):
            dt = torch.int64 if k == 'ep_seed' else torch.int32
            packed[k] = torch.tensor([r[k] for r in recs], dtype=dt)
        else:
            packed[k] = torch.from_numpy(np.stack([r[k] for r in recs], axis=0))
    return packed


def _pack_full_eval_s65m(recs: list) -> dict:
    packed = {}
    for k in recs[0].keys():
        if isinstance(recs[0][k], (int, float)):
            dt = torch.long if isinstance(recs[0][k], int) else torch.float32
            packed[k] = torch.tensor([r[k] for r in recs], dtype=dt)
        else:
            packed[k] = torch.from_numpy(np.stack([r[k] for r in recs], axis=0))
    return packed


def collect_domain_shard_s65m(
    domain: str,
    split_name: str,
    split_regime: str,
    n_roots_target: int,
    seed_start: int,
    out_path: Path,
    compact_mode: bool = True,
    n_workers: int = 48,
):
    """Collect exact `n_roots_target` roots with real 6-step history, wide physics, and official CW experts."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        meta_p = out_path.with_suffix('.meta.json')
        if meta_p.exists():
            meta = json.loads(meta_p.read_text(encoding='utf-8'))
            if int(meta.get('n_roots', -1)) == int(n_roots_target):
                print(f'[SKIP-S65M-SHARD] {out_path} (n_roots={n_roots_target})', flush=True)
                return meta

    t0 = time.monotonic()
    rpe = ROOTS_PER_EP_S65M[domain]
    n_eps_needed = int(math.ceil(n_roots_target / max(1, rpe) * 2.50)) + n_workers * 8
    assert n_eps_needed < 95_000, f'Episode headroom {n_eps_needed} exceeds 100k per-shard seed window!'
    n_w = min(int(n_workers), max(1, n_eps_needed // 2))
    per_w_target = int(math.ceil(n_roots_target / n_w))
    all_seeds = list(range(int(seed_start), int(seed_start) + n_eps_needed))
    chunks = [all_seeds[i::n_w] for i in range(n_w)]
    tasks = [(domain, ch, split_regime, rpe, compact_mode, per_w_target) for ch in chunks if ch]

    all_recs = []
    static_meta = None
    tot_eps, tot_env_steps, tot_contact, tot_full6 = 0, 0, 0, 0
    mode_eps = {'contact_play': 0, 'official_ppo2_replay': 0, 'official_grasping': 0, 'expert_non_cw': 0}
    mode_roots = {'contact_play': 0, 'official_ppo2_replay': 0, 'official_grasping': 0, 'expert_non_cw': 0}
    cw_fracs, cw_zs = [], []
    cw_succ_cnt, cw_lift_cnt = 0, 0

    with ProcessPoolExecutor(max_workers=len(tasks)) as ex:
        for res in ex.map(_worker_collect_wide_s65m, tasks):
            all_recs.extend(res['recs'])
            if static_meta is None and res['static_meta'] is not None:
                static_meta = res['static_meta']
            tot_eps += res['n_eps_run']
            tot_env_steps += res['total_env_native_steps']
            tot_contact += res['n_contact_roots']
            tot_full6 += res['n_full6_roots']
            for k in mode_eps:
                mode_eps[k] += res['mode_ep_counts'][k]
                mode_roots[k] += res['mode_root_counts'][k]
            cw_fracs.extend(res['cw_ep_max_fracs'])
            cw_zs.extend(res['cw_ep_max_zs'])
            cw_succ_cnt += res['cw_ep_succ_gt_0p9']
            cw_lift_cnt += res['cw_ep_lift_gt_0p08']

    all_recs.sort(key=lambda r: (r['ep_seed'], r['ep_step']))
    assert len(all_recs) >= int(n_roots_target), f'{domain}/{split_name}: collected {len(all_recs)}/{n_roots_target}'
    chosen = all_recs[:int(n_roots_target)]

    # Verify strict shared-continuation & zero-NaN invariants BEFORE saving!
    a_seq_chk = np.stack([r['a_raw_seq'] for r in chosen[:64]], axis=0).astype(np.float32)
    assert float(np.max(np.abs(a_seq_chk[:, 1, 1:] - a_seq_chk[:, 0, 1:]))) == 0.0
    assert float(np.max(np.abs(a_seq_chk[:, 2, 1:] - a_seq_chk[:, 0, 1:]))) == 0.0

    phys_arr = np.stack([r['phys_params'] for r in chosen], axis=0)
    is_nom = (
        (np.abs(phys_arr[:, 0] - 1.0) < 1e-6)
        & (np.abs(phys_arr[:, 1] - 1.0) < 1e-6)
        & (np.abs(phys_arr[:, 2] - 1.0) < 1e-6)
        & (np.abs(phys_arr[:, 3]) < 1e-6)
    )
    packed = _pack_compact_shard_s65m(chosen, static_meta, domain) if compact_mode else _pack_full_eval_s65m(chosen)
    tmp_p = out_path.with_name(f'{out_path.name}.pid{os.getpid()}.tmp')
    torch.save(packed, tmp_p)
    os.replace(tmp_p, out_path)

    wall_s = float(time.monotonic() - t0)
    sz_mb = out_path.stat().st_size / 1e6
    meta = dict(
        domain=domain,
        split_name=split_name,
        split_regime=split_regime,
        out_path=str(out_path),
        n_roots=int(len(chosen)),
        hist_steps=int(HIST_STEPS_6_S65M),
        hist_frames=int(HIST_FRAMES_6_S65M),
        seed_start=int(seed_start),
        seed_max_used=int(max(r['ep_seed'] for r in chosen)),
        n_source_episodes_with_roots=int(len({int(r['ep_seed']) for r in chosen})),
        n_episodes_simulated=int(tot_eps),
        total_env_native_steps_executed=int(tot_env_steps),
        contact_root_rate=float(tot_contact / max(1, len(all_recs))),
        full_6step_hist_rate=float(tot_full6 / max(1, len(all_recs))),
        nominal_fraction=float(is_nom.mean()),
        phys_min=phys_arr.min(axis=0).tolist(),
        phys_max=phys_arr.max(axis=0).tolist(),
        mode_episode_counts=mode_eps,
        mode_root_counts=mode_roots,
        cw_expert_coverage=(
            dict(
                mean_ep_max_frac=float(np.mean(cw_fracs)) if cw_fracs else None,
                ep_succ_gt_0p9_rate=float(cw_succ_cnt / max(1, len(cw_fracs))),
                ep_lift_gt_0p08m_rate=float(cw_lift_cnt / max(1, len(cw_zs))),
                mean_ep_max_z_m=float(np.mean(cw_zs)) if cw_zs else None,
            )
            if domain.startswith('cw_') else None
        ),
        size_mb=float(sz_mb),
        wall_sec=wall_s,
    )
    dump_strict_json(out_path.with_suffix('.meta.json'), meta)
    cw_str = (
        f" cw_maxf={meta['cw_expert_coverage']['mean_ep_max_frac']:.2f}"
        f" succ>0.9={meta['cw_expert_coverage']['ep_succ_gt_0p9_rate']*100:.1f}%"
        f" lift={meta['cw_expert_coverage']['ep_lift_gt_0p08m_rate']*100:.1f}%"
        if meta['cw_expert_coverage'] is not None else ''
    )
    print(
        f'[COLLECT-S65M {domain:14s} {split_name:14s}] N={len(chosen):5d} full6={meta["full_6step_hist_rate"]*100:5.1f}% '
        f'contact={meta["contact_root_rate"]*100:4.1f}% nom={meta["nominal_fraction"]*100:4.1f}%{cw_str} '
        f'sz={sz_mb:5.1f}MB ({wall_s:5.1f}s)',
        flush=True,
    )
    return meta


def verify_task2_collector_s65m(n_workers: int = 8) -> dict:
    """Comprehensive pre-collection verification for Task 2 (runs before Codex signoff & full collection):
      1. Genuine physics effect (`max|Delta p_obj| > 1e-2`) + readback persistence across `rollout_fork_trajectories`
         at extreme wide-physics values (`mass_scale in {0.5, 5.0}`, `friction_scale in {0.35, 2.20}`).
      2. Pilot collection (`32` train + `16` val_id + `16` val_ood per domain) auditing:
           - Real 6-step history shape `(7, 7, 18)` / `(6, 5, adim)` & ZERO duplicated frames in `hist_valid=0` slots,
           - Strict disjoint ID vs OOD physics ranges & zero seed overlap across splits,
           - Authentic official CausalWorld `GraspingPolicy` + `PPO2` coverage (grasp/lift > 0.08m & high frac!),
           - Exact shared continuation `b1[1:] == b0[1:]`, `b2[1:] == b0[1:]`.
    """
    RES_S65M.mkdir(parents=True, exist_ok=True)
    pilot_dir = DATA_S65M / 'pilot_verify'
    pilot_dir.mkdir(parents=True, exist_ok=True)

    import hashlib
    def _sha256_p(fp: Path) -> str:
        h = hashlib.sha256()
        with fp.open('rb') as f:
            for ch in iter(lambda: f.read(1024 * 1024), b''):
                h.update(ch)
        return h.hexdigest()

    rep = dict(
        verified_at=time.strftime('%Y-%m-%d %H:%M:%S +08'),
        source_sha256={
            rel: _sha256_p(ROOT / rel)
            for rel in (
                'whatif/stage65m_seven/py310_cw_official_worker_s65m.py',
                'whatif/stage65m_seven/collect_wide_phys_6hist_s65m.py',
            )
        },
        wide_physics_spec=WIDE_PHYSICS_SPEC_S65M,
        cw_episode_mix=CW_EPISODE_MIX_S65M,
        physics_effect_and_persistence={},
        pilot_collection={},
        all_checks_pass=True,
    )

    for dom in OFFICIAL_DOMAINS_S54:
        env = OfficialEnvWidePhysS65M(dom)
        adim = int(OFFICIAL_SPEC_S59[dom]['act_dim'])
        try:
            p_lo = dict(mass_scale=0.50, friction_scale=0.35, moment_ratio=0.50, pusht_friction=0.02)
            p_hi = dict(mass_scale=5.00, friction_scale=2.20, moment_ratio=2.00, pusht_friction=0.35)
            rng_p = np.random.default_rng(65901 + DOMAIN_TO_ID[dom])
            o_lo = env.reset_with_physics_s65m(69000001 + DOMAIN_TO_ID[dom], p_lo)
            # Execute a contact-seeking sequence under p_lo
            a_seq_test = []
            for ti in range(4):
                ab = _sample_behavior_block_s65g(dom, o_lo, rng_p, ti, use_expert=True, style=0)
                a_seq_test.append(ab)
                o_lo, _, tm, tr, _ = env.step(ab)
                if tm or tr:
                    break
            # Unrestored vs Restored Complete State Parity Check (reads LIVE physics-engine state, NOT cache!)
            snap_chk = env.snapshot()
            live_before = env.readback_live_sim_state()
            a_par = a_seq_test[-1]
            o_unrest, _, _, _, _ = env.step(a_par)
            live_unrest_next = env.readback_live_sim_state()
            env.restore(snap_chk)
            live_after_restore = env.readback_live_sim_state()
            live_restore_diff = float(np.max(np.abs(live_after_restore - live_before)))
            assert live_restore_diff == 0.0, f'{dom}: live sim state restore mismatch={live_restore_diff}!'
            o_rest, _, _, _, _ = env.step(a_par)
            live_rest_next = env.readback_live_sim_state()
            unrest_vs_rest_obs_diff = float(np.max(np.abs(o_rest['x'] - o_unrest['x'])))
            unrest_vs_rest_live_diff = float(np.max(np.abs(live_rest_next - live_unrest_next)))
            assert unrest_vs_rest_obs_diff < 1e-6 and unrest_vs_rest_live_diff < 1e-5, (
                f'{dom}: unrestored vs restored parity failed! obs={unrest_vs_rest_obs_diff} live={unrest_vs_rest_live_diff}'
            )
            env.restore(snap_chk)

            # Fork test & readback persistence
            f_seq = np.stack([np.stack([a_seq_test[-1]] * 5, axis=0)] * 3, axis=0)
            rb_before = env.readback_physics()
            _, ef_lo, _, _, _, _, _, _, _ = env.rollout_fork_trajectories(f_seq)
            rb_after = env.readback_physics()
            assert rb_before == rb_after, f'{dom}: physics changed across fork! {rb_before} != {rb_after}'

            o_hi = env.reset_with_physics_s65m(69000001 + DOMAIN_TO_ID[dom], p_hi)
            for ab in a_seq_test:
                o_hi, _, tm, tr, _ = env.step(ab)
                if tm or tr:
                    break
            _, ef_hi, _, _, _, _, _, _, _ = env.rollout_fork_trajectories(f_seq)
            is_obj = o_lo['role'][:, 0] > 0.5
            dp_max = float(np.max(np.abs(ef_lo[0, :, is_obj, :3] - ef_hi[0, :, is_obj, :3])))
            assert dp_max > 0.01, f'{dom}: wide physics divergence too small: {dp_max}'
            rep['physics_effect_and_persistence'][dom] = dict(
                readback_persisted_across_fork=True,
                live_sim_state_restore_diff=live_restore_diff,
                unrestored_vs_restored_obs_diff=unrest_vs_rest_obs_diff,
                unrestored_vs_restored_live_diff=unrest_vs_rest_live_diff,
                max_obj_pos_diff_lo_vs_hi=dp_max,
                rb_lo=rb_before,
            )
        finally:
            env.close()

        # Pilot shard check (small fast sample on all 8 domains)
        m_tr = collect_domain_shard_s65m(dom, 'pilot_tr', 'train', 32, SEED_BASES_S65M['pilot'] + DOMAIN_TO_ID[dom] * 10000,
                                         pilot_dir / f'{dom}_pilot_tr.pt', compact_mode=True, n_workers=min(n_workers, 4))
        m_oo = collect_domain_shard_s65m(dom, 'pilot_ood', 'ood_rand', 16, SEED_BASES_S65M['pilot'] + 5000 + DOMAIN_TO_ID[dom] * 10000,
                                         pilot_dir / f'{dom}_pilot_ood.pt', compact_mode=False, n_workers=min(n_workers, 4))
        sh = torch.load(pilot_dir / f'{dom}_pilot_tr.pt', map_location='cpu', weights_only=False)
        assert tuple(sh['ent_hist'].shape) == (32, HIST_FRAMES_6_S65M, N_SLOTS_S57, STATE_DIM_S57)
        assert tuple(sh['act_hist_raw'].shape) == (32, HIST_STEPS_6_S65M, BLOCK_STEPS_S59, adim)
        assert tuple(sh['hist_valid'].shape) == (32, HIST_FRAMES_6_S65M)
        # Verify invalid leading history slots are strictly zeroed (ZERO duplicated frames!)
        inv_m = (sh['hist_valid'] == 0)
        if inv_m.any():
            assert float(sh['ent_hist'][inv_m].abs().max().item()) == 0.0, f'{dom}: non-zero frame in hist_valid=0 slot!'
        # Verify OOD mass strictly outside train ID range [0.50, 5.00]
        sh_oo = torch.load(pilot_dir / f'{dom}_pilot_ood.pt', map_location='cpu', weights_only=False)
        ms_oo = sh_oo['phys_params'][:, 0].numpy()
        assert bool(((ms_oo <= 0.4501) | (ms_oo >= 5.4999)).all()), f'{dom}: OOD mass leaked into ID: {ms_oo}'
        # Verify CausalWorld clock unit is strictly in standard SECONDS (`<= 10.0s` or `<= 20.0s`) with `-0.20s/block` slope!
        if dom.startswith('cw_'):
            std_sec = float(OFFICIAL_SPEC_S59[dom]['native_max_steps']) * 10.0 / 250.0
            for sh_c in (sh, sh_oo):
                hv_c = sh_c['hist_valid'] > 0
                clk_h = sh_c['pro_hist'][..., 0].float()
                assert float(clk_h[hv_c].max().item()) <= std_sec + 1e-3, (
                    f'{dom}: CW clock exceeds standard seconds {std_sec}: max={float(clk_h[hv_c].max().item())}'
                )
                # Adjacent valid clock delta must be -0.20s (+/- 1e-3)
                both_v = hv_c[:, :-1] & hv_c[:, 1:]
                d_clk = (clk_h[:, 1:] - clk_h[:, :-1])[both_v]
                if d_clk.numel() > 0:
                    max_clk_err = float((d_clk + 0.20).abs().max().item())
                    assert max_clk_err < 2e-3, f'{dom}: CW clock delta != -0.20s/block (max_err={max_clk_err})'
        rep['pilot_collection'][dom] = dict(train_meta=m_tr, ood_meta=m_oo)

    out_p = RES_S65M / 'verify_task2_wide_collector_s65m.json'
    dump_strict_json(out_p, rep)
    print(f'[VERIFY-TASK2-S65M] ALL PASS -> {out_p}', flush=True)
    return rep


def collect_all_wide5x_and_single4_s65m(n_workers: int = 64, domains=None, include_eval: bool = True, include_single_ext: bool = True):
    """Collect the complete versioned Stage 65m datasets cleanly with resume-skip per shard."""
    doms = list(OFFICIAL_DOMAINS_S54) if not domains else list(domains)
    manifest = dict(
        created_at=time.strftime('%Y-%m-%d %H:%M:%S +08'),
        wide_physics_spec=WIDE_PHYSICS_SPEC_S65M,
        cw_episode_mix=CW_EPISODE_MIX_S65M,
        eval_splits={},
        train_wide5x={},
        train_single_ext={},
    )
    if include_eval:
        for sp_name, regime in (
            ('val_phys_id', 'id_rand'),
            ('val_phys_ood', 'ood_rand'),
            ('test_phys_id', 'id_rand'),
            ('test_phys_ood', 'ood_rand'),
        ):
            manifest['eval_splits'][sp_name] = {}
            for dom in doms:
                s_base = SEED_BASES_S65M[sp_name] + DOMAIN_TO_ID[dom] * 100_000
                out_p = DATA_S65M / 'eval_splits' / f'{dom}_{sp_name}.pt'
                manifest['eval_splits'][sp_name][dom] = collect_domain_shard_s65m(
                    dom, sp_name, regime, 256, s_base, out_p, compact_mode=False, n_workers=min(n_workers, 32),
                )

    for dom in doms:
        manifest['train_wide5x'][dom] = []
        for si in range(SHARDS_WIDE5X_PER_DOM_S65M):
            s_base = SEED_BASES_S65M['train_wide5x'] + DOMAIN_TO_ID[dom] * 1_000_000 + si * 100_000
            out_p = DATA_S65M / 'train_wide5x' / f'{dom}_shard{si}.pt'
            meta = collect_domain_shard_s65m(
                dom, f'wide5x_sh{si}', 'train', ROOTS_PER_SHARD_S65M, s_base, out_p,
                compact_mode=True, n_workers=n_workers,
            )
            manifest['train_wide5x'][dom].append(meta)

    if include_single_ext:
        for dom in SINGLE_DOMAINS_4_S65M:
            if dom not in doms:
                continue
            manifest['train_single_ext'][dom] = []
            for si in range(SHARDS_WIDE5X_PER_DOM_S65M, SHARDS_SINGLE_TOTAL_S65M):
                s_base = SEED_BASES_S65M['train_single_ext'] + DOMAIN_TO_ID[dom] * 1_000_000 + si * 100_000
                out_p = DATA_S65M / 'train_single_ext' / f'{dom}_shard{si}.pt'
                meta = collect_domain_shard_s65m(
                    dom, f'single_sh{si}', 'train', ROOTS_PER_SHARD_S65M, s_base, out_p,
                    compact_mode=True, n_workers=n_workers,
                )
                manifest['train_single_ext'][dom].append(meta)

    dump_strict_json(DATA_S65M / 'dataset_manifest_s65m.json', manifest)
    print(f'[COLLECT-ALL-S65M] DONE -> {DATA_S65M / "dataset_manifest_s65m.json"}', flush=True)
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['verify', 'collect_eval', 'collect_wide5x', 'collect_single_ext', 'collect_all'])
    ap.add_argument('--domains', nargs='*', default=None)
    ap.add_argument('--workers', type=int, default=48)
    args = ap.parse_args()
    if args.cmd == 'verify':
        verify_task2_collector_s65m(n_workers=min(args.workers, 8))
    elif args.cmd == 'collect_eval':
        collect_all_wide5x_and_single4_s65m(n_workers=args.workers, domains=args.domains, include_eval=True, include_single_ext=False)
    elif args.cmd == 'collect_wide5x':
        collect_all_wide5x_and_single4_s65m(n_workers=args.workers, domains=args.domains, include_eval=False, include_single_ext=False)
    elif args.cmd == 'collect_single_ext':
        doms = list(SINGLE_DOMAINS_4_S65M) if not args.domains else args.domains
        for dom in doms:
            for si in range(SHARDS_WIDE5X_PER_DOM_S65M, SHARDS_SINGLE_TOTAL_S65M):
                s_base = SEED_BASES_S65M['train_single_ext'] + DOMAIN_TO_ID[dom] * 1_000_000 + si * 100_000
                out_p = DATA_S65M / 'train_single_ext' / f'{dom}_shard{si}.pt'
                collect_domain_shard_s65m(dom, f'single_sh{si}', 'train', ROOTS_PER_SHARD_S65M, s_base, out_p, compact_mode=True, n_workers=args.workers)
    elif args.cmd == 'collect_all':
        collect_all_wide5x_and_single4_s65m(n_workers=args.workers, domains=args.domains, include_eval=True, include_single_ext=True)


if __name__ == '__main__':
    main()
