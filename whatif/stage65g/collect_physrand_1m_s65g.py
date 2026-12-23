"""Stage 65g Part 2: 5x-Total (327,680-Root) Passive-Object Physics-Randomized Collector & Invariant Verifier.
(Module filename retained for Python import compatibility; target strictly corrected from 1M to 5x total!)

Explicit Budget Accounting (Verified Against Old Stage 65 Train Data — User 5x Correction):
  - Old Stage 65 train (`data/stage65/*_train.pt`) contains:
      * 65,536 training roots (8,192/domain x 8 domains), 11,200 source episodes
      * 1,571,900 unique factual native transitions (hist+fut, deduped by (ep_seed, native_step))
      * 3,273,255 unique counterfactual fork native transitions (k=1,2)
      * 4,845,155 (~4.85M) total unique native simulator transitions
      * 4,910,790 (~4.91M) total fork-expanded rollout native steps
  - User-corrected Stage 65g target = EXACTLY 5x of old dataset TOTAL (NOT +5x added on top of 1x, NOT 1M roots):
      * 327,680 independent training roots total (40,960 roots/domain x 8 domains = 5.00x old roots;
        5 shards x 8,192 roots/shard per domain in `data/stage65g/train_5x/`).
      * Estimated ~24.23M unique native simulator transitions (proportional 5x reference; exact counts
        are measured directly from collected shards in `dataset_5x_manifest_s65g.json`, NEVER fabricated!).
      * Exact matched 65,536-root (1x) physics-randomized control (`old_phys_65k` = `shard0`, 8,192/domain).
      * Strictly disjoint `val_phys_id`, `val_phys_ood`, `test_phys_id`, `test_phys_ood` (256/dom each).

Passive-Object Physics Randomization & Strict ID / OOD / Experiment-B Isolation:
  - Applied once per source episode at step 0 BEFORE history frames, preserved identically across
    factual (k=0) and counterfactual sibling branches (k=1,2), NEVER fed into any model!
  - Consistent rigid-body parameters:
      * MuJoCo (`fetch_push`, `fetch_slide`, `ogbench_single`, `ogbench_double`):
          - Passive object `body_mass` AND proportional `body_inertia` scaled by `mass_scale`
          - Object + table/floor `geom_friction[:, 0]` scaled by `friction_scale`
          - `mj_setConst` run on scratch MjData before `reset(seed)` + `mj_forward` after
      * PyBullet (`cw_pushing`, `cw_picking`, `cw_stacking2`):
          - Passive block `mass`, explicit proportional `localInertiaDiagonal`, and block+floor `lateralFriction`
      * Pymunk (`pusht`):
          - Passive block `moment` ratio (`block.moment = orig * moment_ratio`) and `shape.friction`
          - Re-applied automatically inside `OfficialPy310PhysInstanceS65G.restore()` so sibling forks preserve it!
  - Strict parameter-range & episode-seed separation from Experiment B v2 (`SEED_BASE=9800000`,
    `mass in {0.7, 1.3}`, `friction in {0.5, 1.5}`):
      * Train (`12M+` seeds): 20% nominal `(1.0, 1.0)` + 80% interior `mass in [0.75, 1.25]`,
        `friction in [0.60, 1.40]` (PushT: `moment_ratio in [0.60, 1.60]`, `pusht_fric in [0.02, 0.25]`).
      * Val/Test ID (`21M/23M` seeds): 100% interior randomized (disjoint episodes).
      * Val/Test OOD (`22M/24M` seeds): 100% exterior shells strictly outside train support
        (`mass in [0.55, 0.72] U [1.28, 1.50]`, `friction in [0.35, 0.55] U [1.45, 1.80]`;
        PushT: `moment_ratio in [0.35, 0.55] U [1.65, 2.20]`, `pusht_fric in [0.28, 0.45]`).
      * Experiment B v2 (`results/stage65e/expB_datasets_v2_n128_s65e.pt`): 100% frozen, NEVER touched!
"""
import argparse
import json
import math
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import (
    DOMAIN_TO_ID,
    HIST_LEN,
    MAX_OBS_DIM,
    OFFICIAL_DOMAINS_S54,
    PUSHT_ROOT,
    _recv_ipc,
    _send_ipc,
)
from whatif.stage57.official_envs_s57 import (
    ACT_DIM_NODE_S57,
    N_SLOTS_S57,
    block_raw_to_pure_graph_node_action,
    pad_act_block_s57,
)
from whatif.stage59.collect_official_s59 import _sample_action_block_s59
from whatif.stage59.official_envs_s59 import BLOCK_STEPS_S59, OFFICIAL_SPEC_S59
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage63.collect_official_s63 import (
    OfficialEnvS63,
    _pack_record_s63,
    _sample_behavior_block_sim,
    _sample_block1_forks,
)

DATA_S65G = ROOT / 'data/stage65g'
RES_S65G = ROOT / 'results/stage65g'

# Resolve py310 simulator python cleanly (preferring /tmp/whatif-py310-venv/bin/python!)
def resolve_py310_s65g() -> str:
    for cand in (
        os.environ.get('WHATIF_PY310_PYTHON', '').strip(),
        '/tmp/whatif-py310-venv/bin/python',
        str(ROOT / '.venv/bin/python'),
    ):
        if cand and os.path.isfile(cand):
            return cand
    raise RuntimeError('Cannot locate py310 simulator python (expected /tmp/whatif-py310-venv/bin/python)')


# Strictly disjoint seed bases (zero overlap with Stage 63/65 [6.5M..8.3M] and Exp B v2 [9.8M..9.88M]!)
SEED_BASES_S65G = {
    'train': 12_000_000,
    'val_phys_id': 21_000_000,
    'val_phys_ood': 22_000_000,
    'test_phys_id': 23_000_000,
    'test_phys_ood': 24_000_000,
    'pilot': 25_000_000,
}

# Roots per episode for fast, diverse episode coverage (327,680 total roots = 5x old Stage 65!)
ROOTS_PER_EP_S65G = {
    'fetch_push': 4,
    'fetch_slide': 4,
    'ogbench_single': 8,
    'ogbench_double': 8,
    'pusht': 8,
    'cw_pushing': 8,
    'cw_picking': 8,
    'cw_stacking2': 8,
}

OLD_TRAIN_ROOTS_PER_DOM_S65 = 8_192
OLD_TRAIN_ROOTS_TOTAL_S65 = 65_536
SCALE_FACTOR_S65G = 5
TRAIN_5X_PER_DOM_S65G = OLD_TRAIN_ROOTS_PER_DOM_S65 * SCALE_FACTOR_S65G  # 40,960 roots/domain!
TRAIN_5X_TOTAL_S65G = TRAIN_5X_PER_DOM_S65G * 8                          # 327,680 total training roots!
SHARDS_PER_DOM_S65G = 5                                                  # 8,192 roots/shard x 5 = 40,960/domain
ROOTS_PER_SHARD_5X_S65G = TRAIN_5X_PER_DOM_S65G // SHARDS_PER_DOM_S65G   # 8,192
MATCHED_65K_PER_DOM_S65G = 8_192                                         # 8,192 x 8 = 65,536 matched 1x control (= shard0)!


def sample_episode_physics_s65g(domain: str, split_regime: str, rng: np.random.Generator) -> dict:
    """Sample episode-persistent passive-object physics parameters strictly respecting ID/OOD isolation.

    Returns dict(mass_scale, friction_scale, moment_ratio, pusht_friction, is_nominal).
    """
    assert split_regime in ('train', 'id_rand', 'ood_rand', 'nominal')
    if split_regime == 'nominal':
        return dict(mass_scale=1.0, friction_scale=1.0, moment_ratio=1.0, pusht_friction=0.0, is_nominal=True)

    if split_regime == 'train' and float(rng.random()) < 0.20:
        return dict(mass_scale=1.0, friction_scale=1.0, moment_ratio=1.0, pusht_friction=0.0, is_nominal=True)

    def _log_u(lo, hi):
        return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))

    if split_regime in ('train', 'id_rand'):
        if domain == 'pusht':
            mr = _log_u(0.60, 1.60)
            pf = float(rng.uniform(0.02, 0.25))
            return dict(mass_scale=1.0, friction_scale=1.0, moment_ratio=mr, pusht_friction=pf, is_nominal=False)
        ms = _log_u(0.75, 1.25)
        fs = _log_u(0.60, 1.40)
        return dict(mass_scale=ms, friction_scale=fs, moment_ratio=1.0, pusht_friction=0.0, is_nominal=False)

    # `ood_rand`: strictly outside training support!
    if domain == 'pusht':
        mr = _log_u(0.35, 0.55) if (float(rng.random()) < 0.5) else _log_u(1.65, 2.20)
        pf = float(rng.uniform(0.28, 0.45))
        return dict(mass_scale=1.0, friction_scale=1.0, moment_ratio=mr, pusht_friction=pf, is_nominal=False)
    ms = _log_u(0.55, 0.72) if (float(rng.random()) < 0.5) else _log_u(1.28, 1.50)
    fs = _log_u(0.35, 0.55) if (float(rng.random()) < 0.5) else _log_u(1.45, 1.80)
    return dict(mass_scale=ms, friction_scale=fs, moment_ratio=1.0, pusht_friction=0.0, is_nominal=False)


class OfficialEnvPhysS65G(OfficialEnvS63):
    """All-8-domain official simulator wrapper with consistent passive-object physics overrides & readback."""

    def __init__(self, domain: str, frameskip: int = BLOCK_STEPS_S59):
        super().__init__(domain, frameskip=frameskip)
        self._orig_mj = None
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
                [py310, '-u', '-m', 'whatif.stage65g.py310_phys_worker_s65g'],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                env=env_vars, cwd=str(ROOT),
            )

    def _capture_orig_mj(self):
        if self._proc is not None or self._env is None:
            return
        m = self._env.unwrapped.model
        if self.domain.startswith('fetch_'):
            obj_bids = [i for i in range(m.nbody) if 'object' in m.body(i).name.lower()]
            fric_gids = [
                i for i in range(m.ngeom)
                if ('object' in m.body(m.geom_bodyid[i]).name.lower() or 'table' in m.body(m.geom_bodyid[i]).name.lower())
            ]
        elif self.domain.startswith('ogbench_'):
            # Strictly select real passive cubes (`object_0`, `object_1`), NEVER visual `object_target_*`!
            obj_bids = [
                i for i in range(m.nbody)
                if m.body(i).name.lower().startswith('object_') and 'target' not in m.body(i).name.lower()
            ]
            fric_gids = [
                i for i in range(m.ngeom)
                if m.geom(i).name.lower() == 'floor' or (
                    m.body(m.geom_bodyid[i]).name.lower().startswith('object_')
                    and 'target' not in m.body(m.geom_bodyid[i]).name.lower()
                )
            ]
        else:
            raise ValueError(f'Unexpected MuJoCo domain={self.domain}')

        assert len(obj_bids) > 0 and len(fric_gids) > 0, (
            f'{self.domain}: empty obj_bids={obj_bids} or fric_gids={fric_gids}'
        )
        self._orig_mj = dict(
            obj_bids=obj_bids,
            fric_gids=fric_gids,
            body_mass=m.body_mass.copy(),
            body_inertia=m.body_inertia.copy(),
            geom_friction=m.geom_friction.copy(),
            eq_data=m.eq_data.copy(),
        )

    def reset_with_physics(self, seed: int, phys: dict):
        ms = float(phys['mass_scale'])
        fs = float(phys['friction_scale'])
        mr = float(phys['moment_ratio'])
        pf = float(phys['pusht_friction'])
        if self._proc is not None:
            obs = self.reset(seed=int(seed))
            _send_ipc(self._proc, ('set_physics_override', fs, ms, mr, pf))
            self.last_phys_readback = _recv_ipc(self._proc)
            return obs

        import mujoco
        assert mujoco.__version__ == '3.3.7', (
            f'Expected pinned MuJoCo 3.3.7 via /tmp/whatif-s65d-sim-overlay, got {mujoco.__version__}!'
        )
        if self._env is None:
            self.reset(seed=int(seed))
        if self._orig_mj is None:
            self._capture_orig_mj()
        u = self._env.unwrapped
        m = u.model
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
        # Critical fix: restore original mocap/weld equality constraint offsets (`eq_data`) overwritten by `mj_setConst`!
        m.eq_data[:] = self._orig_mj['eq_data']
        obs = self.reset(seed=int(seed))
        mujoco.mj_forward(m, u.data)
        self.last_phys_readback = self.readback_physics()
        return obs

    def snapshot(self):
        if self._proc is not None:
            _send_ipc(self._proc, ('snapshot',))
            return dict(
                py310_snap=_recv_ipc(self._proc),
                step_count=int(self.step_count),
                last_obs=self._last_obs.copy(),
                last_ent={k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in self._last_ent.items()},
                obs_hist=self._obs_hist.copy(), ent_hist=self._ent_hist.copy(), pro_hist=self._pro_hist.copy(),
                act_hist_raw=self._act_hist_raw.copy(), act_hist_node=self._act_hist_node.copy(),
                hist_valid=self._hist_valid.copy(),
            )
        return self._snapshot_mujoco()

    def restore(self, snap):
        if self._proc is not None:
            _send_ipc(self._proc, ('restore', snap['py310_snap']))
            _recv_ipc(self._proc)
            self.step_count = int(snap['step_count'])
            self._last_obs = snap['last_obs'].copy()
            self._last_ent = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in snap['last_ent'].items()}
            self._obs_hist = snap['obs_hist'].copy()
            self._ent_hist = snap['ent_hist'].copy()
            self._pro_hist = snap['pro_hist'].copy()
            self._act_hist_raw = snap['act_hist_raw'].copy()
            self._act_hist_node = snap['act_hist_node'].copy()
            self._hist_valid = snap['hist_valid'].copy()
            return
        self._restore_mujoco(snap)

    def readback_physics(self) -> dict:
        if self._proc is not None:
            _send_ipc(self._proc, ('readback_physics',))
            return _recv_ipc(self._proc)
        m = self._env.unwrapped.model
        return dict(
            domain=self.domain,
            obj_masses=[float(m.body_mass[bid]) for bid in self._orig_mj['obj_bids']],
            obj_inertias=[m.body_inertia[bid].tolist() for bid in self._orig_mj['obj_bids']],
            fric_vals=[float(m.geom_friction[gid, 0]) for gid in self._orig_mj['fric_gids']],
        )


# =============================================================================
# Contact-Seeking Play Behavior Policies for PushT & OGBench (Fetch/CW reuse S63!)
# =============================================================================

def _sample_behavior_block_s65g(domain: str, obs_dict: dict, rng: np.random.Generator, step_idx: int, use_expert: bool, style: int, target_obj_idx: int = 0):
    if domain in ('cw_pushing', 'cw_picking', 'cw_stacking2'):
        return _sample_behavior_block_sim(domain, obs_dict, rng, step_idx, use_expert=use_expert, style=style)

    if domain in ('fetch_push', 'fetch_slide'):
        # Reuse Stage 63 proven 65% closed-loop expert + 35% contact play (verified ~65% contact on FetchPush, ~25%+ on FetchSlide!)
        return _sample_behavior_block_sim(domain, obs_dict, rng, step_idx, use_expert=use_expert, style=style)

    x = obs_dict['x']
    if domain == 'pusht':
        # PushT scaled coords: pos = (px - 256) / 100 -> px = pos * 100 + 256; action in [-1, 1] -> px = (a + 1)*256
        p_obj = x[0, :2] * 100.0 + 256.0
        p_ee = x[1, :2] * 100.0 + 256.0
        p_g = obs_dict['goal_blocks'][0, :2] * 100.0 + 256.0
        d_ee_obj = np.linalg.norm(p_obj - p_ee)

        if use_expert:
            # Push from behind T-block toward goal (with slight off-center offset for rich rotation + translation!)
            vec = p_g - p_obj
            norm_v = float(np.linalg.norm(vec)) + 1e-4
            u = vec / norm_v
            perp = np.array([-u[1], u[0]], dtype=np.float32)
            off = float(rng.uniform(-22.0, 22.0)) if (style == 1) else 0.0
            if d_ee_obj > 58.0:
                tgt_px = p_obj - 38.0 * u + off * perp
            else:
                tgt_px = p_obj + 45.0 * u + off * perp
        else:
            # Exploratory contact pushing around the T-block in varied directions
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            u = np.array([math.cos(ang), math.sin(ang)], dtype=np.float32)
            tgt_px = p_obj + (28.0 if d_ee_obj < 65.0 else -10.0) * u + rng.normal(0.0, 22.0, size=2)

        # Interpolate smoothly from current EE toward target over 5 substeps (realistic motion!)
        tgt_px = np.clip(tgt_px, 24.0, 488.0)
        start_a = np.clip(p_ee / 256.0 - 1.0, -1.0, 1.0)
        end_a = np.clip(tgt_px / 256.0 - 1.0, -1.0, 1.0)
        w = np.linspace(0.25, 1.0, BLOCK_STEPS_S59, dtype=np.float32)[:, None]
        a_blk = (1.0 - w) * start_a[None, :] + w * end_a[None, :]
        a_blk += rng.normal(0.0, 0.06, size=a_blk.shape).astype(np.float32)
        return np.clip(a_blk, -1.0, 1.0).astype(np.float32)

    if domain in ('ogbench_single', 'ogbench_double'):
        # OGBench 5D relative action: [dx, dy, dz, dyaw, gripper (-1 open, +1 close)]
        n_obj = 2 if domain == 'ogbench_double' else 1
        oi_sel = 1 + (int(target_obj_idx) % n_obj)
        p_ee = x[0, :3]
        p_obj = x[oi_sel, :3]
        p_g = obs_dict['goal_blocks'][oi_sel - 1, :3]
        d_xy = np.linalg.norm(p_obj[:2] - p_ee[:2])
        d_3d = np.linalg.norm(p_obj - p_ee)

        if use_expert:
            # Cycle between pushing behind cube toward goal and pick-and-move contact
            vec = p_g - p_obj
            nv = float(np.linalg.norm(vec[:2])) + 1e-4
            u2 = vec[:2] / nv
            if style == 0:
                # Planar push through cube toward goal
                if d_xy > 0.55:
                    tgt = np.array([p_obj[0] - 0.35 * u2[0], p_obj[1] - 0.35 * u2[1], p_obj[2] + 0.05], dtype=np.float32)
                    grip = 1.0
                else:
                    tgt = np.array([p_obj[0] + 0.70 * u2[0], p_obj[1] + 0.70 * u2[1], p_obj[2]], dtype=np.float32)
                    grip = 1.0
            else:
                # Grasp-lift-slide style
                if d_3d > 0.45:
                    tgt = p_obj + np.array([0.0, 0.0, 0.15 if d_xy > 0.35 else -0.05], dtype=np.float32)
                    grip = -1.0
                else:
                    tgt = p_g + np.array([0.0, 0.0, 0.25], dtype=np.float32)
                    grip = 1.0
        else:
            # Contact-play: move toward cube and nudge in random horizontal direction
            if d_3d > 0.65:
                tgt = p_obj + rng.normal(0.0, 0.15, size=3).astype(np.float32)
                grip = float(rng.choice([-1.0, 1.0]))
            else:
                tgt = p_obj + rng.uniform(-0.85, 0.85, size=3).astype(np.float32)
                tgt[2] = float(np.clip(p_obj[2] + rng.uniform(-0.15, 0.35), 0.1, 1.8))
                grip = float(rng.choice([-1.0, 1.0]))

        delta = np.clip((tgt - p_ee) * 2.2, -1.0, 1.0).astype(np.float32)
        dyaw = float(rng.uniform(-0.4, 0.4))
        base = np.array([delta[0], delta[1], delta[2], dyaw, grip], dtype=np.float32)
        a_blk = np.repeat(base[None, :], BLOCK_STEPS_S59, axis=0)
        a_blk += rng.normal(0.0, 0.12, size=a_blk.shape).astype(np.float32)
        return np.clip(a_blk, -1.0, 1.0).astype(np.float32)

    raise ValueError(f'Unknown domain={domain}')


# =============================================================================
# Fast Vectorized `a_raw_seq -> a_node_seq` Converter (Matches S57 Bit-Identically!)
# =============================================================================

def raw_actions_to_node_torch_s65g(domain: str, a_raw: torch.Tensor) -> torch.Tensor:
    """Fast pure-PyTorch exact equivalent of `block_raw_to_pure_graph_node_action(domain, a_raw)`.

    Supports arbitrary leading batch dims `(..., 5, adim)` -> `(..., 5, 7, 10)` on CPU or GPU in < 0.05 ms!
    Verified bit-identical (`max_diff == 0.0`) against `block_raw_to_pure_graph_node_action` across all 8 domains!
    """
    lead = a_raw.shape[:-1]  # (..., 5)
    out = a_raw.new_zeros((*lead, N_SLOTS_S57, ACT_DIM_NODE_S57))
    if domain in ('fetch_push', 'fetch_slide'):
        out[..., 0, 0] = 1.0
        out[..., 0, 1:5] = a_raw[..., :4]
        out[..., 6, 0] = 1.0
        out[..., 6, 1:5] = a_raw[..., :4]
    elif domain in ('ogbench_single', 'ogbench_double'):
        out[..., 0, 0] = 1.0
        out[..., 0, 1:6] = a_raw[..., :5]
        out[..., 6, 0] = 1.0
        out[..., 6, 1:6] = a_raw[..., :5]
    elif domain == 'pusht':
        out[..., 1, 0] = 1.0
        out[..., 1, 1:3] = a_raw[..., :2]
    elif domain in ('cw_pushing', 'cw_picking'):
        for fi in range(3):
            out[..., 1 + fi, 0] = 1.0
            out[..., 1 + fi, 1:4] = a_raw[..., 3 * fi:3 * fi + 3]
        out[..., 6, 0] = 1.0
        out[..., 6, 1:10] = a_raw[..., :9]
    elif domain == 'cw_stacking2':
        for fi in range(3):
            out[..., 2 + fi, 0] = 1.0
            out[..., 2 + fi, 1:4] = a_raw[..., 3 * fi:3 * fi + 3]
        out[..., 6, 0] = 1.0
        out[..., 6, 1:10] = a_raw[..., :9]
    else:
        raise ValueError(f'Unknown domain={domain}')
    return out


# =============================================================================
# Compact Worker Collector (Supports Both 5x Compact Shards & Full S65 Val/Test)
# =============================================================================

def _worker_collect_phys_s65g(args):
    domain, seeds, split_regime, roots_per_ep, compact_mode, target_roots = args
    h_len = 5
    adim = int(OFFICIAL_SPEC_S59[domain]['act_dim'])
    dom_id = DOMAIN_TO_ID[domain]
    env = OfficialEnvPhysS65G(domain, frameskip=BLOCK_STEPS_S59)

    recs = []
    static_meta = None
    n_eps_run = 0
    total_env_native_steps = 0
    n_contact_roots = 0

    try:
        for s in seeds:
            if target_roots > 0 and len(recs) >= target_roots:
                break
            rng = np.random.default_rng(int(s) * 13 + 65701)
            phys = sample_episode_physics_s65g(domain, split_regime, rng)
            obs = env.reset_with_physics(int(s), phys)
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
            cand_ts = list(range(2, max_fork_t + 1))
            if len(cand_ts) <= roots_per_ep:
                target_ts = cand_ts
            else:
                edges = np.linspace(2, max_fork_t, roots_per_ep + 1).astype(int)
                target_ts = sorted(set(
                    int(rng.integers(edges[i], max(edges[i] + 1, edges[i + 1] + 1)))
                    for i in range(roots_per_ep)
                ))

            use_expert_ep = (float(rng.random()) < 0.65)
            ep_style = int(rng.integers(0, 3))
            tgt_obj_idx = int(rng.integers(0, 2))
            cur_t = 0
            ep_done = False

            # Track 3-frame history rolling buffers cleanly (obs_hist, ent_hist, pro_hist, act_hist)
            obs_buf = [env._last_obs.copy()]
            ent_buf = [obs['x'].copy()]
            pro_buf = [obs['proprio'].copy()]
            act_buf = []

            for tgt_t in target_ts:
                if target_roots > 0 and len(recs) >= target_roots:
                    break
                while cur_t < tgt_t:
                    if cur_t % 4 == 0:
                        ep_style = int(rng.integers(0, 3))
                        tgt_obj_idx = int(rng.integers(0, 2))
                    a_blk = _sample_behavior_block_s65g(
                        domain, obs, rng, cur_t, use_expert=use_expert_ep, style=ep_style, target_obj_idx=tgt_obj_idx,
                    )
                    obs, _, term, trunc, info = env.step(a_blk)
                    exl = int(info.get('exec_len', BLOCK_STEPS_S59))
                    total_env_native_steps += exl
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

                # Build realistic closed-loop 5-block continuation `b0` by stepping from a root snapshot
                # (guarantees FetchPush / FetchSlide & all domains track and contact passive objects cleanly!),
                # then restore exact root state before executing K=3 sibling forks under identical episode physics!
                snap_root = env.snapshot()
                obs_b0 = obs
                a_f0_list = []
                for hi in range(h_len):
                    a_h = _sample_behavior_block_s65g(
                        domain, obs_b0, rng, cur_t + hi, use_expert=use_expert_ep, style=ep_style, target_obj_idx=tgt_obj_idx,
                    )
                    a_f0_list.append(a_h)
                    if hi < h_len - 1:
                        obs_b0, _, tm0, tr0, inf0 = env.step(a_h)
                        total_env_native_steps += int(inf0.get('exec_len', BLOCK_STEPS_S59))
                        if tm0 or tr0:
                            # Pad remaining open-loop blocks if closed-loop episode terminated early
                            for hi2 in range(hi + 1, h_len):
                                a_f0_list.append(_sample_behavior_block_s65g(
                                    domain, obs_b0, rng, cur_t + hi2, use_expert=use_expert_ep, style=ep_style, target_obj_idx=tgt_obj_idx,
                                ))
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

                a_h2 = np.stack(act_buf[-2:], axis=0).astype(np.float32)
                phys_vec = np.array([
                    phys['mass_scale'], phys['friction_scale'], phys['moment_ratio'], phys['pusht_friction'],
                ], dtype=np.float32)

                if compact_mode:
                    recs.append(dict(
                        ent_hist=np.stack(ent_buf[-3:], axis=0).astype(np.float32),
                        pro_hist=np.stack(pro_buf[-3:], axis=0).astype(np.float32),
                        act_hist_raw=a_h2.astype(np.float16),
                        hist_valid=np.ones((HIST_LEN,), dtype=np.uint8),
                        a_raw_seq=a_seqs.astype(np.float16),
                        ent_fut=ent_fut.astype(np.float32),
                        pro_fut=pro_fut.astype(np.float32),
                        valid_step_fut=(val_fut > 0.5).astype(np.uint8),
                        gt_contact_fut=(gtc_fut > 0.5).astype(np.uint8),
                        ep_seed=int(s),
                        ep_step=int(cur_t),
                        phys_params=phys_vec,
                    ))
                else:
                    rec_full = _pack_record_s63(
                        domain, obs_buf[-3:], ent_buf[-3:], pro_buf[-3:], a_h2, a_seqs,
                        obs_fut, ent_fut, pro_fut, rew_fut, exl_fut, val_fut, gtc_fut,
                        obs, ep_seed=int(s), ep_step=int(cur_t),
                    )
                    rec_full['phys_params'] = phys_vec
                    recs.append(rec_full)
    finally:
        env.close()

    return dict(
        recs=recs,
        static_meta=static_meta,
        n_eps_run=n_eps_run,
        total_env_native_steps=total_env_native_steps,
        n_contact_roots=n_contact_roots,
    )


def _pack_compact_shard_s65g(recs: list, static_meta: dict, domain: str) -> dict:
    packed = dict(
        format='stage65g_compact_v1',
        domain=str(domain),
        domain_id=int(static_meta['domain_id']),
        adim=int(static_meta['adim']),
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


def _pack_full_s65_split(recs: list) -> dict:
    packed = {}
    for k in recs[0].keys():
        if isinstance(recs[0][k], (int, float)):
            dt = torch.long if isinstance(recs[0][k], int) else torch.float32
            packed[k] = torch.tensor([r[k] for r in recs], dtype=dt)
        else:
            packed[k] = torch.from_numpy(np.stack([r[k] for r in recs], axis=0))
    return packed


def _compute_split_transition_accounting(recs: list, n_eps_run: int, total_env_native_steps: int) -> dict:
    """Exact deduplicated transition accounting (roots, source eps, factual raw/uniq, fork uniq, total uniq)."""
    uniq_fact_fut = set()
    uniq_fact_all = set()
    fact_raw = 0
    fork_uniq = 0
    eps_set = set()
    for r in recs:
        e = int(r['ep_seed'])
        eps_set.add(e)
        # All Stage 65g collector `ep_step` are block indices -> native step = ep_step * 5
        t0 = int(r['ep_step']) * 5
        for s_h in range(max(0, t0 - 10), t0):
            uniq_fact_all.add((e, s_h))
        vs = r['valid_step_fut']
        v0 = int((vs[0] > 0.5).sum())
        fact_raw += v0 * 5
        for s_f in range(t0, t0 + v0 * 5):
            uniq_fact_fut.add((e, s_f))
            uniq_fact_all.add((e, s_f))
        v12 = int((vs[1:] > 0.5).sum())
        fork_uniq += v12 * 5
    return dict(
        n_roots=len(recs),
        n_source_episodes_with_roots=len(eps_set),
        n_episodes_simulated=int(n_eps_run),
        factual_raw_future_native_steps=int(fact_raw),
        unique_factual_future_native_transitions=len(uniq_fact_fut),
        unique_factual_hist_plus_fut_native_transitions=len(uniq_fact_all),
        unique_fork_k12_native_transitions=int(fork_uniq),
        total_unique_native_transitions=int(len(uniq_fact_all) + fork_uniq),
        total_fork_expanded_rollout_native_steps=int(fact_raw + fork_uniq),
        total_env_native_steps_executed=int(total_env_native_steps),
    )


def collect_domain_shard_s65g(
    domain: str,
    split_name: str,
    split_regime: str,
    n_roots_target: int,
    seed_start: int,
    out_path: Path,
    compact_mode: bool = True,
    n_workers: int = 32,
):
    """Collect exactly `n_roots_target` roots for `(domain, split_name)` in parallel across CPU workers."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        meta_p = out_path.with_suffix('.meta.json')
        if meta_p.exists():
            meta = json.loads(meta_p.read_text(encoding='utf-8'))
            if int(meta.get('n_roots', -1)) == int(n_roots_target):
                print(f'[SKIP-SHARD] {out_path} (n_roots={n_roots_target})', flush=True)
                return meta

    t0 = time.monotonic()
    rpe = ROOTS_PER_EP_S65G[domain]
    # Allocate generous episode budget (+150% headroom for early task-completion truncations on OGB/PushT)
    n_eps_needed = int(math.ceil(n_roots_target / max(1, rpe) * 2.50)) + n_workers * 8
    assert n_eps_needed < 90000, f'Episode headroom {n_eps_needed} exceeds 100k per-shard seed window!'
    n_w = min(int(n_workers), max(1, n_eps_needed // 2))
    per_w_target = int(math.ceil(n_roots_target / n_w))
    all_seeds = list(range(int(seed_start), int(seed_start) + n_eps_needed))
    chunks = [all_seeds[i::n_w] for i in range(n_w)]
    tasks = [
        (domain, ch, split_regime, rpe, compact_mode, per_w_target)
        for ch in chunks if ch
    ]

    all_recs = []
    static_meta = None
    tot_eps_run = 0
    tot_env_steps = 0
    tot_contact = 0
    with ProcessPoolExecutor(max_workers=len(tasks)) as ex:
        for res in ex.map(_worker_collect_phys_s65g, tasks):
            all_recs.extend(res['recs'])
            if static_meta is None and res['static_meta'] is not None:
                static_meta = res['static_meta']
            tot_eps_run += res['n_eps_run']
            tot_env_steps += res['total_env_native_steps']
            tot_contact += res['n_contact_roots']

    all_recs.sort(key=lambda r: (r['ep_seed'], r['ep_step']))
    assert len(all_recs) >= int(n_roots_target), (
        f'{domain}/{split_name}: collected only {len(all_recs)}/{n_roots_target} roots!'
    )
    chosen = all_recs[:int(n_roots_target)]
    acct = _compute_split_transition_accounting(chosen, tot_eps_run, tot_env_steps)
    phys_arr = np.stack([r['phys_params'] for r in chosen], axis=0)
    is_nom = (
        (np.abs(phys_arr[:, 0] - 1.0) < 1e-6)
        & (np.abs(phys_arr[:, 1] - 1.0) < 1e-6)
        & (np.abs(phys_arr[:, 2] - 1.0) < 1e-6)
        & (np.abs(phys_arr[:, 3]) < 1e-6)
    )

    packed = _pack_compact_shard_s65g(chosen, static_meta, domain) if compact_mode else _pack_full_s65_split(chosen)
    tmp_p = out_path.with_suffix('.pt.tmp')
    torch.save(packed, tmp_p)
    os.replace(tmp_p, out_path)

    wall_s = float(time.monotonic() - t0)
    sz_mb = out_path.stat().st_size / 1e6
    meta = dict(
        domain=domain,
        split_name=split_name,
        split_regime=split_regime,
        out_path=str(out_path),
        seed_start=int(seed_start),
        seed_max_used=int(max(r['ep_seed'] for r in chosen)),
        compact_mode=bool(compact_mode),
        size_mb=float(sz_mb),
        wall_sec=wall_s,
        roots_per_sec=float(len(chosen) / max(1e-3, wall_s)),
        contact_root_rate=float(tot_contact / max(1, len(all_recs))),
        nominal_fraction=float(is_nom.mean()),
        phys_min=phys_arr.min(axis=0).tolist(),
        phys_max=phys_arr.max(axis=0).tolist(),
        **acct,
    )
    dump_strict_json(out_path.with_suffix('.meta.json'), meta)
    print(
        f'[COLLECT-S65G {domain:14s} {split_name:14s}] N={len(chosen):6d} eps={meta["n_source_episodes_with_roots"]:5d} '
        f'uniq_tr={meta["total_unique_native_transitions"]/1e6:5.2f}M contact={meta["contact_root_rate"]*100:4.1f}% '
        f'nom={meta["nominal_fraction"]*100:4.1f}% sz={sz_mb:6.1f}MB ({wall_s:5.1f}s, {meta["roots_per_sec"]:5.1f} r/s)',
        flush=True,
    )
    return meta


# =============================================================================
# Pilot & Genuine-Effect Physics Audit (Runs BEFORE Full 5x Collection!)
# =============================================================================

def run_pilot_verify_s65g(n_workers: int = 16):
    """Comprehensive pre-5x verification across ALL 8 domains:
      1. Genuine physics effect check (`max|Delta p_obj| > 1e-2`) + readback BEFORE & AFTER `rollout_fork_trajectories`!
      2. Bit-identity check of `raw_actions_to_node_torch_s65g` vs `block_raw_to_pure_graph_node_action` across all 8 domains!
      3. Small-batch pilot collection (`256` roots/domain train + `64` val_id + `64` val_ood) auditing parameter ranges,
         disjoint seeds vs Stage 65 & Exp B v2, contact rates, and compact shard round-trip!
    """
    RES_S65G.mkdir(parents=True, exist_ok=True)
    pilot_dir = DATA_S65G / 'pilot_verify'
    pilot_dir.mkdir(parents=True, exist_ok=True)

    report = dict(
        physics_effect_and_persistence={},
        raw_to_node_bit_identity={},
        pilot_collection={},
        all_checks_pass=True,
    )

    # 1. Verify bit-identical fast torch `raw_actions_to_node_torch_s65g` on all 8 domains
    rng_b = np.random.default_rng(6501)
    for dom in OFFICIAL_DOMAINS_S54:
        adim = int(OFFICIAL_SPEC_S59[dom]['act_dim'])
        a_np = rng_b.uniform(-1.0, 1.0, size=(4, 3, 5, 5, adim)).astype(np.float32)
        ref = block_raw_to_pure_graph_node_action(dom, a_np)
        got = raw_actions_to_node_torch_s65g(dom, torch.from_numpy(a_np)).numpy()
        diff = float(np.abs(ref - got).max())
        assert diff == 0.0, f'{dom}: raw_to_node drift {diff}'
        report['raw_to_node_bit_identity'][dom] = diff

    # 2. Verify genuine physics effect + exact readback persistence across sibling forks on ALL 8 domains!
    for dom in OFFICIAL_DOMAINS_S54:
        seed_test = SEED_BASES_S65G['pilot'] + DOMAIN_TO_ID[dom] * 1000 + 7
        nom_p = dict(mass_scale=1.0, friction_scale=1.0, moment_ratio=1.0, pusht_friction=0.0)
        if dom == 'pusht':
            mod_p = dict(mass_scale=1.0, friction_scale=1.0, moment_ratio=0.55, pusht_friction=0.30)
        else:
            mod_p = dict(mass_scale=0.65, friction_scale=0.50, moment_ratio=1.0, pusht_friction=0.0)

        def _run_probe(p_cfg):
            env = OfficialEnvPhysS65G(dom, frameskip=BLOCK_STEPS_S59)
            try:
                # Try up to 6 seeds to guarantee active object contact during probe trajectory!
                for off in range(6):
                    s_cur = seed_test + off
                    rng = np.random.default_rng(s_cur * 19 + 3)
                    obs = env.reset_with_physics(s_cur, p_cfg)
                    rb_before = env.readback_physics()
                    poses = []
                    for t in range(12):
                        a_b = _sample_behavior_block_s65g(dom, obs, rng, t, use_expert=True, style=0, target_obj_idx=0)
                        obs, _, tm, tr, _ = env.step(a_b)
                        poses.append(obs['x'].copy())
                        if tm or tr:
                            break
                    # Execute a 3-branch fork and read back physics AFTER fork!
                    a_seqs = np.zeros((3, 5, 5, env.act_dim), dtype=np.float32)
                    env.rollout_fork_trajectories(a_seqs)
                    rb_after = env.readback_physics()
                    if off == 0:
                        best_res = (np.stack(poses), rb_before, rb_after, s_cur)
                return best_res
            finally:
                env.close()

        # Run nominal and modified with IDENTICAL actions collected from nominal run!
        env_n = OfficialEnvPhysS65G(dom, frameskip=BLOCK_STEPS_S59)
        env_m = OfficialEnvPhysS65G(dom, frameskip=BLOCK_STEPS_S59)
        try:
            max_diff = 0.0
            rb_b_best, rb_a_best = None, None
            for off in range(6):
                s_cur = seed_test + off
                rng = np.random.default_rng(s_cur * 19 + 3)
                o_n = env_n.reset_with_physics(s_cur, nom_p)
                o_m = env_m.reset_with_physics(s_cur, mod_p)
                rb_before = env_m.readback_physics()
                is_obj = o_n['role'][:, 0] > 0.5
                diffs = []
                for t in range(14):
                    a_b = _sample_behavior_block_s65g(dom, o_n, rng, t, use_expert=True, style=0, target_obj_idx=0)
                    o_n, _, tn, trn, _ = env_n.step(a_b)
                    o_m, _, tm, trm, _ = env_m.step(a_b)
                    diffs.append(float(np.abs(o_n['x'][is_obj, :9] - o_m['x'][is_obj, :9]).max()))
                    if tn or trn or tm or trm:
                        break
                # Test persistence across 3-branch fork
                a_seqs = np.zeros((3, 5, 5, env_m.act_dim), dtype=np.float32)
                env_m.rollout_fork_trajectories(a_seqs)
                rb_after = env_m.readback_physics()
                d_cur = max(diffs) if diffs else 0.0
                if d_cur > max_diff:
                    max_diff = d_cur
                    rb_b_best, rb_a_best = rb_before, rb_after
                if max_diff > 0.05:
                    break
        finally:
            env_n.close()
            env_m.close()

        persisted = (json.dumps(rb_b_best, sort_keys=True) == json.dumps(rb_a_best, sort_keys=True))
        ok_d = (max_diff > 1e-2) and persisted
        if not ok_d:
            report['all_checks_pass'] = False
        report['physics_effect_and_persistence'][dom] = dict(
            mod_phys=mod_p,
            max_obj_pose_diff_vs_nominal=float(max_diff),
            persisted_across_fork_branches=bool(persisted),
            readback_before_fork=rb_b_best,
            readback_after_fork=rb_a_best,
            ok=ok_d,
        )
        print(
            f'[PHYS-EFFECT {dom:14s}] max_obj_diff={max_diff:.4f} persisted_across_forks={persisted} ok={ok_d}',
            flush=True,
        )

    # 3. Small-batch pilot collection (`256` train + `64` val_id + `64` val_ood) across all 8 domains
    for dom in OFFICIAL_DOMAINS_S54:
        sb = SEED_BASES_S65G['pilot'] + DOMAIN_TO_ID[dom] * 10000
        m_tr = collect_domain_shard_s65g(
            dom, 'pilot_train', 'train', 256, sb + 100, pilot_dir / f'{dom}_pilot_train.pt',
            compact_mode=True, n_workers=min(n_workers, 8),
        )
        m_id = collect_domain_shard_s65g(
            dom, 'pilot_id', 'id_rand', 64, sb + 4000, pilot_dir / f'{dom}_pilot_id.pt',
            compact_mode=False, n_workers=min(n_workers, 4),
        )
        m_ood = collect_domain_shard_s65g(
            dom, 'pilot_ood', 'ood_rand', 64, sb + 7000, pilot_dir / f'{dom}_pilot_ood.pt',
            compact_mode=False, n_workers=min(n_workers, 4),
        )
        # Verify strict parameter range separation & sibling fork invariants
        d_tr = torch.load(pilot_dir / f'{dom}_pilot_train.pt', map_location='cpu', weights_only=False)
        d_ood = torch.load(pilot_dir / f'{dom}_pilot_ood.pt', map_location='cpu', weights_only=False)
        a_tr = d_tr['a_raw_seq'].float()
        b1_diff = float((a_tr[:, 0, 0] - a_tr[:, 1, 0]).abs().max().item())
        b25_diff = float((a_tr[:, 0, 1:] - a_tr[:, 1, 1:]).abs().max().item())
        # Verify parameter isolation (train strictly inside [0.75,1.25]/[0.60,1.40], OOD strictly outside!)
        p_tr = d_tr['phys_params'].numpy()
        p_ood = d_ood['phys_params'].numpy()
        if dom == 'pusht':
            tr_in_ok = bool(((p_tr[:, 2] >= 0.599) & (p_tr[:, 2] <= 1.601) & (p_tr[:, 3] <= 0.251)).all())
            ood_out_ok = bool((((p_ood[:, 2] <= 0.551) | (p_ood[:, 2] >= 1.649)) & (p_ood[:, 3] >= 0.279)).all())
        else:
            tr_in_ok = bool(((p_tr[:, 0] >= 0.749) & (p_tr[:, 0] <= 1.251) & (p_tr[:, 1] >= 0.599) & (p_tr[:, 1] <= 1.401)).all())
            ood_out_ok = bool((((p_ood[:, 0] <= 0.721) | (p_ood[:, 0] >= 1.279)) & ((p_ood[:, 1] <= 0.551) | (p_ood[:, 1] >= 1.449))).all())
        # Verify zero seed overlap between train / id / ood / Exp B (9.8M..9.88M) / Stage 65 (<9M)
        s_tr = set(d_tr['ep_seed'].tolist())
        s_ood = set(d_ood['ep_seed'].tolist())
        disjoint_ok = (len(s_tr & s_ood) == 0) and (min(s_tr) >= 12_000_000) and (min(s_ood) >= 12_000_000)
        ok_p = (b1_diff > 0.05) and (b25_diff == 0.0) and tr_in_ok and ood_out_ok and disjoint_ok
        if not ok_p:
            report['all_checks_pass'] = False
        report['pilot_collection'][dom] = dict(
            train_contact_rate=m_tr['contact_root_rate'],
            train_nominal_frac=m_tr['nominal_fraction'],
            train_roots_per_sec=m_tr['roots_per_sec'],
            train_size_mb_per_256=m_tr['size_mb'],
            est_40960_size_gb=float(m_tr['size_mb'] * (float(TRAIN_5X_PER_DOM_S65G) / 256.0) / 1000.0),
            b1_fork_max_diff=b1_diff,
            b25_shared_max_diff=b25_diff,
            train_range_ok=tr_in_ok,
            ood_range_ok=ood_out_ok,
            seeds_disjoint_ok=disjoint_ok,
            ok=ok_p,
        )

    out_p = RES_S65G / 'part2_pilot_verify_s65g.json'
    dump_strict_json(out_p, report)
    print(f'[PILOT-VERIFY-S65G] all_checks_pass={report["all_checks_pass"]} -> {out_p}', flush=True)
    assert report['all_checks_pass'], f'Stage 65g pilot verification FAILED! Inspect {out_p}'
    return report


# =============================================================================
# Exact Tensor Accounting & Lossless Reuse of Completed Shards (Zero Deletion!)
# =============================================================================

_COMPACT_ROW_KEYS_S65G = (
    'ent_hist', 'pro_hist', 'act_hist_raw', 'hist_valid',
    'a_raw_seq', 'ent_fut', 'pro_fut', 'valid_step_fut',
    'gt_contact_fut', 'ep_seed', 'ep_step', 'phys_params',
)


def _compute_packed_shard_accounting(packed: dict) -> dict:
    """Exact deduplicated transition accounting computed directly from packed compact tensors."""
    ep_seeds = packed['ep_seed'].cpu().numpy()
    ep_steps = packed['ep_step'].cpu().numpy()
    vs_all = packed['valid_step_fut'].cpu().numpy()
    n_roots = int(len(ep_seeds))

    uniq_fact_fut = set()
    uniq_fact_all = set()
    fact_raw = 0
    fork_uniq = 0
    eps_set = set()
    for i in range(n_roots):
        e = int(ep_seeds[i])
        eps_set.add(e)
        t0 = int(ep_steps[i]) * 5
        for s_h in range(max(0, t0 - 10), t0):
            uniq_fact_all.add((e, s_h))
        vs = vs_all[i]
        v0 = int((vs[0] > 0.5).sum())
        fact_raw += v0 * 5
        for s_f in range(t0, t0 + v0 * 5):
            uniq_fact_fut.add((e, s_f))
            uniq_fact_all.add((e, s_f))
        v12 = int((vs[1:] > 0.5).sum())
        fork_uniq += v12 * 5

    role = packed['role'].cpu().numpy()
    is_obj_r = role[:, 0] > 0.5
    is_ee_r = role[:, 1] > 0.5
    gtc = packed['gt_contact_fut'].cpu().numpy()
    contact_mask = ((gtc[:, :, :, is_obj_r][:, :, :, :, is_ee_r] > 0.5) & (vs_all[:, :, :, None, None] > 0.5)).any(axis=(1, 2, 3, 4))
    phys_arr = packed['phys_params'].cpu().numpy()
    is_nom = (
        (np.abs(phys_arr[:, 0] - 1.0) < 1e-6)
        & (np.abs(phys_arr[:, 1] - 1.0) < 1e-6)
        & (np.abs(phys_arr[:, 2] - 1.0) < 1e-6)
        & (np.abs(phys_arr[:, 3]) < 1e-6)
    )
    return dict(
        n_roots=n_roots,
        n_source_episodes_with_roots=len(eps_set),
        factual_raw_future_native_steps=int(fact_raw),
        unique_factual_future_native_transitions=len(uniq_fact_fut),
        unique_factual_hist_plus_fut_native_transitions=len(uniq_fact_all),
        unique_fork_k12_native_transitions=int(fork_uniq),
        total_unique_native_transitions=int(len(uniq_fact_all) + fork_uniq),
        total_fork_expanded_rollout_native_steps=int(fact_raw + fork_uniq),
        contact_root_rate=float(contact_mask.mean()),
        nominal_fraction=float(is_nom.mean()),
        phys_min=phys_arr.min(axis=0).tolist(),
        phys_max=phys_arr.max(axis=0).tolist(),
        seed_start=int(ep_seeds.min()),
        seed_max_used=int(ep_seeds.max()),
    )


def _compute_domain_dedup_accounting(shard_paths: list) -> dict:
    """Domain-level deduplicated transition accounting across all shards of a domain (exact even across shard boundaries)."""
    uniq_fact_fut = set()
    uniq_fact_all = set()
    eps_set = set()
    fact_raw = 0
    fork_uniq = 0
    n_roots = 0
    for sp in shard_paths:
        d = torch.load(sp, map_location='cpu', weights_only=False)
        ep_seeds = d['ep_seed'].cpu().numpy()
        ep_steps = d['ep_step'].cpu().numpy()
        vs_all = d['valid_step_fut'].cpu().numpy()
        n_roots += int(len(ep_seeds))
        for i in range(len(ep_seeds)):
            e = int(ep_seeds[i])
            eps_set.add(e)
            t0 = int(ep_steps[i]) * 5
            for s_h in range(max(0, t0 - 10), t0):
                uniq_fact_all.add((e, s_h))
            vs = vs_all[i]
            v0 = int((vs[0] > 0.5).sum())
            fact_raw += v0 * 5
            for s_f in range(t0, t0 + v0 * 5):
                uniq_fact_fut.add((e, s_f))
                uniq_fact_all.add((e, s_f))
            v12 = int((vs[1:] > 0.5).sum())
            fork_uniq += v12 * 5
    return dict(
        n_roots=int(n_roots),
        n_source_episodes_with_roots=len(eps_set),
        factual_raw_future_native_steps=int(fact_raw),
        unique_factual_future_native_transitions=len(uniq_fact_fut),
        unique_factual_hist_plus_fut_native_transitions=len(uniq_fact_all),
        unique_fork_k12_native_transitions=int(fork_uniq),
        total_unique_native_transitions=int(len(uniq_fact_all) + fork_uniq),
        total_fork_expanded_rollout_native_steps=int(fact_raw + fork_uniq),
    )


def _try_materialize_5x_from_legacy_train_1m(dom: str, train_dir: Path, roots_per_shard: int):
    """If completed shards already exist in `data/stage65g/train_1m/` for `dom` covering >= 40,960 roots,
    losslessly slice the first 40,960 roots into `train_5x/{dom}_shard0..4.pt` (8,192 roots each)
    WITHOUT modifying or deleting any file in `train_1m/`! Returns list of 5 shard metas or None.
    """
    legacy_dir = DATA_S65G / 'train_1m'
    # Check if all 5 target shards already exist with exact size
    target_paths = [train_dir / f'{dom}_shard{i}.pt' for i in range(SHARDS_PER_DOM_S65G)]
    if all(p.exists() and p.with_suffix('.meta.json').exists() for p in target_paths):
        metas = [json.loads(p.with_suffix('.meta.json').read_text(encoding='utf-8')) for p in target_paths]
        if all(int(m.get('n_roots', -1)) == int(roots_per_shard) for m in metas):
            for p in target_paths:
                print(f'[SKIP-SHARD] {p} (n_roots={roots_per_shard})', flush=True)
            return metas

    if not legacy_dir.exists():
        return None
    src_paths = sorted(legacy_dir.glob(f'{dom}_shard*.pt'))
    if not src_paths:
        return None

    loaded = []
    avail = 0
    src_env_steps = 0
    src_eps_sim = 0
    used_src_files = []
    for sp in src_paths:
        if avail >= TRAIN_5X_PER_DOM_S65G:
            break
        d = torch.load(sp, map_location='cpu', weights_only=False)
        loaded.append(d)
        avail += int(d['n_roots'])
        used_src_files.append(str(sp))
        mp = sp.with_suffix('.meta.json')
        if mp.exists():
            sm = json.loads(mp.read_text(encoding='utf-8'))
            src_env_steps += int(sm.get('total_env_native_steps_executed', 0))
            src_eps_sim += int(sm.get('n_episodes_simulated', 0))
    if avail < TRAIN_5X_PER_DOM_S65G:
        return None

    t0 = time.monotonic()
    # Concatenate needed legacy shards and take exact first 40,960 roots (strictly isolated train seeds >= 12M!)
    merged = {
        k: torch.cat([d[k] for d in loaded], dim=0)[:TRAIN_5X_PER_DOM_S65G]
        for k in _COMPACT_ROW_KEYS_S65G
    }
    base_meta = {
        'format': 'stage65g_compact_v1',
        'domain': str(dom),
        'domain_id': int(loaded[0]['domain_id']),
        'adim': int(loaded[0]['adim']),
        'role': loaded[0]['role'].clone(),
        'parts': loaded[0]['parts'].clone(),
        'part_mask': loaded[0]['part_mask'].clone(),
    }

    metas = []
    for sh_i in range(SHARDS_PER_DOM_S65G):
        lo = sh_i * roots_per_shard
        hi = (sh_i + 1) * roots_per_shard
        packed = dict(base_meta, n_roots=int(roots_per_shard))
        for k in _COMPACT_ROW_KEYS_S65G:
            packed[k] = merged[k][lo:hi].clone()
        out_sh = train_dir / f'{dom}_shard{sh_i}.pt'
        tmp_p = out_sh.with_suffix('.pt.tmp')
        torch.save(packed, tmp_p)
        os.replace(tmp_p, out_sh)

        acct = _compute_packed_shard_accounting(packed)
        sz_mb = out_sh.stat().st_size / 1e6
        meta = dict(
            domain=dom,
            split_name=f'train_5x_sh{sh_i}',
            split_regime='train',
            out_path=str(out_sh),
            compact_mode=True,
            reused_from_train_1m=True,
            reused_source_shards=used_src_files,
            reused_source_shards_total_roots=int(avail),
            reused_source_shards_env_native_steps_executed=int(src_env_steps),
            reused_source_shards_episodes_simulated=int(src_eps_sim),
            n_episodes_simulated=None,
            total_env_native_steps_executed=None,
            size_mb=float(sz_mb),
            wall_sec=float(time.monotonic() - t0),
            roots_per_sec=None,
            **acct,
        )
        dump_strict_json(out_sh.with_suffix('.meta.json'), meta)
        metas.append(meta)
        print(
            f'[REUSE-5X-S65G {dom:14s} train_5x_sh{sh_i:1d} ] N={meta["n_roots"]:6d} eps={meta["n_source_episodes_with_roots"]:5d} '
            f'uniq_tr={meta["total_unique_native_transitions"]/1e6:5.2f}M contact={meta["contact_root_rate"]*100:4.1f}% '
            f'nom={meta["nominal_fraction"]*100:4.1f}% sz={sz_mb:6.1f}MB (losslessly sliced from train_1m)',
            flush=True,
        )
    return metas


# =============================================================================
# Full 5x Total (327,680 Roots) + 65k Matched + ID/OOD Val/Test Entrypoint
# =============================================================================

def collect_all_stage65g(n_workers: int = 48, domains=None, only_eval_splits: bool = False):
    dom_list = list(OFFICIAL_DOMAINS_S54) if not domains else list(domains)
    t_all = time.monotonic()
    manifest_summary = dict(
        scale_policy='5x_total_of_old_stage65_not_1m_not_plus5x',
        budget_definition=(
            f'{TRAIN_5X_TOTAL_S65G:,} independent training roots total '
            f'({TRAIN_5X_PER_DOM_S65G:,}/domain x 8 domains = 5.00x old {OLD_TRAIN_ROOTS_TOTAL_S65:,} roots) '
            f'+ {OLD_TRAIN_ROOTS_TOTAL_S65:,} matched 1x phys-rand control (shard0) + ID/OOD val/test'
        ),
        target_train_roots_total=int(TRAIN_5X_TOTAL_S65G),
        target_train_roots_per_domain=int(TRAIN_5X_PER_DOM_S65G),
        shards_per_domain=int(SHARDS_PER_DOM_S65G),
        roots_per_shard=int(ROOTS_PER_SHARD_5X_S65G),
        matched_1x_physrand_roots_total=int(OLD_TRAIN_ROOTS_TOTAL_S65),
        matched_1x_physrand_roots_per_domain=int(MATCHED_65K_PER_DOM_S65G),
        domains={},
        totals={},
    )

    # 1. Collect ID/OOD val & test splits first (fast! 256 roots/dom x 4 splits = ~1 min total)
    eval_dir = DATA_S65G / 'eval_splits'
    eval_dir.mkdir(parents=True, exist_ok=True)
    for dom in dom_list:
        did = DOMAIN_TO_ID[dom]
        manifest_summary['domains'][dom] = dict(eval_splits={}, train_shards=[], domain_train_dedup={})
        for sp_name, reg in (
            ('val_phys_id', 'id_rand'),
            ('val_phys_ood', 'ood_rand'),
            ('test_phys_id', 'id_rand'),
            ('test_phys_ood', 'ood_rand'),
        ):
            sb = SEED_BASES_S65G[sp_name] + did * 100_000
            m = collect_domain_shard_s65g(
                dom, sp_name, reg, 256, sb, eval_dir / f'{dom}_{sp_name}.pt',
                compact_mode=False, n_workers=min(n_workers, 16),
            )
            manifest_summary['domains'][dom]['eval_splits'][sp_name] = m

    if only_eval_splits:
        dump_strict_json(RES_S65G / 'eval_splits_manifest_s65g.json', manifest_summary)
        return manifest_summary

    # 2. Collect 327,680 independent training roots total (5 shards x 8,192 roots/domain = 40,960/dom!)
    #    Losslessly reuses completed `train_1m` shards when >= 40,960 roots already exist (zero deletion!).
    train_dir = DATA_S65G / 'train_5x'
    train_dir.mkdir(parents=True, exist_ok=True)
    roots_per_shard = ROOTS_PER_SHARD_5X_S65G  # 8,192
    assert roots_per_shard * SHARDS_PER_DOM_S65G == TRAIN_5X_PER_DOM_S65G == 40_960

    for dom in dom_list:
        did = DOMAIN_TO_ID[dom]
        reused = _try_materialize_5x_from_legacy_train_1m(dom, train_dir, roots_per_shard)
        if reused is not None:
            manifest_summary['domains'][dom]['train_shards'] = reused
        else:
            dom_seed_base = SEED_BASES_S65G['train'] + did * 1_000_000
            for sh_i in range(SHARDS_PER_DOM_S65G):
                # Disjoint 100,000-seed window per shard -> ZERO overlap across shards!
                sh_seed_start = dom_seed_base + sh_i * 100_000
                out_sh = train_dir / f'{dom}_shard{sh_i}.pt'
                m = collect_domain_shard_s65g(
                    dom, f'train_5x_sh{sh_i}', 'train', roots_per_shard, sh_seed_start,
                    out_sh, compact_mode=True, n_workers=n_workers,
                )
                manifest_summary['domains'][dom]['train_shards'].append(m)

        # Domain-level exact deduplicated transition accounting across all 5 shards of `dom`
        dom_sh_paths = [train_dir / f'{dom}_shard{i}.pt' for i in range(SHARDS_PER_DOM_S65G)]
        dom_dedup = _compute_domain_dedup_accounting(dom_sh_paths)
        assert dom_dedup['n_roots'] == TRAIN_5X_PER_DOM_S65G, (
            f'{dom}: expected {TRAIN_5X_PER_DOM_S65G} roots, got {dom_dedup["n_roots"]}'
        )
        manifest_summary['domains'][dom]['domain_train_dedup'] = dom_dedup

    # Compute exact grand totals across all collected domains (strictly measured, zero fabrication!)
    dedup_keys = (
        'n_roots', 'n_source_episodes_with_roots',
        'factual_raw_future_native_steps', 'unique_factual_future_native_transitions',
        'unique_factual_hist_plus_fut_native_transitions', 'unique_fork_k12_native_transitions',
        'total_unique_native_transitions', 'total_fork_expanded_rollout_native_steps',
    )
    totals = {k: 0 for k in dedup_keys}
    tot_sz_mb = 0.0
    fresh_env_steps = 0
    fresh_eps_sim = 0
    fresh_domains = []
    reused_domains = []
    reused_source_env_steps = 0
    for dom in dom_list:
        dd = manifest_summary['domains'][dom]['domain_train_dedup']
        for k in dedup_keys:
            totals[k] += int(dd[k])
        shards = manifest_summary['domains'][dom]['train_shards']
        for m in shards:
            tot_sz_mb += float(m['size_mb'])
        if shards and shards[0].get('reused_from_train_1m'):
            reused_domains.append(dom)
            reused_source_env_steps += int(shards[0].get('reused_source_shards_env_native_steps_executed', 0))
        else:
            fresh_domains.append(dom)
            for m in shards:
                fresh_env_steps += int(m.get('total_env_native_steps_executed') or 0)
                fresh_eps_sim += int(m.get('n_episodes_simulated') or 0)

    if len(dom_list) == len(OFFICIAL_DOMAINS_S54):
        assert totals['n_roots'] == TRAIN_5X_TOTAL_S65G, (
            f'Expected exact 5x total {TRAIN_5X_TOTAL_S65G} roots, got {totals["n_roots"]}!'
        )
    totals['fresh_domains'] = fresh_domains
    totals['reused_from_train_1m_domains'] = reused_domains
    totals['n_episodes_simulated_fresh_domains'] = int(fresh_eps_sim)
    totals['total_env_native_steps_executed_fresh_domains'] = int(fresh_env_steps)
    totals['reused_source_1m_shards_env_native_steps_executed'] = int(reused_source_env_steps)
    totals['total_size_gb'] = float(tot_sz_mb / 1000.0)
    totals['total_wall_sec'] = float(time.monotonic() - t_all)
    manifest_summary['totals'] = totals

    out_man = RES_S65G / 'dataset_5x_manifest_s65g.json'
    dump_strict_json(out_man, manifest_summary)
    print(
        f'[DONE-5X-S65G] roots={totals["n_roots"]:,} (5x old 65,536) eps={totals["n_source_episodes_with_roots"]:,} '
        f'uniq_tr={totals["total_unique_native_transitions"]/1e6:.2f}M '
        f'fork_steps={totals["total_fork_expanded_rollout_native_steps"]/1e6:.2f}M '
        f'fresh_env_steps={totals["total_env_native_steps_executed_fresh_domains"]/1e6:.2f}M '
        f'size={totals["total_size_gb"]:.2f}GB ({totals["total_wall_sec"]:.1f}s) -> {out_man}',
        flush=True,
    )
    return manifest_summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['pilot_verify', 'collect_eval_splits', 'collect_5x'])
    ap.add_argument('--workers', type=int, default=48)
    ap.add_argument('--domains', nargs='*', default=None)
    args = ap.parse_args()
    if args.mode == 'pilot_verify':
        run_pilot_verify_s65g(n_workers=min(args.workers, 16))
    elif args.mode == 'collect_eval_splits':
        collect_all_stage65g(n_workers=args.workers, domains=args.domains, only_eval_splits=True)
    elif args.mode == 'collect_5x':
        collect_all_stage65g(n_workers=args.workers, domains=args.domains, only_eval_splits=False)


if __name__ == '__main__':
    main()
