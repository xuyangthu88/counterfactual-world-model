"""Stage 65o Theme 4a: Single-Domain 196,608-Root Official-Expert Wide-Physics 6-Step-History Collector (`collect_sd196k_s65o.py`).

Exact Data Volume (User-Specified Priority):
  - Each of the 4 single domains (`pusht`, `cw_pushing`, `cw_picking`, `cw_stacking2`):
      `24 shards x 8,192 roots/shard = 196,608 roots` (= 60% of 8-domain wide-5x `327,680` = 3x old 1x `65,536`!).
  - Exact Stage 65m Wide-Physics Ranges (`WIDE_PHYSICS_SPEC_S65M`):
      * 20% nominal + 80% half-CoPhy randomized mass `[0.50, 5.00]`, friction `[0.35, 2.20]`,
        PushT `moment_ratio in [0.50, 2.00]` & `pusht_friction in [0.02, 0.35]`.
  - Real 6-Step Causal History (`hist_steps=6`, `hist_frames=7`, exact `hist_valid` mask, ZERO frame duplication!).
  - Authentic Official Expert Data ONLY (ZERO custom heuristics pretending to be official!):
      * `pusht` (24 brand-new shards `0..23`, 196,608 roots):
          - Source: `data/official_raw/pusht/pusht_official_states_actions.npz` (Diffusion Policy `pusht_cchi_v7_replay.zarr`).
          - STRICT SPLIT ISOLATION: Uses ONLY training demos `eps 0..179` (zero overlap with `val 180..186`,
            `test 187..194`, `P1 195..199`, `P2 200..205`, or Stage 65m eval splits!).
          - Episode mix: 70% full-episode official replay (`off=0`) + 30% mid-episode official-state replay (`off>0`)
            under wide physics so high-coverage T-block alignment states remain well-covered even at mass 5x.
          - Sibling forks `b1, b2` draw block-0 actions from the split-only `eps 0..179` official action block pool,
            sharing bit-exact `pusht_demo_exact_replay` root state AND active wide physics across all 3 forks!
      * `cw_pushing`, `cw_picking`, `cw_stacking2` (24 shards = 196,608 roots each):
          - Action mode: native CausalWorld `action_mode='end_effector_positions'` (9D independent 3-finger fingertip targets,
            100% consistent with `T4_hist6`, official `GraspingPolicy`, and our 9D P3 controller!).
          - Shards `0..7` (65,536 roots): read-only symlink references to verified Stage 65m `train_wide5x` (`0..4`)
            + `train_single_ext` (`5..7`) which already use exact `CW_EPISODE_MIX_S65M` official `GraspingPolicy` + `PPO2` replay.
          - Shards `8..23` (131,072 new roots/domain): freshly collected under strictly disjoint seed bases `72M/74M/76M`
            (with `pusht` on `70M`), using exact `CW_EPISODE_MIX_S65M` (`official_grasping`, `official_ppo2_replay`,
            `contact_play`) and full per-mode grasp/lift (`z > 0.08m`) & completion (`frac > 0.90`) coverage logging!
"""
import argparse
import hashlib
import json
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import (
    DOMAIN_TO_ID,
    PUSHT_ROOT,
    _recv_ipc,
    _send_ipc,
)
from whatif.stage59.official_envs_s59 import BLOCK_STEPS_S59, OFFICIAL_SPEC_S59
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage63.collect_official_s63 import RAW_PUSHT_NPZ
from whatif.stage65g.collect_physrand_1m_s65g import resolve_py310_s65g
from whatif.stage65m_seven import DATA_S65M, HIST_FRAMES_6_S65M, HIST_STEPS_6_S65M
from whatif.stage65m_seven.collect_wide_phys_6hist_s65m import (
    CW_EPISODE_MIX_S65M,
    OfficialEnvWidePhysS65M,
    WIDE_PHYSICS_SPEC_S65M,
    _build_6step_history_window,
    _worker_collect_wide_s65m,
    sample_wide_physics_s65m,
)
from whatif.stage65o_t4_ablate_sd_ctrl import (
    CW_DOMAINS_S65O,
    DATA_S65O,
    RES_S65O,
    ROOTS_PER_SHARD_S65O,
    SHARDS_SD196K_PER_DOM_S65O,
    SINGLE_DOMAINS_S65O,
    TOTAL_SD196K_ROOTS_PER_DOM,
)

# Strictly disjoint seed bases (zero overlap with Stage 63/65 [6.5M..8.3M], 65g [12M..25M], 65m [40M..69M]!)
SEED_BASES_SD196K_S65O = {
    'pusht': 70_000_000,         # shards 0..23
    'cw_pushing': 72_000_000,    # shards 8..23 (0..7 symlinked from verified stage65m!)
    'cw_picking': 74_000_000,    # shards 8..23
    'cw_stacking2': 76_000_000,  # shards 8..23
    'pilot': 79_000_000,
}

PUSHT_TRAIN_EP_RANGE_S65O = (0, 180)  # STRICT train-only range from Stage 65 7-way disjoint split!
PUSHT_EPISODE_MIX_S65O = {
    'official_demo_full': 0.70,
    'official_demo_windowed': 0.30,
    'source_dataset': 'data/official_raw/pusht/pusht_official_states_actions.npz (Diffusion Policy pusht_cchi_v7_replay.zarr, eps 0..179 ONLY)',
}


def _file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for ch in iter(lambda: f.read(1024 * 1024), b''):
            h.update(ch)
    return h.hexdigest()


class OfficialEnvPushTOfficialWideS65O(OfficialEnvWidePhysS65M):
    """PushT wrapper launching `py310_worker_s65o` with official demo state replay + bit-exact wide-physics fork snapshots."""

    def __init__(self, frameskip: int = BLOCK_STEPS_S59):
        super().__init__('pusht', frameskip=frameskip)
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
                [py310, '-u', '-m', 'whatif.stage65o_t4_ablate_sd_ctrl.py310_worker_s65o'],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                env=env_vars, cwd=str(ROOT),
            )

    def reset_demo_with_physics(self, state_5d: np.ndarray, phys: dict):
        pt = (
            float(phys['mass_scale']), float(phys['friction_scale']),
            float(phys['moment_ratio']), float(phys['pusht_friction']),
        )
        _send_ipc(self._proc, ('pusht_reset_demo_with_physics', np.asarray(state_5d, dtype=np.float32), pt, int(self.frameskip)))
        res = _recv_ipc(self._proc)
        self.step_count = 0
        self.last_phys_readback = res.get('phys_readback')
        o = np.asarray(res['obs'], dtype=np.float32)
        ent = {
            k: (int(res[k]) if k == 'n_targets' else np.asarray(res[k], dtype=np.float32))
            for k in ('x', 'proprio', 'role', 'geom', 'parts', 'part_mask', 'ctrl_mask', 'goal_blocks', 'n_targets', 'goal')
        }
        self._last_obs = o
        self._last_ent = ent
        from whatif.stage54.official_envs_s54 import MAX_ACT_DIM, MAX_OBS_DIM
        from whatif.stage57.official_envs_s57 import ACT_DIM_NODE_S57, N_SLOTS_S57, PROPRIO_DIM_S57, STATE_DIM_S57
        self._obs_hist = np.zeros((3, MAX_OBS_DIM), dtype=np.float32)
        self._obs_hist[2, :len(o)] = o
        self._ent_hist = np.zeros((3, N_SLOTS_S57, STATE_DIM_S57), dtype=np.float32)
        self._ent_hist[2] = ent['x']
        self._pro_hist = np.zeros((3, PROPRIO_DIM_S57), dtype=np.float32)
        self._pro_hist[2] = ent['proprio']
        self._act_hist_raw = np.zeros((2, BLOCK_STEPS_S59, MAX_ACT_DIM), dtype=np.float32)
        self._act_hist_node = np.zeros((2, BLOCK_STEPS_S59, N_SLOTS_S57, ACT_DIM_NODE_S57), dtype=np.float32)
        self._hist_valid = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        return o, ent

    def step_native1_wide(self, a_env_2d: np.ndarray):
        _send_ipc(self._proc, ('pusht_step_native1_wide', np.asarray(a_env_2d, dtype=np.float32)))
        res = _recv_ipc(self._proc)
        o = np.asarray(res['obs'], dtype=np.float32)
        ent = {
            k: (int(res[k]) if k == 'n_targets' else np.asarray(res[k], dtype=np.float32))
            for k in ('x', 'proprio', 'role', 'geom', 'parts', 'part_mask', 'ctrl_mask', 'goal_blocks', 'n_targets', 'goal')
        }
        self._last_obs = o
        self._last_ent = ent
        return o, ent, float(res['reward']), bool(res['done']), np.asarray(res['gt_contact'], dtype=np.float32)


def _sample_pusht_official_pool_forks_s65o(
    a_f0_blk0: np.ndarray,
    pool_blks: np.ndarray,
    rng: np.random.Generator,
    min_l2_sep: float = 0.15,
):
    """Sample BOTH counterfactual sibling block-0 actions (`b1`, `b2`) STRICTLY verbatim from the train-only
    (`eps 0..179`) official PushT action-block pool — ZERO synthetic Gaussian or isotropic perturbation fallback!"""
    n_pool = int(pool_blks.shape[0])
    assert n_pool >= 64, f'PushT official action pool unexpectedly small: {n_pool}'

    # Draw b1 strictly from pool_blks, preferring distinct action block (>= min_l2_sep from b0)
    idx1 = None
    best_i1, best_d1 = -1, -1.0
    for _ in range(64):
        cand_i = int(rng.integers(0, n_pool))
        d = float(np.linalg.norm(pool_blks[cand_i] - a_f0_blk0))
        if d > best_d1:
            best_d1, best_i1 = d, cand_i
        if d >= min_l2_sep:
            idx1 = cand_i
            break
    if idx1 is None:
        idx1 = best_i1
    b1 = pool_blks[idx1].copy()

    # Draw b2 strictly from pool_blks, preferring distinct action block from BOTH b0 and b1
    idx2 = None
    best_i2, best_d2 = -1, -1.0
    for _ in range(64):
        cand_i = int(rng.integers(0, n_pool))
        if cand_i == idx1:
            continue
        d0 = float(np.linalg.norm(pool_blks[cand_i] - a_f0_blk0))
        d1 = float(np.linalg.norm(pool_blks[cand_i] - b1))
        d_min = min(d0, d1)
        if d_min > best_d2:
            best_d2, best_i2 = d_min, cand_i
        if d_min >= min_l2_sep:
            idx2 = cand_i
            break
    if idx2 is None:
        idx2 = best_i2 if best_i2 >= 0 else ((idx1 + 1) % n_pool)
    b2 = pool_blks[idx2].copy()
    return b1, b2, int(idx1), int(idx2)


def _pusht_phys_readback_diff_s65o(rb_a: dict, rb_b: dict) -> float:
    keys = ('mass', 'moment', 'block_fric', 'agent_fric', 'damping')
    diffs = [abs(float(rb_a[k]) - float(rb_b[k])) for k in keys]
    return float(max(diffs))


def _pack_compact_shard_s65o(recs: List[dict], static_meta: dict) -> dict:
    """Exact Stage 65m compact `.pt` shard schema (`stage65m_wide_6hist_compact_v1`) so shards 0..7 & 8..23 match bit-for-bit."""
    return dict(
        format='stage65m_wide_6hist_compact_v1',
        domain=static_meta['domain'],
        domain_id=int(static_meta['domain_id']),
        adim=int(static_meta['adim']),
        n_roots=len(recs),
        hist_steps=int(HIST_STEPS_6_S65M),
        hist_frames=int(HIST_FRAMES_6_S65M),
        role=torch.from_numpy(static_meta['role'].astype(np.float32)),
        parts=torch.from_numpy(static_meta['parts'].astype(np.float32)),
        part_mask=torch.from_numpy(static_meta['part_mask'].astype(np.float32)),
        ent_hist=torch.from_numpy(np.stack([r['ent_hist'] for r in recs], axis=0).astype(np.float32)),
        pro_hist=torch.from_numpy(np.stack([r['pro_hist'] for r in recs], axis=0).astype(np.float32)),
        act_hist_raw=torch.from_numpy(np.stack([r['act_hist_raw'] for r in recs], axis=0).astype(np.float16)),
        hist_valid=torch.from_numpy(np.stack([r['hist_valid'] for r in recs], axis=0).astype(np.uint8)),
        a_raw_seq=torch.from_numpy(np.stack([r['a_raw_seq'] for r in recs], axis=0).astype(np.float16)),
        ent_fut=torch.from_numpy(np.stack([r['ent_fut'] for r in recs], axis=0).astype(np.float32)),
        pro_fut=torch.from_numpy(np.stack([r['pro_fut'] for r in recs], axis=0).astype(np.float32)),
        valid_step_fut=torch.from_numpy(np.stack([r['valid_step_fut'] for r in recs], axis=0).astype(np.uint8)),
        gt_contact_fut=torch.from_numpy(np.stack([r['gt_contact_fut'] for r in recs], axis=0).astype(np.uint8)),
        ep_seed=torch.tensor([int(r['ep_seed']) for r in recs], dtype=torch.int64),
        ep_step=torch.tensor([int(r['ep_step']) for r in recs], dtype=torch.int32),
        phys_params=torch.from_numpy(np.stack([r['phys_params'] for r in recs], axis=0).astype(np.float32)),
        ep_mode_id=torch.tensor([int(r['ep_mode_id']) for r in recs], dtype=torch.int32),
    )


def _worker_collect_pusht_official_wide_s65o(args):
    """Collect wide-physics 6-step-history PushT roots strictly from official Diffusion Policy demos (eps 0..179).
    100% raw official actions (ZERO action jitter; BOTH b1 & b2 drawn verbatim from eps 0..179 action-block pool)."""
    if len(args) == 5:
        seeds, split_regime, roots_per_ep, target_roots, verify_provenance = args
    else:
        seeds, split_regime, roots_per_ep, target_roots = args
        verify_provenance = False
    h_len = 5
    adim = 2
    dom_id = DOMAIN_TO_ID['pusht']
    lo_e, hi_e = PUSHT_TRAIN_EP_RANGE_S65O

    z = np.load(RAW_PUSHT_NPZ)
    st_all = z['state']
    ac_all = z['action']
    ee_all = z['episode_ends']

    # Build train-only (eps 0..179) pool of real official 5-step action blocks for counterfactual sibling forks
    pool_blks = []
    valid_train_eps = []
    for ei in range(lo_e, hi_e):
        s0 = 0 if ei == 0 else int(ee_all[ei - 1])
        s1 = int(ee_all[ei])
        if s1 - s0 >= 40:
            valid_train_eps.append(ei)
        for t in range(s0, s1 - BLOCK_STEPS_S59, 5):
            a_n = np.clip(ac_all[t:t + BLOCK_STEPS_S59] / 256.0 - 1.0, -1.0, 1.0).astype(np.float32)
            pool_blks.append(a_n)
    pool_blks = np.stack(pool_blks, axis=0)

    env = OfficialEnvPushTOfficialWideS65O(frameskip=BLOCK_STEPS_S59)
    recs = []
    provenance_log = []
    static_meta = None
    n_eps_run = 0
    total_native_steps = 0
    n_contact_roots = 0
    n_full6_roots = 0
    mode_ep_counts = {'official_demo_full': 0, 'official_demo_windowed': 0}
    mode_root_counts = {'official_demo_full': 0, 'official_demo_windowed': 0}
    ep_max_covs = []
    ep_succ_gt_095 = 0
    max_restore_diff = 0.0
    max_phys_restore_diff = 0.0
    n_phys_restore_checks = 0
    n_non_nominal_phys_restore_checks = 0

    try:
        for s in seeds:
            if target_roots > 0 and len(recs) >= target_roots:
                break
            rng = np.random.default_rng(int(s) * 19 + 65091)
            phys = sample_wide_physics_s65m('pusht', split_regime, rng)
            demo_ei = valid_train_eps[int(rng.integers(0, len(valid_train_eps)))]
            s0 = 0 if demo_ei == 0 else int(ee_all[demo_ei - 1])
            s1 = int(ee_all[demo_ei])
            ep_len = s1 - s0

            use_windowed = (float(rng.random()) < float(PUSHT_EPISODE_MIX_S65O['official_demo_windowed'])) and (ep_len > 75)
            ep_mode = 'official_demo_windowed' if use_windowed else 'official_demo_full'
            ep_mode_id = 11 if use_windowed else 10
            mode_ep_counts[ep_mode] += 1
            off_native = int(rng.integers(10, ep_len - 60)) if use_windowed else 0
            avail_native = ep_len - off_native
            n_full_blocks = avail_native // BLOCK_STEPS_S59
            if n_full_blocks < 8:
                continue

            o0, e0 = env.reset_demo_with_physics(st_all[s0 + off_native], phys)
            n_eps_run += 1
            if static_meta is None:
                static_meta = dict(
                    domain='pusht',
                    role=e0['role'].astype(np.float32).copy(),
                    parts=e0['parts'].astype(np.float32).copy(),
                    part_mask=e0['part_mask'].astype(np.float32).copy(),
                    domain_id=int(dom_id),
                    adim=adim,
                )

            max_fork_b = n_full_blocks - h_len
            if max_fork_b < 2:
                continue
            min_b = 6 if (max_fork_b >= 9 and float(rng.random()) < 0.88) else 2
            cand_bs = list(range(min_b, max_fork_b + 1))
            if len(cand_bs) <= roots_per_ep:
                target_bs = cand_bs
            else:
                edges = np.linspace(min_b, max_fork_b, roots_per_ep + 1).astype(int)
                target_bs = sorted(set(
                    int(rng.integers(edges[i], max(edges[i] + 1, edges[i + 1] + 1)))
                    for i in range(roots_per_ep)
                ))

            obs_buf = [o0.copy()]
            ent_buf = [e0['x'].copy()]
            pro_buf = [e0['proprio'].copy()]
            act_buf = []
            cur_b = 0
            ep_done = False
            ep_max_cov = 0.0

            for tgt_b in target_bs:
                if target_roots > 0 and len(recs) >= target_roots:
                    break
                while cur_b < tgt_b:
                    blk_raw_norm = np.zeros((BLOCK_STEPS_S59, 2), dtype=np.float32)
                    for si in range(BLOCK_STEPS_S59):
                        t_abs = s0 + off_native + cur_b * BLOCK_STEPS_S59 + si
                        # 100% raw official demonstration action (ZERO artificial jitter!)
                        a_px = ac_all[t_abs].astype(np.float32)
                        blk_raw_norm[si] = np.clip(a_px / 256.0 - 1.0, -1.0, 1.0)
                        o_n, e_n, rw_n, dn_n, _ = env.step_native1_wide(a_px)
                        total_native_steps += 1
                        ep_max_cov = max(ep_max_cov, rw_n)
                        if dn_n:
                            ep_done = True
                            break
                    if ep_done:
                        break
                    cur_b += 1
                    obs_buf.append(o_n.copy())
                    ent_buf.append(e_n['x'].copy())
                    pro_buf.append(e_n['proprio'].copy())
                    act_buf.append(blk_raw_norm)
                if ep_done or cur_b < 2:
                    break

                # Future logged official 5 blocks (25 native steps) from exact official demo!
                t_root_abs = s0 + off_native + cur_b * BLOCK_STEPS_S59
                if t_root_abs + h_len * BLOCK_STEPS_S59 > s1:
                    break
                a_f0 = np.clip(
                    ac_all[t_root_abs:t_root_abs + h_len * BLOCK_STEPS_S59] / 256.0 - 1.0, -1.0, 1.0,
                ).reshape(h_len, BLOCK_STEPS_S59, 2).astype(np.float32)
                a1_blk0, a2_blk0, fork_idx1, fork_idx2 = _sample_pusht_official_pool_forks_s65o(a_f0[0], pool_blks, rng)
                a_f1, a_f2 = a_f0.copy(), a_f0.copy()
                a_f1[0], a_f2[0] = a1_blk0, a2_blk0
                a_seqs = np.stack([a_f0, a_f1, a_f2], axis=0)

                # Spot-check bit-exact snapshot/restore determinism (BOTH kinematics AND wide physics!)
                do_chk = (cur_b == target_bs[0]) and (verify_provenance or (n_eps_run % 50 == 1))
                if do_chk:
                    s_before = env.readback_live_sim_state()
                    p_before = env.readback_physics()
                    snap_chk = env.snapshot()
                    env.restore(snap_chk)
                    s_after = env.readback_live_sim_state()
                    p_after = env.readback_physics()
                    s_diff = float(np.max(np.abs(s_after - s_before)))
                    p_diff = _pusht_phys_readback_diff_s65o(p_before, p_after)
                    max_restore_diff = max(max_restore_diff, s_diff)
                    max_phys_restore_diff = max(max_phys_restore_diff, p_diff)
                    n_phys_restore_checks += 1
                    if not phys['is_nominal']:
                        n_non_nominal_phys_restore_checks += 1
                    assert s_diff == 0.0, f'PushT demo snapshot state restore mismatch: {s_diff}'
                    assert p_diff == 0.0, f'PushT demo snapshot physics restore mismatch: {p_diff} ({p_before} vs {p_after})'

                _, ent_fut, pro_fut, _, _, _, _, val_fut, gtc_fut = env.rollout_fork_trajectories(a_seqs)
                if float(val_fut[:, 0].min()) < 0.5:
                    continue

                _, ent_h7, pro_h7, act_h6, h_val7 = _build_6step_history_window(obs_buf, ent_buf, pro_buf, act_buf, adim)
                if int(h_val7.sum()) == HIST_FRAMES_6_S65M:
                    n_full6_roots += 1
                is_obj_r = e0['role'][:, 0] > 0.5
                is_ee_r = e0['role'][:, 1] > 0.5
                if bool(((gtc_fut[:, :, is_obj_r][:, :, :, is_ee_r] > 0.5) & (val_fut[:, :, None, None] > 0.5)).any()):
                    n_contact_roots += 1
                mode_root_counts[ep_mode] += 1
                phys_vec = np.array([
                    phys['mass_scale'], phys['friction_scale'], phys['moment_ratio'], phys['pusht_friction'],
                ], dtype=np.float32)

                recs.append(dict(
                    ent_hist=ent_h7.astype(np.float32),
                    pro_hist=pro_h7.astype(np.float32),
                    act_hist_raw=act_h6.astype(np.float32),
                    hist_valid=h_val7.astype(np.uint8),
                    a_raw_seq=a_seqs.astype(np.float32),
                    ent_fut=ent_fut.astype(np.float32),
                    pro_fut=pro_fut.astype(np.float32),
                    valid_step_fut=(val_fut > 0.5).astype(np.uint8),
                    gt_contact_fut=(gtc_fut > 0.5).astype(np.uint8),
                    ep_seed=int(s),
                    ep_step=int(cur_b),
                    phys_params=phys_vec,
                    ep_mode_id=int(ep_mode_id),
                ))
                if verify_provenance:
                    provenance_log.append(dict(
                        demo_ei=int(demo_ei),
                        s0=int(s0),
                        off_native=int(off_native),
                        cur_b=int(cur_b),
                        fork_idx1=int(fork_idx1),
                        fork_idx2=int(fork_idx2),
                    ))

            ep_max_covs.append(float(ep_max_cov))
            if ep_max_cov >= 0.999:
                ep_succ_gt_095 += 1
    finally:
        env.close()

    return dict(
        recs=recs,
        provenance_log=provenance_log,
        static_meta=static_meta,
        n_eps_run=n_eps_run,
        total_native_steps=total_native_steps,
        n_contact_roots=n_contact_roots,
        n_full6_roots=n_full6_roots,
        mode_ep_counts=mode_ep_counts,
        mode_root_counts=mode_root_counts,
        ep_max_covs=ep_max_covs,
        ep_succ_gt_095=ep_succ_gt_095,
        max_restore_diff=max_restore_diff,
        max_phys_restore_diff=max_phys_restore_diff,
        n_phys_restore_checks=n_phys_restore_checks,
        n_non_nominal_phys_restore_checks=n_non_nominal_phys_restore_checks,
    )


def _shard_path_s65o(domain: str, shard_idx: int) -> Path:
    return DATA_S65O / domain / f'{domain}_shard{int(shard_idx)}.pt'


def _meta_path_s65o(domain: str, shard_idx: int) -> Path:
    return DATA_S65O / domain / f'{domain}_shard{int(shard_idx)}.meta.json'


def _compute_exact_shard_root_stats_s65o(packed: dict, domain: str) -> dict:
    """Compute exact root-level statistics strictly from the saved tensors in `packed` (guaranteed sum(mode_counts) == n_roots!)."""
    n_roots = int(packed['hist_valid'].shape[0])
    is_obj_r = packed['role'][:, 0] > 0.5
    is_ee_r = packed['role'][:, 1] > 0.5
    gtc_oe = (
        (packed['gt_contact_fut'][:, :, :, is_obj_r][:, :, :, :, is_ee_r] > 0)
        & (packed['valid_step_fut'][:, :, :, None, None] > 0)
    )
    contact_root_rate = float(gtc_oe.flatten(1).any(dim=1).float().mean().item())
    full_6step_hist_rate = float((packed['hist_valid'].sum(dim=1) == HIST_FRAMES_6_S65M).float().mean().item())
    mid_map = (
        {10: 'official_demo_full', 11: 'official_demo_windowed'}
        if domain == 'pusht'
        else {0: 'contact_play', 1: 'official_ppo2_replay', 2: 'official_grasping'}
    )
    mid_arr = packed['ep_mode_id'].cpu().numpy()
    mode_root_counts = {name: int((mid_arr == mid).sum()) for mid, name in mid_map.items()}
    assert sum(mode_root_counts.values()) == n_roots, (
        f'{domain}: unexpected ep_mode_id values in shard: sum={sum(mode_root_counts.values())} != n_roots={n_roots}'
    )
    return dict(
        n_roots=n_roots,
        contact_root_rate=contact_root_rate,
        full_6step_hist_rate=full_6step_hist_rate,
        mode_root_counts=mode_root_counts,
    )


def ensure_cw_stage65m_symlinks(domain: str) -> List[dict]:
    """Reference verified read-only Stage 65m shards `0..7` (65,536 roots) via read-only `.pt` symlinks in
    `data/stage65o_sd196k/<dom>/`, while writing independent Stage 65o corrected `.meta.json` files whose
    root-level stats (`contact_root_rate`, `full_6step_hist_rate`, `mode_root_counts`) are recomputed strictly
    from the saved 8,192-root tensors (Stage 65m source `.pt` and `.meta.json` remain 100% read-only!)."""
    assert domain in CW_DOMAINS_S65O
    dom_dir = DATA_S65O / domain
    dom_dir.mkdir(parents=True, exist_ok=True)
    metas = []
    for sh_i in range(8):
        src_dir = (DATA_S65M / 'train_wide5x') if sh_i < 5 else (DATA_S65M / 'train_single_ext')
        src_pt = src_dir / f'{domain}_shard{sh_i}.pt'
        src_meta = src_dir / f'{domain}_shard{sh_i}.meta.json'
        assert src_pt.exists() and src_meta.exists(), f'Missing verified Stage 65m shard: {src_pt}'
        dst_pt = _shard_path_s65o(domain, sh_i)
        dst_meta = _meta_path_s65o(domain, sh_i)
        if dst_pt.is_symlink() or dst_pt.exists():
            dst_pt.unlink()
        if dst_meta.is_symlink() or dst_meta.exists():
            dst_meta.unlink()
        os.symlink(src_pt, dst_pt)

        # Load read-only saved tensor shard and recompute exact root-level statistics on the exact 8,192 roots!
        sh = torch.load(src_pt, map_location='cpu', weights_only=False)
        exact_stats = _compute_exact_shard_root_stats_s65o(sh, domain)
        assert exact_stats['n_roots'] == ROOTS_PER_SHARD_S65O, f'{src_pt}: expected {ROOTS_PER_SHARD_S65O}, got {exact_stats["n_roots"]}'

        orig_m = json.loads(src_meta.read_text(encoding='utf-8'))
        m = dict(orig_m)
        m['stage65m_original_meta_path'] = str(src_meta)
        m['stage65m_original_pretrunc_stats'] = dict(
            contact_root_rate=orig_m.get('contact_root_rate'),
            full_6step_hist_rate=orig_m.get('full_6step_hist_rate'),
            mode_root_counts=orig_m.get('mode_root_counts'),
        )
        m['n_roots'] = int(exact_stats['n_roots'])
        m['contact_root_rate'] = float(exact_stats['contact_root_rate'])
        m['full_6step_hist_rate'] = float(exact_stats['full_6step_hist_rate'])
        m['mode_root_counts'] = dict(exact_stats['mode_root_counts'])
        m['reused_readonly_from_stage65m'] = True
        m['recomputed_from_saved_tensors'] = True
        m['linked_path'] = str(dst_pt)

        tmp_m = dst_meta.with_name(f'{dst_meta.name}.pid{os.getpid()}.tmp')
        dump_strict_json(tmp_m, m)
        os.replace(tmp_m, dst_meta)
        metas.append(m)
    return metas


def collect_one_shard_s65o(
    domain: str,
    shard_idx: int,
    n_roots: int = ROOTS_PER_SHARD_S65O,
    n_workers: int = 16,
    overwrite: bool = False,
) -> dict:
    assert domain in SINGLE_DOMAINS_S65O
    out_pt = _shard_path_s65o(domain, shard_idx)
    out_meta = _meta_path_s65o(domain, shard_idx)
    out_pt.parent.mkdir(parents=True, exist_ok=True)

    if (not overwrite) and out_pt.exists() and out_meta.exists():
        m = json.loads(out_meta.read_text(encoding='utf-8'))
        if int(m.get('n_roots', 0)) == int(n_roots):
            print(f'[SKIP-SHARD-S65O] {domain} shard{shard_idx} already complete ({n_roots} roots)', flush=True)
            return m

    t0 = time.monotonic()
    seed_start = int(SEED_BASES_SD196K_S65O[domain]) + int(shard_idx) * 20_000
    n_eps_budget = max(256, int(n_roots // 8) + 400)
    seeds_all = list(range(seed_start, seed_start + n_eps_budget))
    w = max(1, min(int(n_workers), 32))
    chunks = [seeds_all[i::w] for i in range(w)]
    per_w_target = (int(n_roots) + w - 1) // w + 16

    all_recs = []
    static_meta = None
    tot_eps = 0
    tot_native = 0
    tot_contact = 0
    tot_full6 = 0
    mode_ep = {}
    mode_rt = {}
    extra_stats = {}

    if domain == 'pusht':
        tasks = [(ch, 'train', 8, per_w_target) for ch in chunks if ch]
        covs_all = []
        succ_all = 0
        max_rd = 0.0
        max_prd = 0.0
        with ProcessPoolExecutor(max_workers=len(tasks)) as ex:
            for part in ex.map(_worker_collect_pusht_official_wide_s65o, tasks):
                all_recs.extend(part['recs'])
                if static_meta is None and part['static_meta'] is not None:
                    static_meta = part['static_meta']
                tot_eps += part['n_eps_run']
                tot_native += part['total_native_steps']
                tot_contact += part['n_contact_roots']
                tot_full6 += part['n_full6_roots']
                for k, v in part['mode_ep_counts'].items():
                    mode_ep[k] = mode_ep.get(k, 0) + int(v)
                for k, v in part['mode_root_counts'].items():
                    mode_rt[k] = mode_rt.get(k, 0) + int(v)
                covs_all.extend(part['ep_max_covs'])
                succ_all += int(part['ep_succ_gt_095'])
                max_rd = max(max_rd, float(part['max_restore_diff']))
                max_prd = max(max_prd, float(part['max_phys_restore_diff']))
        extra_stats['pusht_official_demo_coverage'] = dict(
            source_npz=str(RAW_PUSHT_NPZ),
            train_ep_range=list(PUSHT_TRAIN_EP_RANGE_S65O),
            action_noise_std_px=0.0,
            fork_policy='100% verbatim official eps 0..179 pool for BOTH b1 and b2 (zero synthetic perturbation)',
            mean_ep_max_cov=float(np.mean(covs_all)) if covs_all else 0.0,
            ep_succ_gt_0p95_rate=float(succ_all / max(1, tot_eps)),
            max_snapshot_restore_diff=float(max_rd),
            max_snapshot_phys_restore_diff=float(max_prd),
        )
    else:
        # CausalWorld: reuse verified Stage 65m official CW expert worker (`GraspingPolicy` + `PPO2` + `contact_play`)!
        tasks = [(domain, ch, 'train', 8, True, per_w_target) for ch in chunks if ch]
        cw_fracs, cw_zs = [], []
        cw_succ, cw_lift = 0, 0
        with ProcessPoolExecutor(max_workers=len(tasks)) as ex:
            for part in ex.map(_worker_collect_wide_s65m, tasks):
                all_recs.extend(part['recs'])
                if static_meta is None and part['static_meta'] is not None:
                    static_meta = dict(part['static_meta'], domain=domain)
                tot_eps += part['n_eps_run']
                tot_native += part['total_env_native_steps']
                tot_contact += part['n_contact_roots']
                tot_full6 += part['n_full6_roots']
                for k, v in part['mode_ep_counts'].items():
                    mode_ep[k] = mode_ep.get(k, 0) + int(v)
                for k, v in part['mode_root_counts'].items():
                    mode_rt[k] = mode_rt.get(k, 0) + int(v)
                cw_fracs.extend(part['cw_ep_max_fracs'])
                cw_zs.extend(part['cw_ep_max_zs'])
                cw_succ += int(part['cw_ep_succ_gt_0p9'])
                cw_lift += int(part['cw_ep_lift_gt_0p08'])
        extra_stats['cw_expert_coverage'] = dict(
            action_mode='end_effector_positions (native 9D, skip_frame=10)',
            episode_mix=CW_EPISODE_MIX_S65M[domain],
            mean_ep_max_frac=float(np.mean(cw_fracs)) if cw_fracs else 0.0,
            ep_succ_gt_0p9_rate=float(cw_succ / max(1, tot_eps)),
            ep_lift_gt_0p08m_rate=float(cw_lift / max(1, tot_eps)),
            mean_ep_max_z_m=float(np.mean(cw_zs)) if cw_zs else 0.0,
        )

    assert len(all_recs) >= int(n_roots), f'{domain} shard{shard_idx}: collected only {len(all_recs)} < {n_roots}!'
    all_recs.sort(key=lambda r: (int(r['ep_seed']), int(r['ep_step'])))
    chosen = all_recs[:int(n_roots)]
    packed = _pack_compact_shard_s65o(chosen, static_meta)

    tmp_pt = out_pt.with_name(f'{out_pt.name}.pid{os.getpid()}.tmp')
    torch.save(packed, tmp_pt)
    os.replace(tmp_pt, out_pt)

    # Compute shard root-level statistics strictly on the FINAL saved `chosen` roots (not pre-truncation `all_recs`)!
    exact_stats = _compute_exact_shard_root_stats_s65o(packed, domain)
    chosen_contact_rate = exact_stats['contact_root_rate']
    chosen_full6_rate = exact_stats['full_6step_hist_rate']
    chosen_mode_rt = exact_stats['mode_root_counts']

    phys_arr = packed['phys_params'].numpy()
    is_nom = (
        (np.abs(phys_arr[:, 0] - 1.0) < 1e-6)
        & (np.abs(phys_arr[:, 1] - 1.0) < 1e-6)
        & (np.abs(phys_arr[:, 2] - 1.0) < 1e-6)
        & (np.abs(phys_arr[:, 3]) < 1e-6)
    )
    meta = dict(
        domain=domain,
        shard_idx=int(shard_idx),
        split_name=f'sd196k_sh{int(shard_idx)}',
        split_regime='train',
        out_path=str(out_pt),
        file_sha256=_file_sha256(out_pt),
        n_roots=int(len(chosen)),
        n_candidates_collected_before_trunc=int(len(all_recs)),
        hist_steps=int(HIST_STEPS_6_S65M),
        hist_frames=int(HIST_FRAMES_6_S65M),
        seed_start=int(seed_start),
        seed_max_used=int(packed['ep_seed'].max().item()),
        n_source_episodes_with_roots=int(len(set(packed['ep_seed'].tolist()))),
        n_episodes_simulated=int(tot_eps),
        total_env_native_steps_executed=int(tot_native),
        contact_root_rate=chosen_contact_rate,
        full_6step_hist_rate=chosen_full6_rate,
        nominal_fraction=float(is_nom.mean()),
        phys_min=phys_arr.min(axis=0).tolist(),
        phys_max=phys_arr.max(axis=0).tolist(),
        mode_episode_counts=mode_ep,
        mode_root_counts=chosen_mode_rt,
        size_mb=float(out_pt.stat().st_size / (1024 * 1024)),
        wall_sec=float(time.monotonic() - t0),
        reused_readonly_from_stage65m=False,
        **extra_stats,
    )
    tmp_m = out_meta.with_name(f'{out_meta.name}.pid{os.getpid()}.tmp')
    dump_strict_json(tmp_m, meta)
    os.replace(tmp_m, out_meta)
    print(
        f'[SHARD-S65O] {domain:13s} sh{shard_idx:02d} | roots={meta["n_roots"]} | '
        f'contact={meta["contact_root_rate"]*100:4.1f}% | hist6={meta["full_6step_hist_rate"]*100:5.1f}% | '
        f'nom={meta["nominal_fraction"]*100:4.1f}% | {meta["size_mb"]:5.1f}MB ({meta["wall_sec"]:.1f}s)',
        flush=True,
    )
    return meta


def collect_domain_sd196k_s65o(domain: str, n_workers: int = 16, overwrite: bool = False) -> dict:
    assert domain in SINGLE_DOMAINS_S65O
    metas = []
    if domain in CW_DOMAINS_S65O:
        metas.extend(ensure_cw_stage65m_symlinks(domain))
        start_sh = 8
    else:
        start_sh = 0
    for sh_i in range(start_sh, SHARDS_SD196K_PER_DOM_S65O):
        metas.append(collect_one_shard_s65o(domain, sh_i, n_roots=ROOTS_PER_SHARD_S65O, n_workers=n_workers, overwrite=overwrite))
    tot_roots = sum(int(m['n_roots']) for m in metas)
    assert tot_roots == TOTAL_SD196K_ROOTS_PER_DOM, f'{domain}: expected {TOTAL_SD196K_ROOTS_PER_DOM}, got {tot_roots}'
    summary = dict(
        domain=domain,
        n_shards=len(metas),
        total_roots=tot_roots,
        mean_contact_root_rate=float(np.mean([m['contact_root_rate'] for m in metas])),
        mean_full_6step_hist_rate=float(np.mean([m['full_6step_hist_rate'] for m in metas])),
        mean_nominal_fraction=float(np.mean([m['nominal_fraction'] for m in metas])),
        shards=metas,
    )
    dom_man = DATA_S65O / f'manifest_{domain}_sd196k_s65o.json'
    tmp_d = dom_man.with_name(f'{dom_man.name}.pid{os.getpid()}.tmp')
    dump_strict_json(tmp_d, summary)
    os.replace(tmp_d, dom_man)
    return summary


def write_full_dataset_manifest_s65o() -> dict:
    dom_summaries = {}
    for dom in SINGLE_DOMAINS_S65O:
        p = DATA_S65O / f'manifest_{dom}_sd196k_s65o.json'
        if p.exists():
            dom_summaries[dom] = json.loads(p.read_text(encoding='utf-8'))
    full_man = dict(
        created_at=time.strftime('%Y-%m-%d %H:%M:%S +08'),
        target_roots_per_domain=TOTAL_SD196K_ROOTS_PER_DOM,
        target_formula='60% of Stage 65m wide-5x 327,680 roots = 196,608 roots/domain (= 3x old 1x 65,536)',
        wide_physics_spec=WIDE_PHYSICS_SPEC_S65M,
        pusht_official_spec=PUSHT_EPISODE_MIX_S65O,
        cw_official_spec=dict(action_mode='end_effector_positions (native 9D, skip_frame=10)', mix=CW_EPISODE_MIX_S65M),
        domains=dom_summaries,
    )
    out_p = DATA_S65O / 'dataset_manifest_s65o.json'
    tmp_p = out_p.with_name(f'{out_p.name}.pid{os.getpid()}.tmp')
    dump_strict_json(tmp_p, full_man)
    os.replace(tmp_p, out_p)
    return full_man


def _assert_hist_zeroing_all_tensors_s65o(packed: dict, tag: str) -> dict:
    """Assert leading `hist_valid == 0` slots are strictly 0.0 across ALL THREE tensors
    (`ent_hist`, `pro_hist`, AND `act_hist_raw`) on EVERY root in `packed` (ZERO frame duplication!)."""
    hv = packed['hist_valid']
    eh = packed['ent_hist']
    ph = packed['pro_hist']
    ah = packed['act_hist_raw']
    n_roots = int(hv.shape[0])
    n_invalid_slots_checked = 0
    for i in range(n_roots):
        # hist_valid must be monotonic non-decreasing (leading zeros, trailing ones, at least 1 valid)
        row_v = [int(hv[i, f].item()) for f in range(HIST_FRAMES_6_S65M)]
        assert row_v[-1] == 1, f'{tag} root {i}: last frame hist_valid!=1 ({row_v})'
        seen_one = False
        for f, vf in enumerate(row_v):
            if vf == 1:
                seen_one = True
            else:
                assert not seen_one, f'{tag} root {i}: non-contiguous hist_valid={row_v}'
                assert float(eh[i, f].abs().max().item()) == 0.0, f'{tag} root {i} frame {f}: non-zero ent_hist'
                assert float(ph[i, f].abs().max().item()) == 0.0, f'{tag} root {i} frame {f}: non-zero pro_hist'
                if f < HIST_STEPS_6_S65M:
                    assert float(ah[i, f].abs().max().item()) == 0.0, f'{tag} root {i} trans {f}: non-zero act_hist_raw'
                n_invalid_slots_checked += 1
    assert 'gt_contact_fut' in packed and packed['gt_contact_fut'].dtype == torch.uint8
    assert packed['ent_hist'].dtype == torch.float32 and packed['pro_hist'].dtype == torch.float32
    return dict(n_roots_checked=n_roots, n_invalid_slots_checked=n_invalid_slots_checked)


def verify_collector_s65o() -> dict:
    """Comprehensive pilot verification covering PushT + ALL 3 CausalWorld domains (`cw_pushing`, `cw_picking`, `cw_stacking2`):
    1. PushT: 100% raw official action parity (`act_hist_raw` & `b0` match `ac_all` to 0.0 in float32; BOTH `b1` & `b2` exist
       verbatim in train-only `eps 0..179` official pool; `0 <= demo_ei < 180`), bit-exact snapshot/restore of BOTH live
       kinematics (`readback_live_sim_state`) AND wide physics (`readback_physics`: mass/moment/block_fric/agent_fric).
    2. All 3 CW domains: all 3 modes (`official_grasping`, `official_ppo2_replay`, `contact_play`) >= 1 episode each,
       verified Stage 65m symlinks (shards 0..7), schema parity with Stage 65m (`gt_contact_fut`, float32 state tensors).
    3. All 4 domains: strict leading `hist_valid==0` zeroing across ALL THREE tensors (`ent_hist`, `pro_hist`, `act_hist_raw`)."""
    t0 = time.monotonic()
    pilot_dir = DATA_S65O / 'pilot_verify'
    pilot_dir.mkdir(parents=True, exist_ok=True)

    # 1. PushT pilot with full action-provenance & physics-restore verification
    p_res = _worker_collect_pusht_official_wide_s65o(
        (list(range(SEED_BASES_SD196K_S65O['pilot'], SEED_BASES_SD196K_S65O['pilot'] + 32)), 'train', 8, 128, True)
    )
    assert len(p_res['recs']) >= 64, f'PushT pilot too few roots: {len(p_res["recs"])}'
    assert p_res['max_restore_diff'] == 0.0
    assert p_res['max_phys_restore_diff'] == 0.0
    assert p_res['n_phys_restore_checks'] >= 10 and p_res['n_non_nominal_phys_restore_checks'] >= 5

    # Independently reload official raw PushT NPZ (eps 0..179 ONLY) and verify EVERY pilot root's actions!
    z = np.load(RAW_PUSHT_NPZ)
    ac_all = z['action']
    ee_all = z['episode_ends']
    lo_e, hi_e = PUSHT_TRAIN_EP_RANGE_S65O
    pool_ref = []
    for ei in range(lo_e, hi_e):
        s0_e = 0 if ei == 0 else int(ee_all[ei - 1])
        s1_e = int(ee_all[ei])
        for t in range(s0_e, s1_e - BLOCK_STEPS_S59, 5):
            pool_ref.append(np.clip(ac_all[t:t + BLOCK_STEPS_S59] / 256.0 - 1.0, -1.0, 1.0).astype(np.float32))
    pool_ref = np.stack(pool_ref, axis=0)

    max_hist_act_err = 0.0
    max_b0_act_err = 0.0
    max_b1_pool_err = 0.0
    max_b2_pool_err = 0.0
    max_tail_match_err = 0.0
    assert len(p_res['provenance_log']) == len(p_res['recs'])
    for r, pv in zip(p_res['recs'], p_res['provenance_log']):
        assert lo_e <= pv['demo_ei'] < hi_e, f'PushT split violation: demo_ei={pv["demo_ei"]}'
        s0_r, off_r, cb = pv['s0'], pv['off_native'], pv['cur_b']
        # Check every valid historical action block against raw official ac_all
        hv_r = r['hist_valid']
        ah_r = r['act_hist_raw']
        n_valid_frames = int(hv_r.sum())
        n_valid_acts = n_valid_frames - 1
        off_a = HIST_STEPS_6_S65M - n_valid_acts
        for k in range(n_valid_acts):
            b_idx = cb - n_valid_acts + k
            t0_blk = s0_r + off_r + b_idx * BLOCK_STEPS_S59
            expected_blk = np.clip(ac_all[t0_blk:t0_blk + BLOCK_STEPS_S59] / 256.0 - 1.0, -1.0, 1.0).astype(np.float32)
            max_hist_act_err = max(max_hist_act_err, float(np.max(np.abs(ah_r[off_a + k] - expected_blk))))
        # Check b0 future 5 blocks against raw official ac_all
        t_root_abs = s0_r + off_r + cb * BLOCK_STEPS_S59
        expected_b0 = np.clip(
            ac_all[t_root_abs:t_root_abs + 5 * BLOCK_STEPS_S59] / 256.0 - 1.0, -1.0, 1.0,
        ).reshape(5, BLOCK_STEPS_S59, 2).astype(np.float32)
        max_b0_act_err = max(max_b0_act_err, float(np.max(np.abs(r['a_raw_seq'][0] - expected_b0))))
        # Check BOTH b1 and b2 block-0 exist verbatim in train-only pool_ref & share blocks 1..4 with b0!
        max_b1_pool_err = max(max_b1_pool_err, float(np.max(np.abs(r['a_raw_seq'][1, 0] - pool_ref[pv['fork_idx1']]))))
        max_b2_pool_err = max(max_b2_pool_err, float(np.max(np.abs(r['a_raw_seq'][2, 0] - pool_ref[pv['fork_idx2']]))))
        max_tail_match_err = max(
            max_tail_match_err,
            float(np.max(np.abs(r['a_raw_seq'][1, 1:] - r['a_raw_seq'][0, 1:]))),
            float(np.max(np.abs(r['a_raw_seq'][2, 1:] - r['a_raw_seq'][0, 1:]))),
        )
    assert max_hist_act_err == 0.0, f'PushT historical action drift: {max_hist_act_err}'
    assert max_b0_act_err == 0.0, f'PushT b0 action drift: {max_b0_act_err}'
    assert max_b1_pool_err == 0.0, f'PushT b1 pool mismatch: {max_b1_pool_err}'
    assert max_b2_pool_err == 0.0, f'PushT b2 pool mismatch: {max_b2_pool_err}'
    assert max_tail_match_err == 0.0, f'PushT sibling tail mismatch: {max_tail_match_err}'

    p_packed = _pack_compact_shard_s65o(p_res['recs'], p_res['static_meta'])
    p_hist_chk = _assert_hist_zeroing_all_tensors_s65o(p_packed, 'pusht_pilot')
    assert float(p_packed['phys_params'][:, 0].max().item()) > 1.5

    # 2. ALL 3 CW domains in parallel (28 contiguous pilot episodes/domain -> guarantees all 3 modes >= 1 ep!)
    # Also rebuild & strictly verify ALL 24 reused Stage 65m CW shards (`0..7` x 3 domains):
    # independent corrected `.meta.json` (Stage 65m untouched), mode count sum == 8,192, exact tensor stat parity,
    # AND vectorized 3-tensor leading-zero history assertion across all 24 x 8,192 reused roots!
    cw_links = {}
    cw_reused_verified = {}
    for d in CW_DOMAINS_S65O:
        metas_d = ensure_cw_stage65m_symlinks(d)
        cw_links[d] = len(metas_d)
        n_sh_ok = 0
        tot_reused_invalid_slots = 0
        for sh_i in range(8):
            dst_pt = _shard_path_s65o(d, sh_i)
            dst_meta = _meta_path_s65o(d, sh_i)
            assert dst_pt.is_symlink() and not dst_meta.is_symlink(), f'{d} sh{sh_i}: expected pt symlink + independent meta file'
            m_disk = json.loads(dst_meta.read_text(encoding='utf-8'))
            sh_disk = torch.load(dst_pt, map_location='cpu', weights_only=False)
            recomp = _compute_exact_shard_root_stats_s65o(sh_disk, d)
            assert int(m_disk['n_roots']) == ROOTS_PER_SHARD_S65O == recomp['n_roots']
            assert sum(int(v) for v in m_disk['mode_root_counts'].values()) == ROOTS_PER_SHARD_S65O
            assert m_disk['mode_root_counts'] == recomp['mode_root_counts'], f'{d} sh{sh_i}: mode counts mismatch'
            assert abs(float(m_disk['contact_root_rate']) - recomp['contact_root_rate']) < 1e-12
            assert abs(float(m_disk['full_6step_hist_rate']) - recomp['full_6step_hist_rate']) < 1e-12
            # Vectorized 3-tensor leading-zero check on every invalid history slot in this reused 8,192-root shard
            hv_s = sh_disk['hist_valid']
            inv_f = (hv_s == 0)
            n_inv = int(inv_f.sum().item())
            if n_inv > 0:
                assert float(sh_disk['ent_hist'][inv_f].abs().max().item()) == 0.0
                assert float(sh_disk['pro_hist'][inv_f].abs().max().item()) == 0.0
                inv_a = inv_f[:, :HIST_STEPS_6_S65M]
                if bool(inv_a.any().item()):
                    assert float(sh_disk['act_hist_raw'][inv_a].abs().max().item()) == 0.0
            tot_reused_invalid_slots += n_inv
            n_sh_ok += 1
        cw_reused_verified[d] = dict(
            n_reused_shards_verified=n_sh_ok,
            roots_per_shard=ROOTS_PER_SHARD_S65O,
            all_mode_sums_equal_8192=True,
            all_contact_and_hist6_rates_match_tensors=True,
            total_invalid_hist_slots_zero_verified=tot_reused_invalid_slots,
        )
    cw_tasks = [
        (
            dom,
            list(range(SEED_BASES_SD196K_S65O['pilot'] + 1000 + 200 * di, SEED_BASES_SD196K_S65O['pilot'] + 1000 + 200 * di + 28)),
            'train',
            4,
            True,
            0,  # run all 28 contiguous pilot episodes to genuinely cover all 3 modes
        )
        for di, dom in enumerate(CW_DOMAINS_S65O)
    ]
    cw_pilots = {}
    with ProcessPoolExecutor(max_workers=len(cw_tasks)) as ex:
        cw_results = list(ex.map(_worker_collect_wide_s65m, cw_tasks))
    for dom, c_res in zip(CW_DOMAINS_S65O, cw_results):
        assert len(c_res['recs']) >= 32, f'{dom} pilot too few roots: {len(c_res["recs"])}'
        for req_mode in ('official_grasping', 'official_ppo2_replay', 'contact_play'):
            assert int(c_res['mode_ep_counts'][req_mode]) >= 1, (
                f'{dom} pilot missing required mode {req_mode}: {c_res["mode_ep_counts"]}'
            )
        c_meta = dict(c_res['static_meta'], domain=dom)
        c_packed = _pack_compact_shard_s65o(c_res['recs'], c_meta)
        c_hist_chk = _assert_hist_zeroing_all_tensors_s65o(c_packed, f'{dom}_pilot')
        is_obj_c = c_packed['role'][:, 0] > 0.5
        is_ee_c = c_packed['role'][:, 1] > 0.5
        gtc_c = (c_packed['gt_contact_fut'][:, :, :, is_obj_c][:, :, :, :, is_ee_c] > 0) & (c_packed['valid_step_fut'][:, :, :, None, None] > 0)
        cw_pilots[dom] = dict(
            n_roots=int(len(c_res['recs'])),
            n_eps_run=int(c_res['n_eps_run']),
            contact_rate=float(gtc_c.flatten(1).any(dim=1).float().mean().item()),
            full6_hist_rate=float((c_packed['hist_valid'].sum(dim=1) == HIST_FRAMES_6_S65M).float().mean().item()),
            mean_ep_max_frac=float(np.mean(c_res['cw_ep_max_fracs'])) if c_res['cw_ep_max_fracs'] else 0.0,
            lift_gt_0p08m_rate=float(c_res['cw_ep_lift_gt_0p08'] / max(1, c_res['n_eps_run'])),
            mode_ep_counts=c_res['mode_ep_counts'],
            hist_zeroing_check=c_hist_chk,
        )

    is_obj_p = p_packed['role'][:, 0] > 0.5
    is_ee_p = p_packed['role'][:, 1] > 0.5
    gtc_p = (p_packed['gt_contact_fut'][:, :, :, is_obj_p][:, :, :, :, is_ee_p] > 0) & (p_packed['valid_step_fut'][:, :, :, None, None] > 0)

    ver = dict(
        all_passed=True,
        pusht_pilot=dict(
            n_roots=len(p_res['recs']),
            n_eps_run=int(p_res['n_eps_run']),
            contact_rate=float(gtc_p.flatten(1).any(dim=1).float().mean().item()),
            full6_hist_rate=float((p_packed['hist_valid'].sum(dim=1) == HIST_FRAMES_6_S65M).float().mean().item()),
            mean_ep_max_cov=float(np.mean(p_res['ep_max_covs'])) if p_res['ep_max_covs'] else 0.0,
            max_restore_diff=float(p_res['max_restore_diff']),
            max_phys_restore_diff=float(p_res['max_phys_restore_diff']),
            n_phys_restore_checks=int(p_res['n_phys_restore_checks']),
            n_non_nominal_phys_restore_checks=int(p_res['n_non_nominal_phys_restore_checks']),
            max_hist_act_err=float(max_hist_act_err),
            max_b0_act_err=float(max_b0_act_err),
            max_b1_pool_err=float(max_b1_pool_err),
            max_b2_pool_err=float(max_b2_pool_err),
            max_tail_match_err=float(max_tail_match_err),
            hist_zeroing_check=p_hist_chk,
            phys_min=p_packed['phys_params'].min(dim=0).values.tolist(),
            phys_max=p_packed['phys_params'].max(dim=0).values.tolist(),
            mode_ep_counts=p_res['mode_ep_counts'],
        ),
        cw_pilots=cw_pilots,
        cw_stage65m_symlinks_verified=cw_links,
        cw_reused_shards_recomputed_verified=cw_reused_verified,
        source_sha256={
            'whatif/stage65o_t4_ablate_sd_ctrl/__init__.py': _file_sha256(ROOT / 'whatif/stage65o_t4_ablate_sd_ctrl/__init__.py'),
            'whatif/stage65o_t4_ablate_sd_ctrl/py310_worker_s65o.py': _file_sha256(ROOT / 'whatif/stage65o_t4_ablate_sd_ctrl/py310_worker_s65o.py'),
            'whatif/stage65o_t4_ablate_sd_ctrl/collect_sd196k_s65o.py': _file_sha256(ROOT / 'whatif/stage65o_t4_ablate_sd_ctrl/collect_sd196k_s65o.py'),
        },
        wall_sec=float(time.monotonic() - t0),
    )
    dump_strict_json(RES_S65O / 'verify_data_s65o.json', ver)
    print(
        f'[VERIFY-DATA-S65O] ALL PASSED ({ver["wall_sec"]:.1f}s) | PushT contact={ver["pusht_pilot"]["contact_rate"]*100:.1f}% '
        f'hist6={ver["pusht_pilot"]["full6_hist_rate"]*100:.1f}% restore_diff={ver["pusht_pilot"]["max_restore_diff"]} '
        f'phys_restore_diff={ver["pusht_pilot"]["max_phys_restore_diff"]} act_err={ver["pusht_pilot"]["max_hist_act_err"]} | '
        f'CW3 modes={ {d: v["mode_ep_counts"] for d, v in cw_pilots.items()} }',
        flush=True,
    )
    return ver


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['verify', 'collect', 'manifest'], required=True)
    ap.add_argument('--domain', default=None)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()
    if args.mode == 'verify':
        verify_collector_s65o()
    elif args.mode == 'collect':
        assert args.domain in SINGLE_DOMAINS_S65O, f'Specify --domain in {SINGLE_DOMAINS_S65O}'
        collect_domain_sd196k_s65o(args.domain, n_workers=args.workers, overwrite=args.overwrite)
        write_full_dataset_manifest_s65o()
    else:
        write_full_dataset_manifest_s65o()


if __name__ == '__main__':
    main()
