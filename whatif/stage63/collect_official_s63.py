"""Stage 63 Official-Dataset 8,192 / 256 Unified 3-Branch (`Block-1 Fork + Shared Continuation`) Collector.

Matches Fork-JEPA (`arXiv:2611.28350` Alg. S2) & CF-JEPA (`8,192` training episodes/domain) data protocol:
  - `pusht`: 100% official Diffusion Policy `pusht_cchi_v7_replay.zarr` (`https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip`),
    replayed frame-by-frame to `< 3e-4 px` with Stage 62 wall-free `agent <-> block` contact hook (`180` train eps -> 8,192 roots;
    `13` val eps -> 256 roots; `13` test eps -> 256 roots; ZERO episode overlap!).
  - `ogbench_single` (`cube-single-play-v0`) & `ogbench_double` (`cube-double-play-v0`): 100% official OGBench `.npz` datasets
    with exact MuJoCo `set_state(qpos, qvel)` restoration (`*-play-v0.npz` -> 8,192 train roots; `*-play-v0-val.npz` split 50/50 by
    episode -> 256 val / 256 test roots; ZERO episode overlap!).
  - `fetch_push`, `fetch_slide`, `cw_pushing`, `cw_picking`, `cw_stacking2`: official simulators (`FetchPushDense-v4`, `FetchSlideDense-v4`,
    `CausalWorld(skip_frame=10)`) driven by mixed task-directed + exploratory manipulation policies (65% noisy closed-loop expert + 35%
    contact play) on strictly disjoint seed ranges (`6500000+` train, `7500000+` val, `7900000+` test; 8,192 / 256 / 256 roots).
  - EVERY domain uses exact `K=3` branches (`b0`: logged trajectory, `b1/b2`: block-1 intervention + bit-identical shared continuation
    on Blocks 2..5, `H=5`, `frameskip=5`).
"""
import argparse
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
    HIST_LEN,
    MAX_OBS_DIM,
    OFFICIAL_DOMAINS_S54,
    PY310_PYTHON,
    _recv_ipc,
    _send_ipc,
    pad_obs_raw,
)
from whatif.stage57.collect_official_s57 import (
    HORIZON_S57,
    _isotropic_fork_block_s57,
)
from whatif.stage57.official_envs_s57 import (
    ACT_DIM_NODE_S57,
    BLOCK_STEPS_S57,
    N_SLOTS_S57,
    PROPRIO_DIM_S57,
    STATE_DIM_S57,
    block_raw_to_pure_graph_node_action,
    pad_act_block_s57,
)
from whatif.stage59.collect_official_s59 import _sample_action_block_s59, _sample_block_seq_s59
from whatif.stage59.official_envs_s59 import BLOCK_STEPS_S59, OFFICIAL_SPEC_S59
from whatif.stage60.collect_expert_subgoals_s60 import _cw_expert_action, _fetch_expert_action
from whatif.stage62.official_rewards_s62 import OfficialEnvS62, dump_strict_json

DATA_S63 = ROOT / 'data/stage63'
RAW_PUSHT_NPZ = ROOT / 'data/official_raw/pusht/pusht_official_states_actions.npz'
RAW_OGB_DIR = ROOT / 'data/official_raw/ogbench'
RES_S63 = ROOT / 'results/stage63'

HORIZON_S63 = 5
N_BRANCHES_S63 = 3
SPLIT_COUNTS_S63 = {'train': 8192, 'val': 256, 'test': 256}
SIM_SEED_BASES_S63 = {'train': 6500000, 'val': 7500000, 'test': 7900000}


class OfficialEnvS63(OfficialEnvS62):
    """Stage 63 Official Env: launches `official_py310_worker_s63` (exact PushT replay + wall-free contact hook)
    and supports direct MuJoCo `ogb_set_state(qpos, qvel)` for official OGBench `.npz` replay."""

    def __init__(self, domain, frameskip=BLOCK_STEPS_S59):
        super().__init__(domain, frameskip=frameskip)
        if self._proc is not None:
            self.close()
            env_vars = dict(
                os.environ,
                PYTHONPATH=f"{ROOT / 'work/stage7/upstream/pusht'}{os.pathsep}{ROOT}",
                OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                SDL_VIDEODRIVER='dummy', PYGAME_HIDE_SUPPORT_PROMPT='1',
            )
            self._proc = subprocess.Popen(
                [PY310_PYTHON, '-u', '-m', 'whatif.stage63.official_py310_worker_s63'],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                env=env_vars, cwd=str(ROOT),
            )

    def pusht_set_state(self, state_5d):
        assert self.domain == 'pusht'
        _send_ipc(self._proc, ('pusht_set_state', np.asarray(state_5d, dtype=np.float32)))
        res = _recv_ipc(self._proc)
        flat_o = np.asarray(res['obs'], dtype=np.float32)
        ent = {
            k: (int(res[k]) if k == 'n_targets' else np.asarray(res[k], dtype=np.float32))
            for k in ('x', 'proprio', 'role', 'geom', 'parts', 'part_mask', 'ctrl_mask', 'goal_blocks', 'n_targets', 'goal')
        }
        self._last_obs = flat_o
        self._last_ent = ent
        return flat_o, ent

    def pusht_step_native1(self, a_env_2d):
        assert self.domain == 'pusht'
        _send_ipc(self._proc, ('pusht_step_native1', np.asarray(a_env_2d, dtype=np.float32)))
        res = _recv_ipc(self._proc)
        flat_o = np.asarray(res['obs'], dtype=np.float32)
        ent = {
            k: (int(res[k]) if k == 'n_targets' else np.asarray(res[k], dtype=np.float32))
            for k in ('x', 'proprio', 'role', 'geom', 'parts', 'part_mask', 'ctrl_mask', 'goal_blocks', 'n_targets', 'goal')
        }
        self._last_obs = flat_o
        self._last_ent = ent
        return flat_o, ent, bool(res['done'])

    def ogb_set_state_and_pack(self, qpos, qvel):
        assert self.domain in ('ogbench_single', 'ogbench_double')
        self._env.unwrapped.set_state(np.asarray(qpos, dtype=np.float64), np.asarray(qvel, dtype=np.float64))
        o_v = np.asarray(self._env.unwrapped.compute_observation(), dtype=np.float32)
        flat_o = np.concatenate([o_v, self._last_goal]).astype(np.float32)
        ent = self._ogb_to_graph(o_v, self._last_goal)
        self._last_obs = flat_o
        self._last_ent = ent
        return flat_o, ent

    def ogb_warmup_to_frame(self, qpos_prev, qvel_prev, act_prev):
        """Restore `idx-1` and execute 1 official MuJoCo step so `ctrl` & `cfrc_ext` (`gripper_contact`) are exact."""
        assert self.domain in ('ogbench_single', 'ogbench_double')
        # Reset wrapper step counters cleanly for each replayed official episode anchor!
        cur = self._env
        while cur is not None:
            if hasattr(cur, '_elapsed_steps'):
                cur._elapsed_steps = 0
            cur = getattr(cur, 'env', None)
        self.step_count = 0
        u = self._env.unwrapped
        u._reset_next_step = False
        u._success = False
        u.set_state(np.asarray(qpos_prev, dtype=np.float64), np.asarray(qvel_prev, dtype=np.float64))
        o_v, _, term, trunc, _ = u.step(np.clip(np.asarray(act_prev, dtype=np.float32), -1.0, 1.0))
        # Reset elapsed steps once more after warmup step so the full 10-hist + 75-fork rollout fits inside TimeLimit
        cur = self._env
        while cur is not None:
            if hasattr(cur, '_elapsed_steps'):
                cur._elapsed_steps = 0
            cur = getattr(cur, 'env', None)
        self.step_count = 0
        o_v = np.asarray(o_v, dtype=np.float32)
        flat_o = np.concatenate([o_v, self._last_goal]).astype(np.float32)
        ent = self._ogb_to_graph(o_v, self._last_goal)
        self._last_obs = flat_o
        self._last_ent = ent
        return flat_o, ent, bool(term or trunc)


def _pack_record_s63(
    domain, obs_h3, ent_h3, pro_h3, a_hist_2blk, a_seqs_3x5,
    obs_fut, ent_fut, pro_fut, rew_fut, exec_len_fut, valid_step_fut, gt_c_fut,
    ent_cur, ep_seed, ep_step,
):
    dom_id = DOMAIN_TO_ID[domain]
    adim = int(OFFICIAL_SPEC_S59[domain]['act_dim'])
    obs_dim = int(OFFICIAL_SPEC_S59[domain]['obs_dim'])

    obs_hist_pad = np.zeros((HIST_LEN, MAX_OBS_DIM), dtype=np.float32)
    for i in range(HIST_LEN):
        obs_hist_pad[i, :len(obs_h3[i])] = obs_h3[i]
    obs_mask = np.zeros((MAX_OBS_DIM,), dtype=np.float32)
    obs_mask[:obs_dim] = 1.0

    a_hist_raw_pad, act_blk_mask = pad_act_block_s57(a_hist_2blk, adim, flat=False)
    if act_blk_mask.ndim == 3:
        act_blk_mask = act_blk_mask[0]
    a_hist_node = block_raw_to_pure_graph_node_action(domain, a_hist_2blk)
    a_raw_pad, _ = pad_act_block_s57(a_seqs_3x5, adim, flat=False)
    a_node_seq = block_raw_to_pure_graph_node_action(domain, a_seqs_3x5)

    return dict(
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
    )


def _sample_block1_forks(a0_blk, pool_blocks, rng, domain):
    """Generate two distinct realistic Block-1 interventions `(a1_blk, a2_blk)` for `b1` & `b2`.

    - `b1`: smooth correlated directional/isotropic perturbation around logged `a0_blk` (fine causal contrast).
    - `b2`: independent alternative block drawn from real dataset pool (PushT/OGBench) or domain support (large contrast).
    """
    a1 = _isotropic_fork_block_s57(a0_blk, rng)
    if float(np.abs(a1 - a0_blk).max()) < 0.12:
        a1 = np.clip(a0_blk + rng.choice([-1.0, 1.0]) * rng.uniform(0.25, 0.65, size=a0_blk.shape), -1.0, 1.0).astype(np.float32)

    if pool_blocks is not None and len(pool_blocks) > 0:
        for _ in range(8):
            cand = pool_blocks[int(rng.integers(0, len(pool_blocks)))].copy()
            if float(np.abs(cand - a0_blk).mean()) > 0.10 and float(np.abs(cand - a1).mean()) > 0.08:
                return a1.astype(np.float32), cand.astype(np.float32)
        return a1.astype(np.float32), cand.astype(np.float32)

    # Fallback: smooth random-walk alternative block inside [-1, 1]
    adim = a0_blk.shape[-1]
    a2 = np.zeros_like(a0_blk, dtype=np.float32)
    cur = rng.uniform(-0.9, 0.9, size=(adim,)).astype(np.float32)
    for s in range(a0_blk.shape[0]):
        cur = np.clip(0.85 * cur + rng.normal(0.0, 0.20, size=(adim,)), -1.0, 1.0).astype(np.float32)
        a2[s] = cur
    return a1.astype(np.float32), a2.astype(np.float32)


def _worker_pusht_official(args):
    ep_indices, split, stride, seed_offset = args
    z = np.load(RAW_PUSHT_NPZ)
    st_all = z['state']
    ac_all = z['action']
    ee_all = z['episode_ends']

    # Build split-only pool of real official 5-step action blocks for `b2` (ZERO cross-split leakage!)
    split_ep_ranges = {'train': (0, 180), 'val': (180, 193), 'test': (193, 206)}
    lo_e, hi_e = split_ep_ranges[split]
    pool_blks = []
    for ei in range(lo_e, hi_e):
        s0 = 0 if ei == 0 else int(ee_all[ei - 1])
        s1 = int(ee_all[ei])
        for t in range(s0, s1 - BLOCK_STEPS_S59, 5):
            a_n = np.clip(ac_all[t:t + BLOCK_STEPS_S59] / 256.0 - 1.0, -1.0, 1.0).astype(np.float32)
            pool_blks.append(a_n)
    pool_blks = np.stack(pool_blks, axis=0)

    env = OfficialEnvS63('pusht', frameskip=BLOCK_STEPS_S59)
    recs = []
    try:
        for ei in ep_indices:
            env.reset(seed=0)
            rng = np.random.default_rng(int(seed_offset) + int(ei) * 997 + 17)
            s0 = 0 if ei == 0 else int(ee_all[ei - 1])
            s1 = int(ee_all[ei])
            ep_len = s1 - s0
            if ep_len < 36:
                continue

            o0, e0 = env.pusht_set_state(st_all[s0])
            obs_buf = [o0]
            ent_buf = [e0]
            # Step frame-by-frame along the official episode so live Pymunk velocities are 100% exact!
            for rel_t in range(0, ep_len - 25):
                if rel_t >= 10 and ((rel_t - 10) % stride == 0):
                    # History: t-10, t-5, t; history actions: [t-10:t-5], [t-5:t]
                    o_h3 = [obs_buf[rel_t - 10], obs_buf[rel_t - 5], obs_buf[rel_t]]
                    e_h3 = [ent_buf[rel_t - 10]['x'], ent_buf[rel_t - 5]['x'], ent_buf[rel_t]['x']]
                    p_h3 = [ent_buf[rel_t - 10]['proprio'], ent_buf[rel_t - 5]['proprio'], ent_buf[rel_t]['proprio']]
                    a_h0 = np.clip(ac_all[s0 + rel_t - 10:s0 + rel_t - 5] / 256.0 - 1.0, -1.0, 1.0).astype(np.float32)
                    a_h1 = np.clip(ac_all[s0 + rel_t - 5:s0 + rel_t] / 256.0 - 1.0, -1.0, 1.0).astype(np.float32)
                    a_hist_2blk = np.stack([a_h0, a_h1], axis=0)

                    # Future logged 5 blocks: [t:t+5, ..., t+20:t+25]
                    a_f0 = np.clip(ac_all[s0 + rel_t:s0 + rel_t + 25] / 256.0 - 1.0, -1.0, 1.0).reshape(5, 5, 2).astype(np.float32)
                    a1_blk0, a2_blk0 = _sample_block1_forks(a_f0[0], pool_blks, rng, 'pusht')
                    a_f1 = a_f0.copy()
                    a_f1[0] = a1_blk0
                    a_f2 = a_f0.copy()
                    a_f2[0] = a2_blk0
                    a_seqs = np.stack([a_f0, a_f1, a_f2], axis=0)

                    obs_fut, ent_fut, pro_fut, rew_fut, _, _, exl_fut, val_fut, gtc_fut = env.rollout_fork_trajectories(a_seqs)
                    if float(val_fut[:, 0].min()) >= 0.5:
                        recs.append(_pack_record_s63(
                            'pusht', o_h3, e_h3, p_h3, a_hist_2blk, a_seqs,
                            obs_fut, ent_fut, pro_fut, rew_fut, exl_fut, val_fut, gtc_fut,
                            ent_buf[rel_t], ep_seed=int(ei), ep_step=int(rel_t),
                        ))

                o_nxt, e_nxt, done_n = env.pusht_step_native1(ac_all[s0 + rel_t])
                obs_buf.append(o_nxt)
                ent_buf.append(e_nxt)
                if done_n:
                    break
    finally:
        env.close()
    return recs


def _worker_ogbench_official(args):
    domain, npz_path, ep_indices, roots_per_ep, split_ep_lo, split_ep_hi, seed_offset, ep_seed_base = args
    z = np.load(npz_path)
    acts_all = z['actions'].astype(np.float32)
    qpos_all = z['qpos']
    qvel_all = z['qvel']
    terms_all = z['terminals']
    ep_ends = np.where(terms_all > 0.5)[0] + 1
    ep_starts = np.r_[0, ep_ends[:-1]]

    # Build split-only pool of real official 5-step action blocks for `b2`
    rng_pool = np.random.default_rng(int(seed_offset) + 7777)
    pool_blks = []
    cand_pool_eps = list(range(split_ep_lo, min(split_ep_hi, len(ep_starts))))
    for _ in range(min(4096, len(cand_pool_eps) * 8)):
        ei = cand_pool_eps[int(rng_pool.integers(0, len(cand_pool_eps)))]
        s0, s1 = int(ep_starts[ei]), int(ep_ends[ei])
        if s1 - s0 >= 10:
            t = int(rng_pool.integers(s0, s1 - BLOCK_STEPS_S59))
            pool_blks.append(np.clip(acts_all[t:t + BLOCK_STEPS_S59], -1.0, 1.0))
    pool_blks = np.stack(pool_blks, axis=0)

    env = OfficialEnvS63(domain, frameskip=BLOCK_STEPS_S59)
    recs = []
    try:
        env.reset(seed=0)
        for ei in ep_indices:
            if ei >= len(ep_starts):
                continue
            rng = np.random.default_rng(int(seed_offset) + int(ei) * 1009 + 31)
            s0, s1 = int(ep_starts[ei]), int(ep_ends[ei])
            ep_len = s1 - s0
            if ep_len < 39:
                continue
            # Uniformly stratified anchor frames in `[11, ep_len - 26]` (needs idx_m10 - 1 >= s0 for 1-step warmup!)
            max_rel = ep_len - 26
            if max_rel <= 11:
                continue
            edges = np.linspace(11, max_rel, roots_per_ep + 1).astype(int)
            target_ts = sorted(set(
                int(rng.integers(edges[i], max(edges[i] + 1, edges[i + 1] + 1)))
                for i in range(roots_per_ep)
            ))
            for rel_t in target_ts:
                # Restore exact MuJoCo state at `t - 11`, step 1 warmup action so `ctrl` & `cfrc_ext` (`gripper_contact`)
                # are exact at `t - 10`, then replay 2 official history blocks (`10` steps)!
                idx_m10 = s0 + rel_t - 10
                o_m10, e_m10, done_w = env.ogb_warmup_to_frame(
                    qpos_all[idx_m10 - 1], qvel_all[idx_m10 - 1], acts_all[idx_m10 - 1],
                )
                if done_w:
                    continue
                a_h0 = np.clip(acts_all[idx_m10:idx_m10 + 5], -1.0, 1.0).astype(np.float32)
                a_h1 = np.clip(acts_all[idx_m10 + 5:idx_m10 + 10], -1.0, 1.0).astype(np.float32)
                o_m5, _, term0, trunc0, _, _, _, exl0, e_m5, _, _ = env._step_mujoco_once(a_h0)
                if term0 or trunc0 or exl0 < 5:
                    continue
                o_t, _, term1, trunc1, _, _, _, exl1, e_t, _, _ = env._step_mujoco_once(a_h1)
                if term1 or trunc1 or exl1 < 5:
                    continue
                # Sync internal `_last_obs/_last_ent` for `rollout_fork_trajectories`
                env._last_obs = o_t
                env._last_ent = e_t

                idx_t = s0 + rel_t
                a_f0 = np.clip(acts_all[idx_t:idx_t + 25], -1.0, 1.0).reshape(5, 5, -1).astype(np.float32)
                a1_blk0, a2_blk0 = _sample_block1_forks(a_f0[0], pool_blks, rng, domain)
                a_f1 = a_f0.copy()
                a_f1[0] = a1_blk0
                a_f2 = a_f0.copy()
                a_f2[0] = a2_blk0
                a_seqs = np.stack([a_f0, a_f1, a_f2], axis=0)

                obs_fut, ent_fut, pro_fut, rew_fut, _, _, exl_fut, val_fut, gtc_fut = env.rollout_fork_trajectories(a_seqs)
                if float(val_fut[:, 0].min()) < 0.5:
                    continue
                recs.append(_pack_record_s63(
                    domain,
                    [o_m10, o_m5, o_t],
                    [e_m10['x'], e_m5['x'], e_t['x']],
                    [e_m10['proprio'], e_m5['proprio'], e_t['proprio']],
                    np.stack([a_h0, a_h1], axis=0),
                    a_seqs,
                    obs_fut, ent_fut, pro_fut, rew_fut, exl_fut, val_fut, gtc_fut,
                    e_t, ep_seed=int(ep_seed_base) + int(ei), ep_step=int(rel_t),
                ))
    finally:
        env.close()
    return recs


def _sample_behavior_block_sim(domain, obs_dict, rng, step_idx, use_expert: bool, style: int):
    """Task-directed + noisy play behavior policy for Fetch / CausalWorld (rich contact coverage)."""
    if use_expert:
        sub_acts = []
        if domain in ('fetch_push', 'fetch_slide'):
            base_a = _fetch_expert_action(domain, obs_dict, rng)
            for s in range(BLOCK_STEPS_S59):
                a = np.clip(base_a + rng.normal(0.0, 0.12, size=base_a.shape), -1.0, 1.0).astype(np.float32)
                sub_acts.append(a)
            return np.stack(sub_acts, axis=0)
        if domain.startswith('cw_'):
            base_a = _cw_expert_action(domain, obs_dict, rng, step_idx=step_idx * BLOCK_STEPS_S59)
            for s in range(BLOCK_STEPS_S59):
                a = np.clip(base_a + rng.normal(0.0, 0.08, size=base_a.shape), -1.0, 1.0).astype(np.float32)
                sub_acts.append(a)
            return np.stack(sub_acts, axis=0)
    return _sample_action_block_s59(domain, obs_dict, rng, mode=('contact' if rng.random() < 0.85 else 'uniform'), style=style)


def _worker_sim_play(args):
    domain, seeds, samples_per_ep, h_len = args
    env = OfficialEnvS63(domain, frameskip=BLOCK_STEPS_S59)
    recs = []
    try:
        for s in seeds:
            rng = np.random.default_rng(int(s) + 6301)
            obs = env.reset(seed=int(s))
            max_fork_t = max(2, env.max_steps - h_len)
            cand_ts = list(range(2, max_fork_t + 1))
            if len(cand_ts) <= samples_per_ep:
                target_ts = cand_ts
            else:
                edges = np.linspace(2, max_fork_t, samples_per_ep + 1).astype(int)
                target_ts = sorted(set(
                    int(rng.integers(edges[i], max(edges[i] + 1, edges[i + 1] + 1)))
                    for i in range(samples_per_ep)
                ))

            use_expert_ep = (rng.random() < 0.65)
            ep_style = int(rng.integers(0, 3))
            cur_t = 0
            ep_done = False
            for tgt_t in target_ts:
                while cur_t < tgt_t:
                    if cur_t % 4 == 0:
                        ep_style = int(rng.integers(0, 3))
                    a_blk = _sample_behavior_block_sim(domain, obs, rng, cur_t, use_expert=use_expert_ep, style=ep_style)
                    obs, _, term, trunc, info = env.step(a_blk)
                    cur_t += 1
                    if term or trunc or int(info.get('exec_len', BLOCK_STEPS_S59)) < BLOCK_STEPS_S59:
                        ep_done = True
                        break
                if ep_done or cur_t < 2 or env.step_count > env.max_steps - h_len:
                    break

                # Build logged 5-block sequence `b0` (expert-guided or play)
                if use_expert_ep:
                    b0_blks = [
                        _sample_behavior_block_sim(domain, obs, rng, cur_t + hi, use_expert=True, style=ep_style)
                        for hi in range(h_len)
                    ]
                    seq_b0 = np.stack(b0_blks, axis=0).astype(np.float32)
                else:
                    seq_b0 = _sample_block_seq_s59(domain, obs, rng, h_len=h_len, mode='contact', style=ep_style)

                # Block-1 interventions `b1`, `b2` + EXACT bit-identical shared continuation on Blocks 2..5!
                a1_blk0 = _isotropic_fork_block_s57(seq_b0[0], rng)
                alt_style = (ep_style + 1 + int(rng.integers(0, 2))) % 3
                a2_blk0 = _sample_action_block_s59(domain, obs, rng, mode=('contact' if rng.random() < 0.60 else 'uniform'), style=alt_style)
                seq_b1 = seq_b0.copy()
                seq_b1[0] = a1_blk0
                seq_b2 = seq_b0.copy()
                seq_b2[0] = a2_blk0
                a_seqs = np.stack([seq_b0, seq_b1, seq_b2], axis=0).astype(np.float32)

                obs_fut, ent_fut, pro_fut, rew_fut, _, _, exl_fut, val_fut, gtc_fut = env.rollout_fork_trajectories(a_seqs)
                if float(val_fut[:, 0].min()) < 0.5:
                    continue

                a_raw_pad, _ = pad_act_block_s57(a_seqs, env.act_dim, flat=False)
                a_node_seq = block_raw_to_pure_graph_node_action(domain, a_seqs)
                recs.append(dict(
                    obs_hist=obs['obs_hist'].astype(np.float32),
                    ent_hist=obs['ent_hist'].astype(np.float32),
                    pro_hist=obs['pro_hist'].astype(np.float32),
                    act_hist_raw=obs['act_hist_raw'].astype(np.float32),
                    act_hist_node=obs['act_hist_node'].astype(np.float32),
                    hist_valid=obs['hist_valid'].astype(np.float32),
                    a_raw_seq=a_raw_pad.astype(np.float32),
                    a_node_seq=a_node_seq.astype(np.float32),
                    obs_fut=obs_fut.astype(np.float32),
                    ent_fut=ent_fut.astype(np.float32),
                    pro_fut=pro_fut.astype(np.float32),
                    rew_fut=rew_fut.astype(np.float32),
                    exec_len_fut=exl_fut.astype(np.int32),
                    valid_step_fut=val_fut.astype(np.float32),
                    gt_contact_fut=gtc_fut.astype(np.float32),
                    obs_mask=obs['obs_mask'].astype(np.float32),
                    act_block_mask=obs['act_block_mask'].astype(np.float32),
                    role=obs['role'].astype(np.float32),
                    parts=obs['parts'].astype(np.float32),
                    part_mask=obs['part_mask'].astype(np.float32),
                    goal_blocks=obs['goal_blocks'].astype(np.float32),
                    domain_id=int(DOMAIN_TO_ID[domain]),
                    block_steps=int(BLOCK_STEPS_S59),
                    target_idx=0 if (domain == 'pusht' or domain.startswith('cw_')) else 1,
                    ep_step=int(cur_t),
                    ep_seed=int(s),
                ))
    finally:
        env.close()
    return recs


def _pack_and_save(dom, split, all_recs, n_target, t0):
    all_recs.sort(key=lambda r: (r['ep_seed'], r['ep_step']))
    assert len(all_recs) >= n_target, f'Insufficient roots on {dom} {split}: {len(all_recs)} < {n_target}'
    # Deterministic uniform subsampling across sorted episodes to hit exact `n_target`
    if len(all_recs) > n_target:
        idx = np.linspace(0, len(all_recs) - 1, n_target).round().astype(int)
        # Ensure strictly unique indices
        seen = set()
        sel = []
        for ii in idx:
            while ii in seen and ii + 1 < len(all_recs):
                ii += 1
            seen.add(ii)
            sel.append(all_recs[ii])
        all_recs = sel

    packed = {}
    for k in all_recs[0].keys():
        if isinstance(all_recs[0][k], (int, float)):
            dt = torch.long if isinstance(all_recs[0][k], int) else torch.float32
            packed[k] = torch.tensor([r[k] for r in all_recs], dtype=dt)
        else:
            packed[k] = torch.from_numpy(np.stack([r[k] for r in all_recs], axis=0))

    # Assert exact Stage 63 invariants BEFORE saving!
    a_seq = packed['a_raw_seq']  # (N, 3, 5, 5, 9)
    assert a_seq.shape[1] == N_BRANCHES_S63
    sh_err1 = float((a_seq[:, 1, 1:] - a_seq[:, 0, 1:]).abs().max().item())
    sh_err2 = float((a_seq[:, 2, 1:] - a_seq[:, 0, 1:]).abs().max().item())
    assert sh_err1 == 0.0 and sh_err2 == 0.0, f'Shared continuation broken: {sh_err1}, {sh_err2}'
    assert float(packed['valid_step_fut'][:, :, 0].min().item()) >= 0.5

    out_p = DATA_S63 / f'{dom}_{split}.pt'
    torch.save(packed, out_p)

    x0 = packed['ent_hist'][:, 2]
    xf = packed['ent_fut'][:, :, 0]
    is_obj = packed['role'][0, :, 0] > 0.5
    v_h1 = packed['valid_step_fut'][:, :, 0].mean().item() * 100.0
    v_h5 = packed['valid_step_fut'][:, :, 4].mean().item() * 100.0
    gtc = (packed['gt_contact_fut'][:, :, 0].sum(dim=(-1, -2)) > 0.5).float().mean().item() * 100.0
    move = ((xf[:, :, is_obj, :3] - x0[:, None, is_obj, :3]).norm(dim=-1) > 0.02).float().mean().item() * 100.0
    eff_move = ((xf[:, 0:1, is_obj, :3] - xf[:, 1:, is_obj, :3]).norm(dim=-1) > 0.01).float().mean().item() * 100.0
    print(
        f'  [S63 {split:5s}] {dom:15s}: N={len(all_recs):4d} (K=3, sh_err=0.0) | H1_val={v_h1:5.1f}% H5_val={v_h5:5.1f}% '
        f'| move={move:4.1f}% cf_move={eff_move:4.1f}% | gt_c={gtc:4.1f}% | dt={time.monotonic()-t0:.1f}s',
        flush=True,
    )
    return out_p


def collect_domain_split_s63(dom: str, split: str, workers: int = 32, force: bool = False):
    DATA_S63.mkdir(parents=True, exist_ok=True)
    out_p = DATA_S63 / f'{dom}_{split}.pt'
    if out_p.exists() and not force:
        print(f'[SKIP] {out_p.name} exists.', flush=True)
        return out_p

    n_target = SPLIT_COUNTS_S63[split]
    t0 = time.monotonic()

    if dom == 'pusht':
        assert RAW_PUSHT_NPZ.exists(), f'Missing {RAW_PUSHT_NPZ}'
        ep_ranges = {'train': list(range(0, 180)), 'val': list(range(180, 193)), 'test': list(range(193, 206))}
        eps = ep_ranges[split]
        stride = 1 if split == 'train' else 2
        n_w = min(workers, len(eps))
        chunks = [eps[i::n_w] for i in range(n_w)]
        seed_off = {'train': 63100, 'val': 63200, 'test': 63300}[split]
        tasks = [(ch, split, stride, seed_off) for ch in chunks if ch]
        all_recs = []
        with ProcessPoolExecutor(max_workers=len(tasks)) as ex:
            for part in ex.map(_worker_pusht_official, tasks):
                all_recs.extend(part)
        return _pack_and_save(dom, split, all_recs, n_target, t0)

    if dom in ('ogbench_single', 'ogbench_double'):
        ds_base = 'cube-single-play-v0' if dom == 'ogbench_single' else 'cube-double-play-v0'
        npz_p = RAW_OGB_DIR / (f'{ds_base}.npz' if split == 'train' else f'{ds_base}-val.npz')
        assert npz_p.exists(), f'Missing official OGBench dataset {npz_p}'
        z = np.load(npz_p)
        n_eps_tot = int((z['terminals'] > 0.5).sum())
        if split == 'train':
            lo_e, hi_e = 0, n_eps_tot
            rpe = max(10, int(np.ceil((n_target * 1.25) / max(1, hi_e - lo_e))))
        elif split == 'val':
            lo_e, hi_e = 0, n_eps_tot // 2
            rpe = max(6, int(np.ceil((n_target * 1.35) / max(1, hi_e - lo_e))))
        else:
            lo_e, hi_e = n_eps_tot // 2, n_eps_tot
            rpe = max(6, int(np.ceil((n_target * 1.35) / max(1, hi_e - lo_e))))
        eps = list(range(lo_e, hi_e))
        n_w = min(workers, len(eps))
        chunks = [eps[i::n_w] for i in range(n_w)]
        seed_off = {'train': 63400, 'val': 63500, 'test': 63600}[split] + DOMAIN_TO_ID[dom] * 10000
        ep_seed_base = 0 if split == 'train' else 100000
        tasks = [(dom, str(npz_p), ch, rpe, lo_e, hi_e, seed_off, ep_seed_base) for ch in chunks if ch]
        all_recs = []
        with ProcessPoolExecutor(max_workers=len(tasks)) as ex:
            for part in ex.map(_worker_ogbench_official, tasks):
                all_recs.extend(part)
        return _pack_and_save(dom, split, all_recs, n_target, t0)

    # FetchPush, FetchSlide, CausalWorld official simulators
    idx = OFFICIAL_DOMAINS_S54.index(dom)
    spe = 4 if dom.startswith('fetch_') else 8
    spe = min(spe, max(1, OFFICIAL_SPEC_S59[dom]['max_steps'] - HORIZON_S63 - 1))
    n_eps = int(np.ceil((n_target * 1.25) / spe)) + 12
    base = SIM_SEED_BASES_S63[split] + idx * 50000
    all_seeds = [base + i for i in range(n_eps)]
    n_w = min(workers, len(all_seeds))
    chunks = [all_seeds[i::n_w] for i in range(n_w)]
    tasks = [(dom, ch, spe, HORIZON_S63) for ch in chunks if ch]
    all_recs = []
    with ProcessPoolExecutor(max_workers=len(tasks)) as ex:
        for part in ex.map(_worker_sim_play, tasks):
            all_recs.extend(part)
    return _pack_and_save(dom, split, all_recs, n_target, t0)


def audit_and_save_stats_s63():
    """Verify all Stage 63 dataset invariants across all 8 domains & fit train-only `act_norm_stats_s63.pt`."""
    stats = {}
    audit = {'domains': {}, 'all_invariants_pass': True}
    for dom in OFFICIAL_DOMAINS_S54:
        d_tr = torch.load(DATA_S63 / f'{dom}_train.pt', map_location='cpu', weights_only=False)
        d_va = torch.load(DATA_S63 / f'{dom}_val.pt', map_location='cpu', weights_only=False)
        d_te = torch.load(DATA_S63 / f'{dom}_test.pt', map_location='cpu', weights_only=False)

        s_tr = set(d_tr['ep_seed'].tolist())
        s_va = set(d_va['ep_seed'].tolist())
        s_te = set(d_te['ep_seed'].tolist())
        ov_tv = len(s_tr & s_va)
        ov_tt = len(s_tr & s_te)
        ov_vt = len(s_va & s_te)

        sh_err = 0.0
        for d in (d_tr, d_va, d_te):
            a = d['a_raw_seq']
            sh_err = max(
                sh_err,
                float((a[:, 1, 1:] - a[:, 0, 1:]).abs().max().item()),
                float((a[:, 2, 1:] - a[:, 0, 1:]).abs().max().item()),
            )
        adim = int(OFFICIAL_SPEC_S59[dom]['act_dim'])
        a_tr = d_tr['a_raw_seq'][..., :adim].float()
        v_tr = d_tr['valid_step_fut'] > 0.5
        a_flat = a_tr[v_tr].reshape(-1, BLOCK_STEPS_S59 * adim)
        stats[dom] = dict(
            mean=a_flat.mean(dim=0),
            std=a_flat.std(dim=0).clamp_min(0.10),
            act_dim=adim,
            block_dim=BLOCK_STEPS_S59 * adim,
            n_valid_blocks=int(a_flat.shape[0]),
        )
        source_tag = (
            'official_pusht_cchi_v7_replay.zarr' if dom == 'pusht'
            else (f'official_ogbench_{"cube-single" if dom == "ogbench_single" else "cube-double"}-play-v0.npz'
                  if dom.startswith('ogbench_')
                  else f'official_sim_{OFFICIAL_SPEC_S59[dom]["env_id"]}_task_play')
        )
        ok = (
            len(d_tr['domain_id']) == 8192 and len(d_va['domain_id']) == 256 and len(d_te['domain_id']) == 256
            and ov_tv == 0 and ov_tt == 0 and ov_vt == 0 and sh_err == 0.0
        )
        if not ok:
            audit['all_invariants_pass'] = False
        audit['domains'][dom] = dict(
            source=source_tag,
            n_train=int(len(d_tr['domain_id'])),
            n_val=int(len(d_va['domain_id'])),
            n_test=int(len(d_te['domain_id'])),
            n_branches=int(d_tr['a_raw_seq'].shape[1]),
            horizon=int(d_tr['a_raw_seq'].shape[2]),
            n_train_episodes=len(s_tr),
            n_val_episodes=len(s_va),
            n_test_episodes=len(s_te),
            overlap_train_val=ov_tv,
            overlap_train_test=ov_tt,
            overlap_val_test=ov_vt,
            shared_continuation_max_abs_diff=sh_err,
            test_h1_gt_contact_rate=float((d_te['gt_contact_fut'][:, :, 0].sum(dim=(-1, -2)) > 0.5).float().mean().item()),
            ok=ok,
        )
    torch.save(stats, DATA_S63 / 'act_norm_stats_s63.pt')
    dump_strict_json(RES_S63 / 'dataset_audit_s63.json', audit)
    print(f'[AUDIT-DATA-S63] all_invariants_pass={audit["all_invariants_pass"]} | saved act_norm_stats_s63.pt', flush=True)
    return audit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--domains', nargs='*', default=list(OFFICIAL_DOMAINS_S54))
    ap.add_argument('--splits', nargs='*', default=['train', 'val', 'test'])
    ap.add_argument('--workers', type=int, default=48)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--audit-only', action='store_true')
    args = ap.parse_args()

    if args.audit_only:
        audit_and_save_stats_s63()
        return

    for dom in args.domains:
        for sp in args.splits:
            collect_domain_split_s63(dom, sp, workers=args.workers, force=args.force)

    if all((DATA_S63 / f'{d}_{s}.pt').exists() for d in OFFICIAL_DOMAINS_S54 for s in ('train', 'val', 'test')):
        audit_and_save_stats_s63()


if __name__ == '__main__':
    main()
