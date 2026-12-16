"""Stage 64 Held-Out 3-Protocol Control Evaluation Manifest Collector (ZERO Train/Val Overlap).

Builds and verifies all three user-specified decision-making benchmarks across ALL 8 official domains:
  1. `data/stage64/manifest_fork25_s64.pt` — Fork-JEPA Aligned 25-Step Short-Horizon Expert Subgoal Reaching:
     - 32 held-out episodes/domain (256 total), sliced strictly from held-out official test trajectories:
       * `pusht`: official Diffusion Policy `pusht_cchi_v7_replay.zarr` test episodes `193..205`.
       * `ogbench_single` / `ogbench_double`: official OGBench `*-play-v0-val.npz` test episodes `50..99`.
       * `fetch_*` / `cw_*`: held-out disjoint seeds `8100000+` with expert-guided manipulation trajectories.
     - Each episode restores exact simulator state at root `t` (with 2-block history `t-10, t-5, t`), sets attainable
       subgoal `o_goal = o_{t+25}` (5 blocks later, passive-object displacement > max(1.35 * tol_norm, 0.15)), and
       spot-checks 4 episodes/domain by replaying the recorded 5 expert action blocks in the official simulator!
     - Control budget: 50 native steps (10 blocks, replan every 1 block), early-stop arrival rate!

  2. `data/stage64/manifest_cf_rewind_s64.pt` — CF-JEPA Aligned One-Shot Hindsight / Same-Event Rewind Retry
     & 3-Step Consecutive Replanning (Sec. 4.4 & Appendix C):
     - 48 held-out test events/domain (384 total), built strictly from held-out test episodes (`100%` disjoint
       from Stage 63 `train` & `val`):
       * One-Shot & Same-Event Rewind Retry (3 attempts on exact same root `s_t`): observes factual branch `b0`
         (`(a^{(0)}, o^{(0)}_{t+1})`), sets attainable goal `y* = pos_obj(o^{(1)}_{t+1})` from an alternative
         action block `a*` whose passive-object outcome genuinely differs from `b0` (`||y* - y_b0|| >= 0.025`,
         or `>= 0.015` on `fetch_slide`), with simulator restoration state so EVERY model's chosen block is
         replayed in the live simulator (with canonical goal-tail override on OGBench at evaluation)!
       * 3-Step Consecutive Replanning: from the same warmed-up root `s_t`, sets attainable 3-block passive-object
         goal `y*_3 = pos_obj(o^{(1)}_{t+3})` (`||y*_3 - pos_obj(s_t)|| >= 0.03` on PushT/OGBench, `>= 0.02` on
         Fetch/CW), evaluated over 3 consecutive closed-loop replanning blocks in the live simulator!
       * Computes train-only per-domain passive-object coordinate `std` (fit strictly on Stage 63 `train`) for
         CF-JEPA standardized distance `< 0.2` AND physical tolerance success rates!

  3. `data/stage64/manifest_official_task_s64.pt` — Official Native Task Seeds (32 held-out seeds/domain = 256 total,
     `8200000+`, 100% disjoint from all train/val seeds; evaluated with `OFFICIAL_SPEC_S59` episode budgets—where
     `ogbench_double` uses 400 native steps / 80 blocks vs upstream 500 steps—and live `info['official_success']`).
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import DOMAIN_TO_ID, HIST_LEN, MAX_OBS_DIM, OFFICIAL_DOMAINS_S54
from whatif.stage57.official_envs_s57 import (
    BLOCK_STEPS_S57,
    block_raw_to_pure_graph_node_action,
    pad_act_block_s57,
)
from whatif.stage59.collect_official_s59 import _sample_action_block_s59
from whatif.stage59.official_envs_s59 import BLOCK_STEPS_S59, GOAL_TOL_PHYS_S59, OFFICIAL_SPEC_S59
from whatif.stage60.collect_expert_subgoals_s60 import _cw_expert_action, _fetch_expert_action
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage63.collect_official_s63 import (
    DATA_S63,
    RAW_OGB_DIR,
    RAW_PUSHT_NPZ,
    OfficialEnvS63,
    _sample_block1_forks,
)

DATA_S64 = ROOT / 'data/stage64'
RES_S64 = ROOT / 'results/stage64'


def _obj_slots(dom: str):
    if dom == 'ogbench_double':
        return [1, 2]
    if dom in ('pusht', 'cw_pushing', 'cw_picking'):
        return [0]
    if dom == 'cw_stacking2':
        return [0, 1]
    return [1]


def _passive_pos(dom: str, x_ent: np.ndarray) -> np.ndarray:
    return x_ent[_obj_slots(dom), :3].copy()


def _max_obj_dist(dom: str, x_a: np.ndarray, x_b: np.ndarray) -> float:
    pa = _passive_pos(dom, x_a)
    pb = _passive_pos(dom, x_b)
    return float(np.linalg.norm(pa - pb, axis=-1).max())


def _pack_obs_dict_from_hist(domain: str, o_h3, e_h3, a_h2_raw, ent_cur):
    obs_dim = int(OFFICIAL_SPEC_S59[domain]['obs_dim'])
    adim = int(OFFICIAL_SPEC_S59[domain]['act_dim'])
    obs_hist = np.zeros((HIST_LEN, MAX_OBS_DIM), dtype=np.float32)
    for i in range(HIST_LEN):
        obs_hist[i, :len(o_h3[i])] = o_h3[i]
    obs_mask = np.zeros((MAX_OBS_DIM,), dtype=np.float32)
    obs_mask[:obs_dim] = 1.0
    a_h_raw_pad, act_blk_mask = pad_act_block_s57(a_h2_raw, adim, flat=False)
    if act_blk_mask.ndim == 3:
        act_blk_mask = act_blk_mask[0]
    a_h_node = block_raw_to_pure_graph_node_action(domain, a_h2_raw)
    return dict(
        domain=domain,
        official_obs=o_h3[2].astype(np.float32),
        obs_pad=obs_hist[2].astype(np.float32),
        obs_hist=obs_hist,
        obs_mask=obs_mask,
        ent_hist=np.stack([e['x'] for e in e_h3], axis=0).astype(np.float32),
        pro_hist=np.stack([e['proprio'] for e in e_h3], axis=0).astype(np.float32),
        act_hist_raw=a_h_raw_pad.astype(np.float32),
        act_hist_node=a_h_node.astype(np.float32),
        act_block_mask=act_blk_mask.astype(np.float32),
        hist_valid=np.ones((HIST_LEN,), dtype=np.float32),
        x=ent_cur['x'].astype(np.float32),
        proprio=ent_cur['proprio'].astype(np.float32),
        role=ent_cur['role'].astype(np.float32),
        parts=ent_cur['parts'].astype(np.float32),
        part_mask=ent_cur['part_mask'].astype(np.float32),
        goal_blocks=ent_cur['goal_blocks'].astype(np.float32),
        domain_id=int(DOMAIN_TO_ID[domain]),
    )


def restore_env_to_manifest_root_s64(env: OfficialEnvS63, domain: str, restore_spec: dict, ogb_goal_ob_override=None):
    """Deterministically restore an official simulator `OfficialEnvS63` to the exact manifest root `s_t` + 2-block history."""
    kind = restore_spec['kind']
    if kind == 'pusht_official':
        env.reset(seed=0)
        st0 = np.asarray(restore_spec['start_state_5d'], dtype=np.float32)
        acts_pre = np.asarray(restore_spec['prefix_native_actions'], dtype=np.float32)  # (T_pre, 2)
        o0, e0 = env.pusht_set_state(st0)
        obs_b, ent_b = [o0], [e0]
        for t in range(len(acts_pre)):
            o_n, e_n, _ = env.pusht_step_native1(acts_pre[t])
            obs_b.append(o_n)
            ent_b.append(e_n)
        t_cur = len(acts_pre)
        a_h0 = np.clip(acts_pre[t_cur - 10:t_cur - 5] / 256.0 - 1.0, -1.0, 1.0).astype(np.float32)
        a_h1 = np.clip(acts_pre[t_cur - 5:t_cur] / 256.0 - 1.0, -1.0, 1.0).astype(np.float32)
        obs_d = _pack_obs_dict_from_hist(
            domain,
            [obs_b[t_cur - 10], obs_b[t_cur - 5], obs_b[t_cur]],
            [ent_b[t_cur - 10], ent_b[t_cur - 5], ent_b[t_cur]],
            np.stack([a_h0, a_h1], axis=0),
            ent_b[t_cur],
        )
        # Sync env's internal rolling history buffers (exact padded numpy array shapes!)
        env._last_obs = obs_b[t_cur]
        env._last_ent = ent_b[t_cur]
        env._obs_hist = obs_d['obs_hist'].copy()
        env._ent_hist = obs_d['ent_hist'].copy()
        env._pro_hist = obs_d['pro_hist'].copy()
        env._act_hist_raw = obs_d['act_hist_raw'].copy()
        env._act_hist_node = obs_d['act_hist_node'].copy()
        env._hist_valid = obs_d['hist_valid'].copy()
        env.step_count = 0
        return obs_d

    if kind == 'ogbench_official':
        env.reset(seed=0)
        if ogb_goal_ob_override is not None:
            env._env.unwrapped._cur_goal_ob = np.asarray(ogb_goal_ob_override, dtype=np.float64).copy()
            env._last_goal = np.asarray(ogb_goal_ob_override, dtype=np.float32).copy()
        qpos_w = np.asarray(restore_spec['warmup_qpos'], dtype=np.float64)
        qvel_w = np.asarray(restore_spec['warmup_qvel'], dtype=np.float64)
        act_w = np.asarray(restore_spec['warmup_act'], dtype=np.float32)
        a_h0 = np.asarray(restore_spec['hist_block_0'], dtype=np.float32)
        a_h1 = np.asarray(restore_spec['hist_block_1'], dtype=np.float32)
        o_m10, e_m10, _ = env.ogb_warmup_to_frame(qpos_w, qvel_w, act_w)
        o_m5, _, _, _, _, _, _, _, e_m5, _, _ = env._step_mujoco_once(a_h0)
        o_t, _, _, _, _, _, _, _, e_t, _, _ = env._step_mujoco_once(a_h1)
        obs_d = _pack_obs_dict_from_hist(domain, [o_m10, o_m5, o_t], [e_m10, e_m5, e_t], np.stack([a_h0, a_h1], axis=0), e_t)
        env._last_obs = o_t
        env._last_ent = e_t
        env._obs_hist = obs_d['obs_hist'].copy()
        env._ent_hist = obs_d['ent_hist'].copy()
        env._pro_hist = obs_d['pro_hist'].copy()
        env._act_hist_raw = obs_d['act_hist_raw'].copy()
        env._act_hist_node = obs_d['act_hist_node'].copy()
        env._hist_valid = obs_d['hist_valid'].copy()
        # Reset step counters so the upcoming control episode has full budget inside TimeLimit
        cur = env._env
        while cur is not None:
            if hasattr(cur, '_elapsed_steps'):
                cur._elapsed_steps = 0
            cur = getattr(cur, 'env', None)
        env.step_count = 0
        return obs_d

    if kind == 'sim_seed_prefix':
        obs = env.reset(seed=int(restore_spec['seed']))
        for a_blk in restore_spec['warmup_blocks']:
            obs, _, _, _, _ = env.step(np.asarray(a_blk, dtype=np.float32))
        cur = getattr(env, '_env', None)
        while cur is not None:
            if hasattr(cur, '_elapsed_steps'):
                cur._elapsed_steps = 0
            cur = getattr(cur, 'env', None)
        env.step_count = 0
        return obs

    raise ValueError(f'Unknown restore_spec kind: {kind}')


def _collect_fork25_domain(dom: str, n_target: int = 32):
    """Collect `n_target` held-out 25-step attainable expert subgoal episodes for `dom`."""
    spec_tol = GOAL_TOL_PHYS_S59[dom]
    tol_norm = float(spec_tol['pos_tol']) / float(spec_tol['scale_to_phys'])
    min_disp = max(1.35 * tol_norm, 0.15)
    env = OfficialEnvS63(dom, frameskip=BLOCK_STEPS_S59)
    eps_out = []
    try:
        if dom == 'pusht':
            z = np.load(RAW_PUSHT_NPZ)
            st_all, ac_all, ee_all = z['state'], z['action'], z['episode_ends']
            test_eps = list(range(193, 206))  # Strictly held-out PushT test episodes!
            rng = np.random.default_rng(64001)
            cands = []
            for ei in test_eps:
                s0 = 0 if ei == 0 else int(ee_all[ei - 1])
                s1 = int(ee_all[ei])
                if s1 - s0 < 40:
                    continue
                for rel_t in range(10, s1 - s0 - 26, 4):
                    cands.append((ei, s0, rel_t))
            rng.shuffle(cands)
            for ei, s0, rel_t in cands:
                if len(eps_out) >= n_target:
                    break
                spec = dict(
                    kind='pusht_official',
                    ep_id=int(ei),
                    rel_t=int(rel_t),
                    start_state_5d=st_all[s0].astype(np.float32),
                    prefix_native_actions=ac_all[s0:s0 + rel_t].astype(np.float32),
                )
                obs0 = restore_env_to_manifest_root_s64(env, dom, spec)
                exp_blks = np.clip(ac_all[s0 + rel_t:s0 + rel_t + 25] / 256.0 - 1.0, -1.0, 1.0).reshape(5, 5, 2).astype(np.float32)
                obs_cur = obs0
                ok = True
                for hi in range(5):
                    obs_cur, _, term, trunc, info = env.step(exp_blks[hi])
                    if info.get('exec_len', 5) < 5:
                        ok = False
                        break
                if not ok:
                    continue
                disp = _max_obj_dist(dom, obs0['x'], obs_cur['x'])
                if disp < min_disp:
                    continue
                gb = np.zeros((2, 9), dtype=np.float32)
                for ci, sl in enumerate(_obj_slots(dom)[:2]):
                    gb[ci, :9] = obs_cur['x'][sl, :9]
                eps_out.append(dict(
                    domain=dom, ep_id=len(eps_out), source_ep=int(ei), rel_t=int(rel_t),
                    restore_spec=spec, obs0=obs0,
                    o_goal=obs_cur['official_obs'].astype(np.float32),
                    o_goal_pad=obs_cur['obs_pad'].astype(np.float32),
                    x_goal=obs_cur['x'].astype(np.float32),
                    goal_blocks=gb,
                    expert_actions_5blk=exp_blks,
                    init_goal_dist=disp,
                ))

        elif dom in ('ogbench_single', 'ogbench_double'):
            ds_base = 'cube-single-play-v0' if dom == 'ogbench_single' else 'cube-double-play-v0'
            z = np.load(RAW_OGB_DIR / f'{ds_base}-val.npz')
            acts_all, qpos_all, qvel_all, terms_all = z['actions'].astype(np.float32), z['qpos'], z['qvel'], z['terminals']
            ep_ends = np.where(terms_all > 0.5)[0] + 1
            ep_starts = np.r_[0, ep_ends[:-1]]
            n_eps_tot = len(ep_starts)
            test_eps = list(range(n_eps_tot // 2, n_eps_tot))  # Strictly held-out OGBench test episodes 50..99!
            rng = np.random.default_rng(64002 + DOMAIN_TO_ID[dom])
            cands = []
            for ei in test_eps:
                s0, s1 = int(ep_starts[ei]), int(ep_ends[ei])
                for rel_t in range(15, s1 - s0 - 30, 15):
                    cands.append((ei, s0, rel_t))
            rng.shuffle(cands)
            for ei, s0, rel_t in cands:
                if len(eps_out) >= n_target:
                    break
                idx_m10 = s0 + rel_t - 10
                idx_t = s0 + rel_t
                spec = dict(
                    kind='ogbench_official',
                    ep_id=100000 + int(ei),
                    rel_t=int(rel_t),
                    warmup_qpos=qpos_all[idx_m10 - 1].astype(np.float64),
                    warmup_qvel=qvel_all[idx_m10 - 1].astype(np.float64),
                    warmup_act=acts_all[idx_m10 - 1].astype(np.float32),
                    hist_block_0=np.clip(acts_all[idx_m10:idx_m10 + 5], -1.0, 1.0).astype(np.float32),
                    hist_block_1=np.clip(acts_all[idx_m10 + 5:idx_m10 + 10], -1.0, 1.0).astype(np.float32),
                )
                obs0 = restore_env_to_manifest_root_s64(env, dom, spec)
                exp_blks = np.clip(acts_all[idx_t:idx_t + 25], -1.0, 1.0).reshape(5, 5, -1).astype(np.float32)
                obs_cur = obs0
                ok = True
                for hi in range(5):
                    obs_cur, _, term, trunc, info = env.step(exp_blks[hi])
                    if term or trunc or info.get('exec_len', 5) < 5:
                        ok = False
                        break
                if not ok:
                    continue
                disp = _max_obj_dist(dom, obs0['x'], obs_cur['x'])
                if disp < min_disp:
                    continue
                gb = np.zeros((2, 9), dtype=np.float32)
                for ci, sl in enumerate(_obj_slots(dom)[:2]):
                    gb[ci, :9] = obs_cur['x'][sl, :9]
                eps_out.append(dict(
                    domain=dom, ep_id=len(eps_out), source_ep=100000 + int(ei), rel_t=int(rel_t),
                    restore_spec=spec, obs0=obs0,
                    o_goal=obs_cur['official_obs'].astype(np.float32),
                    o_goal_pad=obs_cur['obs_pad'].astype(np.float32),
                    x_goal=obs_cur['x'].astype(np.float32),
                    goal_blocks=gb,
                    expert_actions_5blk=exp_blks,
                    init_goal_dist=disp,
                ))

        else:
            # Fetch & CausalWorld held-out disjoint seeds `8100000+`
            seed_base = 8100000 + DOMAIN_TO_ID[dom] * 10000
            for si in range(600):
                if len(eps_out) >= n_target:
                    break
                seed = seed_base + si
                rng = np.random.default_rng(seed + 13)
                obs = env.reset(seed=seed)
                n_warm = int(rng.integers(2, 5))
                warm_blks = []
                bad = False
                for wi in range(n_warm):
                    if dom.startswith('fetch_'):
                        ba = _fetch_expert_action(dom, obs, rng)
                        a_b = np.clip(ba[None] + rng.normal(0.0, 0.08, size=(5, len(ba))), -1.0, 1.0).astype(np.float32)
                    else:
                        ba = _cw_expert_action(dom, obs, rng, step_idx=wi * 5)
                        a_b = np.clip(ba[None] + rng.normal(0.0, 0.06, size=(5, len(ba))), -1.0, 1.0).astype(np.float32)
                    obs, _, term, trunc, info = env.step(a_b)
                    warm_blks.append(a_b)
                    if term or trunc or info.get('exec_len', 5) < 5:
                        bad = True
                        break
                if bad:
                    continue
                obs0 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in obs.items()}
                exp_blks = []
                obs_cur = obs
                for hi in range(5):
                    if dom.startswith('fetch_'):
                        ba = _fetch_expert_action(dom, obs_cur, rng)
                        a_b = np.clip(ba[None] + rng.normal(0.0, 0.06, size=(5, len(ba))), -1.0, 1.0).astype(np.float32)
                    else:
                        ba = _cw_expert_action(dom, obs_cur, rng, step_idx=(n_warm + hi) * 5)
                        a_b = np.clip(ba[None] + rng.normal(0.0, 0.05, size=(5, len(ba))), -1.0, 1.0).astype(np.float32)
                    obs_cur, _, term, trunc, info = env.step(a_b)
                    exp_blks.append(a_b)
                    if info.get('exec_len', 5) < 5:
                        bad = True
                        break
                if bad:
                    continue
                disp = _max_obj_dist(dom, obs0['x'], obs_cur['x'])
                if disp < min_disp:
                    continue
                gb = np.zeros((2, 9), dtype=np.float32)
                for ci, sl in enumerate(_obj_slots(dom)[:2]):
                    gb[ci, :9] = obs_cur['x'][sl, :9]
                spec = dict(kind='sim_seed_prefix', seed=int(seed), warmup_blocks=warm_blks)
                eps_out.append(dict(
                    domain=dom, ep_id=len(eps_out), source_ep=int(seed), rel_t=int(n_warm),
                    restore_spec=spec, obs0=obs0,
                    o_goal=obs_cur['official_obs'].astype(np.float32),
                    o_goal_pad=obs_cur['obs_pad'].astype(np.float32),
                    x_goal=obs_cur['x'].astype(np.float32),
                    goal_blocks=gb,
                    expert_actions_5blk=np.stack(exp_blks, axis=0).astype(np.float32),
                    init_goal_dist=disp,
                ))

        # Exact attainability verification on first 4 episodes per domain!
        max_replay_err = 0.0
        for ep in eps_out[:4]:
            restore_env_to_manifest_root_s64(env, dom, ep['restore_spec'])
            oc = None
            for hi in range(5):
                oc, _, _, _, _ = env.step(ep['expert_actions_5blk'][hi])
            err = _max_obj_dist(dom, oc['x'], ep['x_goal'])
            max_replay_err = max(max_replay_err, err)
        assert len(eps_out) == n_target, f'{dom}: collected {len(eps_out)} < {n_target}'
        assert max_replay_err < 1e-4, f'{dom}: Fork25 replay attainability err {max_replay_err}'
        print(
            f'  [FORK25-S64] {dom:15s}: N={len(eps_out):2d} | mean_init_dist={np.mean([e["init_goal_dist"] for e in eps_out]):.3f} '
            f'| replay_err={max_replay_err:.2e}',
            flush=True,
        )
    finally:
        env.close()
    return dom, eps_out


def _collect_cf_rewind_domain(dom: str, n_target: int = 48):
    """Collect `n_target` held-out CF-JEPA One-Shot / Same-Event Rewind Retry & 3-Step Replanning events."""
    # Compute train-only per-domain passive-object position std (for verbatim CF-JEPA std_dist < 0.2!)
    d_tr = torch.load(DATA_S63 / f'{dom}_train.pt', map_location='cpu', weights_only=False)
    oi = _obj_slots(dom)
    p_tr = d_tr['ent_fut'][:, 0, :, oi, :3].float().reshape(-1, len(oi) * 3)
    obj_pos_std = p_tr.std(dim=0).clamp_min(1e-3).numpy().astype(np.float32)

    adim = int(OFFICIAL_SPEC_S59[dom]['act_dim'])
    env = OfficialEnvS63(dom, frameskip=BLOCK_STEPS_S59)
    events = []
    try:
        # Build held-out root stream with exact restore specs (ZERO overlap with train/val!)
        if dom == 'pusht':
            z = np.load(RAW_PUSHT_NPZ)
            st_all, ac_all, ee_all = z['state'], z['action'], z['episode_ends']
            test_eps = list(range(193, 206))
            pool_blks = []
            for ei in test_eps:
                s0 = 0 if ei == 0 else int(ee_all[ei - 1])
                s1 = int(ee_all[ei])
                for t in range(s0, s1 - 5, 5):
                    pool_blks.append(np.clip(ac_all[t:t + 5] / 256.0 - 1.0, -1.0, 1.0).astype(np.float32))
            pool_blks = np.stack(pool_blks, axis=0)
            rng = np.random.default_rng(64101)
            cands = []
            for ei in test_eps:
                s0 = 0 if ei == 0 else int(ee_all[ei - 1])
                s1 = int(ee_all[ei])
                for rel_t in range(10, s1 - s0 - 20, 3):
                    cands.append((ei, s0, rel_t))
            rng.shuffle(cands)
            for ei, s0, rel_t in cands:
                if len(events) >= n_target:
                    break
                spec = dict(
                    kind='pusht_official', ep_id=int(ei), rel_t=int(rel_t),
                    start_state_5d=st_all[s0].astype(np.float32),
                    prefix_native_actions=ac_all[s0:s0 + rel_t].astype(np.float32),
                )
                obs0 = restore_env_to_manifest_root_s64(env, dom, spec)
                a_f0 = np.clip(ac_all[s0 + rel_t:s0 + rel_t + 15] / 256.0 - 1.0, -1.0, 1.0).reshape(3, 5, 2).astype(np.float32)
                a1_b0, a2_b0 = _sample_block1_forks(a_f0[0], pool_blks, rng, dom)
                a_f1 = a_f0.copy(); a_f1[0] = a1_b0
                a_f2 = a_f0.copy(); a_f2[0] = a2_b0
                a_seqs = np.stack([a_f0, a_f1, a_f2], axis=0)
                obs_f, ent_f, pro_f, _, _, _, _, val_f, _ = env.rollout_fork_trajectories(a_seqs)
                if float(val_f.min()) < 0.5:
                    continue
                # Pick whichever alternative branch (b1 or b2) produces the larger H1 contrast vs b0
                d01 = _max_obj_dist(dom, ent_f[0, 0], ent_f[1, 0])
                d02 = _max_obj_dist(dom, ent_f[0, 0], ent_f[2, 0])
                alt_k = 1 if d01 >= d02 else 2
                d_cf = max(d01, d02)
                d_3s = _max_obj_dist(dom, obs0['x'], ent_f[alt_k, 2])
                if d_cf < 0.025 or d_3s < 0.03:
                    continue
                restore_env_to_manifest_root_s64(env, dom, spec)
                o_b0_1, *_ = env.step(a_seqs[0, 0])
                restore_env_to_manifest_root_s64(env, dom, spec)
                o_alt_1, *_ = env.step(a_seqs[alt_k, 0])
                o_alt_2, *_ = env.step(a_seqs[alt_k, 1])
                o_alt_3, *_ = env.step(a_seqs[alt_k, 2])
                events.append(dict(
                    domain=dom, event_id=len(events), restore_spec=spec, obs0=obs0,
                    obj_pos_std=obj_pos_std,
                    a_b0_h1=a_seqs[0, 0].astype(np.float32),
                    obs_b0_h1=o_b0_1['obs_pad'].astype(np.float32),
                    x_b0_h1=o_b0_1['x'].astype(np.float32),
                    a_star_h1=a_seqs[alt_k, 0].astype(np.float32),
                    x_goal_h1=o_alt_1['x'].astype(np.float32),
                    obs_goal_h1=o_alt_1['obs_pad'].astype(np.float32),
                    a_star_3blk=a_seqs[alt_k, :3].astype(np.float32),
                    x_goal_h3=o_alt_3['x'].astype(np.float32),
                    obs_goal_h3=o_alt_3['obs_pad'].astype(np.float32),
                    cf_contrast_h1=float(_max_obj_dist(dom, o_b0_1['x'], o_alt_1['x'])),
                ))

        elif dom in ('ogbench_single', 'ogbench_double'):
            ds_base = 'cube-single-play-v0' if dom == 'ogbench_single' else 'cube-double-play-v0'
            z = np.load(RAW_OGB_DIR / f'{ds_base}-val.npz')
            acts_all, qpos_all, qvel_all, terms_all = z['actions'].astype(np.float32), z['qpos'], z['qvel'], z['terminals']
            ep_ends = np.where(terms_all > 0.5)[0] + 1
            ep_starts = np.r_[0, ep_ends[:-1]]
            test_eps = list(range(len(ep_starts) // 2, len(ep_starts)))
            rng = np.random.default_rng(64102 + DOMAIN_TO_ID[dom])
            pool_blks = []
            for ei in test_eps:
                s0, s1 = int(ep_starts[ei]), int(ep_ends[ei])
                for t in range(s0, s1 - 5, 25):
                    pool_blks.append(np.clip(acts_all[t:t + 5], -1.0, 1.0).astype(np.float32))
            pool_blks = np.stack(pool_blks, axis=0)
            cands = []
            for ei in test_eps:
                s0, s1 = int(ep_starts[ei]), int(ep_ends[ei])
                for rel_t in range(15, s1 - s0 - 20, 12):
                    cands.append((ei, s0, rel_t))
            rng.shuffle(cands)
            for ei, s0, rel_t in cands:
                if len(events) >= n_target:
                    break
                idx_m10, idx_t = s0 + rel_t - 10, s0 + rel_t
                spec = dict(
                    kind='ogbench_official', ep_id=100000 + int(ei), rel_t=int(rel_t),
                    warmup_qpos=qpos_all[idx_m10 - 1].astype(np.float64),
                    warmup_qvel=qvel_all[idx_m10 - 1].astype(np.float64),
                    warmup_act=acts_all[idx_m10 - 1].astype(np.float32),
                    hist_block_0=np.clip(acts_all[idx_m10:idx_m10 + 5], -1.0, 1.0).astype(np.float32),
                    hist_block_1=np.clip(acts_all[idx_m10 + 5:idx_m10 + 10], -1.0, 1.0).astype(np.float32),
                )
                obs0 = restore_env_to_manifest_root_s64(env, dom, spec)
                a_f0 = np.clip(acts_all[idx_t:idx_t + 15], -1.0, 1.0).reshape(3, 5, adim).astype(np.float32)
                a1_b0, a2_b0 = _sample_block1_forks(a_f0[0], pool_blks, rng, dom)
                a_f1 = a_f0.copy(); a_f1[0] = a1_b0
                a_f2 = a_f0.copy(); a_f2[0] = a2_b0
                a_seqs = np.stack([a_f0, a_f1, a_f2], axis=0)
                obs_f, ent_f, pro_f, _, _, _, _, val_f, _ = env.rollout_fork_trajectories(a_seqs)
                if float(val_f.min()) < 0.5:
                    continue
                d01 = _max_obj_dist(dom, ent_f[0, 0], ent_f[1, 0])
                d02 = _max_obj_dist(dom, ent_f[0, 0], ent_f[2, 0])
                alt_k = 1 if d01 >= d02 else 2
                d_cf = max(d01, d02)
                d_3s = _max_obj_dist(dom, obs0['x'], ent_f[alt_k, 2])
                if d_cf < 0.025 or d_3s < 0.03:
                    continue
                restore_env_to_manifest_root_s64(env, dom, spec)
                o_b0_1, *_ = env.step(a_seqs[0, 0])
                restore_env_to_manifest_root_s64(env, dom, spec)
                o_alt_1, *_ = env.step(a_seqs[alt_k, 0])
                o_alt_2, *_ = env.step(a_seqs[alt_k, 1])
                o_alt_3, *_ = env.step(a_seqs[alt_k, 2])
                events.append(dict(
                    domain=dom, event_id=len(events), restore_spec=spec, obs0=obs0,
                    obj_pos_std=obj_pos_std,
                    a_b0_h1=a_seqs[0, 0].astype(np.float32),
                    obs_b0_h1=o_b0_1['obs_pad'].astype(np.float32),
                    x_b0_h1=o_b0_1['x'].astype(np.float32),
                    a_star_h1=a_seqs[alt_k, 0].astype(np.float32),
                    x_goal_h1=o_alt_1['x'].astype(np.float32),
                    obs_goal_h1=o_alt_1['obs_pad'].astype(np.float32),
                    a_star_3blk=a_seqs[alt_k, :3].astype(np.float32),
                    x_goal_h3=o_alt_3['x'].astype(np.float32),
                    obs_goal_h3=o_alt_3['obs_pad'].astype(np.float32),
                    cf_contrast_h1=float(_max_obj_dist(dom, o_b0_1['x'], o_alt_1['x'])),
                ))

        else:
            # Fetch / CausalWorld held-out seeds `8150000+`
            seed_base = 8150000 + DOMAIN_TO_ID[dom] * 10000
            for si in range(900):
                if len(events) >= n_target:
                    break
                seed = seed_base + si
                rng = np.random.default_rng(seed + 29)
                obs = env.reset(seed=seed)
                n_warm = int(rng.integers(2, 6))
                warm_blks = []
                bad = False
                for wi in range(n_warm):
                    if dom.startswith('fetch_'):
                        ba = _fetch_expert_action(dom, obs, rng)
                        a_b = np.clip(ba[None] + rng.normal(0.0, 0.10, size=(5, adim)), -1.0, 1.0).astype(np.float32)
                    else:
                        ba = _cw_expert_action(dom, obs, rng, step_idx=wi * 5)
                        a_b = np.clip(ba[None] + rng.normal(0.0, 0.08, size=(5, adim)), -1.0, 1.0).astype(np.float32)
                    obs, _, term, trunc, info = env.step(a_b)
                    warm_blks.append(a_b)
                    if term or trunc or info.get('exec_len', 5) < 5:
                        bad = True
                        break
                if bad:
                    continue
                obs0 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in obs.items()}
                # b0 = play/perturbed action, b1/b2 = expert + alternative contact block
                b0_blks = [_sample_action_block_s59(dom, obs0, rng, mode='contact', style=int(rng.integers(0, 3))) for _ in range(3)]
                a_f0 = np.stack(b0_blks, axis=0).astype(np.float32)
                if dom.startswith('fetch_'):
                    ba = _fetch_expert_action(dom, obs0, rng)
                    a1_b0 = np.clip(ba[None] + rng.normal(0.0, 0.08, size=(5, adim)), -1.0, 1.0).astype(np.float32)
                else:
                    ba = _cw_expert_action(dom, obs0, rng, step_idx=n_warm * 5)
                    a1_b0 = np.clip(ba[None] + rng.normal(0.0, 0.06, size=(5, adim)), -1.0, 1.0).astype(np.float32)
                a2_b0 = _sample_action_block_s59(dom, obs0, rng, mode='contact', style=int(rng.integers(0, 3)))
                a_f1 = a_f0.copy(); a_f1[0] = a1_b0
                a_f2 = a_f0.copy(); a_f2[0] = a2_b0
                a_seqs = np.stack([a_f0, a_f1, a_f2], axis=0)
                obs_f, ent_f, pro_f, _, _, _, _, val_f, _ = env.rollout_fork_trajectories(a_seqs)
                if float(val_f.min()) < 0.5:
                    continue
                d01 = _max_obj_dist(dom, ent_f[0, 0], ent_f[1, 0])
                d02 = _max_obj_dist(dom, ent_f[0, 0], ent_f[2, 0])
                alt_k = 1 if d01 >= d02 else 2
                d_cf = max(d01, d02)
                d_3s = _max_obj_dist(dom, obs0['x'], ent_f[alt_k, 2])
                min_cf = 0.015 if dom == 'fetch_slide' else 0.025
                if d_cf < min_cf or d_3s < 0.02:
                    continue
                spec = dict(kind='sim_seed_prefix', seed=int(seed), warmup_blocks=warm_blks)
                # Compute exact canonical replay goals via `restore_env_to_manifest_root_s64` so MuJoCo warmstart is bit-identical at eval!
                restore_env_to_manifest_root_s64(env, dom, spec)
                o_b0_1, *_ = env.step(a_seqs[0, 0])
                restore_env_to_manifest_root_s64(env, dom, spec)
                o_alt_1, *_ = env.step(a_seqs[alt_k, 0])
                o_alt_2, *_ = env.step(a_seqs[alt_k, 1])
                o_alt_3, *_ = env.step(a_seqs[alt_k, 2])
                events.append(dict(
                    domain=dom, event_id=len(events), restore_spec=spec, obs0=obs0,
                    obj_pos_std=obj_pos_std,
                    a_b0_h1=a_seqs[0, 0].astype(np.float32),
                    obs_b0_h1=o_b0_1['obs_pad'].astype(np.float32),
                    x_b0_h1=o_b0_1['x'].astype(np.float32),
                    a_star_h1=a_seqs[alt_k, 0].astype(np.float32),
                    x_goal_h1=o_alt_1['x'].astype(np.float32),
                    obs_goal_h1=o_alt_1['obs_pad'].astype(np.float32),
                    a_star_3blk=a_seqs[alt_k, :3].astype(np.float32),
                    x_goal_h3=o_alt_3['x'].astype(np.float32),
                    obs_goal_h3=o_alt_3['obs_pad'].astype(np.float32),
                    cf_contrast_h1=float(_max_obj_dist(dom, o_b0_1['x'], o_alt_1['x'])),
                ))

        # Exact attainability check on first 4 events!
        max_r_h1, max_r_h3 = 0.0, 0.0
        for ev in events[:4]:
            restore_env_to_manifest_root_s64(env, dom, ev['restore_spec'])
            o1, *_ = env.step(ev['a_star_h1'])
            max_r_h1 = max(max_r_h1, _max_obj_dist(dom, o1['x'], ev['x_goal_h1']))
            restore_env_to_manifest_root_s64(env, dom, ev['restore_spec'])
            o3 = None
            for hi in range(3):
                o3, *_ = env.step(ev['a_star_3blk'][hi])
            max_r_h3 = max(max_r_h3, _max_obj_dist(dom, o3['x'], ev['x_goal_h3']))
        assert len(events) == n_target, f'{dom}: cf_rewind collected {len(events)} < {n_target}'
        assert max_r_h1 < 1e-4 and max_r_h3 < 1e-4, f'{dom}: rewind replay err ({max_r_h1}, {max_r_h3})'
        print(
            f'  [CF-REWIND-S64] {dom:15s}: N={len(events):2d} | mean_cf_h1={np.mean([e["cf_contrast_h1"] for e in events]):.3f} '
            f'| replay_err=(H1:{max_r_h1:.1e}, H3:{max_r_h3:.1e})',
            flush=True,
        )
    finally:
        env.close()
    return dom, events


def collect_all_manifests_s64(n_fork25: int = 32, n_rewind: int = 48, n_official: int = 32, workers: int = 8):
    DATA_S64.mkdir(parents=True, exist_ok=True)
    RES_S64.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    with ProcessPoolExecutor(max_workers=min(workers, len(OFFICIAL_DOMAINS_S54))) as ex:
        f25_pairs = list(ex.map(_collect_fork25_domain, OFFICIAL_DOMAINS_S54, [n_fork25] * len(OFFICIAL_DOMAINS_S54)))
        cfr_pairs = list(ex.map(_collect_cf_rewind_domain, OFFICIAL_DOMAINS_S54, [n_rewind] * len(OFFICIAL_DOMAINS_S54)))

    manifest_fork25 = {d: eps for d, eps in f25_pairs}
    manifest_rewind = {d: evs for d, evs in cfr_pairs}
    manifest_official = {
        d: [8200000 + DOMAIN_TO_ID[d] * 10000 + i for i in range(n_official)]
        for d in OFFICIAL_DOMAINS_S54
    }

    torch.save(manifest_fork25, DATA_S64 / 'manifest_fork25_s64.pt')
    torch.save(manifest_rewind, DATA_S64 / 'manifest_cf_rewind_s64.pt')
    torch.save(manifest_official, DATA_S64 / 'manifest_official_task_s64.pt')

    audit = dict(
        wall_sec=float(time.monotonic() - t0),
        n_fork25_per_dom=int(n_fork25),
        n_cf_rewind_per_dom=int(n_rewind),
        n_official_task_per_dom=int(n_official),
        domains={
            d: dict(
                fork25_n=len(manifest_fork25[d]),
                fork25_mean_init_dist=float(np.mean([e['init_goal_dist'] for e in manifest_fork25[d]])),
                cf_rewind_n=len(manifest_rewind[d]),
                cf_rewind_mean_h1_contrast=float(np.mean([e['cf_contrast_h1'] for e in manifest_rewind[d]])),
                official_seeds_range=[manifest_official[d][0], manifest_official[d][-1]],
            )
            for d in OFFICIAL_DOMAINS_S54
        },
    )
    dump_strict_json(RES_S64 / 'manifest_audit_s64.json', audit)
    print(f'[MANIFESTS-S64 DONE] Saved all 3 protocols in {time.monotonic()-t0:.1f}s -> {DATA_S64}', flush=True)
    return audit


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-fork25', type=int, default=32)
    ap.add_argument('--n-rewind', type=int, default=48)
    ap.add_argument('--n-official', type=int, default=32)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    collect_all_manifests_s64(args.n_fork25, args.n_rewind, args.n_official, args.workers)
