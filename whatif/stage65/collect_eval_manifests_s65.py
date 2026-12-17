"""Stage 65 8-Way-Disjoint 3-Protocol Control Manifest Collector + 100%-Coverage Replay & Intersection Auditor.

Closes ALL Stage 64 manifest audit findings:
  1. Strict 8-way mutually disjoint episode/seed pools (ZERO overlap across `train`, `val`, `test_probe_fit`,
     `test_probe_eval`, `p1_fork25`, `p2_cf_rewind`, `p3_test`, `p3_online`):
       - `pusht`: `P1 = eps 195..199`, `P2 = eps 200..205` (train 0..179, val 180..186, test+probe 187..194)
       - `ogbench_single/double`: `P1 = val.npz eps 70..84`, `P2 = val.npz eps 85..99` (val 0..39, test+probe 40..69)
       - `fetch_* / cw_*`: `P1 = 9100000+`, `P2 = 9200000+`, `P3_test = 9300000+`, `P3_online = 9400000+` (+10,000 * domain_id)
  2. Deterministic OGBench external goal locking DURING collection itself (`restore_spec['ogb_goal_ob']`) ->
     eliminates 100% of OGBench root-vs-factual goal-arm mismatches inside the frozen manifest itself!
  3. Checks `term`, `trunc`, and `exec_len == 5` on EVERY step of P1/P2 goal generation.
  4. Runs **100%-coverage (256/256 P1 + 384/384 P2)** live simulator replay verification separating dynamic obs,
     3-frame history, OGBench external goal field, execution length, and passive-object endpoint error, saved to
     `results/stage65/manifest_replay_audit_s65.json` alongside the complete 8x8 split intersection matrix!
  5. Explicitly records each domain's true trajectory source (`official_human_demo_zarr` for PushT,
     `official_play_val_npz` for OGBench, `noisy_scripted_controller` for Fetch/CausalWorld).
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from whatif.stage54.official_envs_s54 import DOMAIN_TO_ID, OFFICIAL_DOMAINS_S54
from whatif.stage59.collect_official_s59 import _sample_action_block_s59
from whatif.stage59.official_envs_s59 import BLOCK_STEPS_S59, GOAL_TOL_PHYS_S59, OFFICIAL_SPEC_S59
from whatif.stage60.collect_expert_subgoals_s60 import _cw_expert_action, _fetch_expert_action
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage63.collect_official_s63 import RAW_OGB_DIR, RAW_PUSHT_NPZ, OfficialEnvS63, _sample_block1_forks
from whatif.stage64.collect_eval_manifests_s64 import (
    _max_obj_dist,
    _obj_slots,
    restore_env_to_manifest_root_s64,
)
from whatif.stage65.collect_official_s65 import (
    DATA_S65,
    OGB_VALNPZ_SPLIT_RANGES_S65,
    PUSHT_SPLIT_RANGES_S65,
    RES_S65,
)

TRAJ_SOURCE_S65 = {
    'pusht': 'official_human_demo_zarr',
    'ogbench_single': 'official_play_val_npz',
    'ogbench_double': 'official_play_val_npz',
    'fetch_push': 'noisy_scripted_controller',
    'fetch_slide': 'noisy_scripted_controller',
    'cw_pushing': 'noisy_scripted_controller',
    'cw_picking': 'noisy_scripted_controller',
    'cw_stacking2': 'noisy_scripted_controller',
}


def _split_dyn_and_goal_obs(dom: str, obs_pad: np.ndarray):
    obs_dim = int(OFFICIAL_SPEC_S59[dom]['obs_dim'])
    if dom in ('ogbench_single', 'ogbench_double'):
        half = obs_dim // 2
        return obs_pad[..., :half], obs_pad[..., half:obs_dim]
    return obs_pad[..., :obs_dim], None


def restore_env_s65(env: OfficialEnvS63, domain: str, restore_spec: dict, ogb_goal_ob_override=None):
    og = ogb_goal_ob_override if ogb_goal_ob_override is not None else restore_spec.get('ogb_goal_ob', None)
    if restore_spec.get('kind') == 'ogbench_official':
        # Deterministic MuJoCo reset: clears random unseeded `qacc_warmstart` & `ctrl` left by `CubeEnv.reset()`!
        import mujoco
        env.reset(seed=0)
        u = env._env.unwrapped
        if og is not None:
            u._cur_goal_ob = np.asarray(og, dtype=np.float64).copy()
            env._last_goal = np.asarray(og, dtype=np.float32).copy()
        mujoco.mj_resetData(u._model, u._data)
        qpos_w = np.asarray(restore_spec['warmup_qpos'], dtype=np.float64)
        qvel_w = np.asarray(restore_spec['warmup_qvel'], dtype=np.float64)
        act_w = np.asarray(restore_spec['warmup_act'], dtype=np.float32)
        a_h0 = np.asarray(restore_spec['hist_block_0'], dtype=np.float32)
        a_h1 = np.asarray(restore_spec['hist_block_1'], dtype=np.float32)
        o_m10, e_m10, w_done = env.ogb_warmup_to_frame(qpos_w, qvel_w, act_w)
        if w_done:
            raise RuntimeError(f'OGB warmup terminated prematurely on {domain} ep={restore_spec.get("ep_id")}')
        o_m5, _, tm_m5, tr_m5, _, _, _, ex_m5, e_m5, _, _ = env._step_mujoco_once(a_h0)
        if tm_m5 or tr_m5 or int(ex_m5) != 5:
            raise RuntimeError(f'OGB hist_block_0 terminated/short on {domain}: term={tm_m5} trunc={tr_m5} exec_len={ex_m5}')
        o_t, _, tm_t, tr_t, _, _, _, ex_t, e_t, _, _ = env._step_mujoco_once(a_h1)
        if tm_t or tr_t or int(ex_t) != 5:
            raise RuntimeError(f'OGB hist_block_1 terminated/short on {domain}: term={tm_t} trunc={tr_t} exec_len={ex_t}')
        from whatif.stage64.collect_eval_manifests_s64 import _pack_obs_dict_from_hist
        obs_d = _pack_obs_dict_from_hist(domain, [o_m10, o_m5, o_t], [e_m10, e_m5, e_t], np.stack([a_h0, a_h1], axis=0), e_t)
        env._last_obs = o_t
        env._last_ent = e_t
        env._obs_hist = obs_d['obs_hist'].copy()
        env._ent_hist = obs_d['ent_hist'].copy()
        env._pro_hist = obs_d['pro_hist'].copy()
        env._act_hist_raw = obs_d['act_hist_raw'].copy()
        env._act_hist_node = obs_d['act_hist_node'].copy()
        env._hist_valid = obs_d['hist_valid'].copy()
        cur = env._env
        while cur is not None:
            if hasattr(cur, '_elapsed_steps'):
                cur._elapsed_steps = 0
            cur = getattr(cur, 'env', None)
        env.step_count = 0
        return obs_d
    if restore_spec.get('kind') == 'pusht_official':
        from whatif.stage64.collect_eval_manifests_s64 import _pack_obs_dict_from_hist
        env.reset(seed=0)
        st0 = np.asarray(restore_spec['start_state_5d'], dtype=np.float32)
        acts_pre = np.asarray(restore_spec['prefix_native_actions'], dtype=np.float32)
        n_pre = int(len(acts_pre))
        max_native = int(env.max_steps) * BLOCK_STEPS_S59
        if n_pre < 2 * BLOCK_STEPS_S59 or n_pre >= max_native:
            raise RuntimeError(f'PushT prefix length out of bounds: len={n_pre} (expected 10 <= len < {max_native})')
        o0, e0 = env.pusht_set_state(st0)
        obs_b, ent_b = [o0], [e0]
        exec_native = 0
        for t in range(n_pre):
            o_n, e_n, done_n = env.pusht_step_native1(acts_pre[t])
            exec_native += 1
            trunc_n = (exec_native >= max_native)
            if done_n or trunc_n:
                raise RuntimeError(
                    f'PushT prefix terminated/truncated at step {t}/{n_pre}: done={done_n} trunc={trunc_n} exec={exec_native}'
                )
            obs_b.append(o_n)
            ent_b.append(e_n)
        if exec_native != n_pre:
            raise RuntimeError(f'PushT prefix short execution: exec={exec_native} != {n_pre}')
        t_cur = exec_native
        a_h0 = np.clip(acts_pre[t_cur - 10:t_cur - 5] / 256.0 - 1.0, -1.0, 1.0).astype(np.float32)
        a_h1 = np.clip(acts_pre[t_cur - 5:t_cur] / 256.0 - 1.0, -1.0, 1.0).astype(np.float32)
        obs_d = _pack_obs_dict_from_hist(
            domain,
            [obs_b[t_cur - 10], obs_b[t_cur - 5], obs_b[t_cur]],
            [ent_b[t_cur - 10], ent_b[t_cur - 5], ent_b[t_cur]],
            np.stack([a_h0, a_h1], axis=0),
            ent_b[t_cur],
        )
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

    if restore_spec.get('kind') == 'sim_seed_prefix':
        obs = env.reset(seed=int(restore_spec['seed']))
        for bi, a_blk in enumerate(restore_spec['warmup_blocks']):
            obs, _, tm_w, tr_w, inf_w = env.step(np.asarray(a_blk, dtype=np.float32))
            ex_w = int(inf_w.get('exec_len', 5))
            if tm_w or tr_w or ex_w != 5:
                raise RuntimeError(
                    f'sim_seed_prefix warmup terminated/short on {domain} seed={restore_spec["seed"]} blk={bi}: '
                    f'term={tm_w} trunc={tr_w} exec_len={ex_w}'
                )
        cur = getattr(env, '_env', None)
        while cur is not None:
            if hasattr(cur, '_elapsed_steps'):
                cur._elapsed_steps = 0
            cur = getattr(cur, 'env', None)
        env.step_count = 0
        return obs

    raise ValueError(f'Unknown restore_spec kind: {restore_spec.get("kind")}')


def _collect_fork25_domain_s65(dom: str, n_target: int = 32):
    spec_tol = GOAL_TOL_PHYS_S59[dom]
    tol_norm = float(spec_tol['pos_tol']) / float(spec_tol['scale_to_phys'])
    min_disp = max(1.35 * tol_norm, 0.15)
    env = OfficialEnvS63(dom, frameskip=BLOCK_STEPS_S59)
    eps_out = []
    try:
        if dom == 'pusht':
            z = np.load(RAW_PUSHT_NPZ)
            st_all, ac_all, ee_all = z['state'], z['action'], z['episode_ends']
            lo_e, hi_e = PUSHT_SPLIT_RANGES_S65['p1_fork25']
            rng = np.random.default_rng(65001)
            cands = []
            for ei in range(lo_e, hi_e):
                s0 = 0 if ei == 0 else int(ee_all[ei - 1])
                s1 = int(ee_all[ei])
                if s1 - s0 < 40:
                    continue
                for rel_t in range(10, s1 - s0 - 26, 3):
                    cands.append((ei, s0, rel_t))
            rng.shuffle(cands)
            for ei, s0, rel_t in cands:
                if len(eps_out) >= n_target:
                    break
                spec = dict(
                    kind='pusht_official', ep_id=int(ei), rel_t=int(rel_t),
                    start_state_5d=st_all[s0].astype(np.float32),
                    prefix_native_actions=ac_all[s0:s0 + rel_t].astype(np.float32),
                )
                obs0 = restore_env_s65(env, dom, spec)
                exp_blks = np.clip(ac_all[s0 + rel_t:s0 + rel_t + 25] / 256.0 - 1.0, -1.0, 1.0).reshape(5, 5, 2).astype(np.float32)
                obs_cur = obs0
                ok = True
                for hi in range(5):
                    obs_cur, _, term, trunc, info = env.step(exp_blks[hi])
                    if term or trunc or int(info.get('exec_len', 5)) < 5:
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
                    trajectory_source=TRAJ_SOURCE_S65[dom],
                    restore_spec=spec, obs0=obs0,
                    o_goal=obs_cur['official_obs'].astype(np.float32),
                    o_goal_pad=obs_cur['obs_pad'].astype(np.float32),
                    x_goal=obs_cur['x'].astype(np.float32),
                    goal_blocks=gb, expert_actions_5blk=exp_blks, init_goal_dist=disp,
                ))

        elif dom in ('ogbench_single', 'ogbench_double'):
            ds_base = 'cube-single-play-v0' if dom == 'ogbench_single' else 'cube-double-play-v0'
            z = np.load(RAW_OGB_DIR / f'{ds_base}-val.npz')
            acts_all, qpos_all, qvel_all, terms_all = z['actions'].astype(np.float32), z['qpos'], z['qvel'], z['terminals']
            ep_ends = np.where(terms_all > 0.5)[0] + 1
            ep_starts = np.r_[0, ep_ends[:-1]]
            lo_e, hi_e = OGB_VALNPZ_SPLIT_RANGES_S65['p1_fork25']
            rng = np.random.default_rng(65002 + DOMAIN_TO_ID[dom])
            cands = []
            for ei in range(lo_e, hi_e):
                s0, s1 = int(ep_starts[ei]), int(ep_ends[ei])
                for rel_t in range(15, s1 - s0 - 30, 12):
                    cands.append((ei, s0, rel_t))
            rng.shuffle(cands)
            for ei, s0, rel_t in cands:
                if len(eps_out) >= n_target:
                    break
                idx_m10, idx_t = s0 + rel_t - 10, s0 + rel_t
                # Lock a deterministic canonical OGBench external goal vector INSIDE restore_spec!
                env.reset(seed=0)
                canon_goal = env._last_goal.astype(np.float32).copy()
                spec = dict(
                    kind='ogbench_official', ep_id=100000 + int(ei), rel_t=int(rel_t),
                    warmup_qpos=qpos_all[idx_m10 - 1].astype(np.float64),
                    warmup_qvel=qvel_all[idx_m10 - 1].astype(np.float64),
                    warmup_act=acts_all[idx_m10 - 1].astype(np.float32),
                    hist_block_0=np.clip(acts_all[idx_m10:idx_m10 + 5], -1.0, 1.0).astype(np.float32),
                    hist_block_1=np.clip(acts_all[idx_m10 + 5:idx_m10 + 10], -1.0, 1.0).astype(np.float32),
                    ogb_goal_ob=canon_goal,
                )
                obs0 = restore_env_s65(env, dom, spec)
                exp_blks = np.clip(acts_all[idx_t:idx_t + 25], -1.0, 1.0).reshape(5, 5, -1).astype(np.float32)
                obs_cur = obs0
                ok = True
                for hi in range(5):
                    obs_cur, _, term, trunc, info = env.step(exp_blks[hi])
                    if term or trunc or int(info.get('exec_len', 5)) < 5:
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
                    trajectory_source=TRAJ_SOURCE_S65[dom],
                    restore_spec=spec, obs0=obs0,
                    o_goal=obs_cur['official_obs'].astype(np.float32),
                    o_goal_pad=obs_cur['obs_pad'].astype(np.float32),
                    x_goal=obs_cur['x'].astype(np.float32),
                    goal_blocks=gb, expert_actions_5blk=exp_blks, init_goal_dist=disp,
                ))

        else:
            seed_base = 9100000 + DOMAIN_TO_ID[dom] * 10000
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
                    if term or trunc or int(info.get('exec_len', 5)) < 5:
                        bad = True
                        break
                if bad:
                    continue
                spec = dict(kind='sim_seed_prefix', seed=int(seed), warmup_blocks=warm_blks)
                # Canonical reset via restore_env_s65 so TimeLimit & warmstart match evaluation bit-for-bit!
                obs0 = restore_env_s65(env, dom, spec)
                exp_blks = []
                obs_cur = obs0
                for hi in range(5):
                    if dom.startswith('fetch_'):
                        ba = _fetch_expert_action(dom, obs_cur, rng)
                        a_b = np.clip(ba[None] + rng.normal(0.0, 0.06, size=(5, len(ba))), -1.0, 1.0).astype(np.float32)
                    else:
                        ba = _cw_expert_action(dom, obs_cur, rng, step_idx=(n_warm + hi) * 5)
                        a_b = np.clip(ba[None] + rng.normal(0.0, 0.05, size=(5, len(ba))), -1.0, 1.0).astype(np.float32)
                    obs_cur, _, term, trunc, info = env.step(a_b)
                    exp_blks.append(a_b)
                    if term or trunc or int(info.get('exec_len', 5)) < 5:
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
                eps_out.append(dict(
                    domain=dom, ep_id=len(eps_out), source_ep=int(seed), rel_t=int(n_warm),
                    trajectory_source=TRAJ_SOURCE_S65[dom],
                    restore_spec=spec, obs0=obs0,
                    o_goal=obs_cur['official_obs'].astype(np.float32),
                    o_goal_pad=obs_cur['obs_pad'].astype(np.float32),
                    x_goal=obs_cur['x'].astype(np.float32),
                    goal_blocks=gb, expert_actions_5blk=np.stack(exp_blks, axis=0).astype(np.float32),
                    init_goal_dist=disp,
                ))

        assert len(eps_out) == n_target, f'{dom}: collected {len(eps_out)} < {n_target}'

        # 100%-COVERAGE REPLAY VERIFICATION (ALL 32/32 episodes, separate dyn/hist/goal/exec_len/obj errors!)
        per_case = []
        for ep in eps_out:
            o_r = restore_env_s65(env, dom, ep['restore_spec'])
            d0_ref, g0_ref = _split_dyn_and_goal_obs(dom, ep['obs0']['obs_pad'])
            d0_rep, g0_rep = _split_dyn_and_goal_obs(dom, o_r['obs_pad'])
            hd_ref, hg_ref = _split_dyn_and_goal_obs(dom, ep['obs0']['obs_hist'])
            hd_rep, hg_rep = _split_dyn_and_goal_obs(dom, o_r['obs_hist'])
            root_dyn_err = float(np.abs(d0_ref - d0_rep).max())
            root_goal_err = float(np.abs(g0_ref - g0_rep).max()) if g0_ref is not None else 0.0
            hist_ent_err = float(np.abs(ep['obs0']['ent_hist'] - o_r['ent_hist']).max())
            hist_pro_err = float(np.abs(ep['obs0']['pro_hist'] - o_r['pro_hist']).max())
            hist_obs_dyn_err = float(np.abs(hd_ref - hd_rep).max())

            oc = o_r
            exec_lens = []
            any_early = False
            for hi in range(5):
                oc, _, term, trunc, info = env.step(ep['expert_actions_5blk'][hi])
                exec_lens.append(int(info.get('exec_len', 5)))
                if term or trunc:
                    any_early = True
                    break
            de_ref, ge_ref = _split_dyn_and_goal_obs(dom, ep['o_goal_pad'])
            de_rep, ge_rep = _split_dyn_and_goal_obs(dom, oc['obs_pad'])
            end_dyn_err = float(np.abs(de_ref - de_rep).max())
            end_goal_err = float(np.abs(ge_ref - ge_rep).max()) if ge_ref is not None else 0.0
            obj_err = float(_max_obj_dist(dom, oc['x'], ep['x_goal']))
            per_case.append(dict(
                ep_id=int(ep['ep_id']), source_ep=int(ep['source_ep']),
                root_dyn_err=root_dyn_err, root_goal_err=root_goal_err,
                hist_ent_err=hist_ent_err, hist_pro_err=hist_pro_err, hist_obs_dyn_err=hist_obs_dyn_err,
                end_dyn_err=end_dyn_err, end_goal_err=end_goal_err, obj_end_err=obj_err,
                exec_lens=exec_lens, any_early_term=bool(any_early),
            ))
        max_obj = max(c['obj_end_err'] for c in per_case)
        max_dyn = max(max(c['root_dyn_err'], c['end_dyn_err']) for c in per_case)
        max_goal = max(max(c['root_goal_err'], c['end_goal_err']) for c in per_case)
        n_bad_len = sum(1 for c in per_case if any(x != 5 for x in c['exec_lens']) or c['any_early_term'])
        assert max_obj < 1e-4 and max_dyn < 1e-4 and max_goal < 1e-5 and n_bad_len == 0, (
            f'P1 100% audit failed on {dom}: obj={max_obj}, dyn={max_dyn}, goal={max_goal}, bad_len={n_bad_len}'
        )
        print(
            f'  [P1-S65 100%-AUDITED] {dom:15s}: N={len(eps_out)}/32 | max_obj={max_obj:.2e} max_dyn={max_dyn:.2e} '
            f'max_goal={max_goal:.2e} bad_len={n_bad_len}',
            flush=True,
        )
    finally:
        env.close()
    return dom, eps_out, per_case


def _collect_cf_rewind_domain_s65(dom: str, n_target: int = 48):
    d_tr = torch.load(DATA_S65 / f'{dom}_train.pt', map_location='cpu', weights_only=False)
    oi = _obj_slots(dom)
    p_tr = d_tr['ent_fut'][:, 0, :, oi, :3].float().reshape(-1, len(oi) * 3)
    obj_pos_std = p_tr.std(dim=0).clamp_min(1e-3).numpy().astype(np.float32)

    adim = int(OFFICIAL_SPEC_S59[dom]['act_dim'])
    env = OfficialEnvS63(dom, frameskip=BLOCK_STEPS_S59)
    events = []
    try:
        if dom == 'pusht':
            z = np.load(RAW_PUSHT_NPZ)
            st_all, ac_all, ee_all = z['state'], z['action'], z['episode_ends']
            lo_e, hi_e = PUSHT_SPLIT_RANGES_S65['p2_cf_rewind']
            pool_blks = []
            for ei in range(lo_e, hi_e):
                s0 = 0 if ei == 0 else int(ee_all[ei - 1])
                s1 = int(ee_all[ei])
                for t in range(s0, s1 - 5, 5):
                    pool_blks.append(np.clip(ac_all[t:t + 5] / 256.0 - 1.0, -1.0, 1.0).astype(np.float32))
            pool_blks = np.stack(pool_blks, axis=0)
            rng = np.random.default_rng(65101)
            cands = []
            for ei in range(lo_e, hi_e):
                s0 = 0 if ei == 0 else int(ee_all[ei - 1])
                s1 = int(ee_all[ei])
                for rel_t in range(10, s1 - s0 - 16, 2):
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
                obs0 = restore_env_s65(env, dom, spec)
                a_f0 = np.clip(ac_all[s0 + rel_t:s0 + rel_t + 15] / 256.0 - 1.0, -1.0, 1.0).reshape(3, 5, 2).astype(np.float32)
                a1_b0, a2_b0 = _sample_block1_forks(a_f0[0], pool_blks, rng, dom)
                a_f1 = a_f0.copy(); a_f1[0] = a1_b0
                a_f2 = a_f0.copy(); a_f2[0] = a2_b0
                a_seqs = np.stack([a_f0, a_f1, a_f2], axis=0)
                obs_f, ent_f, _, _, _, _, _, val_f, _ = env.rollout_fork_trajectories(a_seqs)
                if float(val_f.min()) < 0.5:
                    continue
                d01 = _max_obj_dist(dom, ent_f[0, 0], ent_f[1, 0])
                d02 = _max_obj_dist(dom, ent_f[0, 0], ent_f[2, 0])
                alt_k = 1 if d01 >= d02 else 2
                if max(d01, d02) < 0.025 or _max_obj_dist(dom, obs0['x'], ent_f[alt_k, 2]) < 0.03:
                    continue
                restore_env_s65(env, dom, spec)
                o_b0_1, _, tm0, tr0, inf0 = env.step(a_seqs[0, 0])
                if tm0 or tr0 or int(inf0.get('exec_len', 5)) < 5:
                    continue
                restore_env_s65(env, dom, spec)
                alt_obs = []
                bad_alt = False
                for _bi in range(3):
                    _oa, _, _tm, _tr, _inf = env.step(a_seqs[alt_k, _bi])
                    alt_obs.append(_oa)
                    if _tm or _tr or int(_inf.get('exec_len', 5)) < 5:
                        bad_alt = True
                        break
                if bad_alt or len(alt_obs) < 3:
                    continue
                o_alt_1, o_alt_2, o_alt_3 = alt_obs[0], alt_obs[1], alt_obs[2]
                events.append(dict(
                    domain=dom, event_id=len(events), source_ep=int(ei), rel_t=int(rel_t),
                    trajectory_source=TRAJ_SOURCE_S65[dom], restore_spec=spec, obs0=obs0,
                    obj_pos_std=obj_pos_std,
                    a_b0_h1=a_seqs[0, 0].astype(np.float32), obs_b0_h1=o_b0_1['obs_pad'].astype(np.float32),
                    x_b0_h1=o_b0_1['x'].astype(np.float32),
                    a_star_h1=a_seqs[alt_k, 0].astype(np.float32), x_goal_h1=o_alt_1['x'].astype(np.float32),
                    obs_goal_h1=o_alt_1['obs_pad'].astype(np.float32),
                    a_star_3blk=a_seqs[alt_k, :3].astype(np.float32), x_goal_h3=o_alt_3['x'].astype(np.float32),
                    obs_goal_h3=o_alt_3['obs_pad'].astype(np.float32),
                    cf_contrast_h1=float(_max_obj_dist(dom, o_b0_1['x'], o_alt_1['x'])),
                ))

        elif dom in ('ogbench_single', 'ogbench_double'):
            ds_base = 'cube-single-play-v0' if dom == 'ogbench_single' else 'cube-double-play-v0'
            z = np.load(RAW_OGB_DIR / f'{ds_base}-val.npz')
            acts_all, qpos_all, qvel_all, terms_all = z['actions'].astype(np.float32), z['qpos'], z['qvel'], z['terminals']
            ep_ends = np.where(terms_all > 0.5)[0] + 1
            ep_starts = np.r_[0, ep_ends[:-1]]
            lo_e, hi_e = OGB_VALNPZ_SPLIT_RANGES_S65['p2_cf_rewind']
            rng = np.random.default_rng(65102 + DOMAIN_TO_ID[dom])
            pool_blks = []
            for ei in range(lo_e, hi_e):
                s0, s1 = int(ep_starts[ei]), int(ep_ends[ei])
                for t in range(s0, s1 - 5, 25):
                    pool_blks.append(np.clip(acts_all[t:t + 5], -1.0, 1.0).astype(np.float32))
            pool_blks = np.stack(pool_blks, axis=0)
            cands = []
            for ei in range(lo_e, hi_e):
                s0, s1 = int(ep_starts[ei]), int(ep_ends[ei])
                for rel_t in range(15, s1 - s0 - 20, 12):
                    cands.append((ei, s0, rel_t))
            rng.shuffle(cands)
            for ei, s0, rel_t in cands:
                if len(events) >= n_target:
                    break
                idx_m10, idx_t = s0 + rel_t - 10, s0 + rel_t
                env.reset(seed=0)
                canon_goal = env._last_goal.astype(np.float32).copy()
                spec = dict(
                    kind='ogbench_official', ep_id=100000 + int(ei), rel_t=int(rel_t),
                    warmup_qpos=qpos_all[idx_m10 - 1].astype(np.float64),
                    warmup_qvel=qvel_all[idx_m10 - 1].astype(np.float64),
                    warmup_act=acts_all[idx_m10 - 1].astype(np.float32),
                    hist_block_0=np.clip(acts_all[idx_m10:idx_m10 + 5], -1.0, 1.0).astype(np.float32),
                    hist_block_1=np.clip(acts_all[idx_m10 + 5:idx_m10 + 10], -1.0, 1.0).astype(np.float32),
                    ogb_goal_ob=canon_goal,
                )
                obs0 = restore_env_s65(env, dom, spec)
                a_f0 = np.clip(acts_all[idx_t:idx_t + 15], -1.0, 1.0).reshape(3, 5, adim).astype(np.float32)
                a1_b0, a2_b0 = _sample_block1_forks(a_f0[0], pool_blks, rng, dom)
                a_f1 = a_f0.copy(); a_f1[0] = a1_b0
                a_f2 = a_f0.copy(); a_f2[0] = a2_b0
                a_seqs = np.stack([a_f0, a_f1, a_f2], axis=0)
                obs_f, ent_f, _, _, _, _, _, val_f, _ = env.rollout_fork_trajectories(a_seqs)
                if float(val_f.min()) < 0.5:
                    continue
                d01 = _max_obj_dist(dom, ent_f[0, 0], ent_f[1, 0])
                d02 = _max_obj_dist(dom, ent_f[0, 0], ent_f[2, 0])
                alt_k = 1 if d01 >= d02 else 2
                if max(d01, d02) < 0.025 or _max_obj_dist(dom, obs0['x'], ent_f[alt_k, 2]) < 0.03:
                    continue
                restore_env_s65(env, dom, spec)
                o_b0_1, _, tm0, tr0, inf0 = env.step(a_seqs[0, 0])
                if tm0 or tr0 or int(inf0.get('exec_len', 5)) < 5:
                    continue
                restore_env_s65(env, dom, spec)
                alt_obs = []
                bad_alt = False
                for _bi in range(3):
                    _oa, _, _tm, _tr, _inf = env.step(a_seqs[alt_k, _bi])
                    alt_obs.append(_oa)
                    if _tm or _tr or int(_inf.get('exec_len', 5)) < 5:
                        bad_alt = True
                        break
                if bad_alt or len(alt_obs) < 3:
                    continue
                o_alt_1, o_alt_2, o_alt_3 = alt_obs[0], alt_obs[1], alt_obs[2]
                events.append(dict(
                    domain=dom, event_id=len(events), source_ep=100000 + int(ei), rel_t=int(rel_t),
                    trajectory_source=TRAJ_SOURCE_S65[dom], restore_spec=spec, obs0=obs0,
                    obj_pos_std=obj_pos_std,
                    a_b0_h1=a_seqs[0, 0].astype(np.float32), obs_b0_h1=o_b0_1['obs_pad'].astype(np.float32),
                    x_b0_h1=o_b0_1['x'].astype(np.float32),
                    a_star_h1=a_seqs[alt_k, 0].astype(np.float32), x_goal_h1=o_alt_1['x'].astype(np.float32),
                    obs_goal_h1=o_alt_1['obs_pad'].astype(np.float32),
                    a_star_3blk=a_seqs[alt_k, :3].astype(np.float32), x_goal_h3=o_alt_3['x'].astype(np.float32),
                    obs_goal_h3=o_alt_3['obs_pad'].astype(np.float32),
                    cf_contrast_h1=float(_max_obj_dist(dom, o_b0_1['x'], o_alt_1['x'])),
                ))

        else:
            seed_base = 9200000 + DOMAIN_TO_ID[dom] * 10000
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
                    if term or trunc or int(info.get('exec_len', 5)) < 5:
                        bad = True
                        break
                if bad:
                    continue
                spec = dict(kind='sim_seed_prefix', seed=int(seed), warmup_blocks=warm_blks)
                obs0 = restore_env_s65(env, dom, spec)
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
                obs_f, ent_f, _, _, _, _, _, val_f, _ = env.rollout_fork_trajectories(a_seqs)
                if float(val_f.min()) < 0.5:
                    continue
                d01 = _max_obj_dist(dom, ent_f[0, 0], ent_f[1, 0])
                d02 = _max_obj_dist(dom, ent_f[0, 0], ent_f[2, 0])
                alt_k = 1 if d01 >= d02 else 2
                min_cf = 0.015 if dom == 'fetch_slide' else 0.025
                if max(d01, d02) < min_cf or _max_obj_dist(dom, obs0['x'], ent_f[alt_k, 2]) < 0.02:
                    continue
                restore_env_s65(env, dom, spec)
                o_b0_1, _, tm0, tr0, inf0 = env.step(a_seqs[0, 0])
                if tm0 or tr0 or int(inf0.get('exec_len', 5)) < 5:
                    continue
                restore_env_s65(env, dom, spec)
                alt_obs = []
                bad_alt = False
                for _bi in range(3):
                    _oa, _, _tm, _tr, _inf = env.step(a_seqs[alt_k, _bi])
                    alt_obs.append(_oa)
                    if _tm or _tr or int(_inf.get('exec_len', 5)) < 5:
                        bad_alt = True
                        break
                if bad_alt or len(alt_obs) < 3:
                    continue
                o_alt_1, o_alt_2, o_alt_3 = alt_obs[0], alt_obs[1], alt_obs[2]
                events.append(dict(
                    domain=dom, event_id=len(events), source_ep=int(seed), rel_t=int(n_warm),
                    trajectory_source=TRAJ_SOURCE_S65[dom], restore_spec=spec, obs0=obs0,
                    obj_pos_std=obj_pos_std,
                    a_b0_h1=a_seqs[0, 0].astype(np.float32), obs_b0_h1=o_b0_1['obs_pad'].astype(np.float32),
                    x_b0_h1=o_b0_1['x'].astype(np.float32),
                    a_star_h1=a_seqs[alt_k, 0].astype(np.float32), x_goal_h1=o_alt_1['x'].astype(np.float32),
                    obs_goal_h1=o_alt_1['obs_pad'].astype(np.float32),
                    a_star_3blk=a_seqs[alt_k, :3].astype(np.float32), x_goal_h3=o_alt_3['x'].astype(np.float32),
                    obs_goal_h3=o_alt_3['obs_pad'].astype(np.float32),
                    cf_contrast_h1=float(_max_obj_dist(dom, o_b0_1['x'], o_alt_1['x'])),
                ))

        assert len(events) == n_target, f'{dom}: collected {len(events)} < {n_target}'

        # 100%-COVERAGE REPLAY VERIFICATION (ALL 48/48 events, separate dyn/hist/goal/exec_len/obj errors!)
        per_case = []
        for ev in events:
            o_r = restore_env_s65(env, dom, ev['restore_spec'])
            d0_ref, g0_ref = _split_dyn_and_goal_obs(dom, ev['obs0']['obs_pad'])
            d0_rep, g0_rep = _split_dyn_and_goal_obs(dom, o_r['obs_pad'])
            hd_ref, _ = _split_dyn_and_goal_obs(dom, ev['obs0']['obs_hist'])
            hd_rep, _ = _split_dyn_and_goal_obs(dom, o_r['obs_hist'])
            root_dyn_err = float(np.abs(d0_ref - d0_rep).max())
            root_goal_err = float(np.abs(g0_ref - g0_rep).max()) if g0_ref is not None else 0.0
            hist_ent_err = float(np.abs(ev['obs0']['ent_hist'] - o_r['ent_hist']).max())
            hist_pro_err = float(np.abs(ev['obs0']['pro_hist'] - o_r['pro_hist']).max())
            hist_obs_dyn_err = float(np.abs(hd_ref - hd_rep).max())

            # Check factual b0 goal-tail parity inside the frozen manifest itself!
            _, gb0_ref = _split_dyn_and_goal_obs(dom, ev['obs_b0_h1'])
            manifest_root_vs_b0_goal_err = float(np.abs(g0_ref - gb0_ref).max()) if (g0_ref is not None and gb0_ref is not None) else 0.0

            # Replay H1 alternative action
            o1, _, tm1, tr1, inf1 = env.step(ev['a_star_h1'])
            h1_obj_err = float(_max_obj_dist(dom, o1['x'], ev['x_goal_h1']))
            d1_ref, g1_ref = _split_dyn_and_goal_obs(dom, ev['obs_goal_h1'])
            d1_rep, g1_rep = _split_dyn_and_goal_obs(dom, o1['obs_pad'])
            h1_dyn_err = float(np.abs(d1_ref - d1_rep).max())
            h1_goal_err = float(np.abs(g1_ref - g1_rep).max()) if g1_ref is not None else 0.0

            # Replay 3-block sequence
            restore_env_s65(env, dom, ev['restore_spec'])
            o3 = None
            ex3 = []
            any_early = bool(tm1 or tr1 or int(inf1.get('exec_len', 5)) < 5)
            for hi in range(3):
                o3, _, tmi, tri, infi = env.step(ev['a_star_3blk'][hi])
                ex3.append(int(infi.get('exec_len', 5)))
                if tmi or tri:
                    any_early = True
                    break
            h3_obj_err = float(_max_obj_dist(dom, o3['x'], ev['x_goal_h3']))
            d3_ref, g3_ref = _split_dyn_and_goal_obs(dom, ev['obs_goal_h3'])
            d3_rep, g3_rep = _split_dyn_and_goal_obs(dom, o3['obs_pad'])
            h3_dyn_err = float(np.abs(d3_ref - d3_rep).max())
            h3_goal_err = float(np.abs(g3_ref - g3_rep).max()) if g3_ref is not None else 0.0

            per_case.append(dict(
                event_id=int(ev['event_id']), source_ep=int(ev['source_ep']),
                root_dyn_err=root_dyn_err, root_goal_err=root_goal_err,
                manifest_root_vs_b0_goal_err=manifest_root_vs_b0_goal_err,
                hist_ent_err=hist_ent_err, hist_pro_err=hist_pro_err, hist_obs_dyn_err=hist_obs_dyn_err,
                h1_dyn_err=h1_dyn_err, h1_goal_err=h1_goal_err, h1_obj_err=h1_obj_err,
                h3_dyn_err=h3_dyn_err, h3_goal_err=h3_goal_err, h3_obj_err=h3_obj_err,
                exec_lens_h3=ex3, any_early_term=bool(any_early),
            ))
        max_obj = max(max(c['h1_obj_err'], c['h3_obj_err']) for c in per_case)
        max_dyn = max(max(c['root_dyn_err'], c['h1_dyn_err'], c['h3_dyn_err']) for c in per_case)
        max_goal = max(max(c['root_goal_err'], c['h1_goal_err'], c['h3_goal_err'], c['manifest_root_vs_b0_goal_err']) for c in per_case)
        n_bad_len = sum(1 for c in per_case if any(x != 5 for x in c['exec_lens_h3']) or c['any_early_term'])
        assert max_obj < 1e-4 and max_dyn < 1e-4 and max_goal < 1e-5 and n_bad_len == 0, (
            f'P2 100% audit failed on {dom}: obj={max_obj}, dyn={max_dyn}, goal={max_goal}, bad_len={n_bad_len}'
        )
        print(
            f'  [P2-S65 100%-AUDITED] {dom:15s}: N={len(events)}/48 | max_obj={max_obj:.2e} max_dyn={max_dyn:.2e} '
            f'max_goal={max_goal:.2e} bad_len={n_bad_len}',
            flush=True,
        )
    finally:
        env.close()
    return dom, events, per_case


def audit_8way_split_disjointness(manifest_fork25, manifest_rewind, manifest_official):
    """Verify ZERO episode/seed overlap across ALL 8 splits per domain!"""
    disjoint_report = {}
    all_zero = True
    for dom in OFFICIAL_DOMAINS_S54:
        tr = torch.load(DATA_S65 / f'{dom}_train.pt', map_location='cpu', weights_only=False)
        va = torch.load(DATA_S65 / f'{dom}_val.pt', map_location='cpu', weights_only=False)
        te = torch.load(DATA_S65 / f'{dom}_test.pt', map_location='cpu', weights_only=False)
        te_eps = np.unique(te['ep_seed'].numpy())
        pfit_eps = set(te_eps[:len(te_eps) // 2].tolist())
        peval_eps = set(te_eps[len(te_eps) // 2:].tolist())
        p3_on = set(9400000 + DOMAIN_TO_ID[dom] * 10000 + i for i in range(128))
        splits = {
            'train': set(tr['ep_seed'].tolist()),
            'val': set(va['ep_seed'].tolist()),
            'test_probe_fit': pfit_eps,
            'test_probe_eval': peval_eps,
            'p1_fork25': set(int(e['source_ep']) for e in manifest_fork25[dom]),
            'p2_cf_rewind': set(int(e['source_ep']) for e in manifest_rewind[dom]),
            'p3_test': set(int(s) for s in manifest_official[dom]),
            'p3_online': p3_on,
        }
        names = list(splits.keys())
        overlaps = {}
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                ov = len(splits[names[i]] & splits[names[j]])
                if ov > 0:
                    all_zero = False
                    overlaps[f'{names[i]}_x_{names[j]}'] = ov
        disjoint_report[dom] = dict(
            split_unique_episode_counts={k: len(v) for k, v in splits.items()},
            nonzero_overlaps=overlaps,
            strictly_disjoint=(len(overlaps) == 0),
        )
    assert all_zero, f'Split overlap detected: {disjoint_report}'
    return dict(all_8_domains_strictly_8way_disjoint=all_zero, per_domain=disjoint_report)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-fork25', type=int, default=32)
    ap.add_argument('--n-rewind', type=int, default=48)
    ap.add_argument('--n-official', type=int, default=32)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()

    DATA_S65.mkdir(parents=True, exist_ok=True)
    RES_S65.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    with ProcessPoolExecutor(max_workers=min(args.workers, len(OFFICIAL_DOMAINS_S54))) as ex:
        f25_res = list(ex.map(_collect_fork25_domain_s65, OFFICIAL_DOMAINS_S54, [args.n_fork25] * len(OFFICIAL_DOMAINS_S54)))
        cfr_res = list(ex.map(_collect_cf_rewind_domain_s65, OFFICIAL_DOMAINS_S54, [args.n_rewind] * len(OFFICIAL_DOMAINS_S54)))

    manifest_fork25 = {d: eps for d, eps, _ in f25_res}
    p1_cases = {d: pc for d, _, pc in f25_res}
    manifest_rewind = {d: evs for d, evs, _ in cfr_res}
    p2_cases = {d: pc for d, _, pc in cfr_res}
    manifest_official = {
        d: [9300000 + DOMAIN_TO_ID[d] * 10000 + i for i in range(args.n_official)]
        for d in OFFICIAL_DOMAINS_S54
    }

    torch.save(manifest_fork25, DATA_S65 / 'manifest_fork25_s65.pt')
    torch.save(manifest_rewind, DATA_S65 / 'manifest_cf_rewind_s65.pt')
    torch.save(manifest_official, DATA_S65 / 'manifest_official_task_s65.pt')

    disjoint_audit = audit_8way_split_disjointness(manifest_fork25, manifest_rewind, manifest_official)

    replay_audit = dict(
        wall_sec=float(time.monotonic() - t0),
        p1_total_audited=sum(len(v) for v in p1_cases.values()),
        p2_total_audited=sum(len(v) for v in p2_cases.values()),
        split_disjointness=disjoint_audit,
        p1_summary={
            d: dict(
                n_audited=len(p1_cases[d]),
                trajectory_source=TRAJ_SOURCE_S65[d],
                max_root_dyn_err=max(c['root_dyn_err'] for c in p1_cases[d]),
                max_root_goal_err=max(c['root_goal_err'] for c in p1_cases[d]),
                max_hist_ent_err=max(c['hist_ent_err'] for c in p1_cases[d]),
                max_hist_pro_err=max(c['hist_pro_err'] for c in p1_cases[d]),
                max_hist_obs_dyn_err=max(c['hist_obs_dyn_err'] for c in p1_cases[d]),
                max_end_dyn_err=max(c['end_dyn_err'] for c in p1_cases[d]),
                max_end_goal_err=max(c['end_goal_err'] for c in p1_cases[d]),
                max_obj_end_err=max(c['obj_end_err'] for c in p1_cases[d]),
                n_bad_exec_len_or_early_term=sum(1 for c in p1_cases[d] if any(x != 5 for x in c['exec_lens']) or c['any_early_term']),
            )
            for d in OFFICIAL_DOMAINS_S54
        },
        p2_summary={
            d: dict(
                n_audited=len(p2_cases[d]),
                trajectory_source=TRAJ_SOURCE_S65[d],
                max_root_dyn_err=max(c['root_dyn_err'] for c in p2_cases[d]),
                max_root_goal_err=max(c['root_goal_err'] for c in p2_cases[d]),
                max_manifest_root_vs_b0_goal_err=max(c['manifest_root_vs_b0_goal_err'] for c in p2_cases[d]),
                max_hist_ent_err=max(c['hist_ent_err'] for c in p2_cases[d]),
                max_hist_pro_err=max(c['hist_pro_err'] for c in p2_cases[d]),
                max_hist_obs_dyn_err=max(c['hist_obs_dyn_err'] for c in p2_cases[d]),
                max_h1_dyn_err=max(c['h1_dyn_err'] for c in p2_cases[d]),
                max_h1_goal_err=max(c['h1_goal_err'] for c in p2_cases[d]),
                max_h1_obj_err=max(c['h1_obj_err'] for c in p2_cases[d]),
                max_h3_dyn_err=max(c['h3_dyn_err'] for c in p2_cases[d]),
                max_h3_goal_err=max(c['h3_goal_err'] for c in p2_cases[d]),
                max_h3_obj_err=max(c['h3_obj_err'] for c in p2_cases[d]),
                n_bad_exec_len_or_early_term=sum(1 for c in p2_cases[d] if any(x != 5 for x in c['exec_lens_h3']) or c['any_early_term']),
            )
            for d in OFFICIAL_DOMAINS_S54
        },
        p1_per_case=p1_cases,
        p2_per_case=p2_cases,
    )
    dump_strict_json(RES_S65 / 'manifest_replay_audit_s65.json', replay_audit)
    print(
        f'[MANIFESTS-S65 DONE] 8-way disjoint=True | P1 audited={replay_audit["p1_total_audited"]}/256 '
        f'| P2 audited={replay_audit["p2_total_audited"]}/384 ({time.monotonic()-t0:.1f}s)',
        flush=True,
    )


if __name__ == '__main__':
    main()
