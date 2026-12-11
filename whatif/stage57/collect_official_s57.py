"""Stage 57 Unified `frameskip=5` 4-Independent-Branch Dataset & Disjoint 25-Step Goal-State Collector.

Directly aligns data collection with ALL user requirements:
  1. Unified `frameskip = 5` independent sequential native actions per block across ALL 8 domains:
       - `pusht`:          `m = 10` (`5 × 2D`)
       - `fetch_push/slide`: `m = 20` (`5 × 4D`)
       - `ogbench_single/double`: `m = 25` (`5 × 5D`)
       - `cw_pushing/picking/stacking2`: `m = 45` (`5 × 9D`)
  2. ZERO `hold_still` branch! All 4 branches (`k = 0, 1, 2, 3`) are independent 5-action-block trajectories:
       - `k = 0`: logged contact/exploratory trajectory (`(H=5, F=5, d_a)`) — behavior anchor for Fork-JEPA
       - `k = 1`: exact Fork-JEPA Alg. S1 isotropic full-rank block-fork from `k = 0` at `h = 0`
                  (`lambda_min / mean >= 65%` across all `m_d` dims!) + diverse continuation `h = 1..4`
       - `k = 2`: independent second contact/sweeping trajectory (`(H=5, F=5, d_a)`, distinct style)
       - `k = 3`: diverse uniform / exploratory trajectory (`(H=5, F=5, d_a)`)
     Shared offline dataset is IDENTICAL for WhatIf-v8 and all JEPA baselines.
  3. Lossless `{PROPRIO + EE + OBJ + STATIC}` node states (`ent_hist/fut: (..., 7, 18)`,
     `pro_hist/fut: (..., 24)`, `a_node_seq: (4, 5, 5, 7, 10)`) AND full official `obs_hist/fut (..., 84)`.
  4. Strict split isolation (`ep_seed` saved in every split):
       - `train`: `6400000 + idx * 30000`
       - `val`:   `7400000 + idx * 30000`
       - `test`:  `7800000 + idx * 30000`
       - `eval_goals_s57.pt`: `EVAL_SEEDS_S57_DISJOINT = [9000000..9000031]` (32 strictly disjoint seeds/domain!)
     Each eval goal is an achievable 25-step-ahead physical goal state (`5` blocks × `5` native steps from
     `env.reset(seed)`) with verified non-trivial passive-object displacement and stored witness actions!
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import DOMAIN_TO_ID, OFFICIAL_DOMAINS_S54
from whatif.stage57.official_envs_s57 import (
    BLOCK_STEPS_S57,
    EVAL_SEEDS_S57_DISJOINT,
    OFFICIAL_SPEC_S57,
    OfficialEnvS57,
    block_raw_to_pure_graph_node_action,
    pad_act_block_s57,
)

DATA_S57 = ROOT / 'data/stage57'
HORIZON_S57 = 5

SPLIT_SEED_BASES_S57 = {
    'train': 6400000,
    'val':   7400000,
    'test':  7800000,
}

# Minimum passive-object displacement (in scaled node pos units) for a non-trivial 25-step goal state
MIN_GOAL_OBJ_DISP = {
    'fetch_push':     0.20,   # >= 4.0 cm physical puck displacement (scale=5.0)
    'fetch_slide':    0.25,   # >= 5.0 cm physical puck slide (scale=5.0)
    'ogbench_single': 0.60,   # >= 6.0 cm cube displacement (`xyz_scaler=10.0`, > 4 cm official tol!)
    'ogbench_double': 0.60,   # >= 6.0 cm cube displacement (`xyz_scaler=10.0`, > 4 cm official tol!)
    'pusht':          0.25,   # >= 25 px T-block displacement (scale=1/100)
    'cw_pushing':     0.25,   # >= 1.6 cm cube displacement (scale=1/0.065)
    'cw_picking':     0.25,   # >= 1.6 cm cube displacement/lift
    'cw_stacking2':   0.25,   # >= 1.6 cm combined cube displacement
}


def _obj_indices_for_domain(domain):
    if domain == 'pusht':
        return [0]
    if domain in ('fetch_push', 'fetch_slide'):
        return [1]
    if domain == 'ogbench_single':
        return [1]
    if domain == 'ogbench_double':
        return [1, 2]
    if domain in ('cw_pushing', 'cw_picking'):
        return [0]
    if domain == 'cw_stacking2':
        return [0, 1]
    raise ValueError(f'Unknown domain={domain}')


def _sample_single_native_action_s57(domain, obs, rng, mode='contact', style=0):
    """Sample one legal official continuous native action in `[-1, 1]^{act_dim}` for shared offline collection."""
    adim = int(OFFICIAL_SPEC_S57[domain]['act_dim'])
    if mode == 'uniform':
        return rng.uniform(-1.0, 1.0, size=(adim,)).astype(np.float32)

    x = obs['x']
    a = rng.uniform(-0.85, 0.85, size=(adim,)).astype(np.float32)

    if domain in ('fetch_push', 'fetch_slide'):
        d_go = x[1, :3] - x[0, :3]
        dn = float(np.linalg.norm(d_go))
        if style == 1 and dn < 0.70:
            # High-impulse strike through puck in a random horizontal or goal-oriented direction
            d_og = obs['goal_blocks'][0, :3] - x[1, :3]
            dgn = float(np.linalg.norm(d_og))
            dir_v = (d_og / max(dgn, 1e-4)) if (rng.random() < 0.55 and dgn > 0.05) else rng.normal(0.0, 1.0, size=3)
            dir_v[2] = rng.uniform(-0.30, 0.08)
            u = (dir_v / max(float(np.linalg.norm(dir_v)), 1e-4)) * rng.uniform(0.80, 1.0)
        elif style == 2 and dn < 0.70:
            # Sideways sweep / orbital push around puck
            ang = float(rng.uniform(-np.pi, np.pi))
            u = np.array([np.cos(ang), np.sin(ang), rng.uniform(-0.25, 0.05)], dtype=np.float32) * rng.uniform(0.75, 1.0)
        elif dn > 0.08:
            u = (d_go / dn) * rng.uniform(0.70, 1.0) + rng.normal(0.0, 0.22, size=3)
        else:
            u = rng.uniform(-1.0, 1.0, size=3)
        a[:3] = np.clip(u, -1.0, 1.0)
        a[3] = float(rng.choice([-1.0, -0.5, 0.0, 0.5, 1.0]))

    elif domain in ('ogbench_single', 'ogbench_double'):
        ci = 1 if domain == 'ogbench_single' else int(1 + (style % 2))
        d_ec = x[ci, :3] - x[0, :3]
        dn = float(np.linalg.norm(d_ec))
        if style == 2 and dn < 0.28:
            # Grasp, push, or lift-carry cube
            d_cg = obs['goal_blocks'][ci - 1, :3] - x[ci, :3]
            dgn = float(np.linalg.norm(d_cg))
            u = (d_cg / max(dgn, 1e-4)) * rng.uniform(0.65, 1.0) + np.array([0.0, 0.0, rng.uniform(-0.15, 0.70)])
            a[:3] = np.clip(u + rng.normal(0.0, 0.22, size=3), -1.0, 1.0)
            a[3] = float(rng.uniform(-1.0, 1.0))
            a[4] = float(rng.choice([0.8, 1.0]))
        elif dn > 0.08:
            # Drive end-effector straight into cube neighborhood (OGBench cube coords are in meters ~0.15-0.30m)
            u = (d_ec / dn) * rng.uniform(0.75, 1.0) + rng.normal(0.0, 0.25, size=3)
            a[:3] = np.clip(u, -1.0, 1.0)
            a[3] = float(rng.uniform(-1.0, 1.0))
            a[4] = float(rng.choice([-1.0, -0.5, 0.0, 0.5, 1.0]))
        else:
            ang = float(rng.uniform(-np.pi, np.pi))
            u = np.array([np.cos(ang), np.sin(ang), rng.uniform(-0.35, 0.35)], dtype=np.float32) * rng.uniform(0.75, 1.0)
            a[:3] = np.clip(u, -1.0, 1.0)
            a[3] = float(rng.uniform(-1.0, 1.0))
            a[4] = float(rng.choice([-1.0, 0.0, 0.8, 1.0]))

    elif domain == 'pusht':
        b_xy = obs['official_obs'][2:4]
        a_xy = obs['official_obs'][0:2]
        dist_ab = float(np.linalg.norm(b_xy - a_xy))
        if style == 1 and dist_ab < 95.0:
            ang = float(rng.uniform(-np.pi, np.pi))
            rad = float(rng.uniform(45.0, 125.0))
            tgt = b_xy + np.array([rad * np.cos(ang), rad * np.sin(ang)], dtype=np.float32)
        elif dist_ab > 55.0:
            tgt = b_xy + rng.normal(0.0, 32.0, size=2)
        else:
            tgt = b_xy + rng.uniform(-105.0, 105.0, size=2)
        a = np.clip((tgt / 256.0) - 1.0, -1.0, 1.0).astype(np.float32)

    elif domain.startswith('cw_'):
        bi = 0 if domain != 'cw_stacking2' else int(style % 2)
        c_m = x[bi, :3] * 0.065
        c_norm = np.array([
            np.clip(c_m[0] / 0.5, -0.65, 0.65),
            np.clip(c_m[1] / 0.5, -0.65, 0.65),
            np.clip((c_m[2] - 0.25) / 0.25, -0.95, 0.85),
        ], dtype=np.float32)
        angs = [np.pi / 2.0, -np.pi / 6.0, -5.0 * np.pi / 6.0]
        if style == 1:
            rad_xy = float(rng.uniform(0.03, 0.13))
            z_off = float(rng.uniform(-0.05, 0.45))
            for fi, ang in enumerate(angs):
                a[3 * fi:3 * fi + 3] = np.clip(
                    c_norm + np.array([rad_xy * np.cos(ang), rad_xy * np.sin(ang), z_off], dtype=np.float32)
                    + rng.normal(0.0, 0.06, size=3),
                    -1.0, 1.0,
                )
        elif style == 2:
            g_m = obs['goal_blocks'][bi, :3] * 0.065
            d_g = g_m - c_m
            dn = float(np.linalg.norm(d_g[:2]))
            push_xy = (d_g[:2] / max(dn, 1e-4)) * float(rng.uniform(0.08, 0.24)) if dn > 0.02 else rng.uniform(-0.22, 0.22, size=2)
            for fi, ang in enumerate(angs):
                a[3 * fi:3 * fi + 3] = np.clip(
                    c_norm + np.array([push_xy[0] + 0.06 * np.cos(ang), push_xy[1] + 0.06 * np.sin(ang), rng.uniform(-0.04, 0.12)], dtype=np.float32),
                    -1.0, 1.0,
                )
        else:
            for fi in range(3):
                a[3 * fi:3 * fi + 3] = np.clip(c_norm + rng.normal(0.0, 0.24, size=3), -1.0, 1.0)
    return a.astype(np.float32)


def _sample_action_block_s57(domain, obs, rng, mode='contact', style=0):
    """Sample ONE 5-step independent native action block `(5, d_a)`."""
    adim = int(OFFICIAL_SPEC_S57[domain]['act_dim'])
    if mode == 'uniform':
        a0 = rng.uniform(-1.0, 1.0, size=(adim,)).astype(np.float32)
        seq = [a0]
        for _ in range(1, BLOCK_STEPS_S57):
            seq.append(np.clip(0.35 * seq[-1] + 0.65 * rng.uniform(-1.0, 1.0, size=(adim,)), -1.0, 1.0).astype(np.float32))
        return np.stack(seq, axis=0)

    a0 = _sample_single_native_action_s57(domain, obs, rng, mode='contact', style=style)
    seq = [a0]
    for _ in range(1, BLOCK_STEPS_S57):
        if domain == 'pusht':
            seq.append(np.clip(seq[-1] + rng.normal(0.0, 0.20, size=(adim,)), -1.0, 1.0).astype(np.float32))
        elif domain.startswith('cw_'):
            a_n = seq[-1].copy()
            if style == 1:
                for fi in range(3):
                    a_n[3 * fi + 2] = np.clip(a_n[3 * fi + 2] + rng.uniform(0.01, 0.06), -1.0, 1.0)
                    a_n[3 * fi:3 * fi + 2] = np.clip(a_n[3 * fi:3 * fi + 2] + rng.normal(0.0, 0.05, size=2), -1.0, 1.0)
            else:
                a_n = np.clip(0.80 * a_n + rng.normal(0.0, 0.16, size=(adim,)), -1.0, 1.0).astype(np.float32)
            seq.append(a_n.astype(np.float32))
        elif domain in ('fetch_push', 'fetch_slide'):
            # Smooth push/slide velocity trajectory across the 5 native steps (keeps pushing through the puck!)
            a_n = np.clip(0.82 * seq[-1] + rng.normal(0.0, 0.24, size=(adim,)), -1.0, 1.0).astype(np.float32)
            seq.append(a_n)
        else:
            # OGBench 5-substep arm/gripper curve
            a_n = np.clip(0.78 * seq[-1] + rng.normal(0.0, 0.30, size=(adim,)), -1.0, 1.0).astype(np.float32)
            if style == 2 and rng.random() < 0.45:
                a_n[4] = float(rng.choice([-1.0, 1.0]))
            seq.append(a_n)
    return np.stack(seq, axis=0).astype(np.float32)


def _sample_block_seq_s57(domain, obs, rng, h_len=HORIZON_S57, mode='contact', style=0):
    """Sample `(H=5, F=5, d_a)` sequence of `H` consecutive independent 5-action blocks."""
    adim = int(OFFICIAL_SPEC_S57[domain]['act_dim'])
    blks = [_sample_action_block_s57(domain, obs, rng, mode=mode, style=style)]
    for _ in range(1, h_len):
        cur = blks[-1][-1].copy()
        sub = []
        for _s in range(BLOCK_STEPS_S57):
            if mode == 'uniform':
                cur = np.clip(0.35 * cur + 0.65 * rng.uniform(-1.0, 1.0, size=(adim,)), -1.0, 1.0).astype(np.float32)
            elif domain == 'pusht':
                cur = np.clip(cur + rng.normal(0.0, 0.22, size=(adim,)), -1.0, 1.0).astype(np.float32)
            elif domain.startswith('cw_'):
                if style == 1:
                    for fi in range(3):
                        cur[3 * fi + 2] = np.clip(cur[3 * fi + 2] + rng.uniform(0.01, 0.05), -1.0, 1.0)
                        cur[3 * fi:3 * fi + 2] = np.clip(cur[3 * fi:3 * fi + 2] + rng.normal(0.0, 0.05, size=2), -1.0, 1.0)
                else:
                    cur = np.clip(0.78 * cur + rng.normal(0.0, 0.18, size=(adim,)), -1.0, 1.0).astype(np.float32)
            else:
                cur = np.clip(0.75 * cur + rng.normal(0.0, 0.30, size=(adim,)), -1.0, 1.0).astype(np.float32)
            sub.append(cur.copy())
        blks.append(np.stack(sub, axis=0))
    return np.stack(blks, axis=0).astype(np.float32)


def _isotropic_fork_block_s57(a_logged_block, rng, rho=1.25):
    """Exact Fork-JEPA Alg. S1 isotropic block-difference perturbation over ALL `m_d = 5 * d_a` dims!

    `delta = step_rho * normalize(randn(m_d))`, `a_alt = clip(a_logged - delta, -1, 1)`.
    """
    orig_shape = a_logged_block.shape
    a_flat = a_logged_block.reshape(-1)
    m = a_flat.size
    g = rng.normal(0.0, 1.0, size=(m,)).astype(np.float32)
    g = g / max(float(np.linalg.norm(g)), 1e-6)
    step_rho = float(rho * np.sqrt(m / 5.0))
    a_alt = np.clip(a_flat - step_rho * g, -1.0, 1.0)
    return a_alt.reshape(orig_shape).astype(np.float32)


def _worker_collect_s57(args):
    domain, seeds, samples_per_ep, h_len = args
    env = OfficialEnvS57(domain, frameskip=BLOCK_STEPS_S57)
    dom_id = DOMAIN_TO_ID[domain]
    adim = env.act_dim
    recs = []
    try:
        for s in seeds:
            rng = np.random.default_rng(int(s) + 5701)
            obs = env.reset(seed=int(s))
            # Ensure cur_t >= 2 (real 3-frame history) AND cur_t + h_len <= env.max_steps!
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

            ep_style = int(rng.integers(0, 3))
            cur_t = 0
            for tgt_t in target_ts:
                while cur_t < tgt_t:
                    if cur_t % 4 == 0:
                        ep_style = int(rng.integers(0, 3))
                    m_step = 'contact' if rng.random() < 0.85 else 'uniform'
                    a_blk = _sample_action_block_s57(domain, obs, rng, mode=m_step, style=ep_style)
                    obs, _, term, trunc, _ = env.step(a_blk)
                    cur_t += 1
                    if term or trunc:
                        break
                if cur_t < 2 or env.step_count >= env.max_steps - 1:
                    break

                st0 = int(rng.integers(0, 3))
                st1 = (st0 + 1 + int(rng.integers(0, 2))) % 3
                st2 = (st0 + 2) % 3
                # ZERO hold_still! All 4 branches are independent 5-action-block trajectories:
                #   k=0: logged behavior trajectory (contact/exploratory)
                #   k=1: exact Fork-JEPA Alg. S1 isotropic fork from k=0 at h=0 + diverse continuation
                #   k=2: independent second contact/sweeping trajectory (distinct style!)
                #   k=3: diverse uniform / exploratory trajectory
                seq_k0 = _sample_block_seq_s57(domain, obs, rng, h_len=h_len, mode='contact', style=st0)
                seq_k1 = _sample_block_seq_s57(domain, obs, rng, h_len=h_len, mode='contact', style=st1)
                seq_k1[0] = _isotropic_fork_block_s57(seq_k0[0], rng)
                seq_k2 = _sample_block_seq_s57(domain, obs, rng, h_len=h_len, mode='contact', style=st2)
                seq_k3 = _sample_block_seq_s57(domain, obs, rng, h_len=h_len, mode='uniform')

                a_seqs = np.stack([seq_k0, seq_k1, seq_k2, seq_k3], axis=0).astype(np.float32)  # (4, H, 5, d_a)
                obs_fut, ent_fut, pro_fut, rew_fut, _, _ = env.rollout_fork_trajectories(a_seqs)

                a_raw_pad, _ = pad_act_block_s57(a_seqs, adim, flat=False)            # (4, H, 5, 9)
                a_node_seq = block_raw_to_pure_graph_node_action(domain, a_seqs)      # (4, H, 5, 7, 10)

                recs.append(dict(
                    obs_hist=obs['obs_hist'].astype(np.float32),             # (3, 84)
                    ent_hist=obs['ent_hist'].astype(np.float32),             # (3, 7, 18)
                    pro_hist=obs['pro_hist'].astype(np.float32),             # (3, 24)
                    act_hist_raw=obs['act_hist_raw'].astype(np.float32),     # (2, 5, 9)
                    act_hist_node=obs['act_hist_node'].astype(np.float32),   # (2, 5, 7, 10)
                    hist_valid=obs['hist_valid'].astype(np.float32),         # (3,)
                    a_raw_seq=a_raw_pad.astype(np.float32),                  # (4, H, 5, 9)
                    a_node_seq=a_node_seq.astype(np.float32),                # (4, H, 5, 7, 10)
                    obs_fut=obs_fut.astype(np.float32),                      # (4, H, 84)
                    ent_fut=ent_fut.astype(np.float32),                      # (4, H, 7, 18)
                    pro_fut=pro_fut.astype(np.float32),                      # (4, H, 24)
                    rew_fut=rew_fut.astype(np.float32),                      # (4, H)
                    obs_mask=obs['obs_mask'].astype(np.float32),             # (84,)
                    act_block_mask=obs['act_block_mask'].astype(np.float32), # (5, 9)
                    role=obs['role'].astype(np.float32),                     # (7, 4)
                    parts=obs['parts'].astype(np.float32),                   # (7, 2, 6)
                    part_mask=obs['part_mask'].astype(np.float32),           # (7, 2)
                    goal_blocks=obs['goal_blocks'].astype(np.float32),       # (2, 9)
                    domain_id=int(dom_id),
                    block_steps=int(BLOCK_STEPS_S57),
                    target_idx=0 if (domain == 'pusht' or domain.startswith('cw_')) else 1,
                    ep_step=int(cur_t),
                    ep_seed=int(s),
                ))
    finally:
        env.close()
    return recs


def collect_split_s57(domains=OFFICIAL_DOMAINS_S54, split='train', n_scenes=1536, samples_per_ep=3,
                      horizon=HORIZON_S57, workers=16, force=False):
    DATA_S57.mkdir(parents=True, exist_ok=True)
    for idx, dom in enumerate(domains):
        out_p = DATA_S57 / f'{dom}_{split}.pt'
        if out_p.exists() and not force:
            print(f'[SKIP] {out_p.name} already exists.', flush=True)
            continue
        t0 = time.monotonic()
        # On 10-block domains (`max_steps=10`), cand_ts=[2,3,4,5] has 4 slots -> samples_per_ep=3 fits cleanly!
        spe = min(samples_per_ep, max(1, OFFICIAL_SPEC_S57[dom]['max_steps'] - horizon - 1))
        n_eps = max(8, int(np.ceil(int(n_scenes) * 1.15 / spe)))
        sb = SPLIT_SEED_BASES_S57[split] + idx * 30000
        all_seeds = [sb + i for i in range(n_eps)]
        w_use = min(workers, len(all_seeds))
        chunks = [all_seeds[i::w_use] for i in range(w_use)]
        job_args = [(dom, ch, spe, horizon) for ch in chunks if ch]

        all_recs = []
        if w_use <= 1:
            for ja in job_args:
                all_recs.extend(_worker_collect_s57(ja))
        else:
            with ProcessPoolExecutor(max_workers=w_use) as ex:
                for part in ex.map(_worker_collect_s57, job_args):
                    all_recs.extend(part)
        all_recs = all_recs[:int(n_scenes)]

        pack = {}
        for k in all_recs[0].keys():
            vals = [r[k] for r in all_recs]
            if isinstance(vals[0], int):
                pack[k] = torch.tensor(vals, dtype=torch.long)
            else:
                pack[k] = torch.from_numpy(np.stack(vals, axis=0))
        torch.save(pack, out_p)

        # Quick diagnostic: passive-object pairwise movement rate & Alg. S1 isotropy across all m_d dims
        adim = int(OFFICIAL_SPEC_S57[dom]['act_dim'])
        da = (pack['a_raw_seq'][:, 0, 0, :, :adim] - pack['a_raw_seq'][:, 1, 0, :, :adim]).flatten(1).numpy()
        cov = np.cov(da, rowvar=False)
        evals = np.linalg.eigvalsh(cov)
        iso = float(evals.min() / max(evals.mean(), 1e-8))
        oi = _obj_indices_for_domain(dom)
        dp_h1 = torch.linalg.norm(pack['ent_fut'][:, 1, 0, oi, :3] - pack['ent_fut'][:, 2, 0, oi, :3], dim=-1).max(dim=-1).values
        dp_h5 = torch.linalg.norm(pack['ent_fut'][:, 1, 4, oi, :3] - pack['ent_fut'][:, 2, 4, oi, :3], dim=-1).max(dim=-1).values
        mv1 = float((dp_h1 > 0.02).float().mean().item())
        mv5 = float((dp_h5 > 0.02).float().mean().item())
        print(
            f'  [S57-F5] {out_p.name:28s}: n={len(all_recs):4d} m={5 * adim:2d} '
            f'iso={iso:.3f} move(H1={mv1 * 100:.1f}%, H5={mv5 * 100:.1f}%) dt={time.monotonic() - t0:.1f}s',
            flush=True,
        )


def compute_and_save_train_act_stats_s57(domains=OFFICIAL_DOMAINS_S54):
    """Compute strictly train-only per-domain action block `(5, d_a)` mean/std (matching Fork-JEPA App. B.1)."""
    stats = {}
    for dom in domains:
        d = torch.load(DATA_S57 / f'{dom}_train.pt', map_location='cpu', weights_only=False)
        adim = int(OFFICIAL_SPEC_S57[dom]['act_dim'])
        a = d['a_raw_seq'][..., :adim].reshape(-1, BLOCK_STEPS_S57 * adim).float()
        mu = a.mean(dim=0)
        sd = a.std(dim=0, unbiased=False).clamp_min(0.10)
        stats[dom] = dict(mean=mu, std=sd, block_dim=int(BLOCK_STEPS_S57 * adim))
    out_p = DATA_S57 / 'act_norm_stats_s57.pt'
    torch.save(stats, out_p)
    print(f'[OK] Saved train-only action norm stats -> {out_p}', flush=True)
    return stats


def _worker_collect_eval_goals_domain(args):
    domain, seeds, goal_blocks_h = args
    env = OfficialEnvS57(domain, frameskip=BLOCK_STEPS_S57)
    oi = _obj_indices_for_domain(domain)
    min_disp = float(MIN_GOAL_OBJ_DISP[domain])
    episodes = []
    try:
        for s in seeds:
            best_rec = None
            best_disp = -1.0
            # Try up to 16 independent contact-seeking witness rollouts of length `H=5` blocks (25 native steps)
            # from the EXACT deterministic `env.reset(seed=s)` initial state to pick a reachable, non-trivial goal!
            for trial in range(16):
                o_cur = env.reset(seed=int(s))
                rng = np.random.default_rng(int(s) * 31 + trial * 997 + 5777)
                st = int(trial % 3)
                warmup = []
                if domain in ('ogbench_single', 'ogbench_double'):
                    # 3 approach blocks descend UR5e from z=30cm to table workspace (leaves 37/77 blocks inside official TimeLimit!)
                    ci = 1 if domain == 'ogbench_single' else int(1 + ((trial + int(s)) % 2))
                    for _wi in range(3):
                        d_ec = o_cur['x'][ci, :3] - o_cur['x'][0, :3]
                        u = np.clip(d_ec / max(float(np.abs(d_ec).max()), 1e-4), -1.0, 1.0)
                        a_sub = np.array([u[0], u[1], u[2], 0.0, -0.8], dtype=np.float32)
                        a_blk = np.clip(a_sub[None] + rng.normal(0.0, 0.05, size=(BLOCK_STEPS_S57, 5)), -1.0, 1.0).astype(np.float32)
                        o_cur, _, _, _, _ = env.step(a_blk)
                        warmup.append(a_blk)
                obs0 = o_cur
                witness = []
                for bi in range(goal_blocks_h):
                    if domain in ('ogbench_single', 'ogbench_double'):
                        ci = 1 if domain == 'ogbench_single' else int(1 + ((trial + int(s)) % 2))
                        d_ec = o_cur['x'][ci, :3] - o_cur['x'][0, :3]
                        dn = float(np.linalg.norm(d_ec))
                        if dn > 0.35:
                            u = np.clip(d_ec / max(float(np.abs(d_ec).max()), 1e-4), -1.0, 1.0)
                            a_sub = np.array([u[0], u[1], u[2], 0.0, -0.8], dtype=np.float32)
                            a_blk = np.clip(a_sub[None] + rng.normal(0.0, 0.05, size=(BLOCK_STEPS_S57, 5)), -1.0, 1.0).astype(np.float32)
                        else:
                            ang = float(rng.uniform(-np.pi, np.pi))
                            push_u = np.array([np.cos(ang), np.sin(ang), rng.uniform(-0.30, 0.15), rng.uniform(-0.5, 0.5), float(rng.choice([-0.5, 0.9]))], dtype=np.float32)
                            a_blk = np.clip(push_u[None] + rng.normal(0.0, 0.08, size=(BLOCK_STEPS_S57, 5)), -1.0, 1.0).astype(np.float32)
                    else:
                        a_blk = _sample_action_block_s57(domain, o_cur, rng, mode='contact', style=st)
                    o_cur, _, term, trunc, _ = env.step(a_blk)
                    witness.append(a_blk)
                    if term or trunc:
                        break
                if len(witness) < goal_blocks_h:
                    continue
                disp = float(max(np.linalg.norm(o_cur['x'][i, :3] - obs0['x'][i, :3]) for i in oi))
                if disp > best_disp:
                    best_disp = disp
                    best_rec = dict(
                        seed=int(s),
                        domain=domain,
                        goal_offset_blocks=int(goal_blocks_h),
                        goal_offset_native_steps=int(goal_blocks_h * BLOCK_STEPS_S57),
                        warmup_actions=np.stack(warmup, axis=0).astype(np.float32) if warmup else np.zeros((0, BLOCK_STEPS_S57, env.act_dim), dtype=np.float32),
                        o_init=obs0['obs_pad'].astype(np.float32),
                        x_init=obs0['x'].astype(np.float32),
                        pro_init=obs0['proprio'].astype(np.float32),
                        o_goal=o_cur['obs_pad'].astype(np.float32),
                        x_goal=o_cur['x'].astype(np.float32),
                        pro_goal=o_cur['proprio'].astype(np.float32),
                        witness_actions=np.stack(witness, axis=0).astype(np.float32),  # (5, 5, d_a)
                        target_obj_disp=float(disp),
                    )
                if disp >= min_disp and trial >= 2:
                    break
            assert best_rec is not None and best_disp >= min_disp, (
                f'Failed to generate non-trivial 25-step goal for {domain} seed={s} '
                f'(best_disp={best_disp:.4f} < min_disp={min_disp:.4f})'
            )
            episodes.append(best_rec)
    finally:
        env.close()
    return domain, episodes


def collect_disjoint_eval_goals_s57(domains=OFFICIAL_DOMAINS_S54, goal_blocks_h=HORIZON_S57, force=False):
    """Collect and freeze strictly disjoint 32-episode × 8-domain 25-step-ahead reachable goal states."""
    DATA_S57.mkdir(parents=True, exist_ok=True)
    out_p = DATA_S57 / 'eval_goals_s57.pt'
    if out_p.exists() and not force:
        print(f'[SKIP] {out_p.name} already exists.', flush=True)
        return torch.load(out_p, map_location='cpu', weights_only=False)
    t0 = time.monotonic()
    jobs = [(dom, list(EVAL_SEEDS_S57_DISJOINT), int(goal_blocks_h)) for dom in domains]
    manifest = {}
    with ProcessPoolExecutor(max_workers=min(8, len(jobs))) as ex:
        for dom, eps in ex.map(_worker_collect_eval_goals_domain, jobs):
            manifest[dom] = eps
            disps = [e['target_obj_disp'] for e in eps]
            nontriv = sum(1 for d in disps if d >= MIN_GOAL_OBJ_DISP[dom])
            print(
                f'  [S57-GOAL] {dom:16s}: n={len(eps):2d} seeds={eps[0]["seed"]}..{eps[-1]["seed"]} '
                f'mean_disp={np.mean(disps):.3f} min_disp={np.min(disps):.3f} nontriv={nontriv}/{len(eps)}',
                flush=True,
            )
    torch.save(manifest, out_p)
    print(f'[OK] Saved disjoint 25-step goal manifest -> {out_p} ({time.monotonic() - t0:.1f}s)', flush=True)
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--domains', nargs='+', default=list(OFFICIAL_DOMAINS_S54))
    ap.add_argument('--splits', nargs='+', default=['train', 'val', 'test'])
    ap.add_argument('--train_scenes', type=int, default=1536)
    ap.add_argument('--val_scenes', type=int, default=256)
    ap.add_argument('--test_scenes', type=int, default=256)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--goals_only', action='store_true')
    args = ap.parse_args()

    if not args.goals_only:
        sz = {'train': args.train_scenes, 'val': args.val_scenes, 'test': args.test_scenes}
        for sp in args.splits:
            print(f'=== Collecting Stage 57 unified F=5 split={sp} (n={sz[sp]}) ===', flush=True)
            collect_split_s57(args.domains, split=sp, n_scenes=sz[sp], workers=args.workers, force=args.force)
        if 'train' in args.splits:
            compute_and_save_train_act_stats_s57(args.domains)
    collect_disjoint_eval_goals_s57(args.domains, force=args.force)


if __name__ == '__main__':
    main()
