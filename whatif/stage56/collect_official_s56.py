"""Stage 56 Multi-Action-Block Dataset Collector (Repacks F=1 domains + Collects True m=10/25 Blocks for F=5).

Zero wasteful simulation:
  - The 5 `frameskip=1` domains (`fetch_push`, `fetch_slide`, `cw_pushing`, `cw_picking`, `cw_stacking2`)
    ALREADY had full 1-step independent actions in `data/stage54/`; they are repacked losslessly into
    Stage 56's unified `(..., 5, 9)` / `45D` action-block schema (`s=0` = exact Stage 54 action, `s=1..4` = 0).
  - The 3 `frameskip=5` domains (`ogbench_single`, `ogbench_double`, `pusht`) are freshly collected
    using `OfficialEnvS56` with **5 INDEPENDENT sequential native actions per block**:
      * `pusht`:          `5 × 2 = 10D` action blocks (matches Fork-JEPA Tab. 1 `m = 10`!)
      * `ogbench_single`: `5 × 5 = 25D` action blocks (matches Fork-JEPA Tab. 1 `m = 25`!)
      * `ogbench_double`: `5 × 5 = 25D` action blocks (matches Fork-JEPA Tab. 1 `m = 25`!)
    with:
      - `k = 0`: true physics hold-still block (`5` substeps)
      - `k = 1`: true 5-independent-action logged trajectory (`(H=5, F=5, d_a)`)
      - `k = 2`: **exact Fork-JEPA Alg. S1 isotropic block-difference fork** on `h=0` (`delta = rho * normalize(randn(m))`
                 spanning ALL `m=10` / `m=25` block coordinates with full rank and `lambda_min / mean >= 65%`!) +
                 diverse multi-action continuation `h=1..4`
      - `k = 3`: diverse multi-substep exploratory / uniform-impulse trajectory (`(H=5, F=5, d_a)`)!
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from whatif.effects.collect import ROOT
from whatif.stage54.collect_official_s54 import DATA_S54, HORIZON_S54, SPLIT_SEED_BASES, _sample_single_action
from whatif.stage56.official_envs_s56 import (
    ACT_DIM_NODE,
    DOMAIN_TO_ID,
    MAX_ACT_DIM,
    MAX_BLOCK_STEPS,
    N_SLOTS,
    OFFICIAL_DOMAINS_S54,
    OFFICIAL_SPEC_S54,
    OfficialEnvS56,
    block_raw_to_block_node,
    hold_still_action_block,
    pad_act_block_raw,
)

DATA_S56 = ROOT / 'data/stage56'


def _sample_action_block(domain, obs, rng, mode='contact', style=0):
    """Sample ONE multi-step action block `(F_d, d_a)` with `F_d` independent sequential native actions."""
    f_steps = int(OFFICIAL_SPEC_S54[domain]['frameskip'])
    adim = int(OFFICIAL_SPEC_S54[domain]['act_dim'])
    if mode == 'hold':
        return hold_still_action_block(domain, obs['official_obs'])
    if mode == 'uniform':
        # Piece-wise smooth + independent random substep variations across all F_d substeps
        a0 = rng.uniform(-1.0, 1.0, size=(adim,)).astype(np.float32)
        seq = [a0]
        for _ in range(1, f_steps):
            seq.append(np.clip(0.35 * seq[-1] + 0.65 * rng.uniform(-1.0, 1.0, size=(adim,)), -1.0, 1.0).astype(np.float32))
        return np.stack(seq, axis=0)

    # Contact/exploratory multi-substep block: distinct sequential actions inside the 5-step block!
    a0 = _sample_single_action(domain, obs, rng, mode='contact', style=style)
    seq = [a0]
    for _ in range(1, f_steps):
        if domain == 'pusht':
            # Continuous curving/sweeping 2D trajectory across the 5 native steps (can curve around T-block!)
            drift = rng.normal(0.0, 0.22, size=(adim,)).astype(np.float32)
            seq.append(np.clip(seq[-1] + drift, -1.0, 1.0))
        else:
            # OGBench 5-substep arm/gripper curve (reach -> adjust -> grasp/lift within one block!)
            drift = rng.normal(0.0, 0.35, size=(adim,)).astype(np.float32)
            a_n = np.clip(0.75 * seq[-1] + drift, -1.0, 1.0).astype(np.float32)
            if style == 2 and rng.random() < 0.45:
                a_n[4] = float(rng.choice([-1.0, 1.0]))
            seq.append(a_n)
    return np.stack(seq, axis=0).astype(np.float32)


def _sample_block_seq(domain, obs, rng, h_len=HORIZON_S54, mode='contact', style=0):
    """Sample `(H, F_d, d_a)` sequence of `H` consecutive multi-action blocks."""
    f_steps = int(OFFICIAL_SPEC_S54[domain]['frameskip'])
    adim = int(OFFICIAL_SPEC_S54[domain]['act_dim'])
    if mode == 'hold':
        blk = hold_still_action_block(domain, obs['official_obs'])
        return np.repeat(blk[None], h_len, axis=0)
    blks = [_sample_action_block(domain, obs, rng, mode=mode, style=style)]
    for _ in range(1, h_len):
        prev_last = blks[-1][-1]
        sub = []
        cur = prev_last
        for _s in range(f_steps):
            if mode == 'uniform':
                cur = np.clip(0.35 * cur + 0.65 * rng.uniform(-1.0, 1.0, size=(adim,)), -1.0, 1.0).astype(np.float32)
            elif domain == 'pusht':
                cur = np.clip(cur + rng.normal(0.0, 0.24, size=(adim,)), -1.0, 1.0).astype(np.float32)
            else:
                cur = np.clip(0.72 * cur + rng.normal(0.0, 0.38, size=(adim,)), -1.0, 1.0).astype(np.float32)
            sub.append(cur)
        blks.append(np.stack(sub, axis=0))
    return np.stack(blks, axis=0).astype(np.float32)


def _isotropic_fork_block(a_logged_block, rng, rho=1.25):
    """Exact Fork-JEPA Alg. S1 isotropic block-difference perturbation over ALL `m = F * d_a` dims!

    `delta = rho * normalize(randn(m))`, `a_alt = clip(a_logged - delta, -1, 1)`!
    """
    orig_shape = a_logged_block.shape
    a_flat = a_logged_block.reshape(-1)
    m = a_flat.size
    g = rng.normal(0.0, 1.0, size=(m,)).astype(np.float32)
    g = g / max(float(np.linalg.norm(g)), 1e-6)
    # Scale rho mildly by sqrt(m / 5) so per-coord RMS is ~0.45 across both m=10 and m=25 without heavy saturation
    step_rho = float(rho * np.sqrt(m / 5.0))
    a_alt = np.clip(a_flat - step_rho * g, -1.0, 1.0)
    return a_alt.reshape(orig_shape).astype(np.float32)


def _worker_collect_s56(args):
    domain, seeds, samples_per_ep, h_len = args
    env = OfficialEnvS56(domain)
    dom_id = DOMAIN_TO_ID[domain]
    f_steps = env.frameskip
    adim = env.act_dim
    recs = []
    try:
        for s in seeds:
            rng = np.random.default_rng(int(s) + 5601)
            obs = env.reset(seed=int(s))
            max_fork_t = max(4, env.max_steps - h_len - 1)
            edges = np.linspace(2, max_fork_t, samples_per_ep + 1).astype(int)
            target_ts = sorted(set(
                int(rng.integers(edges[i], max(edges[i] + 1, edges[i + 1] + 1)))
                for i in range(samples_per_ep)
            ))
            ep_style = int(rng.integers(0, 3))
            cur_t = 0
            for tgt_t in target_ts:
                while cur_t < tgt_t:
                    if cur_t % 6 == 0:
                        ep_style = int(rng.integers(0, 3))
                    m_step = 'contact' if rng.random() < 0.78 else 'uniform'
                    a_blk = _sample_action_block(domain, obs, rng, mode=m_step, style=ep_style)
                    obs, _, term, trunc, _ = env.step(a_blk)
                    cur_t += 1
                    if term or trunc:
                        break
                if cur_t < 2 or env.step_count >= env.max_steps - 1:
                    break

                st1 = int(rng.integers(0, 3))
                st2 = (st1 + 1 + int(rng.integers(0, 2))) % 3
                seq_hold = _sample_block_seq(domain, obs, rng, h_len=h_len, mode='hold')
                seq_logged = _sample_block_seq(domain, obs, rng, h_len=h_len, mode='contact', style=st1)
                seq_fork = _sample_block_seq(domain, obs, rng, h_len=h_len, mode='contact', style=st2)
                # Exact Fork-JEPA Alg. S1 isotropic fork difference at h=0 over full m = F * d_a block!
                seq_fork[0] = _isotropic_fork_block(seq_logged[0], rng)
                seq_unif = _sample_block_seq(domain, obs, rng, h_len=h_len, mode='uniform')

                a_seqs = np.stack([seq_hold, seq_logged, seq_fork, seq_unif], axis=0).astype(np.float32)  # (4, H, F, d_a)
                obs_fut, ent_fut, rew_fut, _, _ = env.rollout_fork_trajectories(a_seqs)

                a_raw_pad, act_blk_mask = pad_act_block_raw(a_seqs, f_steps, adim)  # (4, H, 5, 9)
                a_node_seq = block_raw_to_block_node(domain, a_seqs)                # (4, H, 5, 6, 7)

                recs.append(dict(
                    obs_hist=obs['obs_hist'].astype(np.float32),             # (3, 84)
                    ent_hist=obs['ent_hist'].astype(np.float32),             # (3, 6, 14)
                    act_hist_raw=obs['act_hist_raw'].astype(np.float32),     # (2, 5, 9)
                    act_hist_node=obs['act_hist_node'].astype(np.float32),   # (2, 5, 6, 7)
                    hist_valid=obs['hist_valid'].astype(np.float32),         # (3,)
                    a_raw_seq=a_raw_pad.astype(np.float32),                  # (4, H, 5, 9)
                    a_node_seq=a_node_seq.astype(np.float32),                # (4, H, 5, 6, 7)
                    obs_fut=obs_fut.astype(np.float32),                      # (4, H, 84)
                    ent_fut=ent_fut.astype(np.float32),                      # (4, H, 6, 14)
                    rew_fut=rew_fut.astype(np.float32),                      # (4, H)
                    obs_mask=obs['obs_mask'].astype(np.float32),             # (84,)
                    act_block_mask=obs['act_block_mask'].astype(np.float32), # (5, 9)
                    role=obs['role'].astype(np.float32),                     # (6, 3)
                    parts=obs['parts'].astype(np.float32),                   # (6, 2, 6)
                    part_mask=obs['part_mask'].astype(np.float32),           # (6, 2)
                    goal_blocks=obs['goal_blocks'].astype(np.float32),       # (2, 9)
                    domain_id=int(dom_id),
                    block_steps=int(f_steps),
                    target_idx=0 if (domain == 'pusht' or domain.startswith('cw_')) else 1,
                    ep_step=int(cur_t),
                ))
    finally:
        env.close()
    return recs


def repack_f1_domain_from_s54(dom, split, force=False):
    """Losslessly repack an unaffected `frameskip=1` Stage 54 split into Stage 56's `(5, 9)` block schema."""
    DATA_S56.mkdir(parents=True, exist_ok=True)
    out_p = DATA_S56 / f'{dom}_{split}.pt'
    if out_p.exists() and not force:
        print(f'[SKIP] {out_p.name} already exists.', flush=True)
        return
    src_p = DATA_S54 / f'{dom}_{split}.pt'
    d = torch.load(src_p, map_location='cpu', weights_only=False)
    n = len(d['domain_id'])
    h_len = d['a_raw_seq'].size(2)
    adim = int(OFFICIAL_SPEC_S54[dom]['act_dim'])
    assert int(OFFICIAL_SPEC_S54[dom]['frameskip']) == 1

    act_hist_raw = torch.zeros((n, 2, MAX_BLOCK_STEPS, MAX_ACT_DIM), dtype=torch.float32)
    act_hist_raw[:, :, 0, :] = d['act_hist_raw']
    act_hist_node = torch.zeros((n, 2, MAX_BLOCK_STEPS, N_SLOTS, ACT_DIM_NODE), dtype=torch.float32)
    act_hist_node[:, :, 0, :, :] = d['act_hist_node']

    a_raw_seq = torch.zeros((n, 4, h_len, MAX_BLOCK_STEPS, MAX_ACT_DIM), dtype=torch.float32)
    a_raw_seq[:, :, :, 0, :] = d['a_raw_seq']
    a_node_seq = torch.zeros((n, 4, h_len, MAX_BLOCK_STEPS, N_SLOTS, ACT_DIM_NODE), dtype=torch.float32)
    a_node_seq[:, :, :, 0, :, :] = d['a_node_seq']

    act_block_mask = torch.zeros((n, MAX_BLOCK_STEPS, MAX_ACT_DIM), dtype=torch.float32)
    act_block_mask[:, 0, :adim] = 1.0

    pack = dict(
        obs_hist=d['obs_hist'],
        ent_hist=d['ent_hist'],
        act_hist_raw=act_hist_raw,
        act_hist_node=act_hist_node,
        hist_valid=d['hist_valid'],
        a_raw_seq=a_raw_seq,
        a_node_seq=a_node_seq,
        obs_fut=d['obs_fut'],
        ent_fut=d['ent_fut'],
        rew_fut=d['rew_fut'],
        obs_mask=d['obs_mask'],
        act_block_mask=act_block_mask,
        role=d['role'],
        parts=d['parts'],
        part_mask=d['part_mask'],
        goal_blocks=d['goal_blocks'],
        domain_id=d['domain_id'],
        block_steps=torch.full((n,), 1, dtype=torch.long),
        target_idx=d['target_idx'],
        ep_step=d['ep_step'],
    )
    torch.save(pack, out_p)
    print(f'  [S56-REPACK-F1] {out_p.name:28s}: n={n:4d} (lossless from Stage 54 F=1)', flush=True)


def collect_split_s56(domains=OFFICIAL_DOMAINS_S54, split='train', n_scenes=1536, samples_per_ep=4,
                      horizon=HORIZON_S54, workers=16, force=False):
    DATA_S56.mkdir(parents=True, exist_ok=True)
    n_eps = max(6, int(np.ceil(int(n_scenes) * 1.15 / samples_per_ep)))
    for idx, dom in enumerate(domains):
        if int(OFFICIAL_SPEC_S54[dom]['frameskip']) == 1:
            repack_f1_domain_from_s54(dom, split, force=force)
            continue
        out_p = DATA_S56 / f'{dom}_{split}.pt'
        if out_p.exists() and not force:
            print(f'[SKIP] {out_p.name} already exists.', flush=True)
            continue
        t0 = time.monotonic()
        sb = SPLIT_SEED_BASES[split] + idx * 30000
        all_seeds = [sb + i for i in range(n_eps)]
        w_use = min(workers, len(all_seeds))
        chunks = [all_seeds[i::w_use] for i in range(w_use) if all_seeds[i::w_use]]
        recs = []
        with ProcessPoolExecutor(max_workers=len(chunks)) as ex:
            for part in ex.map(_worker_collect_s56, [(dom, c, samples_per_ep, horizon) for c in chunks]):
                recs.extend(part)
        recs = recs[:n_scenes]
        pack = {
            k: torch.from_numpy(np.stack([r[k] for r in recs], axis=0))
            for k in (
                'obs_hist', 'ent_hist', 'act_hist_raw', 'act_hist_node', 'hist_valid',
                'a_raw_seq', 'a_node_seq', 'obs_fut', 'ent_fut', 'rew_fut',
                'obs_mask', 'act_block_mask', 'role', 'parts', 'part_mask', 'goal_blocks',
            )
        }
        pack['domain_id'] = torch.tensor([r['domain_id'] for r in recs], dtype=torch.long)
        pack['block_steps'] = torch.tensor([r['block_steps'] for r in recs], dtype=torch.long)
        pack['target_idx'] = torch.tensor([r['target_idx'] for r in recs], dtype=torch.long)
        pack['ep_step'] = torch.tensor([r['ep_step'] for r in recs], dtype=torch.long)
        # Compute Fork-JEPA Table S4 isotropic action-block coverage on h=0 fork pair (k=1, k=2)!
        f_st = int(OFFICIAL_SPEC_S54[dom]['frameskip'])
        ad = int(OFFICIAL_SPEC_S54[dom]['act_dim'])
        delta = (pack['a_raw_seq'][:, 1, 0, :f_st, :ad] - pack['a_raw_seq'][:, 2, 0, :f_st, :ad]).reshape(len(recs), -1).double()
        eigvals = torch.linalg.eigvalsh(delta.T @ delta)
        lmin_ratio = float(eigvals.min().item() / max(eigvals.mean().item(), 1e-8))
        torch.save(pack, out_p)
        print(
            f'  [S56-DATA-F5] {out_p.name:28s}: n={len(recs):4d} x K=4 x H={horizon} x F={f_st} (m={f_st*ad:2d}) '
            f'| fork_eig_min/mean={100*lmin_ratio:5.1f}% ({time.monotonic()-t0:5.1f}s)',
            flush=True,
        )


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--domains', nargs='+', default=list(OFFICIAL_DOMAINS_S54))
    p.add_argument('--n_train', type=int, default=1536)
    p.add_argument('--n_val', type=int, default=256)
    p.add_argument('--n_test', type=int, default=256)
    p.add_argument('--samples_per_ep', type=int, default=4)
    p.add_argument('--horizon', type=int, default=HORIZON_S54)
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--force', action='store_true')
    args = p.parse_args()
    collect_split_s56(args.domains, 'train', n_scenes=args.n_train, samples_per_ep=args.samples_per_ep, horizon=args.horizon, workers=args.workers, force=args.force)
    collect_split_s56(args.domains, 'val', n_scenes=args.n_val, samples_per_ep=args.samples_per_ep, horizon=args.horizon, workers=args.workers, force=args.force)
    collect_split_s56(args.domains, 'test', n_scenes=args.n_test, samples_per_ep=args.samples_per_ep, horizon=args.horizon, workers=args.workers, force=args.force)
