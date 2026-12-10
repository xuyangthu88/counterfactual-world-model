"""Stage 54 Full-Episode Coverage Multi-Step Paired Fork-Future Collector (100% Official-API).

Fixes Stage 53 data coverage & action defects:
  1. Full-episode diverse state coverage: rolls out full-horizon exploratory episodes (covering
     early, mid, and late timesteps — solving Stage 53's steps 1..9-only coverage bottleneck!).
  2. Rich physics coverage using ONLY legal official actions: high-impulse FetchSlide hits,
     3-finger CausalWorld radial pinch/lift/carry/stack motions, multi-cube OGBench switching,
     PushT sweep & angle rotation pushes, plus uniform random diversity.
  3. True `H=5`-step multi-step trajectories (`a_raw_seq: (4, 5, 9)`, `obs_fut: (4, 5, 84)`,
     `ent_fut: (4, 5, 6, 14)`, `rew_fut: (4, 5)`) from ONE exact restored state, with:
       - `k=0`: TRUE physics-faithful `hold_still_action(domain, obs)` trajectory (NEVER `0.0` on PushT/CW!)
       - `k=1`: logged smooth contact/exploratory `H=5` trajectory (behavior anchor)
       - `k=2`: alternative contact/exploratory `H=5` trajectory (paired Fork-JEPA fork!)
       - `k=3`: diverse exploratory / random-impulse `H=5` trajectory!
  4. Real causal lookback history `L=3` (`obs_hist: (3, 84)`, `ent_hist: (3, 6, 14)`,
     `act_hist_raw: (2, 9)`) with ZERO duplicated frames!
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import (
    DOMAIN_TO_ID,
    MAX_ACT_DIM,
    OFFICIAL_DOMAINS_S54,
    OFFICIAL_SPEC_S54,
    OfficialEnvS54,
    hold_still_action,
    official_action_to_node_action,
    pad_act_raw,
)

DATA_S54 = ROOT / 'data/stage54'
HORIZON_S54 = 5
SPLIT_SEED_BASES = {
    'train': 6400000,
    'val':   6700000,
    'test':  7000000,
}


def _sample_single_action(domain, obs, rng, mode='contact', style=0):
    """Sample a legal official continuous action in `[-1, 1]^{act_dim}` with rich interaction coverage."""
    adim = OFFICIAL_SPEC_S54[domain]['act_dim']
    if mode == 'hold':
        return hold_still_action(domain, obs['official_obs'])
    if mode == 'uniform':
        return rng.uniform(-1.0, 1.0, size=(adim,)).astype(np.float32)

    x = obs['x']
    a = rng.uniform(-0.85, 0.85, size=(adim,)).astype(np.float32)
    if domain in ('fetch_push', 'fetch_slide'):
        # Mix approach-to-object, push-through-toward-goal, and high-impulse slide strikes!
        d_go = x[1, :3] - x[0, :3]
        dn = float(np.linalg.norm(d_go))
        if style == 1 and dn < 0.6:
            # High-impulse strike toward goal or random horizontal direction (crucial for FetchSlide!)
            d_og = obs['goal_blocks'][0, :3] - x[1, :3]
            dgn = float(np.linalg.norm(d_og))
            dir_v = (d_og / max(dgn, 1e-4)) if (rng.random() < 0.6 and dgn > 0.05) else rng.normal(0.0, 1.0, size=3)
            dir_v[2] = rng.uniform(-0.3, 0.1)
            u = (dir_v / max(float(np.linalg.norm(dir_v)), 1e-4)) * rng.uniform(0.8, 1.0)
        elif dn > 0.10:
            u = (d_go / dn) * rng.uniform(0.65, 1.0) + rng.normal(0.0, 0.25, size=3)
        else:
            u = rng.uniform(-1.0, 1.0, size=3)
        a[:3] = np.clip(u, -1.0, 1.0)
        a[3] = float(rng.choice([-1.0, 0.0, 1.0]))
    elif domain in ('ogbench_single', 'ogbench_double'):
        ci = 1 if domain == 'ogbench_single' else int(1 + (style % 2))
        d_ec = x[ci, :3] - x[0, :3]
        dn = float(np.linalg.norm(d_ec))
        if style == 2 and dn < 0.65:
            # Grasp & lift/carry motion toward goal or random 3D displacement!
            d_cg = obs['goal_blocks'][ci - 1, :3] - x[ci, :3]
            dgn = float(np.linalg.norm(d_cg))
            u = (d_cg / max(dgn, 1e-4)) * rng.uniform(0.6, 1.0) + np.array([0.0, 0.0, rng.uniform(-0.1, 0.7)])
            a[:3] = np.clip(u + rng.normal(0.0, 0.2, size=3), -1.0, 1.0)
            a[3] = float(rng.uniform(-1.0, 1.0))
            a[4] = float(rng.choice([0.8, 1.0]))  # close gripper
        else:
            u = ((d_ec / dn) * rng.uniform(0.6, 1.0) + rng.normal(0.0, 0.3, size=3)) if dn > 0.22 else rng.uniform(-1.0, 1.0, size=3)
            a[:3] = np.clip(u, -1.0, 1.0)
            a[3] = float(rng.uniform(-1.0, 1.0))
            a[4] = float(rng.choice([-1.0, -0.5, 0.0, 0.5, 1.0]))
    elif domain == 'pusht':
        b_xy = obs['official_obs'][2:4]
        a_xy = obs['official_obs'][0:2]
        if style == 1 and float(np.linalg.norm(b_xy - a_xy)) < 90.0:
            # Push T-block along tangent/offset to generate rich rotational + translational contact!
            ang = float(rng.uniform(-np.pi, np.pi))
            rad = float(rng.uniform(40.0, 120.0))
            tgt = b_xy + np.array([rad * np.cos(ang), rad * np.sin(ang)], dtype=np.float32)
        elif float(np.linalg.norm(b_xy - a_xy)) > 60.0:
            tgt = b_xy + rng.normal(0.0, 35.0, size=2)
        else:
            tgt = b_xy + rng.uniform(-100.0, 100.0, size=2)
        a = np.clip((tgt / 256.0) - 1.0, -1.0, 1.0).astype(np.float32)
    elif domain.startswith('cw_'):
        # Official CausalWorld normalized 9D 3-finger EE action (lo=[-0.5,-0.5,0], hi=[0.5,0.5,0.5])!
        bi = 0 if domain != 'cw_stacking2' else int(style % 2)
        c_m = x[bi, :3] * 0.065  # physical meters
        c_norm = np.array([
            np.clip(c_m[0] / 0.5, -0.65, 0.65),
            np.clip(c_m[1] / 0.5, -0.65, 0.65),
            np.clip((c_m[2] - 0.25) / 0.25, -0.95, 0.85),
        ], dtype=np.float32)
        angs = [np.pi / 2.0, -np.pi / 6.0, -5.0 * np.pi / 6.0]
        if style == 1:
            # 3-finger radial pinch & vertical lift around cube (teaches picking & stacking physics!)
            rad_xy = float(rng.uniform(0.03, 0.14))  # normalized xy radius (=1.5cm..7cm)
            z_off = float(rng.uniform(-0.05, 0.50))  # lift up to +12.5cm!
            for fi, ang in enumerate(angs):
                a[3 * fi:3 * fi + 3] = np.clip(
                    c_norm + np.array([rad_xy * np.cos(ang), rad_xy * np.sin(ang), z_off], dtype=np.float32)
                    + rng.normal(0.0, 0.06, size=3),
                    -1.0, 1.0,
                )
        elif style == 2:
            # Push cube toward goal or random lateral sweep with all 3 fingers
            g_m = obs['goal_blocks'][bi, :3] * 0.065
            d_g = g_m - c_m
            dn = float(np.linalg.norm(d_g[:2]))
            push_xy = (d_g[:2] / max(dn, 1e-4)) * float(rng.uniform(0.08, 0.22)) if dn > 0.02 else rng.uniform(-0.2, 0.2, size=2)
            for fi, ang in enumerate(angs):
                a[3 * fi:3 * fi + 3] = np.clip(
                    c_norm + np.array([push_xy[0] + 0.06 * np.cos(ang), push_xy[1] + 0.06 * np.sin(ang), rng.uniform(-0.04, 0.12)], dtype=np.float32),
                    -1.0, 1.0,
                )
        else:
            for fi in range(3):
                a[3 * fi:3 * fi + 3] = np.clip(c_norm + rng.normal(0.0, 0.28, size=3), -1.0, 1.0)
    return a.astype(np.float32)


def _sample_action_seq(domain, obs, rng, h_len=HORIZON_S54, mode='contact', style=0):
    """Build a coherent `H`-step continuous action sequence `(H, act_dim)` (smooth or exploratory)."""
    adim = OFFICIAL_SPEC_S54[domain]['act_dim']
    if mode == 'hold':
        a_h = hold_still_action(domain, obs['official_obs'])
        return np.repeat(a_h[None], h_len, axis=0)
    if mode == 'uniform':
        # Piecewise smooth + random impulse trajectory across H steps
        a0 = rng.uniform(-1.0, 1.0, size=(adim,)).astype(np.float32)
        seq = [a0]
        for _ in range(1, h_len):
            a_next = np.clip(0.55 * seq[-1] + 0.45 * rng.uniform(-1.0, 1.0, size=(adim,)), -1.0, 1.0).astype(np.float32)
            seq.append(a_next)
        return np.stack(seq, axis=0)

    # Contact/exploratory smooth multi-step trajectory (e.g. approach -> push/pinch -> lift!)
    a0 = _sample_single_action(domain, obs, rng, mode='contact', style=style)
    seq = [a0]
    for hi in range(1, h_len):
        if domain.startswith('cw_') and style == 1:
            # Smoothly ramp z upward during pinch-and-lift sequence!
            a_n = seq[-1].copy()
            for fi in range(3):
                a_n[3 * fi + 2] = np.clip(a_n[3 * fi + 2] + rng.uniform(0.03, 0.14), -1.0, 1.0)
                a_n[3 * fi:3 * fi + 2] = np.clip(a_n[3 * fi:3 * fi + 2] + rng.normal(0.0, 0.05, size=2), -1.0, 1.0)
        elif domain in ('fetch_push', 'fetch_slide', 'ogbench_single', 'ogbench_double'):
            a_n = np.clip(0.70 * seq[-1] + rng.normal(0.0, 0.35, size=(adim,)), -1.0, 1.0).astype(np.float32)
        else:
            a_n = np.clip(0.75 * seq[-1] + rng.normal(0.0, 0.25, size=(adim,)), -1.0, 1.0).astype(np.float32)
        seq.append(a_n.astype(np.float32))
    return np.stack(seq, axis=0)


def _worker_collect_s54(args):
    domain, seeds, samples_per_ep, h_len = args
    env = OfficialEnvS54(domain)
    dom_id = DOMAIN_TO_ID[domain]
    adim = env.act_dim
    recs = []
    try:
        for s in seeds:
            rng = np.random.default_rng(int(s) + 5401)
            obs = env.reset(seed=int(s))
            # Choose `samples_per_ep` target timesteps spread cleanly across EARLY, MID, and LATE episode!
            max_fork_t = max(4, env.max_steps - h_len - 1)
            # Stratified bins across [2, max_fork_t] so EVERY episode covers early + mid + late states!
            edges = np.linspace(2, max_fork_t, samples_per_ep + 1).astype(int)
            target_ts = sorted(set(
                int(rng.integers(edges[i], max(edges[i] + 1, edges[i + 1] + 1)))
                for i in range(samples_per_ep)
            ))
            ep_style = int(rng.integers(0, 3))
            cur_t = 0
            for tgt_t in target_ts:
                # Advance episode cleanly using diverse exploratory behaviors until `tgt_t`!
                while cur_t < tgt_t:
                    # Periodically switch exploration style so episodes traverse rich multi-phase states
                    if cur_t % 6 == 0:
                        ep_style = int(rng.integers(0, 3))
                    m_step = 'contact' if rng.random() < 0.78 else 'uniform'
                    a_step = _sample_single_action(domain, obs, rng, mode=m_step, style=ep_style)
                    obs, _, term, trunc, _ = env.step(a_step)
                    cur_t += 1
                    if term or trunc:
                        break
                if cur_t < 2 or env.step_count >= env.max_steps - 1:
                    break

                # Build K=4 paired H-step fork trajectories from EXACT restored state `s_t`:
                # k=0: true hold-still; k=1: logged exploratory; k=2: alternative fork; k=3: uniform/impulse!
                st1 = int(rng.integers(0, 3))
                st2 = (st1 + 1 + int(rng.integers(0, 2))) % 3
                a_seqs = np.stack([
                    _sample_action_seq(domain, obs, rng, h_len=h_len, mode='hold'),
                    _sample_action_seq(domain, obs, rng, h_len=h_len, mode='contact', style=st1),
                    _sample_action_seq(domain, obs, rng, h_len=h_len, mode='contact', style=st2),
                    _sample_action_seq(domain, obs, rng, h_len=h_len, mode='uniform'),
                ], axis=0).astype(np.float32)  # (4, H, act_dim)

                obs_fut, ent_fut, rew_fut, _, _ = env.rollout_fork_trajectories(a_seqs)

                a_raw_pad = np.zeros((4, h_len, MAX_ACT_DIM), dtype=np.float32)
                a_raw_pad[:, :, :adim] = a_seqs
                a_node_seq = official_action_to_node_action(domain, a_seqs).astype(np.float32)

                recs.append(dict(
                    obs_hist=obs['obs_hist'].astype(np.float32),           # (3, 84)
                    ent_hist=obs['ent_hist'].astype(np.float32),           # (3, 6, 14)
                    act_hist_raw=obs['act_hist_raw'].astype(np.float32),   # (2, 9)
                    act_hist_node=obs['act_hist_node'].astype(np.float32), # (2, 6, 7)
                    hist_valid=obs['hist_valid'].astype(np.float32),       # (3,) all 1.0 since cur_t >= 2!
                    a_raw_seq=a_raw_pad,                                   # (4, H, 9)
                    a_node_seq=a_node_seq,                                 # (4, H, 6, 7)
                    obs_fut=obs_fut.astype(np.float32),                    # (4, H, 84)
                    ent_fut=ent_fut.astype(np.float32),                    # (4, H, 6, 14)
                    rew_fut=rew_fut.astype(np.float32),                    # (4, H)
                    obs_mask=obs['obs_mask'].astype(np.float32),           # (84,)
                    act_mask=obs['act_mask'].astype(np.float32),           # (9,)
                    role=obs['role'].astype(np.float32),                   # (6, 3)
                    parts=obs['parts'].astype(np.float32),                 # (6, 2, 6)
                    part_mask=obs['part_mask'].astype(np.float32),         # (6, 2)
                    goal_blocks=obs['goal_blocks'].astype(np.float32),     # (2, 9)
                    domain_id=int(dom_id),
                    target_idx=0 if (domain == 'pusht' or domain.startswith('cw_')) else 1,
                    ep_step=int(cur_t),
                ))
    finally:
        env.close()
    return recs


def collect_split(domains=OFFICIAL_DOMAINS_S54, split='train', n_scenes=1536, samples_per_ep=4,
                  horizon=HORIZON_S54, workers=16, force=False):
    DATA_S54.mkdir(parents=True, exist_ok=True)
    # Extra episode margin in case PushT terminates early on some episodes
    n_eps = max(6, int(np.ceil(int(n_scenes) * 1.15 / samples_per_ep)))
    for idx, dom in enumerate(domains):
        out_p = DATA_S54 / f'{dom}_{split}.pt'
        if out_p.exists() and not force:
            print(f'[SKIP] {out_p.name} already exists.', flush=True)
            continue
        t0 = time.monotonic()
        sb = SPLIT_SEED_BASES[split] + idx * 30000
        all_seeds = [sb + i for i in range(n_eps)]
        w_use = min(workers, len(all_seeds), 8 if dom.startswith('cw_') else workers)
        chunks = [all_seeds[i::w_use] for i in range(w_use) if all_seeds[i::w_use]]
        recs = []
        with ProcessPoolExecutor(max_workers=len(chunks)) as ex:
            for part in ex.map(_worker_collect_s54, [(dom, c, samples_per_ep, horizon) for c in chunks]):
                recs.extend(part)
        recs = recs[:n_scenes]
        pack = {
            k: torch.from_numpy(np.stack([r[k] for r in recs], axis=0))
            for k in (
                'obs_hist', 'ent_hist', 'act_hist_raw', 'act_hist_node', 'hist_valid',
                'a_raw_seq', 'a_node_seq', 'obs_fut', 'ent_fut', 'rew_fut',
                'obs_mask', 'act_mask', 'role', 'parts', 'part_mask', 'goal_blocks',
            )
        }
        pack['domain_id'] = torch.tensor([r['domain_id'] for r in recs], dtype=torch.long)
        pack['target_idx'] = torch.tensor([r['target_idx'] for r in recs], dtype=torch.long)
        pack['ep_step'] = torch.tensor([r['ep_step'] for r in recs], dtype=torch.long)
        steps_np = pack['ep_step'].numpy()
        torch.save(pack, out_p)
        print(
            f'  [S54-DATA] {out_p.name:28s}: n={len(recs):4d} x K=4 x H={horizon} '
            f'| ep_step min={steps_np.min():2d} med={int(np.median(steps_np)):2d} max={steps_np.max():2d} '
            f'({time.monotonic()-t0:5.1f}s)',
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
    collect_split(args.domains, 'train', n_scenes=args.n_train, samples_per_ep=args.samples_per_ep, horizon=args.horizon, workers=args.workers, force=args.force)
    collect_split(args.domains, 'val', n_scenes=args.n_val, samples_per_ep=args.samples_per_ep, horizon=args.horizon, workers=args.workers, force=args.force)
    collect_split(args.domains, 'test', n_scenes=args.n_test, samples_per_ep=args.samples_per_ep, horizon=args.horizon, workers=args.workers, force=args.force)
