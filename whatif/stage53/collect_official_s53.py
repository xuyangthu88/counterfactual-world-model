"""Stage 53 Official-API 8-Benchmark Paired Fork-Future Dataset Collector.

Collects clean paired counterfactual fork-future transitions `(K=4 branches per state)`
from 100% UNMODIFIED official upstream environments (ZERO invented benchmarks!):
  - `fetch_push`     : FetchPushDense-v4  (4D official action)
  - `fetch_slide`    : FetchSlideDense-v4 (4D official action)
  - `ogbench_single` : OGBench cube-single-play-v0 (5D official action)
  - `ogbench_double` : OGBench cube-double-play-v0 (5D official action)
  - `pusht`          : PushTEnv (2D official action, frameskip=5)
  - `cw_pushing`     : CausalWorld pushing (9D simultaneous 3-finger action, frameskip=5)
  - `cw_picking`     : CausalWorld picking (9D simultaneous 3-finger action, frameskip=5)
  - `cw_stacking2`   : CausalWorld stacking2 (9D simultaneous 3-finger action, frameskip=5)

All splits (`train`, `val`, `test`) use strictly disjoint 31-bit hashed seeds (`seed_hash31`).
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from whatif.effects.collect import ROOT
from whatif.stage53.official_envs_s53 import (
    OFFICIAL_DOMAINS_S53,
    OFFICIAL_SPEC_S53,
    OfficialEnvS53,
    official_action_to_node_action,
)

DATA_S53 = ROOT / 'data/stage53'
SPLIT_SEED_BASES = {
    'train': 5300000,
    'val':   5600000,
    'test':  5900000,
}


def _sample_exploratory_action(domain, obs, rng, mode='contact'):
    """Sample a legal official continuous action in `[-1, 1]^{act_dim}` with rich contact coverage."""
    adim = OFFICIAL_SPEC_S53[domain]['act_dim']
    if mode == 'zero':
        if domain == 'pusht':
            # Hold agent near its current position in normalized [-1, 1]^2
            ax_n = np.clip((obs['official_obs'][:2] / 256.0) - 1.0, -1.0, 1.0)
            return ax_n.astype(np.float32)
        return np.zeros((adim,), dtype=np.float32)

    if mode == 'uniform':
        return rng.uniform(-1.0, 1.0, size=(adim,)).astype(np.float32)

    # Contact-seeking exploratory proposal strictly inside official action bounds [-1, 1]^d
    x = obs['x']
    a = rng.uniform(-0.85, 0.85, size=(adim,)).astype(np.float32)
    if domain in ('fetch_push', 'fetch_slide'):
        # Direct gripper toward object + random push perturbation; vary gripper dim freely
        d_go = (x[1, :3] - x[0, :3])
        dn = float(np.linalg.norm(d_go))
        if dn > 0.08:
            u = (d_go / dn) * rng.uniform(0.55, 1.0) + rng.normal(0.0, 0.25, size=3)
        else:
            u = rng.uniform(-1.0, 1.0, size=3)
        a[:3] = np.clip(u, -1.0, 1.0)
        a[3] = float(rng.choice([-1.0, -0.5, 0.0, 0.5, 1.0]))
    elif domain in ('ogbench_single', 'ogbench_double'):
        # Direct UR5e effector toward a randomly chosen cube + full yaw & gripper diversity
        ci = 1 if domain == 'ogbench_single' else int(rng.choice([1, 2]))
        d_ec = (x[ci, :3] - x[0, :3])
        dn = float(np.linalg.norm(d_ec))
        if dn > 0.25:
            u = (d_ec / dn) * rng.uniform(0.55, 1.0) + rng.normal(0.0, 0.30, size=3)
        else:
            u = rng.uniform(-1.0, 1.0, size=3)
        a[:3] = np.clip(u, -1.0, 1.0)
        a[3] = float(rng.uniform(-1.0, 1.0))  # full official yaw
        a[4] = float(rng.choice([-1.0, -0.5, 0.0, 0.5, 1.0]))  # full official gripper
    elif domain == 'pusht':
        # Target point near T-block + push-through offset inside official [0, 512]^2 -> [-1, 1]^2
        b_xy = obs['official_obs'][2:4]
        a_xy = obs['official_obs'][0:2]
        if float(np.linalg.norm(b_xy - a_xy)) > 65.0:
            tgt = b_xy + rng.normal(0.0, 35.0, size=2)
        else:
            tgt = b_xy + rng.uniform(-90.0, 90.0, size=2)
        a = np.clip((tgt / 256.0) - 1.0, -1.0, 1.0).astype(np.float32)
    elif domain.startswith('cw_'):
        # Move ALL 3 fingers simultaneously around/into the cube(s) with diverse pinch/lift/push motions!
        bi = 0 if domain != 'cw_stacking2' else int(rng.choice([0, 1]))
        c_pos = x[bi, :3] * 0.065  # physical meters
        base_n = np.array([
            np.clip(c_pos[0] / 0.16, -0.8, 0.8),
            np.clip(c_pos[1] / 0.16, -0.8, 0.8),
            np.clip((c_pos[2] - 0.16) / 0.14, -0.92, 0.85),
        ], dtype=np.float32)
        if rng.random() < 0.45:
            # 3-finger radial pinch / lift motion around cube center (rich grasping & lifting physics!)
            angs = [np.pi / 2.0, -np.pi / 6.0, -5.0 * np.pi / 6.0]
            rad = float(rng.uniform(0.03, 0.25))
            z_off = float(rng.uniform(-0.08, 0.55))
            for fi, ang in enumerate(angs):
                a[3 * fi:3 * fi + 3] = np.clip(
                    base_n + np.array([rad * np.cos(ang), rad * np.sin(ang), z_off], dtype=np.float32)
                    + rng.normal(0.0, 0.12, size=3),
                    -1.0, 1.0,
                )
        else:
            for fi in range(3):
                a[3 * fi:3 * fi + 3] = np.clip(base_n + rng.normal(0.0, 0.42, size=3), -1.0, 1.0)
    return a


def _worker_collect_official(args):
    domain, seeds, samples_per_ep = args
    env = OfficialEnvS53(domain)
    recs = []
    try:
        for s in seeds:
            rng = np.random.default_rng(int(s) + 991)
            obs = env.reset(seed=int(s))
            # Execute 1 exploratory step first so `fact` & `fa` contain real live motion!
            a_init = _sample_exploratory_action(domain, obs, rng, mode='contact')
            obs, _, term, trunc, _ = env.step(a_init)
            if term or trunc:
                continue

            for sp_i in range(samples_per_ep):
                # Build K=4 paired counterfactual official actions from CURRENT exact official state:
                # k=0: zero/hold action; k=1,2: contact-seeking actions; k=3: uniform random action!
                a_raw = np.stack([
                    _sample_exploratory_action(domain, obs, rng, mode='zero'),
                    _sample_exploratory_action(domain, obs, rng, mode='contact'),
                    _sample_exploratory_action(domain, obs, rng, mode='contact'),
                    _sample_exploratory_action(domain, obs, rng, mode='uniform'),
                ], axis=0).astype(np.float32)  # (4, act_dim)
                poses, _, _, _ = env.rollout_fork_branches(a_raw)  # (4, 5, 6, 9)
                a_node = official_action_to_node_action(domain, a_raw)  # (4, 6, 7)

                recs.append(dict(
                    x=obs['x'].astype(np.float32),
                    fact=obs['fact'].astype(np.float32),
                    fa=obs['fa'].astype(np.float32),
                    role=obs['role'].astype(np.float32),
                    geom=obs['geom'].astype(np.float32),
                    parts=obs['parts'].astype(np.float32),
                    part_mask=obs['part_mask'].astype(np.float32),
                    goal=obs['goal'].astype(np.float32),
                    a=a_node.astype(np.float32),
                    a_raw=a_raw.astype(np.float32),
                    reset=np.zeros((4, 6, 9), dtype=np.float32),
                    pose=poses.astype(np.float32),
                    target_idx=0 if (domain == 'pusht' or domain.startswith('cw_')) else 1,
                ))
                # Advance 2 exploratory steps along contact-rich actions to diversify episode states!
                for _adv in range(2):
                    a_step = _sample_exploratory_action(domain, obs, rng, mode='contact' if rng.random() < 0.75 else 'uniform')
                    obs, _, term, trunc, _ = env.step(a_step)
                    if term or trunc:
                        break
                if term or trunc:
                    break
    finally:
        env.close()
    return recs


def collect_split(domains=OFFICIAL_DOMAINS_S53, split='train', n_scenes=1536, samples_per_ep=4, workers=16, force=False):
    DATA_S53.mkdir(parents=True, exist_ok=True)
    n_eps = max(4, (int(n_scenes) + samples_per_ep - 1) // samples_per_ep)
    for idx, dom in enumerate(domains):
        out_p = DATA_S53 / f'{dom}_{split}.pt'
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
            for part in ex.map(_worker_collect_official, [(dom, c, samples_per_ep) for c in chunks]):
                recs.extend(part)
        recs = recs[:n_scenes]
        m = len(recs)
        pack = {
            k: torch.from_numpy(np.stack([r[k] for r in recs], axis=0))
            for k in ('x', 'fact', 'fa', 'role', 'geom', 'parts', 'part_mask', 'goal', 'a', 'a_raw', 'reset', 'pose')
        }
        pack['target_idx'] = torch.tensor([r['target_idx'] for r in recs], dtype=torch.long)
        pack['widths'] = torch.tensor([1.0, 1.0, 2.0, 2.0, 2.0], dtype=torch.float32)[None].expand(m, -1).contiguous()
        pack['native_widths'] = torch.ones((m, 8), dtype=torch.float32)
        pack['nominal_widths'] = torch.tensor([1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0], dtype=torch.float32)[None].expand(m, -1).contiguous()
        pack['end_idx'] = torch.tensor([0, 1, 3, 5, 7], dtype=torch.long)[None].expand(m, -1).contiguous()
        pack['window'] = torch.tensor([
            [1, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 1, 0, 0, 0, 0],
            [0, 0, 0, 0, 1, 1, 0, 0],
            [0, 0, 0, 0, 0, 0, 1, 1],
        ], dtype=torch.bool)[None].expand(m, -1, -1).contiguous()
        torch.save(pack, out_p)
        print(f'  [S53-DATA] {out_p.name:28s}: n={m:4d} x K=4 ({time.monotonic()-t0:5.1f}s)', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--domains', nargs='+', default=list(OFFICIAL_DOMAINS_S53))
    p.add_argument('--n_train', type=int, default=1536)
    p.add_argument('--n_val', type=int, default=256)
    p.add_argument('--n_test', type=int, default=256)
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--force', action='store_true')
    args = p.parse_args()
    collect_split(args.domains, 'train', n_scenes=args.n_train, workers=args.workers, force=args.force)
    collect_split(args.domains, 'val', n_scenes=args.n_val, workers=args.workers, force=args.force)
    collect_split(args.domains, 'test', n_scenes=args.n_test, workers=args.workers, force=args.force)
