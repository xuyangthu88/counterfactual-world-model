"""Stage 48 Parallel Data Collector for ALL 4 New Counterfactual Benchmarks:
  - `fetch_push`   (Official MuJoCo FetchPush-v4)
  - `fetch_slide`  (Official MuJoCo FetchSlide-v4)
  - `ogbench_cube` (Official MuJoCo OGBench cube-single/double -> OOD cube-triple!)
  - `tworoom`      (State-Space Two-Room with hidden cross-zone dynamics switch + 1->3 obstacles!)

Generates exact paired B=4 counterfactual branches from identical restored simulator states:
  - branch 0: zero action do(empty)
  - branch 1: contact-directed / doorway-directed action (ensures contact/zone switching!)
  - branch 2: divergent active action (often misses contact / stays in Room A!)
  - branch 3: wide random active action
Saves compact `.pt` datasets to `data/stage48/{domain}_{train,id,transfer}.pt`.
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np
import torch

from whatif.effects.collect import ROOT
from .envs import ACT_DIM, N_SLOTS, NEW4_ACT_BOUNDS, NEW4_DOMAINS, STATE_DIM, make_stage48_env

DATA_DIR = ROOT / 'data/stage48'

SPLIT_SPECS = {
    'train':    dict(n_eps=480, steps_per_ep=3, seed_base=100000),
    'id':       dict(n_eps=100, steps_per_ep=2, seed_base=200000),
    'transfer': dict(n_eps=140, steps_per_ep=2, seed_base=300000),
}


def _sample_paired_actions(obs, domain, rng):
    """Sample 4 diverse paired candidate actions from the current state (k=0 zero, k=1..3 active)."""
    sc = NEW4_ACT_BOUNDS[domain]
    t_idx = obs['target_idx']
    acts = np.zeros((4, N_SLOTS, ACT_DIM), np.float32)

    # Branch 0: zero action do(empty)
    # Branch 1: directed toward target object (or doorway/goal in tworoom) -> rich contact/zone switch!
    acts[1, 0, 0] = 1.0
    if domain == 'tworoom':
        # Direct toward goal or across doorway
        tgt_p = obs['goal'][:2]
        d = tgt_p - obs['x'][0, :2]
        dn = d / max(float(np.linalg.norm(d)), 1e-4)
        aj = float(rng.uniform(-0.45, 0.45))
        ca, sa = np.cos(aj), np.sin(aj)
        mag = float(rng.uniform(0.55, 1.0))
        acts[1, 0, 1:3] = np.clip([ca * dn[0] - sa * dn[1], sa * dn[0] + ca * dn[1]], -1, 1) * mag * sc[:2]
    else:
        d = obs['x'][t_idx, :3] - obs['x'][0, :3]
        dn = d / max(float(np.linalg.norm(d)), 1e-4)
        aj = float(rng.uniform(-0.45, 0.45))
        ca, sa = np.cos(aj), np.sin(aj)
        dx, dy = ca * dn[0] - sa * dn[1], sa * dn[0] + ca * dn[1]
        mag = float(rng.uniform(0.60, 1.0))
        acts[1, 0, 1:4] = np.clip([dx * mag, dy * mag, dn[2] * 0.6 + float(rng.uniform(-0.2, 0.1))], -1, 1) * sc[:3]
        if domain == 'ogbench_cube':
            acts[1, 0, 4] = float(rng.uniform(-0.5, 1.0)) * sc[3]

    # Branch 2: opposite/orthogonal action (often non-contact or opposite zone!)
    acts[2, 0, 0] = 1.0
    if domain == 'tworoom':
        acts[2, 0, 1:3] = -acts[1, 0, 1:3] * float(rng.uniform(0.5, 1.0)) + rng.uniform(-0.3, 0.3, 2) * sc[:2]
        acts[2, 0, 1:3] = np.clip(acts[2, 0, 1:3], -sc[:2], sc[:2])
    else:
        acts[2, 0, 1:7] = rng.uniform(-1.0, 1.0, 6) * sc
        # Bias away from target half the time to create sharp contact/no-contact pairs
        if rng.random() < 0.5:
            acts[2, 0, 1:3] = -acts[1, 0, 1:3] * float(rng.uniform(0.5, 1.0))

    # Branch 3: wide uniform action across entire action box
    acts[3, 0, 0] = 1.0
    acts[3, 0, 1:7] = rng.uniform(-1.0, 1.0, 6) * sc
    return acts


def _worker_collect(args):
    domain, split, seeds, steps_per_ep = args
    env = make_stage48_env(domain)
    recs = []
    try:
        for sd in seeds:
            rng = np.random.default_rng(sd ^ 0x5A17)
            obs = env.reset(split=split, seed=int(sd))
            for st in range(steps_per_ep):
                acts = _sample_paired_actions(obs, domain, rng)
                poses = env.rollout_paired_branches(acts)       # (4, 5, 6, 9)
                recs.append(dict(
                    x=obs['x'].astype(np.float32),
                    fact=obs['fact'].astype(np.float32),
                    fa=obs['fa'].astype(np.float32),
                    role=obs['role'].astype(np.float32),
                    geom=obs['geom'].astype(np.float32),
                    parts=obs['parts'].astype(np.float32),
                    part_mask=obs['part_mask'].astype(np.float32),
                    goal=obs['goal'].astype(np.float32),
                    a=acts.astype(np.float32),
                    reset=np.zeros((4, N_SLOTS, STATE_DIM), np.float32),
                    pose=poses.astype(np.float32),
                    target_idx=int(obs['target_idx']),
                    coll_mask=obs['coll_mask'].astype(np.float32),
                ))
                # Step forward with one of the active branches so step 1..2 explore diverse states!
                chosen = int(rng.choice([1, 2, 3]))
                obs, _, done, _ = env.step(acts[chosen])
                if done:
                    break
    finally:
        env.close()
    return recs


def collect_domain_split(domain, split, workers=16, force=False):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_p = DATA_DIR / f'{domain}_{split}.pt'
    if out_p.exists() and not force:
        d = torch.load(out_p, weights_only=False)
        print(f'[SKIP] {out_p.name}: {len(d["x"])} scenes already exists.', flush=True)
        return

    spec = SPLIT_SPECS[split]
    n_eps = spec['n_eps']
    steps_per_ep = spec['steps_per_ep']
    sb = spec['seed_base'] + NEW4_DOMAINS.index(domain) * 20000
    all_seeds = [sb + i for i in range(n_eps)]
    chunks = [all_seeds[i::workers] for i in range(workers)]
    chunks = [c for c in chunks if c]

    t0 = time.monotonic()
    all_recs = []
    with ProcessPoolExecutor(max_workers=len(chunks)) as ex:
        for part in ex.map(_worker_collect, [(domain, split, c, steps_per_ep) for c in chunks]):
            all_recs.extend(part)

    # Pack into unified torch tensor dict matching `whatif.neural_scm` conventions!
    m = len(all_recs)
    widths = torch.tensor([1.0, 1.0, 2.0, 2.0, 2.0], dtype=torch.float32)[None].expand(m, -1).contiguous()
    native_widths = torch.ones((m, 8), dtype=torch.float32)
    nominal_widths = torch.tensor([1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0], dtype=torch.float32)[None].expand(m, -1).contiguous()
    end_idx = torch.tensor([0, 1, 3, 5, 7], dtype=torch.long)[None].expand(m, -1).contiguous()
    window = torch.tensor([
        [1, 0, 0, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0, 0, 0],
        [0, 0, 1, 1, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 1, 0, 0],
        [0, 0, 0, 0, 0, 0, 1, 1],
    ], dtype=torch.bool)[None].expand(m, -1, -1).contiguous()

    pack = {
        k: torch.from_numpy(np.stack([r[k] for r in all_recs], axis=0))
        for k in ('x', 'fact', 'fa', 'role', 'geom', 'parts', 'part_mask', 'goal', 'a', 'reset', 'pose', 'coll_mask')
    }
    pack['target_idx'] = torch.tensor([r['target_idx'] for r in all_recs], dtype=torch.long)
    pack['widths'] = widths
    pack['native_widths'] = native_widths
    pack['nominal_widths'] = nominal_widths
    pack['end_idx'] = end_idx
    pack['window'] = window
    torch.save(pack, out_p)

    # Print quick sanity stats (dynamic object cf-difference magnitude!)
    dyn = pack['role'][..., 0] > 0.5
    diff_12 = (pack['pose'][:, 1, -1, :, :3] - pack['pose'][:, 2, -1, :, :3]).norm(dim=-1)
    print(
        f'[COLLECT] {domain:13s} {split:8s} -> {m:4d} scenes ({m*4:5d} branches) in {time.monotonic()-t0:4.1f}s '
        f'| dyn_cf_diff_mean={diff_12[dyn].mean():.3f}',
        flush=True,
    )


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--domains', nargs='+', default=list(NEW4_DOMAINS))
    p.add_argument('--splits', nargs='+', default=['train', 'id', 'transfer'])
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--force', action='store_true')
    args = p.parse_args()
    for d in args.domains:
        for sp in args.splits:
            collect_domain_split(d, sp, workers=args.workers, force=args.force)
