"""Stage 52 Collision-Free Manifests, RNG-Safe Vector Env & Full-State SHA-256 Auditing.

Preserves Stage 49/50/51 data & results strictly untouched.
Generates a brand-new collision-free frozen confirmation split (`data/stage52/`) ONLY AFTER
all Stage 52 models and planner configurations are locked strictly on `train` / `val`.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault('MUJOCO_GL', 'egl')

import numpy as np
import torch

from whatif.effects.collect import ROOT
from whatif.stage48.envs import NEW4_ACT_BOUNDS, NEW4_DOMAINS, NEW4_HORIZON
from whatif.stage49.manifest import DATA_S49, extract_manifest_entry, restore_from_manifest
from whatif.stage50.manifest_s50 import (
    _capture_init_cube_phys,
    aggregate_audited_metrics,
    manifest_full_fingerprint,
)
from .envs_s52 import (
    Stage52GymEnv,
    compute_audited_step_metrics_s52,
    make_stage52_env,
    seed_hash31,
)

DATA_S52 = ROOT / 'data' / 'stage52'
OUT_S52 = ROOT / 'results' / 'stage52'

# Brand-new collision-free seed ranges (hashed via `seed_hash31`, disjoint from Stage 48/49/50/51)
CONFIRM_S52_R2_SEED_BASE = 4000000
CONFIRM_S52_CTRL_SEED_BASE = 4100000


class ManifestVectorEnvS52:
    """In-process vectorized env pool with RNG-safe train resets, full-state replay, & true API metrics."""

    def __init__(self, domain, num_envs=16):
        self.domain = domain
        self.num_envs = int(num_envs)
        self.envs = [make_stage52_env(domain) for _ in range(self.num_envs)]
        self._init_cube_phys = [None] * self.num_envs

    def reset_batch_train(self, seeds):
        out = []
        rng_state = np.random.get_state()
        try:
            for i, s in enumerate(seeds):
                np.random.seed(seed_hash31(s))
                out.append(self.envs[i].reset(split='train', seed=int(s)))
                self._init_cube_phys[i] = _capture_init_cube_phys(self.envs[i])
        finally:
            np.random.set_state(rng_state)
        return out

    def reset_batch(self, split, seeds):
        assert split == 'train'
        return self.reset_batch_train(seeds)

    def reset_batch_manifest(self, entries):
        assert len(entries) <= self.num_envs
        out = []
        for i in range(len(entries)):
            out.append(restore_from_manifest(self.envs[i], entries[i]))
            self._init_cube_phys[i] = _capture_init_cube_phys(self.envs[i])
        return out

    def step_batch(self, actions_np):
        out = []
        for i in range(len(actions_np)):
            o, r, done, info = self.envs[i].step(actions_np[i])
            am = compute_audited_step_metrics_s52(self.envs[i], info['dist_next'], self._init_cube_phys[i])
            info.update(am)
            out.append((o, r, done, info))
        return out

    def close(self):
        for e in self.envs:
            e.close()


class Stage52ManifestGymEnv(Stage52GymEnv):
    """MDP-fixed Gymnasium wrapper with full-state manifest replay, RNG isolation, & true API metrics."""

    def __init__(self, domain, split='train', seed_base=750000):
        super().__init__(domain, split=split, seed_base=seed_base)
        self._init_cube_phys = None

    def reset(self, *, seed=None, options=None):
        if options is not None and 'manifest_entry' in options:
            self._last_obs_dict = restore_from_manifest(self.core, options['manifest_entry'])
            self._init_cube_phys = _capture_init_cube_phys(self.core)
            return self.flatten_obs(self._last_obs_dict), dict(obs_dict=self._last_obs_dict)
        obs_v, info = super().reset(seed=seed, options=options)
        self._init_cube_phys = _capture_init_cube_phys(self.core)
        return obs_v, info

    def step(self, action):
        obs_v, r_univ, term, trunc, info = super().step(action)
        am = compute_audited_step_metrics_s52(self.core, info['dist_next'], self._init_cube_phys)
        info.update(am)
        info['universal_reward'] = float(r_univ)
        return obs_v, float(r_univ), term, trunc, info


def load_manifest_s52(split):
    """Load `val` (dev) or `confirm_s52` (brand-new collision-free frozen confirmation)."""
    if split == 'val':
        p = DATA_S49 / 'manifest_val.pt'
    elif split == 'confirm_s52':
        p = DATA_S52 / 'manifest_confirm_s52.pt'
    else:
        raise ValueError(f'Unknown Stage 52 split={split}')
    assert p.exists(), f'Missing manifest {p}'
    return torch.load(p, map_location='cpu', weights_only=False)


def build_confirm_s52_manifest(n_confirm=48, force=False):
    DATA_S52.mkdir(parents=True, exist_ok=True)
    out_p = DATA_S52 / 'manifest_confirm_s52.pt'
    if out_p.exists() and not force:
        print(f'[SKIP] {out_p} already exists.', flush=True)
        return out_p
    manifest = {}
    rng_state = np.random.get_state()
    try:
        for dom in NEW4_DOMAINS:
            core = make_stage52_env(dom)
            entries = []
            try:
                for i in range(n_confirm):
                    s = CONFIRM_S52_CTRL_SEED_BASE + i
                    np.random.seed(seed_hash31(s))
                    core.reset(split='transfer', seed=s)
                    entries.append(extract_manifest_entry(core, s))
            finally:
                core.close()
            manifest[dom] = entries
            fp = manifest_full_fingerprint(entries)
            d0 = float(np.mean([e['init_dist'] for e in entries]))
            print(f'  [CONFIRM-S52-CTRL] {dom:13s}: n={len(entries)} | full_sha256={fp} | mean_d0={d0:.6f}', flush=True)
    finally:
        np.random.set_state(rng_state)
    torch.save(manifest, out_p)
    print(f'[SAVED] {out_p}', flush=True)
    return out_p


def _worker_collect_s52(args):
    domain, split, seeds, steps_per_ep = args
    env = make_stage52_env(domain)
    bounds = NEW4_ACT_BOUNDS[domain]
    active_dims = np.where(bounds > 1e-4)[0]
    recs = []
    try:
        for s in seeds:
            rng = np.random.default_rng(s + 1337)
            np.random.seed(seed_hash31(s))
            obs = env.reset(split=split, seed=s)
            for _step in range(steps_per_ep):
                acts = np.zeros((4, 6, 7), dtype=np.float32)
                for k in range(1, 4):
                    acts[k, 0, 0] = 1.0
                    u = rng.uniform(-1.0, 1.0, size=len(active_dims)).astype(np.float32)
                    if k == 1 and rng.random() < 0.55:
                        # Aim roughly toward target for rich contact diversity
                        d_xy = obs['x'][obs['target_idx'], :2] - obs['x'][0, :2]
                        dn = float(np.linalg.norm(d_xy))
                        if dn > 1e-3 and len(active_dims) >= 2:
                            u[:2] = (d_xy / dn) * float(rng.uniform(0.5, 1.0))
                    for ii, dim_i in enumerate(active_dims):
                        acts[k, 0, 1 + dim_i] = u[ii] * bounds[dim_i]
                poses = env.rollout_paired_branches(acts)
                recs.append(dict(
                    x=obs['x'].astype(np.float32),
                    fact=obs['fact'].astype(np.float32),
                    fa=obs['fa'].astype(np.float32),
                    role=obs['role'].astype(np.float32),
                    geom=obs['geom'].astype(np.float32),
                    parts=obs['parts'].astype(np.float32),
                    part_mask=obs['part_mask'].astype(np.float32),
                    goal=obs['goal'].astype(np.float32),
                    coll_mask=obs['coll_mask'].astype(np.float32),
                    target_idx=int(obs['target_idx']),
                    a=acts,
                    reset=np.zeros((4, 6, 9), dtype=np.float32),
                    pose=poses.astype(np.float32),
                ))
                # Advance 1 real macro step along a random active branch
                obs, _, _, _ = env.step(acts[int(rng.integers(1, 4))])
    finally:
        env.close()
    return recs


def build_confirm_s52_r2_sets(n_scenes=512, workers=16, force=False):
    DATA_S52.mkdir(parents=True, exist_ok=True)
    steps_per_ep = 2
    n_eps = max(1, int(n_scenes) // steps_per_ep)
    for idx, dom in enumerate(NEW4_DOMAINS):
        out_p = DATA_S52 / f'{dom}_confirm_r2_s52.pt'
        if out_p.exists() and not force:
            print(f'[SKIP] {out_p.name} already exists.', flush=True)
            continue
        sb = CONFIRM_S52_R2_SEED_BASE + idx * 50000
        all_seeds = [sb + i for i in range(n_eps)]
        chunks = [all_seeds[i::workers] for i in range(workers) if all_seeds[i::workers]]
        all_recs = []
        with ProcessPoolExecutor(max_workers=len(chunks)) as ex:
            for part in ex.map(_worker_collect_s52, [(dom, 'transfer', c, steps_per_ep) for c in chunks]):
                all_recs.extend(part)
        m = len(all_recs)
        pack = {
            k: torch.from_numpy(np.stack([r[k] for r in all_recs], axis=0))
            for k in ('x', 'fact', 'fa', 'role', 'geom', 'parts', 'part_mask', 'goal', 'a', 'reset', 'pose', 'coll_mask')
        }
        pack['target_idx'] = torch.tensor([r['target_idx'] for r in all_recs], dtype=torch.long)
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
        print(f'  [CONFIRM-S52-R2] {out_p.name}: n={m} scenes x {pack["a"].shape[1]} branches (seed_base={sb})', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--build_confirm_s52', action='store_true')
    p.add_argument('--n_confirm_ctrl', type=int, default=48)
    p.add_argument('--n_confirm_r2', type=int, default=512)
    p.add_argument('--force', action='store_true')
    args = p.parse_args()
    if args.build_confirm_s52:
        build_confirm_s52_manifest(n_confirm=args.n_confirm_ctrl, force=args.force)
        build_confirm_s52_r2_sets(n_scenes=args.n_confirm_r2, force=args.force)
    else:
        mv = load_manifest_s52('val')
        for dom in NEW4_DOMAINS:
            print(f'  [VAL] {dom:13s}: n={len(mv[dom])} | full_sha256={manifest_full_fingerprint(mv[dom])}')
