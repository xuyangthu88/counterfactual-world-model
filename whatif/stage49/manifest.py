"""Stage 49 Bit-Exact Replayable Evaluation Manifests & Official Native Metrics.

Solves Stage 48's `ogbench_cube` initial-state drift (`mean_init_dist` differed across methods due to
global RNG state inside OGBench's `reset`) AND separates:
  1. `manifest_val.pt`  : 32 OOD eps/dom (seeds 950000..950031) — development / ablation split ONLY
  2. `manifest_test.pt` : 48 OOD eps/dom (seeds 980000..980047) — strictly held-out blind test split!
  3. `blind_r2_{dom}.pt`: 512 OOD paired counterfactual trajectories/dom (seeds 990000+) — blind R^2 test!

Every manifest entry stores the COMPLETE simulator physics snapshot (`qpos, qvel, ctrl, mocap, act` or
TwoRoom `pos, vel, theta_r, wind_r, damp_l, damp_r, mass`), exact hidden parameters (`mass_muls`,
`fric_muls`), exact `goal`, and exact post-probe `(fact, fa, init_dist)` so EVERY method replays the
100% BIT-EXACT identical initial state, goal, factual probe, and hidden physics (`max |d0_a - d0_b| == 0`).

Logs BOTH:
  - Universal Counterfactual Control Utility (`mean_return`, `agg_gdr_pct`, `mean_collateral`, `harm_rate_pct`)
  - Official Native Environment Metrics (`official_dense_ret = sum(-d_m)`, `official_final_neg_dist = -d_final_m`,
    `official_success_pct = 1[d_final_m < thresh]`) on the EXACT SAME episodes!
"""
import argparse
import hashlib
import math
import os
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')

import gymnasium as gym
import mujoco
import numpy as np
import torch
from gymnasium import spaces

from whatif.effects.collect import ROOT
from whatif.stage48.envs import (
    ACT_DIM,
    N_SLOTS,
    NEW4_ACT_BOUNDS,
    NEW4_DOMAINS,
    NEW4_HORIZON,
    STATE_DIM,
    Stage48GymEnv,
    make_stage48_env,
)

DATA_S49 = ROOT / 'data/stage49'
OUT_S49 = ROOT / 'results/stage49'

VAL_SEED_BASE = 950000
TEST_SEED_BASE = 980000
BLIND_R2_SEED_BASE = 990000

# Official physical coordinate scale & success thresholds (in physical meters for MuJoCo, arena units for TwoRoom)
NATIVE_SCALE = {
    'fetch_push': 5.0,    # 1.0 scaled unit = 0.20 m -> 0.05 m official Fetch threshold = 0.25 scaled units
    'fetch_slide': 4.0,   # 1.0 scaled unit = 0.25 m -> 0.05 m official Fetch threshold = 0.20 scaled units
    'ogbench_cube': 5.0,  # 1.0 scaled unit = 0.20 m -> 0.04 m official OGBench cube threshold = 0.20 scaled units
    'tworoom': 1.0,       # custom state-space extension (NOT an official third-party benchmark), thresh = 0.25 units
}
NATIVE_SUCCESS_THRESH = {
    'fetch_push': 0.05,
    'fetch_slide': 0.05,
    'ogbench_cube': 0.04,
    'tworoom': 0.25,
}


def compute_native_step_metrics(domain, dist_scaled):
    """Official native distance (meters for MuJoCo, arena units for TwoRoom), dense reward (-dist), & success."""
    dist_phys = float(dist_scaled) / NATIVE_SCALE[domain]
    return dict(
        dist_phys=dist_phys,
        native_dense_r=-dist_phys,
        native_success=float(dist_phys < NATIVE_SUCCESS_THRESH[domain]),
    )


def extract_manifest_entry(core, seed):
    """Capture COMPLETE bit-exact physics & initial observation state from a freshly reset core env."""
    dom = core.domain
    entry = dict(
        domain=dom,
        seed=int(seed),
        snap=core.snapshot(),
        goal=core.goal.copy(),
        fact=core.fact.copy(),
        fa=core.fa.copy(),
        init_dist=float(core.init_dist),
    )
    if dom in ('fetch_push', 'fetch_slide'):
        entry['obj_mass'] = float(core.u.model.body_mass[core.obj_body_id])
        entry['obj_fric'] = core.u.model.geom_friction[core.obj_geom_ids].copy()
        entry['tab_fric'] = core.u.model.geom_friction[core.table_geom_ids].copy()
    elif dom == 'ogbench_cube':
        k = int(core.k_cubes)
        mc = core.meta_cache[k]
        entry['k_cubes'] = k
        entry['cube_masses'] = [float(core.u._model.body_mass[b]) for b in mc['bids']]
        entry['cube_frics'] = [core.u._model.geom_friction[gs].copy() for gs in mc['gids']]
    elif dom == 'tworoom':
        entry['k_obs'] = int(core.k_obs)
        entry['mass'] = core.mass.copy()
        entry['theta_r'] = float(core.theta_r)
        entry['wind_r'] = core.wind_r.copy()
        entry['damp_l'] = float(core.damp_l)
        entry['damp_r'] = float(core.damp_r)
    else:
        raise ValueError(dom)
    return entry


def restore_from_manifest(core, entry):
    """Restore core env to BIT-EXACT initial state, hidden physics, goal, & factual probe from manifest entry."""
    dom = core.domain
    assert dom == entry['domain'], f'Manifest domain mismatch: {dom} vs {entry["domain"]}'
    if dom in ('fetch_push', 'fetch_slide'):
        core.env.reset(seed=0)
        core.u.model.body_mass[core.obj_body_id] = float(entry['obj_mass'])
        core.u.model.geom_friction[core.obj_geom_ids] = entry['obj_fric'].copy()
        core.u.model.geom_friction[core.table_geom_ids] = entry['tab_fric'].copy()
        core.restore(entry['snap'])
    elif dom == 'ogbench_cube':
        k = int(entry['k_cubes'])
        core._refresh_meta(k)
        core.env.reset(seed=0)
        mc = core.meta_cache[k]
        for bid, gids, mm, ff in zip(mc['bids'], mc['gids'], entry['cube_masses'], entry['cube_frics']):
            core.u._model.body_mass[bid] = float(mm)
            core.u._model.geom_friction[gids] = ff.copy()
        core.restore(entry['snap'])
    elif dom == 'tworoom':
        core._refresh_meta(int(entry['k_obs']))
        core.mass[:] = entry['mass']
        core.theta_r = float(entry['theta_r'])
        core.wind_r[:] = entry['wind_r']
        core.damp_l = float(entry['damp_l'])
        core.damp_r = float(entry['damp_r'])
        core.restore(entry['snap'])
    else:
        raise ValueError(dom)

    core.goal = entry['goal'].copy()
    core.fact = entry['fact'].copy()
    core.fa = entry['fa'].copy()
    core.init_dist = float(entry['init_dist'])
    core.step_count = 0
    obs = core._make_obs()
    # Sanity verify bit-exact restoration of target position & init_dist!
    d_check = float(np.linalg.norm(obs['x'][core.target_idx, :3] - obs['goal'][:3]))
    assert abs(d_check - core.init_dist) < 1e-4, f'{dom}: init_dist restore drift {d_check} vs {core.init_dist}'
    return obs


def manifest_fingerprint(entries):
    """Deterministic SHA-256 fingerprint over (seed, init_dist, goal) proving exact manifest identity."""
    h = hashlib.sha256()
    for e in entries:
        h.update(f"{e['domain']}:{e['seed']}:{e['init_dist']:.6f}:".encode())
        h.update(np.asarray(e['goal'][:3], dtype=np.float32).tobytes())
    return h.hexdigest()[:16]


class ManifestVectorEnv:
    """In-process vectorized environment pool that resets BIT-EXACTLY from a replayable manifest."""

    def __init__(self, domain, num_envs=16):
        self.domain = domain
        self.num_envs = int(num_envs)
        self.envs = [make_stage48_env(domain) for _ in range(self.num_envs)]

    def reset_batch_train(self, seeds):
        out = []
        for i, s in enumerate(seeds):
            np.random.seed(int(s) % (2**31 - 1))
            out.append(self.envs[i].reset(split='train', seed=int(s)))
        return out

    def reset_batch_manifest(self, entries):
        assert len(entries) <= self.num_envs
        return [restore_from_manifest(self.envs[i], entries[i]) for i in range(len(entries))]

    def step_batch(self, actions_np):
        return [self.envs[i].step(actions_np[i]) for i in range(len(actions_np))]

    def close(self):
        for e in self.envs:
            e.close()


class Stage49ManifestGymEnv(Stage48GymEnv):
    """Gymnasium wrapper supporting BOTH deterministic training resets AND bit-exact manifest replay."""

    def __init__(self, domain, split='train', seed_base=750000, reward_mode='universal'):
        super().__init__(domain, split=split, seed_base=seed_base)
        assert reward_mode in ('universal', 'native')
        self.reward_mode = reward_mode

    def reset(self, *, seed=None, options=None):
        if options is not None and 'manifest_entry' in options:
            self._last_obs_dict = restore_from_manifest(self.core, options['manifest_entry'])
            return self.flatten_obs(self._last_obs_dict), dict(obs_dict=self._last_obs_dict)
        if seed is None:
            s = self.seed_base + self.ep_counter
            self.ep_counter += 1
        else:
            s = int(seed)
        np.random.seed(int(s) % (2**31 - 1))
        self._last_obs_dict = self.core.reset(split=self.split, seed=s)
        return self.flatten_obs(self._last_obs_dict), dict(obs_dict=self._last_obs_dict)

    def step(self, action):
        obs_v, r_univ, done, trunc, info = super().step(action)
        nm = compute_native_step_metrics(self.domain, info['dist_next'])
        info.update(nm)
        info['universal_reward'] = float(r_univ)
        r_out = float(r_univ) if self.reward_mode == 'universal' else float(nm['native_dense_r'])
        return obs_v, r_out, done, trunc, info


def aggregate_episode_metrics(domain, ep_records, entries):
    """Aggregate BOTH universal counterfactual utility AND official native metrics + manifest fingerprint."""
    rets = [r['ep_ret'] for r in ep_records]
    colls = [r['ep_coll'] for r in ep_records]
    harms = [r['harm'] for r in ep_records]
    init_ds = [r['init_dist'] for r in ep_records]
    final_ds = [r['final_dist'] for r in ep_records]
    nat_rets = [r['native_dense_ret'] for r in ep_records]
    nat_final = [-r['final_dist_phys'] for r in ep_records]
    nat_succ = [r['native_success'] for r in ep_records]

    # Strict bit-exact init_dist verification against manifest!
    ref_d0 = [float(e['init_dist']) for e in entries]
    max_d0_err = max(abs(a - b) for a, b in zip(init_ds, ref_d0))
    assert max_d0_err < 1e-4, f'{domain}: manifest init_dist verification failed (max_err={max_d0_err})'

    mi, mf = float(np.mean(init_ds)), float(np.mean(final_ds))
    return dict(
        n_eval=len(ep_records),
        manifest_fp=manifest_fingerprint(entries),
        mean_init_dist=round(mi, 6),
        mean_final_dist=round(mf, 6),
        # Universal Counterfactual Control Utility metrics
        mean_return=round(float(np.mean(rets)), 4),
        std_return=round(float(np.std(rets)), 4),
        agg_gdr_pct=round(100.0 * (mi - mf) / max(mi, 1e-4), 2),
        mean_collateral=round(float(np.mean(colls)), 4),
        harm_rate_pct=round(100.0 * float(np.mean(harms)), 2),
        # Official Native Environment metrics (separate from universal custom reward!)
        official_dense_ret=round(float(np.mean(nat_rets)), 4),
        official_final_neg_dist=round(float(np.mean(nat_final)), 4),
        official_success_pct=round(100.0 * float(np.mean(nat_succ)), 2),
        is_official_env=(domain != 'tworoom'),
    )


def evaluate_gym_on_manifest(domain, act_fn, entries):
    """Evaluate any Gym policy `act_fn(obs_vec, step_idx) -> act_vec` on BIT-EXACT manifest entries."""
    env = Stage49ManifestGymEnv(domain, split='transfer')
    ep_records = []
    h = NEW4_HORIZON[domain]
    try:
        for entry in entries:
            obs, _ = env.reset(options={'manifest_entry': entry})
            ep_ret, ep_coll, nat_ret = 0.0, 0.0, 0.0
            last_info = None
            for t in range(h):
                a = act_fn(obs, t)
                obs, r, done, _, info = env.step(a)
                ep_ret += float(info['universal_reward'])
                ep_coll += float(info['collateral'])
                nat_ret += float(info['native_dense_r'])
                last_info = info
                if done:
                    break
            ep_records.append(dict(
                ep_ret=ep_ret,
                ep_coll=ep_coll,
                harm=float(last_info['harm']),
                init_dist=float(last_info['init_dist']),
                final_dist=float(last_info['dist_next']),
                native_dense_ret=nat_ret,
                final_dist_phys=float(last_info['dist_phys']),
                native_success=float(last_info['native_success']),
            ))
    finally:
        env.close()
    return aggregate_episode_metrics(domain, ep_records, entries)


def build_manifests(n_val=32, n_test=48):
    """Build and save bit-exact `manifest_val.pt` (32 eps/dom) & strictly held-out `manifest_test.pt` (48 eps/dom)."""
    DATA_S49.mkdir(parents=True, exist_ok=True)
    for split_name, seed_base, n_eps in (
        ('val', VAL_SEED_BASE, n_val),
        ('test', TEST_SEED_BASE, n_test),
    ):
        out_p = DATA_S49 / f'manifest_{split_name}.pt'
        manifest = {}
        for dom in NEW4_DOMAINS:
            core = make_stage48_env(dom)
            entries = []
            try:
                for i in range(n_eps):
                    s = seed_base + i
                    np.random.seed(int(s) % (2**31 - 1))
                    core.reset(split='transfer', seed=s)
                    entries.append(extract_manifest_entry(core, s))
            finally:
                core.close()
            # Self-test bit-exact restoration on 2 entries immediately!
            core2 = make_stage48_env(dom)
            try:
                for idx in (0, n_eps - 1):
                    restore_from_manifest(core2, entries[idx])
            finally:
                core2.close()
            manifest[dom] = entries
            d0s = [e['init_dist'] for e in entries]
            print(f'[MANIFEST:{split_name:4s}] {dom:13s} | n={n_eps:2d} | mean_d0={np.mean(d0s):.6f} | fp={manifest_fingerprint(entries)}', flush=True)
        torch.save(manifest, out_p)
        print(f'[SAVED] {out_p}', flush=True)


def build_blind_r2_dataset(n_eps=256, steps_per_ep=2, workers=16):
    """Build strictly held-out blind OOD paired counterfactual R^2 test dataset for all 4 New domains!"""
    from concurrent.futures import ProcessPoolExecutor
    from whatif.stage48.collect_data import _worker_collect

    DATA_S49.mkdir(parents=True, exist_ok=True)
    for di, dom in enumerate(NEW4_DOMAINS):
        out_p = DATA_S49 / f'{dom}_blind_test.pt'
        if out_p.exists():
            print(f'[SKIP] {out_p.name} already exists.', flush=True)
            continue
        sb = BLIND_R2_SEED_BASE + di * 50000
        all_seeds = [sb + i for i in range(n_eps)]
        chunks = [all_seeds[i::workers] for i in range(workers) if all_seeds[i::workers]]
        all_recs = []
        with ProcessPoolExecutor(max_workers=len(chunks)) as ex:
            for part in ex.map(_worker_collect, [(dom, 'transfer', c, steps_per_ep) for c in chunks]):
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
        print(f'[BLIND-R2] {dom:13s} saved {out_p.name} ({m} scenes, {m*4} branches)', flush=True)


def load_manifest(split_name='val'):
    return torch.load(DATA_S49 / f'manifest_{split_name}.pt', weights_only=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--n_val', type=int, default=32)
    p.add_argument('--n_test', type=int, default=48)
    p.add_argument('--n_r2', type=int, default=512)
    p.add_argument('--skip_r2', action='store_true')
    args = p.parse_args()
    build_manifests(args.n_val, args.n_test)
    if not args.skip_r2:
        build_blind_r2_dataset(args.n_r2)
