"""Stage 50 Audited Full-State Replayable Manifests, Direct Env-API Metrics & Brand-New Confirmation Split.

Key Stage 50 audit upgrades over Stage 49:
  1. FULL-STATE SHA-256 FINGERPRINT (`manifest_full_fingerprint`):
     Hashes EVERY byte of the simulator physics snapshot (`qpos, qvel, ctrl, mocap_pos, mocap_quat,
     act` or TwoRoom `pos, vel`), ALL hidden physics parameters (`obj_mass, obj_fric, tab_fric,
     cube_masses, cube_frics, mass, theta_r, wind_r, damp_l, damp_r`), `goal`, `fact`, `fa`, `seed`,
     and `init_dist` — NOT just 3 floats!
  2. DIRECT ENVIRONMENT API METRICS & HONEST NAMING (`compute_audited_step_metrics`):
     - `fetch_push` / `fetch_slide`: directly invokes `env.unwrapped._is_success(achieved, desired)`
       and `env.unwrapped.compute_reward(achieved, desired, {})` (explicitly tagged as macro-6 OOD
       protocol, NOT official 50-step Fetch leaderboard score).
     - `ogbench_cube`: syncs physical target mocap sites and directly invokes
       `env.unwrapped._compute_successes()`, logging BOTH `goal_thresh_success_pct` (single target
       cube_0 <= 0.04m) AND `ogbench_all_cubes_keep_pct` (all cubes within 0.04m of target/initial
       positions) so single-target threshold is NEVER conflated with full multi-cube OGBench tasks.
     - `tworoom`: explicitly tagged as custom state-space extension (`is_official_env=False`) with
       exact code threshold `0.25` arena units (fixing Stage 49 report's 0.08 typo).
  3. BRAND-NEW FROZEN CONFIRMATION SPLIT (`data/stage50/`):
     - `manifest_confirm.pt` : 48 unseen OOD episodes/dom (seeds 2100000..2100047)
     - `confirm_r2_{dom}.pt` : 512 unseen OOD paired counterfactual scenes/dom (seeds 2000000+)
     Generated ONLY after all Stage 50 model architectures & hyperparameters are locked on `train/val`.
  4. WALL-CLOCK PLANNING LATENCY (`plan_ms_per_step`) recorded identically across ALL controllers.
"""
import argparse
import hashlib
import math
import os
import time
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')

import numpy as np
import torch

from whatif.effects.collect import ROOT
from whatif.stage48.envs import NEW4_DOMAINS, NEW4_HORIZON, Stage48GymEnv, make_stage48_env
from whatif.stage49.manifest import (
    DATA_S49,
    NATIVE_SCALE,
    NATIVE_SUCCESS_THRESH,
    extract_manifest_entry,
    restore_from_manifest,
)

DATA_S50 = ROOT / 'data/stage50'
OUT_S50 = ROOT / 'results/stage50'

CONFIRM_R2_SEED_BASE = 2000000
CONFIRM_CTRL_SEED_BASE = 2100000

METRIC_SOURCES = {
    'fetch_push': 'fetch_api_is_success_0.05m_macro6_ood',
    'fetch_slide': 'fetch_api_is_success_0.05m_macro6_ood',
    'ogbench_cube': 'ogbench_api_compute_successes_cube0_0.04m_macro6_ood',
    'tworoom': 'custom_tworoom_dist_thresh_0.25_units',
}


def _hash_obj(h, obj):
    """Deterministically hash nested dicts/lists/ndarrays/scalars into SHA-256."""
    if obj is None:
        h.update(b'NONE;')
    elif isinstance(obj, np.ndarray):
        arr = np.ascontiguousarray(obj)
        h.update(f'ARR:{arr.dtype.str}:{arr.shape}:'.encode())
        h.update(arr.tobytes())
    elif isinstance(obj, dict):
        h.update(b'{')
        for k in sorted(obj.keys()):
            h.update(str(k).encode() + b':')
            _hash_obj(h, obj[k])
        h.update(b'}')
    elif isinstance(obj, (list, tuple)):
        h.update(b'[')
        for v in obj:
            _hash_obj(h, v)
        h.update(b']')
    elif isinstance(obj, float):
        h.update(np.float64(obj).tobytes())
    elif isinstance(obj, (int, bool)):
        h.update(f'INT:{int(obj)};'.encode())
    else:
        h.update(f'STR:{str(obj)};'.encode())


def manifest_full_fingerprint(entries):
    """Full-state SHA-256 fingerprint hashing EVERY physics byte, hidden param, goal, fact, and fa."""
    h = hashlib.sha256()
    for e in entries:
        _hash_obj(h, e)
    return h.hexdigest()[:24]


def _capture_init_cube_phys(core):
    """For OGBench-Cube, capture initial physical 3D positions of all k cubes right after restore."""
    if core.domain != 'ogbench_cube':
        return None
    mc = core.meta_cache[core.k_cubes]
    return [core.u._data.xpos[bid].copy() for bid in mc['bids']]


def compute_audited_step_metrics(core, dist_scaled, init_cube_phys=None):
    """Compute step metrics directly via underlying env APIs where available, with honest naming.

    Returns:
      - `dist_phys`: physical distance (meters for MuJoCo, arena units for TwoRoom)
      - `native_dense_r`: `-dist_phys`
      - `goal_thresh_success`: 1.0 if target meets threshold (via `env._is_success` for Fetch,
        `env._compute_successes()[0]` for OGBench single-target cube, `dist < 0.25` for TwoRoom)
      - `api_sparse_reward`: raw underlying API reward (`Fetch.compute_reward` or OGBench sum-k, else None)
      - `ogbench_all_cubes_keep`: 1.0 iff ALL cubes satisfy `<= 0.04m` (cube 0 at goal, bystanders intact)
    """
    dom = core.domain
    dist_phys = float(dist_scaled) / NATIVE_SCALE[dom]

    if dom in ('fetch_push', 'fetch_slide'):
        achieved = core.u.data.xpos[core.obj_body_id].copy()
        desired = core.origin.astype(np.float64) + core.goal[:3].astype(np.float64) / float(core.scale)
        api_succ = float(core.u._is_success(achieved, desired))
        api_rew = float(core.u.compute_reward(achieved, desired, {}))
        return dict(
            dist_phys=dist_phys,
            native_dense_r=-dist_phys,
            goal_thresh_success=api_succ,
            api_sparse_reward=api_rew,
            ogbench_all_cubes_keep=api_succ,
        )

    if dom == 'ogbench_cube':
        # Sync target mocap site 0 to physical target goal and bystander sites 1..k-1 to initial positions,
        # then invoke OGBench's official `env.unwrapped._compute_successes()` directly!
        desired_0 = core.origin.astype(np.float64) + core.goal[:3].astype(np.float64) / float(core.scale)
        core.u._data.mocap_pos[core.u._cube_target_mocap_ids[0]] = desired_0
        if init_cube_phys is not None:
            for ci in range(1, core.k_cubes):
                core.u._data.mocap_pos[core.u._cube_target_mocap_ids[ci]] = init_cube_phys[ci]
        succ_list = core.u._compute_successes()
        target_succ = float(bool(succ_list[0]))
        all_keep = float(all(bool(s) for s in succ_list))
        api_rew = float(sum(bool(s) for s in succ_list) - len(succ_list))
        return dict(
            dist_phys=dist_phys,
            native_dense_r=-dist_phys,
            goal_thresh_success=target_succ,
            api_sparse_reward=api_rew,
            ogbench_all_cubes_keep=all_keep,
        )

    # Custom TwoRoom state-space extension (exact code threshold = 0.25 arena units)
    succ = float(dist_phys < NATIVE_SUCCESS_THRESH['tworoom'])
    return dict(
        dist_phys=dist_phys,
        native_dense_r=-dist_phys,
        goal_thresh_success=succ,
        api_sparse_reward=float(-1.0 if succ < 0.5 else 0.0),
        ogbench_all_cubes_keep=succ,
    )


class ManifestVectorEnvS50:
    """In-process vectorized env pool with full-state replay & direct env-API metrics."""

    def __init__(self, domain, num_envs=16):
        self.domain = domain
        self.num_envs = int(num_envs)
        self.envs = [make_stage48_env(domain) for _ in range(self.num_envs)]
        self._init_cube_phys = [None] * self.num_envs

    def reset_batch_train(self, seeds):
        out = []
        for i, s in enumerate(seeds):
            np.random.seed(int(s) % (2**31 - 1))
            out.append(self.envs[i].reset(split='train', seed=int(s)))
            self._init_cube_phys[i] = _capture_init_cube_phys(self.envs[i])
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
            am = compute_audited_step_metrics(self.envs[i], info['dist_next'], self._init_cube_phys[i])
            info.update(am)
            out.append((o, r, done, info))
        return out

    def close(self):
        for e in self.envs:
            e.close()


class Stage50ManifestGymEnv(Stage48GymEnv):
    """Gymnasium wrapper supporting deterministic train resets, full-state manifest replay, & direct API metrics."""

    def __init__(self, domain, split='train', seed_base=750000):
        super().__init__(domain, split=split, seed_base=seed_base)
        self._init_cube_phys = None

    def reset(self, *, seed=None, options=None):
        if options is not None and 'manifest_entry' in options:
            self._last_obs_dict = restore_from_manifest(self.core, options['manifest_entry'])
            self._init_cube_phys = _capture_init_cube_phys(self.core)
            return self.flatten_obs(self._last_obs_dict), dict(obs_dict=self._last_obs_dict)
        if seed is None:
            s = self.seed_base + self.ep_counter
            self.ep_counter += 1
        else:
            s = int(seed)
        np.random.seed(int(s) % (2**31 - 1))
        self._last_obs_dict = self.core.reset(split=self.split, seed=s)
        self._init_cube_phys = _capture_init_cube_phys(self.core)
        return self.flatten_obs(self._last_obs_dict), dict(obs_dict=self._last_obs_dict)

    def step(self, action):
        obs_v, r_univ, done, trunc, info = super().step(action)
        am = compute_audited_step_metrics(self.core, info['dist_next'], self._init_cube_phys)
        info.update(am)
        info['universal_reward'] = float(r_univ)
        return obs_v, float(r_univ), done, trunc, info


def aggregate_audited_metrics(domain, ep_records, entries, plan_ms_list=None):
    """Aggregate universal utility + direct env-API metrics + full-state SHA-256 fingerprint + latency."""
    rets = [r['ep_ret'] for r in ep_records]
    colls = [r['ep_coll'] for r in ep_records]
    harms = [r['harm'] for r in ep_records]
    init_ds = [r['init_dist'] for r in ep_records]
    final_ds = [r['final_dist'] for r in ep_records]
    nat_rets = [r['native_dense_ret'] for r in ep_records]
    nat_final = [-r['final_dist_phys'] for r in ep_records]
    gt_succ = [r['goal_thresh_success'] for r in ep_records]
    all_keep = [r['ogbench_all_cubes_keep'] for r in ep_records]
    api_sp = [r['api_sparse_reward'] for r in ep_records]

    ref_d0 = [float(e['init_dist']) for e in entries]
    max_d0_err = max(abs(a - b) for a, b in zip(init_ds, ref_d0))
    assert max_d0_err < 1e-4, f'{domain}: manifest init_dist verification failed (max_err={max_d0_err})'

    mi, mf = float(np.mean(init_ds)), float(np.mean(final_ds))
    return dict(
        n_eval=len(ep_records),
        manifest_full_sha256=manifest_full_fingerprint(entries),
        mean_init_dist=round(mi, 6),
        mean_final_dist=round(mf, 6),
        # Universal Counterfactual Control Utility
        mean_return=round(float(np.mean(rets)), 4),
        std_return=round(float(np.std(rets)), 4),
        agg_gdr_pct=round(100.0 * (mi - mf) / max(mi, 1e-4), 2),
        mean_collateral=round(float(np.mean(colls)), 4),
        harm_rate_pct=round(100.0 * float(np.mean(harms)), 2),
        # Audited Distance-Threshold & Direct Env-API Metrics (honestly named!)
        native_dense_ret=round(float(np.mean(nat_rets)), 4),
        final_neg_dist_phys=round(float(np.mean(nat_final)), 4),
        goal_thresh_success_pct=round(100.0 * float(np.mean(gt_succ)), 2),
        ogbench_all_cubes_keep_pct=round(100.0 * float(np.mean(all_keep)), 2),
        api_final_sparse_reward=round(float(np.mean(api_sp)), 4),
        metric_source=METRIC_SOURCES[domain],
        thresh_phys=NATIVE_SUCCESS_THRESH[domain],
        is_official_env=(domain != 'tworoom'),
        # Wall-clock decision latency (ms per macro-step per env)
        plan_ms_per_step=round(float(np.mean(plan_ms_list)), 3) if plan_ms_list else 0.0,
    )


def evaluate_gym_on_manifest_s50(domain, act_fn, entries):
    """Evaluate any Gym policy `act_fn(obs_vec, step_idx) -> act_vec` on manifest entries + latency."""
    env = Stage50ManifestGymEnv(domain, split='transfer')
    ep_records, plan_ms = [], []
    h = NEW4_HORIZON[domain]
    try:
        for entry in entries:
            obs_v, _ = env.reset(options=dict(manifest_entry=entry))
            ep_ret, ep_coll, nat_ret = 0.0, 0.0, 0.0
            last_info = None
            for t in range(h):
                ts = time.perf_counter()
                a = act_fn(obs_v, t)
                plan_ms.append((time.perf_counter() - ts) * 1000.0)
                obs_v, r, done, trunc, info = env.step(a)
                ep_ret += float(r)
                ep_coll += float(info['collateral'])
                nat_ret += float(info['native_dense_r'])
                last_info = info
                if done or trunc:
                    break
            ep_records.append(dict(
                ep_ret=ep_ret,
                ep_coll=ep_coll,
                harm=float(last_info['harm']),
                init_dist=float(last_info['init_dist']),
                final_dist=float(last_info['dist_next']),
                native_dense_ret=nat_ret,
                final_dist_phys=float(last_info['dist_phys']),
                goal_thresh_success=float(last_info['goal_thresh_success']),
                ogbench_all_cubes_keep=float(last_info['ogbench_all_cubes_keep']),
                api_sparse_reward=float(last_info['api_sparse_reward']),
            ))
    finally:
        env.close()
    return aggregate_audited_metrics(domain, ep_records, entries, plan_ms_list=plan_ms)


def load_manifest_s50(split):
    """Load `val` (Stage 49 dev split) or `confirm` (brand-new frozen Stage 50 confirmation split)."""
    if split == 'val':
        p = DATA_S49 / 'manifest_val.pt'
    elif split == 'confirm':
        p = DATA_S50 / 'manifest_confirm.pt'
    else:
        raise ValueError(f'Stage 50 only supports val or confirm splits (got {split})')
    assert p.exists(), f'Missing manifest {p}'
    return torch.load(p, map_location='cpu', weights_only=False)


def build_confirm_manifest(n_confirm=48, force=False):
    """Generate the BRAND-NEW Stage 50 frozen confirmation control manifest (seeds 2100000+)."""
    DATA_S50.mkdir(parents=True, exist_ok=True)
    out_p = DATA_S50 / 'manifest_confirm.pt'
    if out_p.exists() and not force:
        print(f'[SKIP] {out_p} already exists.', flush=True)
        return out_p
    manifest = {}
    for dom in NEW4_DOMAINS:
        core = make_stage48_env(dom)
        entries = []
        try:
            for i in range(n_confirm):
                s = CONFIRM_CTRL_SEED_BASE + i
                np.random.seed(int(s) % (2**31 - 1))
                core.reset(split='transfer', seed=s)
                entries.append(extract_manifest_entry(core, s))
        finally:
            core.close()
        manifest[dom] = entries
        fp = manifest_full_fingerprint(entries)
        d0 = float(np.mean([e['init_dist'] for e in entries]))
        print(f'  [CONFIRM-CTRL] {dom:13s}: n={len(entries)} | full_sha256={fp} | mean_d0={d0:.6f}', flush=True)
    torch.save(manifest, out_p)
    print(f'[SAVED] {out_p}', flush=True)
    return out_p


def build_confirm_r2_sets(n_scenes=512, workers=16, force=False):
    """Generate the BRAND-NEW Stage 50 frozen confirmation R^2 sets (512 sc/dom, seeds 2000000+)."""
    from concurrent.futures import ProcessPoolExecutor
    from whatif.stage48.collect_data import _worker_collect

    DATA_S50.mkdir(parents=True, exist_ok=True)
    steps_per_ep = 2
    n_eps = max(1, int(n_scenes) // steps_per_ep)
    for idx, dom in enumerate(NEW4_DOMAINS):
        out_p = DATA_S50 / f'{dom}_confirm_r2.pt'
        if out_p.exists() and not force:
            print(f'[SKIP] {out_p.name} already exists.', flush=True)
            continue
        sb = CONFIRM_R2_SEED_BASE + idx * 50000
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
        print(f'  [CONFIRM-R2] {out_p.name}: n={m} scenes x {pack["a"].shape[1]} branches (seed_base={sb})', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--build_confirm', action='store_true')
    p.add_argument('--n_confirm_ctrl', type=int, default=48)
    p.add_argument('--n_confirm_r2', type=int, default=512)
    p.add_argument('--force', action='store_true')
    args = p.parse_args()
    if args.build_confirm:
        build_confirm_manifest(n_confirm=args.n_confirm_ctrl, force=args.force)
        build_confirm_r2_sets(n_scenes=args.n_confirm_r2, force=args.force)
    else:
        mv = load_manifest_s50('val')
        for dom in NEW4_DOMAINS:
            print(f'  [VAL-AUDIT] {dom:13s}: n={len(mv[dom])} | full_sha256={manifest_full_fingerprint(mv[dom])}')
