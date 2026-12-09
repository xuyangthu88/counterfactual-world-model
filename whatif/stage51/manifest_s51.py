"""Stage 51 Frozen Confirmation Manifest & Direct Env-API Metrics Wrapper.

Preserves Stage 50 (`data/stage50/`) strictly untouched as historical Stage 50 confirmation.
Generates a BRAND-NEW Stage 51 confirmation split (`data/stage51/`) ONLY AFTER all Stage 51
model weights and planner configs are locked strictly on `train` / `val`.
"""
import argparse
import numpy as np
import torch

from whatif.effects.collect import ROOT
from whatif.stage48.envs import NEW4_DOMAINS, make_stage48_env
from whatif.stage49.manifest import DATA_S49, extract_manifest_entry
from whatif.stage50.manifest_s50 import (
    DATA_S50,
    METRIC_SOURCES,
    NATIVE_SUCCESS_THRESH,
    ManifestVectorEnvS50,
    Stage50ManifestGymEnv,
    aggregate_audited_metrics,
    evaluate_gym_on_manifest_s50,
    manifest_full_fingerprint,
)

DATA_S51 = ROOT / 'data' / 'stage51'
OUT_S51 = ROOT / 'results' / 'stage51'
ManifestVectorEnvS51 = ManifestVectorEnvS50

# Brand-new seed ranges completely disjoint from Stage 48, Stage 49, and Stage 50 (2000000 / 2100000)
CONFIRM_S51_R2_SEED_BASE = 3000000
CONFIRM_S51_CTRL_SEED_BASE = 3100000


def load_manifest_s51(split):
    """Load `val` (dev), `confirm_s50` (historical Stage 50 ref), or `confirm_s51` (brand-new Stage 51 frozen)."""
    if split == 'val':
        p = DATA_S49 / 'manifest_val.pt'
    elif split == 'confirm_s50':
        p = DATA_S50 / 'manifest_confirm.pt'
    elif split == 'confirm_s51':
        p = DATA_S51 / 'manifest_confirm_s51.pt'
    else:
        raise ValueError(f'Unknown Stage 51 split={split}')
    assert p.exists(), f'Missing manifest {p}'
    return torch.load(p, map_location='cpu', weights_only=False)


def build_confirm_s51_manifest(n_confirm=48, force=False):
    DATA_S51.mkdir(parents=True, exist_ok=True)
    out_p = DATA_S51 / 'manifest_confirm_s51.pt'
    if out_p.exists() and not force:
        print(f'[SKIP] {out_p} already exists.', flush=True)
        return out_p
    manifest = {}
    for dom in NEW4_DOMAINS:
        core = make_stage48_env(dom)
        entries = []
        try:
            for i in range(n_confirm):
                s = CONFIRM_S51_CTRL_SEED_BASE + i
                np.random.seed(int(s) % (2**31 - 1))
                core.reset(split='transfer', seed=s)
                entries.append(extract_manifest_entry(core, s))
        finally:
            core.close()
        manifest[dom] = entries
        fp = manifest_full_fingerprint(entries)
        d0 = float(np.mean([e['init_dist'] for e in entries]))
        print(f'  [CONFIRM-S51-CTRL] {dom:13s}: n={len(entries)} | full_sha256={fp} | mean_d0={d0:.6f}', flush=True)
    torch.save(manifest, out_p)
    print(f'[SAVED] {out_p}', flush=True)
    return out_p


def build_confirm_s51_r2_sets(n_scenes=512, workers=16, force=False):
    from concurrent.futures import ProcessPoolExecutor
    from whatif.stage48.collect_data import _worker_collect

    DATA_S51.mkdir(parents=True, exist_ok=True)
    steps_per_ep = 2
    n_eps = max(1, int(n_scenes) // steps_per_ep)
    for idx, dom in enumerate(NEW4_DOMAINS):
        out_p = DATA_S51 / f'{dom}_confirm_r2_s51.pt'
        if out_p.exists() and not force:
            print(f'[SKIP] {out_p.name} already exists.', flush=True)
            continue
        sb = CONFIRM_S51_R2_SEED_BASE + idx * 50000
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
        print(f'  [CONFIRM-S51-R2] {out_p.name}: n={m} scenes x {pack["a"].shape[1]} branches (seed_base={sb})', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--build_confirm_s51', action='store_true')
    p.add_argument('--n_confirm_ctrl', type=int, default=48)
    p.add_argument('--n_confirm_r2', type=int, default=512)
    p.add_argument('--force', action='store_true')
    args = p.parse_args()
    if args.build_confirm_s51:
        build_confirm_s51_manifest(n_confirm=args.n_confirm_ctrl, force=args.force)
        build_confirm_s51_r2_sets(n_scenes=args.n_confirm_r2, force=args.force)
    else:
        mv = load_manifest_s51('val')
        for dom in NEW4_DOMAINS:
            print(f'  [VAL] {dom:13s}: n={len(mv[dom])} | full_sha256={manifest_full_fingerprint(mv[dom])}')
