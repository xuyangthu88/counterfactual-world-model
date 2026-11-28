"""Stage 36: Unified 7-benchmark loader supporting original 9D and universal M=2 Multi-Convex geometry.

Domains (7 benchmarks across 3 physics simulators):
  - PyBullet / CoPhy:     cophy (BlocktowerCF), ballscf (BallsCF), collisioncf (CollisionCF)
  - PyBullet / TriFinger: causalworld (Pushing), stacking2 (Stacking2), pickandplace (PickAndPlace)
  - Pymunk / 2D Planar:   pusht (Push-T)
"""
import numpy as np
import torch
from torch.nn.functional import pad

from whatif.benchmarks.data import NEW_DOMAINS as BENCH_NEW, UNIT as UNIT_5, schedule
from whatif.effects.collect import PUSH_WINDOWS, ROOT
from whatif.effects.data import WINDOWS
from whatif.multiconvex.data import MAX_PARTS, load as mc_load_5

SUITE6_NEW = ('collisioncf', 'pickandplace')
ALL_DOMAINS_7 = ('cophy', 'ballscf', 'collisioncf', 'causalworld', 'stacking2', 'pickandplace', 'pusht')
NEW_ALL = (*BENCH_NEW, *SUITE6_NEW)
UNIT_7 = dict(UNIT_5, collisioncf=1.0, pickandplace=65.0)

DATA_S6 = ROOT / 'data/suite6'
NATIVE_S6 = DATA_S6 / 'native'


def native_path_7(domain, split):
    if domain in SUITE6_NEW:
        return NATIVE_S6 / f'{domain}-{split}.npz'
    from whatif.benchmarks.data import native_path
    return native_path(domain, split)


def transfer_split_7(domain):
    return 'transfer' if domain in NEW_ALL else 'cumulativetransfer'


def _load_suite6_raw(domain, split, device='cpu', *, labels=True):
    with np.load(DATA_S6 / f'{domain}-{split}.npz') as file:
        raw = {key: torch.as_tensor(file[key], device=device) for key in file.files}
    raw = {k: v.float() if k != 'seed' else v for k, v in raw.items()}
    x, action = raw['x'], raw['a']
    observed_alternative = 'off' in raw
    reset = pad(action[..., 1:4], (0, 6)) if observed_alternative else x.new_zeros(*action.shape[:-1], 9)
    widths = [6] * WINDOWS if observed_alternative else np.diff([0, *PUSH_WINDOWS]).tolist()
    reward = raw.get('rewards', x.new_zeros(*action.shape[:2], WINDOWS))
    d = dict(
        x=x, a=action, reset=reset, role=raw['role'], goal=raw['goal'], fa=raw['fa'],
        fact=raw['fact'], fe=raw['fe'], pose=raw['traj'], edge=raw['contact'], reward=reward,
        widths=x.new_tensor(widths)[None].expand(len(x), -1),
        same=x.new_full((len(x),), float(observed_alternative)), seed=raw['seed'],
        **({'off': raw['off']} if observed_alternative else {}),
    )
    proxy = 'ballscf' if domain == 'collisioncf' else 'stacking2'
    d = schedule(d, proxy)
    if labels:
        with np.load(NATIVE_S6 / f'{domain}-{split}.npz') as file:
            for key in file.files:
                if key == 'seed':
                    if not np.array_equal(file[key], d[key].cpu().numpy()):
                        raise ValueError(f'Different layout order for {domain} {split}')
                else:
                    d[key] = torch.as_tensor(file[key], device=device)
        d['native_off'] = d['native_off'].float()

    geom = raw['geom_obj']  # (B, N, 6)
    present = (d['role'].sum(dim=-1) > 0.5).to(x.dtype)
    parts = torch.zeros((*geom.shape[:-1], MAX_PARTS, 6), device=device, dtype=x.dtype)
    part_mask = torch.zeros((*geom.shape[:-1], MAX_PARTS), device=device, dtype=x.dtype)
    parts[..., 0, :] = geom
    part_mask[..., 0] = present
    d['geom'] = geom
    d['parts'] = parts
    d['part_mask'] = part_mask
    return d


def load_7(domain, split, device='cpu', *, labels=True):
    if domain in SUITE6_NEW:
        return _load_suite6_raw(domain, split, device, labels=labels)
    return mc_load_5(domain, split, device, labels=labels)
