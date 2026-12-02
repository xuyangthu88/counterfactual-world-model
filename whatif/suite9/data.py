"""Stage 39: Unified 9-benchmark loader (3 CoPhy + 4 CausalWorld + 2 PyMunk) with native M=2 multi-convex parts."""
import numpy as np
import torch

from whatif.benchmarks.data import schedule
from whatif.effects.collect import PUSH_WINDOWS, ROOT
from whatif.effects.data import WINDOWS
from whatif.multiconvex.data import MAX_PARTS
from whatif.suite6.data import ALL_DOMAINS_7, UNIT_7, load_7, native_path_7, transfer_split_7

SUITE9_NEW = ('picking', 'multipush2d')
ALL_DOMAINS_9 = (*ALL_DOMAINS_7, *SUITE9_NEW)
UNIT_9 = dict(UNIT_7, picking=65.0, multipush2d=100.0)

DATA_S9 = ROOT / 'data/suite9'
NATIVE_S9 = DATA_S9 / 'native'


def native_path_9(domain, split):
    if domain in SUITE9_NEW:
        return NATIVE_S9 / f'{domain}-{split}.npz'
    return native_path_7(domain, split)


def transfer_split_9(domain):
    if domain in SUITE9_NEW:
        return 'transfer'
    return transfer_split_7(domain)


def _load_suite9_raw(domain, split, device='cpu', *, labels=True):
    with np.load(DATA_S9 / f'{domain}-{split}.npz') as file:
        raw = {key: torch.as_tensor(file[key], device=device) for key in file.files}
    raw = {k: v.float() if k != 'seed' else v for k, v in raw.items()}
    x, action = raw['x'], raw['a']
    reset = x.new_zeros(*action.shape[:-1], 9)
    widths = np.diff([0, *PUSH_WINDOWS]).tolist()
    reward = raw.get('rewards', x.new_zeros(*action.shape[:2], WINDOWS))
    d = dict(
        x=x, a=action, reset=reset, role=raw['role'], goal=raw['goal'], fa=raw['fa'],
        fact=raw['fact'], fe=raw['fe'], pose=raw['traj'], edge=raw['contact'], reward=reward,
        widths=x.new_tensor(widths)[None].expand(len(x), -1),
        same=x.new_zeros((len(x),)), seed=raw['seed'],
    )
    d = schedule(d, 'stacking2')
    if labels:
        with np.load(NATIVE_S9 / f'{domain}-{split}.npz') as file:
            for key in file.files:
                if key == 'seed':
                    if not np.array_equal(file[key], d[key].cpu().numpy()):
                        raise ValueError(f'Different layout order for {domain} {split}')
                else:
                    d[key] = torch.as_tensor(file[key], device=device)
        d['native_off'] = d['native_off'].float()
        if 'pair' in d and 'removed_pair' not in d:
            d['removed_pair'] = d.pop('pair').long()
        if d['native_off'].ndim == 6 and d['native_off'].size(2) == 1:
            d['native_off'] = d['native_off'].squeeze(2)

    d['geom'] = raw['geom_obj']
    d['parts'] = raw['parts_obj'][..., :MAX_PARTS, :]
    d['part_mask'] = raw['part_mask_obj'][..., :MAX_PARTS]
    return d


def load_9(domain, split, device='cpu', *, labels=True):
    if domain in SUITE9_NEW:
        return _load_suite9_raw(domain, split, device, labels=labels)
    return load_7(domain, split, device, labels=labels)
