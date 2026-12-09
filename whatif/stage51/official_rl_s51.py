"""Stage 51 Audited Official RL Baselines Runner on Brand-New Frozen `confirm_s51` Manifest.

Reuses Stage 50's verbatim upstream RL trainers (`zero`, `sb3_ppo`, `sb3_sac`, `official_tqc`,
`official_tdmpc2`, `official_crossq`, `official_fasttd3`) with full upstream attribution and
evaluates them on the EXACT SAME SHA-256 verified `data/stage51/manifest_confirm_s51.pt`!
"""
import argparse
import json
import os
import time

os.environ.setdefault('MUJOCO_GL', 'egl')

import numpy as np

from whatif.stage48.envs import NEW4_DOMAINS
from whatif.stage50.manifest_s50 import Stage50ManifestGymEnv, evaluate_gym_on_manifest_s50
from whatif.stage50.official_rl_s50 import _train_fasttd3, _train_sb3, _train_tdmpc2
from .manifest_s51 import OUT_S51, load_manifest_s51


def run_official_rl_s51(methods, episodes=(256, 2000), splits=('confirm_s51',), domains=NEW4_DOMAINS,
                        device='cuda', seed=20261209, force=False):
    OUT_S51.mkdir(parents=True, exist_ok=True)
    manifests = {sp: load_manifest_s51(sp) for sp in splits}

    for method in methods:
        ep_list = [0] if method == 'zero' else list(episodes)
        for n_ep in ep_list:
            tag = 'zero' if method == 'zero' else f'{method}_ep{n_ep}'
            out_p = OUT_S51 / f'ctrl_{tag}.json'
            res = json.loads(out_p.read_text()) if (out_p.exists() and not force) else {}
            for dom in domains:
                if dom in res and all(sp in res[dom] for sp in splits):
                    print(f'[SKIP] {tag}:{dom} already has {splits}.', flush=True)
                    continue
                t0 = time.monotonic()
                if method == 'zero':
                    env_tmp = Stage50ManifestGymEnv(dom)
                    act_dim = env_tmp.action_space.shape[0]
                    env_tmp.close()
                    act_fn = lambda _o, _t, d=act_dim: np.zeros(d, dtype=np.float32)
                    macro_steps = 0
                elif method == 'official_fasttd3':
                    act_fn, macro_steps = _train_fasttd3(dom, n_ep, device, seed)
                elif method == 'official_tdmpc2':
                    act_fn, macro_steps = _train_tdmpc2(dom, n_ep, device, seed)
                else:
                    act_fn, macro_steps = _train_sb3(method, dom, n_ep, device, seed)
                train_sec = round(time.monotonic() - t0, 1)
                res.setdefault(dom, {})
                for sp in splits:
                    res[dom][sp] = evaluate_gym_on_manifest_s50(dom, act_fn, manifests[sp][dom])
                res[dom]['budget'] = dict(
                    offline_wm_scenes=0,
                    online_episodes=int(n_ep),
                    online_macro_steps=int(macro_steps),
                    train_sec=train_sec,
                )
                out_p.write_text(json.dumps(res, indent=2) + '\n')
                parts = ' | '.join(
                    f'{sp.upper()}={res[dom][sp]["mean_return"]:+.4f}(succ={res[dom][sp]["goal_thresh_success_pct"]:4.1f}%,{res[dom][sp]["plan_ms_per_step"]:.2f}ms)'
                    for sp in splits
                )
                print(f'[S51-RL:{tag:24s}] {dom:13s} ({train_sec:5.1f}s, {macro_steps:5d} steps) | {parts}', flush=True)
            if all(d in res and all(sp in res[d] for sp in splits) for d in NEW4_DOMAINS):
                for sp in splits:
                    mr = np.mean([res[d][sp]['mean_return'] for d in NEW4_DOMAINS])
                    mg = np.mean([res[d][sp]['agg_gdr_pct'] for d in NEW4_DOMAINS])
                    ms = np.mean([res[d][sp]['goal_thresh_success_pct'] for d in NEW4_DOMAINS])
                    ml = np.mean([res[d][sp]['plan_ms_per_step'] for d in NEW4_DOMAINS])
                    print(f'=== SUMMARY [{tag:24s}:{sp:11s}] ret={mr:+.4f} | aGDR={mg:+.2f}% | thresh_succ={ms:.2f}% | {ml:.2f}ms/step ===', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--methods', nargs='+', default=['zero', 'official_tqc', 'sb3_ppo', 'sb3_sac', 'official_tdmpc2', 'official_fasttd3', 'official_crossq'])
    p.add_argument('--episodes', type=int, nargs='+', default=[256, 2000])
    p.add_argument('--splits', nargs='+', default=['confirm_s51'], choices=['val', 'confirm_s51'])
    p.add_argument('--domains', nargs='+', default=list(NEW4_DOMAINS))
    p.add_argument('--device', default='cuda')
    p.add_argument('--force', action='store_true')
    args = p.parse_args()
    run_official_rl_s51(args.methods, episodes=args.episodes, splits=tuple(args.splits), domains=args.domains, device=args.device, force=args.force)
