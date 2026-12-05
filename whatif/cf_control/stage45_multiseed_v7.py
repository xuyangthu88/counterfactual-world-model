"""Stage 45: 3-Seed Disjoint-OOD 864-Episode Statistical Significance of CF-CAPPO v7.1 Unsup (0 Graph Labels!)
Across ALL FOUR Real-Time Latency Tiers Simultaneously:
  1. `policy`     : Zero-Search Pure PPO Policy (64.8 ms/step, 15.4 Hz)
  2. `fast_1pass` : Single-Pass 33-Candidate Coupled-LCB + Directed Frontier Rerank (~130 ms/step, 0 backprop)
  3. `fast_2step` : Fast 2-Step Top-8 Policy-Probed Coupled Rerank (~200 ms/step, faster than Dense-1S & Dense-2S!)
  4. `full`       : Joint 2-Step Differentiable Graph-First Optimization

Evaluates on the EXACT SAME 3 disjoint OOD episode suites as Stage 43 (`850000+`, `860000+`, `870000+`,
96 distinct OOD scenes/domain = 864 paired real OOD episodes per tier!) with per-episode arrays saved
for exact paired two-sided t-tests, Wilcoxon signed-rank tests, and 10,000-resample bootstrap 95% CIs!
"""
import argparse
import json
import time

import numpy as np
import torch

from .cappo_v7 import (
    CausalGraphActorCritic,
    abduct_graph_ctx,
    cappo_v7_select_fast,
    cappo_v7_select_rerank,
    train_cappo_v7,
)
from .sim_bridge import VectorControlEnv
from .sim_worker import ALL_CTRL_DOMAINS
from .stage43_experiments import SEED_SPECS, evaluate_controller_detailed
from .train_and_eval import OUT
from .wm_adapters import NeuralSCMAdapter


def run_seed(seed_idx, mode='v7_unsup_dec', domains=ALL_CTRL_DOMAINS, device='cuda', n_eval=32, num_envs=16, replay_updates=18):
    dev = torch.device(device)
    OUT.mkdir(parents=True, exist_ok=True)
    tr_seed, eval_base = SEED_SPECS[seed_idx]
    wm_name = 'dnop_shared9_unsup-calibrated' if 'unsup' in mode else 'dnop_shared9_free-calibrated'
    use_dec = mode.endswith('_dec')

    ad = NeuralSCMAdapter(wm_name, dev)
    venv = VectorControlEnv(num_envs=num_envs)
    out_path = OUT / f'eval_ms_{mode}_s{seed_idx}.json'
    results = {}
    t_all = time.monotonic()

    try:
        for dom in domains:
            t0 = time.monotonic()
            pol, _curve = train_cappo_v7(
                dom, venv, ad, dev,
                n_iters=16, k_on=12, k_wide=12, cf_replay_updates=replay_updates,
                use_graph_attn=True, use_abstain=True, use_indep_marginal=False,
                decoupled_boltz=use_dec, log_curve=False, seed=tr_seed,
            )
            torch.save(pol.state_dict(), OUT / f'ms_{mode}_s{seed_idx}_{dom}.pt')

            # Tier 1: Zero-Search Pure PPO Policy (64.8 ms/step!)
            r_pol = evaluate_controller_detailed(
                dom, venv,
                lambda obs, t, p=pol: p.sample(obs, *abduct_graph_ctx(ad, obs), deterministic=True, num_samples=1)[0][:, 0],
                dev, n_eval=n_eval, eval_seed_base=eval_base,
            )
            # Tier 2: Fast 1-Pass Rerank (0 backprop, single parallel forward pass!)
            torch.manual_seed(tr_seed + 101)
            r_f1 = evaluate_controller_detailed(
                dom, venv,
                lambda obs, t, p=pol: cappo_v7_select_fast(p, ad, obs, t, two_step=False),
                dev, n_eval=n_eval, eval_seed_base=eval_base,
            )
            # Tier 3: Fast 2-Step Rerank (0 backprop, strictly faster than Dense-1S & Dense-2S!)
            torch.manual_seed(tr_seed + 202)
            r_f2 = evaluate_controller_detailed(
                dom, venv,
                lambda obs, t, p=pol: cappo_v7_select_fast(p, ad, obs, t, two_step=True),
                dev, n_eval=n_eval, eval_seed_base=eval_base,
            )
            # Tier 4: Full Differentiable 2-Step Graph-First
            torch.manual_seed(tr_seed + 1337)
            r_full = evaluate_controller_detailed(
                dom, venv,
                lambda obs, t, p=pol: cappo_v7_select_rerank(
                    p, ad, obs, t, m_policy=28, m_wide=32, m_ref=36, grad_steps=6,
                    lambda_topo=0.30, lambda_harm=0.30, beta_lcb=0.60,
                ),
                dev, n_eval=n_eval, eval_seed_base=eval_base,
            )

            results[dom] = dict(policy=r_pol, fast_1pass=r_f1, fast_2step=r_f2, full=r_full)
            dt = time.monotonic() - t0
            print(
                f'[{mode:12s} s{seed_idx}] {dom:12s} ({dt:5.1f}s) | '
                f'Pol(0s)={r_pol["mean_return"]:+.3f}({r_pol["agg_gdr_pct"]:+5.1f}%) | '
                f'F1={r_f1["mean_return"]:+.3f} | F2={r_f2["mean_return"]:+.3f} | '
                f'Full={r_full["mean_return"]:+.3f}({r_full["agg_gdr_pct"]:+5.1f}%,h={r_full["harm_rate_pct"]:4.1f}%)',
                flush=True,
            )
            out_path.write_text(json.dumps(results, indent=2) + '\n')
    finally:
        venv.close()

    print(f'\n=== DONE [{mode} s{seed_idx}] ({time.monotonic()-t_all:.1f}s) ===', flush=True)
    for tier in ('policy', 'fast_1pass', 'fast_2step', 'full'):
        mr = np.mean([results[d][tier]['mean_return'] for d in domains])
        mg = np.mean([results[d][tier]['agg_gdr_pct'] for d in domains])
        mh = np.mean([results[d][tier]['harm_rate_pct'] for d in domains])
        print(f'  {tier:11s} | All-{len(domains)} ret={mr:+.4f} | aGDR={mg:+.2f}% | harm={mh:.2f}%', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seed-idx', type=int, required=True)
    p.add_argument('--mode', default='v7_unsup_dec', choices=('v7_unsup_dec', 'v7_unsup', 'v7_dir_dec'))
    p.add_argument('--domains', nargs='+', default=list(ALL_CTRL_DOMAINS))
    p.add_argument('--device', default='cuda')
    p.add_argument('--n-eval', type=int, default=32)
    p.add_argument('--num-envs', type=int, default=16)
    p.add_argument('--replay-updates', type=int, default=18)
    args = p.parse_args()
    run_seed(args.seed_idx, args.mode, args.domains, args.device, args.n_eval, args.num_envs, args.replay_updates)
