"""Stage 47: Clean Single-Factor Ablation of Graph Propagation (`lam_topo`), Harm Probability (`lam_harm`),
and Coupled Uncertainty Penalty (`b_lcb`) on top of the Simple 2-Term CF-CAPPO (`minimal_2term`).

Base (`simple_base` = Stage 46 `minimal_2term`, already completed in `eval_s46_abl_minimal_2term.json`):
  - Only 2 policy loss terms: Online DR-PPO (`online_w=1.0`) + Decoupled Boltzmann M-Step (`boltz_w=1.0`)
  - NO replay clip anchor (`clip_w=0.0`), NO world-model pathwise backprop (`path_w=0.0`)
  - Includes all 3 shaping/safety terms: `lam_topo=0.65`, `lam_harm=0.35`, `b_lcb=0.55`

Clean Single-Factor & Progressive Ablations on top of `simple_base` (0-label `dnop_shared9_unsup-calibrated`, all 9 OOD domains):
  1. `simple_wo_topo`      : ONLY removes Directed Causal-Frontier Graph Propagation (`lam_topo=0`)
  2. `simple_wo_harm`      : ONLY removes Model-Estimated Harm Probability (`lam_harm=0`)
  3. `simple_wo_lcb`       : ONLY removes Coupled Uncertainty Penalty (`b_lcb=0`)
  4. `simple_wo_topo_harm` : Removes BOTH Graph Propagation & Harm Probability, keeps Coupled-LCB (`b_lcb=0.55`)
  5. `simple_pure_util`    : Removes ALL THREE (`lam_topo=lam_harm=b_lcb=0`) — purest utility-only 2-term CF-CAPPO!

Evaluates Planning (`fast_1pass`, `fast_2step`, `full`) as primary selection criteria + `policy` (0-search) as reference!
"""
import argparse
import json
import time

import numpy as np
import torch

from .cappo_v7 import abduct_graph_ctx, cappo_v7_select_fast, cappo_v7_select_rerank
from .sim_bridge import VectorControlEnv
from .sim_worker import ALL_CTRL_DOMAINS
from .stage46_loss_ablation import train_ablation_variant
from .train_and_eval import EVAL_SEED_BASE, OUT, evaluate_controller
from .wm_adapters import NeuralSCMAdapter


SIMPLE_VARIANTS = {
    'simple_wo_topo':      dict(boltz_w=1.0, clip_w=0.0, path_w=0.0, online_w=1.0, lam_topo=0.00, lam_harm=0.35, b_lcb=0.55, use_ga=True, use_abs=True),
    'simple_wo_harm':      dict(boltz_w=1.0, clip_w=0.0, path_w=0.0, online_w=1.0, lam_topo=0.65, lam_harm=0.00, b_lcb=0.55, use_ga=True, use_abs=True),
    'simple_wo_lcb':       dict(boltz_w=1.0, clip_w=0.0, path_w=0.0, online_w=1.0, lam_topo=0.65, lam_harm=0.35, b_lcb=0.00, use_ga=True, use_abs=True),
    'simple_wo_topo_harm': dict(boltz_w=1.0, clip_w=0.0, path_w=0.0, online_w=1.0, lam_topo=0.00, lam_harm=0.00, b_lcb=0.55, use_ga=True, use_abs=True),
    'simple_pure_util':    dict(boltz_w=1.0, clip_w=0.0, path_w=0.0, online_w=1.0, lam_topo=0.00, lam_harm=0.00, b_lcb=0.00, use_ga=True, use_abs=True),
}


def run_simple_ablation(variant_names, domains=ALL_CTRL_DOMAINS, device='cuda', n_eval=32, num_envs=16, seed=20261127):
    dev = torch.device(device)
    OUT.mkdir(parents=True, exist_ok=True)
    ad = NeuralSCMAdapter('dnop_shared9_unsup-calibrated', dev)
    venv = VectorControlEnv(num_envs=num_envs)
    try:
        for vname in variant_names:
            cfg = SIMPLE_VARIANTS[vname]
            out_p = OUT / f'eval_s47_{vname}.json'
            results = json.loads(out_p.read_text()) if out_p.exists() else {}
            if all(d in results for d in domains):
                print(f'[SKIP] {out_p.name} already complete.', flush=True)
                continue
            t_v = time.monotonic()
            lt_eval = 0.30 if cfg['lam_topo'] > 0 else 0.0
            lh_eval = 0.30 if cfg['lam_harm'] > 0 else 0.0
            bl_eval = 0.60 if cfg['b_lcb'] > 0 else 0.0
            for dom in domains:
                if dom in results:
                    print(f'[SKIP] {vname}:{dom} already done.', flush=True)
                    continue
                t0 = time.monotonic()
                pol = train_ablation_variant(dom, venv, ad, dev, cfg, n_iters=16, replay_updates=22, seed=seed)
                r_pol = evaluate_controller(
                    dom, venv,
                    lambda obs, t, p=pol: p.sample(obs, *abduct_graph_ctx(ad, obs), deterministic=True, num_samples=1)[0][:, 0],
                    dev, n_eval=n_eval, eval_seed_base=EVAL_SEED_BASE,
                )
                torch.manual_seed(seed + 101)
                r_f1 = evaluate_controller(
                    dom, venv,
                    lambda obs, t, p=pol: cappo_v7_select_fast(
                        p, ad, obs, t, two_step=False, lambda_topo=lt_eval, lambda_harm=lh_eval, beta_lcb=bl_eval,
                    ),
                    dev, n_eval=n_eval, eval_seed_base=EVAL_SEED_BASE,
                )
                torch.manual_seed(seed + 202)
                r_f2 = evaluate_controller(
                    dom, venv,
                    lambda obs, t, p=pol: cappo_v7_select_fast(
                        p, ad, obs, t, two_step=True, lambda_topo=lt_eval, lambda_harm=lh_eval, beta_lcb=bl_eval,
                    ),
                    dev, n_eval=n_eval, eval_seed_base=EVAL_SEED_BASE,
                )
                torch.manual_seed(seed + 1337)
                r_full = evaluate_controller(
                    dom, venv,
                    lambda obs, t, p=pol: cappo_v7_select_rerank(
                        p, ad, obs, t, m_policy=28, m_wide=32, m_ref=36, grad_steps=6,
                        lambda_topo=lt_eval, lambda_harm=lh_eval, beta_lcb=bl_eval,
                    ),
                    dev, n_eval=n_eval, eval_seed_base=EVAL_SEED_BASE,
                )
                results[dom] = dict(
                    policy=r_pol, fast_1pass=r_f1, fast_2step=r_f2, full=r_full,
                    train_sec=round(time.monotonic() - t0, 1),
                )
                print(
                    f'[s47:{vname:19s}] {dom:12s} ({time.monotonic()-t0:5.1f}s) | '
                    f'F1={r_f1["mean_return"]:+.3f} | F2={r_f2["mean_return"]:+.3f}(h={r_f2["harm_rate_pct"]:4.1f}%) | '
                    f'Full={r_full["mean_return"]:+.3f}({r_full["agg_gdr_pct"]:+5.1f}%,h={r_full["harm_rate_pct"]:4.1f}%) | '
                    f'Pol={r_pol["mean_return"]:+.3f}(h={r_pol["harm_rate_pct"]:4.1f}%)',
                    flush=True,
                )
                out_p.write_text(json.dumps(results, indent=2) + '\n')
            print(f'=== DONE [s47:{vname}] ({time.monotonic()-t_v:.1f}s) ===', flush=True)
            for tier in ('fast_1pass', 'fast_2step', 'full', 'policy'):
                mr = np.mean([results[d][tier]['mean_return'] for d in domains])
                mg = np.mean([results[d][tier]['agg_gdr_pct'] for d in domains])
                mh = np.mean([results[d][tier]['harm_rate_pct'] for d in domains])
                print(f'  {tier:10s} | All-{len(domains)} ret={mr:+.4f} | aGDR={mg:+.2f}% | harm={mh:.2f}%', flush=True)
    finally:
        venv.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--variants', nargs='+', default=list(SIMPLE_VARIANTS.keys()))
    p.add_argument('--domains', nargs='+', default=list(ALL_CTRL_DOMAINS))
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    run_simple_ablation(args.variants, args.domains, args.device)
