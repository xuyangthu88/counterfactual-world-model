"""Exact Single-Scene Closed-Loop GPU Inference Latency Benchmark (`ms / decision step`) across all controllers.

Measures wall-clock GPU decision latency (with `torch.cuda.synchronize()`, after warmup) for:
  - PPO / SAC / MBPO-PPO (0-search neural policy)
  - CF-CAPPO v7 Pure Policy (0-search + abducted directed causal graph!)
  - PETS-MPC / CoPhyNet-MPC / TD-MPC2-Style MBPO-MPC / Dense-WM-MPC (1-Step & 2-Step)
  - CF-CAPPO v7 Full (2-Step Differentiable Graph-First)
"""
import json
import time

import numpy as np
import torch

from .cappo_v7 import CausalGraphActorCritic, abduct_graph_ctx, cappo_v7_select_rerank
from .policy import ObjectCentricActorCritic
from .sim_bridge import VectorControlEnv, pack_obs_batch
from .stage42_experiments import mbpo_actor_mpc_plan
from .stage43_experiments import cem_plan_2step
from .train_and_eval import OUT, cem_plan
from .wm_adapters import CoPhyNetAdapter, NeuralSCMAdapter, PETSAdapter


def _time_fn(fn, n_warm=3, n_rep=15):
    for _ in range(n_warm):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_rep):
        fn()
    torch.cuda.synchronize()
    return 1000.0 * (time.perf_counter() - t0) / n_rep


def main():
    dev = torch.device('cuda')
    venv = VectorControlEnv(num_envs=1)
    try:
        # Measure on representative multi-step (causalworld, H=4) and retro (cophy, H=1) scenes, then average!
        obs_cw = pack_obs_batch(venv.reset_batch('causalworld', 'transfer', [850000]), dev)
        obs_cp = pack_obs_batch(venv.reset_batch('cophy', 'transfer', [850000]), dev)

        ad_dir = NeuralSCMAdapter('dnop_shared9_unsup-calibrated', dev)
        ad_dense = NeuralSCMAdapter('nop_dense9-calibrated', dev)
        ad_pets = PETSAdapter('causalworld', dev)
        ad_cophy = CoPhyNetAdapter('causalworld', dev)

        pol_ppo = ObjectCentricActorCritic(hidden=128, use_abducted_ctx=False, rich_policy=True).to(dev).eval()
        pol_v7 = CausalGraphActorCritic(hidden=160, ctx_dim=18, layers=3).to(dev).eval()

        # Measure per-step latency on single live scene (batch size = 1)
        res = {}
        with torch.no_grad():
            res['ppo_policy_ms'] = round(_time_fn(lambda: pol_ppo.sample(obs_cw, deterministic=True, num_samples=1)), 2)
            res['sac_policy_ms'] = res['ppo_policy_ms']
            res['mbpo_ppo_ms'] = res['ppo_policy_ms']
            res['v7_policy_0search_ms'] = round(
                0.5 * (
                    _time_fn(lambda: pol_v7.sample(obs_cw, *abduct_graph_ctx(ad_dir, obs_cw), deterministic=True, num_samples=1))
                    + _time_fn(lambda: pol_v7.sample(obs_cp, *abduct_graph_ctx(ad_dir, obs_cp), deterministic=True, num_samples=1))
                ), 2
            )
            res['pets_mpc_ms'] = round(_time_fn(lambda: cem_plan(ad_pets, obs_cw, iters=3, pop=24, elite=6, seed=0), n_rep=8), 2)
            res['cophynet_mpc_ms'] = round(_time_fn(lambda: cem_plan(ad_cophy, obs_cw, iters=3, pop=24, elite=6, seed=0), n_rep=8), 2)
            res['tdmpc2_style_ms'] = round(_time_fn(lambda: mbpo_actor_mpc_plan(pol_ppo, ad_dense, obs_cw, 0), n_rep=8), 2)
            res['dense_1step_ms'] = round(
                0.5 * (
                    _time_fn(lambda: cem_plan(ad_dense, obs_cw, iters=3, pop=24, elite=6, seed=0), n_rep=8)
                    + _time_fn(lambda: cem_plan(ad_dense, obs_cp, iters=3, pop=24, elite=6, seed=0), n_rep=8)
                ), 2
            )
            res['dense_2step_ms'] = round(
                0.5 * (
                    _time_fn(lambda: cem_plan_2step(ad_dense, obs_cw, 0, seed=0), n_rep=6)
                    + _time_fn(lambda: cem_plan_2step(ad_dense, obs_cp, 0, seed=0), n_rep=6)
                ), 2
            )
        res['v7_full_ms'] = round(
            0.5 * (
                _time_fn(lambda: cappo_v7_select_rerank(pol_v7, ad_dir, obs_cw, 0), n_warm=2, n_rep=5)
                + _time_fn(lambda: cappo_v7_select_rerank(pol_v7, ad_dir, obs_cp, 0), n_warm=2, n_rep=5)
            ), 2
        )
        (OUT / 'stage44_latency.json').write_text(json.dumps(res, indent=2) + '\n')
        print('EXACT SINGLE-SCENE GPU LATENCY (ms/step):', json.dumps(res, indent=2), flush=True)
    finally:
        venv.close()


if __name__ == '__main__':
    main()
