"""Stage 41: Unified Counterfactual Control Training & OOD Evaluation Across ALL 9 Real Benchmarks.

Methods (100% pure-neural, zero benchmark-specific tricks, identical real-env budget & OOD seeds):
  Baselines:
    - zero          : Zero-action baseline (reference for Individual Harm Rate & GDR)
    - pets_mpc      : Published PETS (Chua et al. 2018) + textbook CEM
    - cophynet_mpc  : Published CoPhyNet (Baradel et al. 2020) + textbook CEM
    - dense_mpc     : Matched-capacity 2.70M non-causal Dense-WM (nop_dense9) + textbook CEM
    - ppo           : Model-Free PPO (Schulman et al. 2017) with GAE advantage
    - mbpo_ppo      : Model-Based Marginal PPO (Janner et al. 2019) with marginal imagined GAE
  Ours (Scheme 1 + PPO Counterfactual Advantage Optimization):
    - cf_cappo             : Directed Causal-Frontier Counterfactual Advantage PPO (dnop_shared9_free)
                             -> logs BOTH pure PPO policy (`cf_cappo_policy`) & policy + coupled rerank (`cf_cappo_full`)
  Ablations:
    - cf_cappo_unsup       : Same CF-CAPPO with 100% Unsupervised Directed WM (0 graph labels end-to-end!)
    - cf_cappo_undir       : Same CF-CAPPO with Undirected WM (nop_shared9_s1)
    - cf_cappo_no_frontier : Same CF-CAPPO without Directed Causal-Frontier & Harm Lock
"""
import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from whatif.effects.collect import ROOT
from .policy import ObjectCentricActorCritic, build_action_tensor
from .sim_bridge import VectorControlEnv, pack_obs_batch
from .sim_worker import ALL_CTRL_DOMAINS, HORIZON
from .wm_adapters import CoPhyNetAdapter, NeuralSCMAdapter, PETSAdapter

OUT = ROOT / 'results/cf_control'
TRAIN_SEED_BASE = 700000
EVAL_SEED_BASE = 850000


def _clone_obs_with_next_x(obs_batch, next_x):
    """Create a synthetic next-step obs_batch for MBPO critic bootstrapping V(x_{t+1})."""
    b, k, n, d = next_x.shape
    out = {}
    for key, val in obs_batch.items():
        if isinstance(val, torch.Tensor):
            if val.shape[0] == b:
                out[key] = val[:, None].expand(b, k, *val.shape[1:]).reshape(b * k, *val.shape[1:])
            else:
                out[key] = val
        else:
            out[key] = val
    out['x'] = next_x.reshape(b * k, n, d)
    fact_exp = out['fact'].clone()
    fact_exp[:, :-1] = fact_exp[:, 1:]
    fact_exp[:, -1] = out['x']
    out['fact'] = fact_exp
    return out


def _clone_obs_with_next_traj(obs_batch, pose_seq, actions):
    """BIT-EXACT multi-step trajectory chaining for world-model lookahead!

    Constructs the exact 6-frame factual buffer `[x_before, pose_seq[0..4]]`, `fa = actions`,
    and `x = pose_seq[-1]` matching `sim_worker.py` bit-for-bit so DirectedNeuralOpWhatIf's
    initial velocity `obs_v = (fact[-1] - fact[-2]) / dt_last` and `_abduct` are exact!
    """
    b, k, t5, n, d = pose_seq.shape
    out = {}
    for key, val in obs_batch.items():
        if isinstance(val, torch.Tensor) and val.shape[0] == b:
            out[key] = val[:, None].expand(b, k, *val.shape[1:]).reshape(b * k, *val.shape[1:])
        else:
            out[key] = val
    x_bef = obs_batch['x'][:, None, None].expand(b, k, 1, n, d)
    out['fact'] = torch.cat([x_bef, pose_seq], dim=2).reshape(b * k, 1 + t5, n, d)
    out['fa'] = actions.reshape(b * k, n, 7)
    out['x'] = pose_seq[:, :, -1].reshape(b * k, n, d)
    return out


# =============================================================================
# 1. Textbook CEM Planner (used identically by PETS-MPC, CoPhyNet-MPC, Dense-WM-MPC)
# =============================================================================
@torch.no_grad()
def cem_plan(adapter, obs_batch, iters=3, pop=24, elite=6, seed=0):
    """Standard textbook Cross-Entropy Method over the universal (node, 6D offset) action space."""
    b, n = obs_batch['x'].shape[:2]
    dev = obs_batch['x'].device
    ctrl = obs_batch['ctrl_mask']                                    # (B, N)
    act_scale = obs_batch['act_scale']                               # (B, 6)
    is_retro = obs_batch['is_retro']

    # Node sampling probabilities (uniform over controllable nodes initially)
    node_probs = ctrl / ctrl.sum(dim=-1, keepdim=True).clamp_min(1.0)
    mu = torch.zeros((b, 6), device=dev)
    sd = torch.full((b, 6), 0.75, device=dev)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    best_act = torch.zeros((b, n, 7), device=dev)
    best_score = torch.full((b,), -1e9, device=dev)

    for _ in range(iters):
        # Sample pop candidate nodes and continuous pre-tanh offsets
        nodes = torch.multinomial(node_probs, pop, replacement=True, generator=gen)  # (B, P)
        eps = torch.randn((b, pop, 6), device=dev, generator=gen)
        u_raw = mu[:, None] + sd[:, None] * eps
        u_scaled = torch.tanh(u_raw) * act_scale[:, None]
        acts = build_action_tensor(nodes, u_scaled, n, is_retro)     # (B, P, N, 7)

        res = adapter.evaluate_candidates(obs_batch, acts)
        scores = res['util']                                         # (B, P)

        # Track overall best action per episode
        top_v, top_i = scores.max(dim=-1)
        better = top_v > best_score
        row = torch.arange(b, device=dev)
        best_act = torch.where(better[:, None, None], acts[row, top_i], best_act)
        best_score = torch.where(better, top_v, best_score)

        # Elite refit
        _, elite_idx = scores.topk(elite, dim=-1)                    # (B, E)
        e_u = u_raw[row[:, None], elite_idx]                         # (B, E, 6)
        mu = 0.25 * mu + 0.75 * e_u.mean(dim=1)
        sd = (0.25 * sd + 0.75 * e_u.std(dim=1, unbiased=False)).clamp(0.12, 1.0)
        e_nodes = nodes[row[:, None], elite_idx]                     # (B, E)
        counts = F.one_hot(e_nodes, num_classes=n).float().sum(dim=1) + 0.25 * ctrl
        node_probs = (counts * ctrl) / (counts * ctrl).sum(dim=-1, keepdim=True).clamp_min(1e-6)

    return best_act


# =============================================================================
# 2. Universal Closed-Loop OOD Evaluator (Exact Same Protocol for ALL Methods!)
# =============================================================================
@torch.no_grad()
def evaluate_controller(domain, venv, select_fn, dev, n_eval=32, split='transfer', eval_seed_base=EVAL_SEED_BASE):
    """Evaluate any controller `select_fn(obs_batch, step_idx) -> action (B, N, 7)` on n_eval OOD episodes."""
    bs = venv.num_envs
    n_batches = math.ceil(n_eval / bs)
    returns, gdrs, colls, harms, init_ds, final_ds = [], [], [], [], [], []

    for bi in range(n_batches):
        lo = bi * bs
        hi = min(n_eval, lo + bs)
        seeds = [eval_seed_base + s for s in range(lo, hi)]
        obs_list = venv.reset_batch(domain, split, seeds)
        ep_ret = np.zeros(len(seeds), dtype=np.float64)
        ep_coll = np.zeros(len(seeds), dtype=np.float64)
        h = HORIZON[domain]
        last_infos = None
        for t in range(h):
            obs_b = pack_obs_batch(obs_list, dev)
            act = select_fn(obs_b, t)                                # (B, N, 7) tensor
            step_res = venv.step_batch(act.detach().cpu().numpy())
            obs_list = [r[0] for r in step_res]
            ep_ret += np.array([r[1] for r in step_res], dtype=np.float64)
            ep_coll += np.array([r[3]['collateral'] for r in step_res], dtype=np.float64)
            last_infos = [r[3] for r in step_res]
        for i, inf in enumerate(last_infos):
            returns.append(float(ep_ret[i]))
            gdrs.append(float(inf['gdr_pct']))
            colls.append(float(ep_coll[i]))
            harms.append(float(inf['harm']))
            init_ds.append(float(inf['init_dist']))
            final_ds.append(float(inf['dist_next']))

    mean_init = float(np.mean(init_ds))
    mean_final = float(np.mean(final_ds))
    agg_gdr = 100.0 * (mean_init - mean_final) / max(mean_init, 1e-4)
    return dict(
        n_eval=len(returns),
        mean_return=round(float(np.mean(returns)), 4),
        std_return=round(float(np.std(returns)), 4),
        agg_gdr_pct=round(agg_gdr, 2),
        mean_gdr_pct=round(float(np.mean(gdrs)), 2),
        std_gdr_pct=round(float(np.std(gdrs)), 2),
        mean_collateral=round(float(np.mean(colls)), 4),
        harm_rate_pct=round(100.0 * float(np.mean(harms)), 2),
        mean_init_dist=round(mean_init, 4),
        mean_final_dist=round(mean_final, 4),
    )


def _collate_obs_list(obs_batches, indices, dev):
    """Gather a random minibatch of individual scene obs dicts from replay buffer."""
    items = [obs_batches[i] for i in indices]
    b = len(items)
    out = {}
    for key, val in items[0].items():
        if isinstance(val, torch.Tensor):
            out[key] = torch.stack([it[key] for it in items], dim=0).to(dev)
        else:
            out[key] = val
    return out


def _unbatch_obs(obs_batch):
    """Split a batched GPU obs_batch into individual CPU scene dicts for compact replay storage."""
    b = obs_batch['x'].size(0)
    scenes = []
    for i in range(b):
        sc = {}
        for k, v in obs_batch.items():
            if isinstance(v, torch.Tensor) and v.shape[0] == b:
                sc[k] = v[i].detach().cpu()
            else:
                sc[k] = v
        scenes.append(sc)
    return scenes


# =============================================================================
# 3. Model-Free PPO & Marginal MBPO-PPO Baselines (Standard GAE Advantage)
# =============================================================================
def train_standard_ppo(domain, venv, dev, n_iters=16, wm_marginal=None, mbpo_updates=3, seed=20261127):
    """Train standard Model-Free PPO (wm_marginal=None) or Marginal MBPO-PPO (wm_marginal!=None).

    Strictly uses standard critic GAE advantage R_t - V(s_t) (NO shared-context counterfactual
    baseline, NO directed causal frontier shaping, NO coupled individual harm lock).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    policy = ObjectCentricActorCritic(hidden=128, use_abducted_ctx=False).to(dev)
    opt = torch.optim.Adam(policy.parameters(), lr=6e-4, eps=1e-5)
    gamma = 0.95
    lam = 0.95
    bs = venv.num_envs
    h = HORIZON[domain]
    replay_obs = []

    for it in range(n_iters):
        seeds = [TRAIN_SEED_BASE + it * bs + i for i in range(bs)]
        obs_list = venv.reset_batch(domain, 'train', seeds)

        traj_obs, traj_node, traj_u, traj_lp, traj_val, traj_rew, traj_done = [], [], [], [], [], [], []
        for t in range(h):
            obs_b = pack_obs_batch(obs_list, dev)
            if wm_marginal is not None:
                replay_obs.extend(_unbatch_obs(obs_b))
            with torch.no_grad():
                act7, n_idx, u_raw, lp, val = policy.sample(obs_b, num_samples=1)
            step_res = venv.step_batch(act7[:, 0].cpu().numpy())
            rew = torch.tensor([r[1] for r in step_res], device=dev, dtype=torch.float32)
            done = torch.tensor([float(r[2]) for r in step_res], device=dev, dtype=torch.float32)

            traj_obs.append(obs_b)
            traj_node.append(n_idx[:, 0])
            traj_u.append(u_raw[:, 0])
            traj_lp.append(lp[:, 0])
            traj_val.append(val)
            traj_rew.append(rew)
            traj_done.append(done)
            obs_list = [r[0] for r in step_res]

        # Standard GAE advantage over real rollout
        with torch.no_grad():
            last_obs = pack_obs_batch(obs_list, dev)
            _, _, _, _, next_val = policy.sample(last_obs, deterministic=True, num_samples=1)
        advs = [None] * h
        rets = [None] * h
        gae = torch.zeros(bs, device=dev)
        nv = next_val
        for t in reversed(range(h)):
            mask = 1.0 - traj_done[t]
            delta = traj_rew[t] + gamma * nv * mask - traj_val[t]
            gae = delta + gamma * lam * mask * gae
            advs[t] = gae
            rets[t] = gae + traj_val[t]
            nv = traj_val[t]

        all_adv = torch.stack(advs, dim=0)
        all_adv = (all_adv - all_adv.mean()) / (all_adv.std() + 1e-6)

        for _ep in range(4):
            total_loss = 0.0
            for t in range(h):
                lp_new, ent, val_new = policy.evaluate_actions(
                    traj_obs[t], traj_node[t][:, None], traj_u[t][:, None]
                )
                ratio = (lp_new[:, 0] - traj_lp[t]).exp()
                a_t = all_adv[t]
                p_loss = -torch.minimum(ratio * a_t, ratio.clamp(0.8, 1.2) * a_t).mean()
                v_loss = F.mse_loss(val_new, rets[t])
                total_loss = total_loss + (p_loss + 0.5 * v_loss - 0.01 * ent.mean()) / h
            opt.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()

        # MBPO-style marginal imagined PPO updates from replay states (standard critic baseline, NO CF pairing!)
        if wm_marginal is not None and len(replay_obs) >= bs:
            if len(replay_obs) > 1024:
                replay_obs = replay_obs[-1024:]
            for _u in range(mbpo_updates):
                idx = np.random.choice(len(replay_obs), size=min(24, len(replay_obs)), replace=False)
                mb = _collate_obs_list(replay_obs, idx, dev)
                mb_b = mb['x'].size(0)
                with torch.no_grad():
                    a_im, n_im, u_im, lp_im, v_im = policy.sample(mb, num_samples=8)
                    res_im = wm_marginal.evaluate_candidates(mb, a_im)
                    if h > 1:
                        nxt_obs = _clone_obs_with_next_x(mb, res_im['pose_end'])
                        _, _, _, _, v_nxt = policy.sample(nxt_obs, deterministic=True, num_samples=1)
                        q_im = res_im['util'] + (0.5 * gamma) * v_nxt.view(mb_b, 8)
                    else:
                        q_im = res_im['util']
                    # Marginal critic baseline ONLY (no shared-context LOO subtraction, no frontier, no harm lock!)
                    adv_im = q_im - v_im[:, None]
                    adv_im = (adv_im - adv_im.mean()) / (adv_im.std() + 1e-6)
                    v_targ = q_im.mean(dim=-1)
                for _ep in range(3):
                    lp_new, ent, val_new = policy.evaluate_actions(mb, n_im, u_im)
                    ratio = (lp_new - lp_im).exp()
                    surr = torch.minimum(ratio * adv_im, ratio.clamp(0.8, 1.2) * adv_im)
                    loss = -surr.mean() + 0.5 * F.mse_loss(val_new, v_targ) - 0.01 * ent.mean()
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                    opt.step()

    policy.eval()
    return policy


# =============================================================================
# 4. OUR METHOD: Directed Causal-Frontier Counterfactual Advantage PPO (CF-CAPPO)
# =============================================================================
def _directed_frontier_score(obs_batch, res, alpha_tgt=0.28, alpha_coll=0.12, training=True):
    """Scheme 1: Goal-Aligned Directed Causal-Frontier Activation - Collateral Leakage.

    Rewards opening directed causal reachability q_T[target] strictly when aligned with
    positive target progress toward the goal, while suppressing directed causal leakage
    into collateral objects.
    """
    ref_x = obs_batch['fact'][:, -1] if obs_batch['is_retro'] else obs_batch['x']
    row = torch.arange(ref_x.size(0), device=ref_x.device)
    d_prev = (ref_x[row, obs_batch['target_idx'], :3] - obs_batch['goal'][:, :3]).norm(dim=-1, keepdim=True)
    prog = d_prev - res['d_next']                                    # (B, K) positive when moving toward goal!
    if training:
        align = torch.tanh(2.5 * prog) + 0.10
    else:
        align = torch.relu(torch.tanh(2.5 * prog))
    return alpha_tgt * res['frontier_tgt'] * align - alpha_coll * res['frontier_coll']


def train_cf_cappo(
    domain, venv, wm_adapter, dev,
    n_iters=16, k_cf=24, cf_replay_updates=7,
    lambda_topo=0.75, alpha_tgt=0.28, alpha_coll=0.12,
    lambda_harm=0.30, harm_eps=0.50, beta_lcb=0.45, w_cf=1.2, path_w=0.25,
    seed=20261127,
):
    """Train CF-CAPPO: On-Policy PPO with:
      1. Doubly-Robust Shared-Context LOO Counterfactual Advantage (zero baseline variance!)
      2. Goal-Aligned Native Directed Causal-Frontier Advantage (Scheme 1)
      3. Closed-Form Analytical Individual Harm Lock & Coupled-LCB Epistemic Pessimism
      4. LCB-Protected Trust-Region Pathwise Causal-Graph Advantage Gradients!

    100% pure-neural, zero distillation, zero auxiliary networks, zero benchmark-specific tricks.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    policy = ObjectCentricActorCritic(hidden=128, use_abducted_ctx=True, ctx_dim=18).to(dev)
    opt = torch.optim.Adam(policy.parameters(), lr=8e-4, eps=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_iters), eta_min=2e-4)

    gamma = 0.95
    bs = venv.num_envs
    h = HORIZON[domain]
    replay_obs = []
    replay_ctx = []

    for it in range(n_iters):
        seeds = [TRAIN_SEED_BASE + it * bs + i for i in range(bs)]
        obs_list = venv.reset_batch(domain, 'train', seeds)

        step_records = []
        real_rews, real_dones = [], []
        for t in range(h):
            obs_b = pack_obs_batch(obs_list, dev)
            with torch.no_grad():
                ctx = wm_adapter.abduct_context(obs_b)
                act_all, n_all, u_all, lp_all, val = policy.sample(obs_b, abducted_ctx=ctx, num_samples=1 + k_cf)

            replay_obs.extend(_unbatch_obs(obs_b))
            replay_ctx.extend([ctx[i].detach().cpu() for i in range(bs)])

            step_res = venv.step_batch(act_all[:, 0].cpu().numpy())
            r_real = torch.tensor([r[1] for r in step_res], device=dev, dtype=torch.float32)
            done = torch.tensor([float(r[2]) for r in step_res], device=dev, dtype=torch.float32)

            with torch.no_grad():
                wm_res = wm_adapter.evaluate_candidates(obs_b, act_all)
                q_hat = wm_res['util'] - beta_lcb * wm_res['coupled_sd']
                phi_dir = _directed_frontier_score(obs_b, wm_res, alpha_tgt=alpha_tgt, alpha_coll=alpha_coll, training=True)
                harm_pen = (wm_res['harm_prob'] - harm_eps).clamp_min(0.0)
                energy = 0.025 * torch.tanh(u_all).square().sum(dim=-1)

            step_records.append(dict(
                obs=obs_b, ctx=ctx, n_all=n_all, u_all=u_all, lp_all=lp_all,
                q_hat=q_hat - energy, phi_dir=phi_dir, harm_pen=harm_pen,
                r_real=r_real, done=done,
            ))
            real_rews.append(r_real)
            real_dones.append(done)
            obs_list = [r[0] for r in step_res]

        with torch.no_grad():
            last_obs = pack_obs_batch(obs_list, dev)
            last_ctx = wm_adapter.abduct_context(last_obs)
            _, _, _, _, nv = policy.sample(last_obs, abducted_ctx=last_ctx, deterministic=True, num_samples=1)
            g_reals = [None] * h
            ret = nv
            for t in reversed(range(h)):
                ret = real_rews[t] + gamma * ret * (1.0 - real_dones[t])
                g_reals[t] = ret

        # 1. Online Doubly-Robust Shared-Context LOO Counterfactual Advantage PPO Update
        for t, rec in enumerate(step_records):
            q_hat = rec['q_hat']
            phi = rec['phi_dir']
            h_pen = rec['harm_pen']
            m_tot = q_hat.size(1)

            q_loo = (q_hat.sum(dim=-1, keepdim=True) - q_hat) / max(1, m_tot - 1)
            adv_val = q_hat - q_loo
            dr_corr = (g_reals[t] - q_hat[:, 0]).clamp(-2.0, 2.0)
            adv_val[:, 0] = adv_val[:, 0] + dr_corr

            phi_loo = (phi.sum(dim=-1, keepdim=True) - phi) / max(1, m_tot - 1)
            adv_topo = phi - phi_loo
            adv_total = adv_val + lambda_topo * adv_topo - lambda_harm * h_pen

            scale = adv_total.std(dim=-1, keepdim=True).clamp_min(0.05)
            rec['adv'] = (adv_total / scale).clamp(-4.0, 4.0).detach()
            rec['v_target'] = (0.5 * g_reals[t] + 0.5 * q_hat.mean(dim=-1)).detach()

        for _ep in range(4):
            total_loss = 0.0
            for rec in step_records:
                lp_new, ent, val_new = policy.evaluate_actions(
                    rec['obs'], rec['n_all'], rec['u_all'], abducted_ctx=rec['ctx']
                )
                ratio = (lp_new - rec['lp_all']).exp()
                adv = rec['adv']
                surr = torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
                p_loss = -surr[:, 0].mean() - w_cf * surr[:, 1:].mean()
                v_loss = F.smooth_l1_loss(val_new, rec['v_target'])
                total_loss = total_loss + (p_loss + 0.5 * v_loss - 0.008 * ent.mean()) / h
            opt.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()

        # 2. Fast On-Policy Counterfactual Replay PPO + LCB-Protected Pathwise Causal Advantage
        if len(replay_obs) > 1024:
            replay_obs = replay_obs[-1024:]
            replay_ctx = replay_ctx[-1024:]
        for _u in range(cf_replay_updates):
            mb_sz = min(24, len(replay_obs))
            idx = np.random.choice(len(replay_obs), size=mb_sz, replace=False)
            mb = _collate_obs_list(replay_obs, idx, dev)
            mb_ctx = torch.stack([replay_ctx[i] for i in idx], dim=0).to(dev)
            with torch.no_grad():
                a_sib, n_sib, u_sib, lp_sib, _ = policy.sample(mb, abducted_ctx=mb_ctx, num_samples=k_cf)
                wm_r = wm_adapter.evaluate_candidates(mb, a_sib)
                q_sib = wm_r['util'] - beta_lcb * wm_r['coupled_sd'] - 0.025 * torch.tanh(u_sib).square().sum(dim=-1)
                phi_s = _directed_frontier_score(mb, wm_r, alpha_tgt=alpha_tgt, alpha_coll=alpha_coll, training=True)
                harm_s = (wm_r['harm_prob'] - harm_eps).clamp_min(0.0)
                q_loo = (q_sib.sum(dim=-1, keepdim=True) - q_sib) / max(1, k_cf - 1)
                phi_loo = (phi_s.sum(dim=-1, keepdim=True) - phi_s) / max(1, k_cf - 1)
                adv_s = (q_sib - q_loo) + lambda_topo * (phi_s - phi_loo) - lambda_harm * harm_s
                adv_s = (adv_s / adv_s.std(dim=-1, keepdim=True).clamp_min(0.05)).clamp(-4.0, 4.0)
                v_t = q_sib.mean(dim=-1)

            for _ep in range(3):
                lp_new, ent, val_new = policy.evaluate_actions(mb, n_sib, u_sib, abducted_ctx=mb_ctx)
                ratio = (lp_new - lp_sib).exp()
                surr = torch.minimum(ratio * adv_s, ratio.clamp(0.8, 1.2) * adv_s)
                loss = -surr.mean() + 0.35 * F.smooth_l1_loss(val_new, v_t) - 0.008 * ent.mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                opt.step()

            if path_w > 0.0:
                a_rp, n_rp, u_rp, lp_rp, _ = policy.sample(mb, abducted_ctx=mb_ctx, deterministic=False, num_samples=2)
                wm_diff = wm_adapter.evaluate_candidates_diff(mb, a_rp)
                adv_lcb = (wm_diff['util'] - wm_diff['util_zero'][:, None]) - beta_lcb * wm_diff['coupled_sd']
                phi_rp = _directed_frontier_score(mb, wm_diff, alpha_tgt=alpha_tgt, alpha_coll=alpha_coll, training=True)
                harm_rp = (wm_diff['harm_prob'] - harm_eps).clamp_min(0.0)
                energy_rp = 0.03 * torch.tanh(u_rp).square().sum(dim=-1)
                path_obj = (adv_lcb + 0.5 * lambda_topo * phi_rp - lambda_harm * harm_rp - energy_rp).mean()
                lp_tr, _, _ = policy.evaluate_actions(mb, n_sib, u_sib, abducted_ctx=mb_ctx)
                kl_tr = (lp_sib - lp_tr).clamp(-2.0, 2.0).square().mean()
                loss_path = -path_w * path_obj + 0.08 * kl_tr
                if torch.isfinite(loss_path):
                    opt.zero_grad()
                    loss_path.backward()
                    torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                    opt.step()

        sched.step()

    policy.eval()
    return policy


def cf_cappo_select_rerank(
    policy, wm_adapter, obs_batch, step_idx,
    m_policy=28, m_wide=32, m_ref=36, grad_steps=6,
    lambda_topo=0.30, alpha_tgt=0.25, alpha_coll=0.12,
    lambda_harm=0.30, harm_eps=0.50, beta_lcb=0.60, gamma=0.92,
    use_indep_marginal=False, map_steps=0, map_lr=0.05, inv_2step=False,
):
    """Scheme 1 Joint 2-Step Differentiable Graph-First Counterfactual Selection:
      - Optional closed-loop test-time Pearl MAP-K Abduction (`map_steps > 0`, Eq. 7) +
        Pearl Structural-Invariant 2-Step Latent Persistence (`inv_2step=True`)!
      - Consistent action-support regularization across ALL search & verification rounds
      - Single-step horizons (H=1 or final step t=H-1):
          Round 1: CF-CAPPO Policy Prior (28) + Wide Coupled Coverage (32) + Zero Safety Fallback
          Round 2: Focused Coupled-LCB Elite Refinement (36)
          Round 3: Trust-Region Differentiable Graph-First Refinement (top-6 elites, 6 Adam steps)
      - Multi-step horizons (H>1 and t+1<H):
          Round 1: Joint 2-step sequence sampling with triple step-2 probes (det, sto, wide)
                   and bit-exact 6-frame trajectory chaining (`_clone_obs_with_next_traj`) + free zero-stop!
          Round 2: Joint 2-step elite refit over (a_t, a_{t+1}) (36 sequences)
          Round 3: Joint 2-step Trust-Region Differentiable Graph-First Refinement backpropagating
                   dJ_2 / d(u_t, u_{t+1}) cleanly through TWO chained DirectedNeuralOpWhatIf graphs (top-6 elites)!
          Final  : Multi-probe Coupled-LCB verification over refined elites + policy det + zero fallback!
    """
    b, n = obs_batch['x'].shape[:2]
    dev = obs_batch['x'].device
    if map_steps > 0 or inv_2step:
        lat_ov, ctx = wm_adapter.abduct_map_latent(obs_batch, map_steps=map_steps, lr=map_lr)
        lat1 = lat_ov if map_steps > 0 else None
    else:
        lat_ov = None
        lat1 = None
        ctx = wm_adapter.abduct_context(obs_batch)
    h = HORIZON[obs_batch['domain']]
    row = torch.arange(b, device=dev)
    ctrl = obs_batch['ctrl_mask']
    act_scale = obs_batch['act_scale']
    is_retro = obs_batch['is_retro']
    a_zero = obs_batch['x'].new_zeros((b, 1, n, 7))
    do_2 = (h > 1 and step_idx + 1 < h)

    def _expand_lat(lat, m_rep):
        if lat is None:
            return None
        al, uu = lat
        return (
            al[:, None].expand(b, m_rep, *al.shape[1:]).reshape(b * m_rep, *al.shape[1:]),
            uu[:, None].expand(b, m_rep, *uu.shape[1:]).reshape(b * m_rep, *uu.shape[1:]),
        )

    def _u_sq_from_acts(o_b, c_acts):
        a_sc = o_b['act_scale']
        sc = a_sc[:, None, None].clamp_min(1e-4)
        dm = (a_sc[:, None, None] > 1e-4).to(c_acts.dtype)
        if is_retro:
            dm = dm.clone()
            dm[..., 3:6] = 0.0
        am = (c_acts[..., 0] > 0.5).to(c_acts.dtype)[..., None]
        u = ((c_acts[..., 1:7] / sc) * dm * am).sum(dim=2)
        return u.square().sum(dim=-1)

    sd_key = 'indep_sd' if use_indep_marginal else 'coupled_sd'
    hp_key = 'indep_harm_prob' if use_indep_marginal else 'harm_prob'

    def score_1step(o_b, c_acts, diff=False, b_lcb=beta_lcb, lat=None):
        res = (
            wm_adapter.evaluate_candidates_diff(o_b, c_acts, latent_override=lat)
            if diff else wm_adapter.evaluate_candidates(o_b, c_acts, latent_override=lat)
        )
        phi_dir = _directed_frontier_score(o_b, res, alpha_tgt=alpha_tgt, alpha_coll=alpha_coll, training=False)
        harm_pen = (res[hp_key] - harm_eps).clamp_min(0.0)
        is_nz = (c_acts[..., 0].sum(dim=-1) > 0.5).to(res['util'].dtype)
        u_sq = _u_sq_from_acts(o_b, c_acts)
        sc = res['util'] - b_lcb * res[sd_key] * is_nz + lambda_topo * phi_dir - lambda_harm * harm_pen * is_nz - 0.03 * u_sq * is_nz
        return sc, res

    def eval_2step_seq(c1, n2, u2, diff=False):
        """Bit-exact 2-step coupled horizon evaluation using FREE res2['util_zero'] stop reference!"""
        m = c1.size(1)
        s1, r1 = score_1step(obs_batch, c1, diff=diff, lat=lat1)
        nxt = _clone_obs_with_next_traj(obs_batch, r1['pose_seq'], c1)
        u2_t = torch.tanh(u2)
        c2 = build_action_tensor(n2.reshape(b * m, 1), (u2_t * act_scale[:, None]).reshape(b * m, 1, 6), n, is_retro)
        lat2 = _expand_lat(lat_ov, m) if inv_2step else None
        s2, r2 = score_1step(nxt, c2, diff=diff, b_lcb=beta_lcb * 1.15, lat=lat2)
        s2_best = torch.maximum(s2[:, 0], r2['util_zero']).view(b, m)
        return s1 + gamma * s2_best, s1, r1

    with torch.no_grad():
        m_nz = m_policy + m_wide
        a1_d, n1_d, u1_d, _, _ = policy.sample(obs_batch, abducted_ctx=ctx, deterministic=True, num_samples=1)
        a1_s, n1_s, u1_s, _, _ = policy.sample(obs_batch, abducted_ctx=ctx, deterministic=False, num_samples=m_policy - 1)
        np_p = ctrl / ctrl.sum(dim=-1, keepdim=True).clamp_min(1.0)
        n1_w = torch.multinomial(np_p, m_wide, replacement=True)
        u1_w = 0.70 * torch.randn((b, m_wide, 6), device=dev)
        a1_w = build_action_tensor(n1_w, torch.tanh(u1_w) * act_scale[:, None], n, is_retro)

        c1 = torch.cat([a1_d, a1_s, a1_w, a_zero], dim=1)
        n1_all = torch.cat([n1_d, n1_s, n1_w], dim=1)
        u1_all = torch.cat([u1_d, u1_s, u1_w], dim=1)

        if not do_2:
            sc1_v, _ = score_1step(obs_batch, c1, diff=False, lat=lat1)
            _, e_idx = sc1_v[:, :m_nz].topk(10, dim=-1)
            eu1 = u1_all[row[:, None], e_idx]
            en1 = n1_all[row[:, None], e_idx]
            mu1 = eu1.mean(dim=1)
            sd1 = eu1.std(dim=1, unbiased=False).clamp(0.10, 0.58)
            u1_r = mu1[:, None] + sd1[:, None] * torch.randn((b, m_ref, 6), device=dev)
            u1_r[:, :6] = eu1[:, :6]
            np2 = (F.one_hot(en1, num_classes=n).float().sum(dim=1) + 0.15 * ctrl) * ctrl
            np2 = np2 / np2.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            n1_r = torch.multinomial(np2, m_ref, replacement=True)
            n1_r[:, :6] = en1[:, :6]
            c1_r = build_action_tensor(n1_r, torch.tanh(u1_r) * act_scale[:, None], n, is_retro)
            sc2_v, _ = score_1step(obs_batch, c1_r, diff=False, lat=lat1)
            all_u1 = torch.cat([eu1, u1_r], dim=1)
            all_n1 = torch.cat([en1, n1_r], dim=1)
            all_s1 = torch.cat([sc1_v[row[:, None], e_idx], sc2_v], dim=1)
            _, top6 = all_s1.topk(6, dim=-1)
            gu1 = all_u1[row[:, None], top6].clone()
            gn1 = all_n1[row[:, None], top6].clone()
        else:
            # Round 1: Joint 2-step evaluation with TRIPLE step-2 probes (det, sto, wide) + free zero-stop!
            s1_r1, r1_r1 = score_1step(obs_batch, c1, diff=False, lat=lat1)
            m_tot = m_nz + 1
            nxt1 = _clone_obs_with_next_traj(obs_batch, r1_r1['pose_seq'], c1)
            ctx_e = ctx[:, None].expand(b, m_tot, *ctx.shape[1:]).reshape(b * m_tot, *ctx.shape[1:])
            _, n2_d, u2_d, _, _ = policy.sample(nxt1, abducted_ctx=ctx_e, deterministic=True, num_samples=1)
            _, n2_s, u2_s, _, _ = policy.sample(nxt1, abducted_ctx=ctx_e, deterministic=False, num_samples=1)
            n2_w = torch.multinomial(nxt1['ctrl_mask'] / nxt1['ctrl_mask'].sum(dim=-1, keepdim=True).clamp_min(1.0), 1, replacement=True)
            u2_w = 0.70 * torch.randn((b * m_tot, 1, 6), device=dev)

            n2_tri = torch.cat([n2_d, n2_s, n2_w], dim=1)
            u2_tri = torch.cat([u2_d, u2_s, u2_w], dim=1)
            c2_tri = build_action_tensor(n2_tri, torch.tanh(u2_tri) * nxt1['act_scale'][:, None], n, is_retro)
            lat2_r1 = _expand_lat(lat_ov, m_tot) if inv_2step else None
            s2_tri, r2_tri = score_1step(nxt1, c2_tri, diff=False, b_lcb=beta_lcb * 1.15, lat=lat2_r1)
            s2_max, s2_idx = s2_tri.max(dim=-1)
            bm_row = torch.arange(b * m_tot, device=dev)
            n2_win = n2_tri[bm_row, s2_idx].view(b, m_tot)
            u2_win = u2_tri[bm_row, s2_idx].view(b, m_tot, 6)
            j1 = s1_r1 + gamma * torch.maximum(s2_max, r2_tri['util_zero']).view(b, m_tot)

            # Round 2: Joint 2-step elite refit (m_ref=36 sequences!)
            _, e_idx = j1[:, :m_nz].topk(8, dim=-1)
            eu1 = u1_all[row[:, None], e_idx]; en1 = n1_all[row[:, None], e_idx]
            eu2 = u2_win[row[:, None], e_idx]; en2 = n2_win[row[:, None], e_idx]
            mu1, sd1 = eu1.mean(dim=1), eu1.std(dim=1, unbiased=False).clamp(0.10, 0.55)
            mu2, sd2 = eu2.mean(dim=1), eu2.std(dim=1, unbiased=False).clamp(0.10, 0.55)
            u1_r = mu1[:, None] + sd1[:, None] * torch.randn((b, m_ref, 6), device=dev); u1_r[:, :6] = eu1[:, :6]
            u2_r = mu2[:, None] + sd2[:, None] * torch.randn((b, m_ref, 6), device=dev); u2_r[:, :6] = eu2[:, :6]
            np1 = (F.one_hot(en1, num_classes=n).float().sum(dim=1) + 0.15 * ctrl) * ctrl
            np1 = np1 / np1.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            np2 = (F.one_hot(en2, num_classes=n).float().sum(dim=1) + 0.15 * ctrl) * ctrl
            np2 = np2 / np2.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            n1_r = torch.multinomial(np1, m_ref, replacement=True); n1_r[:, :6] = en1[:, :6]
            n2_r = torch.multinomial(np2, m_ref, replacement=True); n2_r[:, :6] = en2[:, :6]
            c1_r = build_action_tensor(n1_r, torch.tanh(u1_r) * act_scale[:, None], n, is_retro)
            j2, _, _ = eval_2step_seq(c1_r, n2_r, u2_r, diff=False)

            all_u1 = torch.cat([eu1, u1_r], dim=1); all_n1 = torch.cat([en1, n1_r], dim=1)
            all_u2 = torch.cat([eu2, u2_r], dim=1); all_n2 = torch.cat([en2, n2_r], dim=1)
            all_j = torch.cat([j1[row[:, None], e_idx], j2], dim=1)
            _, top6 = all_j.topk(6, dim=-1)
            gu1 = all_u1[row[:, None], top6].clone(); gn1 = all_n1[row[:, None], top6].clone()
            gu2 = all_u2[row[:, None], top6].clone(); gn2 = all_n2[row[:, None], top6].clone()

    # Round 3: Trust-Region Differentiable Graph-First Action Refinement (1-step or Joint 2-step!)
    if not do_2:
        if grad_steps > 0:
            with torch.enable_grad(), torch.backends.cudnn.flags(enabled=False):
                ua1 = gu1.detach()
                uo1 = ua1.clone().requires_grad_(True)
                opt_g = torch.optim.Adam([uo1], lr=0.055)
                for _ in range(grad_steps):
                    opt_g.zero_grad()
                    cg = build_action_tensor(gn1, torch.tanh(uo1) * act_scale[:, None], n, is_retro)
                    sg, _ = score_1step(obs_batch, cg, diff=True, lat=lat1)
                    loss_g = -(sg - 0.15 * (uo1 - ua1).square().sum(dim=-1)).sum()
                    if torch.isfinite(loss_g):
                        loss_g.backward()
                        torch.nn.utils.clip_grad_norm_([uo1], 1.5)
                        opt_g.step()
            cg_f = build_action_tensor(gn1, torch.tanh(uo1.detach()) * act_scale[:, None], n, is_retro)
        else:
            cg_f = build_action_tensor(gn1, torch.tanh(gu1) * act_scale[:, None], n, is_retro)
        with torch.no_grad():
            c_el = build_action_tensor(gn1[:, :2], torch.tanh(gu1[:, :2]) * act_scale[:, None], n, is_retro)
            pool = torch.cat([cg_f, c_el, a1_d, a_zero], dim=1)
            sf, _ = score_1step(obs_batch, pool, diff=False, lat=lat1)
            return pool[row, sf.argmax(dim=-1)]
    else:
        if grad_steps > 0:
            with torch.enable_grad(), torch.backends.cudnn.flags(enabled=False):
                ua1, ua2 = gu1.detach(), gu2.detach()
                uo1 = ua1.clone().requires_grad_(True)
                uo2 = ua2.clone().requires_grad_(True)
                opt_g = torch.optim.Adam([uo1, uo2], lr=0.055)
                for _ in range(grad_steps):
                    opt_g.zero_grad()
                    cg1 = build_action_tensor(gn1, torch.tanh(uo1) * act_scale[:, None], n, is_retro)
                    jg, _, _ = eval_2step_seq(cg1, gn2, uo2, diff=True)
                    tr = 0.16 * ((uo1 - ua1).square().sum(dim=-1) + (uo2 - ua2).square().sum(dim=-1))
                    loss_g = -(jg - tr).sum()
                    if torch.isfinite(loss_g):
                        loss_g.backward()
                        torch.nn.utils.clip_grad_norm_([uo1, uo2], 1.5)
                        opt_g.step()
            cg1_f = build_action_tensor(gn1, torch.tanh(uo1.detach()) * act_scale[:, None], n, is_retro)
            gu2_f = uo2.detach()
        else:
            cg1_f = build_action_tensor(gn1, torch.tanh(gu1) * act_scale[:, None], n, is_retro)
            gu2_f = gu2

        with torch.no_grad():
            c_el = build_action_tensor(gn1[:, :2], torch.tanh(gu1[:, :2]) * act_scale[:, None], n, is_retro)
            pool1 = torch.cat([cg1_f, c_el, a1_d, a_zero], dim=1)    # (B, 10, N, 7)
            m_f = pool1.size(1)
            s1_f, r1_f = score_1step(obs_batch, pool1, diff=False, lat=lat1)
            nxt_f = _clone_obs_with_next_traj(obs_batch, r1_f['pose_seq'], pool1)
            ctx_ef = ctx[:, None].expand(b, m_f, *ctx.shape[1:]).reshape(b * m_f, *ctx.shape[1:])
            n2_ref = torch.cat([gn2, gn2[:, :2], n2_win[:, :1], n2_win[:, -1:]], dim=1).reshape(b * m_f, 1)
            u2_ref = torch.cat([gu2_f, gu2[:, :2], u2_win[:, :1], u2_win[:, -1:]], dim=1).reshape(b * m_f, 1, 6)
            _, n2_fd, u2_fd, _, _ = policy.sample(nxt_f, abducted_ctx=ctx_ef, deterministic=True, num_samples=1)
            _, n2_fs, u2_fs, _, _ = policy.sample(nxt_f, abducted_ctx=ctx_ef, deterministic=False, num_samples=2)
            n2_p4 = torch.cat([n2_ref, n2_fd, n2_fs], dim=1)
            u2_p4 = torch.cat([u2_ref, u2_fd, u2_fs], dim=1)
            c2_p4 = build_action_tensor(n2_p4, torch.tanh(u2_p4) * nxt_f['act_scale'][:, None], n, is_retro)
            lat2_f = _expand_lat(lat_ov, m_f) if inv_2step else None
            s2_p4, r2_p4 = score_1step(nxt_f, c2_p4, diff=False, b_lcb=beta_lcb * 1.15, lat=lat2_f)
            s2_best = torch.maximum(s2_p4.max(dim=-1).values, r2_p4['util_zero']).view(b, m_f)
            jf = s1_f + gamma * s2_best
            return pool1[row, jf.argmax(dim=-1)]


# =============================================================================
# 5. CLI Runner
# =============================================================================
def run_method(method, domains, device='cuda', n_eval=32, n_iters=16, num_envs=16, seed=20261127, tag=''):
    dev = torch.device(device)
    OUT.mkdir(parents=True, exist_ok=True)
    venv = VectorControlEnv(num_envs=num_envs)
    results = {}
    t_all = time.monotonic()
    suf = f'_{tag}' if tag else ''

    # Load shared neural world model once if needed
    wm_cache = {}
    def get_wm(name):
        if name not in wm_cache:
            wm_cache[name] = NeuralSCMAdapter(name, dev)
        return wm_cache[name]

    try:
        for dom in domains:
            t0 = time.monotonic()
            if method == 'zero':
                res = evaluate_controller(
                    dom, venv, lambda obs, t: obs['x'].new_zeros((obs['x'].size(0), obs['x'].size(1), 7)),
                    dev, n_eval=n_eval,
                )
                results[dom] = res
            elif method == 'pets_mpc':
                ad = PETSAdapter(dom, dev)
                res = evaluate_controller(
                    dom, venv, lambda obs, t, a=ad: cem_plan(a, obs, iters=3, pop=24, elite=6, seed=seed + t * 97),
                    dev, n_eval=n_eval,
                )
                results[dom] = res
            elif method == 'cophynet_mpc':
                ad = CoPhyNetAdapter(dom, dev)
                res = evaluate_controller(
                    dom, venv, lambda obs, t, a=ad: cem_plan(a, obs, iters=3, pop=24, elite=6, seed=seed + t * 97),
                    dev, n_eval=n_eval,
                )
                results[dom] = res
            elif method == 'dense_mpc':
                ad = get_wm('nop_dense9-calibrated')
                res = evaluate_controller(
                    dom, venv, lambda obs, t, a=ad: cem_plan(a, obs, iters=3, pop=24, elite=6, seed=seed + t * 97),
                    dev, n_eval=n_eval,
                )
                results[dom] = res
            elif method == 'ppo':
                pol = train_standard_ppo(dom, venv, dev, n_iters=n_iters, wm_marginal=None, seed=seed)
                res = evaluate_controller(
                    dom, venv, lambda obs, t, p=pol: p.sample(obs, deterministic=True, num_samples=1)[0][:, 0],
                    dev, n_eval=n_eval,
                )
                results[dom] = res
                torch.save(pol.state_dict(), OUT / f'{method}_{dom}.pt')
            elif method == 'mbpo_ppo':
                ad = get_wm('nop_dense9-calibrated')
                pol = train_standard_ppo(dom, venv, dev, n_iters=n_iters, wm_marginal=ad, seed=seed)
                res = evaluate_controller(
                    dom, venv, lambda obs, t, p=pol: p.sample(obs, deterministic=True, num_samples=1)[0][:, 0],
                    dev, n_eval=n_eval,
                )
                results[dom] = res
                torch.save(pol.state_dict(), OUT / f'{method}_{dom}.pt')
            elif method in ('cf_cappo', 'cf_cappo_unsup', 'cf_cappo_undir', 'cf_cappo_no_frontier'):
                wm_map = {
                    'cf_cappo': 'dnop_shared9_free-calibrated',
                    'cf_cappo_unsup': 'dnop_shared9_unsup-calibrated',
                    'cf_cappo_undir': 'nop_shared9_s1-calibrated',
                    'cf_cappo_no_frontier': 'dnop_shared9_free-calibrated',
                }
                ad = get_wm(wm_map[method])
                is_ab = (method == 'cf_cappo_no_frontier')
                lam_topo = 0.0 if is_ab else 0.75
                lam_harm = 0.0 if is_ab else 0.30
                b_lcb = 0.0 if is_ab else 0.45
                path_w = 0.0 if is_ab else 0.25
                g_steps = 0 if is_ab else 6
                pol = train_cf_cappo(
                    dom, venv, ad, dev, n_iters=n_iters, k_cf=24, cf_replay_updates=7,
                    lambda_topo=lam_topo, lambda_harm=lam_harm, beta_lcb=b_lcb,
                    path_w=path_w, seed=seed,
                )
                # Evaluate BOTH pure PPO policy (0 test-time search) AND Scheme-1 Joint 2-Step Controller!
                res_pol = evaluate_controller(
                    dom, venv,
                    lambda obs, t, p=pol, a=ad: p.sample(obs, abducted_ctx=a.abduct_context(obs), deterministic=True, num_samples=1)[0][:, 0],
                    dev, n_eval=n_eval,
                )
                res_full = evaluate_controller(
                    dom, venv,
                    lambda obs, t, p=pol, a=ad: cf_cappo_select_rerank(
                        p, a, obs, t, m_policy=28, m_wide=32, m_ref=36, grad_steps=g_steps,
                        lambda_topo=0.40 * lam_topo, lambda_harm=lam_harm,
                        beta_lcb=0.60 if b_lcb > 0 else 0.0,
                    ),
                    dev, n_eval=n_eval,
                )
                results[dom] = dict(policy=res_pol, full=res_full)
                torch.save(pol.state_dict(), OUT / f'{method}{suf}_{dom}.pt')
            else:
                raise ValueError(f'Unknown method: {method}')

            dt = time.monotonic() - t0
            if method.startswith('cf_cappo'):
                rp, rf = results[dom]['policy'], results[dom]['full']
                print(
                    f'[{method+suf:22s}] {dom:13s} ({dt:5.1f}s) | '
                    f'Policy: ret={rp["mean_return"]:+.3f} aGDR={rp["agg_gdr_pct"]:+5.1f}% harm={rp["harm_rate_pct"]:4.1f}% | '
                    f'Full: ret={rf["mean_return"]:+.3f} aGDR={rf["agg_gdr_pct"]:+5.1f}% coll={rf["mean_collateral"]:.3f} harm={rf["harm_rate_pct"]:4.1f}%',
                    flush=True,
                )
            else:
                r = results[dom]
                print(
                    f'[{method+suf:22s}] {dom:13s} ({dt:5.1f}s) | '
                    f'ret={r["mean_return"]:+.3f} aGDR={r["agg_gdr_pct"]:+5.1f}% coll={r["mean_collateral"]:.3f} harm={r["harm_rate_pct"]:4.1f}%',
                    flush=True,
                )
            (OUT / f'eval_{method}{suf}.json').write_text(json.dumps(results, indent=2) + '\n')
    finally:
        venv.close()

    print(f'\n=== [{method}{suf}] ALL-{len(domains)} OOD SUMMARY ({time.monotonic()-t_all:.1f}s) ===', flush=True)
    if method.startswith('cf_cappo'):
        for sub in ('policy', 'full'):
            m_ret = np.mean([results[d][sub]['mean_return'] for d in domains])
            m_gdr = np.mean([results[d][sub]['agg_gdr_pct'] for d in domains])
            m_hrm = np.mean([results[d][sub]['harm_rate_pct'] for d in domains])
            print(f'  {method+suf}_{sub:6s} | mean_ret={m_ret:+.4f} | mean_aGDR={m_gdr:+.2f}% | mean_harm={m_hrm:.2f}%', flush=True)
    else:
        m_ret = np.mean([results[d]['mean_return'] for d in domains])
        m_gdr = np.mean([results[d]['agg_gdr_pct'] for d in domains])
        m_hrm = np.mean([results[d]['harm_rate_pct'] for d in domains])
        print(f'  {method+suf:22s} | mean_ret={m_ret:+.4f} | mean_aGDR={m_gdr:+.2f}% | mean_harm={m_hrm:.2f}%', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('method', choices=(
        'zero', 'pets_mpc', 'cophynet_mpc', 'dense_mpc', 'ppo', 'mbpo_ppo',
        'cf_cappo', 'cf_cappo_unsup', 'cf_cappo_undir', 'cf_cappo_no_frontier',
    ))
    p.add_argument('--domains', nargs='+', default=list(ALL_CTRL_DOMAINS))
    p.add_argument('--device', default='cuda')
    p.add_argument('--n-eval', type=int, default=32)
    p.add_argument('--n-iters', type=int, default=16)
    p.add_argument('--num-envs', type=int, default=16)
    p.add_argument('--seed', type=int, default=20261127)
    p.add_argument('--tag', default='')
    args = p.parse_args()
    run_method(args.method, args.domains, args.device, args.n_eval, args.n_iters, args.num_envs, args.seed, args.tag)
