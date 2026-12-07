"""Stage 48 Model-Based & Counterfactual Control Suite on ALL 4 New Benchmarks:
  - `dense_2s`           : Matched-capacity Dense-WM + 2-Step CEM
  - `cf_jepa_rr_2s`      : Exact CF-JEPA (arXiv:2611.24778) Eq. 2 additive residual reuse on Dense-WM + 2-Step CEM
  - `fork_jepa_2s`       : Exact Fork-JEPA (arXiv:2611.28350) paired fork-diff+anchor+lookback WM + 2-Step CEM
  - `egnn_2s`            : Official EGNN (vgsatorras/egnn) world model + 2-Step CEM
  - `simple_pure_whatif` : OUR 100% Unsupervised Native Directed WM (`whatif_dir_unsup`, 0 graph labels)
                           + 3-Terms-Removed `Simple Pure-Util CF-CAPPO` (ONLY 2 policy terms: Online DR-PPO +
                             Decoupled Boltzmann M-Step; ZERO topo, ZERO harm-prob, ZERO LCB, ZERO clip_anchor,
                             ZERO pathwise backprop!), evaluated at `policy`, `fast_2step`, `full`, & `full_map5`!

ALL methods run on the EXACT SAME 4 OOD transfer benchmarks (`EVAL_SEED_BASE = 950000`, `n_eval = 32` OOD eps/dom),
and `simple_pure_whatif` uses the EXACT same 256-episode real training budget (`16 iters x 16 envs`).
"""
import argparse
import json
import math
import os
import time

os.environ.setdefault('MUJOCO_GL', 'egl')

import numpy as np
import torch
from torch.nn import functional as F

from whatif.cf_control.cappo_v7 import CausalGraphActorCritic, abduct_graph_ctx
from whatif.cf_control.policy import build_action_tensor
from whatif.cf_control.sim_bridge import make_wm_query, pack_obs_batch, universal_utility_torch
from whatif.cf_control.stage42_experiments import _action_norm_sq
from whatif.cf_control.train_and_eval import _clone_obs_with_next_traj, _collate_obs_list, _unbatch_obs
from whatif.effects.collect import ROOT
from whatif.neural_scm.model import extract_generic, valid_pair_mask
from .control_official_baselines import EVAL_SEED_BASE, OUT_S48, TRAIN_SEED_BASE
from .envs import NEW4_DOMAINS, NEW4_HORIZON, make_stage48_env
from .train_wms_and_r2 import _align_uniform_timing, build_s48_model


class Stage48VectorEnv:
    """Fast direct in-process vectorized pool of Stage 48 MuJoCo / TwoRoom environments (no IPC overhead!)."""

    def __init__(self, domain, num_envs=16):
        self.domain = domain
        self.num_envs = int(num_envs)
        self.envs = [make_stage48_env(domain) for _ in range(self.num_envs)]

    def reset_batch(self, split, seeds):
        return [self.envs[i].reset(split=split, seed=int(seeds[i])) for i in range(len(seeds))]

    def step_batch(self, actions_np):
        return [self.envs[i].step(actions_np[i]) for i in range(len(actions_np))]

    def close(self):
        for e in self.envs:
            e.close()


class Stage48WMAdapter:
    """Unified adapter for Stage 48 trained world models (Dense, CF-JEPA-RR, Fork-JEPA, EGNN, WhatIf Dir)."""

    def __init__(self, model_kind, ckpt_path, device, cf_jepa_rr=False):
        self.model_kind = model_kind
        self.device = device
        self.cf_jepa_rr = bool(cf_jepa_rr)
        self.model = build_s48_model(model_kind, device)
        self.model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)['model'])
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.is_egnn = (model_kind in ('official_egnn', 'dense_trans', 'fork_jepa_trans'))
        self.is_trans = (model_kind in ('dense_trans', 'fork_jepa_trans'))
        self.uniform_timing = (model_kind in ('whatif_dir_pearl', 'whatif_dir_pearl_fast'))
        self.core_model = self.model.backbone if model_kind == 'fork_jepa' else self.model

    def _query(self, obs_batch, actions):
        d = make_wm_query(obs_batch, actions)
        return _align_uniform_timing(d) if self.uniform_timing else d

    def abduct_ctx(self, obs_batch):
        """Amortized closed-loop abduction context matching adapter's exact timing alignment."""
        _, ctx, p_g = self.abduct_map_latent(obs_batch, map_steps=0)
        return ctx, p_g

    def abduct_map_latent(self, obs_batch, map_steps=8, lr=0.08, reg_alpha=0.05, reg_u=0.05):
        """Closed-loop test-time Pearl MAP abduction on live factual trajectory `obs_batch['fact']`."""
        b, n = obs_batch['x'].shape[:2]
        dummy_a = obs_batch['x'].new_zeros((b, 1, n, 7))
        d = self._query(obs_batch, dummy_a)
        g = extract_generic(d, self.core_model.attr_dim)
        if hasattr(self.core_model, 'abduct_map_joint'):
            lat_star, facts0, _ = self.core_model.abduct_map_joint(d, steps=map_steps)
            alpha_star, u_star = lat_star[0], lat_star[1]
            with torch.no_grad():
                m_star = alpha_star.softmax(dim=-1) @ self.core_model.abduction.mechanisms
                pm = valid_pair_mask(g['valid'])
                p_g = facts0['graph'].sigmoid() * pm
                out_d = p_g.sum(dim=-1, keepdim=True) / pm.sum(dim=-1, keepdim=True).clamp_min(1.0)
                in_d = p_g.sum(dim=-2, keepdim=True).transpose(-1, -2) / pm.sum(dim=-2, keepdim=True).transpose(-1, -2).clamp_min(1.0)
                ctx = torch.cat([m_star, u_star, out_d, in_d], dim=-1)
            return lat_star, ctx, p_g
        with torch.no_grad():
            facts0 = self.core_model._abduct(g, d, soft=0.0)
        alpha0, u0 = facts0['alpha'].detach(), facts0['u'].detach()

        if map_steps > 0 and getattr(self.core_model, 'use_abduct', False):
            with torch.enable_grad(), torch.backends.cudnn.flags(enabled=False):
                alpha_opt = alpha0.clone().requires_grad_(True)
                u_opt = u0.clone().requires_grad_(True)
                fa_act = g['fa'][:, None]
                fa_rst = g['x'].new_zeros((b, 1, n, self.core_model.state_dim))
                true_fact = g['fact'][:, 1:]
                vm = g['valid'][:, None, :, None]
                f_sc = ((true_fact - g['fact'][:, 0:1]).square() * vm).sum(dim=(1, 2, 3))
                f_sc = (f_sc / (vm.sum(dim=(1, 2, 3)) * self.core_model.state_dim).clamp_min(1.0)).sqrt().clamp_min(0.15)
                inv_s2 = (1.0 / f_sc.square())[:, None, None, None]
                opt = torch.optim.Adam([alpha_opt, u_opt], lr=lr)
                for _ in range(map_steps):
                    opt.zero_grad()
                    probs = alpha_opt.softmax(dim=-1)
                    m_cur = probs @ self.core_model.abduction.mechanisms
                    f_cur = dict(facts0, alpha=alpha_opt, probs=probs, m=m_cur, u=u_opt)
                    f_out = self.core_model._rollout(
                        g, d, f_cur, fa_act, fa_rst, ref_slot=0, keep=None, soft=0.0,
                        x_start=g['fact'][:, 0], widths_override=d['widths'], nominal_override=d['widths'],
                        is_factual_pass=True,
                    )
                    rec = ((f_out['pose'][:, 0] - true_fact).square() * inv_s2 * vm).sum() / (vm.sum() * self.core_model.state_dim).clamp_min(1.0)
                    prior = 0.5 * reg_alpha * (alpha_opt - alpha0).square().mean() + 0.5 * reg_u * (u_opt - u0).square().mean()
                    loss_m = rec + prior
                    if torch.isfinite(loss_m):
                        loss_m.backward()
                        torch.nn.utils.clip_grad_norm_([alpha_opt, u_opt], 2.0)
                        opt.step()
            alpha_star, u_star = alpha_opt.detach(), u_opt.detach()
        else:
            alpha_star, u_star = alpha0, u0

        with torch.no_grad():
            m_star = alpha_star.softmax(dim=-1) @ self.core_model.abduction.mechanisms
            pm = valid_pair_mask(g['valid'])
            p_g = facts0['graph'].sigmoid() * pm
            out_d = p_g.sum(dim=-1, keepdim=True) / pm.sum(dim=-1, keepdim=True).clamp_min(1.0)
            in_d = p_g.sum(dim=-2, keepdim=True).transpose(-1, -2) / pm.sum(dim=-2, keepdim=True).transpose(-1, -2).clamp_min(1.0)
            ctx = torch.cat([m_star, u_star, out_d, in_d], dim=-1)
        return (alpha_star, u_star), ctx, p_g

    def _eval_impl(self, obs_batch, actions, latent_override=None):
        b, k, n, _ = actions.shape
        zero_a = actions.new_zeros((b, 1, n, 7))
        all_a = torch.cat([actions, zero_a], dim=1)
        d = self._query(obs_batch, all_a)
        if self.is_egnn:
            o = self.model(d)
        elif latent_override is not None:
            o = self.core_model(d, soft=0.0, latent_override=latent_override)
        else:
            o = self.core_model(d, soft=0.0)

        pose_seq = o['pose'][:, :k]
        pose_all = o['pose'][:, :, -1]

        if self.cf_jepa_rr:
            # Exact CF-JEPA Eq. 2 closed-loop additive residual reuse from live factual transition!
            g = extract_generic(d, self.core_model.attr_dim)
            valid = g['valid'][:, :, None]
            if self.is_trans:
                d_fact = dict(d, x=g['fact'][:, 0], a=g['fa'][:, None], reset=g['x'].new_zeros((b, 1, n, 9)))
                f_pose_end = self.model(d_fact)['pose'][:, 0, -1]
            else:
                facts0 = self.core_model._abduct(g, d, soft=0.0)
                fa_act = g['fa'][:, None]
                fa_rst = g['x'].new_zeros((b, 1, n, self.core_model.state_dim))
                f_out = self.core_model._rollout(
                    g, d, facts0, fa_act, fa_rst, ref_slot=0, keep=None, soft=0.0,
                    x_start=g['fact'][:, 0], widths_override=d['widths'], nominal_override=d['widths'],
                    is_factual_pass=True,
                )
                f_pose_end = f_out['pose'][:, 0, -1]
            delta_res = (g['fact'][:, -1] - f_pose_end) * valid
            pose_all = pose_all + delta_res[:, None, :, :]
            t_frac = torch.linspace(0.2, 1.0, pose_seq.size(2), device=actions.device)[None, None, :, None, None]
            pose_seq = pose_seq + t_frac * delta_res[:, None, None, :, :]

        util_all, _, d_next_all, _ = universal_utility_torch(obs_batch, pose_all)
        return dict(
            util=util_all[:, :k],
            util_zero=util_all[:, k],
            d_next=d_next_all[:, :k],
            pose_end=pose_all[:, :k],
            pose_seq=pose_seq,
        )

    @torch.no_grad()
    def evaluate_candidates(self, obs_batch, actions, latent_override=None):
        return self._eval_impl(obs_batch, actions, latent_override=latent_override)

    def evaluate_candidates_diff(self, obs_batch, actions, latent_override=None):
        return self._eval_impl(obs_batch, actions, latent_override=latent_override)


@torch.no_grad()
def evaluate_s48_controller(domain, venv, select_fn, dev, n_eval=32, eval_seed_base=EVAL_SEED_BASE):
    bs = venv.num_envs
    n_batches = math.ceil(n_eval / bs)
    h = NEW4_HORIZON[domain]
    rets, gdrs, colls, harms, init_ds, final_ds = [], [], [], [], [], []
    for bi in range(n_batches):
        lo = bi * bs
        hi = min(n_eval, lo + bs)
        seeds = [eval_seed_base + s for s in range(lo, hi)]
        obs_list = venv.reset_batch('transfer', seeds)
        ep_ret = np.zeros(len(seeds), dtype=np.float64)
        ep_coll = np.zeros(len(seeds), dtype=np.float64)
        last_infos = None
        for t in range(h):
            obs_b = pack_obs_batch(obs_list, dev)
            act = select_fn(obs_b, t)
            step_res = venv.step_batch(act.detach().cpu().numpy())
            obs_list = [r[0] for r in step_res]
            ep_ret += np.array([r[1] for r in step_res], dtype=np.float64)
            ep_coll += np.array([r[3]['collateral'] for r in step_res], dtype=np.float64)
            last_infos = [r[3] for r in step_res]
        for i, inf in enumerate(last_infos):
            rets.append(round(float(ep_ret[i]), 5))
            gdrs.append(round(float(inf['gdr_pct']), 3))
            colls.append(round(float(ep_coll[i]), 5))
            harms.append(float(inf['harm']))
            init_ds.append(float(inf['init_dist']))
            final_ds.append(float(inf['dist_next']))
    mi, mf = float(np.mean(init_ds)), float(np.mean(final_ds))
    return dict(
        n_eval=len(rets),
        mean_return=round(float(np.mean(rets)), 4),
        std_return=round(float(np.std(rets)), 4),
        agg_gdr_pct=round(100.0 * (mi - mf) / max(mi, 1e-4), 2),
        mean_collateral=round(float(np.mean(colls)), 4),
        harm_rate_pct=round(100.0 * float(np.mean(harms)), 2),
        mean_init_dist=round(mi, 4),
        mean_final_dist=round(mf, 4),
    )


@torch.no_grad()
def cem_plan_2step_s48(adapter, obs_batch, step_idx, pop=48, m_ref=36, elite=8, gamma=0.92, seed=0):
    """Exact matched-budget 2-step CEM planner used identically for Dense-2S, CF-JEPA-RR-2S, Fork-JEPA-2S, EGNN-2S."""
    h = NEW4_HORIZON[obs_batch['domain']]
    b, n = obs_batch['x'].shape[:2]
    dev = obs_batch['x'].device
    row = torch.arange(b, device=dev)
    ctrl = obs_batch['ctrl_mask']
    act_scale = obs_batch['act_scale']
    np_p = ctrl / ctrl.sum(dim=-1, keepdim=True).clamp_min(1.0)
    a_zero = obs_batch['x'].new_zeros((b, 1, n, 7))
    gen = torch.Generator(device=dev); gen.manual_seed(seed)
    do_2 = (step_idx + 1 < h)

    n1 = torch.multinomial(np_p, pop, replacement=True, generator=gen)
    u1 = 0.72 * torch.randn((b, pop, 6), device=dev, generator=gen)
    c1 = torch.cat([build_action_tensor(n1, torch.tanh(u1) * act_scale[:, None], n, False), a_zero], dim=1)

    if not do_2:
        s1 = adapter.evaluate_candidates(obs_batch, c1)['util']
        _, ei = s1[:, :pop].topk(elite, dim=-1)
        eu, en = u1[row[:, None], ei], n1[row[:, None], ei]
        mu, sd = eu.mean(1), eu.std(1, unbiased=False).clamp(0.10, 0.58)
        u_r = mu[:, None] + sd[:, None] * torch.randn((b, m_ref, 6), device=dev, generator=gen); u_r[:, :4] = eu[:, :4]
        n_r = torch.multinomial(np_p, m_ref, replacement=True, generator=gen); n_r[:, :4] = en[:, :4]
        c_r = torch.cat([build_action_tensor(n_r, torch.tanh(u_r) * act_scale[:, None], n, False), a_zero], dim=1)
        s_r = adapter.evaluate_candidates(obs_batch, c_r)['util']
        all_c, all_s = torch.cat([c1, c_r], dim=1), torch.cat([s1, s_r], dim=1)
        return all_c[row, all_s.argmax(dim=-1)]

    def eval_2(c_first, n_sec, u_sec):
        m = c_first.size(1)
        r1 = adapter.evaluate_candidates(obs_batch, c_first)
        nxt = _clone_obs_with_next_traj(obs_batch, r1['pose_seq'], c_first)
        c2 = build_action_tensor(n_sec.reshape(b * m, 1), (torch.tanh(u_sec) * act_scale[:, None]).reshape(b * m, 1, 6), n, False)
        r2 = adapter.evaluate_candidates(nxt, c2)
        s2_best = torch.maximum(r2['util'][:, 0], r2['util_zero']).view(b, m)
        return r1['util'] + gamma * s2_best

    n2_init = torch.multinomial(np_p, pop + 1, replacement=True, generator=gen)
    u2_init = 0.72 * torch.randn((b, pop + 1, 6), device=dev, generator=gen)
    j1 = eval_2(c1, n2_init, u2_init)
    _, ei = j1[:, :pop].topk(elite, dim=-1)
    eu1, en1 = u1[row[:, None], ei], n1[row[:, None], ei]
    eu2, en2 = u2_init[row[:, None], ei], n2_init[row[:, None], ei]
    mu1, sd1 = eu1.mean(1), eu1.std(1, unbiased=False).clamp(0.10, 0.58)
    mu2, sd2 = eu2.mean(1), eu2.std(1, unbiased=False).clamp(0.10, 0.58)
    u1_r = mu1[:, None] + sd1[:, None] * torch.randn((b, m_ref, 6), device=dev, generator=gen); u1_r[:, :4] = eu1[:, :4]
    u2_r = mu2[:, None] + sd2[:, None] * torch.randn((b, m_ref, 6), device=dev, generator=gen); u2_r[:, :4] = eu2[:, :4]
    n1_r = torch.multinomial(np_p, m_ref, replacement=True, generator=gen); n1_r[:, :4] = en1[:, :4]
    n2_r = torch.multinomial(np_p, m_ref, replacement=True, generator=gen); n2_r[:, :4] = en2[:, :4]
    c1_r = build_action_tensor(n1_r, torch.tanh(u1_r) * act_scale[:, None], n, False)
    j2 = eval_2(c1_r, n2_r, u2_r)
    all_c = torch.cat([c1, c1_r], dim=1)
    all_j = torch.cat([j1, j2], dim=1)
    return all_c[row, all_j.argmax(dim=-1)]


# =============================================================================
# Simple Pure-Util CF-CAPPO (3 Terms Removed: NO topo, NO harm, NO LCB, NO clip_anchor, NO pathwise!)
# =============================================================================
def _dim_action_norm_sq(obs_b, acts):
    """Dimension-invariant quadratic LQR control effort: ||(a / act_scale) * mask||^2 / d_act."""
    sc = obs_b['act_scale'][:, None, None]
    mask = (sc > 0.05).to(acts.dtype)
    da = mask.sum(dim=-1).clamp_min(1.0)
    sq = ((acts[..., 1:7] / sc.clamp_min(0.1)) * mask).square().sum(dim=-1) / da
    return sq.sum(dim=-1)


def train_simple_pure_util_s48(domain, venv, ad, dev, n_iters=16, replay_updates=20, seed=20261127,
                               energy_w=0.55, beta_v=0.50):
    """Exact 3-terms-removed Simple 2-Term CF-CAPPO (`simple_pure_util`):
      - ONLY 2 policy loss terms: Online DR-PPO + Decoupled Factorized Boltzmann CF M-Step
      - Pure-real-return critic V_phi(s) trained strictly on true episode returns G_t with
        Bellman 2-step terminal bootstrap gamma^2 * beta_v * V_phi(s_{t+2})
      - ZERO lam_topo, ZERO lam_harm, ZERO b_lcb, ZERO clip_anchor, ZERO world-model pathwise backprop!
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    policy = CausalGraphActorCritic(hidden=160, ctx_dim=18, layers=3, use_graph_attn=True, use_abstain=True).to(dev)
    opt = torch.optim.AdamW(policy.parameters(), lr=8e-4, weight_decay=1e-4, eps=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_iters), eta_min=1.2e-4)

    gamma = 0.92
    k_on, k_wide = 12, 12
    tau_boltz = 0.20
    bs = venv.num_envs
    h = NEW4_HORIZON[domain]
    replay_obs, replay_ctx, replay_dp, replay_g = [], [], [], []

    @torch.no_grad()
    def _eval_q_k(obs_b, ctx_b, dp_b, acts_k, do_2, use_v=False):
        b_sz, m_k = acts_k.shape[:2]
        wm_r = ad.evaluate_candidates(obs_b, acts_k)
        is_nz = (acts_k[..., 0].sum(dim=-1) > 0.5).to(wm_r['util'].dtype)
        q1 = wm_r['util'] - energy_w * _dim_action_norm_sq(obs_b, acts_k) * is_nz
        q_zero = wm_r['util_zero'][:, None]
        if do_2:
            nxt = _clone_obs_with_next_traj(obs_b, wm_r['pose_seq'], acts_k)
            ctx_e = ctx_b[:, None].expand(b_sz, m_k, *ctx_b.shape[1:]).reshape(b_sz * m_k, *ctx_b.shape[1:])
            dp_e = dp_b[:, None].expand(b_sz, m_k, *dp_b.shape[1:]).reshape(b_sz * m_k, *dp_b.shape[1:])
            a2, _, _, _, _ = policy.sample(nxt, ctx_e, dp_e, deterministic=True, num_samples=1)
            wm_2 = ad.evaluate_candidates(nxt, a2)
            is_nz2 = (a2[..., 0].sum(dim=-1) > 0.5).to(wm_2['util'].dtype)
            q2_a = wm_2['util'][:, 0] - energy_w * _dim_action_norm_sq(nxt, a2)[:, 0] * is_nz2[:, 0]
            q2_best = torch.maximum(q2_a, wm_2['util_zero']).view(b_sz, m_k).clamp(-1.5, 2.5)
            if use_v and beta_v > 0.0:
                nxt2 = _clone_obs_with_next_traj(nxt, wm_2['pose_seq'], a2)
                _, _, _, _, v2 = policy.sample(nxt2, ctx_e, dp_e, deterministic=True, num_samples=1)
                q2_best = q2_best + gamma * beta_v * v2.view(b_sz, m_k).clamp(-1.5, 1.5)
            return q1 + gamma * q2_best, q_zero + gamma * q_zero.clamp_min(0.0)
        return q1, q_zero

    for it in range(n_iters):
        seeds = [TRAIN_SEED_BASE + it * bs + i for i in range(bs)]
        obs_list = venv.reset_batch('train', seeds)
        do_2_now = (it >= 1)
        use_v_now = (it >= 4) and (beta_v > 0.0)
        step_records, real_rews, real_dones = [], [], []
        for t in range(h):
            obs_b = pack_obs_batch(obs_list, dev)
            with torch.no_grad():
                ctx, dir_p = ad.abduct_ctx(obs_b)
                act_all, n_all, u_all, lp_all, _ = policy.sample(obs_b, ctx, dir_p, num_samples=1 + k_on)

            step_res = venv.step_batch(act_all[:, 0].cpu().numpy())
            r_real = torch.tensor([r[1] for r in step_res], device=dev, dtype=torch.float32)
            done = torch.tensor([float(r[2]) for r in step_res], device=dev, dtype=torch.float32)
            q_hat, q_zref = _eval_q_k(obs_b, ctx, dir_p, act_all, do_2=(do_2_now and t + 1 < h), use_v=(use_v_now and t + 2 < h))
            step_records.append(dict(obs=obs_b, ctx=ctx, dir_p=dir_p, n_all=n_all, u_all=u_all, lp_all=lp_all, q_hat=q_hat, q_zref=q_zref))
            real_rews.append(r_real); real_dones.append(done)
            obs_list = [r[0] for r in step_res]

        with torch.no_grad():
            g_reals = [None] * h
            ret = torch.zeros(bs, device=dev)
            for t in reversed(range(h)):
                ret = real_rews[t] + gamma * ret * (1.0 - real_dones[t])
                g_reals[t] = ret
        for t, rec in enumerate(step_records):
            q_hat, q_zref = rec['q_hat'], rec['q_zref']
            m_tot = q_hat.size(1)
            q_loo = (q_hat.sum(dim=-1, keepdim=True) - q_hat) / max(1, m_tot - 1)
            adv_val = q_hat - torch.maximum(q_loo, q_zref)
            adv_val[:, 0] = adv_val[:, 0] + (g_reals[t] - q_hat[:, 0]).clamp(-2.5, 2.5)
            rec['adv'] = (adv_val / adv_val.std(dim=-1, keepdim=True).clamp_min(0.05)).clamp(-4.0, 4.0).detach()
            # Strictly ground critic V_phi(s) in TRUE multi-step episode returns G_t!
            rec['v_target'] = g_reals[t].detach()
            replay_obs.extend(_unbatch_obs(rec['obs']))
            replay_ctx.extend([rec['ctx'][i].detach().cpu() for i in range(bs)])
            replay_dp.extend([rec['dir_p'][i].detach().cpu() for i in range(bs)])
            replay_g.extend([float(g_reals[t][i].item()) for i in range(bs)])

        # Term 1: Online Real-Feedback DR-PPO
        for _ep in range(3):
            total_loss = 0.0
            for rec in step_records:
                lp_new, ent, val_new = policy.evaluate_actions(rec['obs'], rec['n_all'], rec['u_all'], rec['ctx'], rec['dir_p'])
                ratio = (lp_new - rec['lp_all']).exp()
                adv = rec['adv']
                surr = torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
                p_loss = -surr[:, 0].mean() - 1.2 * surr[:, 1:].mean()
                v_loss = F.smooth_l1_loss(val_new, rec['v_target'])
                total_loss = total_loss + (p_loss + 0.55 * v_loss - 0.005 * ent.mean()) / h
            opt.zero_grad(); total_loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0); opt.step()

        if len(replay_obs) > 1024:
            replay_obs = replay_obs[-1024:]
            replay_ctx = replay_ctx[-1024:]
            replay_dp = replay_dp[-1024:]
            replay_g = replay_g[-1024:]

        # Term 2: Replay Decoupled Boltzmann CF M-Step (NO clip_anchor, NO pathwise, critic grounded in real_G!)
        for _u in range(replay_updates):
            mb_sz = min(16, len(replay_obs))
            idx = np.random.choice(len(replay_obs), size=mb_sz, replace=False)
            mb = _collate_obs_list(replay_obs, idx, dev)
            mb_ctx = torch.stack([replay_ctx[i] for i in idx], dim=0).to(dev)
            mb_dp = torch.stack([replay_dp[i] for i in idx], dim=0).to(dev)
            mb_g = torch.tensor([replay_g[i] for i in idx], device=dev, dtype=torch.float32)
            n = mb['x'].size(1)
            with torch.no_grad():
                a_on, n_on, u_on, _, _ = policy.sample(mb, mb_ctx, mb_dp, num_samples=k_on)
                np_p = mb['ctrl_mask'] / mb['ctrl_mask'].sum(dim=-1, keepdim=True).clamp_min(1.0)
                n_w = torch.multinomial(np_p, k_wide, replacement=True)
                u_w = 0.85 * torch.randn((mb_sz, k_wide, 6), device=dev)
                a_w = build_action_tensor(n_w, torch.tanh(u_w) * mb['act_scale'][:, None], n, False)
                n_abs = torch.full((mb_sz, 1), n, device=dev, dtype=torch.long)
                u_abs = torch.zeros((mb_sz, 1, 6), device=dev)
                a_abs = mb['x'].new_zeros((mb_sz, 1, n, 7))
                a_mix = torch.cat([a_on, a_w, a_abs], dim=1)
                n_mix = torch.cat([n_on, n_w, n_abs], dim=1)
                u_mix = torch.cat([u_on, u_w, u_abs], dim=1)
                q_mix, _ = _eval_q_k(mb, mb_ctx, mb_dp, a_mix, do_2=do_2_now, use_v=use_v_now)
                q_zref = q_mix[:, -1:]
                m_all = q_mix.size(1)
                q_loo_m = (q_mix.sum(dim=-1, keepdim=True) - q_mix) / max(1, m_all - 1)
                adv_m = q_mix - torch.maximum(q_loo_m, q_zref)
                adv_norm = (adv_m / adv_m.std(dim=-1, keepdim=True).clamp_min(0.06)).clamp(-4.0, 4.0)
                w_boltz = (adv_norm / tau_boltz).softmax(dim=-1)
                n_act_m = k_on + k_wide
                w_boltz_act = (adv_norm[:, :n_act_m] / tau_boltz).softmax(dim=-1)
            for _ep in range(2):
                lp_node, lp_cont, ent, val_new = policy.evaluate_actions_split(mb, n_mix, u_mix, mb_ctx, mb_dp)
                l_b = -(w_boltz * lp_node).sum(dim=-1).mean() - (w_boltz_act * lp_cont[:, :n_act_m]).sum(dim=-1).mean()
                loss = l_b + 0.35 * F.smooth_l1_loss(val_new, mb_g) - 0.004 * ent.mean()
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0); opt.step()
        sched.step()
    policy.eval()
    return policy


def simple_pure_select(policy, ad, obs_batch, step_idx, mode='full', map_steps=0, gamma=0.92,
                       energy_w=0.55, beta_v=0.50, w_rob=0.0, delta_iso=1.1):
    """Pure-utility planner (ZERO topo, ZERO harm-prob, ZERO LCB) with:
      - Dimension-invariant LQR quadratic effort regularization (`energy_w`)
      - Bellman terminal value bootstrap `gamma^2 * beta_v * V_phi(s_{t+2})`
      - Fair apples-to-apples step-2 evaluation for `a_zero` vs active interventions
      - Pure Geometric Angular-Surprise Sim(3) Pearl MAP (`map_steps`)
      - Optional Sim(3) Mechanism-Posterior Robustness (`w_rob > 0`)
    """
    b, n = obs_batch['x'].shape[:2]
    dev = obs_batch['x'].device
    h = NEW4_HORIZON[obs_batch['domain']]
    row = torch.arange(b, device=dev)
    ctrl = obs_batch['ctrl_mask']
    act_scale = obs_batch['act_scale']
    a_zero = obs_batch['x'].new_zeros((b, 1, n, 7))
    do_2 = (step_idx + 1 < h)
    do_v = (step_idx + 2 < h) and (beta_v > 0.0)

    if map_steps > 0:
        lat_ov, ctx, dir_p = ad.abduct_map_latent(obs_batch, map_steps=map_steps)
    else:
        lat_ov = None
        ctx, dir_p = ad.abduct_ctx(obs_batch)

    if mode == 'policy':
        with torch.no_grad():
            return policy.sample(obs_batch, ctx, dir_p, deterministic=True, num_samples=1)[0][:, 0]

    lat_plus = None
    if w_rob > 0.0 and lat_ov is not None and len(lat_ov) == 3:
        s_plus = lat_ov[2].clone()
        s_plus[..., 4] = s_plus[..., 4] + delta_iso
        s_plus[..., 5] = s_plus[..., 5] + delta_iso
        lat_plus = (lat_ov[0], lat_ov[1], s_plus)

    def _exp_t(t, m):
        return t[:, None].expand(b, m, *t.shape[1:]).reshape(b * m, *t.shape[1:])

    def _expand_lat(lat, m):
        if lat is None:
            return None
        return tuple(_exp_t(t, m) for t in lat)

    def score_1(o_b, c_acts, diff=False, lat=lat_ov):
        res = ad.evaluate_candidates_diff(o_b, c_acts, latent_override=lat) if diff else ad.evaluate_candidates(o_b, c_acts, latent_override=lat)
        is_nz = (c_acts[..., 0].sum(dim=-1) > 0.5).to(res['util'].dtype)
        sc = res['util'] - energy_w * _dim_action_norm_sq(o_b, c_acts) * is_nz
        return sc, res

    def _v_term(nxt1, pose2, c2_act, m_k):
        """Bellman terminal real-return critic V_phi(s_{t+2}) without extra WM calls."""
        nxt2 = _clone_obs_with_next_traj(nxt1, pose2, c2_act)
        _, _, _, _, v2 = policy.sample(nxt2, _exp_t(ctx, m_k), _exp_t(dir_p, m_k), deterministic=True, num_samples=1)
        return v2.view(b, m_k).clamp(-2.0, 2.0)

    def _eval_2_nom(c1_in, n2_in, u2_in, lat=lat_ov, diff=False):
        m_k = c1_in.size(1)
        s1, r1 = score_1(obs_batch, c1_in, diff=diff, lat=lat)
        if not do_2:
            return s1
        nxt = _clone_obs_with_next_traj(obs_batch, r1['pose_seq'], c1_in)
        c2 = build_action_tensor(n2_in.reshape(b * m_k, 1), (torch.tanh(u2_in) * act_scale[:, None]).reshape(b * m_k, 1, 6), n, False)
        c2_z = c2.new_zeros((b * m_k, 1, n, 7))
        c2_pair = torch.cat([c2, c2_z], dim=1)
        s2_pair, r2_pair = score_1(nxt, c2_pair, diff=diff, lat=_expand_lat(lat, m_k))
        s2_a, s2_z = s2_pair[:, 0], s2_pair[:, 1]
        s2_best = torch.maximum(s2_a, s2_z).view(b, m_k)
        if do_v and not diff:
            pick_a = (s2_a >= s2_z)
            p2 = torch.where(pick_a[:, None, None, None], r2_pair['pose_seq'][:, 0], r2_pair['pose_seq'][:, 1])[:, None]
            a2 = torch.where(pick_a[:, None, None], c2[:, 0], c2_z[:, 0])[:, None]
            s2_best = s2_best + gamma * beta_v * _v_term(nxt, p2, a2, m_k)
        return s1 + gamma * s2_best

    def _eval_2_rob(c1_in, n2_in, u2_in):
        j_nom = _eval_2_nom(c1_in, n2_in, u2_in, lat=lat_ov, diff=False)
        if lat_plus is None:
            return j_nom
        j_rob = _eval_2_nom(c1_in, n2_in, u2_in, lat=lat_plus, diff=False)
        return (1.0 - w_rob) * j_nom + w_rob * torch.minimum(j_nom, j_rob)

    if mode == 'fast_2step':
        with torch.no_grad():
            a1_d, _, _, _, _ = policy.sample(obs_batch, ctx, dir_p, deterministic=True, num_samples=1, allow_abstain=False)
            a1_s, _, _, _, _ = policy.sample(obs_batch, ctx, dir_p, deterministic=False, num_samples=15, allow_abstain=False)
            np_p = ctrl / ctrl.sum(dim=-1, keepdim=True).clamp_min(1.0)
            n1_w = torch.multinomial(np_p, 16, replacement=True)
            u1_w = 0.68 * torch.randn((b, 16, 6), device=dev)
            a1_w = build_action_tensor(n1_w, torch.tanh(u1_w) * act_scale[:, None], n, False)
            c1 = torch.cat([a1_d, a1_s, a1_w, a_zero], dim=1)
            s1, r1 = score_1(obs_batch, c1, diff=False)
            if not do_2:
                return c1[row, s1.argmax(dim=-1)]
            m_nz = c1.size(1) - 1
            _, top_i = s1[:, :m_nz].topk(7, dim=-1)
            sel_i = torch.cat([top_i, torch.full((b, 1), m_nz, device=dev, dtype=torch.long)], dim=1)
            m2 = sel_i.size(1)
            c1_sub = c1[row[:, None], sel_i]; s1_sub = s1[row[:, None], sel_i]
            nxt = _clone_obs_with_next_traj(obs_batch, r1['pose_seq'][row[:, None], sel_i], c1_sub)
            ctx_e, dp_e = _exp_t(ctx, m2), _exp_t(dir_p, m2)
            a2_d, _, _, _, _ = policy.sample(nxt, ctx_e, dp_e, deterministic=True, num_samples=1, allow_abstain=False)
            a2_s, _, _, _, _ = policy.sample(nxt, ctx_e, dp_e, deterministic=False, num_samples=1, allow_abstain=False)
            c2_all = torch.cat([a2_d, a2_s, c1.new_zeros((b * m2, 1, n, 7))], dim=1)
            s2, r2 = score_1(nxt, c2_all, diff=False, lat=_expand_lat(lat_ov, m2))
            best2_i = s2.argmax(dim=-1)
            bm_r = torch.arange(b * m2, device=dev)
            s2_best = s2[bm_r, best2_i].view(b, m2)
            if do_v:
                s2_best = s2_best + gamma * beta_v * _v_term(nxt, r2['pose_seq'][bm_r, best2_i][:, None], c2_all[bm_r, best2_i][:, None], m2)
            return c1_sub[row, (s1_sub + gamma * s2_best).argmax(dim=-1)]

    # Full 2-step differentiable graph-first refinement (exact pure-utility version + fair zero + V_phi bootstrap!)
    m_policy, m_wide, m_ref, grad_steps = 28, 32, 36, 6
    m_nz = m_policy + m_wide
    with torch.no_grad():
        a1_d, n1_d, u1_d, _, _ = policy.sample(obs_batch, ctx, dir_p, deterministic=True, num_samples=1, allow_abstain=False)
        a1_s, n1_s, u1_s, _, _ = policy.sample(obs_batch, ctx, dir_p, deterministic=False, num_samples=m_policy - 1, allow_abstain=False)
        np_p = ctrl / ctrl.sum(dim=-1, keepdim=True).clamp_min(1.0)
        n1_w = torch.multinomial(np_p, m_wide, replacement=True)
        u1_w = 0.68 * torch.randn((b, m_wide, 6), device=dev)
        a1_w = build_action_tensor(n1_w, torch.tanh(u1_w) * act_scale[:, None], n, False)
        c1 = torch.cat([a1_d, a1_s, a1_w, a_zero], dim=1)
        n1_all = torch.cat([n1_d, n1_s, n1_w], dim=1)
        u1_all = torch.cat([u1_d, u1_s, u1_w], dim=1)

        if not do_2:
            s1, _ = score_1(obs_batch, c1, diff=False)
            _, ei = s1[:, :m_nz].topk(10, dim=-1)
            eu1, en1 = u1_all[row[:, None], ei], n1_all[row[:, None], ei]
            mu1, sd1 = eu1.mean(1), eu1.std(1, unbiased=False).clamp(0.10, 0.58)
            u1_r = mu1[:, None] + sd1[:, None] * torch.randn((b, m_ref, 6), device=dev); u1_r[:, :6] = eu1[:, :6]
            n1_r = torch.multinomial(np_p, m_ref, replacement=True); n1_r[:, :6] = en1[:, :6]
            c1_r = build_action_tensor(n1_r, torch.tanh(u1_r) * act_scale[:, None], n, False)
            s1_r, _ = score_1(obs_batch, c1_r, diff=False)
            all_u1, all_n1 = torch.cat([eu1, u1_r], dim=1), torch.cat([en1, n1_r], dim=1)
            all_s1 = torch.cat([s1[row[:, None], ei], s1_r], dim=1)
            _, top6 = all_s1.topk(6, dim=-1)
            gu1, gn1 = all_u1[row[:, None], top6].clone(), all_n1[row[:, None], top6].clone()
        else:
            s1_r1, r1_r1 = score_1(obs_batch, c1, diff=False)
            m_tot = m_nz + 1
            nxt1 = _clone_obs_with_next_traj(obs_batch, r1_r1['pose_seq'], c1)
            ctx_e, dp_e = _exp_t(ctx, m_tot), _exp_t(dir_p, m_tot)
            _, n2_d, u2_d, _, _ = policy.sample(nxt1, ctx_e, dp_e, deterministic=True, num_samples=1, allow_abstain=False)
            _, n2_s, u2_s, _, _ = policy.sample(nxt1, ctx_e, dp_e, deterministic=False, num_samples=1, allow_abstain=False)
            n2_w = torch.multinomial(nxt1['ctrl_mask'] / nxt1['ctrl_mask'].sum(dim=-1, keepdim=True).clamp_min(1.0), 1, replacement=True)
            u2_w = 0.68 * torch.randn((b * m_tot, 1, 6), device=dev)
            n2_tri, u2_tri = torch.cat([n2_d, n2_s, n2_w], dim=1), torch.cat([u2_d, u2_s, u2_w], dim=1)
            c2_tri = build_action_tensor(n2_tri, torch.tanh(u2_tri) * nxt1['act_scale'][:, None], n, False)
            c2_all = torch.cat([c2_tri, c2_tri.new_zeros((b * m_tot, 1, n, 7))], dim=1)
            s2_all, r2_all = score_1(nxt1, c2_all, diff=False, lat=_expand_lat(lat_ov, m_tot))
            best2_all_i = s2_all.argmax(dim=-1)
            bm_row = torch.arange(b * m_tot, device=dev)
            s2_best = s2_all[bm_row, best2_all_i].view(b, m_tot)
            if do_v:
                s2_best = s2_best + gamma * beta_v * _v_term(nxt1, r2_all['pose_seq'][bm_row, best2_all_i][:, None], c2_all[bm_row, best2_all_i][:, None], m_tot)
            j1_all = s1_r1 + gamma * s2_best
            best2_act_i = s2_all[:, :3].argmax(dim=-1)
            n2_win = n2_tri[bm_row, best2_act_i].view(b, m_tot)
            u2_win = u2_tri[bm_row, best2_act_i].view(b, m_tot, 6)
            # Save best step-2 follow-up specifically for a_zero (slot m_nz) for 100% fair final comparison!
            n2_zero_best = n2_win[:, m_nz:m_nz + 1]
            u2_zero_best = u2_win[:, m_nz:m_nz + 1]

            _, ei = j1_all[:, :m_nz].topk(10, dim=-1)
            eu1, en1 = u1_all[row[:, None], ei], n1_all[row[:, None], ei]
            eu2, en2 = u2_win[row[:, None], ei], n2_win[row[:, None], ei]
            mu1, sd1 = eu1.mean(1), eu1.std(1, unbiased=False).clamp(0.10, 0.58)
            mu2, sd2 = eu2.mean(1), eu2.std(1, unbiased=False).clamp(0.10, 0.58)
            u1_r = mu1[:, None] + sd1[:, None] * torch.randn((b, m_ref, 6), device=dev); u1_r[:, :6] = eu1[:, :6]
            u2_r = mu2[:, None] + sd2[:, None] * torch.randn((b, m_ref, 6), device=dev); u2_r[:, :6] = eu2[:, :6]
            n1_r = torch.multinomial(np_p, m_ref, replacement=True); n1_r[:, :6] = en1[:, :6]
            n2_r = torch.multinomial(np_p, m_ref, replacement=True); n2_r[:, :6] = en2[:, :6]
            c1_r = build_action_tensor(n1_r, torch.tanh(u1_r) * act_scale[:, None], n, False)
            j2_r = _eval_2_rob(c1_r, n2_r, u2_r)

            all_u1, all_n1 = torch.cat([eu1, u1_r], dim=1), torch.cat([en1, n1_r], dim=1)
            all_u2, all_n2 = torch.cat([eu2, u2_r], dim=1), torch.cat([en2, n2_r], dim=1)
            all_j = torch.cat([j1_all[row[:, None], ei], j2_r], dim=1)
            _, top6 = all_j.topk(6, dim=-1)
            gu1, gn1 = all_u1[row[:, None], top6].clone(), all_n1[row[:, None], top6].clone()
            gu2, gn2 = all_u2[row[:, None], top6].clone(), all_n2[row[:, None], top6].clone()

    # Differentiable trust-region refinement through frozen native directed causal graph
    with torch.enable_grad(), torch.backends.cudnn.flags(enabled=False):
        u1_init = gu1.detach().clone()
        u1_opt = gu1.detach().clone().requires_grad_(True)
        if do_2:
            u2_init = gu2.detach().clone()
            u2_opt = gu2.detach().clone().requires_grad_(True)
            gopt = torch.optim.Adam([u1_opt, u2_opt], lr=0.14)
        else:
            gopt = torch.optim.Adam([u1_opt], lr=0.14)
        for _ in range(grad_steps):
            gopt.zero_grad()
            c1_g = build_action_tensor(gn1, torch.tanh(u1_opt) * act_scale[:, None], n, False)
            if do_2:
                obj = _eval_2_nom(c1_g, gn2, u2_opt, lat=lat_ov, diff=True)
                tr = 0.08 * ((u1_opt - u1_init).square().mean() + (u2_opt - u2_init).square().mean())
            else:
                obj, _ = score_1(obs_batch, c1_g, diff=True)
                tr = 0.08 * (u1_opt - u1_init).square().mean()
            loss_g = -obj.mean() + tr
            if torch.isfinite(loss_g):
                loss_g.backward()
                torch.nn.utils.clip_grad_norm_([u1_opt] + ([u2_opt] if do_2 else []), 2.0)
                gopt.step()
            with torch.no_grad():
                u1_opt.clamp_(-2.5, 2.5)
                if do_2:
                    u2_opt.clamp_(-2.5, 2.5)

    with torch.no_grad():
        c1_fin = build_action_tensor(gn1, torch.tanh(u1_opt.detach()) * act_scale[:, None], n, False)
        if not do_2:
            pool_c1 = torch.cat([c1_fin, a_zero], dim=1)
            pool_s, _ = score_1(obs_batch, pool_c1, diff=False)
            return pool_c1[row, pool_s.argmax(dim=-1)]
        # 100% FAIR apples-to-apples comparison: give a_zero 6 diverse step-2 follow-ups (its own best + top-5 refined)!
        pool_c1 = torch.cat([c1_fin, a_zero.expand(b, 6, n, 7)], dim=1)
        n2_pool = torch.cat([gn2, n2_zero_best, gn2[:, :5]], dim=1)
        u2_pool = torch.cat([u2_opt.detach(), u2_zero_best, u2_opt.detach()[:, :5]], dim=1)
        j_fin = _eval_2_rob(pool_c1, n2_pool, u2_pool)
        return pool_c1[row, j_fin.argmax(dim=-1)]


def run_mb_baselines(methods, domains=NEW4_DOMAINS, device='cuda', n_eval=32, num_envs=16):
    dev = torch.device(device)
    OUT_S48.mkdir(parents=True, exist_ok=True)
    specs = {
        'dense_2s':         ('dense_wm',        OUT_S48 / 'wm_new4_dense_wm.pt',        False),
        'cf_jepa_rr_2s':    ('dense_wm',        OUT_S48 / 'wm_new4_dense_wm.pt',        True),
        'fork_jepa_2s':     ('fork_jepa',       OUT_S48 / 'wm_new4_fork_jepa.pt',       False),
        'cf_jepa_trans_2s': ('dense_trans',     OUT_S48 / 'wm_new4_dense_trans.pt',     True),
        'fork_jepa_tr_2s':  ('fork_jepa_trans', OUT_S48 / 'wm_new4_fork_jepa_trans.pt', False),
        'egnn_2s':          ('official_egnn',   OUT_S48 / 'wm_new4_official_egnn.pt',   False),
    }
    for m in methods:
        mk, ck, is_cfj = specs[m]
        ad = Stage48WMAdapter(mk, ck, dev, cf_jepa_rr=is_cfj)
        out_p = OUT_S48 / f'ctrl_{m}.json'
        res = json.loads(out_p.read_text()) if out_p.exists() else {}
        for dom in domains:
            if dom in res:
                print(f'[SKIP] {m}:{dom} already done.', flush=True)
                continue
            t0 = time.monotonic()
            venv = Stage48VectorEnv(dom, num_envs=num_envs)
            try:
                r = evaluate_s48_controller(
                    dom, venv,
                    lambda obs, t, a=ad: cem_plan_2step_s48(a, obs, t, pop=48, m_ref=36, elite=8, seed=200 + t),
                    dev, n_eval=n_eval,
                )
            finally:
                venv.close()
            res[dom] = r
            out_p.write_text(json.dumps(res, indent=2) + '\n')
            print(
                f'[CTRL:{m:16s}] {dom:13s} ({time.monotonic()-t0:4.1f}s) | '
                f'ret={r["mean_return"]:+.4f} | aGDR={r["agg_gdr_pct"]:+6.2f}% | harm={r["harm_rate_pct"]:5.2f}%',
                flush=True,
            )
        mr = np.mean([res[d]['mean_return'] for d in domains])
        mg = np.mean([res[d]['agg_gdr_pct'] for d in domains])
        mh = np.mean([res[d]['harm_rate_pct'] for d in domains])
        print(f'=== SUMMARY [{m:16s}] New-4 OOD: ret={mr:+.4f} | aGDR={mg:+.2f}% | harm={mh:.2f}% ===', flush=True)


def run_simple_pure_whatif(domains=NEW4_DOMAINS, device='cuda', n_eval=32, num_envs=16, seed=20261127,
                           wm_kind='whatif_dir_sim3_ft', map_k=10, energy_w=0.55, beta_v=0.50, w_rob=0.0,
                           out_tag='whatif_final'):
    dev = torch.device(device)
    OUT_S48.mkdir(parents=True, exist_ok=True)
    ckpt = OUT_S48 / f'wm_new4_{wm_kind}.pt'
    ad = Stage48WMAdapter(wm_kind, ckpt, dev, cf_jepa_rr=False)
    for dom in domains:
        dom_p = OUT_S48 / f'ctrl_simple_pure_{out_tag}_{dom}.json'
        if dom_p.exists():
            print(f'[SKIP] simple_pure_{out_tag}:{dom} already done.', flush=True)
            continue
        t0 = time.monotonic()
        venv = Stage48VectorEnv(dom, num_envs=num_envs)
        try:
            pol = train_simple_pure_util_s48(
                dom, venv, ad, dev, n_iters=16, replay_updates=20, seed=seed,
                energy_w=energy_w, beta_v=beta_v,
            )
            kw = dict(energy_w=energy_w, beta_v=beta_v, w_rob=w_rob)
            r_pol = evaluate_s48_controller(dom, venv, lambda obs, t, p=pol: simple_pure_select(p, ad, obs, t, mode='policy', map_steps=0, **kw), dev, n_eval=n_eval)
            torch.manual_seed(seed + 202)
            r_f2 = evaluate_s48_controller(dom, venv, lambda obs, t, p=pol: simple_pure_select(p, ad, obs, t, mode='fast_2step', map_steps=0, **kw), dev, n_eval=n_eval)
            torch.manual_seed(seed + 202)
            r_f2m = evaluate_s48_controller(dom, venv, lambda obs, t, p=pol: simple_pure_select(p, ad, obs, t, mode='fast_2step', map_steps=map_k, **kw), dev, n_eval=n_eval)
            torch.manual_seed(seed + 1337)
            r_full = evaluate_s48_controller(dom, venv, lambda obs, t, p=pol: simple_pure_select(p, ad, obs, t, mode='full', map_steps=0, **kw), dev, n_eval=n_eval)
            torch.manual_seed(seed + 1337)
            r_fullm = evaluate_s48_controller(dom, venv, lambda obs, t, p=pol: simple_pure_select(p, ad, obs, t, mode='full', map_steps=map_k, **kw), dev, n_eval=n_eval)
        finally:
            venv.close()
        dom_res = dict(
            policy=r_pol, fast_2step=r_f2, fast_2step_map=r_f2m,
            full=r_full, full_map=r_fullm,
            config=dict(wm_kind=wm_kind, map_k=map_k, energy_w=energy_w, beta_v=beta_v, w_rob=w_rob),
            train_sec=round(time.monotonic() - t0, 1),
        )
        dom_p.write_text(json.dumps(dom_res, indent=2) + '\n')
        print(
            f'[OUR:{out_tag:14s}] {dom:13s} ({time.monotonic()-t0:5.1f}s) | '
            f'Pol={r_pol["mean_return"]:+.3f} | F2={r_f2["mean_return"]:+.3f} | F2M={r_f2m["mean_return"]:+.3f}({r_f2m["agg_gdr_pct"]:+5.1f}%) | '
            f'Full={r_full["mean_return"]:+.3f}({r_full["agg_gdr_pct"]:+5.1f}%) | '
            f'FullMAP={r_fullm["mean_return"]:+.3f}({r_fullm["agg_gdr_pct"]:+5.1f}%,h={r_fullm["harm_rate_pct"]:4.1f}%)',
            flush=True,
        )

    # Merge any completed per-domain files into combined summary JSON cleanly!
    merged = {}
    for dom in NEW4_DOMAINS:
        dp = OUT_S48 / f'ctrl_simple_pure_{out_tag}_{dom}.json'
        if dp.exists():
            merged[dom] = json.loads(dp.read_text())
    if merged:
        out_p = OUT_S48 / f'ctrl_simple_pure_{out_tag}.json'
        out_p.write_text(json.dumps(merged, indent=2) + '\n')
    if all(d in merged for d in NEW4_DOMAINS):
        for tier in ('policy', 'fast_2step', 'fast_2step_map', 'full', 'full_map'):
            mr = np.mean([merged[d][tier]['mean_return'] for d in NEW4_DOMAINS])
            mg = np.mean([merged[d][tier]['agg_gdr_pct'] for d in NEW4_DOMAINS])
            mh = np.mean([merged[d][tier]['harm_rate_pct'] for d in NEW4_DOMAINS])
            print(f'=== SUMMARY [{out_tag}:{tier:14s}] New-4 OOD: ret={mr:+.4f} | aGDR={mg:+.2f}% | harm={mh:.2f}% ===', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['mb_baselines', 'ours', 'all'], required=True)
    p.add_argument('--methods', nargs='+', default=['dense_2s', 'cf_jepa_rr_2s', 'fork_jepa_2s', 'egnn_2s'])
    p.add_argument('--domains', nargs='+', default=list(NEW4_DOMAINS))
    p.add_argument('--wm', default='whatif_dir_sim3_ft')
    p.add_argument('--map_k', type=int, default=10)
    p.add_argument('--energy_w', type=float, default=0.55)
    p.add_argument('--beta_v', type=float, default=0.50)
    p.add_argument('--w_rob', type=float, default=0.0)
    p.add_argument('--out_tag', default='whatif_final')
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    if args.mode in ('mb_baselines', 'all'):
        run_mb_baselines(args.methods, args.domains, args.device)
    if args.mode in ('ours', 'all'):
        run_simple_pure_whatif(
            args.domains, args.device, wm_kind=args.wm, map_k=args.map_k,
            energy_w=args.energy_w, beta_v=args.beta_v, w_rob=args.w_rob, out_tag=args.out_tag,
        )
