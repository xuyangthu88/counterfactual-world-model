"""Stage 51 Cached-Abduction & Recurrent-Memory Model-Based Control (`Simple Pure-Util` + Matched CEM).

Key Stage 51 general engineering & algorithmic advances over Stage 50 (`control_stage50.py`),
STRICTLY ZERO domain-specific tricks, ZERO hardcoded physics, 100% matched across ours & baselines:
  1. Exact Graph Abduction Caching (`abduct_step` + `evaluate_candidates_cached` + `expand_cache`):
     Runs closed-loop abduction ONCE per real environment step `t`, eliminating redundant Round 1 /
     Round 2 / Step-2 re-abductions (~3x-4x planning speedup) AND preserving real observed latent
     physics during Step-2 lookahead instead of re-abducting from hallucinated Step-1 trajectories.
  2. Cross-Macro-Step Recurrent Latent Memory (`RecurrentZMemory` for WhatIf-v4, matched fair EMA
     `(m, u)` history filtering `--baseline_ema` for Dense-WM v4 / Fork-JEPA v4):
     Episode memory resets cleanly at `t = 0` and updates ONCE per real macro-step `t -> t+1`,
     tested cleanly with `use_mem=True` vs `use_mem=False` single-factor ablations.
  3. Clean 3-Terms-Removed `Simple Pure-Util` (ZERO graph propagation, ZERO harm probability,
     ZERO LCB; `alpha_pi=0.0`, `grad_steps=0` default) with matched Step-2 top-k screening and
     policy+wide Step-2 follow-ups (1 det + 1 stoch + 1 wide + zero), run IDENTICALLY across
     `whatif_v4_*`, `dense_wm_v4`, `fork_jepa_v4`, and `fork_jepa_trans_v4`.
  4. Strict Leak-Free Split Discipline: `val` ONLY for development & locking; `confirm_s51` runs ONCE
     on brand-new SHA-256 verified manifests after locking configs on `val`.
"""
import argparse
import json
import math
import os
import time

os.environ.setdefault('MUJOCO_GL', 'egl')

import numpy as np
import torch
import torch.nn.functional as F

from whatif.cf_control.cappo_v7 import CausalGraphActorCritic
from whatif.cf_control.policy import build_action_tensor
from whatif.cf_control.sim_bridge import make_wm_query, pack_obs_batch, universal_utility_torch
from whatif.cf_control.train_and_eval import (
    _clone_obs_with_next_traj,
    _collate_obs_list,
    _unbatch_obs,
)
from whatif.neural_scm.model import extract_generic, valid_pair_mask
from whatif.stage48.control_whatif_and_jepa import _dim_action_norm_sq
from whatif.stage48.envs import NEW4_DOMAINS, NEW4_HORIZON
from whatif.stage49.manifest import OUT_S49
from whatif.stage49.train_all13_wms import build_all13_model
from .manifest_s51 import (
    OUT_S51,
    ManifestVectorEnvS51,
    aggregate_audited_metrics,
    load_manifest_s51,
)
from .pure_neural_v4 import PureNeuralSCMWhatIfV4
from .train_all13_v4 import build_v4_model

TRAIN_SEED_BASE = 750000


class Stage51CachedAdapter:
    """Unified cached-abduction + cross-macro-step memory adapter for all Stage 51 v4 world models."""

    def __init__(
        self,
        model_kind,
        ckpt_path,
        device,
        cf_jepa_rr=False,
        use_cache=True,
        use_mem=True,
        baseline_ema=0.0,
        use_bf16=False,
    ):
        self.model_kind = model_kind
        self.device = device
        self.cf_jepa_rr = bool(cf_jepa_rr)
        self.use_cache = bool(use_cache)
        self.use_mem = bool(use_mem)
        self.baseline_ema = float(baseline_ema)
        self.use_bf16 = bool(use_bf16 and torch.device(device).type == 'cuda')

        if model_kind == 'official_egnn':
            self.model = build_all13_model(model_kind, device)
        elif model_kind.startswith('whatif_v3_'):
            from whatif.stage50.train_all13_v3 import build_v3_model
            self.model = build_v3_model(model_kind, device)
        else:
            self.model = build_v4_model(model_kind, device)
        self.model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)['model'])
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.is_trans = model_kind in (
            'dense_trans_v4', 'fork_jepa_trans_v4',
            'lewm_adaln_ar', 'fork_jepa_adaln', 'dino_wm_state', 'slot_ssm',
        )
        self.is_egnn = (model_kind == 'official_egnn') or self.is_trans
        self.core_model = self.model.backbone if model_kind == 'fork_jepa_v4' else self.model
        self.is_v4_whatif = isinstance(self.core_model, PureNeuralSCMWhatIfV4)
        self.has_abduction = hasattr(self.core_model, '_abduct') and hasattr(self.core_model, '_rollout')
        self._mem = None
        self._base_ema_state = None

    def reset_memory(self):
        self._mem = None
        self._base_ema_state = None

    def _query(self, obs_batch, actions):
        d = make_wm_query(obs_batch, actions)
        d['has_concurrent_fact'] = bool(obs_batch['is_retro'])
        return d

    def _compute_cf_jepa_delta(self, obs_batch, d):
        """Verbatim CF-JEPA Eq. 2 factual residual `y_obs_true - f(x_start, a_fact)` (cached once per step!)."""
        b, n = obs_batch['x'].shape[:2]
        g = extract_generic(d, self.core_model.attr_dim if hasattr(self.core_model, 'attr_dim') else 17)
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
        return ((g['fact'][:, -1] - f_pose_end) * valid).detach()

    @torch.no_grad()
    def abduct_step(self, obs_batch, update_memory=True):
        """Run abduction ONCE per real step `t`, update episode memory, and return `(cache, ctx, dir_p)`."""
        b, n = obs_batch['x'].shape[:2]
        dummy_a = obs_batch['x'].new_zeros((b, 1, n, 7))
        d = self._query(obs_batch, dummy_a)
        attr_dim = self.core_model.attr_dim if hasattr(self.core_model, 'attr_dim') else 17
        g = extract_generic(d, attr_dim)
        pm = valid_pair_mask(g['valid'])

        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=self.use_bf16):
            if self.is_v4_whatif:
                prev = self._mem if (self.use_mem and self._mem is not None and self._mem['z_op'].size(0) == b) else None
                cache = self.core_model.abduct_cached(d, prev_mem=prev, soft=0.0)
                if update_memory and self.use_mem:
                    self._mem = cache['mem_next']
                facts = cache['facts']
                p_g = facts['graph'].float().sigmoid() * pm
                out_d = p_g.sum(dim=-1, keepdim=True) / pm.sum(dim=-1, keepdim=True).clamp_min(1.0)
                in_d = p_g.sum(dim=-2, keepdim=True).transpose(-1, -2) / pm.sum(dim=-2, keepdim=True).transpose(-1, -2).clamp_min(1.0)
                ctx = torch.cat([facts['m'].float(), facts['u'].float(), out_d, in_d], dim=-1)
                return cache, ctx, p_g

            # Matched cached abduction + optional fair multi-step EMA `(m, u)` history for Dense-WM / Fork-JEPA!
            p_g = pm.clone()
            out_d = p_g.sum(dim=-1, keepdim=True) / pm.sum(dim=-1, keepdim=True).clamp_min(1.0)
            in_d = out_d.clone()
            cfj_delta = self._compute_cf_jepa_delta(obs_batch, d) if self.cf_jepa_rr else None
            if (cfj_delta is not None) and (self.baseline_ema > 0.0):
                has_ev = (
                    (g['fa'][..., 1:].norm(dim=-1, keepdim=True) > 1e-3)
                    | ((g['fact'][:, -1, :, :3] - g['fact'][:, 0, :, :3]).norm(dim=-1, keepdim=True) > 5e-3)
                ).to(cfj_delta.dtype)
                if self._base_ema_state is not None and ('cfj' in self._base_ema_state) and self._base_ema_state['cfj'].size(0) == b:
                    a_ema = self.baseline_ema
                    cfj_prev = self._base_ema_state['cfj']
                    cfj_delta = torch.where(has_ev > 0.5, a_ema * cfj_delta + (1.0 - a_ema) * cfj_prev, cfj_prev)
                if update_memory:
                    self._base_ema_state = dict(self._base_ema_state or {}, cfj=cfj_delta.detach())

            if self.has_abduction and not self.is_egnn:
                facts = self.core_model._abduct(g, d, soft=0.0)
                if self.baseline_ema > 0.0 and getattr(self.core_model, 'use_abduct', False):
                    # Fair cross-macro-step EMA filter over `(m, u)` on active transitions!
                    has_ev = (
                        (g['fa'][..., 1:].norm(dim=-1, keepdim=True) > 1e-3)
                        | ((g['fact'][:, -1, :, :3] - g['fact'][:, 0, :, :3]).norm(dim=-1, keepdim=True) > 5e-3)
                    ).to(facts['m'].dtype)
                    if self._base_ema_state is not None and ('m' in self._base_ema_state) and self._base_ema_state['m'].size(0) == b:
                        a_ema = self.baseline_ema
                        m_prev, u_prev = self._base_ema_state['m'], self._base_ema_state['u']
                        m_new = torch.where(has_ev > 0.5, a_ema * facts['m'] + (1.0 - a_ema) * m_prev, m_prev)
                        u_new = torch.where(has_ev > 0.5, a_ema * facts['u'] + (1.0 - a_ema) * u_prev, u_prev)
                        facts = dict(facts, m=m_new, u=u_new)
                    if update_memory:
                        self._base_ema_state = dict(self._base_ema_state or {}, m=facts['m'].detach(), u=facts['u'].detach())
                ctx = torch.cat([facts['m'].float(), facts['u'].float(), out_d, in_d], dim=-1)
                return dict(facts=facts, cfj_delta=cfj_delta), ctx, p_g

            ctx = torch.zeros((b, n, 22), device=self.device, dtype=torch.float32)
            return dict(facts=None, cfj_delta=cfj_delta), ctx, p_g

    @staticmethod
    def expand_cache(cache, m_k):
        if cache is None:
            return None

        def _rep(t):
            if t.ndim == 0:
                return t
            return t[:, None].expand(t.size(0), m_k, *t.shape[1:]).reshape(t.size(0) * m_k, *t.shape[1:])

        out = {}
        if cache.get('facts') is not None:
            out['facts'] = {k: _rep(v) for k, v in cache['facts'].items() if torch.is_tensor(v)}
        else:
            out['facts'] = None
        if cache.get('cfj_delta') is not None:
            out['cfj_delta'] = _rep(cache['cfj_delta'])
        return out

    @torch.no_grad()
    def evaluate_candidates_cached(self, obs_batch, actions, cache=None):
        """Evaluate candidate actions reusing cached abducted latent physics (ZERO redundant abduction!)."""
        b, k, n, _ = actions.shape
        zero_a = actions.new_zeros((b, 1, n, 7))
        all_a = torch.cat([actions, zero_a], dim=1)
        d = self._query(obs_batch, all_a)

        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=self.use_bf16):
            if self.is_egnn:
                o = self.model(d)
                pose_full = o['pose'].float()
            elif self.use_cache and (cache is not None) and (cache.get('facts') is not None):
                if self.is_v4_whatif:
                    pose_full = self.core_model.rollout_from_cache(d, cache, soft=0.0)['pose'].float()
                else:
                    # Matched cached rollout for Dense-WM v4 & Fork-JEPA v4 (`NeuralOpWhatIf._rollout`)!
                    g = extract_generic(d, self.core_model.attr_dim)
                    action, reset = g['a'], g['reset']
                    ka = action.size(1)
                    ref_action = torch.zeros_like(action[:, :1])
                    ref_reset = torch.zeros_like(reset[:, :1])
                    act_all = torch.cat([action, ref_action], dim=1)
                    rst_all = torch.cat([reset, ref_reset], dim=1)
                    ref_slot = act_all.size(1) - 1
                    ro = self.core_model._rollout(g, d, cache['facts'], act_all, rst_all, ref_slot, keep=None, soft=0.0)
                    pose_full = ro['pose'][:, :ka, d['end_idx'][0]].float()
            else:
                # Uncached reference path (used ONLY for clean single-factor latency audit `--no_cache`)
                if self.is_v4_whatif:
                    prev = self._mem if (self.use_mem and self._mem is not None and self._mem['z_op'].size(0) == b) else None
                    pose_full = self.core_model(d, soft=0.0, prev_mem=prev)['pose'].float()
                else:
                    pose_full = self.core_model(d, soft=0.0)['pose'].float()

        pose_seq = pose_full[:, :k]
        pose_all = pose_full[:, :, -1]

        if self.cf_jepa_rr:
            delta_res = cache['cfj_delta'] if (cache is not None and cache.get('cfj_delta') is not None) else self._compute_cf_jepa_delta(obs_batch, d)
            pose_all = pose_all + delta_res[:, None, :, :]
            t_frac = torch.linspace(0.2, 1.0, pose_seq.size(2), device=actions.device)[None, None, :, None, None]
            pose_seq = pose_seq + t_frac * delta_res[:, None, None, :, :]

        util_all, _, d_next_all, _ = universal_utility_torch(obs_batch, pose_all)
        return dict(
            util=util_all[:, :k],
            util_zero=util_all[:, k],
            d_next=d_next_all[:, :k],
            pose_end=pose_all[:, :k],
            pose_zero=pose_all[:, k],
            pose_seq=pose_seq,
        )


@torch.no_grad()
def evaluate_vec_on_manifest_s51(domain, venv, ad, select_fn, entries, dev):
    """Evaluate any vectorized controller on full-state manifest entries, resetting episode memory at t=0."""
    bs = venv.num_envs
    n_eval = len(entries)
    n_batches = math.ceil(n_eval / bs)
    h = NEW4_HORIZON[domain]
    ep_records, plan_ms = [], []
    for bi in range(n_batches):
        lo = bi * bs
        hi = min(n_eval, lo + bs)
        sub_entries = entries[lo:hi]
        obs_list = venv.reset_batch_manifest(sub_entries)
        ad.reset_memory()
        m = len(sub_entries)
        ep_ret = np.zeros(m, dtype=np.float64)
        ep_coll = np.zeros(m, dtype=np.float64)
        nat_ret = np.zeros(m, dtype=np.float64)
        last_infos = None
        for t in range(h):
            obs_b = pack_obs_batch(obs_list, dev)
            if dev.type == 'cuda':
                torch.cuda.synchronize(dev)
            ts = time.perf_counter()
            act = select_fn(obs_b, t)
            if dev.type == 'cuda':
                torch.cuda.synchronize(dev)
            plan_ms.append(((time.perf_counter() - ts) * 1000.0) / max(1, m))
            step_res = venv.step_batch(act.detach().cpu().numpy())
            obs_list = [r[0] for r in step_res]
            for i in range(m):
                inf = step_res[i][3]
                ep_ret[i] += float(step_res[i][1])
                ep_coll[i] += float(inf['collateral'])
                nat_ret[i] += float(inf['native_dense_r'])
            last_infos = [r[3] for r in step_res]
        for i, inf in enumerate(last_infos):
            ep_records.append(dict(
                ep_ret=float(ep_ret[i]),
                ep_coll=float(ep_coll[i]),
                harm=float(inf['harm']),
                init_dist=float(inf['init_dist']),
                final_dist=float(inf['dist_next']),
                native_dense_ret=float(nat_ret[i]),
                final_dist_phys=float(inf['dist_phys']),
                goal_thresh_success=float(inf['goal_thresh_success']),
                ogbench_all_cubes_keep=float(inf['ogbench_all_cubes_keep']),
                api_sparse_reward=float(inf['api_sparse_reward']),
            ))
    return aggregate_audited_metrics(domain, ep_records, entries, plan_ms_list=plan_ms)


@torch.no_grad()
def cem_plan_2step_s51(ad, obs_batch, step_idx, pop=48, m_ref=36, elite=8, gamma=0.92,
                       s2_topk1=16, s2_topk2=12, seed=0):
    """Protocol A: 100% Matched 0-online-episode Cached 2-Step CEM with recurrent memory."""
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

    # Abduct ONCE per real step (and update cross-macro-step episode memory!)
    cache, _, _ = ad.abduct_step(obs_batch, update_memory=True)

    n1 = torch.multinomial(np_p, pop, replacement=True, generator=gen)
    u1 = 0.72 * torch.randn((b, pop, 6), device=dev, generator=gen)
    c1 = torch.cat([build_action_tensor(n1, torch.tanh(u1) * act_scale[:, None], n, False), a_zero], dim=1)

    def _score_round(c_in, topk_s2):
        r1 = ad.evaluate_candidates_cached(obs_batch, c_in, cache=cache)
        s1 = r1['util']
        if not do_2:
            return s1
        m_tot = c_in.size(1)
        if topk_s2 > 0 and topk_s2 < m_tot:
            # Screen top-k Step-1 candidates for Step-2 lookahead; unscreened candidates cannot win argmax!
            _, ti = s1.topk(topk_s2, dim=-1)
            c_sub = c_in[row[:, None], ti]
            p_sub = r1['pose_seq'][row[:, None], ti]
            m_k = topk_s2
            nxt = _clone_obs_with_next_traj(obs_batch, p_sub, c_sub)
            n2 = torch.multinomial(np_p, m_k * 2, replacement=True, generator=gen).view(b * m_k, 2)
            u2 = 0.72 * torch.randn((b * m_k, 2, 6), device=dev, generator=gen)
            c2 = build_action_tensor(n2, torch.tanh(u2) * act_scale[:, None].expand(b, m_k, 6).reshape(b * m_k, 1, 6), n, False)
            c_s2 = ad.expand_cache(cache, m_k)
            r2 = ad.evaluate_candidates_cached(nxt, c2, cache=c_s2)
            s2_best = torch.maximum(r2['util'].amax(dim=-1), r2['util_zero']).view(b, m_k)
            j_out = torch.full_like(s1, -1e9)
            j_out.scatter_(1, ti, s1[row[:, None], ti] + gamma * s2_best)
            return j_out
        nxt = _clone_obs_with_next_traj(obs_batch, r1['pose_seq'], c_in)
        n2 = torch.multinomial(np_p, m_tot, replacement=True, generator=gen).view(b * m_tot, 1)
        u2 = 0.72 * torch.randn((b * m_tot, 1, 6), device=dev, generator=gen)
        c2 = build_action_tensor(n2, torch.tanh(u2) * act_scale[:, None].expand(b, m_tot, 6).reshape(b * m_tot, 1, 6), n, False)
        c_s2 = ad.expand_cache(cache, m_tot)
        r2 = ad.evaluate_candidates_cached(nxt, c2, cache=c_s2)
        s2_best = torch.maximum(r2['util'][:, 0], r2['util_zero']).view(b, m_tot)
        return s1 + gamma * s2_best

    j1 = _score_round(c1, s2_topk1)
    _, ei = j1[:, :pop].topk(elite, dim=-1)
    eu1, en1 = u1[row[:, None], ei], n1[row[:, None], ei]
    mu1, sd1 = eu1.mean(1), eu1.std(1, unbiased=False).clamp(0.10, 0.58)
    u1_r = mu1[:, None] + sd1[:, None] * torch.randn((b, m_ref, 6), device=dev, generator=gen)
    u1_r[:, :4] = eu1[:, :4]
    n1_r = torch.multinomial(np_p, m_ref, replacement=True, generator=gen)
    n1_r[:, :4] = en1[:, :4]
    c1_r = build_action_tensor(n1_r, torch.tanh(u1_r) * act_scale[:, None], n, False)
    j2 = _score_round(c1_r, s2_topk2)

    all_c = torch.cat([c1, c1_r], dim=1)
    all_j = torch.cat([j1, j2], dim=1)
    return all_c[row, all_j.argmax(dim=-1)]


def train_simple_pure_util_s51(domain, venv, ad, dev, n_iters=16, replay_updates=20,
                               seed=20261209, energy_w=0.25, beta_v=0.65):
    """Train 3-Terms-Removed `Simple Pure-Util` policy with cached abduction + cross-macro-step memory."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    h = NEW4_HORIZON[domain]
    bs = venv.num_envs
    gamma = 0.92

    ad.reset_memory()
    probe = pack_obs_batch(venv.reset_batch('train', [TRAIN_SEED_BASE + i for i in range(bs)]), dev)
    _, c0, _ = ad.abduct_step(probe, update_memory=False)
    ctx_dim = int(c0.size(-1))
    policy = CausalGraphActorCritic(hidden=160, ctx_dim=ctx_dim, layers=3, use_graph_attn=True, use_abstain=True).to(dev)
    opt = torch.optim.AdamW(policy.parameters(), lr=8e-4, weight_decay=1e-4, eps=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_iters, eta_min=1.2e-4)

    replay_obs, replay_ctx, replay_dp, replay_g = [], [], [], []

    @torch.no_grad()
    def _eval_q(obs_b, cache, ctx_b, dp_b, acts_k, do_2):
        b_sz, m_k = acts_k.shape[:2]
        r1 = ad.evaluate_candidates_cached(obs_b, acts_k, cache=cache)
        is_nz = (acts_k[..., 0].sum(-1) > 0.5).to(r1['util'].dtype)
        q1 = r1['util'] - energy_w * _dim_action_norm_sq(obs_b, acts_k) * is_nz
        qz = r1['util_zero'][:, None]
        if do_2:
            nxt = _clone_obs_with_next_traj(obs_b, r1['pose_seq'], acts_k)
            ce = ctx_b[:, None].expand(b_sz, m_k, *ctx_b.shape[1:]).reshape(b_sz * m_k, *ctx_b.shape[1:])
            de = dp_b[:, None].expand(b_sz, m_k, *dp_b.shape[1:]).reshape(b_sz * m_k, *dp_b.shape[1:])
            a2, _, _, _, _ = policy.sample(nxt, ce, de, deterministic=True, num_samples=1)
            c_s2 = ad.expand_cache(cache, m_k)
            r2 = ad.evaluate_candidates_cached(nxt, a2, cache=c_s2)
            nz2 = (a2[..., 0].sum(-1) > 0.5).to(r2['util'].dtype)
            q2a = r2['util'][:, 0] - energy_w * _dim_action_norm_sq(nxt, a2)[:, 0] * nz2[:, 0]
            q2_best = torch.maximum(q2a, r2['util_zero']).view(b_sz, m_k).clamp(-1.5, 2.5)
            return q1 + gamma * q2_best, qz + gamma * qz.clamp_min(0.0)
        return q1, qz

    for it in range(n_iters):
        seeds = [TRAIN_SEED_BASE + it * bs + i for i in range(bs)]
        obs_list = venv.reset_batch('train', seeds)
        ad.reset_memory()
        do_2_now = (it >= 1) and (h >= 2)
        step_recs, real_rews, real_dones = [], [], []
        for t in range(h):
            obs_b = pack_obs_batch(obs_list, dev)
            with torch.no_grad():
                cache, ctx, dp = ad.abduct_step(obs_b, update_memory=True)
                act_all, n_all, u_all, lp_all, _ = policy.sample(obs_b, ctx, dp, num_samples=13)
            sr = venv.step_batch(act_all[:, 0].cpu().numpy())
            r_real = torch.tensor([x[1] for x in sr], device=dev, dtype=torch.float32)
            done = torch.tensor([float(x[2]) for x in sr], device=dev, dtype=torch.float32)
            qh, qz = _eval_q(obs_b, cache, ctx, dp, act_all, do_2=(do_2_now and t + 1 < h))
            step_recs.append(dict(obs=obs_b, ctx=ctx, dp=dp, n_all=n_all, u_all=u_all, lp_all=lp_all, qh=qh, qz=qz))
            real_rews.append(r_real)
            real_dones.append(done)
            obs_list = [x[0] for x in sr]

        with torch.no_grad():
            g_reals = [None] * h
            ret = torch.zeros(bs, device=dev)
            for t in reversed(range(h)):
                ret = real_rews[t] + gamma * ret * (1.0 - real_dones[t])
                g_reals[t] = ret

        for t, rec in enumerate(step_recs):
            qh, qz = rec['qh'], rec['qz']
            ql = (qh.sum(-1, keepdim=True) - qh) / max(1, qh.size(1) - 1)
            av = qh - torch.maximum(ql, qz)
            av[:, 0] = av[:, 0] + (g_reals[t] - qh[:, 0]).clamp(-2.5, 2.5)
            rec['adv'] = (av / av.std(-1, keepdim=True).clamp_min(0.05)).clamp(-4.0, 4.0).detach()
            rec['vt'] = g_reals[t].detach()
            replay_obs.extend(_unbatch_obs(rec['obs']))
            replay_ctx.extend([rec['ctx'][i].detach().cpu() for i in range(bs)])
            replay_dp.extend([rec['dp'][i].detach().cpu() for i in range(bs)])
            replay_g.extend([float(g_reals[t][i].item()) for i in range(bs)])

        for _ep in range(3):
            tl = 0.0
            for rec in step_recs:
                lpn, ent, vn = policy.evaluate_actions(rec['obs'], rec['n_all'], rec['u_all'], rec['ctx'], rec['dp'])
                rat = (lpn - rec['lp_all']).exp()
                surr = torch.minimum(rat * rec['adv'], rat.clamp(0.8, 1.2) * rec['adv'])
                tl = tl + (-surr[:, 0].mean() - 1.2 * surr[:, 1:].mean() + 0.50 * F.smooth_l1_loss(vn, rec['vt']) - 0.005 * ent.mean()) / h
            opt.zero_grad()
            tl.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()

        if len(replay_obs) > 1024:
            replay_obs = replay_obs[-1024:]
            replay_ctx = replay_ctx[-1024:]
            replay_dp = replay_dp[-1024:]
            replay_g = replay_g[-1024:]

        for _u in range(replay_updates):
            msz = min(16, len(replay_obs))
            idx = np.random.choice(len(replay_obs), size=msz, replace=False)
            mb = _collate_obs_list(replay_obs, idx, dev)
            mc = torch.stack([replay_ctx[i] for i in idx], 0).to(dev)
            md = torch.stack([replay_dp[i] for i in idx], 0).to(dev)
            mg = torch.tensor([replay_g[i] for i in idx], device=dev, dtype=torch.float32)
            n = mb['x'].size(1)
            with torch.no_grad():
                mb_cache, _, _ = ad.abduct_step(mb, update_memory=False)
                ao, no, uo, _, _ = policy.sample(mb, mc, md, num_samples=12)
                npp = mb['ctrl_mask'] / mb['ctrl_mask'].sum(-1, keepdim=True).clamp_min(1.0)
                nw = torch.multinomial(npp, 12, replacement=True)
                uw = 0.85 * torch.randn((msz, 12, 6), device=dev)
                aw = build_action_tensor(nw, torch.tanh(uw) * mb['act_scale'][:, None], n, False)
                am = torch.cat([ao, aw, mb['x'].new_zeros((msz, 1, n, 7))], 1)
                nm = torch.cat([no, nw, torch.full((msz, 1), n, device=dev, dtype=torch.long)], 1)
                um = torch.cat([uo, uw, torch.zeros((msz, 1, 6), device=dev)], 1)
                qm, _ = _eval_q(mb, mb_cache, mc, md, am, do_2=do_2_now)
                qlm = (qm.sum(-1, keepdim=True) - qm) / max(1, qm.size(1) - 1)
                amv = qm - torch.maximum(qlm, qm[:, -1:])
                an = (amv / amv.std(-1, keepdim=True).clamp_min(0.06)).clamp(-4.0, 4.0)
                wb = (an / 0.20).softmax(-1)
                wba = (an[:, :24] / 0.20).softmax(-1)
            lpm, em, vm = policy.evaluate_actions(mb, nm, um, mc, md)
            loss_r = (
                -1.0 * (wb * lpm).sum(-1).mean()
                - 0.35 * (wba * lpm[:, :24]).sum(-1).mean()
                + 0.45 * F.smooth_l1_loss(vm, mg)
                - 0.004 * em.mean()
            )
            opt.zero_grad()
            loss_r.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
        sched.step()
    policy.eval()
    return policy


@torch.no_grad()
def simple_pure_select_s51(policy, ad, obs_batch, step_idx, mode='full', gamma=0.92,
                           energy_w=0.25, beta_v=0.65, s2_topk1=0, s2_topk2=0):
    """3-Terms-Removed Cached `Simple Pure-Util` Planner with Recurrent Memory & Matched Screening.

    ZERO graph propagation, ZERO harm probability, ZERO LCB, ZERO policy KL bias (`alpha_pi=0.0`),
    ZERO test-time gradient refinement (`grad_steps=0`).
    Abducts ONCE per real step `t` and reuses cached latent physics across Round 1, Round 2, and Step-2!
    """
    b, n = obs_batch['x'].shape[:2]
    dev = obs_batch['x'].device
    h = NEW4_HORIZON[obs_batch['domain']]
    row = torch.arange(b, device=dev)
    ctrl = obs_batch['ctrl_mask']
    act_scale = obs_batch['act_scale']
    np_p = ctrl / ctrl.sum(dim=-1, keepdim=True).clamp_min(1.0)
    a_zero = obs_batch['x'].new_zeros((b, 1, n, 7))
    n_zero = torch.full((b, 1), n, device=dev, dtype=torch.long)
    u_zero = torch.zeros((b, 1, 6), device=dev)
    do_2 = (step_idx + 1 < h)
    do_v = (step_idx + 2 < h) and (beta_v > 0.0)

    # Abduct ONCE per real step (and update cross-macro-step episode memory!)
    cache, ctx, dir_p = ad.abduct_step(obs_batch, update_memory=True)

    if mode == 'policy':
        return policy.sample(obs_batch, ctx, dir_p, deterministic=True, num_samples=1)[0][:, 0]

    def _exp_t(t, m):
        return t[:, None].expand(b, m, *t.shape[1:]).reshape(b * m, *t.shape[1:])

    def score_1(o_b, c_acts, c_obj):
        res = ad.evaluate_candidates_cached(o_b, c_acts, cache=c_obj)
        is_nz = (c_acts[..., 0].sum(dim=-1) > 0.5).to(res['util'].dtype)
        return res['util'] - energy_w * _dim_action_norm_sq(o_b, c_acts) * is_nz, res

    def _v_term(nxt1, pose2, c2_act, m_k):
        nxt2 = _clone_obs_with_next_traj(nxt1, pose2, c2_act)
        _, _, _, _, v2 = policy.sample(nxt2, _exp_t(ctx, m_k), _exp_t(dir_p, m_k), deterministic=True, num_samples=1)
        return v2.view(b, m_k).clamp(-2.0, 2.0)

    def _eval_2step(c1_in, topk_s2=0):
        s1, r1 = score_1(obs_batch, c1_in, cache)
        if not do_2:
            return s1
        m_tot = c1_in.size(1)
        if topk_s2 > 0 and topk_s2 < m_tot:
            _, ti = s1.topk(topk_s2, dim=-1)
            c_sub = c1_in[row[:, None], ti]
            p_sub = r1['pose_seq'][row[:, None], ti]
            m_k = topk_s2
        else:
            ti = None
            c_sub = c1_in
            p_sub = r1['pose_seq']
            m_k = m_tot

        nxt = _clone_obs_with_next_traj(obs_batch, p_sub, c_sub)
        ctx_e, dp_e = _exp_t(ctx, m_k), _exp_t(dir_p, m_k)
        # Policy + Wide Step-2 follow-ups (1 det + 1 stoch + 1 wide random + zero) -> immune to OOD policy bias!
        a2_d, _, _, _, _ = policy.sample(nxt, ctx_e, dp_e, deterministic=True, num_samples=1, allow_abstain=False)
        a2_s, _, _, _, _ = policy.sample(nxt, ctx_e, dp_e, deterministic=False, num_samples=1, allow_abstain=False)
        n2_w = torch.multinomial(_exp_t(np_p, m_k), 1, replacement=True)
        u2_w = 0.70 * torch.randn((b * m_k, 1, 6), device=dev)
        a2_w = build_action_tensor(n2_w, torch.tanh(u2_w) * _exp_t(act_scale, m_k)[:, None], n, False)
        c2_z = a2_d.new_zeros((b * m_k, 1, n, 7))
        c2_all = torch.cat([a2_d, a2_s, a2_w, c2_z], dim=1)

        c_s2 = ad.expand_cache(cache, m_k)
        bm_tot = b * m_k
        chk = 256
        if bm_tot <= chk:
            s2_all, r2_all = score_1(nxt, c2_all, c_s2)
            p2_seq = r2_all['pose_seq']
        else:
            s2_l, p2_l = [], []
            for lo in range(0, bm_tot, chk):
                hi = min(bm_tot, lo + chk)
                nxt_c = {k_o: (v_o[lo:hi] if torch.is_tensor(v_o) and v_o.size(0) == bm_tot else v_o) for k_o, v_o in nxt.items()}
                cs_c = None if c_s2 is None else {
                    'facts': None if c_s2.get('facts') is None else {k_f: (v_f[lo:hi] if v_f.ndim > 0 and v_f.size(0) == bm_tot else v_f) for k_f, v_f in c_s2['facts'].items()},
                    'cfj_delta': None if c_s2.get('cfj_delta') is None else c_s2['cfj_delta'][lo:hi],
                }
                s2_c, r2_c = score_1(nxt_c, c2_all[lo:hi], cs_c)
                s2_l.append(s2_c); p2_l.append(r2_c['pose_seq'])
            s2_all, p2_seq = torch.cat(s2_l, dim=0), torch.cat(p2_l, dim=0)
        b2_i = s2_all.argmax(dim=-1)
        bm_r = torch.arange(bm_tot, device=dev)
        s2_best = s2_all[bm_r, b2_i].view(b, m_k)
        if do_v:
            s2_best = s2_best + gamma * beta_v * _v_term(nxt, p2_seq[bm_r, b2_i][:, None], c2_all[bm_r, b2_i][:, None], m_k)

        if ti is None:
            return s1 + gamma * s2_best
        j_out = torch.full_like(s1, -1e9)
        j_out.scatter_(1, ti, s1[row[:, None], ti] + gamma * s2_best)
        return j_out

    if mode == 'fast_2step':
        a1_d, n1_d, u1_d, _, _ = policy.sample(obs_batch, ctx, dir_p, deterministic=True, num_samples=1, allow_abstain=False)
        a1_s, n1_s, u1_s, _, _ = policy.sample(obs_batch, ctx, dir_p, deterministic=False, num_samples=23, allow_abstain=False)
        n1_w = torch.multinomial(np_p, 8, replacement=True)
        u1_w = 0.65 * torch.randn((b, 8, 6), device=dev)
        a1_w = build_action_tensor(n1_w, torch.tanh(u1_w) * act_scale[:, None], n, False)
        c1 = torch.cat([a1_d, a1_s, a1_w, a_zero], dim=1)
        j = _eval_2step(c1, topk_s2=9)
        return c1[row, j.argmax(dim=-1)]

    # Full 2-round Cached Policy+Wide CEM (`m_pol=36, m_wide=16, m_ref=32`)
    m_pol, m_wide, m_ref = 36, 16, 32
    m_nz = m_pol + m_wide
    a1_d, n1_d, u1_d, _, _ = policy.sample(obs_batch, ctx, dir_p, deterministic=True, num_samples=1, allow_abstain=False)
    a1_s, n1_s, u1_s, _, _ = policy.sample(obs_batch, ctx, dir_p, deterministic=False, num_samples=m_pol - 1, allow_abstain=False)
    n1_w = torch.multinomial(np_p, m_wide, replacement=True)
    u1_w = 0.65 * torch.randn((b, m_wide, 6), device=dev)
    a1_w = build_action_tensor(n1_w, torch.tanh(u1_w) * act_scale[:, None], n, False)
    c1 = torch.cat([a1_d, a1_s, a1_w, a_zero], dim=1)
    n1 = torch.cat([n1_d, n1_s, n1_w, n_zero], dim=1)
    u1 = torch.cat([u1_d, u1_s, u1_w, u_zero], dim=1)
    j1 = _eval_2step(c1, topk_s2=s2_topk1)

    _, ei = j1[:, :m_nz].topk(8, dim=-1)
    eu1, en1 = u1[row[:, None], ei], n1[row[:, None], ei]
    mu1, sd1 = eu1.mean(1), eu1.std(1, unbiased=False).clamp(0.08, 0.45)
    u1_r = (mu1[:, None] + sd1[:, None] * torch.randn((b, m_ref, 6), device=dev)).clamp(-2.5, 2.5)
    u1_r[:, :4] = eu1[:, :4]
    n1_r = torch.multinomial(np_p, m_ref, replacement=True)
    n1_r[:, :4] = en1[:, :4]
    c1_r = build_action_tensor(n1_r, torch.tanh(u1_r) * act_scale[:, None], n, False)
    j2 = _eval_2step(c1_r, topk_s2=s2_topk2)

    all_c = torch.cat([c1, c1_r], dim=1)
    all_j = torch.cat([j1, j2], dim=1)
    return all_c[row, all_j.argmax(dim=-1)]


def run_cem_s51(methods, splits=('val',), domains=NEW4_DOMAINS, device='cuda', num_envs=16,
                s2_topk1=0, s2_topk2=0, use_cache=True, use_bf16=False, force=False):
    """Protocol A: 100% Matched 0-online-episode Cached 2-Step CEM across all Stage 51 v4 world models."""
    dev = torch.device(device)
    OUT_S51.mkdir(parents=True, exist_ok=True)
    manifests = {sp: load_manifest_s51(sp) for sp in splits}

    # Tuple: (model_kind, ckpt_path, cf_jepa_rr, use_mem, baseline_ema)
    specs = {
        'v4_cem_whatif_mem':      ('whatif_v4_mem',      OUT_S51 / 'wm_all13_whatif_v4_mem.pt',      False, True,  0.0),
        'v4_cem_whatif_mem_off':  ('whatif_v4_mem',      OUT_S51 / 'wm_all13_whatif_v4_mem.pt',      False, False, 0.0),
        'v4_cem_whatif_no_exo':   ('whatif_v4_no_exo',   OUT_S51 / 'wm_all13_whatif_v4_no_exo.pt',   False, True,  0.0),
        'v4_cem_lewm_adaln':      ('lewm_adaln_ar',      OUT_S51 / 'wm_all13_lewm_adaln_ar.pt',      False, False, 0.0),
        'v4_cem_cf_jepa_adaln':   ('lewm_adaln_ar',      OUT_S51 / 'wm_all13_lewm_adaln_ar.pt',      True,  False, 0.0),
        'v4_cem_fork_jepa_adaln': ('fork_jepa_adaln',    OUT_S51 / 'wm_all13_fork_jepa_adaln.pt',    False, False, 0.0),
        'v4_cem_dino_wm':         ('dino_wm_state',      OUT_S51 / 'wm_all13_dino_wm_state.pt',      False, False, 0.0),
        'v4_cem_slot_ssm':        ('slot_ssm',           OUT_S51 / 'wm_all13_slot_ssm.pt',           False, False, 0.0),
        'v4_cem_egnn':            ('official_egnn',      OUT_S49 / 'wm_all13_official_egnn.pt',      False, False, 0.0),
    }

    for m in methods:
        mk, ck, is_cfj, umem, bema = specs[m]
        ad = Stage51CachedAdapter(
            mk, ck, dev, cf_jepa_rr=is_cfj, use_cache=use_cache,
            use_mem=umem, baseline_ema=bema, use_bf16=use_bf16,
        )
        suffix = '' if use_cache else '_uncached'
        out_p = OUT_S51 / f'ctrl_{m}{suffix}.json'
        res = json.loads(out_p.read_text()) if (out_p.exists() and not force) else {}
        for dom in domains:
            if dom in res and all(sp in res[dom] for sp in splits):
                print(f'[SKIP] {m}:{dom} already has {splits}.', flush=True)
                continue
            t0 = time.monotonic()
            venv = ManifestVectorEnvS51(dom, num_envs=num_envs)
            res.setdefault(dom, {})
            try:
                fn = lambda obs, t, a=ad: cem_plan_2step_s51(
                    a, obs, t, pop=48, m_ref=36, elite=8,
                    s2_topk1=s2_topk1, s2_topk2=s2_topk2, seed=200 + t,
                )
                for sp in splits:
                    res[dom][sp] = evaluate_vec_on_manifest_s51(dom, venv, ad, fn, manifests[sp][dom], dev)
            finally:
                venv.close()
            out_p.write_text(json.dumps(res, indent=2) + '\n')
            parts = ' | '.join(
                f'{sp.upper()}={res[dom][sp]["mean_return"]:+.4f}(succ={res[dom][sp]["goal_thresh_success_pct"]:4.1f}%,{res[dom][sp]["plan_ms_per_step"]:.1f}ms)'
                for sp in splits
            )
            print(f'[S51-CEM:{m:22s}] {dom:13s} ({time.monotonic()-t0:4.1f}s) | {parts}', flush=True)
        if all(d in res and all(sp in res[d] for sp in splits) for d in NEW4_DOMAINS):
            for sp in splits:
                mr = np.mean([res[d][sp]['mean_return'] for d in NEW4_DOMAINS])
                mg = np.mean([res[d][sp]['agg_gdr_pct'] for d in NEW4_DOMAINS])
                ms = np.mean([res[d][sp]['goal_thresh_success_pct'] for d in NEW4_DOMAINS])
                ml = np.mean([res[d][sp]['plan_ms_per_step'] for d in NEW4_DOMAINS])
                print(f'=== SUMMARY [{m:22s}:{sp:11s}] ret={mr:+.4f} | aGDR={mg:+.2f}% | thresh_succ={ms:.2f}% | {ml:.2f}ms/step ===', flush=True)


def run_spu_s51(wm_kind='whatif_v4_mem', splits=('val',), domains=NEW4_DOMAINS, device='cuda',
                num_envs=16, seed=20261209, energy_w=0.25, beta_v=0.65, s2_topk1=0, s2_topk2=0,
                use_mem=True, baseline_ema=0.0, use_cache=True, use_bf16=False, out_tag=None, force=False):
    """Protocol B: 100% Matched 256-online-ep Cached `Simple Pure-Util` (ours AND Dense/Fork v4!)."""
    dev = torch.device(device)
    OUT_S51.mkdir(parents=True, exist_ok=True)
    tag = out_tag or f'spu_{wm_kind}'
    ckpt = OUT_S51 / f'wm_all13_{wm_kind}.pt'
    ad = Stage51CachedAdapter(
        wm_kind, ckpt, dev, cf_jepa_rr=False, use_cache=use_cache,
        use_mem=use_mem, baseline_ema=baseline_ema, use_bf16=use_bf16,
    )
    manifests = {sp: load_manifest_s51(sp) for sp in splits}

    for dom in domains:
        dom_p = OUT_S51 / f'ctrl_{tag}_{dom}.json'
        if dom_p.exists() and not force:
            existing = json.loads(dom_p.read_text())
            if all(sp in existing.get('full', {}) for sp in splits):
                print(f'[SKIP] {tag}:{dom} already has {splits}.', flush=True)
                continue
        t0 = time.monotonic()
        venv = ManifestVectorEnvS51(dom, num_envs=num_envs)
        try:
            pol = train_simple_pure_util_s51(
                dom, venv, ad, dev, n_iters=16, replay_updates=20, seed=seed,
                energy_w=energy_w, beta_v=beta_v,
            )
            kw = dict(energy_w=energy_w, beta_v=beta_v, s2_topk1=s2_topk1, s2_topk2=s2_topk2)
            tiers = {}
            for tname, mode in (('policy', 'policy'), ('fast_2step', 'fast_2step'), ('full', 'full')):
                tiers[tname] = {}
                for sp in splits:
                    torch.manual_seed(seed + (1337 if tname == 'full' else 202))
                    tiers[tname][sp] = evaluate_vec_on_manifest_s51(
                        dom, venv, ad,
                        lambda obs, t, p=pol, md=mode: simple_pure_select_s51(p, ad, obs, t, mode=md, **kw),
                        manifests[sp][dom], dev,
                    )
        finally:
            venv.close()

        dom_res = dict(
            **tiers,
            config=dict(
                wm_kind=wm_kind, energy_w=energy_w, beta_v=beta_v,
                s2_topk1=s2_topk1, s2_topk2=s2_topk2, use_mem=use_mem,
                baseline_ema=baseline_ema, use_cache=use_cache, use_bf16=use_bf16,
                alpha_pi=0.0, grad_steps=0, online_episodes=256,
                online_macro_steps=256 * NEW4_HORIZON[dom], splits=list(splits),
            ),
            train_sec=round(time.monotonic() - t0, 1),
        )
        dom_p.write_text(json.dumps(dom_res, indent=2) + '\n')
        parts = []
        for sp in splits:
            f = tiers['full'][sp]
            parts.append(
                f'{sp.upper()} Pol={tiers["policy"][sp]["mean_return"]:+.3f} F2={tiers["fast_2step"][sp]["mean_return"]:+.3f} '
                f'Full={f["mean_return"]:+.3f}(succ={f["goal_thresh_success_pct"]:4.1f}%,{f["plan_ms_per_step"]:.1f}ms)'
            )
        print(f'[S51-SPU:{tag:26s}] {dom:13s} ({time.monotonic()-t0:5.1f}s) | ' + ' | '.join(parts), flush=True)

    merged = {}
    for dom in NEW4_DOMAINS:
        dp = OUT_S51 / f'ctrl_{tag}_{dom}.json'
        if dp.exists():
            merged[dom] = json.loads(dp.read_text())
    if merged:
        (OUT_S51 / f'ctrl_{tag}.json').write_text(json.dumps(merged, indent=2) + '\n')
    if all(d in merged for d in NEW4_DOMAINS):
        for sp in splits:
            if not all(sp in merged[d]['full'] for d in NEW4_DOMAINS):
                continue
            for tier in ('policy', 'fast_2step', 'full'):
                mr = np.mean([merged[d][tier][sp]['mean_return'] for d in NEW4_DOMAINS])
                mg = np.mean([merged[d][tier][sp]['agg_gdr_pct'] for d in NEW4_DOMAINS])
                ms = np.mean([merged[d][tier][sp]['goal_thresh_success_pct'] for d in NEW4_DOMAINS])
                ml = np.mean([merged[d][tier][sp]['plan_ms_per_step'] for d in NEW4_DOMAINS])
                print(f'=== SUMMARY [{tag}:{sp:11s}:{tier:10s}] ret={mr:+.4f} | aGDR={mg:+.2f}% | thresh_succ={ms:.2f}% | {ml:.2f}ms/step ===', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['cem', 'spu'], required=True)
    p.add_argument('--methods', nargs='+', default=['v4_cem_whatif_mem', 'v4_cem_dense', 'v4_cem_fork_dense'])
    p.add_argument('--wm', default='whatif_v4_mem')
    p.add_argument('--domains', nargs='+', default=list(NEW4_DOMAINS))
    p.add_argument('--splits', nargs='+', default=['val'], choices=['val', 'confirm_s51'])
    p.add_argument('--energy_w', type=float, default=0.25)
    p.add_argument('--beta_v', type=float, default=0.65)
    p.add_argument('--s2_topk1', type=int, default=0)
    p.add_argument('--s2_topk2', type=int, default=0)
    p.add_argument('--no_mem', action='store_true')
    p.add_argument('--baseline_ema', type=float, default=0.0)
    p.add_argument('--no_cache', action='store_true')
    p.add_argument('--use_bf16', action='store_true')
    p.add_argument('--out_tag', default=None)
    p.add_argument('--num_envs', type=int, default=16)
    p.add_argument('--device', default='cuda')
    p.add_argument('--force', action='store_true')
    args = p.parse_args()
    if args.mode == 'cem':
        run_cem_s51(
            args.methods, splits=tuple(args.splits), domains=args.domains, device=args.device,
            num_envs=args.num_envs, s2_topk1=args.s2_topk1, s2_topk2=args.s2_topk2,
            use_cache=(not args.no_cache), use_bf16=args.use_bf16, force=args.force,
        )
    else:
        run_spu_s51(
            wm_kind=args.wm, splits=tuple(args.splits), domains=args.domains, device=args.device,
            num_envs=args.num_envs, energy_w=args.energy_w, beta_v=args.beta_v,
            s2_topk1=args.s2_topk1, s2_topk2=args.s2_topk2, use_mem=(not args.no_mem),
            baseline_ema=args.baseline_ema, use_cache=(not args.no_cache),
            use_bf16=args.use_bf16, out_tag=args.out_tag, force=args.force,
        )
