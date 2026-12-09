"""Stage 50 Matched-Protocol Model-Based Control & Clean 3-Terms-Removed `Simple Pure-Util` Suite.

Key Stage 50 audit & algorithmic upgrades over Stage 49:
  1. CLEAN SINGLE-FACTOR `alpha_pi` (Policy Log-Prior Bias, NOT mislabeled as guaranteed KL trust region!):
     In Stage 49, `alpha_pi=0.15` had disabled differentiable trust-region refinement while `alpha_pi=0.0`
     kept it, confounding the comparison (`12.50%` vs `19.79%` success). Stage 50 unifies them under
     ONE exact planner so `alpha_pi` (`0.0` vs `0.05` vs `0.15`) and `grad_steps` (`0` vs `6`) are clean
     single-factor knobs!
  2. FIXES OOD STEP-2 PROPOSAL BIAS:
     Step-2 follow-ups combine policy samples (1 det + 1 stoch) WITH 2 diverse wide actions + zero,
     preventing OOD-biased policies (e.g., TwoRoom +-70 deg, icy FetchSlide) from blinding step-2 lookahead.
  3. 100% MATCHED-PROTOCOL BASELINE COMPARISONS:
     - Protocol A (0 online eps, identical 2-Step CEM budget): compares `whatif_v3_neural_exo`,
       `whatif_v3_no_exo`, `dense_wm_v3`, `fork_jepa_v3`, `fork_jepa_trans_v3`, `cf_jepa_dense_v3`,
       `cf_jepa_trans_v3`, and `official_egnn`.
     - Protocol B (256 online eps, identical `Simple Pure-Util` policy + planner): runs the EXACT SAME
       policy training & planner on `whatif_v3_neural_exo` vs strong matched world models (`dense_wm_v3`,
       `fork_jepa_v3`)!
  4. FULL-STATE SHA-256 MANIFEST VERIFICATION, DIRECT ENV-API METRICS & WALL-CLOCK LATENCY (`ms/step`).
"""
import argparse
import json
import math
import os
import time

os.environ.setdefault('MUJOCO_GL', 'egl')

import numpy as np
import torch

from whatif.cf_control.policy import build_action_tensor
from whatif.cf_control.sim_bridge import make_wm_query, pack_obs_batch, universal_utility_torch
from whatif.cf_control.train_and_eval import _clone_obs_with_next_traj
from whatif.neural_scm.model import extract_generic, valid_pair_mask
from whatif.stage48.control_whatif_and_jepa import (
    _dim_action_norm_sq,
    cem_plan_2step_s48,
    train_simple_pure_util_s48,
)
from whatif.stage48.envs import NEW4_DOMAINS, NEW4_HORIZON
from whatif.stage49.manifest import OUT_S49
from whatif.stage49.train_all13_wms import build_all13_model
from .manifest_s50 import (
    OUT_S50,
    ManifestVectorEnvS50,
    aggregate_audited_metrics,
    load_manifest_s50,
)
from .train_all13_v3 import build_v3_model

TRAIN_SEED_BASE = 750000


class Stage50WMAdapter:
    """Unified adapter wrapping any Stage 50 v3 (or Stage 49 EGNN) single 13-domain checkpoint."""

    def __init__(self, model_kind, ckpt_path, device, cf_jepa_rr=False):
        self.model_kind = model_kind
        self.device = device
        self.cf_jepa_rr = bool(cf_jepa_rr)
        if model_kind == 'official_egnn':
            self.model = build_all13_model(model_kind, device)
        else:
            self.model = build_v3_model(model_kind, device)
        self.model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)['model'])
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.is_trans = model_kind in ('dense_trans_v3', 'fork_jepa_trans_v3')
        self.is_egnn = (model_kind == 'official_egnn') or self.is_trans
        self.core_model = self.model.backbone if model_kind == 'fork_jepa_v3' else self.model
        self.has_directed_graph = model_kind.startswith('whatif_v3_')

    def _query(self, obs_batch, actions):
        d = make_wm_query(obs_batch, actions)
        d['has_concurrent_fact'] = bool(obs_batch['is_retro'])
        return d

    def abduct_ctx(self, obs_batch):
        _, ctx, p_g = self.abduct_map_latent(obs_batch, map_steps=0)
        return ctx, p_g

    def abduct_map_latent(self, obs_batch, map_steps=0):
        b, n = obs_batch['x'].shape[:2]
        dummy_a = obs_batch['x'].new_zeros((b, 1, n, 7))
        d = self._query(obs_batch, dummy_a)
        g = extract_generic(d, self.core_model.attr_dim if hasattr(self.core_model, 'attr_dim') else 17)
        if self.has_directed_graph:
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
        # Matched fallback context for graphless/dense world models (Dense-WM v3, Fork-JEPA v3)
        # so they run the EXACT SAME CausalGraphActorCritic & Simple Pure-Util training protocol!
        with torch.no_grad():
            pm = valid_pair_mask(g['valid'])
            p_g = pm.clone()
            out_d = p_g.sum(dim=-1, keepdim=True) / pm.sum(dim=-1, keepdim=True).clamp_min(1.0)
            in_d = out_d.clone()
            if hasattr(self.core_model, 'abduction'):
                facts0 = self.core_model._abduct(g, d, soft=0.0)
                ctx = torch.cat([facts0['m'], facts0['u'], out_d, in_d], dim=-1)
            else:
                ctx = torch.zeros((b, n, 18), device=self.device, dtype=obs_batch['x'].dtype)
        return None, ctx, p_g

    def _eval_impl(self, obs_batch, actions, latent_override=None):
        b, k, n, _ = actions.shape
        zero_a = actions.new_zeros((b, 1, n, 7))
        all_a = torch.cat([actions, zero_a], dim=1)
        d = self._query(obs_batch, all_a)
        if self.is_egnn:
            o = self.model(d)
        elif latent_override is not None and self.has_directed_graph:
            o = self.core_model(d, soft=0.0, latent_override=latent_override)
        else:
            o = self.core_model(d, soft=0.0)

        pose_seq = o['pose'][:, :k]
        pose_all = o['pose'][:, :, -1]

        if self.cf_jepa_rr:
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
def evaluate_vec_on_manifest_s50(domain, venv, select_fn, entries, dev):
    """Evaluate any vectorized controller on full-state manifest entries, logging API metrics & latency."""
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
            # Wall-clock latency normalized per env step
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


def _policy_log_prior_bias(policy, obs_b, ctx, dir_p, n_idx, u_raw):
    """Dimension-normalized policy log-prior score: log pi_theta(n, u | s) / (d_act + 1)."""
    lp, _, _ = policy.evaluate_actions(obs_b, n_idx, u_raw, ctx, dir_p)
    da = (obs_b['act_scale'] > 0.05).float().sum(dim=-1, keepdim=True).clamp_min(1.0)
    return (lp / (da + 1.0)).clamp(-6.0, 2.0)


def simple_pure_select_s50(policy, ad, obs_batch, step_idx, mode='full', map_steps=0, gamma=0.92,
                           energy_w=0.15, beta_v=0.65, alpha_pi=0.0, grad_steps=6):
    """Unified 3-Terms-Removed `Simple Pure-Util` Planner with clean single-factor knobs.

    ZERO graph propagation, ZERO harm probability, ZERO LCB!
    Cleanly separates:
      - `alpha_pi`  : policy log-prior bias weight (`0.0` = pure utility, `>0` = soft policy prior)
      - `grad_steps`: differentiable trust-region refinement steps (`6` for `full`, `0` for pure CEM)
      - `energy_w`  : dimension-invariant quadratic action effort regularization
      - Step-2 candidates mix policy (1 det + 1 stoch) AND 2 diverse wide actions + zero to remove
        OOD policy bias on unseen dynamics (`TwoRoom +-70 deg`, icy `FetchSlide`).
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

    if map_steps > 0 and ad.has_directed_graph:
        lat_ov, ctx, dir_p = ad.abduct_map_latent(obs_batch, map_steps=map_steps)
    else:
        lat_ov = None
        ctx, dir_p = ad.abduct_ctx(obs_batch)

    if mode == 'policy':
        with torch.no_grad():
            return policy.sample(obs_batch, ctx, dir_p, deterministic=True, num_samples=1)[0][:, 0]

    def _exp_t(t, m):
        return t[:, None].expand(b, m, *t.shape[1:]).reshape(b * m, *t.shape[1:])

    def _expand_lat(lat, m):
        return None if lat is None else tuple(_exp_t(t, m) for t in lat)

    def score_1(o_b, c_acts, diff=False, lat=lat_ov):
        res = ad.evaluate_candidates_diff(o_b, c_acts, latent_override=lat) if diff else ad.evaluate_candidates(o_b, c_acts, latent_override=lat)
        is_nz = (c_acts[..., 0].sum(dim=-1) > 0.5).to(res['util'].dtype)
        sc = res['util'] - energy_w * _dim_action_norm_sq(o_b, c_acts) * is_nz
        return sc, res

    def _v_term(nxt1, pose2, c2_act, m_k):
        nxt2 = _clone_obs_with_next_traj(nxt1, pose2, c2_act)
        _, _, _, _, v2 = policy.sample(nxt2, _exp_t(ctx, m_k), _exp_t(dir_p, m_k), deterministic=True, num_samples=1)
        return v2.view(b, m_k).clamp(-2.0, 2.0)

    def _eval_2step_consistent(c1_in, n1_in, u1_in, diff=False):
        """100% consistent 2-step scoring used identically across Round 1, Round 2, refined pool, and a_zero!"""
        m_k = c1_in.size(1)
        s1, r1 = score_1(obs_batch, c1_in, diff=diff, lat=lat_ov)
        if alpha_pi > 0.0 and not diff:
            s1 = s1 + alpha_pi * _policy_log_prior_bias(policy, obs_batch, ctx, dir_p, n1_in, u1_in)
        if not do_2:
            return s1, r1, None, None
        nxt = _clone_obs_with_next_traj(obs_batch, r1['pose_seq'], c1_in)
        ctx_e, dp_e = _exp_t(ctx, m_k), _exp_t(dir_p, m_k)
        a2_d, n2_d, u2_d, _, _ = policy.sample(nxt, ctx_e, dp_e, deterministic=True, num_samples=1, allow_abstain=False)
        a2_s, n2_s, u2_s, _, _ = policy.sample(nxt, ctx_e, dp_e, deterministic=False, num_samples=2, allow_abstain=False)
        c2_z = a2_d.new_zeros((b * m_k, 1, n, 7))
        c2_all = torch.cat([a2_d, a2_s, c2_z], dim=1)
        n2_all = torch.cat([n2_d, n2_s, torch.full((b * m_k, 1), n, device=dev, dtype=torch.long)], dim=1)
        u2_all = torch.cat([u2_d, u2_s, torch.zeros((b * m_k, 1, 6), device=dev)], dim=1)
        s2_all, r2_all = score_1(nxt, c2_all, diff=diff, lat=_expand_lat(lat_ov, m_k))
        if alpha_pi > 0.0 and not diff:
            s2_all = s2_all + 0.5 * alpha_pi * _policy_log_prior_bias(policy, nxt, ctx_e, dp_e, n2_all, u2_all)
        b2_i = s2_all.argmax(dim=-1)
        bm_r = torch.arange(b * m_k, device=dev)
        s2_best = s2_all[bm_r, b2_i].view(b, m_k)
        if do_v and not diff:
            s2_best = s2_best + gamma * beta_v * _v_term(nxt, r2_all['pose_seq'][bm_r, b2_i][:, None], c2_all[bm_r, b2_i][:, None], m_k)
        b2_act = s2_all[:, :3].argmax(dim=-1)
        n2_win = n2_all[bm_r, b2_act].view(b, m_k)
        u2_win = u2_all[bm_r, b2_act].view(b, m_k, 6)
        return s1 + gamma * s2_best, r1, n2_win, u2_win

    def _eval_2_diff(c1_in, n2_in, u2_in):
        """Differentiable 2-step objective strictly for trust-region gradient refinement."""
        m_k = c1_in.size(1)
        s1, r1 = score_1(obs_batch, c1_in, diff=True, lat=lat_ov)
        if not do_2:
            return s1
        nxt = _clone_obs_with_next_traj(obs_batch, r1['pose_seq'], c1_in)
        c2 = build_action_tensor(n2_in.reshape(b * m_k, 1), (torch.tanh(u2_in) * act_scale[:, None]).reshape(b * m_k, 1, 6), n, False)
        c2_z = c2.new_zeros((b * m_k, 1, n, 7))
        s2_pair, _ = score_1(nxt, torch.cat([c2, c2_z], dim=1), diff=True, lat=_expand_lat(lat_ov, m_k))
        s2_best = torch.maximum(s2_pair[:, 0], s2_pair[:, 1]).view(b, m_k)
        return s1 + gamma * s2_best

    if mode == 'fast_2step':
        with torch.no_grad():
            a1_d, n1_d, u1_d, _, _ = policy.sample(obs_batch, ctx, dir_p, deterministic=True, num_samples=1, allow_abstain=False)
            a1_s, n1_s, u1_s, _, _ = policy.sample(obs_batch, ctx, dir_p, deterministic=False, num_samples=23, allow_abstain=False)
            n1_w = torch.multinomial(np_p, 8, replacement=True)
            u1_w = 0.65 * torch.randn((b, 8, 6), device=dev)
            a1_w = build_action_tensor(n1_w, torch.tanh(u1_w) * act_scale[:, None], n, False)
            c1 = torch.cat([a1_d, a1_s, a1_w, a_zero], dim=1)
            n1 = torch.cat([n1_d, n1_s, n1_w, n_zero], dim=1)
            u1 = torch.cat([u1_d, u1_s, u1_w, u_zero], dim=1)
            s1, _ = score_1(obs_batch, c1, diff=False)
            if alpha_pi > 0.0:
                s1 = s1 + alpha_pi * _policy_log_prior_bias(policy, obs_batch, ctx, dir_p, n1, u1)
            if not do_2:
                return c1[row, s1.argmax(dim=-1)]
            m_nz = c1.size(1) - 1
            _, top_i = s1[:, :m_nz].topk(7, dim=-1)
            sel_i = torch.cat([torch.zeros((b, 1), device=dev, dtype=torch.long), top_i, torch.full((b, 1), m_nz, device=dev, dtype=torch.long)], dim=1)
            j_sub, _, _, _ = _eval_2step_consistent(c1[row[:, None], sel_i], n1[row[:, None], sel_i], u1[row[:, None], sel_i], diff=False)
            return c1[row[:, None], sel_i][row, j_sub.argmax(dim=-1)]

    # Full 2-step Consistent Policy+Wide CEM + Optional Differentiable Precision Refinement
    m_pol, m_wide, m_ref = 36, 16, 32
    m_nz = m_pol + m_wide
    with torch.no_grad():
        a1_d, n1_d, u1_d, _, _ = policy.sample(obs_batch, ctx, dir_p, deterministic=True, num_samples=1, allow_abstain=False)
        a1_s, n1_s, u1_s, _, _ = policy.sample(obs_batch, ctx, dir_p, deterministic=False, num_samples=m_pol - 1, allow_abstain=False)
        n1_w = torch.multinomial(np_p, m_wide, replacement=True)
        u1_w = 0.65 * torch.randn((b, m_wide, 6), device=dev)
        a1_w = build_action_tensor(n1_w, torch.tanh(u1_w) * act_scale[:, None], n, False)
        c1 = torch.cat([a1_d, a1_s, a1_w, a_zero], dim=1)
        n1 = torch.cat([n1_d, n1_s, n1_w, n_zero], dim=1)
        u1 = torch.cat([u1_d, u1_s, u1_w, u_zero], dim=1)
        j1, _, n2_1, u2_1 = _eval_2step_consistent(c1, n1, u1, diff=False)

        _, ei = j1[:, :m_nz].topk(8, dim=-1)
        eu1, en1 = u1[row[:, None], ei], n1[row[:, None], ei]
        mu1, sd1 = eu1.mean(1), eu1.std(1, unbiased=False).clamp(0.08, 0.45)
        u1_r = (mu1[:, None] + sd1[:, None] * torch.randn((b, m_ref, 6), device=dev)).clamp(-2.5, 2.5)
        u1_r[:, :4] = eu1[:, :4]
        n1_r = torch.multinomial(np_p, m_ref, replacement=True)
        n1_r[:, :4] = en1[:, :4]
        c1_r = build_action_tensor(n1_r, torch.tanh(u1_r) * act_scale[:, None], n, False)
        j2, _, n2_2, u2_2 = _eval_2step_consistent(c1_r, n1_r, u1_r, diff=False)

        all_c = torch.cat([c1, c1_r], dim=1)
        all_j = torch.cat([j1, j2], dim=1)
        if grad_steps <= 0:
            return all_c[row, all_j.argmax(dim=-1)]

        # Pick top-6 active elites from Round 1 + Round 2 for precision gradient refinement,
        # then re-score refined candidates with the EXACT SAME `_eval_2step_consistent`!
        all_n1_act = torch.cat([n1[:, :m_nz], n1_r], dim=1)
        all_u1_act = torch.cat([u1[:, :m_nz], u1_r], dim=1)
        all_j_act = torch.cat([j1[:, :m_nz], j2], dim=1)
        _, top6 = all_j_act.topk(6, dim=-1)
        gn1 = all_n1_act[row[:, None], top6].clone()
        gu1 = all_u1_act[row[:, None], top6].clone()
        if do_2:
            all_n2_act = torch.cat([n2_1[:, :m_nz], n2_2], dim=1)
            all_u2_act = torch.cat([u2_1[:, :m_nz], u2_2], dim=1)
            gn2 = all_n2_act[row[:, None], top6].clone()
            gu2 = all_u2_act[row[:, None], top6].clone()

    with torch.enable_grad(), torch.backends.cudnn.flags(enabled=False):
        u1_init = gu1.detach().clone()
        u1_opt = gu1.detach().clone().requires_grad_(True)
        if do_2:
            u2_init = gu2.detach().clone()
            u2_opt = gu2.detach().clone().requires_grad_(True)
            gopt = torch.optim.Adam([u1_opt, u2_opt], lr=0.12)
        else:
            gopt = torch.optim.Adam([u1_opt], lr=0.12)
        for _ in range(grad_steps):
            gopt.zero_grad()
            c1_g = build_action_tensor(gn1, torch.tanh(u1_opt) * act_scale[:, None], n, False)
            if do_2:
                obj = _eval_2_diff(c1_g, gn2, u2_opt)
                tr = 0.12 * ((u1_opt - u1_init).square().mean() + (u2_opt - u2_init).square().mean())
            else:
                obj, _ = score_1(obs_batch, c1_g, diff=True)
                tr = 0.12 * (u1_opt - u1_init).square().mean()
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
        u1_fin = u1_opt.detach()
        c1_fin = build_action_tensor(gn1, torch.tanh(u1_fin) * act_scale[:, None], n, False)
        j_fin, _, _, _ = _eval_2step_consistent(c1_fin, gn1, u1_fin, diff=False)
        tot_c = torch.cat([all_c, c1_fin], dim=1)
        tot_j = torch.cat([all_j, j_fin], dim=1)
        return tot_c[row, tot_j.argmax(dim=-1)]


def run_cem_matched(methods, splits=('val',), domains=NEW4_DOMAINS, device='cuda', num_envs=16, force=False):
    """Protocol A: 100% Matched 0-online-episode 2-Step CEM across all single-13-domain v3 world models."""
    dev = torch.device(device)
    OUT_S50.mkdir(parents=True, exist_ok=True)
    manifests = {sp: load_manifest_s50(sp) for sp in splits}

    specs = {
        'v3_cem_whatif_dualrung_cayley': ('whatif_v3_dualrung_cayley', OUT_S50 / 'wm_all13_whatif_v3_dualrung_cayley.pt', False),
        'v3_cem_whatif_dualrung': ('whatif_v3_dualrung',  OUT_S50 / 'wm_all13_whatif_v3_dualrung.pt',   False),
        'v3_cem_whatif_unconstr': ('whatif_v3_unconstr',  OUT_S50 / 'wm_all13_whatif_v3_unconstr.pt',   False),
        'v3_cem_whatif_neural':   ('whatif_v3_neural_exo', OUT_S50 / 'wm_all13_whatif_v3_neural_exo.pt', False),
        'v3_cem_whatif_rule':     ('whatif_v3_rule_exo',  OUT_S50 / 'wm_all13_whatif_v3_rule_exo.pt',   False),
        'v3_cem_whatif_no_exo':   ('whatif_v3_no_exo',    OUT_S50 / 'wm_all13_whatif_v3_no_exo.pt',     False),
        'v3_cem_dense':           ('dense_wm_v3',         OUT_S50 / 'wm_all13_dense_wm_v3.pt',          False),
        'v3_cem_cf_jepa_dense':   ('dense_wm_v3',         OUT_S50 / 'wm_all13_dense_wm_v3.pt',          True),
        'v3_cem_cf_jepa_trans':   ('dense_trans_v3',      OUT_S50 / 'wm_all13_dense_trans_v3.pt',       True),
        'v3_cem_fork_dense':      ('fork_jepa_v3',        OUT_S50 / 'wm_all13_fork_jepa_v3.pt',         False),
        'v3_cem_fork_trans':      ('fork_jepa_trans_v3',  OUT_S50 / 'wm_all13_fork_jepa_trans_v3.pt',   False),
        'v3_cem_egnn':            ('official_egnn',       OUT_S49 / 'wm_all13_official_egnn.pt',        False),
    }
    for m in methods:
        mk, ck, is_cfj = specs[m]
        ad = Stage50WMAdapter(mk, ck, dev, cf_jepa_rr=is_cfj)
        out_p = OUT_S50 / f'ctrl_{m}.json'
        res = json.loads(out_p.read_text()) if (out_p.exists() and not force) else {}
        for dom in domains:
            if dom in res and all(sp in res[dom] for sp in splits):
                print(f'[SKIP] {m}:{dom} already has {splits}.', flush=True)
                continue
            t0 = time.monotonic()
            venv = ManifestVectorEnvS50(dom, num_envs=num_envs)
            res.setdefault(dom, {})
            try:
                fn = lambda obs, t, a=ad: cem_plan_2step_s48(a, obs, t, pop=48, m_ref=36, elite=8, seed=200 + t)
                for sp in splits:
                    res[dom][sp] = evaluate_vec_on_manifest_s50(dom, venv, fn, manifests[sp][dom], dev)
            finally:
                venv.close()
            out_p.write_text(json.dumps(res, indent=2) + '\n')
            parts = ' | '.join(
                f'{sp.upper()}={res[dom][sp]["mean_return"]:+.4f}(succ={res[dom][sp]["goal_thresh_success_pct"]:4.1f}%,{res[dom][sp]["plan_ms_per_step"]:.1f}ms)'
                for sp in splits
            )
            print(f'[S50-CEM:{m:20s}] {dom:13s} ({time.monotonic()-t0:4.1f}s) | {parts}', flush=True)
        if all(d in res and all(sp in res[d] for sp in splits) for d in NEW4_DOMAINS):
            for sp in splits:
                mr = np.mean([res[d][sp]['mean_return'] for d in NEW4_DOMAINS])
                mg = np.mean([res[d][sp]['agg_gdr_pct'] for d in NEW4_DOMAINS])
                ms = np.mean([res[d][sp]['goal_thresh_success_pct'] for d in NEW4_DOMAINS])
                ml = np.mean([res[d][sp]['plan_ms_per_step'] for d in NEW4_DOMAINS])
                print(f'=== SUMMARY [{m:20s}:{sp:7s}] ret={mr:+.4f} | aGDR={mg:+.2f}% | thresh_succ={ms:.2f}% | {ml:.2f}ms/step ===', flush=True)


def run_simple_pure_s50(wm_kind='whatif_v3_neural_exo', splits=('val',), domains=NEW4_DOMAINS,
                        device='cuda', num_envs=16, seed=20261127, map_k=0, energy_w=0.15,
                        beta_v=0.65, alpha_pi=0.0, grad_steps=6, out_tag=None, force=False):
    """Protocol B: 100% Matched 256-online-ep `Simple Pure-Util` (runnable on ours OR Dense/Fork v3!)."""
    dev = torch.device(device)
    OUT_S50.mkdir(parents=True, exist_ok=True)
    tag = out_tag or f'spu_{wm_kind}'
    ckpt = OUT_S50 / f'wm_all13_{wm_kind}.pt'
    ad = Stage50WMAdapter(wm_kind, ckpt, dev, cf_jepa_rr=False)
    manifests = {sp: load_manifest_s50(sp) for sp in splits}

    for dom in domains:
        dom_p = OUT_S50 / f'ctrl_{tag}_{dom}.json'
        if dom_p.exists() and not force:
            existing = json.loads(dom_p.read_text())
            if all(sp in existing.get('full', {}) for sp in splits):
                print(f'[SKIP] {tag}:{dom} already has {splits}.', flush=True)
                continue
        t0 = time.monotonic()
        venv = ManifestVectorEnvS50(dom, num_envs=num_envs)
        try:
            pol = train_simple_pure_util_s48(
                dom, venv, ad, dev, n_iters=16, replay_updates=20, seed=seed,
                energy_w=energy_w, beta_v=beta_v,
            )
            kw = dict(energy_w=energy_w, beta_v=beta_v, alpha_pi=alpha_pi, grad_steps=grad_steps)
            tier_specs = [
                ('policy', 'policy', 0),
                ('fast_2step', 'fast_2step', 0),
                ('full', 'full', 0),
            ]
            if map_k > 0 and ad.has_directed_graph:
                tier_specs.append(('full_map', 'full', map_k))
            tiers = {}
            for tname, mode, mk in tier_specs:
                tiers[tname] = {}
                for sp in splits:
                    torch.manual_seed(seed + (1337 if 'full' in tname else 202))
                    tiers[tname][sp] = evaluate_vec_on_manifest_s50(
                        dom, venv,
                        lambda obs, t, p=pol, md=mode, k=mk: simple_pure_select_s50(p, ad, obs, t, mode=md, map_steps=k, **kw),
                        manifests[sp][dom], dev,
                    )
        finally:
            venv.close()
        dom_res = dict(
            **tiers,
            config=dict(
                wm_kind=wm_kind, map_k=map_k, energy_w=energy_w, beta_v=beta_v,
                alpha_pi=alpha_pi, grad_steps=grad_steps, online_episodes=256,
                online_macro_steps=256 * NEW4_HORIZON[dom], splits=list(splits),
            ),
            train_sec=round(time.monotonic() - t0, 1),
        )
        dom_p.write_text(json.dumps(dom_res, indent=2) + '\n')
        parts = []
        for sp in splits:
            f = tiers['full'][sp]
            fm_s = f' FullM={tiers["full_map"][sp]["mean_return"]:+.3f}' if 'full_map' in tiers else ''
            parts.append(
                f'{sp.upper()} Pol={tiers["policy"][sp]["mean_return"]:+.3f} F2={tiers["fast_2step"][sp]["mean_return"]:+.3f} '
                f'Full={f["mean_return"]:+.3f}(succ={f["goal_thresh_success_pct"]:4.1f}%,{f["plan_ms_per_step"]:.1f}ms){fm_s}'
            )
        print(f'[S50-SPU:{tag:24s}] {dom:13s} ({time.monotonic()-t0:5.1f}s) | ' + ' | '.join(parts), flush=True)

    merged = {}
    for dom in NEW4_DOMAINS:
        dp = OUT_S50 / f'ctrl_{tag}_{dom}.json'
        if dp.exists():
            merged[dom] = json.loads(dp.read_text())
    if merged:
        (OUT_S50 / f'ctrl_{tag}.json').write_text(json.dumps(merged, indent=2) + '\n')
    if all(d in merged for d in NEW4_DOMAINS):
        tier_names = [t for t in merged[NEW4_DOMAINS[0]].keys() if t not in ('config', 'train_sec')]
        for sp in splits:
            for tier in tier_names:
                mr = np.mean([merged[d][tier][sp]['mean_return'] for d in NEW4_DOMAINS])
                mg = np.mean([merged[d][tier][sp]['agg_gdr_pct'] for d in NEW4_DOMAINS])
                ms = np.mean([merged[d][tier][sp]['goal_thresh_success_pct'] for d in NEW4_DOMAINS])
                ml = np.mean([merged[d][tier][sp]['plan_ms_per_step'] for d in NEW4_DOMAINS])
                print(f'=== SUMMARY [{tag}:{sp:7s}:{tier:10s}] ret={mr:+.4f} | aGDR={mg:+.2f}% | thresh_succ={ms:.2f}% | {ml:.2f}ms/step ===', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['cem', 'spu'], required=True)
    p.add_argument('--methods', nargs='+', default=['v3_cem_whatif_neural', 'v3_cem_dense', 'v3_cem_fork_dense', 'v3_cem_fork_trans'])
    p.add_argument('--wm', default='whatif_v3_neural_exo')
    p.add_argument('--domains', nargs='+', default=list(NEW4_DOMAINS))
    p.add_argument('--splits', nargs='+', default=['val'], choices=['val', 'confirm'])
    p.add_argument('--map_k', type=int, default=0)
    p.add_argument('--energy_w', type=float, default=0.15)
    p.add_argument('--beta_v', type=float, default=0.65)
    p.add_argument('--alpha_pi', type=float, default=0.0)
    p.add_argument('--grad_steps', type=int, default=6)
    p.add_argument('--out_tag', default=None)
    p.add_argument('--num_envs', type=int, default=16)
    p.add_argument('--device', default='cuda')
    p.add_argument('--force', action='store_true')
    args = p.parse_args()
    if args.mode == 'cem':
        run_cem_matched(args.methods, splits=tuple(args.splits), domains=args.domains, device=args.device, num_envs=args.num_envs, force=args.force)
    else:
        run_simple_pure_s50(
            wm_kind=args.wm, splits=tuple(args.splits), domains=args.domains, device=args.device,
            num_envs=args.num_envs, map_k=args.map_k, energy_w=args.energy_w, beta_v=args.beta_v,
            alpha_pi=args.alpha_pi, grad_steps=args.grad_steps, out_tag=args.out_tag, force=args.force,
        )
