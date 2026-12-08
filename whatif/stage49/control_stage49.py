"""Stage 49 Unified 13-Domain Model-Based Baselines & 3-Terms-Removed `Simple Pure-Util CF-CAPPO`
evaluated on Bit-Exact Replayable `manifest_val.pt` (32 eps/dom) & Strictly Held-Out Blind
`manifest_test.pt` (48 eps/dom), logging BOTH universal utility AND official native metrics!

Every model-based method (Dense-2S, CF-JEPA-2S, Fork-JEPA-2S, EGNN-2S, and our Pure-Neural
`whatif_pure` + structured `whatif_sim3` ablation) uses ONE SINGLE SHARED 13-DOMAIN CHECKPOINT
(`results/stage49/wm_all13_*.pt`), eliminating Stage 48's separate New-4/Suite-9 training split!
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

from whatif.cf_control.cappo_v7 import CausalGraphActorCritic
from whatif.cf_control.policy import build_action_tensor
from whatif.cf_control.sim_bridge import make_wm_query, pack_obs_batch, universal_utility_torch
from whatif.cf_control.train_and_eval import _clone_obs_with_next_traj, _collate_obs_list, _unbatch_obs
from whatif.neural_scm.model import extract_generic, valid_pair_mask
from whatif.stage48.control_whatif_and_jepa import (
    _dim_action_norm_sq,
    cem_plan_2step_s48,
    simple_pure_select,
    train_simple_pure_util_s48,
)
from whatif.stage48.envs import NEW4_DOMAINS, NEW4_HORIZON
from .manifest import (
    OUT_S49,
    ManifestVectorEnv,
    aggregate_episode_metrics,
    compute_native_step_metrics,
    load_manifest,
)
from .train_all13_wms import build_all13_model

TRAIN_SEED_BASE = 750000


class Stage49All13WMAdapter:
    """Unified adapter wrapping any Stage 49 single shared 13-domain world model checkpoint."""

    def __init__(self, model_kind, ckpt_path, device, cf_jepa_rr=False):
        self.model_kind = model_kind
        self.device = device
        self.cf_jepa_rr = bool(cf_jepa_rr)
        self.model = build_all13_model(model_kind, device)
        self.model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)['model'])
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.is_egnn = (model_kind in ('official_egnn', 'dense_trans', 'fork_jepa_trans', 'dense_trans_v2', 'fork_jepa_trans_v2'))
        self.is_trans = (model_kind in ('dense_trans', 'fork_jepa_trans', 'dense_trans_v2', 'fork_jepa_trans_v2'))
        self.core_model = self.model.backbone if model_kind in ('fork_jepa', 'fork_jepa_v2') else self.model

    def _query(self, obs_batch, actions):
        return make_wm_query(obs_batch, actions)

    def abduct_ctx(self, obs_batch):
        _, ctx, p_g = self.abduct_map_latent(obs_batch, map_steps=0)
        return ctx, p_g

    def abduct_map_latent(self, obs_batch, map_steps=10):
        b, n = obs_batch['x'].shape[:2]
        dummy_a = obs_batch['x'].new_zeros((b, 1, n, 7))
        d = self._query(obs_batch, dummy_a)
        g = extract_generic(d, self.core_model.attr_dim)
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
def evaluate_vec_on_manifest(domain, venv, select_fn, entries, dev):
    """Evaluate any vectorized controller on BIT-EXACT manifest entries, logging universal + official metrics."""
    bs = venv.num_envs
    n_eval = len(entries)
    n_batches = math.ceil(n_eval / bs)
    h = NEW4_HORIZON[domain]
    ep_records = []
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
            act = select_fn(obs_b, t)
            step_res = venv.step_batch(act.detach().cpu().numpy())
            obs_list = [r[0] for r in step_res]
            for i in range(m):
                inf = step_res[i][3]
                nm = compute_native_step_metrics(domain, inf['dist_next'])
                inf.update(nm)
                ep_ret[i] += float(step_res[i][1])
                ep_coll[i] += float(inf['collateral'])
                nat_ret[i] += float(nm['native_dense_r'])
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
                native_success=float(inf['native_success']),
            ))
    return aggregate_episode_metrics(domain, ep_records, entries)


class _TrainBridgeVenv(ManifestVectorEnv):
    """Adds `.reset_batch('train', seeds)` compatibility for `train_simple_pure_util_s48`."""

    def reset_batch(self, split, seeds):
        assert split == 'train'
        return self.reset_batch_train(seeds)


def run_all13_mb_baselines(methods, domains=NEW4_DOMAINS, device='cuda', num_envs=16, force=False):
    dev = torch.device(device)
    OUT_S49.mkdir(parents=True, exist_ok=True)
    m_val = load_manifest('val')
    m_test = load_manifest('test')

    specs = {
        'all13_dense_2s':            ('dense_wm',           OUT_S49 / 'wm_all13_dense_wm.pt',           False),
        'all13_cf_jepa_dense_2s':    ('dense_wm',           OUT_S49 / 'wm_all13_dense_wm.pt',           True),
        'all13_cf_jepa_trans_2s':    ('dense_trans',        OUT_S49 / 'wm_all13_dense_trans.pt',        True),
        'all13_fork_jepa_d_2s':      ('fork_jepa',          OUT_S49 / 'wm_all13_fork_jepa.pt',          False),
        'all13_fork_jepa_tr_2s':     ('fork_jepa_trans',    OUT_S49 / 'wm_all13_fork_jepa_trans.pt',    False),
        'all13_egnn_2s':             ('official_egnn',      OUT_S49 / 'wm_all13_official_egnn.pt',      False),
        'all13_v2_dense_2s':         ('dense_wm_v2',        OUT_S49 / 'wm_all13_dense_wm_v2.pt',        False),
        'all13_v2_cf_jepa_dense_2s': ('dense_wm_v2',        OUT_S49 / 'wm_all13_dense_wm_v2.pt',        True),
        'all13_v2_cf_jepa_trans_2s': ('dense_trans_v2',     OUT_S49 / 'wm_all13_dense_trans_v2.pt',     True),
        'all13_v2_fork_jepa_d_2s':   ('fork_jepa_v2',       OUT_S49 / 'wm_all13_fork_jepa_v2.pt',       False),
        'all13_v2_fork_jepa_tr_2s':  ('fork_jepa_trans_v2', OUT_S49 / 'wm_all13_fork_jepa_trans_v2.pt', False),
    }
    for m in methods:
        mk, ck, is_cfj = specs[m]
        ad = Stage49All13WMAdapter(mk, ck, dev, cf_jepa_rr=is_cfj)
        out_p = OUT_S49 / f'ctrl_{m}.json'
        res = json.loads(out_p.read_text()) if (out_p.exists() and not force) else {}
        for dom in domains:
            if dom in res:
                print(f'[SKIP] {m}:{dom} already done.', flush=True)
                continue
            t0 = time.monotonic()
            venv = ManifestVectorEnv(dom, num_envs=num_envs)
            try:
                fn = lambda obs, t, a=ad: cem_plan_2step_s48(a, obs, t, pop=48, m_ref=36, elite=8, seed=200 + t)
                rv = evaluate_vec_on_manifest(dom, venv, fn, m_val[dom], dev)
                rt = evaluate_vec_on_manifest(dom, venv, fn, m_test[dom], dev)
            finally:
                venv.close()
            res[dom] = dict(val=rv, test=rt)
            out_p.write_text(json.dumps(res, indent=2) + '\n')
            print(
                f'[S49-MB:{m:22s}] {dom:13s} ({time.monotonic()-t0:4.1f}s) | '
                f'VAL={rv["mean_return"]:+.4f}(d0={rv["mean_init_dist"]:.4f}) | '
                f'TEST={rt["mean_return"]:+.4f}(d0={rt["mean_init_dist"]:.4f},succ={rt["official_success_pct"]:4.1f}%)',
                flush=True,
            )
        if all(d in res for d in NEW4_DOMAINS):
            for sp in ('val', 'test'):
                mr = np.mean([res[d][sp]['mean_return'] for d in NEW4_DOMAINS])
                mg = np.mean([res[d][sp]['agg_gdr_pct'] for d in NEW4_DOMAINS])
                ms = np.mean([res[d][sp]['official_success_pct'] for d in NEW4_DOMAINS])
                print(f'=== SUMMARY [{m:22s}:{sp:4s}] ret={mr:+.4f} | aGDR={mg:+.2f}% | native_succ={ms:.2f}% ===', flush=True)


def _policy_prior_bonus(policy, obs_b, ctx, dir_p, n_idx, u_raw):
    """Dimension-invariant KL trust-region prior: log pi_theta(n, u | s) / (d_act + 1).

    100% universal Control-as-Inference / KL-regularized MPC term (Levine 2018; MPO / TD-MPC2):
    anchors world-model search to the real-feedback-grounded policy `pi_theta` without any
    graph-propagation, harm-probability, LCB, or domain-specific heuristics.
    """
    lp, _, _ = policy.evaluate_actions(obs_b, n_idx, u_raw, ctx, dir_p)
    da = (obs_b['act_scale'] > 0.05).float().sum(dim=-1, keepdim=True).clamp_min(1.0)
    return (lp / (da + 1.0)).clamp(-6.0, 2.0)


def simple_pure_select_kl(policy, ad, obs_batch, step_idx, mode='full', map_steps=0, gamma=0.92,
                          energy_w=0.25, beta_v=0.65, alpha_pi=0.15):
    """3-Terms-Removed `Simple Pure-Util` Planner with Universal Policy-Prior KL Trust Region (`alpha_pi`)."""
    if alpha_pi <= 0.0:
        return simple_pure_select(
            policy, ad, obs_batch, step_idx, mode=mode, map_steps=map_steps,
            gamma=gamma, energy_w=energy_w, beta_v=beta_v, w_rob=0.0,
        )

    b, n = obs_batch['x'].shape[:2]
    dev = obs_batch['x'].device
    h = NEW4_HORIZON[obs_batch['domain']]
    row = torch.arange(b, device=dev)
    ctrl = obs_batch['ctrl_mask']
    act_scale = obs_batch['act_scale']
    a_zero = obs_batch['x'].new_zeros((b, 1, n, 7))
    n_zero = torch.full((b, 1), n, device=dev, dtype=torch.long)
    u_zero = torch.zeros((b, 1, 6), device=dev)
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

    def _eval_2step(c1_in, n1_in, u1_in, diff=False):
        m_k = c1_in.size(1)
        s1, r1 = score_1(obs_batch, c1_in, diff=diff, lat=lat_ov)
        kl1 = alpha_pi * _policy_prior_bonus(policy, obs_batch, ctx, dir_p, n1_in, u1_in)
        if not do_2:
            return s1 + kl1, r1
        nxt = _clone_obs_with_next_traj(obs_batch, r1['pose_seq'], c1_in)
        ctx_e, dp_e = _exp_t(ctx, m_k), _exp_t(dir_p, m_k)
        a2_d, n2_d, u2_d, _, _ = policy.sample(nxt, ctx_e, dp_e, deterministic=True, num_samples=1, allow_abstain=False)
        a2_s, n2_s, u2_s, _, _ = policy.sample(nxt, ctx_e, dp_e, deterministic=False, num_samples=2, allow_abstain=False)
        c2_z = a2_d.new_zeros((b * m_k, 1, n, 7))
        c2_all = torch.cat([a2_d, a2_s, c2_z], dim=1)
        n2_all = torch.cat([n2_d, n2_s, torch.full((b * m_k, 1), n, device=dev, dtype=torch.long)], dim=1)
        u2_all = torch.cat([u2_d, u2_s, torch.zeros((b * m_k, 1, 6), device=dev)], dim=1)
        s2_all, r2_all = score_1(nxt, c2_all, diff=diff, lat=_expand_lat(lat_ov, m_k))
        s2_all = s2_all + 0.5 * alpha_pi * _policy_prior_bonus(policy, nxt, ctx_e, dp_e, n2_all, u2_all)
        b2_i = s2_all.argmax(dim=-1)
        bm_r = torch.arange(b * m_k, device=dev)
        s2_best = s2_all[bm_r, b2_i].view(b, m_k)
        if do_v and not diff:
            s2_best = s2_best + gamma * beta_v * _v_term(nxt, r2_all['pose_seq'][bm_r, b2_i][:, None], c2_all[bm_r, b2_i][:, None], m_k)
        return s1 + kl1 + gamma * s2_best, r1

    with torch.no_grad():
        if mode == 'fast_2step':
            a1_d, n1_d, u1_d, _, _ = policy.sample(obs_batch, ctx, dir_p, deterministic=True, num_samples=1, allow_abstain=False)
            a1_s, n1_s, u1_s, _, _ = policy.sample(obs_batch, ctx, dir_p, deterministic=False, num_samples=23, allow_abstain=False)
            np_p = ctrl / ctrl.sum(dim=-1, keepdim=True).clamp_min(1.0)
            n1_w = torch.multinomial(np_p, 8, replacement=True)
            u1_w = 0.65 * torch.randn((b, 8, 6), device=dev)
            a1_w = build_action_tensor(n1_w, torch.tanh(u1_w) * act_scale[:, None], n, False)
            c1 = torch.cat([a1_d, a1_s, a1_w, a_zero], dim=1)
            n1 = torch.cat([n1_d, n1_s, n1_w, n_zero], dim=1)
            u1 = torch.cat([u1_d, u1_s, u1_w, u_zero], dim=1)
            s1, r1 = score_1(obs_batch, c1, diff=False)
            s1_kl = s1 + alpha_pi * _policy_prior_bonus(policy, obs_batch, ctx, dir_p, n1, u1)
            if not do_2:
                return c1[row, s1_kl.argmax(dim=-1)]
            mnz = c1.size(1) - 1
            _, top_i = s1_kl[:, :mnz].topk(7, dim=-1)
            # Always keep deterministic policy action (slot 0) and a_zero (slot mnz) in shortlist!
            sel_i = torch.cat([torch.zeros((b, 1), device=dev, dtype=torch.long), top_i, torch.full((b, 1), mnz, device=dev, dtype=torch.long)], dim=1)
            j_sub, _ = _eval_2step(c1[row[:, None], sel_i], n1[row[:, None], sel_i], u1[row[:, None], sel_i], diff=False)
            return c1[row[:, None], sel_i][row, j_sub.argmax(dim=-1)]

        # Full 2-step KL-regularized Policy-Guided CEM (NO adversarial WM gradient exploitation!)
        m_pol, m_wide, m_ref = 36, 16, 32
        a1_d, n1_d, u1_d, _, _ = policy.sample(obs_batch, ctx, dir_p, deterministic=True, num_samples=1, allow_abstain=False)
        a1_s, n1_s, u1_s, _, _ = policy.sample(obs_batch, ctx, dir_p, deterministic=False, num_samples=m_pol - 1, allow_abstain=False)
        np_p = ctrl / ctrl.sum(dim=-1, keepdim=True).clamp_min(1.0)
        n1_w = torch.multinomial(np_p, m_wide, replacement=True)
        u1_w = 0.65 * torch.randn((b, m_wide, 6), device=dev)
        a1_w = build_action_tensor(n1_w, torch.tanh(u1_w) * act_scale[:, None], n, False)
        c1 = torch.cat([a1_d, a1_s, a1_w, a_zero], dim=1)
        n1 = torch.cat([n1_d, n1_s, n1_w, n_zero], dim=1)
        u1 = torch.cat([u1_d, u1_s, u1_w, u_zero], dim=1)
        j1, _ = _eval_2step(c1, n1, u1, diff=False)

        mnz = m_pol + m_wide
        _, ei = j1[:, :mnz].topk(8, dim=-1)
        eu1, en1 = u1[row[:, None], ei], n1[row[:, None], ei]
        mu1, sd1 = eu1.mean(1), eu1.std(1, unbiased=False).clamp(0.08, 0.45)
        u1_r = (mu1[:, None] + sd1[:, None] * torch.randn((b, m_ref, 6), device=dev)).clamp(-2.5, 2.5)
        u1_r[:, :4] = eu1[:, :4]
        n1_r = torch.multinomial(np_p, m_ref, replacement=True)
        n1_r[:, :4] = en1[:, :4]
        c1_r = build_action_tensor(n1_r, torch.tanh(u1_r) * act_scale[:, None], n, False)
        j2, _ = _eval_2step(c1_r, n1_r, u1_r, diff=False)

        all_c = torch.cat([c1, c1_r], dim=1)
        all_j = torch.cat([j1, j2], dim=1)
        return all_c[row, all_j.argmax(dim=-1)]


def run_all13_simple_pure(wm_kind='whatif_pure', domains=NEW4_DOMAINS, device='cuda', num_envs=16,
                          seed=20261127, map_k=10, energy_w=0.60, beta_v=0.65, alpha_pi=0.0,
                          out_tag=None, splits=('val', 'test'), force=False):
    dev = torch.device(device)
    OUT_S49.mkdir(parents=True, exist_ok=True)
    tag = out_tag or f'simple_pure_all13_{wm_kind}'
    ckpt = OUT_S49 / f'wm_all13_{wm_kind}.pt'
    ad = Stage49All13WMAdapter(wm_kind, ckpt, dev, cf_jepa_rr=False)
    m_val = load_manifest('val') if 'val' in splits else None
    m_test = load_manifest('test') if 'test' in splits else None

    for dom in domains:
        dom_p = OUT_S49 / f'ctrl_{tag}_{dom}.json'
        if dom_p.exists() and not force:
            print(f'[SKIP] {tag}:{dom} already done.', flush=True)
            continue
        t0 = time.monotonic()
        venv = _TrainBridgeVenv(dom, num_envs=num_envs)
        try:
            pol = train_simple_pure_util_s48(
                dom, venv, ad, dev, n_iters=16, replay_updates=20, seed=seed,
                energy_w=energy_w, beta_v=beta_v,
            )
            kw = dict(energy_w=energy_w, beta_v=beta_v, alpha_pi=alpha_pi)
            tier_specs = [
                ('policy', 'policy', 0),
                ('fast_2step', 'fast_2step', 0),
                ('full', 'full', 0),
            ]
            if map_k > 0:
                tier_specs.extend([
                    ('fast_2step_map', 'fast_2step', map_k),
                    ('full_map', 'full', map_k),
                ])
            tiers = {}
            for tname, mode, mk in tier_specs:
                tiers[tname] = {}
                if 'val' in splits:
                    torch.manual_seed(seed + (1337 if 'full' in tname else 202))
                    tiers[tname]['val'] = evaluate_vec_on_manifest(
                        dom, venv, lambda obs, t, p=pol, md=mode, k=mk: simple_pure_select_kl(p, ad, obs, t, mode=md, map_steps=k, **kw),
                        m_val[dom], dev,
                    )
                if 'test' in splits:
                    torch.manual_seed(seed + (1337 if 'full' in tname else 202))
                    tiers[tname]['test'] = evaluate_vec_on_manifest(
                        dom, venv, lambda obs, t, p=pol, md=mode, k=mk: simple_pure_select_kl(p, ad, obs, t, mode=md, map_steps=k, **kw),
                        m_test[dom], dev,
                    )
        finally:
            venv.close()
        dom_res = dict(
            **tiers,
            config=dict(wm_kind=wm_kind, map_k=map_k, energy_w=energy_w, beta_v=beta_v, alpha_pi=alpha_pi, online_episodes=256, splits=list(splits)),
            train_sec=round(time.monotonic() - t0, 1),
        )
        dom_p.write_text(json.dumps(dom_res, indent=2) + '\n')
        v_str = (
            f'VAL Pol={tiers["policy"]["val"]["mean_return"]:+.3f} F2={tiers["fast_2step"]["val"]["mean_return"]:+.3f} '
            f'Full={tiers["full"]["val"]["mean_return"]:+.3f}(succ={tiers["full"]["val"]["official_success_pct"]:4.1f}%)'
            + (f' F2M={tiers["fast_2step_map"]["val"]["mean_return"]:+.3f} FullM={tiers["full_map"]["val"]["mean_return"]:+.3f}' if map_k > 0 else '')
        ) if 'val' in splits else ''
        t_str = (
            f' | TEST Pol={tiers["policy"]["test"]["mean_return"]:+.3f} F2={tiers["fast_2step"]["test"]["mean_return"]:+.3f} '
            f'Full={tiers["full"]["test"]["mean_return"]:+.3f}(succ={tiers["full"]["test"]["official_success_pct"]:4.1f}%)'
            + (f' F2M={tiers["fast_2step_map"]["test"]["mean_return"]:+.3f} FullM={tiers["full_map"]["test"]["mean_return"]:+.3f}' if map_k > 0 else '')
        ) if 'test' in splits else ''
        print(f'[S49-OUR:{tag:24s}] {dom:13s} ({time.monotonic()-t0:5.1f}s) | {v_str}{t_str}', flush=True)

    merged = {}
    for dom in NEW4_DOMAINS:
        dp = OUT_S49 / f'ctrl_{tag}_{dom}.json'
        if dp.exists():
            merged[dom] = json.loads(dp.read_text())
    if merged:
        out_p = OUT_S49 / f'ctrl_{tag}.json'
        out_p.write_text(json.dumps(merged, indent=2) + '\n')
    if all(d in merged for d in NEW4_DOMAINS):
        tier_names = list(merged[NEW4_DOMAINS[0]].keys())
        tier_names = [t for t in tier_names if t not in ('config', 'train_sec')]
        for sp in splits:
            for tier in tier_names:
                mr = np.mean([merged[d][tier][sp]['mean_return'] for d in NEW4_DOMAINS])
                mg = np.mean([merged[d][tier][sp]['agg_gdr_pct'] for d in NEW4_DOMAINS])
                ms = np.mean([merged[d][tier][sp]['official_success_pct'] for d in NEW4_DOMAINS])
                print(f'=== SUMMARY [{tag}:{sp:4s}:{tier:14s}] ret={mr:+.4f} | aGDR={mg:+.2f}% | native_succ={ms:.2f}% ===', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['mb', 'ours'], required=True)
    p.add_argument('--methods', nargs='+', default=[
        'all13_dense_2s', 'all13_cf_jepa_dense_2s', 'all13_cf_jepa_trans_2s',
        'all13_fork_jepa_d_2s', 'all13_fork_jepa_tr_2s', 'all13_egnn_2s',
    ])
    p.add_argument('--wm', default='whatif_pure')
    p.add_argument('--domains', nargs='+', default=list(NEW4_DOMAINS))
    p.add_argument('--map_k', type=int, default=10)
    p.add_argument('--energy_w', type=float, default=0.60)
    p.add_argument('--beta_v', type=float, default=0.65)
    p.add_argument('--alpha_pi', type=float, default=0.0)
    p.add_argument('--out_tag', default=None)
    p.add_argument('--splits', nargs='+', default=['val', 'test'], choices=['val', 'test'])
    p.add_argument('--device', default='cuda')
    p.add_argument('--force', action='store_true')
    args = p.parse_args()
    if args.mode == 'mb':
        run_all13_mb_baselines(args.methods, args.domains, args.device, force=args.force)
    else:
        run_all13_simple_pure(
            wm_kind=args.wm, domains=args.domains, device=args.device,
            map_k=args.map_k, energy_w=args.energy_w, beta_v=args.beta_v, alpha_pi=args.alpha_pi,
            out_tag=args.out_tag, splits=tuple(args.splits), force=args.force,
        )
