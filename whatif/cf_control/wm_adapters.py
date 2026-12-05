"""Unified World-Model Adapters for CF-CAPPO and all Control Baselines (PETS, CoPhyNet, Dense, Undir, Directed).

Computes:
  - Closed-loop abducted physical context (M, U, out_deg, in_deg)
  - Batched shared-context counterfactual rollouts for K candidate actions + zero-action reference
  - Native Directed Causal-Frontier target reachability & collateral isolation scores
  - Closed-form analytical Individual Harm Probability from calibrated shared-loading coupled mixture!
"""
import math
import sys

import torch

from whatif.crossbench.models import cophy_class
from whatif.effects.baseline import cophy_predict, pets_build, pets_predict
from whatif.effects.collect import ROOT
from whatif.effects.model import contrast
from whatif.neural_scm.directed_model import DirectedNeuralOpWhatIf
from whatif.neural_scm.evaluate import restore_nscm
from whatif.neural_scm.model import extract_generic, valid_pair_mask
from .sim_bridge import make_wm_query, universal_utility_torch

if str(ROOT / 'work/stage7/upstream/mbrl') not in sys.path:
    sys.path.insert(0, str(ROOT / 'work/stage7/upstream/mbrl'))


def _normal_cdf(x):
    return 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


def _baseline_ckpt_path(prefix, domain):
    """Locate original pre-trained PETS or CoPhyNet checkpoint across all 9 domains."""
    candidates = [
        ROOT / 'results/effects' / f'{prefix}-{domain}.pt',
        ROOT / 'results/benchmarks/baselines' / f'{prefix}-{domain}.pt',
        ROOT / 'results/suite6/baselines' / f'{prefix}-{domain}.pt',
        ROOT / 'results/suite9/baselines' / f'{prefix}-{domain}.pt',
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f'Missing {prefix} checkpoint for domain={domain} in {candidates}')


class NeuralSCMAdapter:
    """Wraps DirectedNeuralOpWhatIf, Undirected NeuralOpWhatIf, or Dense NeuralOp for control."""

    def __init__(self, model_name, device):
        self.model_name = model_name
        self.device = device
        self.model = restore_nscm(model_name, device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.is_directed = isinstance(self.model, DirectedNeuralOpWhatIf)

    @torch.no_grad()
    def abduct_context(self, obs_batch, latent_override=None):
        """Return (B, N, 18) abducted physical context [M(12), U(4), out_deg(1), in_deg(1)]."""
        b, n = obs_batch['x'].shape[:2]
        dummy_a = obs_batch['x'].new_zeros((b, 1, n, 7))
        d = make_wm_query(obs_batch, dummy_a)
        g = extract_generic(d, self.model.attr_dim)
        facts = self.model._abduct(g, d, soft=0.0)
        if latent_override is not None:
            alpha_ov, u_ov = latent_override
            m_ov = alpha_ov.softmax(dim=-1) @ self.model.abduction.mechanisms
            facts = dict(facts, m=m_ov, u=u_ov)
        pm = valid_pair_mask(g['valid'])
        p_g = facts['graph'].sigmoid() * pm
        out_d = p_g.sum(dim=-1, keepdim=True) / pm.sum(dim=-1, keepdim=True).clamp_min(1.0)
        in_d = p_g.sum(dim=-2, keepdim=True).transpose(-1, -2) / pm.sum(dim=-2, keepdim=True).transpose(-1, -2).clamp_min(1.0)
        ctx = torch.cat([facts['m'], facts['u'], out_d, in_d], dim=-1)   # (B, N, 18)
        return ctx

    def abduct_map_latent(self, obs_batch, map_steps=5, lr=0.05, reg_alpha=0.25, reg_u=0.35):
        """Closed-loop test-time Pearl MAP-K Abduction (Eq. 7) on live factual history `obs_batch['fact']`.

        Refines exogenous mechanism & latent parameters (alpha*, u*) ONCE per control step with
        frozen model weights, returning `(alpha*, u*)` + updated `(B, N, 18)` policy context!
        """
        b, n = obs_batch['x'].shape[:2]
        dummy_a = obs_batch['x'].new_zeros((b, 1, n, 7))
        d = make_wm_query(obs_batch, dummy_a)
        g = extract_generic(d, self.model.attr_dim)
        with torch.no_grad():
            facts0 = self.model._abduct(g, d, soft=0.0)
        alpha0, u0 = facts0['alpha'].detach(), facts0['u'].detach()

        if map_steps > 0 and getattr(self.model, 'use_abduct', False):
            with torch.enable_grad(), torch.backends.cudnn.flags(enabled=False):
                alpha_opt = alpha0.clone().requires_grad_(True)
                u_opt = u0.clone().requires_grad_(True)
                fa_act = g['fa'][:, None]
                fa_rst = g['x'].new_zeros((b, 1, n, self.model.state_dim))
                true_fact = g['fact'][:, 1:]
                v_mask = g['valid'][:, None, :, None]
                f_scale = ((true_fact - g['fact'][:, 0:1]).square() * v_mask).sum(dim=(1, 2, 3))
                f_scale = (f_scale / (v_mask.sum(dim=(1, 2, 3)) * self.model.state_dim).clamp_min(1.0)).sqrt().clamp_min(0.15)
                inv_s2 = (1.0 / f_scale.square())[:, None, None, None]
                opt = torch.optim.Adam([alpha_opt, u_opt], lr=lr)
                for _ in range(map_steps):
                    opt.zero_grad()
                    probs = alpha_opt.softmax(dim=-1)
                    m_cur = probs @ self.model.abduction.mechanisms
                    f_cur = dict(facts0, alpha=alpha_opt, probs=probs, m=m_cur, u=u_opt)
                    f_out = self.model._rollout(
                        g, d, f_cur, fa_act, fa_rst, ref_slot=0, keep=None, soft=0.0,
                        x_start=g['fact'][:, 0], widths_override=d['widths'], nominal_override=d['widths'],
                        is_factual_pass=True,
                    )
                    rec = ((f_out['pose'][:, 0] - true_fact).square() * inv_s2 * v_mask).sum() / (
                        v_mask.sum() * self.model.state_dim
                    ).clamp_min(1.0)
                    prior = (
                        0.5 * reg_alpha * (alpha_opt - alpha0).square().mean()
                        + 0.5 * reg_u * (u_opt - u0).square().mean()
                    )
                    loss_map = rec + prior
                    if torch.isfinite(loss_map):
                        loss_map.backward()
                        torch.nn.utils.clip_grad_norm_([alpha_opt, u_opt], 2.0)
                        opt.step()
            alpha_star, u_star = alpha_opt.detach(), u_opt.detach()
        else:
            alpha_star, u_star = alpha0, u0

        with torch.no_grad():
            m_star = alpha_star.softmax(dim=-1) @ self.model.abduction.mechanisms
            pm = valid_pair_mask(g['valid'])
            p_g = facts0['graph'].sigmoid() * pm
            out_d = p_g.sum(dim=-1, keepdim=True) / pm.sum(dim=-1, keepdim=True).clamp_min(1.0)
            in_d = p_g.sum(dim=-2, keepdim=True).transpose(-1, -2) / pm.sum(dim=-2, keepdim=True).transpose(-1, -2).clamp_min(1.0)
            ctx = torch.cat([m_star, u_star, out_d, in_d], dim=-1)
        return (alpha_star, u_star), ctx

    def _eval_impl(self, obs_batch, actions, latent_override=None):
        b, k, n, _ = actions.shape
        zero_a = actions.new_zeros((b, 1, n, 7))
        all_a = torch.cat([actions, zero_a], dim=1)                      # (B, K+1, N, 7)
        d = make_wm_query(obs_batch, all_a)
        o = self.model(d, latent_override=latent_override) if latent_override is not None else self.model(d)

        pose_all = o['pose'][:, :, -1]                                   # (B, K+1, N, 9)
        util_all, d_prev, d_next_all, coll_all = universal_utility_torch(obs_batch, pose_all)
        util = util_all[:, :k]
        util_zero = util_all[:, k]
        d_next = d_next_all[:, :k]
        pose_end = pose_all[:, :k]

        row = torch.arange(b, device=actions.device)
        t_idx = obs_batch['target_idx']                                  # (B,)
        ref_x = obs_batch['fact'][:, -1] if obs_batch['is_retro'] else obs_batch['x']

        # 1. Native Directed Causal-Frontier Target Activation & Collateral Isolation (Scheme 1!)
        if 'frontier' in o:
            q_end = o['frontier'][:, :k, -1]                             # (B, K, N) in [0, 1]
            k_ar = torch.arange(k, device=actions.device)[None]
            q_tgt = q_end[row[:, None], k_ar, t_idx[:, None]]            # (B, K)
            disp = (pose_end[..., :3] - ref_x[:, None, :, :3]).norm(dim=-1)  # (B, K, N)
            q_coll = (q_end * disp * obs_batch['coll_mask'][:, None]).sum(dim=-1)  # (B, K)
        else:
            q_tgt = util.new_zeros((b, k))
            q_coll = util.new_zeros((b, k))

        # 2. Exact Closed-Form Analytical Individual Harm Probability via Shared-Loading Coupled Mixture!
        if 'p_dist' in o and 'w' in o:
            idx_k = torch.arange(k, device=actions.device)
            idx_0 = torch.full((k,), k, device=actions.device, dtype=torch.long)
            p_mean_end = o['pose'][:, :, -1, :, :3]                      # (B, K+1, N, 3)
            p_d, p_s, p_l = o['p_dist']                                  # each (B, K+1, T, N, 3, C)
            m_t = p_mean_end[row[:, None], torch.arange(k + 1, device=actions.device)[None], t_idx[:, None]]
            d_t = p_d[:, :, -1][row[:, None], torch.arange(k + 1, device=actions.device)[None], t_idx[:, None]]
            s_t = p_s[:, :, -1][row[:, None], torch.arange(k + 1, device=actions.device)[None], t_idx[:, None]]
            l_t = p_l[:, :, -1][row[:, None], torch.arange(k + 1, device=actions.device)[None], t_idx[:, None]]
            w = o['w']                                                   # (B, C)
            mu_diff, sd_diff, _ = contrast(m_t, (d_t, s_t, l_t), w, idx_k, idx_0)  # (B, K, 3, C)

            to_goal = obs_batch['goal'][:, :3] - m_t[:, k]               # (B, 3)
            g_unit = to_goal / to_goal.norm(dim=-1, keepdim=True).clamp_min(1e-4)
            mu_proj = (mu_diff * g_unit[:, None, :, None]).sum(dim=2)    # (B, K, C)
            var_proj = ((sd_diff.square()) * (g_unit.square()[:, None, :, None])).sum(dim=2).clamp_min(1e-6)
            sd_proj = var_proj.sqrt()
            harm_prob = (w[:, None, :] * _normal_cdf(-mu_proj / sd_proj)).sum(dim=-1).clamp(0.0, 1.0)
            coupled_sd = (w[:, None, :] * sd_proj).sum(dim=-1)
            # Independent-marginal contrast (zero shared-loading cancellation: l_k^2 + l_0^2 instead of (l_k - l_0)^2!)
            var_ind_xyz = s_t[:, :k].square() + s_t[:, k:k + 1].square() + l_t[:, :k].square() + l_t[:, k:k + 1].square()
            var_ind_proj = (var_ind_xyz * (g_unit.square()[:, None, :, None])).sum(dim=2).clamp_min(1e-6)
            sd_ind_proj = var_ind_proj.sqrt()
            indep_harm_prob = (w[:, None, :] * _normal_cdf(-mu_proj / sd_ind_proj)).sum(dim=-1).clamp(0.0, 1.0)
            indep_sd = (w[:, None, :] * sd_ind_proj).sum(dim=-1)
        else:
            harm_prob = (util < util_zero[:, None]).to(util)
            coupled_sd = util.new_zeros((b, k))
            indep_harm_prob = harm_prob
            indep_sd = coupled_sd

        return dict(
            util=util, util_zero=util_zero, d_next=d_next,
            frontier_tgt=q_tgt, frontier_coll=q_coll,
            harm_prob=harm_prob, coupled_sd=coupled_sd,
            indep_harm_prob=indep_harm_prob, indep_sd=indep_sd,
            pose_end=pose_end, pose_seq=o['pose'][:, :k],
        )

    @torch.no_grad()
    def evaluate_candidates(self, obs_batch, actions, latent_override=None):
        """No-grad evaluation of K candidate actions (B, K, N, 7) jointly with zero-action reference."""
        return self._eval_impl(obs_batch, actions, latent_override=latent_override)

    def evaluate_candidates_diff(self, obs_batch, actions, latent_override=None):
        """Differentiable pass through frozen DirectedNeuralOpWhatIf (gradients flow ONLY into `actions`!)."""
        return self._eval_impl(obs_batch, actions, latent_override=latent_override)


class PETSAdapter:
    """Pure-PyTorch bit-exact adapter for published PETS GaussianMLP ensemble checkpoints across all 9 domains.

    Loads exact trained parameters (`hidden_layers.0..3`, `mean_and_logvar`, `min/max_logvar`,
    `mean`, `std`, `elites`) without requiring external `hydra` / `mbrl` imports.
    """

    def __init__(self, domain, device):
        self.domain = domain
        self.device = device
        ck = torch.load(_baseline_ckpt_path('pets', domain), map_location=device)
        sd = ck['model']
        self.w_layers = [sd[f'model.hidden_layers.{i}.0.weight'].to(device) for i in range(4)]
        self.b_layers = [sd[f'model.hidden_layers.{i}.0.bias'].to(device) for i in range(4)]
        self.w_out = sd['model.mean_and_logvar.weight'].to(device)
        self.b_out = sd['model.mean_and_logvar.bias'].to(device)
        self.min_logvar = sd['model.min_logvar'].to(device)
        self.max_logvar = sd['model.max_logvar'].to(device)
        self.in_mean = ck['mean'].to(device).float()
        self.in_std = ck['std'].to(device).float().clamp_min(1e-6)
        self.elites = torch.tensor(ck['elites'], device=device, dtype=torch.long)
        self.learned_rewards = bool(ck['learned_rewards'])
        self.out_size = int(ck['out_size'])
        self.rng = torch.Generator(device=device)
        self.rng.manual_seed(20261127)

    @torch.no_grad()
    def _ensemble_step(self, obs_flat, act_flat):
        """Exact GaussianMLP ensemble forward (TS-infinity fixed elite per particle)."""
        # obs_flat: (E, P, 54), act_flat: (E, P, A_ctx)
        x = torch.cat([obs_flat, act_flat], dim=-1)
        x = (x - self.in_mean[:, None, :]) / self.in_std[:, None, :]
        # Run strictly on the 5 elite ensemble members
        e_idx = self.elites
        h = x
        for w, b in zip(self.w_layers, self.b_layers):
            h = torch.nn.functional.silu(torch.bmm(h, w[e_idx]) + b[e_idx])
        out = torch.bmm(h, self.w_out[e_idx]) + self.b_out[e_idx]        # (5, P, 2*out_size)
        mean, logvar = out.chunk(2, dim=-1)
        max_lv = self.max_logvar[:, None, :]
        min_lv = self.min_logvar[:, None, :]
        logvar = max_lv - torch.nn.functional.softplus(max_lv - logvar)
        logvar = min_lv + torch.nn.functional.softplus(logvar - min_lv)
        noise = torch.randn(mean.shape, device=mean.device, generator=self.rng)
        sample = mean + noise * (0.5 * logvar).exp()
        return sample[..., :54]

    @torch.no_grad()
    def evaluate_candidates(self, obs_batch, actions):
        from whatif.effects.baseline import pets_context
        b, k, n = actions.shape[:3]
        d = make_wm_query(obs_batch, actions)
        ctx_seq = pets_context(d)                                        # (B, K, T=5, A_ctx)
        init_pos = (d['x'][:, None] + d['reset']).flatten(-2)            # (B, K, 54)
        # 5 elite members x 4 particles = 20 particles per (b, k) matching pets_predict!
        n_elites = len(self.elites)
        p_per_e = 4
        cur = init_pos[:, :, None, None].expand(b, k, n_elites, p_per_e, 54)
        cur = cur.permute(2, 0, 1, 3, 4).reshape(n_elites, b * k * p_per_e, 54)
        for cmd_t in ctx_seq.unbind(2):
            cmd_e = cmd_t[:, :, None, None].expand(b, k, n_elites, p_per_e, -1)
            cmd_e = cmd_e.permute(2, 0, 1, 3, 4).reshape(n_elites, b * k * p_per_e, -1)
            cur = self._ensemble_step(cur, cmd_e).clamp(-20.0, 20.0)
        pose_end = cur.reshape(n_elites, b, k, p_per_e, n, 9).mean(dim=(0, 3))  # (B, K, N, 9)
        util, _, d_next, _ = universal_utility_torch(obs_batch, pose_end)
        return dict(util=util, d_next=d_next, pose_end=pose_end)


class CoPhyNetAdapter:
    """Adapter for original published CoPhyNet checkpoints across all 9 domains."""

    def __init__(self, domain, device):
        self.domain = domain
        self.device = device
        self.model = cophy_class()().to(device)
        self.model.load_state_dict(torch.load(_baseline_ckpt_path('cophynet', domain), map_location=device))
        self.model.eval()

    @torch.no_grad()
    def evaluate_candidates(self, obs_batch, actions):
        b, k, n = actions.shape[:3]
        d = make_wm_query(obs_batch, actions)
        # cophy_predict expects a dummy truth tensor solely for T=5 horizon length
        d['pose'] = obs_batch['x'].new_zeros((b, k, 5, n, 9))
        o = cophy_predict(self.model, d)
        pose_end = o['pose'][:, :, -1]                                   # (B, K, N, 3)
        util, _, d_next, _ = universal_utility_torch(obs_batch, pose_end)
        return dict(util=util, d_next=d_next, pose_end=pose_end)
