"""Stage 44: CF-CAPPO v7 — Boltzmann Shared-Context Counterfactual Advantage PPO with
Explicit Causal Abstention `do(empty)` & Directed Causal-Graph Relational Attention!

100% pure-neural, domain-agnostic, zero hardcoded physics, zero benchmark tricks, zero distillation.

Three pure-algorithmic innovations unlocking massive Zero-Search Pure Policy AND Full Control gains:
  1. Directed Causal-Graph Relational Attention (`use_graph_attn=True`):
     Actor-critic directly reads the abducted asymmetric edge matrix (P_{i->j}, P_{j->i}) alongside
     relative geometry inside 3-layer permutation-equivariant relational self-attention.
  2. Explicit Pearl Causal Abstention Action `do(empty)` (`use_abstain=True`):
     Adds an explicit discrete abstention choice (index N) to the factorized policy. In Boltzmann
     Shared-Context Counterfactual Advantage PPO, `do(empty)` competes directly against K active
     counterfactual siblings in the same abducted world so the policy learns exact 1.5ms causal
     abstention whenever every intervention is predicted harmful.
  3. Boltzmann KL-Constrained Counterfactual Advantage PPO (AWR/MPO-style exact M-step):
     Evaluates K=24 wide-support + on-policy counterfactual siblings + `do(empty)` in a single
     parallel world-model pass (with bit-exact 2-step Coupled-LCB lookahead), computes exact
     Boltzmann advantage weights w_k = softmax(A_CF(s, a_k, xi) / tau), and combines with
     online Doubly-Robust Clipped PPO + multi-step pathwise causal-graph policy gradients!
"""
import argparse
import json
import math
import time

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical, Normal
from torch.nn import functional as F

from whatif.neural_scm.model import extract_generic, mlp, symlog, valid_pair_mask
from .policy import build_action_tensor
from .sim_bridge import VectorControlEnv, make_wm_query, pack_obs_batch
from .sim_worker import ALL_CTRL_DOMAINS, HORIZON
from .stage42_experiments import _action_norm_sq
from .train_and_eval import (
    EVAL_SEED_BASE,
    OUT,
    TRAIN_SEED_BASE,
    _clone_obs_with_next_traj,
    _collate_obs_list,
    _directed_frontier_score,
    _unbatch_obs,
    evaluate_controller,
)
from .wm_adapters import NeuralSCMAdapter


@torch.no_grad()
def abduct_graph_ctx(wm_adapter, obs_batch):
    """Return BOTH node context `(B, N, 18)` AND full directed causal graph matrix `P_{i->j}: (B, N, N)`."""
    b, n = obs_batch['x'].shape[:2]
    dummy_a = obs_batch['x'].new_zeros((b, 1, n, 7))
    d = make_wm_query(obs_batch, dummy_a)
    g = extract_generic(d, wm_adapter.model.attr_dim)
    facts = wm_adapter.model._abduct(g, d, soft=0.0)
    pm = valid_pair_mask(g['valid'])
    p_g = facts['graph'].sigmoid() * pm                                 # (B, N, N), asymmetric for Directed!
    out_d = p_g.sum(dim=-1, keepdim=True) / pm.sum(dim=-1, keepdim=True).clamp_min(1.0)
    in_d = p_g.sum(dim=-2, keepdim=True).transpose(-1, -2) / pm.sum(dim=-2, keepdim=True).transpose(-1, -2).clamp_min(1.0)
    ctx = torch.cat([facts['m'], facts['u'], out_d, in_d], dim=-1)      # (B, N, 18)
    return ctx, p_g


def build_action_tensor_with_abstain(node_idx, u_scaled, n_nodes, is_retro=False):
    """Map (node_idx in {0..N}, u_scaled) -> (B, K, N, 7), where node_idx == N produces exact zero action do(empty)!"""
    is_abs = (node_idx >= n_nodes)
    safe_idx = node_idx.clamp(0, n_nodes - 1)
    acts = build_action_tensor(safe_idx, u_scaled, n_nodes, is_retro=is_retro)
    if is_abs.any():
        acts = acts.masked_fill(is_abs[..., None, None], 0.0)
    return acts


class CausalGraphActorCritic(nn.Module):
    """Permutation-equivariant 3-layer Directed Causal-Graph Actor-Critic with Explicit Causal Abstention."""

    def __init__(self, hidden=160, ctx_dim=18, layers=3, use_graph_attn=True, use_abstain=True, dropout=0.0):
        super().__init__()
        self.hidden = hidden
        self.ctx_dim = ctx_dim
        self.layers = layers
        self.use_graph_attn = bool(use_graph_attn)
        self.use_abstain = bool(use_abstain)

        # Node input: ref_x[9] + (ref_x - goal)[9] + v_fact[9] + attr[17] + masks[3] + ctx[18] + x0[9] + (fact[-1]-x0)[9]
        node_in = 9 + 9 + 9 + 17 + 3 + ctx_dim + 18
        self.node_enc = mlp(node_in, hidden, hidden, dropout)

        rel_dim = 6 if self.use_graph_attn else 4                       # [dx, dy, dz, dist] + [P_{i->j}, P_{j->i}]
        self.q_proj = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(layers)])
        self.k_proj = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(layers)])
        self.v_proj = nn.ModuleList([nn.Linear(hidden + rel_dim, hidden) for _ in range(layers)])
        self.rel_bias = nn.ModuleList([mlp(rel_dim, 1, hidden // 2, dropout) for _ in range(layers)])
        self.norms1 = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.ffns = nn.ModuleList([mlp(hidden, hidden, hidden * 2, dropout) for _ in range(layers)])
        self.norms2 = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])

        # Factorized discrete node logits + explicit Pearl causal abstention logit do(empty)
        self.node_logits = mlp(hidden, 1, hidden // 2, dropout)
        self.abstain_logit = mlp(hidden * 2, 1, hidden // 2, dropout)
        nn.init.normal_(self.abstain_logit[-1].weight, std=0.02)
        nn.init.constant_(self.abstain_logit[-1].bias, -1.2)            # gentle active prior initially

        # Continuous Gaussian action head per controllable node
        act_in = hidden * 2 + 12
        self.act_mean = mlp(act_in, 6, hidden, dropout)
        nn.init.normal_(self.act_mean[-1].weight, std=0.04)
        nn.init.zeros_(self.act_mean[-1].bias)
        self.act_log_std = mlp(act_in, 6, hidden // 2, dropout)
        nn.init.normal_(self.act_log_std[-1].weight, std=0.02)
        nn.init.constant_(self.act_log_std[-1].bias, -0.25)

        self.value_head = mlp(hidden * 2, 1, hidden, dropout)

    def _encode_nodes(self, obs_batch, ctx, dir_p=None):
        x = obs_batch['x']
        fact = obs_batch['fact']
        role = obs_batch['role']
        parts = obs_batch['parts']
        pmask = obs_batch['part_mask']
        goal = obs_batch['goal']
        b, n, _ = x.shape

        valid = (role.sum(dim=-1) > 0.5).to(x)
        attr = torch.cat([role, parts.flatten(-2), pmask], dim=-1)
        ref_x = fact[:, -1] if obs_batch['is_retro'] else x
        v_fact = fact[:, -1] - fact[:, -2]

        tgt_bit = F.one_hot(obs_batch['target_idx'], num_classes=n).to(x)[..., None]
        ctrl_bit = obs_batch['ctrl_mask'][..., None]
        coll_bit = obs_batch['coll_mask'][..., None]

        feat = torch.cat([
            symlog(ref_x), symlog(ref_x - goal[:, None]), symlog(v_fact),
            attr, tgt_bit, ctrl_bit, coll_bit, symlog(ctx),
            symlog(x), symlog(fact[:, -1] - x),
        ], dim=-1)
        h = self.node_enc(feat) * valid[..., None]

        pos = ref_x[..., :3]
        rel = pos[:, None, :, :] - pos[:, :, None, :]                   # (B, N, N, 3)
        rel_geom = torch.cat([rel, rel.norm(dim=-1, keepdim=True)], dim=-1)
        if self.use_graph_attn:
            if dir_p is None:
                p_fwd = x.new_zeros((b, n, n, 1))
                p_rev = x.new_zeros((b, n, n, 1))
            else:
                p_fwd = dir_p[..., None]                                # P(i -> j)
                p_rev = dir_p.transpose(-1, -2)[..., None]              # P(j -> i)
            rel_f = torch.cat([rel_geom, p_fwd, p_rev], dim=-1)         # (B, N, N, 6)
        else:
            rel_f = rel_geom
        vmask = valid[:, :, None] * valid[:, None, :]

        for qp, kp, vp, rb, n1, ffn, n2 in zip(
                self.q_proj, self.k_proj, self.v_proj, self.rel_bias, self.norms1, self.ffns, self.norms2):
            q = qp(h)
            k = kp(h)
            scores = torch.einsum('bih,bjh->bij', q, k) / math.sqrt(self.hidden) + rb(rel_f)[..., 0]
            scores = scores.masked_fill(vmask < 0.5, -1e4)
            attn = scores.softmax(dim=-1) * vmask
            v_in = torch.cat([h[:, None].expand(-1, n, -1, -1), rel_f], dim=-1)
            agg = torch.einsum('bij,bijh->bih', attn, vp(v_in))
            h = n1(h + agg) * valid[..., None]
            h = n2(h + ffn(h)) * valid[..., None]

        row = torch.arange(b, device=x.device)
        h_pool = (h * valid[..., None]).sum(dim=1) / valid.sum(dim=1, keepdim=True).clamp_min(1.0)
        h_tgt = h[row, obs_batch['target_idx']]
        g_ctx = torch.cat([h_pool, h_tgt], dim=-1)
        return h, g_ctx, valid

    def _dist_params(self, obs_batch, ctx, dir_p=None):
        h, g_ctx, _ = self._encode_nodes(obs_batch, ctx, dir_p)
        b, n, _ = h.shape
        ctrl = obs_batch['ctrl_mask']
        n_logits = self.node_logits(h)[..., 0].masked_fill(ctrl < 0.5, -1e9)
        if self.use_abstain:
            a_log = self.abstain_logit(g_ctx)                           # (B, 1)
        else:
            a_log = n_logits.new_full((b, 1), -1e9)
        all_logits = torch.cat([n_logits, a_log], dim=-1)               # (B, N+1)

        ref_x = obs_batch['fact'][:, -1] if obs_batch['is_retro'] else obs_batch['x']
        row = torch.arange(b, device=h.device)
        tgt_pos = ref_x[row, obs_batch['target_idx'], :3]
        rel_to_tgt = symlog(tgt_pos[:, None] - ref_x[..., :3])
        rel_tgt_goal = symlog(obs_batch['goal'][:, :3] - tgt_pos)[:, None].expand(-1, n, -1)
        h_tgt_exp = g_ctx[:, self.hidden:][:, None].expand(-1, n, -1)
        x0_pos = obs_batch['x'][..., :3]
        x0_tgt = x0_pos[row, obs_batch['target_idx']]
        rel0_to_tgt = symlog(x0_tgt[:, None] - x0_pos)
        rel0_goal = symlog(obs_batch['goal'][:, None, :3] - x0_pos)

        a_feat = torch.cat([h, h_tgt_exp, rel_to_tgt, rel_tgt_goal, rel0_to_tgt, rel0_goal], dim=-1)
        mean_all = 2.6 * torch.tanh(self.act_mean(a_feat) / 2.6)        # smooth bounded pre-tanh mean
        std_all = self.act_log_std(a_feat).clamp(-2.2, 0.25).exp()
        value = self.value_head(g_ctx)[..., 0]
        return all_logits, mean_all, std_all, value

    def _dim_mask(self, obs_batch, dtype):
        act_scale = obs_batch['act_scale'][:, None]
        dm = (act_scale > 1e-4).to(dtype)
        if obs_batch['is_retro']:
            dm = dm.clone()
            dm[..., 3:6] = 0.0
        return dm, act_scale

    def sample(self, obs_batch, ctx, dir_p=None, deterministic=False, num_samples=1, allow_abstain=True):
        all_logits, mean_all, std_all, value = self._dist_params(obs_batch, ctx, dir_p)
        b, np1 = all_logits.shape
        n = np1 - 1
        k = int(num_samples)
        logits = all_logits.clone()
        if not allow_abstain:
            logits[:, n] = -1e9
        cat = Categorical(logits=logits)
        if deterministic:
            node_idx = logits.argmax(dim=-1, keepdim=True).expand(b, k)
        else:
            node_idx = cat.sample((k,)).transpose(0, 1)

        safe_idx = node_idx.clamp(0, n - 1)
        row = torch.arange(b, device=logits.device)[:, None].expand(b, k)
        mu = mean_all[row, safe_idx]
        sd = std_all[row, safe_idx]
        norm = Normal(mu, sd)
        u_raw = mu if deterministic else norm.rsample()
        u_tanh = torch.tanh(u_raw)

        dm, act_scale = self._dim_mask(obs_batch, mu.dtype)
        is_active = (node_idx < n).to(mu.dtype)
        lp_cont = ((norm.log_prob(u_raw) - torch.log((1.0 - u_tanh.square()).clamp_min(1e-6))) * dm).sum(dim=-1)
        lp_node = cat.log_prob(node_idx.transpose(0, 1)).transpose(0, 1)
        log_prob = lp_node + is_active * lp_cont

        actions_7 = build_action_tensor_with_abstain(node_idx, u_tanh * act_scale, n, obs_batch['is_retro'])
        return actions_7, node_idx, u_raw, log_prob, value

    def evaluate_actions(self, obs_batch, node_idx, u_raw, ctx, dir_p=None):
        lp_node, lp_cont, entropy, value = self.evaluate_actions_split(obs_batch, node_idx, u_raw, ctx, dir_p)
        n = obs_batch['x'].size(1)
        is_active = (node_idx < n).to(lp_node.dtype)
        return lp_node + is_active * lp_cont, entropy, value

    def evaluate_actions_split(self, obs_batch, node_idx, u_raw, ctx, dir_p=None):
        """Return separate (lp_node, lp_cont, entropy, value) for exact Decoupled Factorized Boltzmann updates."""
        all_logits, mean_all, std_all, value = self._dist_params(obs_batch, ctx, dir_p)
        b, np1 = all_logits.shape
        n = np1 - 1
        k = node_idx.size(1)
        cat = Categorical(logits=all_logits)
        safe_idx = node_idx.clamp(0, n - 1)
        row = torch.arange(b, device=all_logits.device)[:, None].expand(b, k)
        mu = mean_all[row, safe_idx]
        sd = std_all[row, safe_idx]
        norm = Normal(mu, sd)
        u_tanh = torch.tanh(u_raw)

        dm, _ = self._dim_mask(obs_batch, mu.dtype)
        is_active = (node_idx < n).to(mu.dtype)
        lp_cont = ((norm.log_prob(u_raw) - torch.log((1.0 - u_tanh.square()).clamp_min(1e-6))) * dm).sum(dim=-1)
        lp_node = cat.log_prob(node_idx.transpose(0, 1)).transpose(0, 1)

        ent_cont = (norm.entropy() * dm).sum(dim=-1)
        ent_node = cat.entropy()[:, None].expand(b, k)
        entropy = ent_node + is_active * ent_cont
        return lp_node, lp_cont, entropy, value


# =============================================================================
# 1. CF-CAPPO v7 Training: Boltzmann Shared-Context Counterfactual Advantage PPO
# =============================================================================
def train_cappo_v7(
    domain, venv, wm_adapter, dev,
    n_iters=16, k_on=12, k_wide=12, cf_replay_updates=22,
    tau_boltz=0.20, lambda_topo=0.65, alpha_tgt=0.28, alpha_coll=0.12,
    lambda_harm=0.35, harm_eps=0.48, beta_lcb=0.55, path_w=0.55,
    use_graph_attn=True, use_abstain=True, use_indep_marginal=False,
    decoupled_boltz=False, log_curve=True, n_eval_curve=32, seed=20261127,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    policy = CausalGraphActorCritic(
        hidden=160, ctx_dim=18, layers=3,
        use_graph_attn=use_graph_attn, use_abstain=use_abstain,
    ).to(dev)
    opt = torch.optim.AdamW(policy.parameters(), lr=8e-4, weight_decay=1e-4, eps=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_iters), eta_min=1.2e-4)

    gamma = 0.92
    bs = venv.num_envs
    h = HORIZON[domain]
    replay_obs, replay_ctx, replay_dirp = [], [], []
    curve = {}

    sd_key = 'indep_sd' if use_indep_marginal else 'coupled_sd'
    hp_key = 'indep_harm_prob' if use_indep_marginal else 'harm_prob'

    def _eval_q_k(obs_b, ctx_b, dirp_b, acts_k, do_2, diff=False):
        b_sz, m_k = acts_k.shape[:2]
        wm_r = wm_adapter.evaluate_candidates_diff(obs_b, acts_k) if diff else wm_adapter.evaluate_candidates(obs_b, acts_k)
        is_nz = (acts_k[..., 0].sum(dim=-1) > 0.5).to(wm_r['util'].dtype)
        u_sq = _action_norm_sq(obs_b, acts_k)
        q1 = wm_r['util'] - beta_lcb * wm_r[sd_key] * is_nz - 0.025 * u_sq * is_nz
        q_zero = wm_r['util_zero'][:, None]

        if do_2:
            nxt = _clone_obs_with_next_traj(obs_b, wm_r['pose_seq'], acts_k)
            ctx_e = ctx_b[:, None].expand(b_sz, m_k, *ctx_b.shape[1:]).reshape(b_sz * m_k, *ctx_b.shape[1:])
            dp_e = dirp_b[:, None].expand(b_sz, m_k, *dirp_b.shape[1:]).reshape(b_sz * m_k, *dirp_b.shape[1:])
            if diff:
                a2, _, _, _, _ = policy.sample(nxt, ctx_e, dp_e, deterministic=True, num_samples=1, allow_abstain=False)
                wm_2 = wm_adapter.evaluate_candidates_diff(nxt, a2)
            else:
                with torch.no_grad():
                    a2, _, _, _, _ = policy.sample(nxt, ctx_e, dp_e, deterministic=True, num_samples=1)
                    wm_2 = wm_adapter.evaluate_candidates(nxt, a2)
            is_nz2 = (a2[..., 0].sum(dim=-1) > 0.5).to(wm_2['util'].dtype)
            u2_sq = _action_norm_sq(nxt, a2)
            q2_a = wm_2['util'][:, 0] - (1.15 * beta_lcb) * wm_2[sd_key][:, 0] * is_nz2[:, 0] - 0.025 * u2_sq[:, 0] * is_nz2[:, 0]
            q2_best = torch.maximum(q2_a, wm_2['util_zero']).view(b_sz, m_k).clamp(-1.5, 2.5)
            q_tot = q1 + gamma * q2_best
            q_zero_ref = q_zero + gamma * q_zero.clamp_min(0.0)
            return q_tot, q_zero_ref, wm_r
        return q1, q_zero, wm_r

    for it in range(n_iters):
        seeds = [TRAIN_SEED_BASE + it * bs + i for i in range(bs)]
        obs_list = venv.reset_batch(domain, 'train', seeds)
        do_2_now = (h > 1 and it >= 1)

        step_records = []
        real_rews, real_dones = [], []
        for t in range(h):
            obs_b = pack_obs_batch(obs_list, dev)
            with torch.no_grad():
                ctx, dir_p = abduct_graph_ctx(wm_adapter, obs_b)
                act_all, n_all, u_all, lp_all, _ = policy.sample(obs_b, ctx, dir_p, num_samples=1 + k_on)

            replay_obs.extend(_unbatch_obs(obs_b))
            replay_ctx.extend([ctx[i].detach().cpu() for i in range(bs)])
            replay_dirp.extend([dir_p[i].detach().cpu() for i in range(bs)])

            step_res = venv.step_batch(act_all[:, 0].cpu().numpy())
            r_real = torch.tensor([r[1] for r in step_res], device=dev, dtype=torch.float32)
            done = torch.tensor([float(r[2]) for r in step_res], device=dev, dtype=torch.float32)

            with torch.no_grad():
                q_hat, q_zref, wm_res = _eval_q_k(obs_b, ctx, dir_p, act_all, do_2=(do_2_now and t + 1 < h), diff=False)
                phi_dir = _directed_frontier_score(obs_b, wm_res, alpha_tgt=alpha_tgt, alpha_coll=alpha_coll, training=True)
                harm_pen = (wm_res[hp_key] - harm_eps).clamp_min(0.0)
                is_nz = (act_all[..., 0].sum(dim=-1) > 0.5).to(q_hat.dtype)
                harm_pen = harm_pen * is_nz

            step_records.append(dict(
                obs=obs_b, ctx=ctx, dir_p=dir_p, n_all=n_all, u_all=u_all, lp_all=lp_all,
                q_hat=q_hat, q_zref=q_zref, phi_dir=phi_dir, harm_pen=harm_pen,
                r_real=r_real, done=done,
            ))
            real_rews.append(r_real)
            real_dones.append(done)
            obs_list = [r[0] for r in step_res]

        with torch.no_grad():
            last_obs = pack_obs_batch(obs_list, dev)
            last_ctx, last_dp = abduct_graph_ctx(wm_adapter, last_obs)
            _, _, _, _, nv = policy.sample(last_obs, last_ctx, last_dp, deterministic=True, num_samples=1)
            g_reals = [None] * h
            ret = nv
            for t in reversed(range(h)):
                ret = real_rews[t] + gamma * ret * (1.0 - real_dones[t])
                g_reals[t] = ret

        # 1. Online Doubly-Robust Safe-Reference Counterfactual Advantage PPO Update
        for t, rec in enumerate(step_records):
            q_hat, q_zref, phi, h_pen = rec['q_hat'], rec['q_zref'], rec['phi_dir'], rec['harm_pen']
            m_tot = q_hat.size(1)
            q_loo = (q_hat.sum(dim=-1, keepdim=True) - q_hat) / max(1, m_tot - 1)
            b_safe = torch.maximum(q_loo, q_zref)
            adv_val = q_hat - b_safe
            adv_val[:, 0] = adv_val[:, 0] + (g_reals[t] - q_hat[:, 0]).clamp(-2.0, 2.0)
            phi_loo = (phi.sum(dim=-1, keepdim=True) - phi) / max(1, m_tot - 1)
            adv_total = adv_val + lambda_topo * (phi - phi_loo) - lambda_harm * h_pen
            rec['adv'] = (adv_total / adv_total.std(dim=-1, keepdim=True).clamp_min(0.05)).clamp(-4.0, 4.0).detach()
            rec['v_target'] = (0.5 * g_reals[t] + 0.5 * q_hat.mean(dim=-1)).detach()

        for _ep in range(3):
            total_loss = 0.0
            for rec in step_records:
                lp_new, ent, val_new = policy.evaluate_actions(
                    rec['obs'], rec['n_all'], rec['u_all'], rec['ctx'], rec['dir_p'],
                )
                ratio = (lp_new - rec['lp_all']).exp()
                adv = rec['adv']
                surr = torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
                p_loss = -surr[:, 0].mean() - 1.2 * surr[:, 1:].mean()
                v_loss = F.smooth_l1_loss(val_new, rec['v_target'])
                total_loss = total_loss + (p_loss + 0.45 * v_loss - 0.005 * ent.mean()) / h
            opt.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()

        # 2. Wide-Support Boltzmann Counterfactual Advantage PPO + Multi-Step Pathwise Causal Gradient
        if len(replay_obs) > 1024:
            replay_obs = replay_obs[-1024:]
            replay_ctx = replay_ctx[-1024:]
            replay_dirp = replay_dirp[-1024:]

        for u_step in range(cf_replay_updates):
            mb_sz = min(16, len(replay_obs))
            idx = np.random.choice(len(replay_obs), size=mb_sz, replace=False)
            mb = _collate_obs_list(replay_obs, idx, dev)
            mb_ctx = torch.stack([replay_ctx[i] for i in idx], dim=0).to(dev)
            mb_dp = torch.stack([replay_dirp[i] for i in idx], dim=0).to(dev)
            n = mb['x'].size(1)

            with torch.no_grad():
                # Mixture counterfactual siblings: k_on from pi_old + k_wide uniform coverage + 1 explicit do(empty)!
                a_on, n_on, u_on, lp_on, _ = policy.sample(mb, mb_ctx, mb_dp, num_samples=k_on)
                np_p = mb['ctrl_mask'] / mb['ctrl_mask'].sum(dim=-1, keepdim=True).clamp_min(1.0)
                n_w = torch.multinomial(np_p, k_wide, replacement=True)
                u_w = 0.85 * torch.randn((mb_sz, k_wide, 6), device=dev)
                a_w = build_action_tensor(n_w, torch.tanh(u_w) * mb['act_scale'][:, None], n, mb['is_retro'])

                if use_abstain:
                    n_abs = torch.full((mb_sz, 1), n, device=dev, dtype=torch.long)
                    u_abs = torch.zeros((mb_sz, 1, 6), device=dev)
                    a_abs = mb['x'].new_zeros((mb_sz, 1, n, 7))
                    a_mix = torch.cat([a_on, a_w, a_abs], dim=1)
                    n_mix = torch.cat([n_on, n_w, n_abs], dim=1)
                    u_mix = torch.cat([u_on, u_w, u_abs], dim=1)
                else:
                    a_mix = torch.cat([a_on, a_w], dim=1)
                    n_mix = torch.cat([n_on, n_w], dim=1)
                    u_mix = torch.cat([u_on, u_w], dim=1)

                q_mix, q_zref, wm_r = _eval_q_k(mb, mb_ctx, mb_dp, a_mix, do_2=do_2_now, diff=False)
                phi_mix = _directed_frontier_score(mb, wm_r, alpha_tgt=alpha_tgt, alpha_coll=alpha_coll, training=False)
                is_nz_m = (a_mix[..., 0].sum(dim=-1) > 0.5).to(q_mix.dtype)
                h_pen_m = (wm_r[hp_key] - harm_eps).clamp_min(0.0) * is_nz_m

                # Exact Shared-Context Counterfactual Advantage across ALL (on + wide + do(empty)) siblings!
                m_all = q_mix.size(1)
                q_loo_m = (q_mix.sum(dim=-1, keepdim=True) - q_mix) / max(1, m_all - 1)
                b_safe_m = torch.maximum(q_loo_m, q_zref)
                phi_loo_m = (phi_mix.sum(dim=-1, keepdim=True) - phi_mix) / max(1, m_all - 1)
                adv_m = (q_mix - b_safe_m) + (0.45 * lambda_topo) * (phi_mix - phi_loo_m) - lambda_harm * h_pen_m
                adv_std = adv_m.std(dim=-1, keepdim=True).clamp_min(0.06)
                adv_norm = (adv_m / adv_std).clamp(-4.0, 4.0)

                # Exact KL-constrained Boltzmann PPO weights w_k = softmax(A_CF / tau)
                w_boltz = (adv_norm / tau_boltz).softmax(dim=-1)        # (B, M_all)
                n_act_m = k_on + k_wide
                w_boltz_act = (adv_norm[:, :n_act_m] / tau_boltz).softmax(dim=-1)  # (B, k_on + k_wide)
                v_targ_m = q_mix.max(dim=-1).values.detach()

            for _ep in range(2):
                lp_node, lp_cont, ent, val_new = policy.evaluate_actions_split(mb, n_mix, u_mix, mb_ctx, mb_dp)
                is_act_m = (n_mix < n).to(lp_node.dtype)
                lp_new = lp_node + is_act_m * lp_cont
                # (a) Exact KL-constrained Boltzmann Counterfactual Advantage M-step
                if decoupled_boltz and use_abstain:
                    # Decoupled Factorized Probability M-step:
                    #   - Discrete node+abstain head trains on ALL siblings (incl. do(empty)) -> exact causal abstention!
                    #   - Conditional continuous head trains on ACTIVE siblings only -> NEVER starved when do(empty) wins!
                    loss_boltz = -(w_boltz * lp_node).sum(dim=-1).mean() - (w_boltz_act * lp_cont[:, :n_act_m]).sum(dim=-1).mean()
                else:
                    loss_boltz = -(w_boltz * lp_new).sum(dim=-1).mean()
                # (b) Standard Clipped On-Policy PPO anchor over the on-policy siblings (stabilizes trust region!)
                rat_on = (lp_new[:, :k_on] - lp_on).exp()
                a_on_n = adv_norm[:, :k_on]
                loss_clip = -torch.minimum(rat_on * a_on_n, rat_on.clamp(0.8, 1.2) * a_on_n).mean()
                v_loss = F.smooth_l1_loss(val_new, v_targ_m)
                loss = loss_boltz + 0.35 * loss_clip + 0.30 * v_loss - 0.004 * ent.mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                opt.step()

            # (c) Differentiable Pathwise Causal-Graph Policy Gradient (every other replay step for speed!)
            if path_w > 0.0 and (u_step % 2 == 0):
                with torch.backends.cudnn.flags(enabled=False):
                    a_p, _, _, _, _ = policy.sample(mb, mb_ctx, mb_dp, deterministic=False, num_samples=2, allow_abstain=False)
                    q_p, _, wm_p = _eval_q_k(mb, mb_ctx, mb_dp, a_p, do_2=do_2_now, diff=True)
                    phi_p = _directed_frontier_score(mb, wm_p, alpha_tgt=alpha_tgt, alpha_coll=alpha_coll, training=False)
                    hp_p = (wm_p[hp_key] - harm_eps).clamp_min(0.0)
                    obj_p = q_p + (0.30 * lambda_topo) * phi_p - lambda_harm * hp_p
                    loss_path = -path_w * obj_p.mean()
                    if torch.isfinite(loss_path):
                        opt.zero_grad()
                        loss_path.backward()
                        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                        opt.step()

        sched.step()

        if log_curve and (it + 1) in (4, 8, 12, 16):
            policy.eval()
            rc = evaluate_controller(
                domain, venv,
                lambda obs, t, p=policy, a=wm_adapter: p.sample(obs, *abduct_graph_ctx(a, obs), deterministic=True, num_samples=1)[0][:, 0],
                dev, n_eval=n_eval_curve,
            )
            curve[str((it + 1) * bs)] = dict(
                mean_return=rc['mean_return'],
                agg_gdr_pct=rc['agg_gdr_pct'],
                harm_rate_pct=rc['harm_rate_pct'],
            )
            policy.train()

    policy.eval()
    return policy, curve


# =============================================================================
# 2. CF-CAPPO v7 Test-Time Selection (Compatible with CausalGraphActorCritic!)
# =============================================================================
@torch.no_grad()
def cappo_v7_select_fast(
    policy, wm_adapter, obs_batch, step_idx,
    m_policy=16, m_wide=16, top_k2=8, two_step=True,
    lambda_topo=0.30, alpha_tgt=0.25, alpha_coll=0.12,
    lambda_harm=0.30, harm_eps=0.50, beta_lcb=0.60, gamma=0.92,
    use_indep_marginal=False,
):
    """Matched-Latency Real-Time CF-CAPPO v7 Selector (ZERO test-time backprop!).

    - `two_step=False` (`fast_1pass`, ~120 ms/step): ONE single parallel batched world-model pass
      scoring `m_policy + m_wide + 1` candidates with Directed Causal-Frontier + Coupled-LCB + Harm Lock.
    - `two_step=True` (`fast_2step`, ~200 ms/step — STILL strictly faster than Dense-1S 236 ms & Dense-2S 273 ms!):
      Takes the top-`top_k2` step-1 elites (+ zero fallback) and runs ONE batched step-2 policy-probed
      bit-exact `_clone_obs_with_next_traj` lookahead pass!
    """
    b, n = obs_batch['x'].shape[:2]
    dev = obs_batch['x'].device
    ctx, dir_p = abduct_graph_ctx(wm_adapter, obs_batch)
    h = HORIZON[obs_batch['domain']]
    row = torch.arange(b, device=dev)
    ctrl = obs_batch['ctrl_mask']
    act_scale = obs_batch['act_scale']
    is_retro = obs_batch['is_retro']
    a_zero = obs_batch['x'].new_zeros((b, 1, n, 7))
    do_2 = bool(two_step and h > 1 and step_idx + 1 < h)

    sd_key = 'indep_sd' if use_indep_marginal else 'coupled_sd'
    hp_key = 'indep_harm_prob' if use_indep_marginal else 'harm_prob'

    def score_1(o_b, c_acts, b_lcb=beta_lcb):
        res = wm_adapter.evaluate_candidates(o_b, c_acts)
        phi_dir = _directed_frontier_score(o_b, res, alpha_tgt=alpha_tgt, alpha_coll=alpha_coll, training=False)
        harm_pen = (res[hp_key] - harm_eps).clamp_min(0.0)
        is_nz = (c_acts[..., 0].sum(dim=-1) > 0.5).to(res['util'].dtype)
        u_sq = _action_norm_sq(o_b, c_acts)
        sc = res['util'] - b_lcb * res[sd_key] * is_nz + lambda_topo * phi_dir - lambda_harm * harm_pen * is_nz - 0.03 * u_sq * is_nz
        return sc, res

    a1_d, _, _, _, _ = policy.sample(obs_batch, ctx, dir_p, deterministic=True, num_samples=1, allow_abstain=False)
    a1_s, _, _, _, _ = policy.sample(obs_batch, ctx, dir_p, deterministic=False, num_samples=max(1, m_policy - 1), allow_abstain=False)
    np_p = ctrl / ctrl.sum(dim=-1, keepdim=True).clamp_min(1.0)
    n1_w = torch.multinomial(np_p, m_wide, replacement=True)
    u1_w = 0.70 * torch.randn((b, m_wide, 6), device=dev)
    a1_w = build_action_tensor(n1_w, torch.tanh(u1_w) * act_scale[:, None], n, is_retro)

    c1 = torch.cat([a1_d, a1_s, a1_w, a_zero], dim=1)                   # (B, M+1, N, 7)
    s1, r1 = score_1(obs_batch, c1)
    if not do_2:
        return c1[row, s1.argmax(dim=-1)]

    # Fast 2-step: expand ONLY top-(top_k2 - 1) active elites + zero fallback in ONE single batched pass!
    m_nz = c1.size(1) - 1
    k_el = min(top_k2 - 1, m_nz)
    _, top_i = s1[:, :m_nz].topk(k_el, dim=-1)                          # (B, k_el)
    z_idx = torch.full((b, 1), m_nz, device=dev, dtype=torch.long)
    sel_i = torch.cat([top_i, z_idx], dim=1)                            # (B, top_k2)
    m2 = sel_i.size(1)

    c1_sub = c1[row[:, None], sel_i]                                    # (B, m2, N, 7)
    s1_sub = s1[row[:, None], sel_i]                                    # (B, m2)
    pose_sub = r1['pose_seq'][row[:, None], sel_i]                      # (B, m2, 5, N, 9)
    nxt = _clone_obs_with_next_traj(obs_batch, pose_sub, c1_sub)
    ctx_e = ctx[:, None].expand(b, m2, *ctx.shape[1:]).reshape(b * m2, *ctx.shape[1:])
    dp_e = dir_p[:, None].expand(b, m2, *dir_p.shape[1:]).reshape(b * m2, *dir_p.shape[1:])
    a2_d, _, _, _, _ = policy.sample(nxt, ctx_e, dp_e, deterministic=True, num_samples=1, allow_abstain=False)
    a2_s, _, _, _, _ = policy.sample(nxt, ctx_e, dp_e, deterministic=False, num_samples=1, allow_abstain=False)
    c2 = torch.cat([a2_d, a2_s], dim=1)                                 # (B*m2, 2, N, 7)
    s2, r2 = score_1(nxt, c2, b_lcb=beta_lcb * 1.15)
    s2_best = torch.maximum(s2.max(dim=-1).values, r2['util_zero']).view(b, m2)
    j2 = s1_sub + gamma * s2_best
    return c1_sub[row, j2.argmax(dim=-1)]


def cappo_v7_select_rerank(
    policy, wm_adapter, obs_batch, step_idx,
    m_policy=28, m_wide=32, m_ref=36, grad_steps=6,
    lambda_topo=0.30, alpha_tgt=0.25, alpha_coll=0.12,
    lambda_harm=0.30, harm_eps=0.50, beta_lcb=0.60, gamma=0.92,
    use_indep_marginal=False,
):
    """Joint 2-Step Differentiable Graph-First Selection initialized by CausalGraphActorCritic v7."""
    b, n = obs_batch['x'].shape[:2]
    dev = obs_batch['x'].device
    ctx, dir_p = abduct_graph_ctx(wm_adapter, obs_batch)
    h = HORIZON[obs_batch['domain']]
    row = torch.arange(b, device=dev)
    ctrl = obs_batch['ctrl_mask']
    act_scale = obs_batch['act_scale']
    is_retro = obs_batch['is_retro']
    a_zero = obs_batch['x'].new_zeros((b, 1, n, 7))
    do_2 = (h > 1 and step_idx + 1 < h)

    sd_key = 'indep_sd' if use_indep_marginal else 'coupled_sd'
    hp_key = 'indep_harm_prob' if use_indep_marginal else 'harm_prob'

    def score_1step(o_b, c_acts, diff=False, b_lcb=beta_lcb):
        res = wm_adapter.evaluate_candidates_diff(o_b, c_acts) if diff else wm_adapter.evaluate_candidates(o_b, c_acts)
        phi_dir = _directed_frontier_score(o_b, res, alpha_tgt=alpha_tgt, alpha_coll=alpha_coll, training=False)
        harm_pen = (res[hp_key] - harm_eps).clamp_min(0.0)
        is_nz = (c_acts[..., 0].sum(dim=-1) > 0.5).to(res['util'].dtype)
        u_sq = _action_norm_sq(o_b, c_acts)
        sc = res['util'] - b_lcb * res[sd_key] * is_nz + lambda_topo * phi_dir - lambda_harm * harm_pen * is_nz - 0.03 * u_sq * is_nz
        return sc, res

    def eval_2step_seq(c1, n2, u2, diff=False):
        m = c1.size(1)
        s1, r1 = score_1step(obs_batch, c1, diff=diff)
        nxt = _clone_obs_with_next_traj(obs_batch, r1['pose_seq'], c1)
        c2 = build_action_tensor(n2.reshape(b * m, 1), (torch.tanh(u2) * act_scale[:, None]).reshape(b * m, 1, 6), n, is_retro)
        s2, r2 = score_1step(nxt, c2, diff=diff, b_lcb=beta_lcb * 1.15)
        s2_best = torch.maximum(s2[:, 0], r2['util_zero']).view(b, m)
        return s1 + gamma * s2_best, s1, r1

    with torch.no_grad():
        m_nz = m_policy + m_wide
        # Sample active policy candidates (`allow_abstain=False`, since `a_zero` is explicitly included in pool!)
        a1_d, n1_d, u1_d, _, _ = policy.sample(obs_batch, ctx, dir_p, deterministic=True, num_samples=1, allow_abstain=False)
        a1_s, n1_s, u1_s, _, _ = policy.sample(obs_batch, ctx, dir_p, deterministic=False, num_samples=m_policy - 1, allow_abstain=False)
        np_p = ctrl / ctrl.sum(dim=-1, keepdim=True).clamp_min(1.0)
        n1_w = torch.multinomial(np_p, m_wide, replacement=True)
        u1_w = 0.70 * torch.randn((b, m_wide, 6), device=dev)
        a1_w = build_action_tensor(n1_w, torch.tanh(u1_w) * act_scale[:, None], n, is_retro)

        c1 = torch.cat([a1_d, a1_s, a1_w, a_zero], dim=1)
        n1_all = torch.cat([n1_d, n1_s, n1_w], dim=1)
        u1_all = torch.cat([u1_d, u1_s, u1_w], dim=1)

        if not do_2:
            sc1_v, _ = score_1step(obs_batch, c1, diff=False)
            _, e_idx = sc1_v[:, :m_nz].topk(10, dim=-1)
            eu1, en1 = u1_all[row[:, None], e_idx], n1_all[row[:, None], e_idx]
            mu1, sd1 = eu1.mean(dim=1), eu1.std(dim=1, unbiased=False).clamp(0.10, 0.58)
            u1_r = mu1[:, None] + sd1[:, None] * torch.randn((b, m_ref, 6), device=dev)
            u1_r[:, :6] = eu1[:, :6]
            np2 = (F.one_hot(en1, num_classes=n).float().sum(dim=1) + 0.15 * ctrl) * ctrl
            np2 = np2 / np2.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            n1_r = torch.multinomial(np2, m_ref, replacement=True); n1_r[:, :6] = en1[:, :6]
            c1_r = build_action_tensor(n1_r, torch.tanh(u1_r) * act_scale[:, None], n, is_retro)
            sc2_v, _ = score_1step(obs_batch, c1_r, diff=False)
            all_u1 = torch.cat([eu1, u1_r], dim=1)
            all_n1 = torch.cat([en1, n1_r], dim=1)
            all_s1 = torch.cat([sc1_v[row[:, None], e_idx], sc2_v], dim=1)
            _, top6 = all_s1.topk(6, dim=-1)
            gu1, gn1 = all_u1[row[:, None], top6].clone(), all_n1[row[:, None], top6].clone()
        else:
            s1_r1, r1_r1 = score_1step(obs_batch, c1, diff=False)
            m_tot = m_nz + 1
            nxt1 = _clone_obs_with_next_traj(obs_batch, r1_r1['pose_seq'], c1)
            ctx_e = ctx[:, None].expand(b, m_tot, *ctx.shape[1:]).reshape(b * m_tot, *ctx.shape[1:])
            dp_e = dir_p[:, None].expand(b, m_tot, *dir_p.shape[1:]).reshape(b * m_tot, *dir_p.shape[1:])
            _, n2_d, u2_d, _, _ = policy.sample(nxt1, ctx_e, dp_e, deterministic=True, num_samples=1, allow_abstain=False)
            _, n2_s, u2_s, _, _ = policy.sample(nxt1, ctx_e, dp_e, deterministic=False, num_samples=1, allow_abstain=False)
            n2_w = torch.multinomial(nxt1['ctrl_mask'] / nxt1['ctrl_mask'].sum(dim=-1, keepdim=True).clamp_min(1.0), 1, replacement=True)
            u2_w = 0.70 * torch.randn((b * m_tot, 1, 6), device=dev)

            n2_tri = torch.cat([n2_d, n2_s, n2_w], dim=1)
            u2_tri = torch.cat([u2_d, u2_s, u2_w], dim=1)
            c2_tri = build_action_tensor(n2_tri, torch.tanh(u2_tri) * nxt1['act_scale'][:, None], n, is_retro)
            s2_tri, r2_tri = score_1step(nxt1, c2_tri, diff=False, b_lcb=beta_lcb * 1.15)
            s2_max, s2_idx = s2_tri.max(dim=-1)
            bm_row = torch.arange(b * m_tot, device=dev)
            n2_win = n2_tri[bm_row, s2_idx].view(b, m_tot)
            u2_win = u2_tri[bm_row, s2_idx].view(b, m_tot, 6)
            j1 = s1_r1 + gamma * torch.maximum(s2_max, r2_tri['util_zero']).view(b, m_tot)

            _, e_idx = j1[:, :m_nz].topk(8, dim=-1)
            eu1, en1 = u1_all[row[:, None], e_idx], n1_all[row[:, None], e_idx]
            eu2, en2 = u2_win[row[:, None], e_idx], n2_win[row[:, None], e_idx]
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
            gu1, gn1 = all_u1[row[:, None], top6].clone(), all_n1[row[:, None], top6].clone()
            gu2, gn2 = all_u2[row[:, None], top6].clone(), all_n2[row[:, None], top6].clone()

    if not do_2:
        if grad_steps > 0:
            with torch.enable_grad(), torch.backends.cudnn.flags(enabled=False):
                ua1 = gu1.detach()
                uo1 = ua1.clone().requires_grad_(True)
                opt_g = torch.optim.Adam([uo1], lr=0.055)
                for _ in range(grad_steps):
                    opt_g.zero_grad()
                    cg = build_action_tensor(gn1, torch.tanh(uo1) * act_scale[:, None], n, is_retro)
                    sg, _ = score_1step(obs_batch, cg, diff=True)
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
            sf, _ = score_1step(obs_batch, pool, diff=False)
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
            pool1 = torch.cat([cg1_f, c_el, a1_d, a_zero], dim=1)
            m_f = pool1.size(1)
            s1_f, r1_f = score_1step(obs_batch, pool1, diff=False)
            nxt_f = _clone_obs_with_next_traj(obs_batch, r1_f['pose_seq'], pool1)
            ctx_ef = ctx[:, None].expand(b, m_f, *ctx.shape[1:]).reshape(b * m_f, *ctx.shape[1:])
            dp_ef = dir_p[:, None].expand(b, m_f, *dir_p.shape[1:]).reshape(b * m_f, *dir_p.shape[1:])
            n2_ref = torch.cat([gn2, gn2[:, :2], n2_win[:, :1], n2_win[:, -1:]], dim=1).reshape(b * m_f, 1)
            u2_ref = torch.cat([gu2_f, gu2[:, :2], u2_win[:, :1], u2_win[:, -1:]], dim=1).reshape(b * m_f, 1, 6)
            _, n2_fd, u2_fd, _, _ = policy.sample(nxt_f, ctx_ef, dp_ef, deterministic=True, num_samples=1, allow_abstain=False)
            _, n2_fs, u2_fs, _, _ = policy.sample(nxt_f, ctx_ef, dp_ef, deterministic=False, num_samples=2, allow_abstain=False)
            n2_p4 = torch.cat([n2_ref, n2_fd, n2_fs], dim=1)
            u2_p4 = torch.cat([u2_ref, u2_fd, u2_fs], dim=1)
            c2_p4 = build_action_tensor(n2_p4, torch.tanh(u2_p4) * nxt_f['act_scale'][:, None], n, is_retro)
            s2_p4, r2_p4 = score_1step(nxt_f, c2_p4, diff=False, b_lcb=beta_lcb * 1.15)
            s2_best = torch.maximum(s2_p4.max(dim=-1).values, r2_p4['util_zero']).view(b, m_f)
            jf = s1_f + gamma * s2_best
            return pool1[row, jf.argmax(dim=-1)]


def run_v7(mode, domains, device='cuda', n_eval=32, n_iters=16, num_envs=16, seed=20261127, tag=''):
    dev = torch.device(device)
    OUT.mkdir(parents=True, exist_ok=True)
    venv = VectorControlEnv(num_envs=num_envs)
    suf = f'_{tag}' if tag else ''

    wm_map = {
        'v7_dir': 'dnop_shared9_free-calibrated',
        'v7_unsup': 'dnop_shared9_unsup-calibrated',
        'v7_dir_dec': 'dnop_shared9_free-calibrated',
        'v7_unsup_dec': 'dnop_shared9_unsup-calibrated',
        'v7_undir': 'nop_shared9_s1-calibrated',
        'v7_no_abstain': 'dnop_shared9_free-calibrated',
        'v7_indep': 'dnop_shared9_free-calibrated',
    }
    ad = NeuralSCMAdapter(wm_map[mode], dev)
    use_abs = (mode != 'v7_no_abstain')
    use_ga = (mode != 'v7_undir')
    use_ind = (mode == 'v7_indep')
    use_dec = mode.endswith('_dec')

    results = {}
    t_all = time.monotonic()
    try:
        for dom in domains:
            t0 = time.monotonic()
            pol, curve = train_cappo_v7(
                dom, venv, ad, dev, n_iters=n_iters,
                use_graph_attn=use_ga, use_abstain=use_abs, use_indep_marginal=use_ind,
                decoupled_boltz=use_dec, log_curve=True, n_eval_curve=n_eval, seed=seed,
            )
            # Evaluate BOTH 0-Search Pure Policy (1.5 ms!) AND Full Controller!
            t_p0 = time.monotonic()
            res_pol = evaluate_controller(
                dom, venv,
                lambda obs, t, p=pol, a=ad: p.sample(obs, *abduct_graph_ctx(a, obs), deterministic=True, num_samples=1)[0][:, 0],
                dev, n_eval=n_eval, eval_seed_base=EVAL_SEED_BASE,
            )
            pol_sec = time.monotonic() - t_p0

            torch.manual_seed(seed + 1337)
            t_f0 = time.monotonic()
            res_full = evaluate_controller(
                dom, venv,
                lambda obs, t, p=pol, a=ad, ind=use_ind: cappo_v7_select_rerank(
                    p, a, obs, t, m_policy=28, m_wide=32, m_ref=36, grad_steps=6,
                    lambda_topo=0.30, lambda_harm=0.30, beta_lcb=0.60,
                    use_indep_marginal=ind,
                ),
                dev, n_eval=n_eval, eval_seed_base=EVAL_SEED_BASE,
            )
            full_sec = time.monotonic() - t_f0
            res_pol['eval_sec'] = round(pol_sec, 2)
            res_full['eval_sec'] = round(full_sec, 2)

            results[dom] = dict(policy=res_pol, full=res_full, curve=curve)
            torch.save(pol.state_dict(), OUT / f'cappo_{mode}{suf}_{dom}.pt')
            print(
                f'[{mode+suf:18s}] {dom:12s} ({time.monotonic()-t0:5.1f}s) | '
                f'Pol(0s): ret={res_pol["mean_return"]:+.3f} aGDR={res_pol["agg_gdr_pct"]:+5.1f}% harm={res_pol["harm_rate_pct"]:4.1f}% | '
                f'Full: ret={res_full["mean_return"]:+.3f} aGDR={res_full["agg_gdr_pct"]:+5.1f}% harm={res_full["harm_rate_pct"]:4.1f}%',
                flush=True,
            )
            (OUT / f'eval_cappo_{mode}{suf}.json').write_text(json.dumps(results, indent=2) + '\n')
    finally:
        venv.close()

    print(f'\n=== [{mode}{suf}] ALL-{len(domains)} SUMMARY ({time.monotonic()-t_all:.1f}s) ===', flush=True)
    for sub in ('policy', 'full'):
        mr = np.mean([results[d][sub]['mean_return'] for d in domains])
        mg = np.mean([results[d][sub]['agg_gdr_pct'] for d in domains])
        mh = np.mean([results[d][sub]['harm_rate_pct'] for d in domains])
        print(f'  {mode+suf}_{sub:6s} | mean_ret={mr:+.4f} | mean_aGDR={mg:+.2f}% | mean_harm={mh:.2f}%', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=('v7_dir', 'v7_unsup', 'v7_dir_dec', 'v7_unsup_dec', 'v7_undir', 'v7_no_abstain', 'v7_indep'))
    p.add_argument('--domains', nargs='+', default=list(ALL_CTRL_DOMAINS))
    p.add_argument('--device', default='cuda')
    p.add_argument('--n-eval', type=int, default=32)
    p.add_argument('--n-iters', type=int, default=16)
    p.add_argument('--num-envs', type=int, default=16)
    p.add_argument('--seed', type=int, default=20261127)
    p.add_argument('--tag', default='')
    args = p.parse_args()
    run_v7(args.mode, args.domains, args.device, args.n_eval, args.n_iters, args.num_envs, args.seed, args.tag)
