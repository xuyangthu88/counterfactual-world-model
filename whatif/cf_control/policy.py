"""100% Pure-Neural, Domain-Agnostic Permutation-Equivariant Object-Centric PPO Actor-Critic.

Shared identically by model-free PPO, MBPO-PPO, and CF-CAPPO (zero benchmark-specific branches).
"""
import math

import torch
from torch import nn
from torch.distributions import Categorical, Normal
from torch.nn import functional as F

from whatif.neural_scm.model import mlp, symlog


class ObjectCentricActorCritic(nn.Module):
    """Permutation-equivariant factorized actor-critic over variable object sets N.

    Action parameterization matches the universal (N, 7) continuous control tensor:
      1. Controllable object selection i* ~ Categorical(masked logits over ctrl_mask)
      2. Continuous 6D offset u = act_scale * tanh(u_tilde), u_tilde ~ N(mu(h_{i*}), sigma^2)
    """

    def __init__(self, hidden=128, use_abducted_ctx=True, ctx_dim=18, dropout=0.0, rich_policy=False):
        super().__init__()
        self.hidden = hidden
        self.use_abducted_ctx = bool(use_abducted_ctx)
        self.ctx_dim = ctx_dim
        self.rich_policy = bool(rich_policy)

        if not self.use_abducted_ctx:
            # Matched-capacity temporal encoder over factual trajectory (for model-free PPO / SAC / MBPO-PPO)
            self.fact_step = mlp(9 + 9 + 7, hidden // 2, hidden // 2, dropout)
            self.fact_gru = nn.GRU(hidden // 2, ctx_dim, batch_first=True)

        # Per-node input: symlog(ref_x)[9] + symlog(ref_x - goal)[9] + symlog(v_fact)[9] + attr[17] + masks[3] + ctx[18]
        # When rich_policy=True, also includes symlog(x0)[9] + symlog(fact[-1] - x0)[9] so retro tasks see both t=0 & t=T!
        extra_in = 18 if self.rich_policy else 0
        node_in = 9 + 9 + 9 + 17 + 3 + ctx_dim + extra_in
        self.node_enc = mlp(node_in, hidden, hidden, dropout)

        # 2-layer relational self-attention over present objects
        self.q_proj = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(2)])
        self.k_proj = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(2)])
        self.v_proj = nn.ModuleList([nn.Linear(hidden + 4, hidden) for _ in range(2)])
        self.rel_bias = nn.ModuleList([mlp(4, 1, hidden // 2, dropout) for _ in range(2)])
        self.norms1 = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(2)])
        self.ffns = nn.ModuleList([mlp(hidden, hidden, hidden * 2, dropout) for _ in range(2)])
        self.norms2 = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(2)])

        # Factorized policy heads
        self.node_logits = mlp(hidden, 1, hidden // 2, dropout)
        # Continuous action head reads node embedding + global target context + generic relative geometry
        act_in = hidden * 2 + (12 if self.rich_policy else 6)
        self.act_mean = mlp(act_in, 6, hidden, dropout)
        nn.init.normal_(self.act_mean[-1].weight, std=0.05)
        nn.init.zeros_(self.act_mean[-1].bias)
        if self.rich_policy:
            self.act_log_std = mlp(act_in, 6, hidden // 2, dropout)
            nn.init.normal_(self.act_log_std[-1].weight, std=0.02)
            nn.init.constant_(self.act_log_std[-1].bias, -0.35)
        else:
            self.log_std = nn.Parameter(torch.full((6,), -0.15))

        # Value head (state value V(s, xi))
        self.value_head = mlp(hidden * 2, 1, hidden, dropout)

    def _encode_nodes(self, obs_batch, abducted_ctx=None):
        x = obs_batch['x']                         # (B, N, 9)
        fact = obs_batch['fact']                   # (B, 6, N, 9)
        fa = obs_batch['fa']                       # (B, N, 7)
        role = obs_batch['role']                   # (B, N, 3)
        parts = obs_batch['parts']                 # (B, N, 2, 6)
        pmask = obs_batch['part_mask']             # (B, N, 2)
        goal = obs_batch['goal']                   # (B, 9)
        b, n, _ = x.shape

        valid = (role.sum(dim=-1) > 0.5).to(x)     # (B, N)
        attr = torch.cat([role, parts.flatten(-2), pmask], dim=-1)  # (B, N, 17)
        ref_x = fact[:, -1] if obs_batch['is_retro'] else x
        v_fact = fact[:, -1] - fact[:, -2]

        tgt_bit = F.one_hot(obs_batch['target_idx'], num_classes=n).to(x)[..., None]
        ctrl_bit = obs_batch['ctrl_mask'][..., None]
        coll_bit = obs_batch['coll_mask'][..., None]

        if self.use_abducted_ctx and abducted_ctx is not None:
            ctx = abducted_ctx                     # (B, N, 18)
        else:
            # Encode factual sequence with GRU
            cur = fact[:, :-1]                     # (B, 5, N, 9)
            dv = fact[:, 1:] - cur
            fa_t = fa[:, None].expand(-1, 5, -1, -1)
            f_in = self.fact_step(torch.cat([symlog(cur), symlog(dv), fa_t], dim=-1))
            self.fact_gru.flatten_parameters()
            _, h_last = self.fact_gru(f_in.transpose(1, 2).reshape(b * n, 5, -1))
            ctx = h_last.squeeze(0).reshape(b, n, self.ctx_dim)

        feats_list = [
            symlog(ref_x),
            symlog(ref_x - goal[:, None]),
            symlog(v_fact),
            attr,
            tgt_bit, ctrl_bit, coll_bit,
            ctx,
        ]
        if self.rich_policy:
            feats_list.extend([symlog(x), symlog(fact[:, -1] - x)])
        feat = torch.cat(feats_list, dim=-1)
        h = self.node_enc(feat) * valid[..., None]

        # Pairwise relative position features (B, N, N, 4)
        pos = ref_x[..., :3]
        rel = pos[:, None, :, :] - pos[:, :, None, :]       # x_j - x_i
        rel_f = torch.cat([rel, rel.norm(dim=-1, keepdim=True)], dim=-1)
        vmask = valid[:, :, None] * valid[:, None, :]       # (B, N, N)

        for qp, kp, vp, rb, n1, ffn, n2 in zip(
                self.q_proj, self.k_proj, self.v_proj, self.rel_bias, self.norms1, self.ffns, self.norms2):
            q = qp(h)                                       # (B, N, H)
            k = kp(h)
            scores = torch.einsum('bih,bjh->bij', q, k) / math.sqrt(self.hidden) + rb(rel_f)[..., 0]
            scores = scores.masked_fill(vmask < 0.5, -1e4)
            attn = scores.softmax(dim=-1) * vmask
            v_in = torch.cat([h[:, None].expand(-1, n, -1, -1), rel_f], dim=-1)  # (B, N, N, H+4)
            val = vp(v_in)
            agg = torch.einsum('bij,bijh->bih', attn, val)
            h = n1(h + agg) * valid[..., None]
            h = n2(h + ffn(h)) * valid[..., None]

        # Global summary + target node summary
        row = torch.arange(b, device=x.device)
        h_pool = (h * valid[..., None]).sum(dim=1) / valid.sum(dim=1, keepdim=True).clamp_min(1.0)
        h_tgt = h[row, obs_batch['target_idx']]
        g_ctx = torch.cat([h_pool, h_tgt], dim=-1)          # (B, 2H)
        return h, g_ctx, valid

    def _dist_params(self, obs_batch, abducted_ctx=None):
        h, g_ctx, valid = self._encode_nodes(obs_batch, abducted_ctx)
        b, n, _ = h.shape
        # Node selection logits masked strictly to controllable nodes
        ctrl = obs_batch['ctrl_mask']                       # (B, N)
        n_logits = self.node_logits(h)[..., 0].masked_fill(ctrl < 0.5, -1e9)

        # Per-node continuous Gaussian mean (and optional state-dependent std)
        ref_x = obs_batch['fact'][:, -1] if obs_batch['is_retro'] else obs_batch['x']
        row = torch.arange(b, device=h.device)
        tgt_pos = ref_x[row, obs_batch['target_idx'], :3]            # (B, 3)
        rel_to_tgt = symlog(tgt_pos[:, None] - ref_x[..., :3])       # (B, N, 3)
        rel_tgt_goal = symlog(obs_batch['goal'][:, :3] - tgt_pos)[:, None].expand(-1, n, -1)  # (B, N, 3)
        h_tgt_exp = g_ctx[:, self.hidden:][:, None].expand(-1, n, -1)
        if self.rich_policy:
            x0_pos = obs_batch['x'][..., :3]
            x0_tgt = x0_pos[row, obs_batch['target_idx']]
            rel0_to_tgt = symlog(x0_tgt[:, None] - x0_pos)
            rel0_goal = symlog(obs_batch['goal'][:, None, :3] - x0_pos)
            a_feat = torch.cat([h, h_tgt_exp, rel_to_tgt, rel_tgt_goal, rel0_to_tgt, rel0_goal], dim=-1)
            mean_all = self.act_mean(a_feat)                         # (B, N, 6)
            std_all = self.act_log_std(a_feat).clamp(-2.2, 0.25).exp()  # (B, N, 6)
        else:
            a_feat = torch.cat([h, h_tgt_exp, rel_to_tgt, rel_tgt_goal], dim=-1)
            mean_all = self.act_mean(a_feat)                         # (B, N, 6)
            std_all = self.log_std.clamp(-2.5, 0.5).exp()[None, None].expand_as(mean_all)
        value = self.value_head(g_ctx)[..., 0]                       # (B,)
        return n_logits, mean_all, std_all, value

    def sample(self, obs_batch, abducted_ctx=None, deterministic=False, num_samples=1):
        """Sample num_samples actions per batch item.
        Returns:
          actions_7: (B, K, N, 7) ready for simulator / world model
          node_idx:  (B, K)
          u_raw:     (B, K, 6) pre-tanh sample
          log_prob:  (B, K) exact joint log-prob
          value:     (B,)
        """
        n_logits, mean_all, std_all, value = self._dist_params(obs_batch, abducted_ctx)
        b, n = n_logits.shape
        k = int(num_samples)
        cat = Categorical(logits=n_logits)
        if deterministic:
            node_idx = n_logits.argmax(dim=-1, keepdim=True).expand(b, k)
        else:
            node_idx = cat.sample((k,)).transpose(0, 1)              # (B, K)

        row = torch.arange(b, device=n_logits.device)[:, None].expand(b, k)
        mu = mean_all[row, node_idx]                                 # (B, K, 6)
        sd = std_all[row, node_idx]                                  # (B, K, 6)
        norm = Normal(mu, sd)
        if deterministic:
            u_raw = mu
        else:
            u_raw = norm.rsample()
        u_tanh = torch.tanh(u_raw)

        # Compute exact log-prob strictly over active action dimensions (where act_scale > 0)
        act_scale = obs_batch['act_scale'][:, None]                  # (B, 1, 6)
        dim_mask = (act_scale > 1e-4).to(mu)
        if obs_batch['is_retro']:
            # Retrospective intervention uses a single offset (dims 0..2 mirrored to 3..5)
            dim_mask = dim_mask.clone()
            dim_mask[..., 3:6] = 0.0
        lp_cont = (norm.log_prob(u_raw) - torch.log((1.0 - u_tanh.square()).clamp_min(1e-6))) * dim_mask
        lp_node = cat.log_prob(node_idx.transpose(0, 1)).transpose(0, 1)  # (B, K)
        # Only add discrete node log-prob if >1 controllable node exists
        multi_ctrl = (obs_batch['ctrl_mask'].sum(dim=-1, keepdim=True) > 1.5).to(mu)
        log_prob = lp_cont.sum(dim=-1) + multi_ctrl * lp_node

        actions_7 = build_action_tensor(node_idx, u_tanh * act_scale, n, obs_batch['is_retro'])
        return actions_7, node_idx, u_raw, log_prob, value

    def evaluate_actions(self, obs_batch, node_idx, u_raw, abducted_ctx=None):
        """Evaluate log_prob, entropy, and state value for PPO update.
        node_idx: (B, K), u_raw: (B, K, 6) -> returns log_prob (B, K), entropy (B, K), value (B,).
        """
        n_logits, mean_all, std_all, value = self._dist_params(obs_batch, abducted_ctx)
        b, k = node_idx.shape
        cat = Categorical(logits=n_logits)
        row = torch.arange(b, device=n_logits.device)[:, None].expand(b, k)
        mu = mean_all[row, node_idx]
        sd = std_all[row, node_idx]
        norm = Normal(mu, sd)
        u_tanh = torch.tanh(u_raw)

        act_scale = obs_batch['act_scale'][:, None]
        dim_mask = (act_scale > 1e-4).to(mu)
        if obs_batch['is_retro']:
            dim_mask = dim_mask.clone()
            dim_mask[..., 3:6] = 0.0

        lp_cont = (norm.log_prob(u_raw) - torch.log((1.0 - u_tanh.square()).clamp_min(1e-6))) * dim_mask
        lp_node = cat.log_prob(node_idx.transpose(0, 1)).transpose(0, 1)
        multi_ctrl = (obs_batch['ctrl_mask'].sum(dim=-1, keepdim=True) > 1.5).to(mu)
        log_prob = lp_cont.sum(dim=-1) + multi_ctrl * lp_node

        ent_cont = (norm.entropy() * dim_mask).sum(dim=-1)
        ent_node = cat.entropy()[:, None].expand(b, k) * multi_ctrl
        entropy = ent_cont + ent_node
        return log_prob, entropy, value


def build_action_tensor(node_idx, u_scaled, n_nodes, is_retro=False):
    """Map (node_idx: (B, K), u_scaled: (B, K, 6)) into universal (B, K, N, 7) tensor."""
    b, k = node_idx.shape
    actions = u_scaled.new_zeros((b, k, n_nodes, 7))
    u = u_scaled.clone()
    if is_retro:
        u[..., 3:6] = u[..., 0:3]
    b_idx = torch.arange(b, device=node_idx.device)[:, None].expand(b, k)
    k_idx = torch.arange(k, device=node_idx.device)[None, :].expand(b, k)
    actions[b_idx, k_idx, node_idx, 0] = 1.0
    actions[b_idx, k_idx, node_idx, 1:7] = u
    return actions


class ObjectCentricTwinCritic(nn.Module):
    """Permutation-equivariant Twin Q-Critic Q_1(s, a), Q_2(s, a) for off-policy SAC baseline."""

    def __init__(self, hidden=128, ctx_dim=18):
        super().__init__()
        self.enc1 = ObjectCentricActorCritic(hidden=hidden, use_abducted_ctx=False, ctx_dim=ctx_dim, rich_policy=True)
        self.enc2 = ObjectCentricActorCritic(hidden=hidden, use_abducted_ctx=False, ctx_dim=ctx_dim, rich_policy=True)
        self.q1_head = mlp(hidden * 3 + 6, 1, hidden, 0.0)
        self.q2_head = mlp(hidden * 3 + 6, 1, hidden, 0.0)

    def forward(self, obs_batch, node_idx, u_tanh):
        """Return (q1, q2) each of shape (B,) for executed (node_idx: (B,), u_tanh: (B, 6))."""
        b = obs_batch['x'].size(0)
        row = torch.arange(b, device=obs_batch['x'].device)
        h1, g1, _ = self.enc1._encode_nodes(obs_batch)
        h2, g2, _ = self.enc2._encode_nodes(obs_batch)
        f1 = torch.cat([h1[row, node_idx], g1, u_tanh], dim=-1)
        f2 = torch.cat([h2[row, node_idx], g2, u_tanh], dim=-1)
        return self.q1_head(f1)[..., 0], self.q2_head(f2)[..., 0]
