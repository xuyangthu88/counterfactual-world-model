"""Stage 40: DirectedNeuralOpWhatIf — 100% Pure-Neural Native Directed Causal Graph
Bilinear Dynamic-Operator Counterfactual World Model.

Built directly on top of our best 100% pure-neural model (NeuralOpWhatIf, zero hardcoded rigid-body
physics formulas, zero benchmark-specific tricks), replacing ALL undirected/symmetrized graph
bottlenecks with a NATIVE DIRECTED CAUSAL GRAPH (i -> j != j -> i):

  1. DirectedNeuralPearlAbduction:
     - Native asymmetric directed factual graph G_fact[i -> j] (ZERO 0.5*(G + G^T) symmetrization).
     - Separate cause-emission (w_src) vs effect-reception (w_dst) temporal lead-lag pooling.
     - Explicit out-degree (causal driver) & in-degree (causal receiver) node descriptors into (m_i, u_i).
     - Directional competition revision reading both G[i -> j] and reverse G[j -> i].
  2. Native Directed Dynamic Causal Graph Generator:
     - Asymmetric directed edge logits l_dir[i -> j] = f_dir(r_{i->j}) + beta_pot * tanh(0.5*(psi_i - psi_j)),
       where psi_i is a learned pure-neural scalar causal ordering potential (soft topological bias;
       still permits genuine bidirectional coupling when counterfactual dynamics demand it).
     - Action-seeded directed causal frontier q_i^(h) propagated strictly along directed edges i -> j
       across hops h = 1..H (zero-leak guaranteed: edge_mask=0 => q_j=0 & 0.00e+00 leak).
     - Probabilistic Noisy-OR projection P(contact_ij) = 1 - (1 - p_{i->j})(1 - p_{j->i}) maps the
       native directed causal graph onto undirected contact benchmarks WITHOUT forcing spurious
       reverse edges j -> i to open!
  3. Native Directed Neural DeltaGraph & Cumulative Directed Causal Persistence (o['causal']).
"""
import torch
from torch import nn
from torch.nn import functional as F

from whatif.effects.data import pair_ids
from whatif.effects.model import COMPONENTS, FACTORS
from whatif.mechanism.model import K, U, pairs, pool, tile
from .model import (
    clock,
    extract_generic,
    interpolate_linear_rates,
    mlp,
    sparse_gate,
    symlog,
    valid_pair_mask,
)
from .operator_model import RelationalAttentionContextGNN, _apply_lowrank_op


def noisy_or_logit(dir_logit):
    """Exact numerically-stable probabilistic noisy-OR of directed pair logits:
    P(contact_ij) = 1 - (1 - sigma(l_{i->j})) * (1 - sigma(l_{j->i})).
    Satisfying contact=1 requires opening AT LEAST ONE causal direction, leaving directionality
    free to be discovered from counterfactual dynamics; contact=0 closes BOTH directions.
    """
    log1m = F.logsigmoid(-dir_logit)
    log_none = (log1m + log1m.transpose(-1, -2)).clamp_max(-1e-7)
    prob = (-torch.expm1(log_none)).clamp(1e-6, 1.0 - 1e-6)
    return torch.logit(prob)


class DirectedNeuralPearlAbduction(nn.Module):
    """100% Pure-Neural Native Directed Pearl Step-1 Abduction.

    Infers (m_i, u_i, G_fact[i -> j]) with ZERO graph symmetrization, separate cause/effect
    temporal pooling, and distinct out-degree (driver) / in-degree (receiver) structural cues.
    """

    def __init__(self, state_dim, attr_dim, action_dim, hidden=144, mech_dim=12, dropout=0.07):
        super().__init__()
        self.state_dim = state_dim
        self.attr_dim = attr_dim
        self.action_dim = action_dim
        self.hidden = hidden
        self.mech_dim = mech_dim

        self.mechanisms = nn.Parameter(torch.randn(K, mech_dim) * 0.25)

        step_in = 4 * state_dim + action_dim + attr_dim + 2 + 1
        self.step_node = mlp(step_in, hidden, hidden, dropout)
        self.prior_edge = mlp(2 * hidden + 2 * state_dim + 1, 1, hidden, dropout)
        self.step_dyn = mlp(2 * hidden + state_dim, state_dim, hidden, dropout)
        self.step_enc = mlp(hidden + 3 * state_dim, hidden, hidden, dropout)

        self.temporal = nn.GRU(hidden, hidden, batch_first=True)
        self.hist_norm = nn.LayerNorm(hidden)
        # Separate cause-emission & effect-reception temporal attention weights
        self.attend_src = nn.Linear(hidden, 1)
        self.attend_dst = nn.Linear(hidden, 1)

        # Node posterior receives BOTH out-degree (driver) and in-degree (receiver)
        self.latent_head = mlp(hidden + 2, K + 2 * U, hidden, dropout)
        # Directed edge revision sees BOTH forward G[i->j] and reverse G[j->i]
        self.graph_revise = mlp(2 * (hidden + mech_dim + U + state_dim) + 2, 1, hidden, dropout)
        self.latent_refine = mlp(hidden + 4, K + 2 * U, hidden, dropout)

        cl_in = hidden + 3 * state_dim + 1
        self.cl_step = mlp(cl_in, hidden, hidden, dropout)
        self.cl_gru = nn.GRU(hidden, hidden, batch_first=True)
        self.cl_norm = nn.LayerNorm(hidden)
        self.cl_att = nn.Linear(hidden, 1)
        self.cl_latent = mlp(hidden + mech_dim + U + attr_dim, K + 2 * U, hidden, dropout)
        self.cl_graph = mlp(2 * (hidden + mech_dim + U) + 2, 1, hidden, dropout)
        nn.init.normal_(self.cl_latent[-1].weight, std=1e-3)
        nn.init.zeros_(self.cl_latent[-1].bias)
        nn.init.normal_(self.cl_graph[-1].weight, std=1e-3)
        nn.init.zeros_(self.cl_graph[-1].bias)

    def _posterior(self, raw_params):
        alpha, mean, log_sd = raw_params.split([K, U, U], dim=-1)
        probs = alpha.softmax(dim=-1)
        m = probs @ self.mechanisms
        return alpha, probs, m, mean, log_sd.clamp(-4.0, 1.0)

    def _encode_sequence(self, seq, act, widths, attr, valid):
        cur, nxt = seq[:, :-1], seq[:, 1:]
        b, t, n, dx = cur.shape
        dt = widths[:, :, None, None].clamp_min(1e-3)
        vel = (nxt - cur) / dt
        prev_vel = torch.cat([torch.zeros_like(vel[:, :1]), vel[:, :-1]], dim=1)
        acc = vel - prev_vel
        disp0 = cur - seq[:, 0:1]

        act_t = act[:, None].expand(-1, t, -1, -1)
        attr_t = attr[:, None].expand(-1, t, -1, -1)
        valid_t = valid[:, None, :, None].expand(-1, t, -1, 1)
        clk_t = clock(widths)[:, :, None].expand(-1, -1, n, -1)
        local = self.step_node(torch.cat([
            symlog(cur), symlog(disp0), symlog(vel), symlog(acc), act_t, attr_t, clk_t, valid_t,
        ], dim=-1))

        rel_x = cur[:, :, None, :, :] - cur[:, :, :, None, :]
        rel_f = torch.cat([rel_x, symlog(rel_x), rel_x.norm(dim=-1, keepdim=True)], dim=-1)
        prior_t = self.prior_edge(torch.cat([pairs(local), rel_f], dim=-1))[..., 0]
        pm = valid_pair_mask(valid)
        prob = prior_t.sigmoid() * pm[:, None]
        msg = torch.einsum('btij,btih->btjh', prob, local) / prob.sum(-2).clamp_min(1.0)[..., None]
        pred_delta = self.step_dyn(torch.cat([local, msg, symlog(vel)], dim=-1))
        innovation = nxt - cur - pred_delta

        enc = self.step_enc(torch.cat([local, symlog(vel), symlog(pred_delta), symlog(innovation)], dim=-1))
        self.temporal.flatten_parameters()
        _, h_last = self.temporal(enc.transpose(1, 2).reshape(b * n, t, self.hidden))
        history = self.hist_norm(h_last.squeeze(0).reshape(b, n, self.hidden))

        # Separate cause-emission (src) & effect-reception (dst) temporal weights (NATIVE DIRECTED!)
        w_src = self.attend_src(enc).softmax(dim=1)                  # (B, T, N, 1)
        w_dst = self.attend_dst(enc).softmax(dim=1)                  # (B, T, N, 1)
        innov_avg = (innovation * w_dst).sum(dim=1)
        w_pair = 0.5 * (w_src[..., 0][..., None] + w_dst[..., 0][:, :, None, :])
        init_graph = (prior_t * w_pair).sum(dim=1)                   # NATIVE ASYMMETRIC (B, N, N)

        def dir_degs(logit):
            p = logit.sigmoid() * pm
            out_d = p.sum(dim=-1, keepdim=True) / pm.sum(dim=-1, keepdim=True).clamp_min(1.0)
            in_d = p.sum(dim=-2, keepdim=True).transpose(-1, -2) / pm.sum(dim=-2, keepdim=True).transpose(-1, -2).clamp_min(1.0)
            return torch.cat([out_d, in_d], dim=-1)

        deg0 = dir_degs(init_graph)
        raw0 = self.latent_head(torch.cat([history, deg0], dim=-1))
        alpha0, probs0, m0, mu0, lsd0 = self._posterior(raw0)

        rev_in = torch.cat([
            pairs(torch.cat([history, m0, mu0, symlog(innov_avg)], dim=-1)),
            init_graph[..., None],
            init_graph.transpose(-1, -2)[..., None],
        ], dim=-1)
        graph1 = init_graph + self.graph_revise(rev_in)[..., 0]      # NATIVE ASYMMETRIC!

        deg1 = dir_degs(graph1)
        raw1 = raw0 + self.latent_refine(torch.cat([history, deg0, deg1], dim=-1))
        alpha1, probs1, m1, mu1, lsd1 = self._posterior(raw1)
        return dict(
            enc=enc, history=history, innovation=innovation, graph=graph1, raw=raw1,
            alpha=alpha1, probs=probs1, m=m1, mu=mu1, log_sd=lsd1,
        )

    def encode_mechanisms(self, seq, act, widths, attr, valid):
        out = self._encode_sequence(seq, act, widths, attr, valid)
        return out['alpha'], out['probs'], out['m']

    def revise_closed_loop(self, base, true_fact, pred_fact, widths, attr, valid):
        b, t, n, dx = pred_fact.shape
        true_next = true_fact[:, 1:]
        true_prev = true_fact[:, :-1]
        pred_prev = torch.cat([true_fact[:, 0:1], pred_fact[:, :-1]], dim=1)
        dt = widths[:, :, None, None].clamp_min(1e-3)

        eps_x = (true_next - pred_fact).clamp(-10.0, 10.0)
        eps_v = (((true_next - true_prev) - (pred_fact - pred_prev)) / dt).clamp(-20.0, 20.0)
        d_true = true_next - true_prev
        dt_log = torch.log1p(widths[:, :, None, None] / 8.0).expand(b, t, n, 1)

        cl_feat = self.cl_step(torch.cat([
            base['enc'], symlog(eps_x), symlog(eps_v), symlog(d_true), dt_log,
        ], dim=-1))
        self.cl_gru.flatten_parameters()
        _, h_last = self.cl_gru(cl_feat.transpose(1, 2).reshape(b * n, t, self.hidden))
        h_gru = self.cl_norm(h_last.squeeze(0).reshape(b, n, self.hidden))
        h_att = (cl_feat * self.cl_att(cl_feat).softmax(dim=1)).sum(dim=1)
        h_cl = 0.5 * (h_gru + h_att)

        d_raw = self.cl_latent(torch.cat([h_cl, base['m'], base['mu'], attr], dim=-1))
        raw_star = base['raw'] + 1.5 * torch.tanh(d_raw)
        alpha, probs, m, mu, log_sd = self._posterior(raw_star)

        g_in = torch.cat([
            pairs(torch.cat([h_cl, m, mu], dim=-1)),
            base['graph'][..., None],
            base['graph'].transpose(-1, -2)[..., None],
        ], dim=-1)
        graph_star = base['graph'] + self.cl_graph(g_in)[..., 0]      # NATIVE ASYMMETRIC!

        eps = torch.randn_like(mu) if self.training else torch.zeros_like(mu)
        u = mu + eps * log_sd.exp()
        kl = 0.5 * (mu.square() + (2.0 * log_sd).exp() - 1.0 - 2.0 * log_sd)
        vmask = valid > 0.5
        if vmask.any():
            mp = probs[vmask].mean(dim=0)
            mech_entropy = -(mp * mp.clamp_min(1e-9).log()).sum()
        else:
            mech_entropy = probs.new_tensor(0.0)
        return dict(
            alpha=alpha, probs=probs, m=m, u=u, mu=mu, log_sd=log_sd, graph=graph_star,
            innovation=base['innovation'], kl=kl, mech_entropy=mech_entropy,
        )

    def finalize_open_loop(self, base, valid):
        eps = torch.randn_like(base['mu']) if self.training else torch.zeros_like(base['mu'])
        u = base['mu'] + eps * base['log_sd'].exp()
        kl = 0.5 * (base['mu'].square() + (2.0 * base['log_sd']).exp() - 1.0 - 2.0 * base['log_sd'])
        vmask = valid > 0.5
        if vmask.any():
            mp = base['probs'][vmask].mean(dim=0)
            mech_entropy = -(mp * mp.clamp_min(1e-9).log()).sum()
        else:
            mech_entropy = base['probs'].new_tensor(0.0)
        return dict(
            alpha=base['alpha'], probs=base['probs'], m=base['m'], u=u,
            mu=base['mu'], log_sd=base['log_sd'], graph=base['graph'],
            innovation=base['innovation'], kl=kl, mech_entropy=mech_entropy,
        )


class DirectedNeuralOpWhatIf(nn.Module):
    """100% Pure-Neural Native Directed Causal Graph Bilinear Dynamic-Operator World Model."""

    def __init__(self, state_dim=9, attr_dim=17, action_dim=7, goal_dim=9, pos_dim=3,
                 causal_mode='full', use_closed_loop=True, hops=3, width=48, feature=144,
                 edge_dim=144, rank=4, layout_layers=4, dropout=0.07, gate_threshold=0.08):
        super().__init__()
        self.state_dim = state_dim
        self.attr_dim = attr_dim
        self.action_dim = action_dim
        self.goal_dim = goal_dim
        self.pos_dim = pos_dim
        self.causal_mode = causal_mode
        self.use_sparse_graph = (causal_mode != 'dense')
        self.use_abduct = (causal_mode in ('full', 'marginal'))
        self.use_delta_prop = (causal_mode in ('full', 'no_abduct'))
        self.use_exo = (causal_mode == 'full')
        self.use_closed_loop = bool(use_closed_loop and self.use_abduct)
        self.hops = int(hops)
        self.width = width
        self.feature = feature
        self.edge_dim = edge_dim
        self.rank = int(rank)
        self.mech_dim = 12
        self.gate_threshold = gate_threshold
        self.is_directed = True
        mu_dim = self.mech_dim + U
        dx, da, r = state_dim, action_dim, self.rank

        self.abduction = DirectedNeuralPearlAbduction(
            state_dim, attr_dim, action_dim, hidden=feature, mech_dim=self.mech_dim, dropout=dropout)
        self.context_gnn = RelationalAttentionContextGNN(
            state_dim, attr_dim, hidden=feature, layers=layout_layers, heads=4, dropout=dropout)

        node_in = 2 * dx + attr_dim + mu_dim + feature
        self.node_enc = mlp(node_in, feature, feature, dropout)
        self.factor_init = nn.ModuleList([mlp(feature + dx, width, feature, dropout) for _ in range(FACTORS)])
        self.state_norm = nn.LayerNorm(width)

        self.action_enc = mlp(FACTORS * width + dx + da + 2, FACTORS * width, feature, dropout)

        # Local self-dynamics WITH low-rank bilinear operators (identical backbone to NeuralOpWhatIf!)
        self.retention = mlp(FACTORS * width + mu_dim + 2, dx, feature // 2, dropout)
        nn.init.zeros_(self.retention[-1].weight)
        nn.init.constant_(self.retention[-1].bias, 0.5)
        self.self_op_dim_a = r * (dx + da)
        self.self_op_dim_x = r * (dx + dx)
        self.self_op_dim_v = r * (dx + dx)
        self_out = dx + self.self_op_dim_a + self.self_op_dim_x + self.self_op_dim_v
        self.self_dyn = mlp(FACTORS * width + 2 * dx + da + 1 + mu_dim + 2, self_out, feature, dropout)
        nn.init.normal_(self.self_dyn[-1].weight, std=0.02)
        nn.init.zeros_(self.self_dyn[-1].bias)
        self.self_op_scale = nn.Parameter(torch.tensor([0.35, 0.25, 0.20]))

        # Node query & Learned Scalar Causal Ordering Potential psi_i (soft DAG / flow bias!)
        q_in = 2 * FACTORS * width + 3 * dx + mu_dim + feature + attr_dim
        self.node_query = mlp(q_in, feature, feature, dropout)
        self.node_query_norm = nn.LayerNorm(feature)
        self.causal_potential = mlp(feature + 2, 1, feature // 2, dropout)
        nn.init.normal_(self.causal_potential[-1].weight, std=0.02)
        nn.init.zeros_(self.causal_potential[-1].bias)
        self.potential_scale = nn.Parameter(torch.tensor(0.6))

        # Native Directed Relational Encoder:
        # Includes BOTH forward & reverse prior_feat (2) + action-seeded directed causal frontier (q_i, q_j, q_i - q_j) (3)!
        rel_in = 2 * feature + 4 * dx + 3 + 2 * attr_dim + 2 * mu_dim + 2 + 3 + 2
        self.rel_enc = mlp(rel_in, edge_dim, edge_dim, dropout)
        self.rel_norm = nn.LayerNorm(edge_dim)

        self.edge_gate_head = mlp(edge_dim, 4 + 2 * (FACTORS ** 2), edge_dim, dropout)

        # Pairwise edge factor message + Bilinear Dynamic Operator on (x_j - x_i) & (v_j - v_i)
        self.edge_op_dim = r * (dx + dx)
        edge_out = FACTORS * width + dx + 2 * self.edge_op_dim
        self.edge_msg = mlp(edge_dim + FACTORS * width, edge_out, edge_dim, dropout)
        nn.init.normal_(self.edge_msg[-1].weight[FACTORS * width:], std=0.02)
        nn.init.zeros_(self.edge_msg[-1].bias[FACTORS * width:])
        self.edge_op_scale = nn.Parameter(torch.tensor([0.30, 0.30]))

        # Coupled Native Directed Neural DeltaGraph
        if self.use_delta_prop:
            d_in = edge_dim + FACTORS * width + 3 * dx
            delta_out = FACTORS * width + dx + 2 * self.edge_op_dim
            self.delta_msg = mlp(d_in, delta_out, edge_dim, dropout)
            self.switch_msg = mlp(edge_dim + FACTORS * width, edge_out, edge_dim, dropout)
            for mod in (self.delta_msg, self.switch_msg):
                nn.init.zeros_(mod[-1].weight)
                nn.init.zeros_(mod[-1].bias)
            self.delta_op_scale = nn.Parameter(torch.tensor([0.25, 0.25]))

        self.recurrent = nn.GRUCell(width + mu_dim + 2, width)
        self.state_ffn = mlp(width, width, width * 2, dropout)
        self.state_ffn_norm = nn.LayerNorm(width)
        self.vel_resp = mlp(2 * FACTORS * width + mu_dim + 2, dx, feature, dropout)
        nn.init.normal_(self.vel_resp[-1].weight, std=0.02)
        nn.init.zeros_(self.vel_resp[-1].bias)

        if self.use_exo:
            self.exo_gate = mlp(5 + mu_dim, dx, feature // 2, dropout)
            self.exo_log_decay = nn.Parameter(torch.tensor(0.5))
            nn.init.zeros_(self.exo_gate[-1].weight)
            nn.init.constant_(self.exo_gate[-1].bias, 1.5)

        self.reward_head = mlp(FACTORS * width + dx + goal_dim, feature, feature, dropout)
        self.reward_mean = nn.Linear(feature, 1)
        self.regime = mlp(feature, COMPONENTS, feature, dropout)
        self.position_dist = mlp(width, self.pos_dim * 3 * COMPONENTS, feature, dropout)
        self.reward_dist = nn.Linear(feature, 3 * COMPONENTS)

    def _abduct(self, g, d, soft=0.0):
        b, n, _ = g['x'].shape
        if not self.use_abduct:
            z_m = g['x'].new_zeros((b, n, self.mech_dim))
            z_u = g['x'].new_zeros((b, n, U))
            z_a = g['x'].new_zeros((b, n, K))
            z_g = g['x'].new_zeros((b, n, n))
            return dict(alpha=z_a, probs=z_a.softmax(-1), m=z_m, u=z_u, mu=z_u, log_sd=z_u,
                        graph=z_g, innovation=g['x'].new_zeros((b, g['fact'].size(1) - 1, n, self.state_dim)),
                        kl=z_u, mech_entropy=g['x'].new_tensor(0.0))

        base = self.abduction._encode_sequence(g['fact'], g['fa'], d['widths'], g['attr'], g['valid'])
        if not self.use_closed_loop:
            return self.abduction.finalize_open_loop(base, g['valid'])

        facts0 = dict(m=base['m'], u=base['mu'], graph=base['graph'])
        fa_act = g['fa'][:, None]
        fa_rst = g['x'].new_zeros((b, 1, n, self.state_dim))
        with torch.no_grad():
            prior_out = self._rollout(
                g, d, facts0, fa_act, fa_rst, ref_slot=0, keep=None, soft=0.0,
                x_start=g['fact'][:, 0], widths_override=d['widths'], nominal_override=d['widths'],
                is_factual_pass=True,
            )
            pred_fact0 = prior_out['pose'][:, 0]
        return self.abduction.revise_closed_loop(base, g['fact'], pred_fact0, d['widths'], g['attr'], g['valid'])

    def _rollout(self, g, d, facts, action_all, reset_all, ref_slot, keep=None, soft=0.0,
                 x_start=None, widths_override=None, nominal_override=None, is_factual_pass=False):
        x_base = g['x'] if x_start is None else x_start
        b, n, dx = x_base.shape
        da, r = self.action_dim, self.rank
        m_br = action_all.size(1)

        cmd = action_all.flatten(0, 1)
        reset_flat = reset_all.flatten(0, 1)
        x0 = tile(x_base, m_br)
        pose = x0 + reset_flat
        valid_tile = tile(g['valid'], m_br)
        attr_tile = tile(g['attr'], m_br)
        pm = tile(valid_pair_mask(g['valid']), m_br)
        omit = torch.ones_like(pm) if keep is None else keep.flatten(0, 1)
        edge_mask = pm * omit

        has_reset = bool((reset_flat.abs().max() > 1e-6).item()) if reset_flat.numel() else False
        if has_reset or (keep is not None):
            ctx = self.context_gnn(pose, attr_tile, valid_tile, edge_mask)
        else:
            ctx0 = self.context_gnn(x_base, g['attr'], g['valid'], valid_pair_mask(g['valid']))
            ctx = tile(ctx0, m_br)

        m_tile = tile(facts['m'], m_br)
        u_tile = tile(facts['u'], m_br)
        mu_node = torch.cat([m_tile, u_tile], dim=-1)
        mu_pair = pairs(mu_node)
        mu_factor = mu_node[:, :, None].expand(-1, -1, FACTORS, -1)
        # Native directed prior features: BOTH forward G_fact[i->j] and reverse G_fact[j->i]
        prior_fwd = torch.tanh(tile(facts['graph'], m_br) / 3.0)
        prior_rev = prior_fwd.transpose(-1, -2)
        fact_disp = tile(g['fact'][:, -1] - g['fact'][:, 0], m_br)

        node_h = self.node_enc(torch.cat([
            symlog(pose), symlog(fact_disp), attr_tile, mu_node, ctx,
        ], dim=-1))
        state = torch.stack([f(torch.cat([node_h, symlog(pose)], dim=-1)) for f in self.factor_init], dim=-2)
        state = self.state_norm(state)
        message = torch.zeros_like(state)

        if is_factual_pass:
            vel = torch.zeros_like(pose)
        else:
            dt_last = d['widths'][:, -1, None, None].clamp_min(1e-3)
            obs_v = ((g['fact'][:, -1] - g['fact'][:, -2]) / dt_last) * g['cont_after'][:, None, None]
            vel = tile(obs_v, m_br)

        widths = d['native_widths'] if widths_override is None else widths_override
        nominal = d['nominal_widths'] if nominal_override is None else nominal_override
        elapsed = widths.cumsum(1) / widths.sum(1, keepdim=True).clamp_min(1e-4)
        times = torch.stack([torch.log1p(nominal / 8.0), elapsed], dim=-1)

        do_exo = self.use_exo and (not is_factual_pass)
        if do_exo:
            v_fact_steps = interpolate_linear_rates(g['fact'], d['widths'], widths)
            same_tile = tile(g['same_start'], m_br)[:, None]
            reset_norm = reset_flat.norm(dim=-1)
            is_non_ref = torch.ones((b, m_br), device=x_base.device, dtype=x_base.dtype)
            is_non_ref[:, ref_slot] = 0.0
            is_non_ref = is_non_ref.flatten(0, 1)[:, None]
            has_omit_node = ((1.0 - omit) * pm).sum(dim=-2).clamp(0.0, 1.0)

        acted = (cmd.abs().sum(dim=-1) > 1e-6).to(cmd)
        intervened = ((cmd.abs().sum(dim=-1) > 1e-6) | (reset_flat.abs().sum(dim=-1) > 1e-6)).to(cmd)
        # Persistent directed causal frontier across rollout steps (strictly seeded at intervened nodes!)
        frontier = intervened.clone()
        carry = torch.zeros_like(prior_fwd)
        outputs = []
        fw = FACTORS * self.width
        eop = self.edge_op_dim

        for step_idx, (t_clk, dt_raw, parent_raw) in enumerate(zip(
                times.unbind(1), widths.unbind(1), nominal.unbind(1))):
            time = tile(t_clk, m_br)[:, None].expand(-1, n, -1)
            dt = tile(dt_raw, m_br)[:, None, None]
            parent = tile(parent_raw, m_br)[:, None, None]
            fraction = (dt / parent).clamp(0.0, 1.0)
            node_time = time[:, :, None].expand(-1, -1, FACTORS, -1)

            # 1. Pure-neural local action injection
            disp0 = pose - x0
            act_src = self.action_enc(torch.cat([state.flatten(-2), symlog(disp0), cmd, time], dim=-1))
            state = self.state_norm(state + acted[..., None, None] * act_src.unflatten(-1, (FACTORS, self.width)) * fraction[..., None])

            # 2. Pure-neural local self-dynamics with Bilinear Operators
            ret = self.retention(torch.cat([state.flatten(-2), mu_node, time], dim=-1)).sigmoid()
            retain = ret.clamp(1e-4, 1.0 - 1e-4).pow(dt)
            s_out = self.self_dyn(torch.cat([
                state.flatten(-2), symlog(disp0), symlog(vel), cmd, acted[..., None], mu_node, time,
            ], dim=-1))
            s_bias, s_op_a, s_op_x, s_op_v = s_out.split(
                [dx, self.self_op_dim_a, self.self_op_dim_x, self.self_op_dim_v], dim=-1)
            self_acc = (
                s_bias
                + self.self_op_scale[0] * acted[..., None] * _apply_lowrank_op(s_op_a, cmd, dx, da, r)
                + self.self_op_scale[1] * _apply_lowrank_op(s_op_x, disp0.clamp(-10.0, 10.0), dx, dx, r)
                + self.self_op_scale[2] * _apply_lowrank_op(s_op_v, vel.clamp(-20.0, 20.0), dx, dx, r)
            )
            v_curr = (retain * vel + dt * self_acc).clamp(-50.0, 50.0)
            proposed = pose + dt * v_curr

            hop_dir_logits, hop_conducts, hop_persists, hop_strengths = [], [], [], []
            alpha_hop = (fraction / self.hops)[..., None]
            last_dw_in = None
            attr_pair = pairs(attr_tile)
            time_pair = time[:, None].expand(-1, n, -1, -1)

            # 3. L-hop NATIVE DIRECTED Bilinear Dynamic-Operator causal graph propagation
            for _ in range(self.hops):
                q_node = self.node_query_norm(self.node_query(torch.cat([
                    state.flatten(-2), message.flatten(-2), symlog(proposed),
                    symlog(proposed - x0), symlog(v_curr), mu_node, ctx, attr_tile,
                ], dim=-1)))

                # Learned pure-neural scalar causal ordering potential psi_i -> antisymmetric bias (psi_i - psi_j)
                psi = self.causal_potential(torch.cat([q_node, acted[..., None], frontier[..., None]], dim=-1))[..., 0]
                pot_diff = psi[:, :, None] - psi[:, None, :]         # (BM, N, N), antisymmetric!

                # Action-seeded directed causal frontier pair cues: (q_i, q_j, q_i - q_j)
                qf_i = frontier[:, :, None].expand(-1, n, n)
                qf_j = frontier[:, None, :].expand(-1, n, n)
                qf_feat = torch.stack([qf_i, qf_j, qf_i - qf_j], dim=-1)

                rel_x = proposed[:, None, :, :] - proposed[:, :, None, :]
                rel_v = v_curr[:, None, :, :] - v_curr[:, :, None, :]
                xv_dot = symlog((rel_x * rel_v).sum(dim=-1, keepdim=True))
                r_ij = self.rel_norm(self.rel_enc(torch.cat([
                    pairs(q_node), rel_x, symlog(rel_x), rel_x.norm(dim=-1, keepdim=True),
                    rel_v, symlog(rel_v), rel_v.norm(dim=-1, keepdim=True), xv_dot,
                    attr_pair, mu_pair, prior_fwd[..., None], prior_rev[..., None], qf_feat, time_pair,
                ], dim=-1)))

                p_l, c_l, s_l, per_l, op_l, va_l = self.edge_gate_head(r_ij).split(
                    [1, 1, 1, 1, FACTORS ** 2, FACTORS ** 2], dim=-1)
                # NATIVE DIRECTED EDGE LOGIT: ZERO symmetrization!
                dir_logit_h = p_l[..., 0] + self.potential_scale * torch.tanh(0.5 * pot_diff)
                dir_prob_h = dir_logit_h.sigmoid()
                conduct_h = (c_l[..., 0] + 1.5).sigmoid()
                strength_h = F.softplus(s_l[..., 0])
                persist_h = per_l[..., 0].sigmoid()

                if self.use_sparse_graph:
                    gate = sparse_gate(dir_prob_h, self.gate_threshold, soft)
                    edge_g = edge_mask * gate * conduct_h * (1.0 + strength_h.tanh())
                else:
                    edge_g = edge_mask * conduct_h * (1.0 + strength_h.tanh())
                factor_g = op_l.sigmoid() * va_l.tanh()
                weights = edge_g[..., None, None] * factor_g.unflatten(-1, (FACTORS, FACTORS))

                z_src = state.flatten(-2)[:, :, None].expand(-1, -1, n, -1)
                e_out = self.edge_msg(torch.cat([r_ij, z_src], dim=-1))
                val_f, b_vel, op_x, op_v = e_out.split([fw, dx, eop, eop], dim=-1)
                val_ij = val_f.unflatten(-1, (FACTORS, self.width))
                vel_ij = (
                    b_vel
                    + self.edge_op_scale[0] * _apply_lowrank_op(op_x, rel_x.clamp(-10.0, 10.0), dx, dx, r)
                    + self.edge_op_scale[1] * _apply_lowrank_op(op_v, rel_v.clamp(-20.0, 20.0), dx, dx, r)
                )

                base_msg = torch.einsum('bijfg,bijfh->bjgh', weights, val_ij)
                w_scalar = weights.mean(dim=(-1, -2))
                dv_edge = torch.einsum('bij,bijc->bjc', w_scalar, vel_ij)

                if (not is_factual_pass) and (self.use_delta_prop or do_exo):
                    w_b = weights.unflatten(0, (b, m_br))
                    w_ref = w_b[:, ref_slot:ref_slot + 1].expand_as(w_b).flatten(0, 1)
                    d_weights = (weights - w_ref) * omit[..., None, None]
                    last_dw_in = d_weights.abs().sum(dim=(-1, -2)).sum(dim=-2)

                if (not is_factual_pass) and self.use_delta_prop:
                    st_b = state.unflatten(0, (b, m_br))
                    st_ref = st_b[:, ref_slot:ref_slot + 1].expand_as(st_b).flatten(0, 1)
                    d_state = state - st_ref

                    po_b = proposed.unflatten(0, (b, m_br))
                    d_pose = (po_b - po_b[:, ref_slot:ref_slot + 1]).flatten(0, 1)

                    ve_b = v_curr.unflatten(0, (b, m_br))
                    d_vel = (ve_b - ve_b[:, ref_slot:ref_slot + 1]).flatten(0, 1)

                    s_mag = d_pose.norm(dim=-1) + d_vel.norm(dim=-1) + 0.2 * d_state.flatten(-2).norm(dim=-1)
                    s_gate = (s_mag / (0.1 + s_mag))[:, :, None]

                    d_st_src = d_state.flatten(-2)[:, :, None].expand(-1, -1, n, -1)
                    d_po_src = d_pose[:, :, None].expand(-1, -1, n, -1)
                    d_ve_src = d_vel[:, :, None].expand(-1, -1, n, -1)
                    d_rel_po = d_pose[:, None, :, :] - d_pose[:, :, None, :]
                    delta_in = torch.cat([r_ij, d_st_src, symlog(d_po_src), symlog(d_ve_src), symlog(d_rel_po)], dim=-1)

                    d_out = self.delta_msg(delta_in)
                    d_val_f, d_b_vel, d_op_x, d_op_v = d_out.split([fw, dx, eop, eop], dim=-1)
                    d_val_ij = d_val_f.unflatten(-1, (FACTORS, self.width))
                    d_vel_ij = (
                        d_b_vel
                        + self.delta_op_scale[0] * _apply_lowrank_op(d_op_x, d_rel_po.clamp(-10.0, 10.0), dx, dx, r)
                        + self.delta_op_scale[1] * _apply_lowrank_op(d_op_v, d_ve_src.clamp(-20.0, 20.0), dx, dx, r)
                    )

                    r_ref = r_ij.unflatten(0, (b, m_br))[:, ref_slot:ref_slot + 1].expand(b, m_br, n, n, -1).flatten(0, 1)
                    z_ref_src = st_ref.flatten(-2)[:, :, None].expand(-1, -1, n, -1)
                    sw_out = self.switch_msg(torch.cat([r_ref, z_ref_src], dim=-1))
                    sw_val_f, sw_b_vel, sw_op_x, sw_op_v = sw_out.split([fw, dx, eop, eop], dim=-1)
                    sw_val_ij = sw_val_f.unflatten(-1, (FACTORS, self.width))
                    sw_vel_ij = (
                        sw_b_vel
                        + self.edge_op_scale[0] * _apply_lowrank_op(sw_op_x, rel_x.clamp(-10.0, 10.0), dx, dx, r)
                        + self.edge_op_scale[1] * _apply_lowrank_op(sw_op_v, rel_v.clamp(-20.0, 20.0), dx, dx, r)
                    )

                    w_trans = weights * s_gate[..., None, None]
                    delta_msg = (
                        torch.einsum('bijfg,bijfh->bjgh', w_trans, d_val_ij)
                        + torch.einsum('bijfg,bijfh->bjgh', d_weights, sw_val_ij)
                    )
                    dw_scalar = d_weights.mean(dim=(-1, -2))
                    delta_dv = (
                        torch.einsum('bij,bijc->bjc', w_scalar * s_gate, d_vel_ij)
                        + torch.einsum('bij,bijc->bjc', dw_scalar, sw_vel_ij)
                    )
                    message = base_msg + delta_msg
                    dv_edge = dv_edge + delta_dv
                else:
                    message = base_msg

                # Propagate directed causal frontier strictly along active directed edges i -> j!
                # Zero-leak guaranteed: when edge_mask == 0, trans_in == 0 so unacted frontier stays 0!
                trans_in = (edge_mask * dir_prob_h * conduct_h * frontier[:, :, None]).amax(dim=-2)
                frontier = torch.maximum(frontier, trans_in)

                rec_in = torch.cat([message, mu_factor, node_time], dim=-1).flatten(0, 2)
                h_cand = self.recurrent(rec_in, state.flatten(0, 2)).unflatten(0, state.shape[:3])
                state = self.state_norm((1.0 - alpha_hop) * state + alpha_hop * h_cand)
                state = self.state_ffn_norm(state + alpha_hop * self.state_ffn(state))

                sf, mf = state.flatten(-2), message.flatten(-2)
                dv_resp = (
                    self.vel_resp(torch.cat([sf, mf, mu_node, time], dim=-1))
                    - self.vel_resp(torch.cat([sf, torch.zeros_like(mf), mu_node, time], dim=-1))
                )
                v_curr = (v_curr + (dv_edge + dv_resp) / self.hops).clamp(-50.0, 50.0)
                proposed = pose + dt * v_curr

                hop_dir_logits.append(dir_logit_h)
                hop_conducts.append(conduct_h)
                hop_persists.append(persist_h)
                hop_strengths.append(strength_h)

            # 4. Generic pure-neural divergence-gated exogenous noise preservation
            if do_exo:
                v_ref_t = v_curr.unflatten(0, (b, m_br))[:, ref_slot:ref_slot + 1].detach().expand(b, m_br, n, dx).flatten(0, 1)
                p_ref_t = proposed.unflatten(0, (b, m_br))[:, ref_slot:ref_slot + 1].detach().expand(b, m_br, n, dx).flatten(0, 1)
                vf_t = tile(v_fact_steps[:, step_idx], m_br)
                e_exo = (vf_t - v_ref_t).clamp(-15.0, 15.0)

                dp_div = (proposed - p_ref_t).norm(dim=-1)
                dv_div = (v_curr - v_ref_t).norm(dim=-1)
                dw_div = last_dw_in if last_dw_in is not None else torch.zeros_like(dp_div)
                div_feat = torch.stack([dp_div, dv_div, dw_div, reset_norm, has_omit_node], dim=-1)
                g_exo = self.exo_gate(torch.cat([div_feat, mu_node], dim=-1)).sigmoid()
                decay_r = F.softplus(self.exo_log_decay)
                div_mag = dp_div + 0.5 * dv_div + 0.5 * dw_div + 2.0 * reset_norm + 3.0 * has_omit_node
                env = torch.exp(-decay_r * div_mag)[..., None] * (same_tile * is_non_ref * (1.0 - has_omit_node))[..., None]
                v_curr = (v_curr + g_exo * env * e_exo).clamp(-50.0, 50.0)
                proposed = pose + dt * v_curr

            dir_logit = torch.stack(hop_dir_logits, dim=0).amax(dim=0)        # NATIVE DIRECTED (BM, N, N)
            sym_logit = noisy_or_logit(dir_logit)                            # Noisy-OR undirected contact projection
            conduct = torch.stack(hop_conducts, dim=0).amax(dim=0)
            persist_p = torch.stack(hop_persists, dim=0).amax(dim=0)
            magnitude = torch.stack(hop_strengths, dim=0).amax(dim=0)

            pose = proposed
            vel = v_curr

            # Native directed cumulative causal carry (i -> j)!
            decay = persist_p.clamp(1e-4, 1.0 - 1e-4).pow(dt)
            present_dir = dir_logit.sigmoid() * conduct * edge_mask
            carry = torch.maximum(carry * decay, present_dir)
            causal = torch.logit(carry.clamp(1e-4, 1.0 - 1e-4))

            summary = pool(state.flatten(-2), valid_tile)
            pool_x = pool(symlog(pose), valid_tile)
            goal_t = tile(symlog(g['goal']), m_br)
            rew_feat = self.reward_head(torch.cat([summary, pool_x, goal_t], dim=-1))
            rew = self.reward_mean(rew_feat)[..., 0]
            outputs.append((pose, sym_logit, dir_logit, causal, magnitude, rew, state, rew_feat, frontier))

        poses, sym_logits, dir_logits, causals, strengths, rewards, states, rew_feats, frontiers = [
            torch.stack(item, dim=1).unflatten(0, (b, m_br)) for item in zip(*outputs)
        ]
        return dict(pose=poses, edge=sym_logits, dir_edge=dir_logits, causal=causals,
                    strength=strengths, reward=rewards, state=states, reward_feature=rew_feats,
                    frontier=frontiers)

    def forward(self, d, removed=None, soft=0.0, native=False, detach_dist=False,
                return_fact_rollout=False, return_round_trip=False, latent_override=None,
                directed_cut=None):
        """Forward pass. Supports optional one-way directed edge intervention via directed_cut=(src_idx, dst_idx)."""
        g = extract_generic(d, self.attr_dim)
        facts = self._abduct(g, d, soft=soft)
        if latent_override is not None:
            alpha_ov, u_ov = latent_override
            probs_ov = alpha_ov.softmax(dim=-1)
            m_ov = probs_ov @ self.abduction.mechanisms
            facts = dict(facts, alpha=alpha_ov, probs=probs_ov, m=m_ov, u=u_ov)

        action, reset = g['a'], g['reset']
        b, k, n = action.shape[:3]
        ref_action = torch.zeros_like(action[:, :1])
        ref_reset = torch.zeros_like(reset[:, :1])

        if removed is not None:
            r = removed.size(-1)
            action_all = torch.cat([action, action[:, :, None].expand(-1, -1, r, -1, -1).flatten(1, 2), ref_action], dim=1)
            reset_all = torch.cat([reset, reset[:, :, None].expand(-1, -1, r, -1, -1).flatten(1, 2), ref_reset], dim=1)
            keep = torch.ones((b, k * (1 + r) + 1, n, n), device=action.device)
            ps, pd = pair_ids(n, action.device)
            src, dst = ps[removed].flatten(1), pd[removed].flatten(1)
            row = torch.arange(b, device=action.device)[:, None]
            branch = torch.arange(k, k * (1 + r), device=action.device)[None]
            keep[row, branch, src, dst] = 0.0
            keep[row, branch, dst, src] = 0.0
        elif directed_cut is not None:
            # One-way directed edge cut: zero ONLY src -> dst while keeping dst -> src intact!
            c_src, c_dst = directed_cut
            action_all = torch.cat([action, ref_action], dim=1)
            reset_all = torch.cat([reset, ref_reset], dim=1)
            keep = torch.ones((b, k + 1, n, n), device=action.device)
            keep[:, :k, c_src, c_dst] = 0.0
        else:
            action_all = torch.cat([action, ref_action], dim=1)
            reset_all = torch.cat([reset, ref_reset], dim=1)
            keep = None

        ref_slot = action_all.size(1) - 1
        out = self._rollout(g, d, facts, action_all, reset_all, ref_slot, keep=keep, soft=soft)
        base = {key: value[:, :k] for key, value in out.items()}
        ref_pose_full = out['pose'][:, ref_slot:ref_slot + 1]

        if removed is not None:
            edited = out['pose'][:, k:k * (1 + r)].unflatten(1, (k, r))
            base['edge_effect'] = base['pose'][:, :, None, ..., :self.pos_dim] - edited[..., :self.pos_dim]

        w_map = d['window'][:, None]
        widths = d['native_widths'][:, None]
        end_idx = d['end_idx'][0]
        weight = (w_map * widths[:, :, None]).clamp_min(0.0)
        weight = weight / weight.sum(-1, keepdim=True).clamp_min(1e-6)
        coarse_dir_edge = base['dir_edge'][:, :, None].masked_fill(~w_map[..., None, None], -1e4).amax(3)
        coarse = dict(
            pose=base['pose'][:, :, end_idx],
            ref_pose=ref_pose_full[:, :, end_idx],
            edge=noisy_or_logit(coarse_dir_edge),
            dir_edge=coarse_dir_edge,
            causal=base['causal'][:, :, end_idx],
            strength=base['strength'][:, :, None].masked_fill(~w_map[..., None, None], 0.0).amax(3),
            reward=(base['reward'][:, :, None] * weight).sum(-1),
            state=base['state'][:, :, end_idx],
            reward_feature=(base['reward_feature'][:, :, None] * weight[..., None]).sum(-2),
            frontier=base['frontier'][:, :, end_idx],
        )
        if 'edge_effect' in base:
            coarse['edge_effect'] = base['edge_effect'][:, :, :, end_idx]

        st_in = coarse['state'].detach() if detach_dist else coarse['state']
        rf_in = coarse['reward_feature'].detach() if detach_dist else coarse['reward_feature']
        p_d, p_s, p_l = self.position_dist(st_in[..., 0, :]).unflatten(-1, (self.pos_dim, 3, COMPONENTS)).unbind(-2)
        r_d, r_s, r_l = self.reward_dist(rf_in).unflatten(-1, (3, COMPONENTS)).unbind(-2)
        regime = self.regime(rf_in.mean((1, 2))).softmax(-1)
        p_d = p_d - (p_d * regime[:, None, None, None, None, :]).sum(dim=-1, keepdim=True)
        r_d = r_d - (r_d * regime[:, None, None, :]).sum(dim=-1, keepdim=True)
        coarse.update(
            graph=noisy_or_logit(facts['graph']),
            dir_graph=facts['graph'],
            alpha=facts['alpha'],
            probs=facts['probs'],
            m=facts['m'],
            u=facts['u'],
            innovation=facts['innovation'],
            kl=facts['kl'],
            mech_entropy=facts['mech_entropy'],
            w=regime,
            p_dist=(p_d, F.softplus(p_s) + 0.025, p_l),
            r_dist=(r_d, F.softplus(r_s) + 0.020, r_l),
        )

        if return_fact_rollout and self.use_abduct:
            fa_act = g['fa'][:, None]
            fa_rst = g['x'].new_zeros((b, 1, n, self.state_dim))
            f_out = self._rollout(
                g, d, facts, fa_act, fa_rst, ref_slot=0, keep=None, soft=soft,
                x_start=g['fact'][:, 0], widths_override=d['widths'], nominal_override=d['widths'],
                is_factual_pass=True,
            )
            coarse['fact_pose'] = f_out['pose'][:, 0]
            coarse['fact_edge'] = f_out['edge'][:, 0]
            coarse['fact_dir_edge'] = f_out['dir_edge'][:, 0]

        if return_round_trip and self.use_abduct:
            br = int(torch.randint(k, (1,), device=action.device).item())
            cf_seq = torch.cat([(g['x'] + reset[:, br])[:, None], coarse['pose'][:, br].detach()], dim=1)
            rt_alpha, rt_probs, rt_m = self.abduction.encode_mechanisms(
                cf_seq, action[:, br], d['widths'], g['attr'], g['valid']
            )
            coarse['rt_alpha'] = rt_alpha
            coarse['rt_probs'] = rt_probs
            coarse['rt_m'] = rt_m

        if native:
            coarse['native'] = {
                key: base[key] for key in ('pose', 'edge', 'dir_edge', 'causal', 'strength', 'reward') if key in base
            }
            if 'edge_effect' in base:
                coarse['native']['edge_effect'] = base['edge_effect']
        return coarse

    def pearl_abduct(self, d, steps=5, lr=0.04, reg_alpha=0.25, reg_u=0.35):
        if steps <= 0 or not self.use_abduct:
            return self.forward(d)

        g = extract_generic(d, self.attr_dim)
        with torch.no_grad():
            facts0 = self._abduct(g, d, soft=0.0)
        alpha0, u0 = facts0['alpha'].detach(), facts0['u'].detach()
        alpha_opt = alpha0.clone().requires_grad_(True)
        u_opt = u0.clone().requires_grad_(True)

        b, n, _ = g['x'].shape
        fa_act = g['fa'][:, None]
        fa_rst = g['x'].new_zeros((b, 1, n, self.state_dim))
        true_fact = g['fact'][:, 1:]
        v_mask = g['valid'][:, None, :, None]
        f_scale = ((true_fact - g['fact'][:, 0:1]).square() * v_mask).sum(dim=(1, 2, 3))
        f_scale = (f_scale / (v_mask.sum(dim=(1, 2, 3)) * self.state_dim).clamp_min(1.0)).sqrt().clamp_min(0.15)
        inv_s2 = (1.0 / f_scale.square())[:, None, None, None]

        prev_grads = [p.requires_grad for p in self.parameters()]
        for p in self.parameters():
            p.requires_grad_(False)
        try:
            opt = torch.optim.Adam([alpha_opt, u_opt], lr=lr)
            for _ in range(steps):
                opt.zero_grad()
                probs = alpha_opt.softmax(dim=-1)
                m_cur = probs @ self.abduction.mechanisms
                f_cur = dict(facts0, alpha=alpha_opt, probs=probs, m=m_cur, u=u_opt)
                f_out = self._rollout(
                    g, d, f_cur, fa_act, fa_rst, ref_slot=0, keep=None, soft=0.0,
                    x_start=g['fact'][:, 0], widths_override=d['widths'], nominal_override=d['widths'],
                    is_factual_pass=True,
                )
                rec = ((f_out['pose'][:, 0] - true_fact).square() * inv_s2 * v_mask).sum() / (
                    v_mask.sum() * self.state_dim
                ).clamp_min(1.0)
                prior = 0.5 * reg_alpha * (alpha_opt - alpha0).square().mean() + 0.5 * reg_u * (u_opt - u0).square().mean()
                (rec + prior).backward()
                torch.nn.utils.clip_grad_norm_([alpha_opt, u_opt], 2.0)
                opt.step()
        finally:
            for p, gr in zip(self.parameters(), prev_grads):
                p.requires_grad_(gr)

        with torch.no_grad():
            return self.forward(d, latent_override=(alpha_opt.detach(), u_opt.detach()))
