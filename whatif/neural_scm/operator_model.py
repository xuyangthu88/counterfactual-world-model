"""Stage 39: NeuralOpWhatIf — 100% Pure-Neural Bilinear Dynamic-Operator Causal Counterfactual World Model.

Zero hardcoded rigid-body mechanics (NO SAT, NO SE(3)/Rodrigues, NO Newton-Euler/Coulomb, NO PBD,
NO 2-waypoint PD controller) and zero benchmark-specific tricks (NO z_enc, NO XY-only centering,
NO static-mass role branches, NO d['same'] flag).

Upgrades PureNeuralWhatIf with three strictly domain-agnostic, pure-neural architectural advances
working over arbitrary state spaces R^{d_x}:
  1. Low-Rank Neural Bilinear Dynamic Operators (Hypernetwork Jacobians in R^{d_x x d_x}):
     - Local self/action operator: b_i + U_a(V_a^T a_i) + U_0(V_0^T (x_i - x_0)) + U_v(V_v^T v_i)
     - Pairwise edge operator:     b_ij + U_x(V_x^T (x_j - x_i)) + U_v(V_v^T (v_j - v_i))
     - Neural DeltaGraph operator: b_ij^d + U_dx(V_dx^T (dx_j - dx_i)) + U_dv(V_dv^T dv_i)
  2. 4-Layer Pre-LN Multi-Head Relational Attention Context GNN at t=0 (strictly masked by pair_mask * omit).
  3. Universal Euclidean inner-product relational feature <x_j - x_i, v_j - v_i> in R^{d_x} +
     Pre-LN Residual FFN after factor GRU updates.
"""
import torch
from torch import nn
from torch.nn import functional as F

from whatif.effects.data import pair_ids
from whatif.effects.model import COMPONENTS, FACTORS
from whatif.mechanism.model import K, U, pairs, pool, tile
from .model import (
    NeuralPearlAbduction,
    extract_generic,
    interpolate_linear_rates,
    mlp,
    sparse_gate,
    symlog,
    valid_pair_mask,
)


def _apply_lowrank_op(uv_flat, vec, out_dim, in_dim, rank):
    """Apply neural hypernetwork low-rank operator U (V^T vec) in arbitrary R^{in_dim} -> R^{out_dim}.

    uv_flat: (..., rank * (out_dim + in_dim))
    vec:     (..., in_dim)
    Returns: (..., out_dim), smoothly bounded via tanh on U, V factors for stability.
    """
    u_raw, v_raw = uv_flat.split([rank * out_dim, rank * in_dim], dim=-1)
    U_mat = torch.tanh(u_raw).unflatten(-1, (out_dim, rank))
    V_mat = torch.tanh(v_raw).unflatten(-1, (in_dim, rank))
    proj = torch.einsum('...ir,...i->...r', V_mat, vec)
    return torch.einsum('...or,...r->...o', U_mat, proj)


class RelationalAttentionContextGNN(nn.Module):
    """4-layer Pre-LN multi-head relational graph attention at t=0 over generic relative states.

    Strictly masked by edge_mask (= pair_mask * omit) for exact 0.00e+00 causal isolation.
    """

    def __init__(self, state_dim, attr_dim, hidden=144, layers=4, heads=4, dropout=0.06):
        super().__init__()
        self.heads = heads
        self.head_dim = hidden // heads
        self.node_in = mlp(attr_dim + state_dim + 1, hidden, hidden, dropout)
        rel_in = 2 * state_dim + 1
        self.edge_proj = nn.ModuleList([mlp(2 * hidden + rel_in, hidden + heads, hidden, dropout) for _ in range(layers)])
        self.ffns = nn.ModuleList([mlp(hidden, hidden, hidden, dropout) for _ in range(layers)])
        self.norms1 = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.norms2 = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])

    def forward(self, x, attr, valid, edge_mask):
        dx = x[..., None, :, :] - x[..., :, None, :]             # (BM, N, N, d_x)
        rel = torch.cat([dx, symlog(dx), dx.norm(dim=-1, keepdim=True)], dim=-1)
        h = self.node_in(torch.cat([attr, symlog(x), valid[..., None]], dim=-1))
        has_nbr = (edge_mask.sum(dim=-2, keepdim=True).transpose(-1, -2) > 0.5).to(h)  # (BM, N, 1)

        for e_net, ffn, n1, n2 in zip(self.edge_proj, self.ffns, self.norms1, self.norms2):
            out = e_net(torch.cat([pairs(h), rel], dim=-1))
            val, attn_l = out[..., :-self.heads], out[..., -self.heads:]
            # Masked attention strictly over incoming edges i -> j (dim -3)
            attn_l = attn_l.masked_fill(edge_mask[..., None] < 0.5, -1e4)
            attn_w = attn_l.softmax(dim=-3) * edge_mask[..., None]
            val_h = val.unflatten(-1, (self.heads, self.head_dim))
            agg = torch.einsum('bijh,bijhd->bjhd', attn_w, val_h).flatten(-2) * has_nbr
            h = n1(h + agg)
            h = n2(h + ffn(h))
        return h


class NeuralOpWhatIf(nn.Module):
    """100% Pure-Neural Bilinear Dynamic-Operator Causal Counterfactual World Model."""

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
        mu_dim = self.mech_dim + U
        dx, da, r = state_dim, action_dim, self.rank

        self.abduction = NeuralPearlAbduction(state_dim, attr_dim, action_dim,
                                              hidden=feature, mech_dim=self.mech_dim, dropout=dropout)
        self.context_gnn = RelationalAttentionContextGNN(state_dim, attr_dim, hidden=feature,
                                                         layers=layout_layers, heads=4, dropout=dropout)

        node_in = 2 * dx + attr_dim + mu_dim + feature
        self.node_enc = mlp(node_in, feature, feature, dropout)
        self.factor_init = nn.ModuleList([mlp(feature + dx, width, feature, dropout) for _ in range(FACTORS)])
        self.state_norm = nn.LayerNorm(width)

        # Pure-neural local action injection
        self.action_enc = mlp(FACTORS * width + dx + da + 2, FACTORS * width, feature, dropout)

        # Pure-neural local self-dynamics WITH low-rank bilinear operators on (a_i, x_i - x_0, v_i)!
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

        # Dynamic edge & nested object-factor causal graph generator
        q_in = 2 * FACTORS * width + 3 * dx + mu_dim + feature + attr_dim
        self.node_query = mlp(q_in, feature, feature, dropout)
        self.node_query_norm = nn.LayerNorm(feature)

        # Universal Euclidean pairwise features: rel_x, symlog(rel_x), ||rel_x||, rel_v, symlog(rel_v), ||rel_v||, <rel_x, rel_v>
        rel_in = 2 * feature + 4 * dx + 3 + 2 * attr_dim + 2 * mu_dim + 1 + 2
        self.rel_enc = mlp(rel_in, edge_dim, edge_dim, dropout)
        self.rel_norm = nn.LayerNorm(edge_dim)

        self.edge_gate_head = mlp(edge_dim, 4 + 2 * (FACTORS ** 2), edge_dim, dropout)

        # Fused edge factor message + Bilinear Dynamic Operator on (x_j - x_i) & (v_j - v_i)!
        self.edge_op_dim = r * (dx + dx)
        edge_out = FACTORS * width + dx + 2 * self.edge_op_dim
        self.edge_msg = mlp(edge_dim + FACTORS * width, edge_out, edge_dim, dropout)
        nn.init.normal_(self.edge_msg[-1].weight[FACTORS * width:], std=0.02)
        nn.init.zeros_(self.edge_msg[-1].bias[FACTORS * width:])
        self.edge_op_scale = nn.Parameter(torch.tensor([0.30, 0.30]))

        # Coupled Neural DeltaGraph WITH Bilinear Sensitivity Transport Operator on (dx_j - dx_i) & dv_i!
        if self.use_delta_prop:
            d_in = edge_dim + FACTORS * width + 3 * dx
            delta_out = FACTORS * width + dx + 2 * self.edge_op_dim
            self.delta_msg = mlp(d_in, delta_out, edge_dim, dropout)
            self.switch_msg = mlp(edge_dim + FACTORS * width, edge_out, edge_dim, dropout)
            for mod in (self.delta_msg, self.switch_msg):
                nn.init.zeros_(mod[-1].weight)
                nn.init.zeros_(mod[-1].bias)
            self.delta_op_scale = nn.Parameter(torch.tensor([0.25, 0.25]))

        # Factor recurrent update + Pre-LN residual FFN + zero-anchored velocity response
        self.recurrent = nn.GRUCell(width + mu_dim + 2, width)
        self.state_ffn = mlp(width, width, width * 2, dropout)
        self.state_ffn_norm = nn.LayerNorm(width)
        self.vel_resp = mlp(2 * FACTORS * width + mu_dim + 2, dx, feature, dropout)
        nn.init.normal_(self.vel_resp[-1].weight, std=0.02)
        nn.init.zeros_(self.vel_resp[-1].bias)

        # Generic neural divergence-gated exogenous noise preservation
        if self.use_exo:
            self.exo_gate = mlp(5 + mu_dim, dx, feature // 2, dropout)
            self.exo_log_decay = nn.Parameter(torch.tensor(0.5))
            nn.init.zeros_(self.exo_gate[-1].weight)
            nn.init.constant_(self.exo_gate[-1].bias, 1.5)

        # Reward & coupled 4-component counterfactual action-effect mixture distribution heads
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
        prior_feat = torch.tanh(tile(facts['graph'], m_br) / 3.0)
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
        carry = torch.zeros_like(prior_feat)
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

            # 2. Pure-neural local self-dynamics with Bilinear Operators on (a_i, x_i - x_0, v_i)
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

            hop_logits, hop_conducts, hop_persists, hop_strengths = [], [], [], []
            alpha_hop = (fraction / self.hops)[..., None]
            last_dw_in = None
            attr_pair = pairs(attr_tile)
            time_pair = time[:, None].expand(-1, n, -1, -1)

            # 3. L-hop shared-weight pure-neural Bilinear Dynamic-Operator causal graph propagation
            for _ in range(self.hops):
                q_node = self.node_query_norm(self.node_query(torch.cat([
                    state.flatten(-2), message.flatten(-2), symlog(proposed),
                    symlog(proposed - x0), symlog(v_curr), mu_node, ctx, attr_tile,
                ], dim=-1)))

                rel_x = proposed[:, None, :, :] - proposed[:, :, None, :]
                rel_v = v_curr[:, None, :, :] - v_curr[:, :, None, :]
                # Universal Euclidean inner product in R^{d_x} (dimension-agnostic approach/separation cue!)
                xv_dot = symlog((rel_x * rel_v).sum(dim=-1, keepdim=True))
                r_ij = self.rel_norm(self.rel_enc(torch.cat([
                    pairs(q_node), rel_x, symlog(rel_x), rel_x.norm(dim=-1, keepdim=True),
                    rel_v, symlog(rel_v), rel_v.norm(dim=-1, keepdim=True), xv_dot,
                    attr_pair, mu_pair, prior_feat[..., None], time_pair,
                ], dim=-1)))

                p_l, c_l, s_l, per_l, op_l, va_l = self.edge_gate_head(r_ij).split(
                    [1, 1, 1, 1, FACTORS ** 2, FACTORS ** 2], dim=-1)
                logit_h = 0.5 * (p_l[..., 0] + p_l[..., 0].transpose(-1, -2))
                contact = logit_h.sigmoid()
                conduct_h = (c_l[..., 0] + 1.5).sigmoid()
                strength_h = F.softplus(s_l[..., 0])
                persist_h = per_l[..., 0].sigmoid()

                if self.use_sparse_graph:
                    gate = sparse_gate(contact, self.gate_threshold, soft)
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

                hop_logits.append(logit_h)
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

            logit = torch.stack(hop_logits, dim=0).amax(dim=0)
            conduct = torch.stack(hop_conducts, dim=0).amax(dim=0)
            persist_p = torch.stack(hop_persists, dim=0).amax(dim=0)
            magnitude = torch.stack(hop_strengths, dim=0).amax(dim=0)

            pose = proposed
            vel = v_curr

            decay = persist_p.clamp(1e-4, 1.0 - 1e-4).pow(dt)
            present_edge = logit.sigmoid() * conduct * edge_mask
            carry = torch.maximum(carry * decay, present_edge)
            causal = torch.logit(carry.clamp(1e-4, 1.0 - 1e-4))

            summary = pool(state.flatten(-2), valid_tile)
            pool_x = pool(symlog(pose), valid_tile)
            goal_t = tile(symlog(g['goal']), m_br)
            rew_feat = self.reward_head(torch.cat([summary, pool_x, goal_t], dim=-1))
            rew = self.reward_mean(rew_feat)[..., 0]
            outputs.append((pose, logit, causal, magnitude, rew, state, rew_feat))

        poses, logits, causals, strengths, rewards, states, rew_feats = [
            torch.stack(item, dim=1).unflatten(0, (b, m_br)) for item in zip(*outputs)
        ]
        return dict(pose=poses, edge=logits, causal=causals, strength=strengths,
                    reward=rewards, state=states, reward_feature=rew_feats)

    def forward(self, d, removed=None, soft=0.0, native=False, detach_dist=False,
                return_fact_rollout=False, return_round_trip=False, latent_override=None):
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
        coarse = dict(
            pose=base['pose'][:, :, end_idx],
            ref_pose=ref_pose_full[:, :, end_idx],
            edge=base['edge'][:, :, None].masked_fill(~w_map[..., None, None], -1e4).amax(3),
            causal=base['causal'][:, :, end_idx],
            strength=base['strength'][:, :, None].masked_fill(~w_map[..., None, None], 0.0).amax(3),
            reward=(base['reward'][:, :, None] * weight).sum(-1),
            state=base['state'][:, :, end_idx],
            reward_feature=(base['reward_feature'][:, :, None] * weight[..., None]).sum(-2),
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
            graph=facts['graph'],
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
            coarse['native'] = {key: base[key] for key in ('pose', 'edge', 'causal', 'strength', 'reward') if key in base}
            if 'edge_effect' in base:
                coarse['native']['edge_effect'] = base['edge_effect']
        return coarse

    def pearl_abduct(self, d, steps=5, lr=0.12, reg_alpha=0.25, reg_u=0.35):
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
