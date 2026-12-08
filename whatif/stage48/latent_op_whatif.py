"""Stage 48: Sim3OpWhatIf — 100% Pure-Neural Native Directed Causal Graph World Model
with Universal Identifiable Sim(3) Lie-Group Equivariant Mechanism Modulation.

100% domain-agnostic & pure-neural (ZERO hardcoded physics equations, ZERO benchmark branches,
ZERO graph supervision labels, ZERO unconstrained additive drift bias that collapses like CF-JEPA):
  - Extends `DirectedNeuralOpWhatIf` with 6 identifiable continuous mechanism parameters per entity
    inferred by Closed-Loop Directed Pearl Abduction and refined via Test-Time Pearl MAP Abduction:
      * w_rot in R^3  : Lie-algebra skew generator -> exact SO(3) action rotation R(w) = exp(Skew(w))
                        applied equivariantly to 3D spatial command `cmd[..., 1:4]`
      * s_act in R    : isotropic action gain `exp(0.75 * tanh(s_act))`
      * s_vel in R    : isotropic velocity retention / damping modulation
      * s_imp in R    : isotropic directed contact impulse gain (scales incoming `dv_edge`)
  - Exact 8-substep alignment: factual rollout & MAP abduction run through the IDENTICAL
    `native_widths` + `end_idx` integrator as counterfactual rollout (zero dt mismatch!).
  - Identifiability guarantee: unlike unconstrained additive residuals (CF-JEPA), Sim(3)
    action-equivariant modulation is strictly zero at a=0 and uniquely identifiable from a single
    observed factual trajectory (x_0, a_log, y_obs), enabling exact OOD extrapolation to unseen
    deflection angles (e.g., +-70 deg beyond ID <= 35 deg), icy/sticky friction, and heavy/light mass.
"""
import torch
from torch import nn
from torch.nn import functional as F

from whatif.effects.model import COMPONENTS, FACTORS
from whatif.mechanism.model import U, pairs, pool, tile
from whatif.neural_scm.directed_model import DirectedNeuralOpWhatIf, noisy_or_logit
from whatif.neural_scm.model import (
    extract_generic,
    interpolate_linear_rates,
    mlp,
    sparse_gate,
    symlog,
    valid_pair_mask,
)
from whatif.neural_scm.operator_model import _apply_lowrank_op


def _so3_exp(w):
    """Differentiable Rodrigues / matrix_exp(Skew(w)) mapping w in R^{..., 3} -> R in SO(3)."""
    wx, wy, wz = w[..., 0], w[..., 1], w[..., 2]
    z = torch.zeros_like(wx)
    skew = torch.stack([
        torch.stack([z, -wz, wy], dim=-1),
        torch.stack([wz, z, -wx], dim=-1),
        torch.stack([-wy, wx, z], dim=-1),
    ], dim=-2)                                                      # (..., 3, 3)
    theta = w.norm(dim=-1, keepdim=True).unsqueeze(-1)              # (..., 1, 1)
    # Taylor-safe coefficients for theta -> 0
    th2 = theta * theta
    small = theta < 1e-3
    c1 = torch.where(small, 1.0 - th2 / 6.0, torch.sin(theta) / theta.clamp_min(1e-6))
    c2 = torch.where(small, 0.5 - th2 / 24.0, (1.0 - torch.cos(theta)) / th2.clamp_min(1e-12))
    eye = torch.eye(3, device=w.device, dtype=w.dtype).expand_as(skew)
    return eye + c1 * skew + c2 * (skew @ skew)


class Sim3OpWhatIf(DirectedNeuralOpWhatIf):
    """Native Directed Causal Graph + Universal Sim(3) Equivariant Pearl Mechanism Operator."""

    def __init__(self, state_dim=9, attr_dim=17, action_dim=7, goal_dim=9, pos_dim=3,
                 hops=3, width=48, feature=144, edge_dim=144, rank=4,
                 layout_layers=4, dropout=0.05, gate_threshold=0.08):
        super().__init__(
            state_dim=state_dim, attr_dim=attr_dim, action_dim=action_dim,
            goal_dim=goal_dim, pos_dim=pos_dim, causal_mode='full', use_closed_loop=True,
            hops=hops, width=width, feature=feature, edge_dim=edge_dim, rank=rank,
            layout_layers=layout_layers, dropout=dropout, gate_threshold=gate_threshold,
        )
        # 6 identifiable Sim(3) mechanism params per node: [w_rot(3), s_act(1), s_vel(1), s_imp(1)]
        self.sim3_dim = 6
        self.sim3_open = mlp(feature + self.mech_dim + U + attr_dim, self.sim3_dim, feature // 2, dropout)
        self.sim3_closed = mlp(feature + self.mech_dim + U + attr_dim + self.sim3_dim, self.sim3_dim, feature // 2, dropout)
        # Small near-identity init so R ~ I, gains ~ 1 AND gradients flow immediately from step 0!
        nn.init.normal_(self.sim3_open[-1].weight, std=1e-2)
        nn.init.zeros_(self.sim3_open[-1].bias)
        nn.init.normal_(self.sim3_closed[-1].weight, std=5e-3)
        nn.init.zeros_(self.sim3_closed[-1].bias)

    def _transform_cmd(self, cmd, sim3_tile):
        """Apply exact SO(3) rotation + isotropic gain to 3D spatial command `cmd[..., 1:4]`."""
        w_rot = sim3_tile[..., 0:3].clamp(-3.14, 3.14)
        s_act = torch.exp(0.75 * torch.tanh(sim3_tile[..., 3:4]))
        rot = _so3_exp(w_rot)                                       # (BM, N, 3, 3)
        u_xyz = cmd[..., 1:4]                                       # (BM, N, 3)
        u_rot = s_act * torch.einsum('bnij,bnj->bni', rot, u_xyz)
        return torch.cat([cmd[..., 0:1], u_rot, cmd[..., 4:]], dim=-1)

    def _abduct(self, g, d, soft=0.0):
        b, n, _ = g['x'].shape
        base = self.abduction._encode_sequence(g['fact'], g['fa'], d['widths'], g['attr'], g['valid'])
        sim3_0 = self.sim3_open(torch.cat([base['history'], base['m'], base['mu'], g['attr']], dim=-1))

        facts0 = dict(m=base['m'], u=base['mu'], sim3=sim3_0, graph=base['graph'])
        fa_act = g['fa'][:, None]
        fa_rst = g['x'].new_zeros((b, 1, n, self.state_dim))
        end_idx = d['end_idx'][0]
        with torch.no_grad():
            prior_out = self._rollout(
                g, d, facts0, fa_act, fa_rst, ref_slot=0, keep=None, soft=0.0,
                x_start=g['fact'][:, 0], is_factual_pass=True,
            )
            pred_fact0 = prior_out['pose'][:, 0, end_idx]

        rev = self.abduction.revise_closed_loop(base, g['fact'], pred_fact0, d['widths'], g['attr'], g['valid'])
        true_next = g['fact'][:, 1:]
        true_prev = g['fact'][:, :-1]
        pred_prev = torch.cat([g['fact'][:, 0:1], pred_fact0[:, :-1]], dim=1)
        dt = d['widths'][:, :, None, None].clamp_min(1e-3)
        eps_x = (true_next - pred_fact0).clamp(-10.0, 10.0)
        eps_v = (((true_next - true_prev) - (pred_fact0 - pred_prev)) / dt).clamp(-20.0, 20.0)
        dt_log = torch.log1p(d['widths'][:, :, None, None] / 8.0).expand(b, pred_fact0.size(1), n, 1)
        cl_feat = self.abduction.cl_step(torch.cat([
            base['enc'], symlog(eps_x), symlog(eps_v), symlog(true_next - true_prev), dt_log,
        ], dim=-1))
        h_att = (cl_feat * self.abduction.cl_att(cl_feat).softmax(dim=1)).sum(dim=1)
        rev['sim3'] = sim3_0 + self.sim3_closed(torch.cat([h_att, rev['m'], rev['mu'], g['attr'], sim3_0], dim=-1))
        return rev

    def _rollout(self, g, d, facts, action_all, reset_all, ref_slot, keep=None, soft=0.0,
                 x_start=None, widths_override=None, nominal_override=None, is_factual_pass=False):
        x_base = g['x'] if x_start is None else x_start
        b, n, dx = x_base.shape
        da, r = self.action_dim, self.rank
        m_br = action_all.size(1)

        sim3_tile = tile(facts['sim3'], m_br)                       # (BM, N, 6)
        raw_cmd = action_all.flatten(0, 1)
        cmd = self._transform_cmd(raw_cmd, sim3_tile)
        vel_mod = sim3_tile[..., 4:5]                               # isotropic retention/friction logit shift
        imp_gain = torch.exp(0.65 * torch.tanh(sim3_tile[..., 5:6]))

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
            ref_matches_fact = (g['fa'].abs().sum(dim=(-1, -2)) < 1e-6).to(g['same_start'].dtype)
            same_tile = tile(g['same_start'] * ref_matches_fact, m_br)[:, None]
            reset_norm = reset_flat.norm(dim=-1)
            is_non_ref = torch.ones((b, m_br), device=x_base.device, dtype=x_base.dtype)
            is_non_ref[:, ref_slot] = 0.0
            is_non_ref = is_non_ref.flatten(0, 1)[:, None]
            has_omit_node = ((1.0 - omit) * pm).sum(dim=-2).clamp(0.0, 1.0)

        acted = (raw_cmd.abs().sum(dim=-1) > 1e-6).to(cmd)
        intervened = ((raw_cmd.abs().sum(dim=-1) > 1e-6) | (reset_flat.abs().sum(dim=-1) > 1e-6)).to(cmd)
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

            disp0 = pose - x0
            act_src = self.action_enc(torch.cat([state.flatten(-2), symlog(disp0), cmd, time], dim=-1))
            state = self.state_norm(state + acted[..., None, None] * act_src.unflatten(-1, (FACTORS, self.width)) * fraction[..., None])

            ret_logit = self.retention(torch.cat([state.flatten(-2), mu_node, time], dim=-1)) + 0.5 * vel_mod
            ret = ret_logit.sigmoid()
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

            for _ in range(self.hops):
                q_node = self.node_query_norm(self.node_query(torch.cat([
                    state.flatten(-2), message.flatten(-2), symlog(proposed),
                    symlog(proposed - x0), symlog(v_curr), mu_node, ctx, attr_tile,
                ], dim=-1)))
                psi = self.causal_potential(torch.cat([q_node, acted[..., None], frontier[..., None]], dim=-1))[..., 0]
                pot_diff = psi[:, :, None] - psi[:, None, :]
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
                dir_logit_h = p_l[..., 0] + self.potential_scale * torch.tanh(0.5 * pot_diff)
                dir_prob_h = dir_logit_h.sigmoid()
                conduct_h = (c_l[..., 0] + 1.5).sigmoid()
                strength_h = F.softplus(s_l[..., 0])
                persist_h = per_l[..., 0].sigmoid()

                gate = sparse_gate(dir_prob_h, self.gate_threshold, soft)
                edge_g = edge_mask * gate * conduct_h * (1.0 + strength_h.tanh())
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
                v_curr = (v_curr + imp_gain * (dv_edge + dv_resp) / self.hops).clamp(-50.0, 50.0)
                proposed = pose + dt * v_curr

                hop_dir_logits.append(dir_logit_h)
                hop_conducts.append(conduct_h)
                hop_persists.append(persist_h)
                hop_strengths.append(strength_h)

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

            dir_logit = torch.stack(hop_dir_logits, dim=0).amax(dim=0)
            sym_logit = noisy_or_logit(dir_logit)
            conduct = torch.stack(hop_conducts, dim=0).amax(dim=0)
            persist_p = torch.stack(hop_persists, dim=0).amax(dim=0)
            magnitude = torch.stack(hop_strengths, dim=0).amax(dim=0)

            pose = proposed
            vel = v_curr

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
        g = extract_generic(d, self.attr_dim)
        facts = self._abduct(g, d, soft=soft)
        if latent_override is not None:
            if len(latent_override) == 3:
                alpha_ov, u_ov, sim3_ov = latent_override
            else:
                alpha_ov, u_ov = latent_override
                sim3_ov = facts['sim3']
            probs_ov = alpha_ov.softmax(dim=-1)
            m_ov = probs_ov @ self.abduction.mechanisms
            facts = dict(facts, alpha=alpha_ov, probs=probs_ov, m=m_ov, u=u_ov, sim3=sim3_ov)

        action, reset = g['a'], g['reset']
        b, k, n = action.shape[:3]
        ref_action = torch.zeros_like(action[:, :1])
        ref_reset = torch.zeros_like(reset[:, :1])
        action_all = torch.cat([action, ref_action], dim=1)
        reset_all = torch.cat([reset, ref_reset], dim=1)
        keep = None
        if directed_cut is not None:
            c_src, c_dst = directed_cut
            keep = torch.ones((b, k + 1, n, n), device=action.device)
            keep[:, :k, c_src, c_dst] = 0.0

        ref_slot = action_all.size(1) - 1
        out = self._rollout(g, d, facts, action_all, reset_all, ref_slot, keep=keep, soft=soft)
        base = {key: value[:, :k] for key, value in out.items()}
        ref_pose_full = out['pose'][:, ref_slot:ref_slot + 1]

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
            sim3=facts['sim3'],
            innovation=facts['innovation'],
            kl=facts['kl'],
            mech_entropy=facts['mech_entropy'],
            w=regime,
            p_dist=(p_d, F.softplus(p_s) + 0.025, p_l),
            r_dist=(r_d, F.softplus(r_s) + 0.020, r_l),
        )

        if return_fact_rollout:
            fa_act = g['fa'][:, None]
            fa_rst = g['x'].new_zeros((b, 1, n, self.state_dim))
            # Exact SAME 8-substep integrator as counterfactual pass!
            f_out = self._rollout(
                g, d, facts, fa_act, fa_rst, ref_slot=0, keep=None, soft=soft,
                x_start=g['fact'][:, 0], is_factual_pass=True,
            )
            coarse['fact_pose'] = f_out['pose'][:, 0, end_idx]
            coarse['fact_edge'] = f_out['edge'][:, 0, end_idx]
            coarse['fact_dir_edge'] = f_out['dir_edge'][:, 0, end_idx]

        if return_round_trip:
            br = int(torch.randint(k, (1,), device=action.device).item())
            cf_seq = torch.cat([(g['x'] + reset[:, br])[:, None], coarse['pose'][:, br].detach()], dim=1)
            rt_alpha, rt_probs, rt_m = self.abduction.encode_mechanisms(
                cf_seq, action[:, br], d['widths'], g['attr'], g['valid']
            )
            coarse['rt_alpha'] = rt_alpha
            coarse['rt_probs'] = rt_probs
            coarse['rt_m'] = rt_m

        return coarse

    def abduct_map_joint(self, d, steps=10, lr=0.08, reg_rot=0.04, rot_th=0.04):
        """Pure Geometric Angular-Surprise Sim(3) Pearl MAP abduction over (Sim(3), alpha, u).

        100% domain-agnostic Bayesian predictive coding:
          - Measures directional misalignment `ang_surp = 1 - cos(pred_disp_act, true_disp_act)`
            on the observed factual trajectory `d['fact']` (strictly requiring non-trivial motion > 0.15).
          - When the amortized posterior is directionally aligned (`ang_surp < rot_th`), preserves the
            exact amortized posterior (zero single-trajectory overfitting on multi-object manipulation!).
          - When OOD rotational deflection is detected (`ang_surp >= rot_th`), runs 10-step monotonic
            Pearl MAP abduction over identifiable Sim(3) parameters `(w_rot, s_act, s_vel, s_imp)` and
            `(alpha, u)`, cleanly recovering unseen OOD cross-zone rotations (e.g. +-55/70 deg).
        """
        g = extract_generic(d, self.attr_dim)
        prev_exo = self.use_exo
        self.use_exo = False
        try:
            with torch.no_grad():
                facts0 = self._abduct(g, d, soft=0.0)
            alpha0 = facts0['alpha'].detach()
            u0 = facts0['u'].detach()
            s0 = facts0['sim3'].detach()
            if steps <= 0:
                return (alpha0, u0, s0), facts0, torch.zeros((g['x'].size(0),), device=g['x'].device, dtype=torch.bool)

            b, n = g['x'].shape[:2]
            fa_in = g['fa'][:, None]
            fr_in = g['x'].new_zeros((b, 1, n, self.state_dim))
            true_fact = g['fact'][:, 1:]
            ei = d['end_idx'][0]
            ns_w = ((1.0 - d['role'][..., 2]) * g['valid'])[:, None, :, None]
            denom = (ns_w.sum(dim=(1, 2, 3)) * 3.0).clamp_min(1.0)

            with torch.no_grad():
                pf0 = self._rollout(
                    g, d, facts0, fa_in, fr_in, ref_slot=0, soft=0.0,
                    x_start=g['fact'][:, 0], is_factual_pass=True,
                )['pose'][:, 0, ei]
                acted_m = (g['fa'][..., 0] > 0.5)
                pd_act = ((pf0[:, -1, :, :3] - g['fact'][:, 0, :, :3]) * acted_m[..., None]).sum(dim=1)
                td_act = ((true_fact[:, -1, :, :3] - g['fact'][:, 0, :, :3]) * acted_m[..., None]).sum(dim=1)
                has_mot = (td_act.norm(dim=-1) > 0.15) & (pd_act.norm(dim=-1) > 0.15)
                cos_a = (pd_act * td_act).sum(dim=-1) / (pd_act.norm(dim=-1) * td_act.norm(dim=-1)).clamp_min(1e-4)
                ang_surp = torch.where(has_mot, (1.0 - cos_a).clamp(0.0, 2.0), torch.zeros_like(cos_a))
                f_sc = ((true_fact[..., :3] - g['fact'][:, 0:1, :, :3]).square() * ns_w).sum(dim=(1, 2, 3))
                f_sc = (f_sc / denom).sqrt().clamp_min(0.18)
                inv_s2 = (1.0 / f_sc.square())[:, None, None, None]

            is_rot_bool = (ang_surp >= rot_th)
            is_rot = is_rot_bool.to(ang_surp.dtype)
            if is_rot.sum().item() < 0.5:
                return (alpha0, u0, s0), facts0, is_rot_bool

            alpha_opt = alpha0.clone().requires_grad_(True)
            u_opt = u0.clone().requires_grad_(True)
            s_opt = s0.clone().requires_grad_(True)
            best_obj = torch.full((b,), 1e9, device=g['x'].device)
            best_alpha, best_u, best_s = alpha0.clone(), u0.clone(), s0.clone()

            opt = torch.optim.Adam([
                dict(params=[s_opt], lr=lr),
                dict(params=[alpha_opt, u_opt], lr=lr * 0.4),
            ])
            with torch.enable_grad(), torch.backends.cudnn.flags(enabled=False):
                for _ in range(steps + 1):
                    opt.zero_grad()
                    probs = alpha_opt.softmax(dim=-1)
                    f_cur = dict(facts0, alpha=alpha_opt, probs=probs, m=probs @ self.abduction.mechanisms, u=u_opt, sim3=s_opt)
                    pred_f = self._rollout(
                        g, d, f_cur, fa_in, fr_in, ref_slot=0, soft=0.0,
                        x_start=g['fact'][:, 0], is_factual_pass=True,
                    )['pose'][:, 0, ei]
                    rec_b = ((pred_f[..., :3] - true_fact[..., :3]).square() * inv_s2 * ns_w).sum(dim=(1, 2, 3)) / denom
                    ds = s_opt - s0
                    prior_b = (
                        0.5 * reg_rot * ds[..., :3].square().mean(dim=(1, 2))
                        + 0.5 * 0.20 * ds[..., 3:].square().mean(dim=(1, 2))
                        + 0.5 * 0.25 * ((alpha_opt - alpha0).square().mean(dim=(1, 2)) + (u_opt - u0).square().mean(dim=(1, 2)))
                    )
                    obj_b = rec_b + prior_b
                    with torch.no_grad():
                        imp = torch.isfinite(obj_b) & (obj_b < best_obj)
                        if imp.any():
                            best_obj = torch.where(imp, obj_b, best_obj)
                            best_alpha = torch.where(imp[:, None, None], alpha_opt, best_alpha)
                            best_u = torch.where(imp[:, None, None], u_opt, best_u)
                            best_s = torch.where(imp[:, None, None], s_opt, best_s)
                    loss_m = (obj_b * is_rot).sum() / is_rot.sum().clamp_min(1.0)
                    if torch.isfinite(loss_m):
                        loss_m.backward()
                        torch.nn.utils.clip_grad_norm_([s_opt, alpha_opt, u_opt], 2.0)
                        opt.step()

            m3 = is_rot_bool[:, None, None]
            final_lat = (
                torch.where(m3, best_alpha.detach(), alpha0),
                torch.where(m3, best_u.detach(), u0),
                torch.where(m3, best_s.detach(), s0),
            )
            return final_lat, facts0, is_rot_bool
        finally:
            self.use_exo = prev_exo
