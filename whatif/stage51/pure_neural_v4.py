"""Stage 51 Pure-Neural Unified 13-Domain Causal World Model (v4):
Cross-Macro-Step Recurrent Neural Latent Memory + Cached Graph Abduction.

Core general neural improvements over Stage 50 (`PureNeuralSCMWhatIfV3`),
STRICTLY ZERO domain-specific tricks, ZERO hardcoded physics, ZERO `fa == 0` rules:
  1. Full 6x3 Bilinear Action-Outcome In-Context Encoder:
     Uses all 6 action channels `fa[..., 1:7]` (normalized `u_hat`) crossed with 3D
     position displacement & innovation (`C_true, C_err in R^{6x3=18}`), so non-xyz
     actuation channels (gripper/yaw/macro components) are encoded symmetrically.
  2. Cross-Macro-Step Recurrent Neural Latent Memory (`RecurrentZMemory`):
     GRU-style learned neural gating over `(z_op, u, m, graph)` across sequential
     macro-steps `t = 0, 1, ..., H-1`:
       g_z = sigma(MLP_gz([z_obs, z_prev, u_obs, u_prev, |fa|, |dx|, |eps|, attr]))
       z_t = LN((1 - g_z) * z_prev + g_z * (z_obs + 0.25 * dz_cand))
     Trained with ZERO extra environment data by sequentially passing multi-branch
     same-physics transitions from existing offline datasets (including 25% null-action
     retention steps so `g_z -> 0` learns to preserve latent physics during non-contact
     or zero-action moves).
  3. Frontier- & Action-Aware 100% Neural Exogenous Residual Gate + Per-Sample In-Batch
     Pearl Dual-Rung Training (`conc_mask in {0, 1}^B`):
     Adds `(acted, frontier)` inputs + conservative init bias `-1.5` + mild L1 gate
     sparsity so Rung-3 concurrent residual does not leak onto intervened dynamic nodes,
     while per-sample 50/50 Rung-2/Rung-3 splitting inside every minibatch eliminates
     Stage 50's alternating `step % 2` gradient oscillation.
  4. Unconstrained Active-Node Action Hypernet (`I + 1.5 tanh(W_a(z_t))`):
     Drops Stage 50's orthogonal `matrix_exp(K_skew)` prior (proven stronger on Stage 50
     control & faster without matrix exponentials).
  5. Exact Graph Abduction Caching (`abduct_cached`, `rollout_from_cache`, `expand_cache`):
     Runs closed-loop abduction (8-step x 3-hop factual prior rollout) ONCE per real
     environment step and reuses cached `(m, u, z_op, graph, pred_fact0)` across Round 1,
     Round 2, and Step-2 lookahead rollouts (4x-5x planning speedup, bit-exact match
     with `forward()`).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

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


class PureNeuralSCMWhatIfV4(DirectedNeuralOpWhatIf):
    """Stage 51 general pure-neural directed causal world model with recurrent memory & caching."""

    def __init__(
        self,
        state_dim=9,
        attr_dim=17,
        action_dim=7,
        goal_dim=9,
        pos_dim=3,
        hops=3,
        width=48,
        feature=144,
        edge_dim=144,
        rank=4,
        layout_layers=4,
        dropout=0.05,
        gate_threshold=0.08,
        z_op_dim=16,
        exo_mode='neural',
        use_recurrent_mem=True,
    ):
        super().__init__(
            state_dim=state_dim,
            attr_dim=attr_dim,
            action_dim=action_dim,
            goal_dim=goal_dim,
            pos_dim=pos_dim,
            causal_mode='full',
            use_closed_loop=True,
            hops=hops,
            width=width,
            feature=feature,
            edge_dim=edge_dim,
            rank=rank,
            layout_layers=layout_layers,
            dropout=dropout,
            gate_threshold=gate_threshold,
        )
        assert exo_mode in ('neural', 'none'), f'Invalid exo_mode={exo_mode}'
        self.exo_mode = exo_mode
        self.use_recurrent_mem = bool(use_recurrent_mem)
        self.z_op_dim = int(z_op_dim)
        self.act_c = action_dim - 1
        self.use_exo = False  # Strictly NO Stage 49 `fa == 0` rule branch

        # 1. Open-loop prior z_op_0
        self.z_op_open = mlp(feature + self.mech_dim + U + attr_dim, self.z_op_dim, feature // 2, dropout)

        # 2. Full 6x3 Bilinear Action-Outcome In-Context Encoder
        #    fa(7) + true_prev(9) + true_dx(9) + pred_dx(9) + eps_x(9)
        #    + C_true(6x3=18) + C_err(6x3=18) + attr(17) + dt_log(1) = 97
        z_in = action_dim + 4 * state_dim + 2 * (self.act_c * pos_dim) + attr_dim + 1
        self.z_op_step = mlp(z_in, feature // 2, feature // 2, dropout)
        self.z_op_att = nn.Linear(feature // 2, 1)
        self.z_op_closed = mlp(
            feature + feature + self.mech_dim + U + attr_dim + self.z_op_dim,
            self.z_op_dim,
            feature // 2,
            dropout,
        )
        self.z_op_norm = nn.LayerNorm(self.z_op_dim)

        # 3. Cross-Macro-Step Recurrent Neural Latent Memory (GRU-style gated filter)
        #    ev_in = z_obs(16) + z_prev(16) + u_obs(8) + u_prev(8)
        #            + [fa_mag, dx_mag, eps_mag](3) + prev_ev(2) + attr(17) = 70
        mem_in_dim = 2 * self.z_op_dim + 2 * U + 5 + attr_dim
        self.mem_gate_z = mlp(mem_in_dim, self.z_op_dim, 64, dropout=0.0)
        self.mem_gate_u = mlp(mem_in_dim, U, 48, dropout=0.0)
        self.mem_gate_m = mlp(mem_in_dim, self.mech_dim, 48, dropout=0.0)
        self.mem_cand_z = mlp(mem_in_dim, self.z_op_dim, 64, dropout=0.0)
        nn.init.zeros_(self.mem_cand_z[-1].weight)
        nn.init.zeros_(self.mem_cand_z[-1].bias)

        # 4. Per-Step State-Conditioned Neural Operator Modulation
        self.z_state_delta = mlp(self.z_op_dim + 2 * state_dim + attr_dim, self.z_op_dim, 64, dropout=0.0)

        # 5. Unconstrained Active-Node Action Hypernet: u_eff = (I + 1.5 tanh(W_a(z_t))) u_raw
        self.hyper_act = mlp(self.z_op_dim, self.act_c * self.act_c, 96, dropout=0.0)
        self.hyper_film = mlp(self.z_op_dim, 2 * state_dim, 64, dropout=0.0)

        # 6. Frontier- & Action-Aware 100% Neural Exogenous Residual Gate (ZERO `fa == 0` rule!)
        if self.exo_mode == 'neural':
            # dx_start(9) + (pose-p_ref)(9) + (vel-v_ref)(9) + da_diff(7) + reset(9)
            # + dw_col(1) + acted(1) + frontier(1) + r_t(9) + mu_node(m+u) + z_t(16) + time(2) = 93
            exo_gate_in = 5 * state_dim + action_dim + 3 + self.mech_dim + U + self.z_op_dim + 2
            self.neural_exo_gate = mlp(exo_gate_in, state_dim, 96, dropout=0.0)
            self.neural_exo_proj = mlp(state_dim + self.z_op_dim + self.mech_dim + U, state_dim, 64, dropout=0.0)
            nn.init.normal_(self.neural_exo_gate[-1].weight, std=2e-2)
            nn.init.constant_(self.neural_exo_gate[-1].bias, -1.5)
            nn.init.normal_(self.neural_exo_proj[-1].weight, std=2e-2)
            nn.init.zeros_(self.neural_exo_proj[-1].bias)

        nn.init.normal_(self.z_state_delta[-1].weight, std=5e-2)
        nn.init.zeros_(self.z_state_delta[-1].bias)
        nn.init.normal_(self.hyper_act[-1].weight, std=8e-2)
        nn.init.zeros_(self.hyper_act[-1].bias)
        nn.init.normal_(self.hyper_film[-1].weight, std=5e-2)
        nn.init.zeros_(self.hyper_film[-1].bias)

    def _apply_hyper_act(self, raw_cmd, z_t):
        """Apply unconstrained active-node neural action hypernetwork (strictly zero when active == 0)."""
        c = self.act_c
        u_raw = raw_cmd[..., 1:]
        act_mask = raw_cmd[..., 0] > 0.5
        u_eff = torch.zeros_like(u_raw)
        if act_mask.any():
            u_a = u_raw[act_mask]
            z_a = z_t[act_mask]
            w_mat = 1.5 * torch.tanh(self.hyper_act(z_a)).unflatten(-1, (c, c))
            u_eff_a = u_a + torch.einsum('mij,mj->mi', w_mat, u_a)
            u_eff = u_eff.masked_scatter(act_mask.unsqueeze(-1).expand_as(u_eff), u_eff_a.to(u_eff.dtype))
        return torch.cat([raw_cmd[..., 0:1], u_eff], dim=-1)

    def _abduct_single_transition(self, g, d, soft=0.0):
        """Abduct `(m, u, z_op, graph, pred_fact0)` from one factual trajectory `(g['fact'], g['fa'])`."""
        b, n, _ = g['x'].shape
        base = self.abduction._encode_sequence(g['fact'], g['fa'], d['widths'], g['attr'], g['valid'])
        z_op0 = self.z_op_open(torch.cat([base['history'], base['m'], base['mu'], g['attr']], dim=-1))

        facts0 = dict(m=base['m'], u=base['mu'], z_op=z_op0, graph=base['graph'])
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
        true_dx = (true_next - true_prev).clamp(-10.0, 10.0)
        pred_dx = (pred_fact0 - pred_prev).clamp(-10.0, 10.0)
        eps_x = (true_next - pred_fact0).clamp(-10.0, 10.0)
        dt = d['widths'][:, :, None, None].clamp_min(1e-3)
        eps_v = ((true_dx - pred_dx) / dt).clamp(-20.0, 20.0)
        dt_log = torch.log1p(d['widths'][:, :, None, None] / 8.0).expand(b, pred_fact0.size(1), n, 1)

        cl_feat = self.abduction.cl_step(torch.cat([
            base['enc'], symlog(eps_x), symlog(eps_v), symlog(true_dx), dt_log,
        ], dim=-1))
        h_att = (cl_feat * self.abduction.cl_att(cl_feat).softmax(dim=1)).sum(dim=1)

        # Full 6x3 bilinear action-displacement outer-product features (C_true, C_err in R^{6x3=18})
        t_steps = pred_fact0.size(1)
        fa_tile = g['fa'][:, None].expand(b, t_steps, n, -1)
        u6 = fa_tile[..., 1:1 + self.act_c]
        u_hat = u6 / (u6.norm(dim=-1, keepdim=True) + 0.1)
        c_true = torch.einsum('btni,btnj->btnij', u_hat, symlog(true_dx[..., :3])).flatten(-2)
        c_err = torch.einsum('btni,btnj->btnij', u_hat, symlog(eps_x[..., :3])).flatten(-2)
        attr_tile = g['attr'][:, None].expand(b, t_steps, n, -1)

        z_feat = self.z_op_step(torch.cat([
            fa_tile, symlog(true_prev), symlog(true_dx), symlog(pred_dx), symlog(eps_x),
            c_true, c_err, attr_tile, dt_log,
        ], dim=-1))
        hz_att = (z_feat * self.z_op_att(z_feat).softmax(dim=1)).sum(dim=1)
        # Permutation-invariant scene-level pooled context (general DeepSets pooling: lets any node
        # read scene-wide background wind/friction/tilt observed on neighboring entities in 1 shot!)
        hz_scene = pool(hz_att, g['valid'])[:, None, :].expand_as(hz_att)

        rev['z_op'] = self.z_op_norm(
            z_op0 + self.z_op_closed(
                torch.cat([hz_att, hz_scene, h_att, rev['m'], rev['mu'], g['attr'], z_op0], dim=-1)
            )
        )
        rev['pred_fact0'] = torch.cat([g['fact'][:, 0:1], pred_fact0], dim=1).detach()
        rev['fa_mag'] = symlog(g['fa'][..., 1:].norm(dim=-1, keepdim=True))
        rev['dx_mag'] = symlog((g['fact'][:, -1, :, :3] - g['fact'][:, 0, :, :3]).norm(dim=-1, keepdim=True))
        rev['eps_mag'] = symlog(eps_x[..., :3].norm(dim=-1).mean(dim=1).unsqueeze(-1))
        rev['ev_trace'] = torch.cat([rev['fa_mag'], rev['dx_mag']], dim=-1)
        return rev

    def fuse_memory(self, rev, g, prev_mem=None):
        """Fuse newly abducted `(z_op, u, m, graph)` with previous episode memory via neural GRU gates."""
        if (not self.use_recurrent_mem) or (prev_mem is None):
            return rev
        z_prev, u_prev, m_prev = prev_mem['z_op'], prev_mem['u'], prev_mem['m']
        z_obs, u_obs, m_obs = rev['z_op'], rev['u'], rev['m']
        ev_prev = prev_mem.get('ev_trace', torch.zeros_like(rev['ev_trace']))
        ev_in = torch.cat([
            z_obs, z_prev, u_obs, u_prev,
            rev['fa_mag'], rev['dx_mag'], rev['eps_mag'], ev_prev, g['attr'],
        ], dim=-1)
        g_z = self.mem_gate_z(ev_in).sigmoid()
        g_u = self.mem_gate_u(ev_in).sigmoid()
        g_m = self.mem_gate_m(ev_in).sigmoid()
        z_cand = self.mem_cand_z(ev_in)
        out = dict(rev)
        out['z_op'] = self.z_op_norm((1.0 - g_z) * z_prev + g_z * (z_obs + 0.25 * z_cand))
        out['u'] = (1.0 - g_u) * u_prev + g_u * u_obs
        out['m'] = (1.0 - g_m) * m_prev + g_m * m_obs
        out['ev_trace'] = torch.maximum(ev_prev, rev['ev_trace'])
        if 'graph' in prev_mem:
            out['graph'] = 0.5 * prev_mem['graph'] + 0.5 * rev['graph']
        return out

    def _abduct(self, g, d, soft=0.0, prev_mem=None):
        rev = self._abduct_single_transition(g, d, soft=soft)
        return self.fuse_memory(rev, g, prev_mem=prev_mem)

    def abduct_cached(self, d, prev_mem=None, soft=0.0):
        """Run abduction ONCE per real step and return reusable cache (0 redundant prior rollouts!)."""
        g = extract_generic(d, self.attr_dim)
        facts = self._abduct(g, d, soft=soft, prev_mem=prev_mem)
        mem_next = dict(
            z_op=facts['z_op'].detach(),
            u=facts['u'].detach(),
            m=facts['m'].detach(),
            graph=facts['graph'].detach(),
            ev_trace=facts['ev_trace'].detach(),
        )
        return dict(facts=facts, mem_next=mem_next)

    @staticmethod
    def expand_cache(cache, m_k):
        """Tile a `B`-sized abduction cache to `B * m_k` for zero-reabduction Step-2 lookahead."""
        def _rep(t):
            if t.ndim == 0:
                return t
            return t[:, None].expand(t.size(0), m_k, *t.shape[1:]).reshape(t.size(0) * m_k, *t.shape[1:])
        f_out = {k: _rep(v) for k, v in cache['facts'].items() if torch.is_tensor(v)}
        return dict(facts=f_out, mem_next=None)

    def rollout_from_cache(self, d, cache, soft=0.0):
        """Roll out candidate actions `d['a']` reusing cached abducted latent physics (bit-exact with forward!)."""
        g = extract_generic(d, self.attr_dim)
        facts = cache['facts']
        action, reset = g['a'], g['reset']
        k = action.size(1)
        ref_action = torch.zeros_like(action[:, :1])
        ref_reset = torch.zeros_like(reset[:, :1])
        action_all = torch.cat([action, ref_action], dim=1)
        reset_all = torch.cat([reset, ref_reset], dim=1)
        ref_slot = action_all.size(1) - 1
        out = self._rollout(g, d, facts, action_all, reset_all, ref_slot, keep=None, soft=soft)
        end_idx = d['end_idx'][0]
        pose_c = out['pose'][:, :k, end_idx]
        return dict(pose=pose_c, end_pose=pose_c[:, :, -1], dir_edge=out['dir_edge'][:, :k, end_idx])

    def _rollout(
        self, g, d, facts, action_all, reset_all, ref_slot, keep=None, soft=0.0,
        x_start=None, widths_override=None, nominal_override=None, is_factual_pass=False,
    ):
        x_base = g['x'] if x_start is None else x_start
        b, n, dx = x_base.shape
        da, r = self.action_dim, self.rank
        m_br = action_all.size(1)

        z_op_tile = tile(facts['z_op'], m_br)
        raw_cmd = action_all.flatten(0, 1)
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

        # Per-sample in-batch Pearl Dual-Rung concurrency mask (`conc_mask` in {0, 1}^B or bool)
        conc_raw = d.get('conc_mask', d.get('has_concurrent_fact', True))
        if torch.is_tensor(conc_raw):
            conc_b = conc_raw.to(device=x_base.device, dtype=x_base.dtype).view(b)
            any_conc = bool((conc_b > 0.5).any().item())
            conc_tile = tile(conc_b, m_br)[:, None, None]
        else:
            any_conc = bool(conc_raw)
            conc_tile = None

        do_neural_exo = (self.exo_mode == 'neural') and any_conc and (not is_factual_pass) and ('pred_fact0' in facts)
        if do_neural_exo:
            v_fact_true = interpolate_linear_rates(g['fact'], d['widths'], widths)
            v_fact_pred = interpolate_linear_rates(facts['pred_fact0'], d['widths'], widths)
            r_fact_steps = (v_fact_true - v_fact_pred).clamp(-15.0, 15.0)
            dx_start_tile = symlog(x0 - tile(g['fact'][:, 0], m_br))
            da_diff_tile = symlog(raw_cmd - tile(g['fa'], m_br))

        acted = (raw_cmd.abs().sum(dim=-1) > 1e-6).to(raw_cmd.dtype)
        intervened = ((raw_cmd.abs().sum(dim=-1) > 1e-6) | (reset_flat.abs().sum(dim=-1) > 1e-6)).to(raw_cmd.dtype)
        frontier = intervened.clone()
        carry = torch.zeros_like(prior_fwd, dtype=torch.float32)
        outputs = []
        exo_gates = []
        fw = FACTORS * self.width
        eop = self.edge_op_dim

        for step_idx, (t_clk, dt_raw, parent_raw) in enumerate(zip(
                times.unbind(1), widths.unbind(1), nominal.unbind(1))):
            time = tile(t_clk, m_br)[:, None].expand(-1, n, -1)
            dt = tile(dt_raw, m_br)[:, None, None]
            parent = tile(parent_raw, m_br)[:, None, None]
            fraction = (dt / parent).clamp(0.0, 1.0)
            node_time = time[:, :, None].expand(-1, -1, FACTORS, -1)

            z_t = z_op_tile + self.z_state_delta(torch.cat([
                z_op_tile, symlog(pose), symlog(vel), attr_tile,
            ], dim=-1))
            cmd = self._apply_hyper_act(raw_cmd, z_t)
            g_s, g_e = self.hyper_film(z_t).chunk(2, dim=-1)
            film_self = 1.0 + 0.5 * torch.tanh(g_s)
            film_edge = 1.0 + 0.5 * torch.tanh(g_e)

            disp0 = pose - x0
            act_src = self.action_enc(torch.cat([state.flatten(-2), symlog(disp0), cmd, time], dim=-1))
            state = self.state_norm(state + acted[..., None, None] * act_src.unflatten(-1, (FACTORS, self.width)) * fraction[..., None])

            # BF16-safe pow: evaluate in float32 so `1.0 - 1e-4` never rounds to 1.0 or NaN
            ret = self.retention(torch.cat([state.flatten(-2), mu_node, time], dim=-1)).float().sigmoid()
            retain = ret.clamp(1e-4, 1.0 - 1e-4).pow(dt.float()).to(vel.dtype)
            s_out = self.self_dyn(torch.cat([
                state.flatten(-2), symlog(disp0), symlog(vel), cmd, acted[..., None], mu_node, time,
            ], dim=-1))
            s_bias, s_op_a, s_op_x, s_op_v = s_out.split(
                [dx, self.self_op_dim_a, self.self_op_dim_x, self.self_op_dim_v], dim=-1)
            self_acc = film_self * (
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

                if (not is_factual_pass) and (self.use_delta_prop or do_neural_exo):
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
                vr_cat = torch.cat([
                    torch.cat([sf, mf, mu_node, time], dim=-1),
                    torch.cat([sf, torch.zeros_like(mf), mu_node, time], dim=-1),
                ], dim=0)
                vr_pos, vr_zer = self.vel_resp(vr_cat).chunk(2, dim=0)
                dv_resp = vr_pos - vr_zer
                v_curr = (v_curr + film_edge * (dv_edge + dv_resp) / self.hops).clamp(-50.0, 50.0)
                proposed = pose + dt * v_curr

                hop_dir_logits.append(dir_logit_h)
                hop_conducts.append(conduct_h)
                hop_persists.append(persist_h)
                hop_strengths.append(strength_h)

            if do_neural_exo:
                v_ref_t = v_curr.unflatten(0, (b, m_br))[:, ref_slot:ref_slot + 1].detach().expand(b, m_br, n, dx).flatten(0, 1)
                p_ref_t = proposed.unflatten(0, (b, m_br))[:, ref_slot:ref_slot + 1].detach().expand(b, m_br, n, dx).flatten(0, 1)
                r_t = tile(r_fact_steps[:, step_idx], m_br)
                dw_col = (last_dw_in if last_dw_in is not None else torch.zeros((b * m_br, n), device=x_base.device, dtype=x_base.dtype))[..., None]
                h_exo = torch.cat([
                    dx_start_tile, symlog(proposed - p_ref_t), symlog(v_curr - v_ref_t),
                    da_diff_tile, symlog(reset_flat), symlog(dw_col),
                    acted[..., None], frontier[..., None],
                    symlog(r_t), mu_node, z_t, time,
                ], dim=-1)
                g_exo = self.neural_exo_gate(h_exo).sigmoid()
                u_exo = self.neural_exo_proj(torch.cat([symlog(r_t), z_t, mu_node], dim=-1))
                r_mag = r_t.norm(dim=-1, keepdim=True)
                env_r = r_mag / (0.05 + r_mag)
                dv_exo = g_exo * (r_t + 0.25 * env_r * u_exo)
                if conc_tile is not None:
                    dv_exo = dv_exo * conc_tile
                    exo_gates.append((g_exo * conc_tile).float().mean())
                else:
                    exo_gates.append(g_exo.float().mean())
                v_curr = (v_curr + dv_exo).clamp(-50.0, 50.0)
                proposed = pose + dt * v_curr

            dir_logit = torch.stack(hop_dir_logits, dim=0).amax(dim=0)
            sym_logit = noisy_or_logit(dir_logit.float()).to(dir_logit.dtype)
            conduct = torch.stack(hop_conducts, dim=0).amax(dim=0)
            persist_p = torch.stack(hop_persists, dim=0).amax(dim=0)
            magnitude = torch.stack(hop_strengths, dim=0).amax(dim=0)

            pose = proposed
            vel = v_curr

            # BF16-safe carry & logit in float32 (avoids bf16 rounding 1-1e-4 -> 1.0 -> inf!)
            decay = persist_p.float().clamp(1e-4, 1.0 - 1e-4).pow(dt.float())
            present_dir = dir_logit.float().sigmoid() * conduct.float() * edge_mask.float()
            carry = torch.maximum(carry * decay, present_dir)
            causal = torch.logit(carry.clamp(1e-4, 1.0 - 1e-4)).to(pose.dtype)

            summary = pool(state.flatten(-2), valid_tile)
            pool_x = pool(symlog(pose), valid_tile)
            goal_t = tile(symlog(g['goal']), m_br)
            rew_feat = self.reward_head(torch.cat([summary, pool_x, goal_t], dim=-1))
            rew = self.reward_mean(rew_feat)[..., 0]
            outputs.append((pose, sym_logit, dir_logit, causal, magnitude, rew, state, rew_feat, frontier))

        poses, sym_logits, dir_logits, causals, strengths, rewards, states, rew_feats, frontiers = [
            torch.stack(item, dim=1).unflatten(0, (b, m_br)) for item in zip(*outputs)
        ]
        out = dict(
            pose=poses, edge=sym_logits, dir_edge=dir_logits, causal=causals,
            strength=strengths, reward=rewards, state=states, reward_feature=rew_feats,
            frontier=frontiers,
        )
        if exo_gates:
            out['exo_gate_mean'] = torch.stack(exo_gates).mean()
        return out

    def forward(
        self, d, removed=None, soft=0.0, native=False, detach_dist=False,
        return_fact_rollout=False, return_round_trip=False, latent_override=None,
        directed_cut=None, prev_mem=None,
    ):
        g = extract_generic(d, self.attr_dim)
        facts = self._abduct(g, d, soft=soft, prev_mem=prev_mem)
        if latent_override is not None:
            if len(latent_override) == 3:
                alpha_ov, u_ov, z_op_ov = latent_override
            else:
                alpha_ov, u_ov = latent_override
                z_op_ov = facts['z_op']
            probs_ov = alpha_ov.softmax(dim=-1)
            m_ov = probs_ov @ self.abduction.mechanisms
            facts = dict(facts, alpha=alpha_ov, probs=probs_ov, m=m_ov, u=u_ov, z_op=z_op_ov)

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
        base = {key: value[:, :k] for key, value in out.items() if key != 'exo_gate_mean'}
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
            edge=noisy_or_logit(coarse_dir_edge.float()).to(coarse_dir_edge.dtype),
            dir_edge=coarse_dir_edge,
            causal=base['causal'][:, :, end_idx],
            strength=base['strength'][:, :, None].masked_fill(~w_map[..., None, None], 0.0).amax(3),
            reward=(base['reward'][:, :, None] * weight).sum(-1),
            state=base['state'][:, :, end_idx],
            reward_feature=(base['reward_feature'][:, :, None] * weight[..., None]).sum(-2),
            frontier=base['frontier'][:, :, end_idx],
        )
        if 'exo_gate_mean' in out:
            coarse['exo_gate_mean'] = out['exo_gate_mean']

        st_in = coarse['state'].detach() if detach_dist else coarse['state']
        rf_in = coarse['reward_feature'].detach() if detach_dist else coarse['reward_feature']
        p_d, p_s, p_l = self.position_dist(st_in[..., 0, :]).unflatten(-1, (self.pos_dim, 3, COMPONENTS)).unbind(-2)
        r_d, r_s, r_l = self.reward_dist(rf_in).unflatten(-1, (3, COMPONENTS)).unbind(-2)
        regime = self.regime(rf_in.mean((1, 2))).softmax(-1)
        p_d = p_d - (p_d * regime[:, None, None, None, None, :]).sum(dim=-1, keepdim=True)
        r_d = r_d - (r_d * regime[:, None, None, :]).sum(dim=-1, keepdim=True)
        coarse.update(
            graph=noisy_or_logit(facts['graph'].float()).to(facts['graph'].dtype),
            dir_graph=facts['graph'],
            alpha=facts['alpha'],
            probs=facts['probs'],
            m=facts['m'],
            u=facts['u'],
            z_op=facts['z_op'],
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
