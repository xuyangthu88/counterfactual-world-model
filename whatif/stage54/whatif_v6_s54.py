"""Stage 54 Configurable Zero-Dead-Param `PureNeuralSCMWhatIfV6S54` with Multi-Step Planning Training.

Cleanly parameterizes EVERY ablation requested in Stage 54 (ZERO dead parameters in EVERY variant!):
  1. `exo_mode in ('none', 'neural')`  : Exogenous Residual Injection ablation (Req 2).
  2. `use_recurrent_mem: bool`         : Cross-Step Recurrent Memory ablation (Req 3.1).
  3. `use_delta_msg: bool`             : State-Difference Bilinear Message ablation (Req 3.2).
  4. `use_switch_msg: bool`            : Topology-Switching Bilinear Message ablation (Req 3.3).
  5. `use_inv_act: bool`               : Inverse-Dynamics Auxiliary Loss ablation (Req 3.4).
  6. `n_hops in (1, 2)`                : Graph Propagation Hops ablation (Req 3.5).
  7. `n_substeps in (2, 4, 8)`         : Internal Integration Substeps ablation (Req 3.6).

Upgrades over Stage 53:
  - Operates on full 14D official entity kinematics `[pos(3), rot6(6), lin_vel(3), aux(2)]`
    (preserving authentic simulator linear velocities & gripper/contact state!).
  - Uses strictly CAUSAL real multi-step history `L=3` (`ent_hist: (B,3,6,14)`, `act_hist: (B,2,6,7)`),
    with ZERO duplicated frames!
  - Trains directly with **multi-step autoregressive rollout (`H=5` real official steps)** + paired
    counterfactual fork-difference supervision so closed-loop multi-step CEM imagination is stable!
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from whatif.effects.model import FACTORS
from whatif.mechanism.model import U, pairs, pool, tile
from whatif.neural_scm.model import mlp, symlog, valid_pair_mask
from whatif.stage54.official_envs_s54 import (
    ACT_DIM_NODE,
    MAX_ACT_DIM,
    MAX_OBS_DIM,
    OFFICIAL_DOMAINS_S54,
    STATE_DIM_S54,
)

MECH = 4
ATTR_DIM_S54 = 17  # role(3) + parts(12) + part_mask(2)
G_OBS_DIM = 64     # Complete native official-obs proprioceptive/global state embedding
N_DOMAINS_S54 = len(OFFICIAL_DOMAINS_S54)


def extract_attr_s54(d):
    role = d['role']
    valid = (role.sum(-1) > 0.5).to(role.dtype)
    parts = d['parts'].flatten(-2)
    pmask = d['part_mask']
    attr = torch.cat([role, symlog(parts), pmask], dim=-1) * valid[..., None]
    return attr, valid


class _ContextGNNS54(nn.Module):
    def __init__(self, state_dim, attr_dim, edge_dim, dropout=0.05):
        super().__init__()
        self.node_in = mlp(state_dim + attr_dim, edge_dim, edge_dim, dropout)
        self.edge_f = mlp(2 * edge_dim + 2 * state_dim, edge_dim, edge_dim, dropout)
        self.node_u = mlp(2 * edge_dim, edge_dim, edge_dim, dropout)

    def forward(self, pose, attr, valid, edge_mask):
        h = self.node_in(torch.cat([symlog(pose), attr], dim=-1)) * valid[..., None]
        p_s = symlog(pose)
        hp = pairs(h)
        pp = pairs(p_s)
        e = self.edge_f(torch.cat([hp, pp], dim=-1)) * edge_mask[..., None]
        deg = edge_mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
        agg = e.sum(dim=-2) / deg
        return self.node_u(torch.cat([h, agg], dim=-1)) * valid[..., None]


class _TransitionAbductorS54(nn.Module):
    """Pure-neural closed-loop transition abductor over real causal step `(x_prev, g_obs_prev, a_prev -> x_cur, g_obs_cur)`."""

    def __init__(self, state_dim, attr_dim, action_dim, feature, z_op_dim, g_dim=G_OBS_DIM, dropout=0.05):
        super().__init__()
        self.mech_dim = MECH
        self.u_dim = U
        self.z_op_dim = z_op_dim
        self.act_c = action_dim - 1
        self.g_dim = int(g_dim)

        in_step = 3 * state_dim + action_dim + attr_dim + 3 * self.g_dim
        self.enc_node = mlp(in_step, feature, feature, dropout)
        self.enc_pair = mlp(2 * feature + 2 * state_dim, feature, feature, dropout)
        self.graph_head = nn.Linear(feature, 1)
        self.mech_head = mlp(2 * feature + attr_dim, MECH, feature, dropout)
        self.u_head = mlp(2 * feature + attr_dim, 2 * U, feature, dropout)
        self.z_open = mlp(feature + MECH + U + attr_dim, z_op_dim, 128, dropout)

        # Closed-loop revision from prior-model structural surprise residual `eps_x = x_cur - x_prior`
        cl_in = feature + 3 * state_dim + action_dim + attr_dim + self.act_c * 3 * 2 + self.g_dim
        self.cl_enc = mlp(cl_in, feature, feature, dropout)
        self.cl_mech = mlp(feature + MECH + attr_dim, MECH, 96, dropout)
        self.cl_u = mlp(feature + U + attr_dim, 2 * U, 96, dropout)
        self.cl_z = mlp(2 * feature + MECH + U + attr_dim + z_op_dim, z_op_dim, 128, dropout)
        self.z_norm = nn.LayerNorm(z_op_dim)

        nn.init.normal_(self.cl_mech[-1].weight, std=2e-2)
        nn.init.zeros_(self.cl_mech[-1].bias)
        nn.init.normal_(self.cl_u[-1].weight, std=2e-2)
        nn.init.zeros_(self.cl_u[-1].bias)
        nn.init.normal_(self.cl_z[-1].weight, std=2e-2)
        nn.init.zeros_(self.cl_z[-1].bias)

    def open_loop(self, x_prev, x_cur, a_prev, attr, valid, g_prev, g_cur):
        dx = (x_cur - x_prev).clamp(-10.0, 10.0)
        n_nodes = x_cur.size(1)
        dg = (g_cur - g_prev)[:, None, :].expand(-1, n_nodes, -1)
        gp = g_prev[:, None, :].expand(-1, n_nodes, -1)
        gc = g_cur[:, None, :].expand(-1, n_nodes, -1)
        h = self.enc_node(torch.cat([symlog(x_prev), symlog(x_cur), symlog(dx), a_prev, attr, gp, gc, dg], dim=-1)) * valid[..., None]
        pm = valid_pair_mask(valid)
        ep = self.enc_pair(torch.cat([pairs(h), pairs(symlog(x_cur))], dim=-1)) * pm[..., None]
        graph = self.graph_head(ep).squeeze(-1) * pm
        h_scene = pool(h, valid)[:, None, :].expand_as(h)
        h_cat = torch.cat([h, h_scene, attr], dim=-1)
        m_logits = self.mech_head(h_cat) * valid[..., None]
        m = F.softmax(m_logits, dim=-1) * valid[..., None]
        mu, logvar = self.u_head(h_cat).chunk(2, dim=-1)
        mu = mu * valid[..., None]
        logvar = logvar.clamp(-6.0, 2.0) * valid[..., None]
        z_op0 = self.z_open(torch.cat([h, m, mu, attr], dim=-1)) * valid[..., None]
        return dict(h=h, graph=graph, m=m, m_logits=m_logits, u=mu, logvar=logvar, z_op0=z_op0)

    def close_loop(self, base, x_prev, x_cur, x_prior, a_prev, attr, valid, g_prev, g_cur):
        dx_true = (x_cur - x_prev).clamp(-10.0, 10.0)
        dx_pred = (x_prior - x_prev).clamp(-10.0, 10.0)
        eps_x = (x_cur - x_prior).clamp(-10.0, 10.0)
        u_raw = a_prev[..., 1:1 + self.act_c]
        u_hat = u_raw / (u_raw.norm(dim=-1, keepdim=True) + 0.1)
        c_true = torch.einsum('bni,bnj->bnij', u_hat, symlog(dx_true[..., :3])).flatten(-2)
        c_err = torch.einsum('bni,bnj->bnij', u_hat, symlog(eps_x[..., :3])).flatten(-2)
        dg = (g_cur - g_prev)[:, None, :].expand(-1, x_cur.size(1), -1)

        cl_h = self.cl_enc(torch.cat([
            base['h'], symlog(dx_true), symlog(dx_pred), symlog(eps_x), a_prev, attr, c_true, c_err, dg,
        ], dim=-1)) * valid[..., None]
        cl_scene = pool(cl_h, valid)[:, None, :].expand_as(cl_h)

        m_logits = (base['m_logits'] + 0.5 * self.cl_mech(torch.cat([cl_h, base['m'], attr], dim=-1))) * valid[..., None]
        m = F.softmax(m_logits, dim=-1) * valid[..., None]
        du, dlv = self.cl_u(torch.cat([cl_h, base['u'], attr], dim=-1)).chunk(2, dim=-1)
        u = (base['u'] + 0.5 * du) * valid[..., None]
        logvar = (base['logvar'] + 0.3 * dlv).clamp(-6.0, 2.0) * valid[..., None]
        z_op = self.z_norm(
            base['z_op0'] + self.cl_z(torch.cat([cl_h, cl_scene, m, u, attr, base['z_op0']], dim=-1))
        ) * valid[..., None]

        kl = 0.5 * (u.square() + logvar.exp() - 1.0 - logvar) * valid[..., None]
        fa_mag = symlog(a_prev[..., 1:].norm(dim=-1, keepdim=True))
        dx_mag = symlog(dx_true[..., :3].norm(dim=-1, keepdim=True))
        eps_mag = symlog(eps_x[..., :3].norm(dim=-1, keepdim=True))
        return dict(
            m=m, m_logits=m_logits, u=u, logvar=logvar, kl=kl, z_op=z_op,
            graph=base['graph'], r_exo=eps_x.detach(),
            fa_mag=fa_mag, dx_mag=dx_mag, eps_mag=eps_mag,
            ev_trace=torch.cat([fa_mag, dx_mag], dim=-1),
        )


class PureNeuralSCMWhatIfV6S54(nn.Module):
    """Configurable Zero-Dead-Param Pure-Neural Directed Causal World Model (Stage 54).

    Every ablation toggle cleanly skips instantiating disabled sub-modules so EVERY variant
    has `0 None-grad` and `0 Zero-grad` parameters!
    """

    def __init__(
        self,
        state_dim=STATE_DIM_S54,
        action_dim=ACT_DIM_NODE,
        attr_dim=ATTR_DIM_S54,
        width=48,
        feature=128,
        edge_dim=128,
        rank=4,
        z_op_dim=16,
        exo_mode='none',
        use_recurrent_mem=True,
        use_delta_msg=True,
        use_switch_msg=True,
        use_inv_act=True,
        n_hops=2,
        n_substeps=8,
        dropout=0.05,
    ):
        super().__init__()
        assert exo_mode in ('none', 'neural'), f'Invalid exo_mode={exo_mode}'
        assert int(n_hops) in (1, 2), f'Invalid n_hops={n_hops}'
        assert int(n_substeps) in (2, 4, 8), f'Invalid n_substeps={n_substeps}'

        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.attr_dim = int(attr_dim)
        self.width = int(width)
        self.feature = int(feature)
        self.edge_dim = int(edge_dim)
        self.rank = int(rank)
        self.z_op_dim = int(z_op_dim)
        self.exo_mode = str(exo_mode)
        self.use_recurrent_mem = bool(use_recurrent_mem)
        self.use_delta_msg = bool(use_delta_msg)
        self.use_switch_msg = bool(use_switch_msg)
        self.use_inv_act = bool(use_inv_act)
        self.n_hops = int(n_hops)
        self.n_substeps = int(n_substeps)
        self.act_c = action_dim - 1
        self.mech_dim = MECH
        self.g_dim = G_OBS_DIM
        self.obs_dim = MAX_OBS_DIM
        self.raw_act_dim = MAX_ACT_DIM
        self.n_domains = N_DOMAINS_S54

        # Identical train-only per-domain z-score standardization buffers as Fork-JEPA / LeWM!
        self.register_buffer('obs_mean', torch.zeros(N_DOMAINS_S54, MAX_OBS_DIM))
        self.register_buffer('obs_std', torch.ones(N_DOMAINS_S54, MAX_OBS_DIM))

        w, r = self.width, self.rank
        dx, da = self.state_dim, self.action_dim

        # 0. Complete Native Official-Observation Proprioceptive Stream (EXACT same native obs as Fork-JEPA!)
        # Captures ALL robot joint positions, joint velocities, finger velocities, angular velocities, etc.
        self.dom_emb = nn.Embedding(N_DOMAINS_S54, 32)
        self.obs_enc = mlp(MAX_OBS_DIM * 2 + 32, self.g_dim, 128, dropout)
        self.obs_upd = mlp(self.g_dim + edge_dim + MAX_ACT_DIM + 32, self.g_dim, 128, dropout)
        nn.init.normal_(self.obs_upd[-1].weight, std=2e-2)
        nn.init.zeros_(self.obs_upd[-1].bias)
        self.obs_dec = mlp(self.g_dim + dx + 32, MAX_OBS_DIM, 128, dropout)
        nn.init.normal_(self.obs_dec[-1].weight, std=2e-2)
        nn.init.zeros_(self.obs_dec[-1].bias)

        # 1. Context GNN & Transition Abductor
        self.context_gnn = _ContextGNNS54(dx, attr_dim, edge_dim, dropout)
        self.abductor = _TransitionAbductorS54(dx, attr_dim, da, feature, z_op_dim, g_dim=self.g_dim, dropout=dropout)

        # 2. Cross-Step Recurrent Memory (ONLY instantiated if enabled -> 0 dead params!)
        if self.use_recurrent_mem:
            mem_in = 2 * z_op_dim + 2 * U + 5 + attr_dim
            self.mem_gate_z = mlp(mem_in, z_op_dim, 96, dropout=0.0)
            self.mem_gate_u = mlp(mem_in, U, 64, dropout=0.0)
            self.mem_gate_m = mlp(mem_in, MECH, 64, dropout=0.0)
            self.mem_cand_z = mlp(mem_in, z_op_dim, 96, dropout=0.0)
            nn.init.constant_(self.mem_gate_z[-1].bias, 1.0)
            nn.init.constant_(self.mem_gate_u[-1].bias, 1.0)
            nn.init.constant_(self.mem_gate_m[-1].bias, 1.0)
            nn.init.normal_(self.mem_cand_z[-1].weight, std=1e-2)
            nn.init.zeros_(self.mem_cand_z[-1].bias)

        # 3. Hyper-Action Operator (z_op-modulated continuous action transform)
        self.hyper_act = mlp(z_op_dim, self.act_c * self.act_c, 96, dropout=0.0)
        nn.init.normal_(self.hyper_act[-1].weight, std=2e-2)
        nn.init.zeros_(self.hyper_act[-1].bias)

        # 4. Node & Factor State Initialization (conditioned on full native official-obs latent `g_obs`!)
        self.node_enc = mlp(2 * dx + attr_dim + MECH + U + edge_dim + self.g_dim, edge_dim, edge_dim, dropout)
        self.factor_init = nn.ModuleList([mlp(edge_dim + dx, w, edge_dim, dropout) for _ in range(FACTORS)])
        self.state_norm = nn.LayerNorm(w)

        # 5. Pairwise Directed Edge & Mechanism Operators
        pair_in = 2 * edge_dim + 2 * dx + 2 * (MECH + U) + 2 * z_op_dim + 2
        self.edge_enc = mlp(pair_in, edge_dim, edge_dim, dropout)
        self.edge_gate = mlp(edge_dim + 2, 1, 96, dropout=0.0)

        # Standard message + low-rank bilinear operator (2 dynamic factors: pose & velocity!)
        op_out = 2 * w + 2 * (2 * w * r)  # additive msg + (U, V) low-rank factors for 2 dynamic slots
        self.base_msg = mlp(edge_dim + 2 * w + 2, op_out, edge_dim, dropout)
        nn.init.normal_(self.base_msg[-1].weight, std=2e-2)
        nn.init.zeros_(self.base_msg[-1].bias)
        self.edge_op_scale = nn.Parameter(torch.full((2,), 0.25))

        # Optional State-Difference Bilinear Operator (`delta_msg`, Req 3.2 — live N(0, 0.02^2) init!)
        if self.use_delta_msg:
            self.delta_msg = mlp(edge_dim + 2 * w + 2 * dx + 2, op_out, edge_dim, dropout)
            nn.init.normal_(self.delta_msg[-1].weight, std=2e-2)
            nn.init.zeros_(self.delta_msg[-1].bias)
            self.delta_op_scale = nn.Parameter(torch.full((2,), 0.25))

        # Optional Topology-Switching Bilinear Operator (`switch_msg`, Req 3.3 — live N(0, 0.02^2) init!)
        if self.use_switch_msg:
            self.switch_msg = mlp(edge_dim + 2 * w + 2 * dx + 3, op_out, edge_dim, dropout)
            nn.init.normal_(self.switch_msg[-1].weight, std=2e-2)
            nn.init.zeros_(self.switch_msg[-1].bias)
            self.switch_op_scale = nn.Parameter(torch.full((2,), 0.25))

        # 6. Per-Node Factor Dynamics & Self Low-Rank Bilinear Operator
        self_in = FACTORS * w + dx + da + attr_dim + MECH + U + z_op_dim + 2
        self.self_op = mlp(self_in, FACTORS * (w + 2 * w * r), edge_dim, dropout)
        nn.init.normal_(self.self_op[-1].weight, std=2e-2)
        nn.init.zeros_(self.self_op[-1].bias)
        self.self_op_scale = nn.Parameter(torch.full((FACTORS,), 0.25))

        self.factor_upd = nn.ModuleList([
            mlp(2 * w + dx + da + z_op_dim + 2, w, edge_dim, dropout)
            for _ in range(FACTORS)
        ])
        self.retention = mlp(w + da + z_op_dim + 2, 1, 64, dropout=0.0)
        nn.init.normal_(self.retention[-1].weight, std=1e-2)
        nn.init.constant_(self.retention[-1].bias, 1.0)

        # 7. State-Space Velocity & Pose Decoders (conditioned on full native official-obs latent `g_obs`!)
        self.accel_head = mlp(FACTORS * w + dx + da + z_op_dim + self.g_dim + 2, dx, edge_dim, dropout)
        nn.init.normal_(self.accel_head[-1].weight, std=2e-2)
        nn.init.zeros_(self.accel_head[-1].bias)

        # 8. Optional Exogenous Residual Injection (`exo_mode='neural'`, Req 2 — ONLY instantiated if enabled!)
        if self.exo_mode == 'neural':
            exo_in = 3 * dx + da + MECH + U + z_op_dim + 2
            self.neural_exo_gate = mlp(exo_in, dx, 96, dropout=0.0)
            self.neural_exo_proj = mlp(dx + z_op_dim + MECH + U, dx, 64, dropout=0.0)
            nn.init.normal_(self.neural_exo_gate[-1].weight, std=2e-2)
            nn.init.constant_(self.neural_exo_gate[-1].bias, -1.0)
            nn.init.normal_(self.neural_exo_proj[-1].weight, std=2e-2)
            nn.init.zeros_(self.neural_exo_proj[-1].bias)

        # 9. Optional Self-Supervised Inverse-Dynamics Auxiliary Head (`use_inv_act`, Req 3.4!)
        if self.use_inv_act:
            self.inv_act_head = mlp(2 * dx + z_op_dim + attr_dim, da, 128, dropout)

    def set_obs_norm(self, obs_mean, obs_std):
        self.obs_mean.copy_(obs_mean.to(self.obs_mean.device, self.obs_mean.dtype))
        self.obs_std.copy_(obs_std.to(self.obs_std.device, self.obs_std.dtype).clamp_min(1e-3))

    def normalize_obs(self, obs_pad, obs_mask, dom_id):
        mu = self.obs_mean[dom_id]
        sd = self.obs_std[dom_id]
        while mu.ndim < obs_pad.ndim:
            mu = mu.unsqueeze(-2)
            sd = sd.unsqueeze(-2)
        m = obs_mask
        while m.ndim < obs_pad.ndim:
            m = m.unsqueeze(-2)
        return ((obs_pad - mu) / sd).clamp(-15.0, 15.0) * m

    def denormalize_obs(self, obs_norm, obs_mask, dom_id):
        mu = self.obs_mean[dom_id]
        sd = self.obs_std[dom_id]
        while mu.ndim < obs_norm.ndim:
            mu = mu.unsqueeze(-2)
            sd = sd.unsqueeze(-2)
        m = obs_mask
        while m.ndim < obs_norm.ndim:
            m = m.unsqueeze(-2)
        return (obs_norm * sd + mu) * m

    def encode_native_obs(self, obs_pad, obs_mask, dom_id):
        """Encode complete native `official_obs (..., 84)` (including ALL robot joints & velocities) -> `(..., 64)`."""
        o_n = self.normalize_obs(obs_pad, obs_mask, dom_id)
        de = self.dom_emb(dom_id)
        while de.ndim < obs_pad.ndim:
            de = de.unsqueeze(-2)
        de = de.expand(*obs_pad.shape[:-1], -1)
        m = obs_mask
        while m.ndim < obs_pad.ndim:
            m = m.unsqueeze(-2)
        m = m.expand_as(obs_pad)
        return self.obs_enc(torch.cat([o_n, m, de], dim=-1))

    def _apply_hyper_act(self, raw_cmd, z_t):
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

    @staticmethod
    def _apply_lowrank_2(op_vec, h_src, w, r, scale):
        """Apply additive + low-rank bilinear operator `a + scale * U(V^T h)` on 2 dynamic factors."""
        add_m = op_vec[..., :2 * w].unflatten(-1, (2, w))
        uv = op_vec[..., 2 * w:].unflatten(-1, (2, 2, w, r))
        u_m, v_m = uv[..., 0, :, :], uv[..., 1, :, :]  # (..., 2, w, r)
        # h_src: (..., 2, w)
        proj = torch.einsum('...fw,...fwr->...fr', h_src, v_m)
        bil = torch.einsum('...fwr,...fr->...fw', u_m, proj) / math.sqrt(float(r))
        sc = scale.view(*([1] * (bil.ndim - 2)), 2, 1)
        return add_m + sc * bil

    def fuse_memory(self, rev, attr, valid, prev_mem=None):
        if (not self.use_recurrent_mem) or (prev_mem is None):
            return rev
        z_prev, u_prev, m_prev = prev_mem['z_op'], prev_mem['u'], prev_mem['m']
        z_obs, u_obs, m_obs = rev['z_op'], rev['u'], rev['m']
        ev_prev = prev_mem.get('ev_trace', torch.zeros_like(rev['ev_trace']))
        ev_in = torch.cat([
            z_obs, z_prev, u_obs, u_prev,
            rev['fa_mag'], rev['dx_mag'], rev['eps_mag'], ev_prev, attr,
        ], dim=-1)
        g_z = self.mem_gate_z(ev_in).sigmoid()
        g_u = self.mem_gate_u(ev_in).sigmoid()
        g_m = self.mem_gate_m(ev_in).sigmoid()
        z_cand = self.mem_cand_z(ev_in)
        out = dict(rev)
        out['z_op'] = self.abductor.z_norm((1.0 - g_z) * z_prev + g_z * (z_obs + 0.25 * z_cand)) * valid[..., None]
        out['u'] = ((1.0 - g_u) * u_prev + g_u * u_obs) * valid[..., None]
        out['m'] = ((1.0 - g_m) * m_prev + g_m * m_obs) * valid[..., None]
        out['ev_trace'] = torch.maximum(ev_prev, rev['ev_trace'])
        if 'graph' in prev_mem:
            out['graph'] = 0.5 * prev_mem['graph'] + 0.5 * rev['graph']
        return out

    def abduct_cached(self, x_prev, x_cur, a_prev, attr, valid, obs_prev, obs_cur, obs_mask, dom_id, prev_mem=None, has_prev=None):
        """Abduct latent physics & structural surprise from ONE real causal transition `(x_prev, obs_prev, a_prev -> x_cur, obs_cur)`."""
        if has_prev is not None:
            hp = (has_prev > 0.5).view(-1, 1, 1)
            hp_obs = (has_prev > 0.5).view(-1, 1)
            x_prev_eff = torch.where(hp, x_prev, x_cur)
            a_prev_eff = torch.where(hp, a_prev, torch.zeros_like(a_prev))
            obs_prev_eff = torch.where(hp_obs, obs_prev, obs_cur)
        else:
            hp = None
            x_prev_eff, a_prev_eff, obs_prev_eff = x_prev, a_prev, obs_prev

        g_prev = self.encode_native_obs(obs_prev_eff, obs_mask, dom_id)  # (B, 64)
        g_cur = self.encode_native_obs(obs_cur, obs_mask, dom_id)        # (B, 64)

        base = self.abductor.open_loop(x_prev_eff, x_cur, a_prev_eff, attr, valid, g_prev, g_cur)
        facts0 = dict(
            m=base['m'], u=base['u'], z_op=base['z_op0'], graph=base['graph'],
            r_exo=torch.zeros_like(x_cur),
        )
        with torch.no_grad():
            prior_out = self._step_once(
                x_prev_eff, a_prev_eff[:, None], attr, valid, facts0,
                g_cur=g_prev, exo_weight=0.0, is_prior=True,
            )
            x_prior = prior_out['pose'][:, 0]
        rev = self.abductor.close_loop(base, x_prev_eff, x_cur, x_prior, a_prev_eff, attr, valid, g_prev, g_cur)
        if hp is not None:
            hp_f = hp.to(x_cur.dtype)
            rev['m'] = torch.where(hp, rev['m'], base['m'])
            rev['m_logits'] = torch.where(hp, rev['m_logits'], base['m_logits'])
            rev['u'] = torch.where(hp, rev['u'], base['u'])
            rev['logvar'] = torch.where(hp, rev['logvar'], base['logvar'])
            rev['z_op'] = torch.where(hp, rev['z_op'], base['z_op0'])
            rev['r_exo'] = rev['r_exo'] * hp_f
            rev['ev_trace'] = rev['ev_trace'] * hp_f
            rev['fa_mag'] = rev['fa_mag'] * hp_f
            rev['dx_mag'] = rev['dx_mag'] * hp_f
            rev['eps_mag'] = rev['eps_mag'] * hp_f
        rev = self.fuse_memory(rev, attr, valid, prev_mem=prev_mem)
        rev['x_disp'] = ((x_cur - x_prev_eff).clamp(-10.0, 10.0) * (hp.to(x_cur.dtype) if hp is not None else 1.0)).detach()
        rev['g_obs'] = g_cur
        mem_next = dict(
            z_op=rev['z_op'].detach(),
            u=rev['u'].detach(),
            m=rev['m'].detach(),
            graph=rev['graph'].detach(),
            ev_trace=rev['ev_trace'].detach(),
        )
        return dict(facts=rev, mem_next=mem_next, x_prior=x_prior)

    @staticmethod
    def expand_cache(cache, m_k):
        def _rep(t):
            if not torch.is_tensor(t) or t.ndim == 0:
                return t
            return t[:, None].expand(t.size(0), m_k, *t.shape[1:]).reshape(t.size(0) * m_k, *t.shape[1:])
        return dict(facts={k: _rep(v) for k, v in cache['facts'].items()}, mem_next=None)

    def _step_once(self, x_start, a_k, attr, valid, facts, g_cur, obs_norm_cur=None, a_raw_k=None, obs_mask=None, dom_id=None, exo_weight=1.0, is_prior=False):
        """Integrate ONE real official step across `K` parallel candidate actions `a_k: (B, K, N, 7)`."""
        b, k_cnt, n, _ = a_k.shape
        dx, da, w, r = self.state_dim, self.action_dim, self.width, self.rank
        bk = b * k_cnt

        x0 = tile(x_start, k_cnt)             # (BK, N, 14)
        valid_bk = tile(valid, k_cnt)         # (BK, N)
        attr_bk = tile(attr, k_cnt)           # (BK, N, 17)
        pm = tile(valid_pair_mask(valid), k_cnt)  # (BK, N, N)
        z_op = tile(facts['z_op'], k_cnt)
        m_tile = tile(facts['m'], k_cnt)
        u_tile = tile(facts['u'], k_cnt)
        mu_node = torch.cat([m_tile, u_tile], dim=-1)
        prior_fwd = torch.tanh(tile(facts['graph'], k_cnt) / 3.0)
        prior_rev = prior_fwd.transpose(-1, -2)
        g_bk = tile(g_cur, k_cnt)             # (BK, g_dim)
        g_node = g_bk[:, None, :].expand(bk, n, self.g_dim)

        raw_cmd = a_k.reshape(bk, n, da)
        eff_cmd = self._apply_hyper_act(raw_cmd, z_op)

        ctx = self.context_gnn(x0, attr_bk, valid_bk, pm)
        x_disp = tile(facts.get('x_disp', torch.zeros_like(x_start)), k_cnt)
        node_h = self.node_enc(torch.cat([symlog(x0), symlog(x_disp), attr_bk, mu_node, ctx, g_node], dim=-1)) * valid_bk[..., None]
        state = torch.stack([f(torch.cat([node_h, symlog(x0)], dim=-1)) for f in self.factor_init], dim=-2)
        state = self.state_norm(state) * valid_bk[..., None, None]

        # Precompute optional exogenous residual state-rate bias (`exo_mode='neural'`)
        exo_dv = None
        if (self.exo_mode == 'neural') and (not is_prior):
            r_exo = tile(facts['r_exo'], k_cnt)
            t_tag = x0.new_zeros((bk, n, 2))
            g_in = torch.cat([symlog(x0), symlog(r_exo), symlog(x_disp), eff_cmd, mu_node, z_op, t_tag], dim=-1)
            exo_g = self.neural_exo_gate(g_in).sigmoid()
            exo_p = self.neural_exo_proj(torch.cat([symlog(r_exo), z_op, mu_node], dim=-1))
            if torch.is_tensor(exo_weight):
                ew = tile(exo_weight.view(b, 1, 1), k_cnt)
            else:
                ew = float(exo_weight)
            exo_dv = (ew * exo_g * exo_p) * valid_bk[..., None]

        pose = x0.clone()
        dt_sub = 1.0 / float(self.n_substeps)
        prev_edge_p = None
        edge_logits_list = []

        for si in range(self.n_substeps):
            elap = float(si + 1) / float(self.n_substeps)
            t_feat = pose.new_tensor([math.log1p(dt_sub), elap]).view(1, 1, 2).expand(bk, n, 2)
            t_pair = t_feat[:, :, None, :].expand(bk, n, n, 2)

            # Pairwise directed causal graph & message passing (`n_hops` = 1 or 2!)
            e_feat = self.edge_enc(torch.cat([
                pairs(node_h), pairs(symlog(pose)), pairs(mu_node), pairs(z_op), t_pair,
            ], dim=-1)) * pm[..., None]
            e_logit = self.edge_gate(torch.cat([
                e_feat, prior_fwd[..., None], prior_rev[..., None],
            ], dim=-1)).squeeze(-1) * pm
            e_prob = e_logit.sigmoid() * pm
            edge_logits_list.append(e_logit)

            sw_delta = torch.zeros_like(e_prob) if prev_edge_p is None else (e_prob - prev_edge_p)
            prev_edge_p = e_prob

            # Multi-hop propagation (`n_hops` ablation: 1 vs 2!)
            msg_dyn = torch.zeros_like(state[:, :, :2, :])
            h_cur_dyn = state[:, :, :2, :]
            for _hop in range(self.n_hops):
                h_src_flat = h_cur_dyn.reshape(bk, n, 2 * w)
                h_src_j = h_src_flat[:, None, :, :].expand(bk, n, n, 2 * w)
                h_src_dyn_j = h_cur_dyn[:, None, :, :, :].expand(bk, n, n, 2, w)

                op_b = self.base_msg(torch.cat([e_feat, h_src_j, t_pair], dim=-1))
                m_ij = self._apply_lowrank_2(op_b, h_src_dyn_j, w, r, self.edge_op_scale)

                if self.use_delta_msg:
                    dp_ij = symlog(pose[:, None, :, :] - pose[:, :, None, :])
                    p_j = symlog(pose[:, None, :, :]).expand(bk, n, n, dx)
                    op_d = self.delta_msg(torch.cat([e_feat, h_src_j, dp_ij, p_j, t_pair], dim=-1))
                    m_ij = m_ij + self._apply_lowrank_2(op_d, h_src_dyn_j, w, r, self.delta_op_scale)

                if self.use_switch_msg:
                    dp_ij = symlog(pose[:, None, :, :] - pose[:, :, None, :])
                    p_j = symlog(pose[:, None, :, :]).expand(bk, n, n, dx)
                    op_s = self.switch_msg(torch.cat([e_feat, h_src_j, dp_ij, p_j, sw_delta[..., None], t_pair], dim=-1))
                    m_ij = m_ij + sw_delta.abs()[..., None, None] * self._apply_lowrank_2(op_s, h_src_dyn_j, w, r, self.switch_op_scale)

                agg_hop = (e_prob[..., None, None] * m_ij).sum(dim=2)  # (BK, N, 2, w)
                msg_dyn = msg_dyn + agg_hop / float(self.n_hops)
                h_cur_dyn = h_cur_dyn + 0.5 * agg_hop

            # Self low-rank bilinear operator across all FACTORS
            s_flat = state.reshape(bk, n, FACTORS * w)
            sop_raw = self.self_op(torch.cat([
                s_flat, symlog(pose), eff_cmd, attr_bk, mu_node, z_op, t_feat,
            ], dim=-1)).unflatten(-1, (FACTORS, w + 2 * w * r))
            s_add = sop_raw[..., :w]
            s_uv = sop_raw[..., w:].unflatten(-1, (2, w, r))
            s_proj = torch.einsum('bnfw,bnfwr->bnfr', state, s_uv[..., 1, :, :])
            s_bil = torch.einsum('bnfwr,bnfr->bnfw', s_uv[..., 0, :, :], s_proj) / math.sqrt(float(r))
            self_delta = s_add + self.self_op_scale.view(1, 1, FACTORS, 1) * s_bil

            msg_full = torch.cat([msg_dyn, state.new_zeros((bk, n, FACTORS - 2, w))], dim=-2)
            tot_msg = msg_full + self_delta

            ret_g = self.retention(torch.cat([state, eff_cmd[:, :, None].expand(-1, -1, FACTORS, -1), z_op[:, :, None].expand(-1, -1, FACTORS, -1), t_feat[:, :, None].expand(-1, -1, FACTORS, -1)], dim=-1)).sigmoid()
            upd_list = []
            for fi in range(FACTORS):
                uf = self.factor_upd[fi](torch.cat([
                    state[:, :, fi], tot_msg[:, :, fi], symlog(pose), eff_cmd, z_op, t_feat,
                ], dim=-1))
                upd_list.append(ret_g[:, :, fi] * state[:, :, fi] + (1.0 - ret_g[:, :, fi]) * uf)
            state = self.state_norm(torch.stack(upd_list, dim=-2)) * valid_bk[..., None, None]

            # Scale-invariant 1st-order neural ODE integration across `n_substeps` (fair across 4 vs 8!)
            rate = self.accel_head(torch.cat([
                state.reshape(bk, n, FACTORS * w), symlog(pose), eff_cmd, z_op, g_node, t_feat,
            ], dim=-1)) * valid_bk[..., None]
            if exo_dv is not None:
                rate = rate + exo_dv
            pose = (pose + dt_sub * rate) * valid_bk[..., None]

        # Re-normalize rot6 columns gently (differentiable projection onto smooth 6D manifold, zero NaN)
        c1 = pose[..., 3:6]
        c1_n = c1 / c1.norm(dim=-1, keepdim=True).clamp_min(1e-5)
        c2 = pose[..., 6:9]
        c2_o = c2 - (c1_n * c2).sum(dim=-1, keepdim=True) * c1_n
        c2_n = c2_o / c2_o.norm(dim=-1, keepdim=True).clamp_min(1e-5)
        pose_clean = torch.cat([pose[..., :3], c1_n, c2_n, pose[..., 9:]], dim=-1) * valid_bk[..., None]

        dir_edge = torch.stack(edge_logits_list, dim=1).mean(dim=1)  # (BK, N, N)
        out = dict(
            pose=pose_clean.unflatten(0, (b, k_cnt)),
            dir_edge=dir_edge.unflatten(0, (b, k_cnt)),
        )
        if not is_prior:
            # Autoregressively advance native proprioceptive/global state `g_obs` & predict full `official_obs`!
            dom_bk = dom_id[:, None].expand(b, k_cnt).reshape(bk)
            de_bk = self.dom_emb(dom_bk)
            a_raw_bk = a_raw_k.reshape(bk, self.raw_act_dim)
            h_pool = pool(node_h, valid_bk)
            g_next = g_bk + self.obs_upd(torch.cat([g_bk, h_pool, a_raw_bk, de_bk], dim=-1))
            p_pool = pool(symlog(pose_clean), valid_bk)
            mask_bk = tile(obs_mask, k_cnt)
            on_cur = tile(obs_norm_cur, k_cnt)
            on_next = (on_cur + self.obs_dec(torch.cat([g_next, p_pool, de_bk], dim=-1))) * mask_bk
            obs_next = self.denormalize_obs(on_next, mask_bk, dom_bk)
            out['g_next'] = g_next.unflatten(0, (b, k_cnt))
            out['obs_norm'] = on_next.unflatten(0, (b, k_cnt))
            out['obs_pred'] = obs_next.unflatten(0, (b, k_cnt))
        if self.use_inv_act and (not is_prior):
            inv_in = torch.cat([symlog(x0), symlog(pose_clean - x0), z_op, attr_bk], dim=-1)
            out['inv_a_cf'] = (self.inv_act_head(inv_in) * valid_bk[..., None]).unflatten(0, (b, k_cnt))
        return out

    def rollout_from_cache_multistep(self, x_start, obs_start, a_seq_k, a_raw_seq_k, attr, valid, obs_mask, dom_id, cache, exo_weight=1.0):
        """Autoregressively unroll `H` real official steps for `K` candidate trajectories (entities + full native obs!)."""
        b, k_cnt, h_len, n, _ = a_seq_k.shape
        bk = b * k_cnt
        x_cur = tile(x_start, k_cnt)  # (BK, N, 14)
        attr_bk = tile(attr, k_cnt)
        valid_bk = tile(valid, k_cnt)
        mask_bk = tile(obs_mask, k_cnt)
        dom_bk = dom_id[:, None].expand(b, k_cnt).reshape(bk)
        c_bk = self.expand_cache(cache, k_cnt)
        facts_bk = c_bk['facts']
        g_cur = facts_bk['g_obs']  # (BK, 64)
        obs_norm_cur = tile(self.normalize_obs(obs_start, obs_mask, dom_id), k_cnt)  # (BK, 84)

        ew_bk = tile(exo_weight.view(b), k_cnt) if torch.is_tensor(exo_weight) else float(exo_weight)
        poses, edges, inv_as, obs_ns, obs_ps = [], [], [], [], []
        for hi in range(h_len):
            a_h = a_seq_k[:, :, hi].reshape(bk, 1, n, self.action_dim)
            ar_h = a_raw_seq_k[:, :, hi].reshape(bk, 1, self.raw_act_dim)
            ew_h = ew_bk if hi == 0 else (0.25 * ew_bk if torch.is_tensor(ew_bk) else 0.25 * ew_bk)
            o_h = self._step_once(
                x_cur, a_h, attr_bk, valid_bk, facts_bk, g_cur=g_cur,
                obs_norm_cur=obs_norm_cur, a_raw_k=ar_h, obs_mask=mask_bk, dom_id=dom_bk,
                exo_weight=ew_h,
            )
            x_cur = o_h['pose'][:, 0]
            g_cur = o_h['g_next'][:, 0]
            obs_norm_cur = o_h['obs_norm'][:, 0]
            poses.append(x_cur)
            edges.append(o_h['dir_edge'][:, 0])
            obs_ns.append(obs_norm_cur)
            obs_ps.append(o_h['obs_pred'][:, 0])
            if 'inv_a_cf' in o_h:
                inv_as.append(o_h['inv_a_cf'][:, 0])

        res = dict(
            pose=torch.stack(poses, dim=1).unflatten(0, (b, k_cnt)),           # (B, K, H, N, 14)
            dir_edge=torch.stack(edges, dim=1).unflatten(0, (b, k_cnt)),       # (B, K, H, N, N)
            obs_norm_pred=torch.stack(obs_ns, dim=1).unflatten(0, (b, k_cnt)), # (B, K, H, 84)
            obs_pred=torch.stack(obs_ps, dim=1).unflatten(0, (b, k_cnt)),      # (B, K, H, 84)
        )
        if inv_as:
            res['inv_a_cf'] = torch.stack(inv_as, dim=1).unflatten(0, (b, k_cnt))
        return res

    def forward_multistep(self, batch, exo_weight=1.0, use_concurrent_fact=False, k_fact=1):
        """Full Stage 54 multi-step counterfactual forward pass using COMPLETE native `official_obs` + entity graph!"""
        attr, valid = extract_attr_s54(batch)
        ent_hist = batch['ent_hist']          # (B, 3, 6, 14) -> [x_{t-2}, x_{t-1}, x_t]
        obs_hist = batch['obs_hist']          # (B, 3, 84)    -> [s_{t-2}, s_{t-1}, s_t] FULL NATIVE OBS!
        act_hist = batch['act_hist_node']     # (B, 2, 6, 7)  -> [a_{t-2}, a_{t-1}]
        a_seq = batch['a_node_seq']           # (B, K, H, 6, 7)
        a_raw_seq = batch['a_raw_seq']        # (B, K, H, 9)
        obs_mask = batch['obs_mask']          # (B, 84)
        dom_id = batch['domain_id']           # (B,)

        prev_mem = None
        if self.use_recurrent_mem:
            c_prev = self.abduct_cached(
                ent_hist[:, 0], ent_hist[:, 1], act_hist[:, 0], attr, valid,
                obs_hist[:, 0], obs_hist[:, 1], obs_mask, dom_id, prev_mem=None,
            )
            prev_mem = c_prev['mem_next']

        if use_concurrent_fact:
            x_f_prev = ent_hist[:, 2]
            x_f_cur = batch['ent_fut'][:, k_fact, 0]
            o_f_prev = obs_hist[:, 2]
            o_f_cur = batch['obs_fut'][:, k_fact, 0]
            a_f = a_seq[:, k_fact, 0]
            cache = self.abduct_cached(
                x_f_prev, x_f_cur, a_f, attr, valid,
                o_f_prev, o_f_cur, obs_mask, dom_id, prev_mem=prev_mem,
            )
        else:
            cache = self.abduct_cached(
                ent_hist[:, 1], ent_hist[:, 2], act_hist[:, 1], attr, valid,
                obs_hist[:, 1], obs_hist[:, 2], obs_mask, dom_id, prev_mem=prev_mem,
            )

        out = self.rollout_from_cache_multistep(
            ent_hist[:, 2], obs_hist[:, 2], a_seq, a_raw_seq, attr, valid, obs_mask, dom_id, cache, exo_weight=exo_weight,
        )
        facts = cache['facts']
        out['kl'] = facts['kl']
        out['dir_graph'] = facts['graph']
        out['z_op'] = facts['z_op']
        if self.use_inv_act:
            x_p = ent_hist[:, 1]
            x_c = ent_hist[:, 2]
            inv_fa_in = torch.cat([symlog(x_p), symlog(x_c - x_p), facts['z_op'], attr], dim=-1)
            out['inv_a_fact'] = self.inv_act_head(inv_fa_in) * valid[..., None]
        return out


def compute_whatif_s54_loss(model, batch, step, warmup, scales_b):
    """Multi-step counterfactual training loss for `PureNeuralSCMWhatIfV6S54` (0 dead params across all ablations!)."""
    ent_fut = batch['ent_fut']          # (B, K, H, 6, 14)
    a_node_seq = batch['a_node_seq']    # (B, K, H, 6, 7)
    role = batch['role']
    valid = (role.sum(-1) > 0.5).float()  # (B, 6)
    b, k_cnt, h_len, n, _ = ent_fut.shape
    dev = ent_fut.device

    # Equal target/effector/static balanced weighting per valid entity
    is_dyn = (role[..., 0] > 0.5).float()
    nw = (valid * (1.0 + 1.5 * is_dyn))[:, None, None, :, None]  # (B, 1, 1, N, 1)

    # Strictly identical 50/50 prospective (Rung-2) & retrospective (Rung-3) schedule for BOTH `exo_mode='neural'`
    # AND `exo_mode='none'` so `ab_no_exo` vs `whatif_v6_full` isolates ONLY the exogenous residual injection branch!
    use_conc = (step % 2 == 0)
    k_fact = 1 if (step % 4 == 0) else 0
    if model.exo_mode == 'neural':
        exo_w = torch.ones((b,), device=dev)
    else:
        exo_w = 0.0

    o = model.forward_multistep(batch, exo_weight=exo_w, use_concurrent_fact=use_conc, k_fact=k_fact)
    pred = o['pose']  # (B, K, H, 6, 14)

    # Avoid trivial identity shortcut on concurrent branch k_fact during retrospective step
    k_keep = [ki for ki in range(k_cnt) if (not use_conc) or (ki != k_fact)]
    pred_k = pred[:, k_keep]
    true_k = ent_fut[:, k_keep]
    a_k = a_node_seq[:, k_keep]

    inv_s2 = (1.0 / (scales_b * scales_b)).clamp(0.05, 4.0)[:, None, None, None, None]

    # Step-horizon weights emphasizing both 1-step sharpness and H=5 terminal stability
    hw = torch.linspace(1.0, 1.8, h_len, device=dev).view(1, 1, h_len, 1, 1)

    err = pred_k - true_k
    l_pos = (hw * inv_s2 * F.smooth_l1_loss(pred_k[..., :3], true_k[..., :3], reduction='none', beta=1.5) * nw).sum() / (nw.sum() * len(k_keep) * h_len * 3).clamp_min(1.0)
    l_rot = (hw * err[..., 3:9].square() * nw).sum() / (nw.sum() * len(k_keep) * h_len * 6).clamp_min(1.0)
    l_vel = (hw * F.smooth_l1_loss(pred_k[..., 9:], true_k[..., 9:], reduction='none', beta=2.0) * nw).sum() / (nw.sum() * len(k_keep) * h_len * 5).clamp_min(1.0)

    # Multi-step paired counterfactual fork-difference loss across ALL branch pairs `(i, j)`!
    idx_i, idx_j = [], []
    for ii in range(len(k_keep)):
        for jj in range(ii + 1, len(k_keep)):
            idx_i.append(ii); idx_j.append(jj)
    dp_err = (pred_k[:, idx_i] - pred_k[:, idx_j]) - (true_k[:, idx_i] - true_k[:, idx_j])
    n_pairs = len(idx_i)
    l_dpos = (hw * inv_s2 * F.smooth_l1_loss(pred_k[:, idx_i, ..., :3] - pred_k[:, idx_j, ..., :3], true_k[:, idx_i, ..., :3] - true_k[:, idx_j, ..., :3], reduction='none', beta=1.5) * nw).sum() / (nw.sum() * n_pairs * h_len * 3).clamp_min(1.0)
    l_drot = (hw * dp_err[..., 3:9].square() * nw).sum() / (nw.sum() * n_pairs * h_len * 6).clamp_min(1.0)
    l_dvel = (hw * dp_err[..., 9:].square().clamp_max(25.0) * nw).sum() / (nw.sum() * n_pairs * h_len * 5).clamp_min(1.0)

    loss = 2.0 * l_pos + 0.5 * l_rot + 0.35 * l_vel + 2.4 * l_dpos + 0.55 * l_drot + 0.25 * l_dvel

    # Full native official-observation dynamics supervision (trains ALL robot joints, joint velocities,
    # angular velocities, etc. on the exact same `obs_mask` dims that Fork-JEPA observes!)
    obs_mask = batch['obs_mask']
    mask_sum = obs_mask.sum(dim=-1).clamp_min(1.0)
    obs_fut_n = model.normalize_obs(batch['obs_fut'][:, k_keep], obs_mask, batch['domain_id'])
    obs_hat_n = o['obs_norm_pred'][:, k_keep]
    l_obs_nat = (((obs_hat_n - obs_fut_n) * obs_mask[:, None, None, :]).square().sum(dim=-1) / mask_sum[:, None, None]).mean()
    dobs_p = obs_hat_n[:, idx_i] - obs_hat_n[:, idx_j]
    dobs_t = obs_fut_n[:, idx_i] - obs_fut_n[:, idx_j]
    l_dobs_nat = (((dobs_p - dobs_t) * obs_mask[:, None, None, :]).square().sum(dim=-1) / mask_sum[:, None, None]).mean()
    loss = loss + 0.40 * l_obs_nat + 0.30 * l_dobs_nat

    # Optional self-supervised inverse-dynamics consistency loss (`use_inv_act`, Req 3.4!)
    if model.use_inv_act and ('inv_a_cf' in o):
        vm_cf = valid[:, None, None, :, None]
        l_inv_cf = ((o['inv_a_cf'][:, k_keep] - a_k).square() * vm_cf).sum() / (vm_cf.sum() * len(k_keep) * h_len * model.action_dim).clamp_min(1.0)
        vm_fa = valid[:, :, None]
        l_inv_fa = ((o['inv_a_fact'] - batch['act_hist_node'][:, 1]).square() * vm_fa).sum() / (vm_fa.sum() * model.action_dim).clamp_min(1.0)
        loss = loss + 0.25 * l_inv_cf + 0.20 * l_inv_fa

    # Sparse directed causal graph regularization + KL
    ramp = min(1.0, max(0.0, (step - warmup) / 300.0))
    pm = valid_pair_mask(valid)
    ep = o['dir_edge'].sigmoid()
    pm_e = pm[:, None, None]
    l_sp = (ep * pm_e).sum() / (pm_e.sum() * k_cnt * h_len).clamp_min(1.0)
    l_asym = ((ep * ep.transpose(-1, -2)) * pm_e).sum() / (pm_e.sum() * k_cnt * h_len).clamp_min(1.0)
    gp = o['dir_graph'].sigmoid()
    l_gsp = (gp * pm).sum() / pm.sum().clamp_min(1.0)
    l_kl = (o['kl'] * valid[..., None]).sum() / (valid.sum() * U).clamp_min(1.0)
    l_z = (o['z_op'].square() * valid[..., None]).sum() / (valid.sum() * model.z_op_dim).clamp_min(1.0)

    loss = loss + ramp * (0.045 * l_sp + 0.015 * l_asym + 0.020 * l_gsp) + 0.002 * l_kl + 1e-4 * l_z
    return loss
