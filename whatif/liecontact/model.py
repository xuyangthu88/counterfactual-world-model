"""Stage 37: LieContactDeltaGraphWorld — Universal SE(3) Lie-Group Substep Rigid-Body Contact World Model.

Five strictly universal, first-principles rigid-body mechanics upgrades over Stage 35/36:
  1. Exact SO(3) Rodrigues Lie-group orientation integration + true 3D angular velocity state omega
     (eliminates Euclidean rotation norm drift: ||e1||=||e2||=1.0000, e1.e2=0.0000 at every step).
  2. dt-adaptive symplectic substepping (2 substeps for dt<=4, 3 substeps for dt>4) with true mid-step
     SE(3) pose/velocity/omega/target integration (resolves fast pusher/wall tunneling & multi-bounce).
  3. Newton-Euler contact-point kinematics: v_rel = (v_i + w_i x r_i) - (v_j + w_j x r_j), normal
     approach speed v_n = v_rel . n_ij, tangential Coulomb slip v_t, and equivariant friction/torque bases.
  4. 4-hop equivariant SupportLayoutGNN at t=0 (spans 5-6 object support/overhang chains while
     strictly respecting edge_mask = mask * omit for 0.00e+00 action/reset leakage).
  5. Quadratic-exact cubic Hermite spline factual velocity + Lie-log factual angular velocity for
     Pearl divergence-gated exogenous abduction (zero linear-interpolation bias on accelerating motion).
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

from whatif.deltagraph.model import dmlp
from whatif.effects.data import pair_ids
from whatif.effects.model import FACTORS
from whatif.mechanism.model import U, pairmask, pairs, pool, tile
from whatif.multiconvex.model import (
    MultiConvexDeltaGraphWorld,
    MultiConvexTemporalFacts,
    multi_sat_features,
)
from whatif.stabilized.model import pose_frame, safe_pose_input, sparse_gate


def rodrigues_rotate_vec(phi, v):
    """Exact SO(3) Rodrigues rotation of world vector v by axis-angle vector phi = omega * dt.

    Strictly SE(3)-equivariant: R(Q phi) (Q v) = Q (R(phi) v) for all Q in SO(3).
    """
    theta2 = (phi * phi).sum(dim=-1, keepdim=True)
    theta = (theta2 + 1e-12).sqrt()
    small = theta < 1e-3
    A = torch.where(small, 1.0 - theta2 / 6.0, torch.sin(theta) / theta)
    B = torch.where(small, 0.5 - theta2 / 24.0, (1.0 - torch.cos(theta)) / theta2.clamp_min(1e-12))
    pxv = torch.linalg.cross(phi, v, dim=-1)
    pxpxv = torch.linalg.cross(phi, pxv, dim=-1)
    return v + A * pxv + B * pxpxv


def integrate_se3(pose, lin_vel, ang_vel, dt):
    """Exact SE(3) rigid-body pose integration: p' = p + dt*v, R' = exp([omega*dt]_x) R.

    Guarantees ||e1'|| = ||e2'|| = 1.0000 and e1' . e2' = 0.0000 identically.
    """
    pos_new = pose[..., :3] + dt * lin_vel
    e1, e2, _ = pose_frame(pose)
    phi = ang_vel * dt
    # Exact identity for all rotations <= 2.5 rad/substep (>143 deg), smoothly capped above 2.5 rad
    phi_norm = (phi * phi).sum(dim=-1, keepdim=True).clamp_min(1e-12).sqrt()
    phi_safe = phi * (phi_norm.clamp_max(2.5) / phi_norm)
    e1_new = rodrigues_rotate_vec(phi_safe, e1)
    e2_new = rodrigues_rotate_vec(phi_safe, e2)
    # Re-project tiny floating-point rounding drift back onto exact SO(3)
    e1_new = e1_new / e1_new.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    e2_new = e2_new - (e1_new * e2_new).sum(dim=-1, keepdim=True) * e1_new
    e2_new = e2_new / e2_new.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return torch.cat([pos_new, e1_new, e2_new], dim=-1)


def so3_log_frames(pose0, pose1):
    """Exact world-space axis-angle rotation phi in so(3) mapping pose0's frame to pose1's frame.

    Satisfies exp([phi]_x) e_k^(0) = e_k^(1) for k = 1, 2, 3.
    """
    a1, a2, a3 = pose_frame(pose0)
    b1, b2, b3 = pose_frame(pose1)
    # s = 0.5 * sum_k (a_k x b_k) = sin(theta) * axis
    s = 0.5 * (
        torch.linalg.cross(a1, b1, dim=-1)
        + torch.linalg.cross(a2, b2, dim=-1)
        + torch.linalg.cross(a3, b3, dim=-1)
    )
    # tr(dR) = sum_k (a_k . b_k) = 1 + 2*cos(theta)
    tr = (a1 * b1 + a2 * b2 + a3 * b3).sum(dim=-1, keepdim=True)
    cos_t = (0.5 * (tr - 1.0)).clamp(-1.0, 1.0)
    sin_t = (s * s).sum(dim=-1, keepdim=True).clamp_min(1e-12).sqrt()
    theta = torch.atan2(sin_t, cos_t)
    small = sin_t < 1e-3
    scale = torch.where(small, 1.0 + (sin_t * sin_t) / 6.0, theta / sin_t)
    return s * scale


def _cubic_hermite_knots(vals, tau):
    """Compute quadratic-exact 3-point Lagrange knot derivatives dv/dt at coarse timestamps tau.

    Reproduces exact analytical velocities for any constant-acceleration (quadratic) trajectory
    even on non-uniform coarse grids.
    vals: (B, C+1, N, D), tau: (B, C+1)
    """
    c_tot = vals.size(1)
    h = (tau[:, 1:] - tau[:, :-1]).clamp_min(1e-4)           # (B, C)
    sec = (vals[:, 1:] - vals[:, :-1]) / h[:, :, None, None]  # (B, C, N, D)
    if c_tot == 2:
        return torch.stack([sec[:, 0], sec[:, 0]], dim=1)

    # Interior knots 1..C-1
    hm = h[:, :-1, None, None]
    hp = h[:, 1:, None, None]
    denom = (hm + hp).clamp_min(1e-4)
    v_int = (hm / denom) * sec[:, 1:] + (hp / denom) * sec[:, :-1]

    # Left boundary knot 0 (3-point quadratic fit through knots 0, 1, 2)
    h0 = h[:, 0:1, None, None]
    h1 = h[:, 1:2, None, None]
    v0 = ((2.0 * h0 + h1) / (h0 + h1)) * sec[:, 0:1] - (h0 / (h0 + h1)) * sec[:, 1:2]

    # Right boundary knot C (3-point quadratic fit through knots C-2, C-1, C)
    h_last = h[:, -1:, None, None]
    h_prev = h[:, -2:-1, None, None]
    v_end = ((2.0 * h_last + h_prev) / (h_last + h_prev)) * sec[:, -1:] - (
        h_last / (h_last + h_prev)
    ) * sec[:, -2:-1]
    return torch.cat([v0, v_int, v_end], dim=1)


def interpolate_factual_spline(fact, coarse_widths, target_tau):
    """Evaluate quadratic-exact cubic Hermite factual positions, linear velocities, and Lie-log
    angular velocities at arbitrary query timestamps target_tau: (B, M_t).

    Uses ONLY factual observations & timestamps (zero action/reset dependence).
    Returns:
      v_lin_sub: (B, M_t - 1, N, 3) average exact spline linear velocity over each sub-interval
      omega_sub: (B, M_t - 1, N, 3) Lie-log factual angular velocity over each sub-interval
    """
    b, c_tot, n, _ = fact.shape
    dev = fact.device
    tau_f = F.pad(coarse_widths.cumsum(dim=1), (1, 0))  # (B, C+1)
    pos_f = fact[..., :3]                               # (B, C+1, N, 3)
    vel_knots = _cubic_hermite_knots(pos_f, tau_f)      # (B, C+1, N, 3)

    idx_hi = torch.searchsorted(tau_f.contiguous(), target_tau.contiguous(), right=False).clamp(1, c_tot - 1)
    idx_lo = idx_hi - 1
    row = torch.arange(b, device=dev)[:, None]
    t0 = tau_f[row, idx_lo]                             # (B, M_t)
    t1 = tau_f[row, idx_hi]
    h = (t1 - t0).clamp_min(1e-5)
    u = ((target_tau - t0) / h).clamp(0.0, 1.0)[..., None, None]
    u2 = u * u
    u3 = u2 * u
    h_e = h[..., None, None]

    # Cubic Hermite position evaluation (exact for quadratics -> exact free-fall acceleration!)
    p0, p1 = pos_f[row, idx_lo], pos_f[row, idx_hi]
    m0, m1 = vel_knots[row, idx_lo], vel_knots[row, idx_hi]
    h00 = 2.0 * u3 - 3.0 * u2 + 1.0
    h10 = u3 - 2.0 * u2 + u
    h01 = -2.0 * u3 + 3.0 * u2
    h11 = u3 - u2
    pos_q = h00 * p0 + h10 * h_e * m0 + h01 * p1 + h11 * h_e * m1  # (B, M_t, N, 3)

    # Exact sub-interval mean linear velocity matches integral of Hermite velocity cleanly
    dt_sub = (target_tau[:, 1:] - target_tau[:, :-1]).clamp_min(1e-4)[..., None, None]
    v_lin_sub = (pos_q[:, 1:] - pos_q[:, :-1]) / dt_sub

    # SLERP-equivalent SO(3) rotation interpolation via exact Rodrigues between bracketing coarse knots
    f0 = fact[row, idx_lo]
    f1 = fact[row, idx_hi]
    phi_coarse = so3_log_frames(f0, f1)                 # (B, M_t, N, 3)
    e1_0, e2_0, _ = pose_frame(f0)
    phi_u = phi_coarse * u
    e1_q = rodrigues_rotate_vec(phi_u, e1_0)
    e2_q = rodrigues_rotate_vec(phi_u, e2_0)
    pose_q = torch.cat([pos_q, e1_q, e2_q], dim=-1)
    omega_sub = so3_log_frames(pose_q[:, :-1], pose_q[:, 1:]) / dt_sub
    return v_lin_sub, omega_sub


def contact_kinematics(lin_vel, ang_vel, sat_vecs):
    """Exact Newton-Euler contact-point relative velocity, normal approach speed, and Coulomb slip.

    v_contact(i -> j) = (v_i + omega_i x r_i) - (v_j + omega_j x r_j)
    Returns:
      kin_inv:  (..., N, N, 8) strictly SE(3)-invariant contact velocity scalars
      vt_hat:   (..., N, N, 3) equivariant unit tangential slip direction (Coulomb friction axis)
      fric_tau: (..., N, N, 3) equivariant friction torque axis r_j x vt_hat
    """
    n = lin_vel.size(-2)
    n_i, n_j, r_i, r_j, _, _ = sat_vecs
    vi = lin_vel[..., :, None, :].expand(*lin_vel.shape[:-1], n, 3)
    vj = lin_vel[..., None, :, :].expand(*lin_vel.shape[:-2], n, n, 3)
    wi = ang_vel[..., :, None, :].expand(*ang_vel.shape[:-1], n, 3)
    wj = ang_vel[..., None, :, :].expand(*ang_vel.shape[:-2], n, n, 3)

    v_pt_i = vi + torch.linalg.cross(wi, r_i, dim=-1)
    v_pt_j = vj + torch.linalg.cross(wj, r_j, dim=-1)
    v_rel = v_pt_i - v_pt_j                             # (..., N, N, 3)

    # n_i points from i toward j; closing speed is positive when i approaches j along n_i
    vn_i = (v_rel * n_i).sum(dim=-1, keepdim=True)
    vn_j = (-v_rel * n_j).sum(dim=-1, keepdim=True)
    v_approach = F.relu(vn_i)
    v_separate = F.relu(-vn_i)

    v_tang = v_rel - vn_i * n_i
    vt_mag = (v_tang * v_tang).sum(dim=-1, keepdim=True).clamp_min(1e-10).sqrt()
    vt_hat = v_tang / (1.0 + vt_mag)                    # smooth equivariant slip vector

    # Spin magnitude and relative spin along contact normal
    wi_norm = wi.norm(dim=-1, keepdim=True)
    wj_norm = wj.norm(dim=-1, keepdim=True)
    w_rel_n = ((wi - wj) * n_i).sum(dim=-1, keepdim=True)

    # Coulomb friction torque on body j: r_j x vt_hat
    fric_tau = torch.linalg.cross(r_j, vt_hat, dim=-1)
    kin_inv = torch.cat([
        vn_i.clamp(-15.0, 15.0),
        vn_j.clamp(-15.0, 15.0),
        v_approach.clamp(0.0, 15.0),
        v_separate.clamp(0.0, 15.0),
        vt_mag.clamp(0.0, 15.0),
        wi_norm.clamp(0.0, 15.0),
        wj_norm.clamp(0.0, 15.0),
        w_rel_n.clamp(-15.0, 15.0),
    ], dim=-1)                                          # 8D strictly SE(3)-invariant
    return kin_inv, vt_hat, fric_tau


class SupportLayoutGNN(nn.Module):
    """4-hop strictly t=0 SE(3)-equivariant support/overhang layout GNN on multi-convex SAT primitives.

    4 residual message-passing rounds span 5-6 object stacks (floor -> top block) before step 1,
    while strictly masking every message with edge_mask (= pairmask * omit) for 0.00e+00 leakage.
    """

    def __init__(self, feature=112, layers=4, dropout=0.0):
        super().__init__()
        self.layers = int(layers)
        self.node_init = dmlp(18, feature, feature, dropout)
        self.edges = nn.ModuleList([dmlp(2 * feature + 49, feature, feature, dropout) for _ in range(self.layers - 1)])
        self.edge_last = dmlp(2 * feature + 49, feature + 2, feature, dropout)
        self.norms = nn.ModuleList([nn.LayerNorm(feature) for _ in range(self.layers)])

    def forward(self, x, role, parts, part_mask, edge_mask=None):
        mask = pairmask(role) if edge_mask is None else edge_mask
        e1, e2, e3 = pose_frame(x)
        R = torch.stack([e1, e2, e3], dim=-2)
        dp = x[..., None, :, :3] - x[..., :, None, :3]
        q_i = torch.einsum('biad,bijd->bija', R, dp)
        q_j = torch.einsum('bjad,bijd->bija', R, dp)
        rel_R = torch.einsum('biad,bjcd->bijac', R, R).flatten(-2)
        dist = dp.norm(dim=-1, keepdim=True)
        rel_z = dp[..., 2:3]
        sat32, *_ = multi_sat_features(x, parts, part_mask)
        pgeom = torch.cat([q_i, q_j, rel_R, dist, rel_z, sat32], dim=-1)

        z_enc = 1.0 - torch.exp(-x[..., 2:3].clamp_min(0.0)) + x[..., 2:3].clamp_max(0.0)
        h = self.node_init(torch.cat([role, z_enc, parts.flatten(-2), part_mask], dim=-1))
        deg = mask.sum(dim=-1, keepdim=True).clamp_min(1.0)

        for layer, norm in zip(self.edges, self.norms[:-1]):
            msg = layer(torch.cat([pairs(h), pgeom], dim=-1))
            h = norm(h + (msg * mask[..., None]).sum(dim=-2) / deg)

        out_last = self.edge_last(torch.cat([pairs(h), pgeom], dim=-1))
        m_last, alpha = out_last[..., :-2], out_last[..., -2:]
        h = self.norms[-1](h + (m_last * mask[..., None]).sum(dim=-2) / deg)

        dp_unit = dp / (1.0 + dist)
        raw_g = torch.einsum('bij,bijc,bijd->bicd', mask, alpha, dp_unit) / (deg[..., None] + 1.0)
        g_vec = raw_g / (0.1 + raw_g.norm(dim=-1, keepdim=True))
        return h, g_vec


class LieContactDeltaGraphWorld(MultiConvexDeltaGraphWorld):
    """Stage 37 universal counterfactual rigid-body world model:
      - Exact SO(3) Rodrigues Lie-group integration with explicit 3D angular velocity omega.
      - dt-adaptive symplectic substepping (2 substeps for dt<=4, 3 substeps for dt>4; or 1 when use_substep=False).
      - Newton-Euler contact-point velocity (v_n, v_t, friction torque) inside edge, vector & DeltaGraph heads.
      - 4-hop equivariant SupportLayoutGNN at t=0 (spans 5-6 object towers).
      - Quadratic-exact cubic Hermite spline + Lie-log factual exogenous abduction (same==1).
    """

    def __init__(self, use_delta_prop=True, use_exo=True, use_substep=True,
                 hops=2, width=36, feature=112, dropout=0.08, gate_threshold=0.08, layout_layers=4):
        super().__init__(use_delta_prop=use_delta_prop, use_exo=use_exo, hops=hops,
                         width=width, feature=feature, dropout=dropout, gate_threshold=gate_threshold)
        self.use_substep = bool(use_substep)
        self.facts = MultiConvexTemporalFacts(feature=feature, bound_z=True)
        self.layout = SupportLayoutGNN(feature=feature, layers=layout_layers, dropout=dropout)

        # True 3D angular free-motion dynamics (angular retention + free torque acceleration in body/world frame)
        self.ang_retention = dmlp(width + 12 + U + 2, 3, max(feature // 2, 64), dropout)
        self.ang_propose = dmlp(width + 3 + 3 + 12 + U + 2, 3, max(feature // 2, 64), dropout)
        self.ang_response = dmlp(width + width + 12 + U + 2, 3, max(feature // 2, 64), dropout)
        nn.init.zeros_(self.ang_propose[-1].weight)
        nn.init.zeros_(self.ang_propose[-1].bias)
        nn.init.zeros_(self.ang_response[-1].weight)
        nn.init.zeros_(self.ang_response[-1].bias)

        # Endpoint encoder sees true 3D lin_vel(3) + ang_vel(3) + free_lin_acc(3) + free_ang_acc(3) = 12D
        # (replaces 18D raw 9D vel + 9D free_acc with cleaner SO(3) tangent vectors, padded/projected cleanly)
        self.endpoint_se3 = dmlp(
            2 * FACTORS * width + 9 + 6 + 6 + 12 + U + feature, feature, feature, dropout
        )

        # Pairwise invariant geometry: 64D (base32 + sat32) + 8D Newton-Euler contact kinematics = 72D
        self.geom_dim = 72
        edge_in = 2 * feature + self.geom_dim + 1 + 2 + 2 * (12 + U)
        self.edge = dmlp(edge_in, 4 + 2 * FACTORS**2, max(feature, 128), dropout)

        # Linear equivariant directions: 17 Stage35 + vt_hat (Coulomb slip) = 18 directions
        self.n_dirs = 18
        vec_in = 2 * feature + self.geom_dim + 2 * (12 + U) + 2
        self.vector = dmlp(vec_in, FACTORS * self.n_dirs, max(feature, 128), dropout)
        nn.init.zeros_(self.vector[-1].weight)
        nn.init.zeros_(self.vector[-1].bias)

        # Angular equivariant pseudovector directions: 7 Stage35 + fric_tau (r_j x vt_hat) + omega_i + omega_j = 10
        self.n_ang_dirs = 10
        self.ang_vector = dmlp(vec_in, FACTORS * self.n_ang_dirs, max(feature, 96), dropout)
        nn.init.zeros_(self.ang_vector[-1].weight)
        nn.init.zeros_(self.ang_vector[-1].bias)

        if self.use_delta_prop:
            # Delta linear directions: 13 Stage35 + vt_hat = 14
            self.n_delta_dirs = 14
            delta_vec_in = 2 * feature + self.geom_dim + 16 + 2 * (12 + U) + 2
            self.delta_vec_transport = dmlp(delta_vec_in, FACTORS * self.n_delta_dirs, feature, dropout)
            self.delta_vec_switch = dmlp(vec_in, FACTORS * self.n_dirs, feature, dropout)
            # Delta angular directions: 6 Stage35 + fric_tau + d_omega_i = 8
            self.n_delta_ang_dirs = 8
            self.delta_ang_transport = dmlp(delta_vec_in, FACTORS * self.n_delta_ang_dirs, feature, dropout)
            self.delta_ang_switch = dmlp(vec_in, FACTORS * self.n_ang_dirs, feature, dropout)
            for head in (self.delta_vec_transport, self.delta_vec_switch,
                         self.delta_ang_transport, self.delta_ang_switch):
                nn.init.zeros_(head[-1].weight)
                nn.init.zeros_(head[-1].bias)

    def _pair_geom_se3(self, pose_prop, lin_vel, ang_vel, g_vec, parts_tile, pmask_tile):
        # Pass synthetic 9D vel with lin_vel in [:3] to reuse exact equivariant base32 features
        vel9 = F.pad(lin_vel, (0, 6))
        base32, frames = self._pair_geom(pose_prop, vel9, g_vec)
        sat32, n_i, n_j, r_i, r_j, tau_i, tau_j = multi_sat_features(pose_prop, parts_tile, pmask_tile)
        sat_vecs = (n_i, n_j, r_i, r_j, tau_i, tau_j)
        kin8, vt_hat, fric_tau = contact_kinematics(lin_vel, ang_vel, sat_vecs)
        return torch.cat([base32, sat32, kin8], dim=-1), frames, sat_vecs, (vt_hat, fric_tau)

    def interaction_se3(self, end, pose_prop, lin_vel, ang_vel, g_vec, parts_tile, pmask_tile,
                        prior_feat, mu_pair, dt_clk, mask, omit, soft):
        n = pose_prop.size(1)
        pgeom, frames, sat_vecs, kin_vecs = self._pair_geom_se3(
            pose_prop, lin_vel, ang_vel, g_vec, parts_tile, pmask_tile
        )
        features = torch.cat([
            pairs(end), pgeom, prior_feat[..., None],
            dt_clk[:, None, None].expand(-1, n, n, -1), mu_pair,
        ], dim=-1)
        p, c, strength, persist, opening, value = self.edge(features).split([1, 1, 1, 1, 9, 9], dim=-1)
        logit = 0.5 * (p[..., 0] + p[..., 0].transpose(-1, -2))
        contact = logit.sigmoid()
        conduct = (c[..., 0] + 1.5).sigmoid()
        magnitude = F.softplus(strength[..., 0])
        persist_p = persist[..., 0].sigmoid()

        gate = sparse_gate(contact, self.gate_threshold, soft)
        edge_gate = mask * omit * gate * conduct * (1.0 + magnitude.tanh())
        factor_gate = opening.sigmoid() * value.tanh()
        weights = edge_gate[..., None, None] * factor_gate.unflatten(-1, (FACTORS, FACTORS))
        return weights, logit, conduct, persist_p, magnitude, pgeom, frames, sat_vecs, kin_vecs

    def _ang_directions_se3(self, pose_prop, lin_vel, ang_vel, frames, sat_vecs, fric_tau):
        n = pose_prop.size(1)
        vel9 = F.pad(lin_vel, (0, 6))
        base7 = self._ang_directions(pose_prop, vel9, frames, sat_vecs)  # (..., N, N, 7, 3)
        w_norm = ang_vel / (1.0 + ang_vel.norm(dim=-1, keepdim=True))
        wi = w_norm[:, :, None].expand(-1, -1, n, -1)
        wj = w_norm[:, None].expand(-1, n, -1, -1)
        return torch.cat([base7, fric_tau.unsqueeze(-2), wi.unsqueeze(-2), wj.unsqueeze(-2)], dim=-2)  # 10D

    def delta_messages_se3(self, end, pair_in, lin_dirs, ang_dirs, frames, g_vec, sat_vecs, kin_vecs,
                           d_pose, d_lin_vel, d_ang_vel, d_state, weights, d_weights, pgeom, mu_pair, time):
        n = end.size(1)
        e1, e2, e3 = frames
        n_i, n_j, r_i, r_j, tau_i, tau_j = sat_vecs
        vt_hat, fric_tau = kin_vecs
        R = torch.stack([e1, e2, e3], dim=-2)

        dp_d = d_pose[..., None, :, :3] - d_pose[..., :, None, :3]
        dv_d = d_lin_vel[..., None, :, :] - d_lin_vel[..., :, None, :]
        q_dp_i = torch.einsum('biad,bijd->bija', R, dp_d)
        q_dp_j = torch.einsum('bjad,bijd->bija', R, dp_d)
        q_dv_i = torch.einsum('biad,bijd->bija', R, dv_d)
        q_dv_j = torch.einsum('bjad,bijd->bija', R, dv_d)
        n_pi = d_pose[..., :3].norm(dim=-1, keepdim=True)[:, :, None].expand(-1, -1, n, -1)
        n_vi = d_lin_vel.norm(dim=-1, keepdim=True)[:, :, None].expand(-1, -1, n, -1)
        n_pj = d_pose[..., :3].norm(dim=-1, keepdim=True)[:, None].expand(-1, n, -1, -1)
        n_vj = d_lin_vel.norm(dim=-1, keepdim=True)[:, None].expand(-1, n, -1, -1)
        diff_geom = torch.cat([q_dp_i, q_dp_j, q_dv_i, q_dv_j, n_pi, n_vi, n_pj, n_vj], dim=-1)

        sender_mag = (d_pose[..., :3].norm(dim=-1) + d_lin_vel.norm(dim=-1)
                      + 0.3 * d_ang_vel.norm(dim=-1) + 0.2 * d_state.flatten(-2).norm(dim=-1))
        sender_gate = sender_mag / (0.1 + sender_mag)

        def norm_v(z):
            return z / (1.0 + z.norm(dim=-1, keepdim=True))

        def endpoints(z):
            return z[:, :, None].expand(-1, -1, n, -1), z[:, None].expand(-1, n, -1, -1)

        e1_i, e1_j = endpoints(e1)
        e2_i, e2_j = endpoints(e2)
        e3_j = e3[:, None].expand(-1, n, -1, -1)
        g0_i, g0_j = endpoints(g_vec[:, :, 0])
        dpi = d_pose[..., :3][:, :, None].expand(-1, -1, n, -1)
        dvi = d_lin_vel[:, :, None].expand(-1, -1, n, -1)
        dwi = d_ang_vel[:, :, None].expand(-1, -1, n, -1)

        delta_lin_dirs = torch.stack([
            norm_v(dp_d), norm_v(dpi), norm_v(dv_d), norm_v(dvi),
            e1_i, e2_i, e1_j, e2_j, g0_i, g0_j, n_i, n_j, norm_v(r_j), vt_hat,
        ], dim=-2)  # 14D

        delta_ang_dirs = torch.stack([
            torch.linalg.cross(r_j, norm_v(dv_d), dim=-1),
            torch.linalg.cross(r_j, norm_v(dvi), dim=-1),
            torch.linalg.cross(r_j, norm_v(dp_d), dim=-1),
            tau_j,
            e3_j,
            tau_i,
            fric_tau,
            norm_v(dwi),
        ], dim=-2)  # 8D

        t_in = torch.cat([pairs(end), pgeom, diff_geom, mu_pair, time[:, None].expand(-1, n, -1, -1)], dim=-1)
        w_trans_lin = weights[..., 0] * sender_gate[:, :, None, None]
        w_trans_ang = (0.5 * (weights[..., 1] + weights[..., 2])) * sender_gate[:, :, None, None]

        c_lt = self.delta_vec_transport(t_in).unflatten(-1, (FACTORS, self.n_delta_dirs))
        c_ls = self.delta_vec_switch(pair_in).unflatten(-1, (FACTORS, self.n_dirs))
        dv_delta = (
            torch.einsum('bijf,bijfl,bijlc->bjc', w_trans_lin, c_lt, delta_lin_dirs)
            + torch.einsum('bijf,bijfl,bijlc->bjc', d_weights[..., 0], c_ls, lin_dirs)
        )

        c_at = self.delta_ang_transport(t_in).unflatten(-1, (FACTORS, self.n_delta_ang_dirs))
        c_as = self.delta_ang_switch(pair_in).unflatten(-1, (FACTORS, self.n_ang_dirs))
        dw_ang = 0.5 * (d_weights[..., 1] + d_weights[..., 2])
        domega_delta = (
            torch.einsum('bijf,bijfl,bijlc->bjc', w_trans_ang, c_at, delta_ang_dirs)
            + torch.einsum('bijf,bijfl,bijlc->bjc', dw_ang, c_as, ang_dirs)
        )
        return dv_delta, domega_delta

    def rollout_mc(self, d, facts, action, reset, ref_slot, keep=None, soft=0.0):
        x, roles = d['x'], d['role']
        b, m_br, n = action.shape[:3]
        x0 = tile(x, m_br)
        reset_flat = reset.flatten(0, 1)
        # Ensure initial pose sits cleanly on SO(3) (handles reset rotation if any)
        pose_raw = x0 + reset_flat
        e1_0, e2_0, _ = pose_frame(pose_raw)
        pose = torch.cat([pose_raw[..., :3], e1_0, e2_0], dim=-1)

        parts_tile = tile(d['parts'], m_br)
        pmask_tile = tile(d['part_mask'], m_br)
        roles_tile = tile(roles, m_br)
        cmd = action.flatten(0, 1)
        mask = tile(pairmask(roles), m_br)
        omit = torch.ones_like(mask) if keep is None else keep.flatten(0, 1)

        # 4-hop intervened-state SupportLayoutGNN at t=0 with explicit edge_mask = mask * omit
        has_reset = bool((reset_flat[..., :3].abs().max() > 1e-6).item()) if reset_flat.numel() else False
        if has_reset or (keep is not None):
            lay, g_vec = self.layout(pose, roles_tile, parts_tile, pmask_tile, edge_mask=mask * omit)
        else:
            lay0, g_vec0 = self.layout(x, roles, d['parts'], d['part_mask'])
            lay, g_vec = tile(lay0, m_br), tile(g_vec0, m_br)

        m_tile = tile(facts['m'], m_br)
        u_tile = tile(facts['u'], m_br)
        mu_node = torch.cat([m_tile, u_tile], dim=-1)
        mu_pair = pairs(mu_node)
        mu_factor = mu_node[:, :, None].expand(-1, -1, FACTORS, -1)
        fact_disp = tile(d['fact'][:, -1] - d['fact'][:, 0], m_br)
        geom14 = torch.cat([parts_tile.flatten(-2), pmask_tile], dim=-1)
        body = self.node(torch.cat([
            safe_pose_input(pose, True), fact_disp, roles_tile, geom14, mu_node, lay,
        ], dim=-1))

        prior_feat = torch.tanh(tile(facts['graph'], m_br) / 3.0)
        ongoing = cmd[..., 0] * (reset_flat[..., :3].norm(dim=-1) < 1e-6).to(cmd)
        w1 = x0[..., :3] + cmd[..., 1:4]
        w2 = x0[..., :3] + cmd[..., 4:7]

        pose_init_in = safe_pose_input(pose, True)
        state = torch.stack([f(torch.cat([body, q], dim=-1))
                             for f, q in zip(self.factor, pose_init_in.split(3, dim=-1))], dim=-2)
        state = self.state_norm(state)
        message = torch.zeros_like(state)

        # Initialize true 3D linear velocity & exact SO(3) Lie-log angular velocity from observed factual tail
        not_same = (1.0 - d['same'][:, None, None])
        dt_last = d['widths'][:, -1, None, None].clamp_min(1e-3)
        obs_lin = ((d['fact'][:, -1, :, :3] - d['fact'][:, -2, :, :3]) / dt_last) * not_same
        obs_ang = (so3_log_frames(d['fact'][:, -2], d['fact'][:, -1]) / dt_last) * not_same
        lin_vel = tile(obs_lin, m_br)                   # (BM, N, 3)
        ang_vel = tile(obs_ang, m_br).clamp(-8.0, 8.0)  # (BM, N, 3)

        widths = d['native_widths']                     # (B, T_n)
        nominal = d['nominal_widths']
        total_t = widths.sum(1, keepdim=True).clamp_min(1e-4)
        tau_nodes = F.pad(widths.cumsum(1), (1, 0))     # (B, T_n + 1)

        # Build substep schedule purely from scalar dt (100% domain-agnostic!)
        sub_counts = []
        sub_taus = [tau_nodes[:, 0:1]]
        for step_idx in range(widths.size(1)):
            dt_max = float(widths[:, step_idx].max().item())
            if self.use_substep:
                n_sub = 3 if dt_max > 4.0 else 2
            else:
                n_sub = 1
            sub_counts.append(n_sub)
            t_start = tau_nodes[:, step_idx:step_idx + 1]
            t_end = tau_nodes[:, step_idx + 1:step_idx + 2]
            for s_i in range(1, n_sub + 1):
                sub_taus.append(t_start + (s_i / n_sub) * (t_end - t_start))
        sub_tau_all = torch.cat(sub_taus, dim=1)        # (B, M_sub + 1)

        if self.use_exo:
            v_fact_sub, w_fact_sub = interpolate_factual_spline(d['fact'], d['widths'], sub_tau_all)
            same_tile = tile(d['same'], m_br)[:, None]
            reset_norm = reset_flat[..., :3].norm(dim=-1)
            is_non_ref = torch.ones((b, m_br), device=x.device, dtype=x.dtype)
            is_non_ref[:, ref_slot] = 0.0
            is_non_ref = is_non_ref.flatten(0, 1)[:, None]
            has_omit_node = ((1.0 - omit) * mask).sum(dim=-2).clamp(0.0, 1.0)
        else:
            v_fact_sub, w_fact_sub = None, None

        carry = torch.zeros_like(prior_feat)
        outputs = []
        sub_cursor = 0

        for step_idx in range(widths.size(1)):
            n_sub = sub_counts[step_idx]
            dt_step = widths[:, step_idx]
            parent_step = nominal[:, step_idx]
            t_step_start = tau_nodes[:, step_idx]
            step_logits, step_conducts, step_persists, step_strengths = [], [], [], []

            for s_i in range(n_sub):
                dt_raw = dt_step / n_sub
                t_sub_end = t_step_start + ((s_i + 1) / n_sub) * dt_step
                elapsed_sub = (t_sub_end / total_t[:, 0]).clamp(0.0, 1.0)
                t_clk = torch.stack([torch.log1p((parent_step / n_sub) / 8.0), elapsed_sub], dim=-1)
                time = tile(t_clk, m_br)[:, None].expand(-1, n, -1)
                dt = tile(dt_raw, m_br)[:, None, None]
                parent = tile(parent_step, m_br)[:, None, None]
                fraction = (dt / parent).clamp(0.0, 1.0)

                s_prog = time[..., 1:2]
                s1 = (2.0 * s_prog).clamp(0.0, 1.0)
                s2 = (2.0 * s_prog - 1.0).clamp(0.0, 1.0)
                target = x0[..., :3] + s1 * (w1 - x0[..., :3]) + s2 * (w2 - w1)
                cmd_err = ongoing[..., None] * (target - pose[..., :3])

                source = self.action(torch.cat([cmd, cmd_err, time], dim=-1)).unflatten(-1, (FACTORS, self.width))
                state = self.state_norm(state + cmd[..., 0, None, None] * source * fraction[..., None])

                pose_in = safe_pose_input(pose, True)
                node_time = time[:, :, None].expand(-1, -1, FACTORS, -1)

                # Free translational motion (factor 0) + exact SO(3) free rotational motion (factors 1 & 2 mean)
                kp = F.softplus(self.cmd_gain(torch.cat([state[:, :, 0], mu_node, time], dim=-1)))
                ret_lin = self.retention[0](torch.cat([state[:, :, 0], mu_node, time], dim=-1)).sigmoid()
                ret_lin = ret_lin.clamp(1e-4, 1.0 - 1e-4).pow(dt)
                free_lin_acc = self.propose[0](torch.cat([
                    state[:, :, 0], pose_in[..., :3], lin_vel, cmd_err, mu_node, time,
                ], dim=-1))
                v_curr = (ret_lin * lin_vel + dt * free_lin_acc + ongoing[..., None] * kp * cmd_err).clamp(-50.0, 50.0)

                rot_state = 0.5 * (state[:, :, 1] + state[:, :, 2])
                ret_ang = self.ang_retention(torch.cat([rot_state, mu_node, time], dim=-1)).sigmoid()
                ret_ang = ret_ang.clamp(1e-4, 1.0 - 1e-4).pow(dt)
                # Strictly SO(2)/SO(3)-equivariant principal-axis body-frame angular damping + gravity-tilt torque
                e1_p, e2_p, e3_p = pose_frame(pose)
                R_p = torch.stack([e1_p, e2_p, e3_p], dim=-2)
                w_loc = torch.einsum('biad,bid->bia', R_p, ang_vel)
                z_loc = R_p[..., 2]  # world +z expressed in body frame: strictly SO(2)-invariant tilt!
                free_ang_loc = self.ang_propose(torch.cat([
                    rot_state, w_loc, z_loc, mu_node, time,
                ], dim=-1))
                w_loc_next = ret_ang * w_loc + dt * free_ang_loc
                w_curr = torch.einsum('bia,biad->bid', w_loc_next, R_p).clamp(-10.0, 10.0)

                proposed = integrate_se3(pose, v_curr, w_curr, dt)
                alpha_hop = (fraction / self.hops)[..., None]
                last_dw_in = None

                for _ in range(self.hops):
                    prop_in = safe_pose_input(proposed, True)
                    e1_c, e2_c, e3_c = pose_frame(proposed)
                    R_c = torch.stack([e1_c, e2_c, e3_c], dim=-2)
                    v_loc_c = torch.einsum('biad,bid->bia', R_c, v_curr)
                    w_loc_c = torch.einsum('biad,bid->bia', R_c, w_curr)
                    fa_loc_c = torch.einsum('biad,bid->bia', R_c, free_lin_acc)
                    end = self.endpoint_se3(torch.cat([
                        state.flatten(-2), message.flatten(-2), prop_in,
                        v_loc_c, w_loc_c, fa_loc_c, free_ang_loc, mu_node, lay,
                    ], dim=-1))

                    (weights, logit_h, conduct_h, persist_h, strength_h,
                     pgeom, frames, sat_vecs, kin_vecs) = self.interaction_se3(
                        end, proposed, v_curr, w_curr, g_vec, parts_tile, pmask_tile,
                        prior_feat, mu_pair, time[:, 0], mask, omit, soft
                    )
                    vt_hat, fric_tau = kin_vecs

                    base_msg = torch.einsum('bijfg,bifh->bjgh', weights, self.message(state))
                    n_i, n_j, r_i, r_j, tau_i, tau_j = sat_vecs
                    base_dirs = self._base_directions(pose, proposed, F.pad(v_curr, (0, 6)), frames, g_vec)
                    r_j_unit = r_j / (1.0 + r_j.norm(dim=-1, keepdim=True))
                    lin_dirs = torch.cat([
                        base_dirs, n_i.unsqueeze(-2), n_j.unsqueeze(-2),
                        r_j_unit.unsqueeze(-2), vt_hat.unsqueeze(-2),
                    ], dim=-2)  # 18D
                    ang_dirs = self._ang_directions_se3(proposed, v_curr, w_curr, frames, sat_vecs, fric_tau)  # 10D

                    dv_vec, pair_in = self.vector_message(end, lin_dirs, pgeom, mu_pair, time, weights)
                    ang_coef = self.ang_vector(pair_in).unflatten(-1, (FACTORS, self.n_ang_dirs))
                    w_ang = 0.5 * (weights[..., 1] + weights[..., 2])
                    domega = torch.einsum('bijf,bijfl,bijlc->bjc', w_ang, ang_coef, ang_dirs)

                    if self.use_delta_prop or self.use_exo:
                        w_b = weights.unflatten(0, (b, m_br))
                        w_ref = w_b[:, ref_slot:ref_slot + 1].expand_as(w_b).flatten(0, 1)
                        d_weights = (weights - w_ref) * omit[..., None, None]
                        last_dw_in = d_weights.abs().sum(dim=(-1, -2)).sum(dim=-2)

                    if self.use_delta_prop:
                        st_b = state.unflatten(0, (b, m_br))
                        st_ref = st_b[:, ref_slot:ref_slot + 1].expand_as(st_b).flatten(0, 1)
                        d_state = state - st_ref

                        po_b = proposed.unflatten(0, (b, m_br))
                        d_pose = (po_b - po_b[:, ref_slot:ref_slot + 1]).flatten(0, 1)

                        ve_b = v_curr.unflatten(0, (b, m_br))
                        d_lin_vel = (ve_b - ve_b[:, ref_slot:ref_slot + 1]).flatten(0, 1)

                        we_b = w_curr.unflatten(0, (b, m_br))
                        d_ang_vel = (we_b - we_b[:, ref_slot:ref_slot + 1]).flatten(0, 1)

                        delta_msg = (
                            torch.einsum('bijfg,bifh->bjgh', weights, self.msg_delta(d_state))
                            + torch.einsum('bijfg,bifh->bjgh', d_weights, self.msg_switch(st_ref))
                        )
                        delta_dv, delta_domega = self.delta_messages_se3(
                            end, pair_in, lin_dirs, ang_dirs, frames, g_vec, sat_vecs, kin_vecs,
                            d_pose, d_lin_vel, d_ang_vel, d_state, weights, d_weights, pgeom, mu_pair, time,
                        )
                        message = base_msg + delta_msg
                        dv_vec = dv_vec + delta_dv
                        domega = domega + delta_domega
                    else:
                        message = base_msg

                    rec_in = torch.cat([message, mu_factor, node_time], dim=-1).flatten(0, 2)
                    h_cand = self.recurrent(rec_in, state.flatten(0, 2)).unflatten(0, state.shape[:3])
                    state = self.state_norm((1.0 - alpha_hop) * state + alpha_hop * h_cand)

                    # Equivariant local-frame linear & angular response
                    dv_resp_loc = self.response[0](torch.cat([
                        state[:, :, 0], message[:, :, 0], mu_node, time,
                    ], dim=-1))
                    dw_resp_loc = self.ang_response(torch.cat([
                        0.5 * (state[:, :, 1] + state[:, :, 2]),
                        0.5 * (message[:, :, 1] + message[:, :, 2]),
                        mu_node, time,
                    ], dim=-1))
                    dv_resp = torch.einsum('bia,biad->bid', dv_resp_loc, R_c)
                    dw_resp = torch.einsum('bia,biad->bid', dw_resp_loc, R_c)

                    v_curr = (v_curr + (dv_vec + dv_resp) / self.hops).clamp(-50.0, 50.0)
                    w_curr = (w_curr + (domega + dw_resp) / self.hops).clamp(-10.0, 10.0)
                    proposed = integrate_se3(pose, v_curr, w_curr, dt)

                    step_logits.append(logit_h)
                    step_conducts.append(conduct_h)
                    step_persists.append(persist_h)
                    step_strengths.append(strength_h)

                # Quadratic-exact spline + Lie-log Pearl exogenous abduction (strictly same==1 & non-ref!)
                if self.use_exo:
                    v_ref_b = v_curr.unflatten(0, (b, m_br))[:, ref_slot:ref_slot + 1].detach()
                    w_ref_b = w_curr.unflatten(0, (b, m_br))[:, ref_slot:ref_slot + 1].detach()
                    p_ref_b = proposed.unflatten(0, (b, m_br))[:, ref_slot:ref_slot + 1].detach()
                    v_ref_t = v_ref_b.expand(b, m_br, n, 3).flatten(0, 1)
                    w_ref_t = w_ref_b.expand(b, m_br, n, 3).flatten(0, 1)
                    p_ref_t = p_ref_b.expand(b, m_br, n, 9).flatten(0, 1)

                    vf_t = tile(v_fact_sub[:, sub_cursor], m_br)
                    wf_t = tile(w_fact_sub[:, sub_cursor], m_br)
                    e_lin = (vf_t - v_ref_t).clamp(-15.0, 15.0)
                    e_ang = (wf_t - w_ref_t).clamp(-6.0, 6.0)

                    dp_div = (proposed[..., :3] - p_ref_t[..., :3]).norm(dim=-1)
                    dv_div = (v_curr - v_ref_t).norm(dim=-1)
                    dw_div = last_dw_in if last_dw_in is not None else torch.zeros_like(dp_div)
                    div_feat = torch.stack([dp_div, dv_div, dw_div, reset_norm, has_omit_node], dim=-1)
                    gate_logits = self.exo_gate(torch.cat([div_feat, mu_node], dim=-1))
                    decay_rate = F.softplus(self.exo_log_decay)
                    div_mag = dp_div + 0.5 * dv_div + 0.5 * dw_div + 2.0 * reset_norm + 3.0 * has_omit_node
                    env = torch.exp(-decay_rate * div_mag)[..., None] * (same_tile * is_non_ref)[..., None]
                    g_pos = gate_logits[..., 0:1].sigmoid() * env
                    g_rot = gate_logits[..., 1:2].sigmoid() * env
                    v_curr = (v_curr + g_pos * e_lin).clamp(-50.0, 50.0)
                    w_curr = (w_curr + g_rot * e_ang).clamp(-10.0, 10.0)
                    proposed = integrate_se3(pose, v_curr, w_curr, dt)

                pose = proposed
                lin_vel = v_curr
                ang_vel = w_curr
                sub_cursor += 1

            logit = torch.stack(step_logits, dim=0).amax(dim=0)
            conduct = torch.stack(step_conducts, dim=0).amax(dim=0)
            persist_p = torch.stack(step_persists, dim=0).amax(dim=0)
            magnitude = torch.stack(step_strengths, dim=0).amax(dim=0)

            dt_full = tile(dt_step, m_br)[:, None, None]
            decay = (persist_p.clamp(1e-4, 1.0 - 1e-4)).pow(dt_full)
            present_edge = logit.sigmoid() * conduct * mask * omit
            carry = torch.maximum(carry * decay, present_edge)
            causal = torch.logit(carry.clamp(1e-4, 1.0 - 1e-4))

            movable = tile(roles[..., 0], m_br)
            summary = pool(state.flatten(-2), movable)
            mov_pose = pool(safe_pose_input(pose, True), movable)
            goal = tile(safe_pose_input(d['goal'], True), m_br)
            rew_feat = self.reward(torch.cat([summary, mov_pose, goal], dim=-1))
            rew = self.reward_mean(rew_feat)[..., 0]
            outputs.append((pose, logit, causal, magnitude, rew, state, rew_feat))

        poses, logits, causals, strengths, rewards, states, rew_feats = [
            torch.stack(item, dim=1).unflatten(0, (b, m_br)) for item in zip(*outputs)
        ]
        return dict(pose=poses, edge=logits, causal=causals, strength=strengths,
                    reward=rewards, state=states, reward_feature=rew_feats)
