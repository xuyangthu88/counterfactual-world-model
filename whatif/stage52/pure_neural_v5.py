"""Stage 52 Pure-Neural Unified 13-Domain Causal World Model (`PureNeuralSCMWhatIfV5`).

100% pure-neural, zero domain-specific tricks, zero hardcoded physics, zero `fa == 0` rules.
Builds directly on `PureNeuralSCMWhatIfV4` with TWO clean, strictly general upgrades targeting
Stage 51's honest gap on `TwoRoom` hidden-angle extrapolation while preserving multi-body contact
dominance:
  1. **General Self-Supervised Inverse-Dynamics Consistency Head on `z_op` (`inv_act_head`)**:
     Predicts applied 7D action `a_hat = MLP(symlog(x_start), symlog(y_end - x_start), z_op, attr)`
     across ALL active factual & counterfactual transitions, directly forcing `z_op` to invert
     hidden actuator/dynamics transforms (friction, mass, hidden deflection angle theta_R) without
     any benchmark-specific rules!
  2. **Cumulative Macro-Step Displacement Cue (`true_prev - x_start`) in `z_op_step`**:
     Lets the closed-loop bilinear encoder read curved / cross-zone trajectories within a single
     macro-step cleanly.
  3. **Zero Dead Parameters + Bit-Exact Caching**:
     Maintains `0.00e+00` numerical identity between `abduct_cached`+`rollout_from_cache` and
     `forward()`, clean `RecurrentZMemory`, and frontier-aware `NeuralExoGate`.
"""
import torch
import torch.nn as nn

from whatif.mechanism.model import U, pool
from whatif.neural_scm.model import extract_generic, mlp, symlog
from whatif.stage51.pure_neural_v4 import PureNeuralSCMWhatIfV4


class PureNeuralSCMWhatIfV5(PureNeuralSCMWhatIfV4):
    """Stage 52 Pure-Neural Directed Causal World Model with General Inverse-Dynamics `z_op` Supervision."""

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
            hops=hops,
            width=width,
            feature=feature,
            edge_dim=edge_dim,
            rank=rank,
            layout_layers=layout_layers,
            dropout=dropout,
            gate_threshold=gate_threshold,
            z_op_dim=z_op_dim,
            exo_mode=exo_mode,
            use_recurrent_mem=use_recurrent_mem,
        )
        # Upgrade z_op_step input with cumulative macro-step displacement `true_prev - x_start` (+state_dim)
        z_in_v5 = action_dim + 5 * state_dim + 2 * (self.act_c * pos_dim) + attr_dim + 1
        self.z_op_step = mlp(z_in_v5, feature // 2, feature // 2, dropout)

        # General self-supervised inverse-dynamics head: predicts action from (x_start, y_end - x_start, z_op, attr)
        # Directly forces z_op to invert hidden dynamics transforms (deflection angles, friction, mass) across ALL 13 domains!
        self.inv_act_head = mlp(2 * state_dim + self.z_op_dim + attr_dim, action_dim, 128, dropout)

    def _abduct_single_transition(self, g, d, soft=0.0):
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
        cum_dx = (true_prev - g['fact'][:, 0:1]).clamp(-10.0, 10.0)
        pred_dx = (pred_fact0 - pred_prev).clamp(-10.0, 10.0)
        eps_x = (true_next - pred_fact0).clamp(-10.0, 10.0)
        dt = d['widths'][:, :, None, None].clamp_min(1e-3)
        eps_v = ((true_dx - pred_dx) / dt).clamp(-20.0, 20.0)
        dt_log = torch.log1p(d['widths'][:, :, None, None] / 8.0).expand(b, pred_fact0.size(1), n, 1)

        cl_feat = self.abduction.cl_step(torch.cat([
            base['enc'], symlog(eps_x), symlog(eps_v), symlog(true_dx), dt_log,
        ], dim=-1))
        h_att = (cl_feat * self.abduction.cl_att(cl_feat).softmax(dim=1)).sum(dim=1)

        t_steps = pred_fact0.size(1)
        fa_tile = g['fa'][:, None].expand(b, t_steps, n, -1)
        u6 = fa_tile[..., 1:1 + self.act_c]
        u_hat = u6 / (u6.norm(dim=-1, keepdim=True) + 0.1)
        c_true = torch.einsum('btni,btnj->btnij', u_hat, symlog(true_dx[..., :3])).flatten(-2)
        c_err = torch.einsum('btni,btnj->btnij', u_hat, symlog(eps_x[..., :3])).flatten(-2)
        attr_tile = g['attr'][:, None].expand(b, t_steps, n, -1)

        z_feat = self.z_op_step(torch.cat([
            fa_tile, symlog(true_prev), symlog(cum_dx), symlog(true_dx), symlog(pred_dx), symlog(eps_x),
            c_true, c_err, attr_tile, dt_log,
        ], dim=-1))
        hz_att = (z_feat * self.z_op_att(z_feat).softmax(dim=1)).sum(dim=1)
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

    def predict_inverse_action(self, x_start, y_end, z_op, attr, valid):
        """Predict applied action `a_hat` from `(x_start, y_end - x_start, z_op, attr)`."""
        if x_start.ndim == 4:
            b, k, n, _ = x_start.shape
            z_e = z_op[:, None].expand(b, k, n, -1)
            a_e = attr[:, None].expand(b, k, n, -1)
            v_e = valid[:, None, :, None]
        else:
            z_e, a_e, v_e = z_op, attr, valid[..., None]
        inp = torch.cat([symlog(x_start), symlog(y_end - x_start), z_e, a_e], dim=-1)
        return self.inv_act_head(inp) * v_e

    def forward(self, d, soft=0.0, detach_dist=True, return_fact_rollout=False, return_round_trip=False, prev_mem=None):
        out = super().forward(
            d, soft=soft, detach_dist=detach_dist,
            return_fact_rollout=return_fact_rollout,
            return_round_trip=return_round_trip,
            prev_mem=prev_mem,
        )
        g = extract_generic(d, self.attr_dim)
        # Predict inverse action on both counterfactual rollout endpoints AND factual transition!
        x_init = g['x'][:, None] + g['reset']
        out['inv_a_cf'] = self.predict_inverse_action(x_init, out['pose'][:, :, -1], out['z_op'], g['attr'], g['valid'])
        out['inv_a_fact'] = self.predict_inverse_action(g['fact'][:, 0], g['fact'][:, -1], out['z_op'], g['attr'], g['valid'])
        return out
