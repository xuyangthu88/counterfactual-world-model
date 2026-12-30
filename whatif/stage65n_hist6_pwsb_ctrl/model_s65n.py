"""Stage 65n Version-Isolated World Model & Loss Extensions (`model_s65n.py`).

Cleanly extends Stage 65m's `WhatIfS65M` (WITHOUT modifying `whatif/stage65m_seven/`) to support:
  1. `allow_kin_to_passive: bool = False` (Item 1a user-authorized ablation):
       - When `False` (default): 100% identical to `WhatIfS65M` (`M_kin` strictly `{PROPRIO, EE} <-> {PROPRIO, EE}`,
         `M_kin * M_contact == 0`, `M_kin[:, is_obj, :] == 0`, `d_kin` & `h_k` masked by `is_actuated`).
       - When `True`: Removes forced graph isolation between `M_kin` and `M_contact` by allowing directed
         kinematic edges `{PROPRIO, EE} -> OBJ` in `M_kin`, enabling `d_kin` and `h_k` updates on passive `OBJ`
         nodes (`kin_tgt_mask = (is_actuated + is_obj).clamp(0, 1)`). Returns separate `e_prob_contact`,
         `e_prob_kin`, and union `e_prob = 1 - (1 - ep_c) * (1 - ep_k)` in `[0, 1]`. Sparsity regularizer `l_sparse`
         strictly applies to `e_prob_contact` (`M_contact`), leaving `M_kin` unchoked (matching Stage 60-65m!).
  2. Explicit independent `z_kin_dim` (Item 1b ablation: `z_kin_dim=8`, keeping `z_con_dim=24`) cleanly wired to
     `z_kin_head`, `ee_self_hid`, `proprio_self_hid`, and `kin_edge_enc`.
  3. Full support for `hist_steps=6` + `use_pwsb=True` (`z_con_dim=8`) with BOTH:
       - `E2a`: `use_graph_hist_abd=False, use_actor_graph_hist=False, use_substep_act_seq=False` (`hist6 + PWSB`),
       - `E2b`: `use_graph_hist_abd=True, use_actor_graph_hist=True, use_substep_act_seq=True`
         (`actor-aware + ordered5actions + hist6 + PWSB`),
     using exact deduplicated same-episode causal prefixes (`pwsb_dedup_w2` over 6 real transitions) and
     strictly unfrozen dynamic contact graphs (`prior_g` recomputed dynamically & live `edge_gate`).
"""
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from whatif.stage57.official_envs_s57 import (
    ACT_DIM_NODE_S57,
    BLOCK_STEPS_S57,
    N_SLOTS_S57,
    PROPRIO_DIM_S57,
    ROLE_DIM_S57,
    STATE_DIM_S57,
)
from whatif.stage57.whatif_v8_s57 import extract_attr_s57, ortho_rot6, rot6_to_mat, symlog
from whatif.stage60.whatif_v84_s60 import _robust_sq_vec, build_kinematic_and_contact_masks_s60
from whatif.stage65h_combo.combo_b1_s65h import B1_COMBO_CFG_S65H
from whatif.stage65m_seven.model_abduct_pwsb_s65m import (
    WhatIfS65M,
    _dom_weighted_mean,
    compute_cross_branch_abduct_loss_s65m,
)


def build_cfg_s65n(**overrides) -> dict:
    """Start from exact `B1_COMBO_CFG_S65H` base with explicit Stage 65n ablation flags."""
    cfg = dict(B1_COMBO_CFG_S65H)
    cfg.setdefault('hist_steps', 6)
    cfg.setdefault('use_graph_hist_abd', True)
    cfg.setdefault('use_actor_graph_hist', True)
    cfg.setdefault('use_substep_act_seq', True)
    cfg.setdefault('use_pwsb', False)
    cfg.setdefault('z_kin_dim', int(cfg.get('z_phys_dim', 24)))
    cfg.setdefault('z_con_dim', int(cfg.get('z_phys_dim', 24)))
    cfg.setdefault('pwsb_prec_max', 10.0)
    cfg.setdefault('allow_kin_to_passive', False)
    cfg.update(overrides)
    # Keep `z_phys_dim` synced to `z_kin_dim` for parent `WhatIfS65M.__init__` compatibility
    cfg['z_phys_dim'] = int(cfg['z_kin_dim'])
    return cfg


def build_masks_s65n(role: torch.Tensor, allow_kin_to_passive: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build `(m_kin, m_contact)` with optional user-authorized removal of forced `kin -> passive` isolation.

    Indexing convention (matching `WhatIfS60/65/65m`): dim 1 = target `i`, dim 2 = source `j`.
      - When `allow_kin_to_passive=False`: identical to `build_kinematic_and_contact_masks_s60`.
      - When `allow_kin_to_passive=True`: `m_kin` allows `(EE | PROPRIO) -> (EE | PROPRIO | OBJ)` (non-self),
        removing the forced graph isolation so `kin` can emit directed edges directly to passive `OBJ` nodes!
    """
    m_kin, m_contact = build_kinematic_and_contact_masks_s60(role)
    if not allow_kin_to_passive:
        return m_kin, m_contact
    is_obj = (role[..., 0] > 0.5)
    is_ee = (role[..., 1] > 0.5)
    is_pro = (role[..., 3] > 0.5)
    n = role.size(1)
    not_self = (~torch.eye(n, dtype=torch.bool, device=role.device)).unsqueeze(0)
    is_rob = is_ee | is_pro
    m_kin_to_obj = (is_obj[:, :, None] & is_rob[:, None, :] & not_self).float()
    m_kin_relaxed = (m_kin + m_kin_to_obj).clamp(0.0, 1.0)
    return m_kin_relaxed, m_contact


class WhatIfS65N(WhatIfS65M):
    """Stage 65n Causal Counterfactual World Model cleanly extending `WhatIfS65M` with:
      - `allow_kin_to_passive` (Item 1a: optional removal of forced `M_kin` / `M_contact` isolation),
      - Explicit independent `z_kin_dim` (Item 1b: 8D `z_kin` while keeping 24D `z_con`),
      - Exact `hist_steps=6` + `use_pwsb=True` compatibility (Items 2a & 2b),
      - Separate contact-gate (`e_prob_contact`) vs kinematic-gate (`e_prob_kin`) vs union (`e_prob`) telemetry.
    """

    def __init__(
        self,
        z_kin_dim: Optional[int] = None,
        allow_kin_to_passive: bool = False,
        **kwargs,
    ):
        if z_kin_dim is not None:
            kwargs['z_phys_dim'] = int(z_kin_dim)
        super().__init__(**kwargs)
        self.allow_kin_to_passive = bool(allow_kin_to_passive)

    def abduct_cached(
        self,
        ent_hist: torch.Tensor,
        pro_hist: torch.Tensor,
        act_hist_node: torch.Tensor,
        attr: torch.Tensor,
        valid: torch.Tensor,
        dom_id: torch.Tensor,
        prev_mem=None,
        hist_valid: Optional[torch.Tensor] = None,
        prev_pwsb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        pwsb_step_weights: Optional[torch.Tensor] = None,
    ) -> dict:
        cache = super().abduct_cached(
            ent_hist, pro_hist, act_hist_node, attr, valid, dom_id,
            prev_mem=prev_mem, hist_valid=hist_valid,
            prev_pwsb=prev_pwsb, pwsb_step_weights=pwsb_step_weights,
        )
        if self.allow_kin_to_passive:
            role = attr[..., :ROLE_DIM_S57]
            m_kin, m_contact = build_masks_s65n(role, allow_kin_to_passive=True)
            cache['m_kin'] = m_kin
            cache['m_contact'] = m_contact
        return cache

    def _one_substep_s65n(
        self,
        x_cur, pro_n, h_k, h_c, v_carry, a_s, a_ps, a_mag_bn,
        attr_u, valid, de_bn, sc_ctrl_bn, sc_dyn_bn, sc_node_bn,
        is_obj, is_ee, is_pro, movable, is_actuated, has_pro_slot,
        m_kin, m_contact, prior_g,
        ri, rj, is_pro_j, de_ij, zi_k, zj_k, zi_c, zj_c, z_kin, z_con,
        gate_soft_t,
    ):
        bk, n, _ = x_cur.shape
        dt_sub = 1.0 / float(self.n_substeps)
        dt_h_kin = 0.35
        dt_h_con = 0.22
        sclip = 16.0

        p_before = x_cur[..., 0:3]
        R_before = rot6_to_mat(ortho_rot6(x_cur[..., 3:9]))
        g_loc_self = R_before[..., 2, :]
        da_s = a_s - a_ps

        x_ee_feat = self._x_state_feat(x_cur, is_obj)
        vc_feat = torch.cat([v_carry.clamp(-10.0, 10.0), symlog(v_carry)], dim=-1) if self.use_dual_clamp_symlog else symlog(v_carry)
        act_ee_feat = torch.cat([a_s, a_ps, da_s], dim=-1) if self.use_action_triplet else a_s
        ee_in = torch.cat([x_ee_feat, vc_feat, g_loc_self, act_ee_feat, attr_u, h_k, z_kin, de_bn], dim=-1)
        h_ee_s = self.ee_self_hid(ee_in)
        d_ee_s = (sclip * sc_ctrl_bn) * torch.tanh(self.ee_self_delta(h_ee_s) / sclip) * is_ee
        ret_ee_v = torch.sigmoid(self.ee_vel_damp(h_ee_s)) if self.use_vel_damp_heads else torch.ones((bk, n, 6), device=x_cur.device, dtype=x_cur.dtype)
        h_k = (h_k + dt_h_kin * h_ee_s * is_ee) * valid.unsqueeze(-1)

        cf_obj = self._con_state_feat(x_cur, v_carry, is_obj)
        h_obj_s = self.obj_self_hid(torch.cat([cf_obj, attr_u, h_c, z_con, de_bn], dim=-1))
        if self.training and self.contact_dropout > 0.0:
            h_obj_s = F.dropout(h_obj_s, p=0.5 * self.contact_dropout, training=True)
        ret_obj_v = torch.sigmoid(self.obj_vel_damp(h_obj_s)) if self.use_vel_damp_heads else torch.ones((bk, n, 6), device=x_cur.device, dtype=x_cur.dtype)
        h_c = (h_c + dt_h_con * h_obj_s * is_obj) * valid.unsqueeze(-1)

        d_obj_s = (sclip * sc_dyn_bn) * torch.tanh(self.obj_self_delta_world(h_obj_s) / sclip) * is_obj
        p_prop = p_before + dt_sub * (is_ee * d_ee_s[..., 0:3] + is_obj * d_obj_s[..., 0:3])
        r6_prop = x_cur[..., 3:9] + dt_sub * (is_ee * d_ee_s[..., 3:9] + is_obj * d_obj_s[..., 3:9])
        v_lin_ret = is_obj * (ret_obj_v[..., 0:3] * x_cur[..., 9:12]) + is_ee * (ret_ee_v[..., 0:3] * x_cur[..., 9:12]) + (1.0 - movable) * x_cur[..., 9:12]
        v_ang_ret = is_obj * (ret_obj_v[..., 3:6] * x_cur[..., 12:15]) + is_ee * (ret_ee_v[..., 3:6] * x_cur[..., 12:15]) + (1.0 - movable) * x_cur[..., 12:15]
        v_lin = v_lin_ret + dt_sub * (is_ee * d_ee_s[..., 9:12] + is_obj * d_obj_s[..., 9:12])
        v_ang = v_ang_ret + dt_sub * (is_ee * d_ee_s[..., 12:15] + is_obj * d_obj_s[..., 12:15])
        aux_prop = x_cur[..., 15:18] + dt_sub * (is_ee * d_ee_s[..., 15:18] + is_obj * d_obj_s[..., 15:18])
        x_cur = torch.cat([p_prop, r6_prop, v_lin, v_ang, aux_prop], dim=-1) * movable + x_cur * (1.0 - movable)

        act_pro_feat = torch.cat([a_s[:, 6], a_ps[:, 6], da_s[:, 6]], dim=-1) if self.use_action_triplet else a_s[:, 6]
        pro_in = torch.cat([pro_n.clamp(-10.0, 10.0), act_pro_feat, h_k[:, 6], z_kin[:, 6], de_bn[:, 6]], dim=-1)
        hp_self = self.proprio_self_hid(pro_in)
        ret_pro = torch.sigmoid(self.proprio_ret(hp_self)) if self.use_vel_damp_heads else torch.ones_like(pro_n)
        pro_next = ret_pro * pro_n + self.proprio_self_delta(hp_self) * dt_sub
        pro_n = (pro_next * has_pro_slot + pro_n * (1.0 - has_pro_slot)).clamp(-12.0, 12.0)
        h_k = (h_k + dt_h_kin * is_pro * hp_self.unsqueeze(-2)) * valid.unsqueeze(-1)

        ep_sub_acc = x_cur.new_zeros((bk, n, n))
        ep_sub_max = x_cur.new_zeros((bk, n, n))
        ep_c_sub_acc = x_cur.new_zeros((bk, n, n))
        ep_c_sub_max = x_cur.new_zeros((bk, n, n))
        ep_k_sub_acc = x_cur.new_zeros((bk, n, n))
        ep_k_sub_max = x_cur.new_zeros((bk, n, n))

        # Kinematic Subgraph `M_kin` (with optional user-authorized `kin -> passive` edges!)
        pos_k = x_cur[..., 0:3]
        v_live_k = (pos_k - p_before) / dt_sub
        rel_pk = pos_k[:, None, :, :] - pos_k[:, :, None, :]
        rel_vk = v_live_k[:, None, :, :] - v_live_k[:, :, None, :]
        rel_vck = v_carry[:, None, :, :] - v_carry[:, :, None, :]
        x_sym_k = symlog(x_cur)
        xss_k = x_sym_k[:, None, :, :].expand(bk, n, n, STATE_DIM_S57)
        xts_k = x_sym_k[:, :, None, :].expand(bk, n, n, STATE_DIM_S57)
        if self.use_dual_clamp_symlog:
            x_lin_k = x_cur.clamp(-10.0, 10.0)
            x_pair_k = [x_lin_k[:, None, :, :].expand(bk, n, n, STATE_DIM_S57),
                        x_lin_k[:, :, None, :].expand(bk, n, n, STATE_DIM_S57), xss_k, xts_k]
        else:
            x_pair_k = [xss_k, xts_k]
        as_k = a_s[:, None, :, :].expand(bk, n, n, self.step_act_dim)
        at_k = a_s[:, :, None, :].expand(bk, n, n, self.step_act_dim)
        pro_src_k = pro_n.clamp(-10.0, 10.0)[:, None, None, :].expand(bk, n, n, PROPRIO_DIM_S57) * is_pro_j
        hi_k = h_k[:, :, None, :].expand(bk, n, n, self.width)
        hj_k = h_k[:, None, :, :].expand(bk, n, n, self.width)

        kin_in = torch.cat([
            rel_pk, rel_vk, rel_vck, *x_pair_k, as_k, at_k, pro_src_k,
            hi_k, hj_k, zi_k, zj_k, ri, rj, de_ij,
        ], dim=-1)
        k_feat = self.kin_edge_enc(kin_in)
        ep_k = m_kin if self.fixed_kin_graph else (torch.sigmoid(8.0 * torch.tanh(self.kin_edge_gate(k_feat).squeeze(-1) / 8.0)) * m_kin)
        d_kin_raw = self.kin_impulse_head(torch.cat([k_feat, rel_pk, rel_vk, at_k], dim=-1))
        d_kin_ij = (sclip * sc_node_bn[:, :, None, :]) * torch.tanh(d_kin_raw / sclip) * ep_k.unsqueeze(-1)
        # CRITICAL (Item 1a): When `allow_kin_to_passive=True`, do NOT mask passive OBJ out of `d_kin` or `h_k`!
        kin_tgt_mask = (is_actuated + is_obj).clamp(0.0, 1.0) if self.allow_kin_to_passive else is_actuated
        d_kin = d_kin_ij.sum(dim=-2) * dt_sub * kin_tgt_mask
        x_cur = (x_cur + d_kin) * movable + x_cur * (1.0 - movable)
        k_agg = (k_feat * ep_k.unsqueeze(-1)).sum(dim=-2)
        pro_n = (pro_n + self.pro_msg_head(torch.cat([k_agg[:, 6], pro_n.clamp(-10.0, 10.0)], dim=-1)) * dt_sub * has_pro_slot).clamp(-12.0, 12.0)
        h_k = self.h_kin_norm(h_k + dt_h_kin * self.kin_node_upd(torch.cat([h_k, k_agg], dim=-1)) * kin_tgt_mask) * valid.unsqueeze(-1)

        # Detach EE kinematics at `M_kin -> M_contact` boundary (passive OBJ is NOT detached so `kin -> OBJ` grads flow!)
        x_for_con = is_ee * x_cur.detach() + (1.0 - is_ee) * x_cur
        p_before_con = is_ee * p_before.detach() + (1.0 - is_ee) * p_before
        v_live_ee = (x_for_con[..., 0:3] - p_before_con) / dt_sub
        d_kin_con = is_ee * (d_kin[..., 0:3].detach() / dt_sub)
        h_c_ee = self._encode_con_nodes(x_for_con, is_ee * v_live_ee + (1.0 - is_ee) * v_carry, attr_u, valid, de_bn)
        h_c = (is_obj * h_c + (1.0 - is_obj) * h_c_ee) * valid.unsqueeze(-1)

        # Contact Subgraph `M_contact` (L=2 hops)
        for _hop in range(self.n_hops):
            pos = x_for_con[..., 0:3]
            v_live = (pos - p_before_con) / dt_sub
            rel_p = pos[:, None, :, :] - pos[:, :, None, :]
            rel_v = v_live[:, None, :, :] - v_live[:, :, None, :]
            dist_sq = (rel_p * rel_p).sum(dim=-1, keepdim=True)
            dist_p = (dist_sq + 1e-6).sqrt()
            dist_v = (rel_v * rel_v).sum(dim=-1, keepdim=True).add(1e-6).sqrt()
            closing = (rel_p * rel_v).sum(dim=-1, keepdim=True) / (dist_p + 0.05)

            z_i = symlog(pos[:, :, None, 2:3].expand(bk, n, n, 1))
            z_j = symlog(pos[:, None, :, 2:3].expand(bk, n, n, 1))
            aux_src = symlog(x_for_con[:, None, :, 15:18].expand(bk, n, n, 3))
            aux_tgt = symlog(x_for_con[:, :, None, 15:18].expand(bk, n, n, 3))
            a_src_norm = a_mag_bn[:, None, :, :].expand(bk, n, n, 1)
            hi_c = h_c[:, :, None, :].expand(bk, n, n, self.con_dim)
            hj_c = h_c[:, None, :, :].expand(bk, n, n, self.con_dim)

            v_src_w = v_live[:, None, :, :].expand(bk, n, n, 3)
            v_tgt_w = v_live[:, :, None, :].expand(bk, n, n, 3)
            d_kin_w = d_kin_con[:, None, :, :].expand(bk, n, n, 3)
            r6_src_w = x_for_con[:, None, :, 3:9].expand(bk, n, n, 6)
            r6_tgt_w = x_for_con[:, :, None, 3:9].expand(bk, n, n, 6)
            vlin_src_w = symlog(x_for_con[:, None, :, 9:12].expand(bk, n, n, 3))
            vlin_tgt_w = symlog(x_for_con[:, :, None, 9:12].expand(bk, n, n, 3))
            w_src_w = x_for_con[:, None, :, 12:15].expand(bk, n, n, 3)
            w_tgt_w = x_for_con[:, :, None, 12:15].expand(bk, n, n, 3)
            rel_vc_w = v_carry[:, None, :, :] - v_carry[:, :, None, :]
            vc_src_w = v_carry[:, None, :, :].expand(bk, n, n, 3)

            e_parts = [
                rel_p, dist_p, rel_v, dist_v, closing, v_src_w, v_tgt_w, d_kin_w,
                r6_src_w, r6_tgt_w, vlin_src_w, vlin_tgt_w, w_src_w, w_tgt_w,
                rel_vc_w, vc_src_w, z_i, z_j, aux_src, aux_tgt, a_src_norm,
                hi_c, hj_c, zi_c, zj_c, ri, rj,
            ]
            if self.use_prior_graph:
                e_parts.append(prior_g.unsqueeze(-1))
            e_parts.append(de_ij)
            e_feat = self.edge_enc(torch.cat(e_parts, dim=-1))
            if self.training and self.contact_dropout > 0.0:
                e_feat = F.dropout(e_feat, p=self.contact_dropout, training=True)

            if self.simple_gate:
                g_sig = torch.sigmoid(self.edge_gate(e_feat).squeeze(-1))
                tau = self.simple_gate_thresh
                ep_c = (F.relu(g_sig - tau) / max(1e-6, 1.0 - tau)) * m_contact
            else:
                raw_c = 12.0 * torch.tanh(self.edge_gate(e_feat).squeeze(-1) / 12.0)
                g_sig = torch.sigmoid(raw_c)
                g_hard = (F.relu(g_sig - 0.015) / (1.0 - 0.015)).clamp(0.0, 1.0)
                g_raw = gate_soft_t * g_sig + (1.0 - gate_soft_t) * g_hard
                ep_c = g_raw * (g_raw > 1e-5).to(g_raw.dtype) * m_contact

            # Probabilistic union stays strictly in [0, 1] and equals exact `ep_c + ep_k` whenever `m_kin * m_contact == 0`!
            e_prob_full = (1.0 - (1.0 - ep_c) * (1.0 - ep_k)) if self.allow_kin_to_passive else (ep_c + ep_k)
            ep_sub_acc = ep_sub_acc + e_prob_full
            ep_sub_max = torch.maximum(ep_sub_max, e_prob_full)
            ep_c_sub_acc = ep_c_sub_acc + ep_c
            ep_c_sub_max = torch.maximum(ep_c_sub_max, ep_c)
            ep_k_sub_acc = ep_k_sub_acc + ep_k
            ep_k_sub_max = torch.maximum(ep_k_sub_max, ep_k)

            m_tot = self.base_msg(e_feat)
            ep_c_u = ep_c.unsqueeze(-1)
            imp_in = torch.cat([m_tot, rel_p, dist_p, rel_v, v_src_w, d_kin_w, closing], dim=-1) if self.use_imp_geom_shortcut else m_tot
            d_raw = self.edge_imp_world_head(imp_in)
            d_ij = (sclip * sc_node_bn[:, :, None, :]) * torch.tanh(d_raw / sclip) * ep_c_u
            d_sum = d_ij.sum(dim=-2) * dt_sub
            r6_next = x_cur[..., 3:9] + d_sum[..., 3:9] * is_obj
            x_cur = torch.cat([
                x_cur[..., 0:3] + d_sum[..., 0:3], r6_next, x_cur[..., 9:18] + d_sum[..., 9:18],
            ], dim=-1) * movable + x_cur * (1.0 - movable)

            x_for_con = is_ee * x_cur.detach() + (1.0 - is_ee) * x_cur
            m_agg = (m_tot * ep_c_u).sum(dim=-2)
            cf_after = self._con_state_feat(x_for_con, v_carry, is_obj)
            h_c_next = self.h_con_norm(
                h_c + dt_h_con * self.con_node_upd(torch.cat([h_c, m_agg, cf_after], dim=-1)) * is_obj
            )
            h_c = (is_obj * h_c_next + (1.0 - is_obj) * h_c) * valid.unsqueeze(-1)

        v_step = (x_cur[..., 0:3] - p_before) / dt_sub
        v_carry = ((0.55 * v_carry + 0.45 * v_step) if self.use_v_carry_ema else v_step) * movable
        return x_cur, pro_n, h_k, h_c, v_carry, ep_sub_acc, ep_sub_max, ep_c_sub_acc, ep_c_sub_max, ep_k_sub_acc, ep_k_sub_max

    def _step_one_block_s65n(
        self, x_init, pro_init, a_blk_node, a_prev_init,
        attr, valid, dom_id, h_kin, h_con, z_kin, z_con, v_carry,
        dom_emb_bn, m_kin, m_contact, prior_g, gate_soft=0.25,
    ):
        bk, n, _ = x_init.shape
        attr_u = self._attr_feat(attr)
        role = attr[..., :ROLE_DIM_S57]
        is_obj = role[..., 0:1]
        is_ee = role[..., 1:2]
        is_pro = role[..., 3:4]
        movable = (is_obj + is_ee).clamp(0.0, 1.0)
        is_actuated = (is_ee + is_pro).clamp(0.0, 1.0)
        has_pro_slot = is_pro[:, 6, 0:1]

        sc_ctrl_bn = self.scale_ctrl[dom_id][:, None, :].expand(bk, n, STATE_DIM_S57)
        sc_dyn_bn = self.scale_dyn[dom_id][:, None, :].expand(bk, n, STATE_DIM_S57)
        sc_node_bn = is_obj * sc_dyn_bn + (1.0 - is_obj) * sc_ctrl_bn

        x_cur = x_init
        pro_n = self.norm_pro(pro_init, dom_id)
        h_k = h_kin
        h_c = h_con
        a_prev_s = a_prev_init
        gate_soft_t = gate_soft if isinstance(gate_soft, torch.Tensor) else x_init.new_tensor(float(gate_soft))

        ep_accum = x_init.new_zeros((bk, n, n))
        ep_max = x_init.new_zeros((bk, n, n))
        ep_c_accum = x_init.new_zeros((bk, n, n))
        ep_c_max = x_init.new_zeros((bk, n, n))
        ep_k_accum = x_init.new_zeros((bk, n, n))
        ep_k_max = x_init.new_zeros((bk, n, n))
        ep_count = float(self.n_substeps * self.n_hops)

        ri = role[:, :, None, :].expand(bk, n, n, ROLE_DIM_S57)
        rj = role[:, None, :, :].expand(bk, n, n, ROLE_DIM_S57)
        is_pro_j = rj[..., 3:4]
        de_ij = dom_emb_bn[:, :, None, :].expand(bk, n, n, self.dom_dim)
        zi_k = z_kin[:, :, None, :].expand(bk, n, n, self.z_kin_dim)
        zj_k = z_kin[:, None, :, :].expand(bk, n, n, self.z_kin_dim)
        zi_c = z_con[:, :, None, :].expand(bk, n, n, self.z_con_dim)
        zj_c = z_con[:, None, :, :].expand(bk, n, n, self.z_con_dim)

        for sub in range(BLOCK_STEPS_S57):
            a_s = a_blk_node[:, sub]
            a_mag = a_s[..., 1:].norm(dim=-1, keepdim=True)
            (
                x_cur, pro_n, h_k, h_c, v_carry,
                ep_sa, ep_sm, epc_sa, epc_sm, epk_sa, epk_sm,
            ) = self._one_substep_s65n(
                x_cur, pro_n, h_k, h_c, v_carry, a_s, a_prev_s, a_mag,
                attr_u, valid, dom_emb_bn, sc_ctrl_bn, sc_dyn_bn, sc_node_bn,
                is_obj, is_ee, is_pro, movable, is_actuated, has_pro_slot,
                m_kin, m_contact, prior_g,
                ri, rj, is_pro_j, de_ij, zi_k, zj_k, zi_c, zj_c, z_kin, z_con,
                gate_soft_t,
            )
            ep_accum = ep_accum + ep_sa
            ep_max = torch.maximum(ep_max, ep_sm)
            ep_c_accum = ep_c_accum + epc_sa
            ep_c_max = torch.maximum(ep_c_max, epc_sm)
            ep_k_accum = ep_k_accum + epk_sa
            ep_k_max = torch.maximum(ep_k_max, epk_sm)
            a_prev_s = a_s

        r6_fin = ortho_rot6(x_cur[..., 3:9])
        cm_ctrl_bn = self.ch_mask_ctrl[dom_id][:, None, :].expand(bk, n, STATE_DIM_S57)
        cm_dyn_bn = self.ch_mask_dyn[dom_id][:, None, :].expand(bk, n, STATE_DIM_S57)
        cm_bn = is_obj * cm_dyn_bn + (1.0 - is_obj) * cm_ctrl_bn
        x_raw_fin = torch.cat([x_cur[..., 0:3], r6_fin, x_cur[..., 9:18]], dim=-1) * movable + x_cur * (1.0 - movable)
        x_cur = x_raw_fin * cm_bn + x_init * (1.0 - cm_bn)

        pro_out = self.denorm_pro(pro_n, dom_id) * has_pro_slot
        return (
            x_cur, pro_out, h_k, h_c, v_carry, a_prev_s,
            ep_accum / ep_count, ep_max,
            ep_c_accum / ep_count, ep_c_max,
            ep_k_accum / ep_count, ep_k_max,
        )

    def rollout_from_cache(
        self, x0, pro0, a_node_seq, attr, valid, dom_id, cache,
        gate_soft=0.25, gate_warmup=False, return_inv=False,
    ):
        b_sz, k_cnt, h_len = a_node_seq.shape[:3]
        bk = b_sz * k_cnt
        n = x0.shape[1]

        def _exp_b(t):
            return t[:, None].expand(b_sz, k_cnt, *t.shape[1:]).reshape(bk, *t.shape[1:])

        x_cur = _exp_b(x0)
        pro_cur = _exp_b(pro0)
        attr_bk = _exp_b(attr)
        valid_bk = _exp_b(valid)
        dom_bk = _exp_b(dom_id)
        h_k = _exp_b(cache['h_kin0'])
        h_c = _exp_b(cache['h_con0'])
        z_k = _exp_b(cache['z_kin'])
        z_c = _exp_b(cache['z_con'])
        v_carry = _exp_b(cache['v_carry0'])
        de_bn = _exp_b(cache['dom_emb_bn'])
        a_prev_s = _exp_b(cache['a_hist_last'])
        m_kin = _exp_b(cache['m_kin'])
        m_contact = _exp_b(cache['m_contact'])
        prior_g = _exp_b(cache['prior_g'])

        a_flat = a_node_seq.reshape(bk, h_len, BLOCK_STEPS_S57, n, ACT_DIM_NODE_S57)
        poses, pros, eps, ep_maxs = [], [], [], []
        ep_cs, ep_c_maxs, ep_ks, ep_k_maxs = [], [], [], []
        for hi in range(h_len):
            (
                x_cur, pro_cur, h_k, h_c, v_carry, a_prev_s,
                ep_b, epm_b, epc_b, epcm_b, epk_b, epkm_b,
            ) = self._step_one_block_s65n(
                x_cur, pro_cur, a_flat[:, hi], a_prev_s,
                attr_bk, valid_bk, dom_bk,
                h_k, h_c, z_k, z_c, v_carry, de_bn, m_kin, m_contact, prior_g,
                gate_soft=gate_soft,
            )
            poses.append(x_cur)
            pros.append(pro_cur)
            eps.append(ep_b)
            ep_maxs.append(epm_b)
            ep_cs.append(epc_b)
            ep_c_maxs.append(epcm_b)
            ep_ks.append(epk_b)
            ep_k_maxs.append(epkm_b)

        return dict(
            pose=torch.stack(poses, dim=1).unflatten(0, (b_sz, k_cnt)),
            proprio=torch.stack(pros, dim=1).unflatten(0, (b_sz, k_cnt)),
            e_prob=torch.stack(eps, dim=1).unflatten(0, (b_sz, k_cnt)),
            e_prob_max=torch.stack(ep_maxs, dim=1).unflatten(0, (b_sz, k_cnt)),
            e_prob_contact=torch.stack(ep_cs, dim=1).unflatten(0, (b_sz, k_cnt)),
            e_prob_contact_max=torch.stack(ep_c_maxs, dim=1).unflatten(0, (b_sz, k_cnt)),
            e_prob_kin=torch.stack(ep_ks, dim=1).unflatten(0, (b_sz, k_cnt)),
            e_prob_kin_max=torch.stack(ep_k_maxs, dim=1).unflatten(0, (b_sz, k_cnt)),
            prior_g=cache['prior_g'],
            m_kin=cache['m_kin'],
            m_contact=cache['m_contact'],
            z_con=cache['z_con'],
            z_kin=cache['z_kin'],
            pwsb=cache['pwsb'],
        )


def compute_main_and_ms_loss_s65n(
    model: WhatIfS65N,
    batch: dict,
    gate_soft_t: torch.Tensor,
    gate_warmup_t: torch.Tensor,
    sp_ramp_t: torch.Tensor,
    tf_h: int = 1,
    huber_beta: float = 2.5,
    cache_override: Optional[dict] = None,
) -> Tuple[torch.Tensor, dict]:
    """Exact Stage 65m prospective + multi-start loss, applying `l_sparse` strictly to `e_prob_contact` (`M_contact`)."""
    attr_b, valid_b = extract_attr_s57(batch)
    ent_h = batch['ent_hist']
    pro_h = batch['pro_hist']
    t_frames = int(ent_h.shape[1])
    t_steps = t_frames - 1

    if cache_override is None:
        cache0 = model.abduct_cached(
            ent_h, pro_h, batch['act_hist_node'], attr_b, valid_b, batch['domain_id'],
            prev_mem=None, hist_valid=batch.get('hist_valid', None),
        )
    else:
        cache0 = cache_override

    out = model.rollout_from_cache(
        ent_h[:, -1], pro_h[:, -1], batch['a_node_seq'], attr_b, valid_b, batch['domain_id'], cache0,
        gate_soft=gate_soft_t, gate_warmup=gate_warmup_t, return_inv=False,
    )
    pose_pred = out['pose']
    pro_pred = out['proprio']
    # Strictly regularize `e_prob_contact` (contact subgraph `M_contact`); identical to Stage 65m when `allow_kin_to_passive=False`
    ep_c = out['e_prob_contact']
    prior_g = out['prior_g']
    m_contact = out['m_contact']

    pose_true = batch['ent_fut']
    pro_true = batch['pro_fut']
    dom_id = batch['domain_id']
    role = batch['role']
    k_cnt = int(pose_pred.shape[1])
    v_step = batch.get('valid_step_fut', None)
    v_step = pose_pred.new_ones(pose_pred.shape[:3]) if v_step is None else v_step.to(pose_pred.dtype)
    v_5d = v_step[:, :, :, None, None]

    is_obj = (role[:, :, 0] > 0.5).to(pose_pred.dtype)
    is_ee = (role[:, :, 1] > 0.5).to(pose_pred.dtype)
    has_pro = (role[:, 6, 3] > 0.5).to(pose_pred.dtype)

    sc_ctrl_h = model.scale_ctrl_h[dom_id][:, None, :, None, :]
    sc_dyn_h = model.scale_dyn_h[dom_id][:, None, :, None, :]
    sc_eff_ctrl_h = model.scale_eff_ctrl_h[dom_id][:, None, :, None, :]
    sc_eff_dyn_h = model.scale_eff_dyn_h[dom_id][:, None, :, None, :]
    cm_ctrl = model.ch_mask_ctrl[dom_id][:, None, None, None, :]
    cm_dyn = model.ch_mask_dyn[dom_id][:, None, None, None, :]
    pro_sd = model.pro_std[dom_id][:, None, None, :]
    hw = model._loss_hw.to(pose_pred.dtype)
    cw = model._loss_cw.to(pose_pred.dtype)
    dom_oh = F.one_hot(dom_id, num_classes=model.n_domains).to(pose_pred.dtype)

    err_abs = pose_pred - pose_true
    l_state_ctrl = _dom_weighted_mean(_robust_sq_vec(err_abs / sc_ctrl_h, beta=huber_beta), is_ee[:, None, None, :, None] * hw * cw * cm_ctrl * v_5d, dom_oh)
    l_state_dyn = _dom_weighted_mean(_robust_sq_vec(err_abs / sc_dyn_h, beta=huber_beta), is_obj[:, None, None, :, None] * hw * cw * cm_dyn * v_5d, dom_oh)
    l_pos_disp_dyn = _dom_weighted_mean(_robust_sq_vec(err_abs[..., :3] / sc_dyn_h[..., :3], beta=huber_beta), is_obj[:, None, None, :, None] * hw * cm_dyn[..., :3] * v_5d, dom_oh)
    hw_p = hw[:, :, :, 0, 0][..., None]
    l_pro = _dom_weighted_mean(_robust_sq_vec((pro_pred - pro_true) / pro_sd, beta=huber_beta), (has_pro[:, None, None, None] * hw_p * v_step[..., None]).expand_as(pro_pred), dom_oh)

    pa, pb = model._pair_a3, model._pair_b3
    v_pair = v_step[:, pa] * v_step[:, pb]
    v_pair_5d = v_pair[:, :, :, None, None]
    d_err = (pose_pred[:, pa] - pose_pred[:, pb]) - (pose_true[:, pa] - pose_true[:, pb])
    l_eff_ctrl = _dom_weighted_mean(_robust_sq_vec(d_err / sc_eff_ctrl_h, beta=huber_beta), is_ee[:, None, None, :, None] * hw * cw * cm_ctrl * v_pair_5d, dom_oh)
    l_eff_dyn = _dom_weighted_mean(_robust_sq_vec(d_err / sc_eff_dyn_h, beta=huber_beta), is_obj[:, None, None, :, None] * hw * cw * cm_dyn * v_pair_5d, dom_oh)
    l_pos_eff_dyn = _dom_weighted_mean(_robust_sq_vec(d_err[..., :3] / sc_eff_dyn_h[..., :3], beta=huber_beta), is_obj[:, None, None, :, None] * hw * cm_dyn[..., :3] * v_pair_5d, dom_oh)
    l_rot_eff_dyn = _dom_weighted_mean(_robust_sq_vec(d_err[..., 3:9] / sc_eff_dyn_h[..., 3:9], beta=huber_beta), is_obj[:, None, None, :, None] * hw * cm_dyn[..., 3:9] * v_pair_5d, dom_oh)
    dp_pro_err = (pro_pred[:, pa] - pro_pred[:, pb]) - (pro_true[:, pa] - pro_true[:, pb])
    l_eff_pro = _dom_weighted_mean(_robust_sq_vec(dp_pro_err / pro_sd, beta=huber_beta), (has_pro[:, None, None, None] * hw_p * v_pair[..., None]).expand_as(dp_pro_err), dom_oh)

    # Multi-start `l_tf` supporting arbitrary `hist_steps` (`6` real steps!)
    h_tf = int(tf_h)
    h_roll = 2 if (h_tf <= 3) else 1
    b_sz = int(dom_id.size(0))
    v_hist_ok = v_step[:, :, h_tf - 1:h_tf]
    v_tf_seq = v_hist_ok * v_step[:, :, h_tf:h_tf + h_roll]
    v_tf_5d = v_tf_seq[:, :, :, None, None]

    xh_list, ph_list, ah_list, hv_list = [], [], [], []
    hv_in = batch.get('hist_valid', None)
    for off in range(h_tf - t_frames, h_tf):
        if off < 0:
            idx_h = t_frames + off
            xh_list.append(ent_h[:, idx_h:idx_h + 1].expand(-1, k_cnt, -1, -1))
            ph_list.append(pro_h[:, idx_h:idx_h + 1].expand(-1, k_cnt, -1))
            if hv_in is not None:
                hv_list.append(hv_in[:, idx_h:idx_h + 1].expand(-1, k_cnt))
            else:
                hv_list.append(pose_pred.new_ones((b_sz, k_cnt)))
        else:
            xh_list.append(pose_true[:, :, off])
            ph_list.append(pro_true[:, :, off])
            hv_list.append(v_step[:, :, off])
    for off_a in range(h_tf - t_steps, h_tf):
        if off_a < 0:
            idx_a = t_steps + off_a
            ah_list.append(batch['act_hist_node'][:, idx_a:idx_a + 1].expand(-1, k_cnt, -1, -1, -1))
        else:
            ah_list.append(batch['a_node_seq'][:, :, off_a])

    xh_tf = torch.stack(xh_list, dim=2).reshape(b_sz * k_cnt, t_frames, N_SLOTS_S57, STATE_DIM_S57)
    ph_tf = torch.stack(ph_list, dim=2).reshape(b_sz * k_cnt, t_frames, PROPRIO_DIM_S57)
    ah_tf = torch.stack(ah_list, dim=2).reshape(b_sz * k_cnt, t_steps, BLOCK_STEPS_S57, N_SLOTS_S57, ACT_DIM_NODE_S57)
    hv_tf = torch.stack(hv_list, dim=2).reshape(b_sz * k_cnt, t_frames).to(pose_pred.dtype)

    attr_tf = attr_b[:, None].expand(-1, k_cnt, -1, -1).reshape(b_sz * k_cnt, N_SLOTS_S57, -1)
    valid_tf = valid_b[:, None].expand(-1, k_cnt, -1).reshape(b_sz * k_cnt, N_SLOTS_S57)
    dom_tf = dom_id[:, None].expand(-1, k_cnt).reshape(b_sz * k_cnt)
    a_next_tf = batch['a_node_seq'][:, :, h_tf:h_tf + h_roll].reshape(b_sz * k_cnt, 1, h_roll, BLOCK_STEPS_S57, N_SLOTS_S57, ACT_DIM_NODE_S57)

    cache_tf = model.abduct_cached(xh_tf, ph_tf, ah_tf, attr_tf, valid_tf, dom_tf, prev_mem=None, hist_valid=hv_tf)
    out_tf = model.rollout_from_cache(
        xh_tf[:, -1], ph_tf[:, -1], a_next_tf, attr_tf, valid_tf, dom_tf, cache_tf,
        gate_soft=gate_soft_t, gate_warmup=gate_warmup_t, return_inv=False,
    )
    p_hat_tf = out_tf['pose'][:, 0].unflatten(0, (b_sz, k_cnt))
    pro_hat_tf = out_tf['proprio'][:, 0].unflatten(0, (b_sz, k_cnt))
    p_true_tf = pose_true[:, :, h_tf:h_tf + h_roll]
    err_tf = p_hat_tf - p_true_tf
    pro_err_tf = pro_hat_tf - pro_true[:, :, h_tf:h_tf + h_roll]

    l_tf_dyn = _dom_weighted_mean(_robust_sq_vec(err_tf / sc_dyn_h[:, :, :h_roll], beta=huber_beta), is_obj[:, None, None, :, None] * cw * cm_dyn * v_tf_5d, dom_oh)
    l_tf_ctrl = _dom_weighted_mean(_robust_sq_vec(err_tf / sc_ctrl_h[:, :, :h_roll], beta=huber_beta), is_ee[:, None, None, :, None] * cw * cm_ctrl * v_tf_5d, dom_oh)
    l_tf_pro = _dom_weighted_mean(_robust_sq_vec(pro_err_tf / pro_sd, beta=huber_beta), (has_pro[:, None, None, None] * v_tf_seq[..., None]).expand_as(pro_hat_tf), dom_oh)
    v_tf_pair = (v_tf_seq[:, pa] * v_tf_seq[:, pb])[:, :, :, None, None]
    de_tf = (p_hat_tf[:, pa] - p_hat_tf[:, pb]) - (p_true_tf[:, pa] - p_true_tf[:, pb])
    l_tf_eff_dyn = _dom_weighted_mean(_robust_sq_vec(de_tf[..., :3] / sc_eff_dyn_h[:, :, h_tf:h_tf + h_roll, :, :3], beta=huber_beta), is_obj[:, None, None, :, None] * cm_dyn[..., :3] * v_tf_pair, dom_oh)

    # Gentle unbiased L1 contact-gate regularizer strictly on `M_contact` (`ep_c`)
    v_ep = v_step[:, :, :, None, None]
    mc_5d = m_contact[:, None, None]
    ep_num_b = (ep_c * mc_5d * v_ep).sum(dim=(1, 2, 3, 4))
    ep_den_b = (mc_5d * v_ep).sum(dim=(1, 2, 3, 4))
    gp_num_b = (prior_g * m_contact).sum(dim=(1, 2))
    gp_den_b = m_contact.sum(dim=(1, 2))
    d_ep_den = (ep_den_b[:, None] * dom_oh).sum(dim=0)
    d_gp_den = (gp_den_b[:, None] * dom_oh).sum(dim=0)
    has_ep = (d_ep_den > 1e-6).to(pose_pred.dtype)
    has_gp = (d_gp_den > 1e-6).to(pose_pred.dtype)
    m_ep_d = (ep_num_b[:, None] * dom_oh).sum(dim=0) / d_ep_den.clamp_min(1.0)
    m_gp_d = (gp_num_b[:, None] * dom_oh).sum(dim=0) / d_gp_den.clamp_min(1.0)
    ep_pen = (m_ep_d * has_ep).sum() / has_ep.sum().clamp_min(1.0)
    gp_pen = (m_gp_d * has_gp).sum() / has_gp.sum().clamp_min(1.0)
    l_sparse = sp_ramp_t * 0.004 * (ep_pen + gp_pen) + 1e-4 * (prior_g.pow(2).mean())

    loss = (
        3.5 * l_state_ctrl + 2.0 * l_state_dyn + 3.5 * l_pos_disp_dyn + 3.5 * l_pro
        + 5.0 * l_eff_ctrl + 5.0 * l_eff_dyn + 7.5 * l_pos_eff_dyn + 1.5 * l_rot_eff_dyn + 4.0 * l_eff_pro
        + 3.0 * l_tf_dyn + 3.5 * l_tf_eff_dyn + 2.5 * l_tf_ctrl + 2.0 * l_tf_pro + l_sparse
    )
    return loss, dict(cache0=cache0, l_main=loss)


def compute_total_loss_s65n(
    model: WhatIfS65N,
    batch: dict,
    gate_soft_t: torch.Tensor,
    gate_warmup_t: torch.Tensor,
    sp_ramp_t: torch.Tensor,
    tf_h: int = 1,
    huber_beta: float = 2.5,
    abduct_loss_weight: float = 1.0,
    pwsb_prefix_xroot_weight: float = 0.5,
) -> torch.Tensor:
    """Complete CUDA-Graph-compatible Stage 65n loss for Items 1a, 1b, 2a, and 2b."""
    if not model.use_pwsb:
        l_base, info = compute_main_and_ms_loss_s65n(
            model, batch, gate_soft_t, gate_warmup_t, sp_ramp_t, tf_h=tf_h, huber_beta=huber_beta,
        )
        if float(abduct_loss_weight) > 0.0:
            l_abd = compute_cross_branch_abduct_loss_s65m(
                model, batch, info['cache0'], gate_soft_t, sp_ramp_t, huber_beta=huber_beta,
            )
            return l_base + float(abduct_loss_weight) * l_abd
        return l_base

    # ---- PWSB + 6-Step Real History Path: Ordered Same-Episode Pair `(t1, t2)` with Exact Causal Deduplication! ----
    b_tot = int(batch['domain_id'].shape[0])
    assert b_tot % 2 == 0 and 'pwsb_dedup_w2' in batch, 'PWSB training batch requires even episode-paired roots + pwsb_dedup_w2!'
    assert int(batch['pwsb_dedup_w2'].shape[1]) == int(model.hist_steps), (
        f'pwsb_dedup_w2 len {batch["pwsb_dedup_w2"].shape[1]} != model.hist_steps {model.hist_steps}'
    )
    attr_all, valid_all = extract_attr_s57(batch)
    role_all = batch['role']

    eh1, eh2 = batch['ent_hist'][0::2], batch['ent_hist'][1::2]
    ph1, ph2 = batch['pro_hist'][0::2], batch['pro_hist'][1::2]
    ah1, ah2 = batch['act_hist_node'][0::2], batch['act_hist_node'][1::2]
    hv1, hv2 = batch['hist_valid'][0::2], batch['hist_valid'][1::2]
    at1, at2 = attr_all[0::2], attr_all[1::2]
    va1, va2 = valid_all[0::2], valid_all[1::2]
    d1, d2 = batch['domain_id'][0::2], batch['domain_id'][1::2]

    c1 = model.abduct_cached(eh1, ph1, ah1, at1, va1, d1, prev_mem=None, hist_valid=hv1, prev_pwsb=None)
    lam0_2, eta0_2 = model.init_pwsb_prior(eh2.shape[0], eh2.shape[2], eh2.device, c1['pwsb'][0].dtype)
    pv_m = (batch['pwsb_pair_valid'] > 0.5).view(-1, 1, 1)
    prev_pwsb_2 = (
        torch.where(pv_m, c1['pwsb'][0], lam0_2),
        torch.where(pv_m, c1['pwsb'][1], eta0_2),
    )
    c2 = model.abduct_cached(
        eh2, ph2, ah2, at2, va2, d2, prev_mem=None, hist_valid=hv2,
        prev_pwsb=prev_pwsb_2, pwsb_step_weights=batch['pwsb_dedup_w2'],
    )

    def _interleave(t1, t2):
        return torch.stack([t1, t2], dim=1).reshape(b_tot, *t1.shape[1:])

    cache_all = dict(
        h_kin0=_interleave(c1['h_kin0'], c2['h_kin0']),
        h_con0=_interleave(c1['h_con0'], c2['h_con0']),
        z_kin=_interleave(c1['z_kin'], c2['z_kin']),
        z_con=_interleave(c1['z_con'], c2['z_con']),
        v_carry0=_interleave(c1['v_carry0'], c2['v_carry0']),
        dom_emb_bn=_interleave(c1['dom_emb_bn'], c2['dom_emb_bn']),
        a_hist_last=_interleave(c1['a_hist_last'], c2['a_hist_last']),
        m_kin=_interleave(c1['m_kin'], c2['m_kin']),
        m_contact=_interleave(c1['m_contact'], c2['m_contact']),
        prior_g=_interleave(c1['prior_g'], c2['prior_g']),
        mem=(_interleave(c1['mem'][0], c2['mem'][0]), None),
        pwsb=(_interleave(c1['pwsb'][0], c2['pwsb'][0]), _interleave(c1['pwsb'][1], c2['pwsb'][1])),
    )

    l_base, _ = compute_main_and_ms_loss_s65n(
        model, batch, gate_soft_t, gate_warmup_t, sp_ramp_t,
        tf_h=tf_h, huber_beta=huber_beta, cache_override=cache_all,
    )
    loss = l_base
    if float(abduct_loss_weight) > 0.0:
        l_abd = compute_cross_branch_abduct_loss_s65m(
            model, batch, cache_all, gate_soft_t, sp_ramp_t, huber_beta=huber_beta,
        )
        loss = loss + float(abduct_loss_weight) * l_abd

    if float(pwsb_prefix_xroot_weight) > 0.0:
        z_con_from_t1 = c1['z_con']
        pg_t2_from_t1 = model._compute_prior_g(
            eh2[:, -1], c2['h_con0'], z_con_from_t1, role_all[1::2], c2['dom_emb_bn'], c2['m_contact'],
        )
        c2_pref = dict(c2, z_con=z_con_from_t1, prior_g=pg_t2_from_t1)
        out_x = model.rollout_from_cache(
            eh2[:, -1], ph2[:, -1], batch['a_node_seq'][1::2, :, 0:1], at2, va2, d2, c2_pref,
            gate_soft=gate_soft_t, gate_warmup=False, return_inv=False,
        )
        p_hat_x = out_x['pose'][:, :, 0]
        p_true_x = batch['ent_fut'][1::2, :, 0]
        v_x = batch['valid_step_fut'][1::2, :, 0].to(p_hat_x.dtype)
        v_pair_ep = batch['pwsb_pair_valid'].to(p_hat_x.dtype)[:, None] * v_x
        v_x4 = v_pair_ep[:, :, None, None]
        is_obj2 = (role_all[1::2, :, 0] > 0.5).to(p_hat_x.dtype)
        sc_d0 = model.scale_dyn_h[d2, 0][:, None, None, :]
        cm_d2 = model.ch_mask_dyn[d2][:, None, None, :]
        cw = model._loss_cw.to(p_hat_x.dtype).view(1, 1, 1, STATE_DIM_S57)
        dom_oh2 = F.one_hot(d2, num_classes=model.n_domains).to(p_hat_x.dtype)
        err_x = p_hat_x - p_true_x
        l_x_dyn = _dom_weighted_mean(_robust_sq_vec(err_x / sc_d0, beta=huber_beta), is_obj2[:, None, :, None] * cw * cm_d2 * v_x4, dom_oh2)
        l_x_pos = _dom_weighted_mean(_robust_sq_vec(err_x[..., :3] / sc_d0[..., :3], beta=huber_beta), is_obj2[:, None, :, None] * cm_d2[..., :3] * v_x4, dom_oh2)
        pa, pb = model._pair_a3, model._pair_b3
        v_xp = (v_pair_ep[:, pa] * v_pair_ep[:, pb])[:, :, None, None]
        de_x = (p_hat_x[:, pa] - p_hat_x[:, pb]) - (p_true_x[:, pa] - p_true_x[:, pb])
        sc_ed0 = model.scale_eff_dyn_h[d2, 0][:, None, None, :3]
        l_x_eff = _dom_weighted_mean(_robust_sq_vec(de_x[..., :3] / sc_ed0, beta=huber_beta), is_obj2[:, None, :, None] * cm_d2[..., :3] * v_xp, dom_oh2)
        loss = loss + float(pwsb_prefix_xroot_weight) * (2.0 * l_x_dyn + 3.5 * l_x_pos + 4.0 * l_x_eff)

    return loss
