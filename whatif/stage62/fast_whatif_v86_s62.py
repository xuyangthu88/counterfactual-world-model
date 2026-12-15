"""Stage 62 Sparse Active-Edge + Per-Block `torch.compile` CUDA-Graph Engine (`FastSparseWhatIfV86`).

Fixes Audit Bug #3 cleanly:
  - Returns BOTH `pose (B, K, H, 7, 18)` AND denormalized `proprio (B, K, H, 24)` at every rollout step
    (so Track B `Causal-TDMPC-S62` Dyna next-states and terminal Q use true predicted proprioception
    instead of frozen `t=0` proprio!).
  - Verifies FP32 parity `< 1e-5` against dense `PureNeuralSCMWhatIfV86` for BOTH `pose` AND `proprio`
    across ALL 8 official domains (`exo_weight=1.0`), and benchmarks pure `10x300xH=5` rollout (`BF16, exo_weight=0.0`).
"""
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

if hasattr(torch, '_dynamo') and hasattr(torch._dynamo, 'config'):
    torch._dynamo.config.cache_size_limit = max(64, int(getattr(torch._dynamo.config, 'cache_size_limit', 8)))
    if hasattr(torch._dynamo.config, 'accumulated_cache_size_limit'):
        torch._dynamo.config.accumulated_cache_size_limit = max(256, int(torch._dynamo.config.accumulated_cache_size_limit))

from whatif.stage57.official_envs_s57 import (
    ACT_DIM_NODE_S57,
    N_SLOTS_S57,
    PROPRIO_DIM_S57,
    ROLE_DIM_S57,
    STATE_DIM_S57,
)
from whatif.stage57.whatif_v8_s57 import (
    ortho_rot6,
    rot6_to_mat,
    symlog,
)
from whatif.stage60.fast_whatif_engine_s60 import (
    _extract_edge_topology,
    _local_part_surface_clearance_sparse,
    _local_to_world_edges,
    _world_to_local_edges,
)
from whatif.stage61.whatif_v85_s61 import (
    _apply_equivariant_rot_step,
    _body_vec_to_world,
    _equiv_softclip,
    _iso_xy_scale,
    _rotmat_to_se2_6d,
    _se2_edge_basis,
    _se2_invariant_node_state,
    _se2_to_world,
    _world_to_se2,
    _world_vec_to_body,
)
from whatif.stage62.official_rewards_s62 import RES_S62, dump_strict_json
from whatif.stage62.whatif_v86_s62 import PureNeuralSCMWhatIfV86


class FastSparseWhatIfV86(nn.Module):
    """Sparse active-edge + CUDA-Graph accelerator for `PureNeuralSCMWhatIfV86`, returning BOTH `pose` AND `proprio`."""

    def __init__(self, base_model: PureNeuralSCMWhatIfV86, use_compile: bool = True, compile_mode: str = 'reduce-overhead'):
        super().__init__()
        assert isinstance(base_model, PureNeuralSCMWhatIfV86)
        self.base = base_model.eval()
        self.use_compile = bool(use_compile)
        self.compile_mode = str(compile_mode)
        self._compiled_blocks = {}
        self._topo_cache = {}

        self.exo_mode = self.base.exo_mode
        self.use_recurrent_mem = self.base.use_recurrent_mem
        self.use_graph = self.base.use_graph
        self.n_hops = self.base.n_hops
        self.n_substeps = self.base.n_substeps

    def freeze_weights_for_diff(self):
        for p in self.base.parameters():
            p.requires_grad_(False)

    def abduct_cached(self, *args, **kwargs):
        return self.base.abduct_cached(*args, **kwargs)

    def _get_topology(self, dom_id_0: int, mask_kin_nn, mask_con_nn):
        key = (int(dom_id_0), str(mask_con_nn.device))
        if key not in self._topo_cache:
            tk, sk, sak = _extract_edge_topology(mask_kin_nn)
            tc, sc, sac = _extract_edge_topology(mask_con_nn)
            self._topo_cache[key] = (tk, sk, sak, tc, sc, sac)
        return self._topo_cache[key]

    def _block_step_v86(
        self, x_cur, x_init_bk, pro_n, h_k, h_c, v_carry, a_blk,
        attr_bk, valid_bk, de_bn, sc_ctrl_bn, sc_dyn_bn, sc_node_bn, cm_bk,
        is_obj_1, is_ee_1, is_pro_1, movable_1, is_actuated_1, has_pro_slot, react_scale_1, has_pro_kin_ee_1,
        z_kin, z_con, u_exo_node, u_exo_pro,
        tgt_k, src_k, s_agg_k_dt, ri_k, rj_k, is_pro_j_k, de_k, zi_k, zj_k, sc_tgt_k,
        tgt_c, src_c, s_agg_c_dt, box_lo_i, box_hi_i, pm_i, box_lo_j, box_hi_j, pm_j, rad_j, rad_i,
        ri_c, rj_c, de_c, zi_c, zj_c, sc_tgt_c, pg_c,
        gate_soft: float, ew_t, use_exo: bool, has_kin: bool, has_con: bool,
    ):
        m = self.base
        bk = x_cur.size(0)
        ek_cnt = int(tgt_k.numel())
        ec_cnt = int(tgt_c.numel())
        dt_sub = 1.0 / float(m.n_substeps)
        dt_h_kin = 0.35
        dt_h_con = 0.22
        sclip = 16.0
        a_prev_s = torch.zeros_like(a_blk[:, 0])

        prev_ep = x_cur.new_zeros((bk, ec_cnt))
        prev_rp_q = x_cur.new_zeros((bk, ec_cnt, 3))
        prev_rv_q = x_cur.new_zeros((bk, ec_cnt, 3))
        has_prev_flag = x_cur.new_zeros((1, 1, 1))

        sc_dyn_p_iso = _iso_xy_scale(sc_dyn_bn[..., 0:3])
        sc_dyn_v_iso = _iso_xy_scale(sc_dyn_bn[..., 9:12])
        sc_dyn_w_iso = _iso_xy_scale(sc_dyn_bn[..., 12:15])
        sc_c_p_iso = _iso_xy_scale(sc_tgt_c[..., 0:3])
        sc_c_v_iso = _iso_xy_scale(sc_tgt_c[..., 9:12])
        sc_c_w_iso = _iso_xy_scale(sc_tgt_c[..., 12:15])

        for si in range(m.n_substeps):
            a_s = a_blk[:, si]
            a_ps = a_prev_s
            da_s = a_s - a_ps
            p_before = x_cur[..., 0:3]
            R_before = rot6_to_mat(ortho_rot6(x_cur[..., 3:9]))
            g_loc_self = R_before[..., 2, :]

            # Phase A1: Uncorrupted Slot-Agnostic EE Self-Dynamics
            x_ee_in = torch.cat([x_cur[..., 0:2] * (1.0 - is_obj_1), x_cur[..., 2:]], dim=-1)
            ee_in = torch.cat([
                x_ee_in.clamp(-10.0, 10.0), symlog(x_ee_in),
                v_carry.clamp(-10.0, 10.0), symlog(v_carry), g_loc_self,
                a_s, a_ps, da_s, attr_bk, h_k, z_kin, de_bn,
            ], dim=-1)
            h_ee_s = m.ee_self_hid(ee_in)
            d_ee_s = (sclip * sc_ctrl_bn) * torch.tanh(m.ee_self_delta(h_ee_s) / sclip) * is_ee_1
            ret_ee_v = torch.sigmoid(m.ee_vel_damp(h_ee_s))
            h_k = (h_k + dt_h_kin * h_ee_s * is_ee_1) * valid_bk.unsqueeze(-1)

            # Phase A2: Passive OBJ Conditional SE(2)-Equivariant Self-Dynamics
            inv_obj = _se2_invariant_node_state(x_cur, v_carry, is_obj_1)
            h_obj_s = m.obj_self_hid(torch.cat([inv_obj, attr_bk, h_c, z_con, de_bn], dim=-1))
            d_loc_obj = m.obj_self_delta_loc(h_obj_s)
            dp_obj_w = _body_vec_to_world(R_before, d_loc_obj[..., 0:3])
            dth_obj_w = _body_vec_to_world(R_before, d_loc_obj[..., 3:6])
            dv_obj_w = _body_vec_to_world(R_before, d_loc_obj[..., 6:9])
            dw_obj_w = _body_vec_to_world(R_before, d_loc_obj[..., 9:12])
            daux_obj = d_loc_obj[..., 12:15]

            dp_obj_s = sc_dyn_p_iso * _equiv_softclip(dp_obj_w, sclip)
            dv_obj_s = sc_dyn_v_iso * _equiv_softclip(dv_obj_w, sclip)
            dw_obj_s = sc_dyn_w_iso * _equiv_softclip(dw_obj_w, sclip)
            daux_obj_s = (sclip * sc_dyn_bn[..., 15:18]) * torch.tanh(daux_obj / sclip)
            ret_obj_v = torch.sigmoid(m.obj_vel_damp(h_obj_s))
            h_c = (h_c + dt_h_con * h_obj_s * is_obj_1) * valid_bk.unsqueeze(-1)

            p_prop = p_before + dt_sub * (is_ee_1 * d_ee_s[..., 0:3] + is_obj_1 * dp_obj_s)
            r6_ee = x_cur[..., 3:9] + dt_sub * d_ee_s[..., 3:9]
            r6_obj = _apply_equivariant_rot_step(R_before, dt_sub * dth_obj_w * is_obj_1)
            r6_prop = is_obj_1 * r6_obj + is_ee_1 * r6_ee + (1.0 - movable_1) * x_cur[..., 3:9]
            v_lin_obj_ret = _body_vec_to_world(R_before, ret_obj_v[..., 0:3] * _world_vec_to_body(R_before, x_cur[..., 9:12]))
            v_ang_obj_ret = _body_vec_to_world(R_before, ret_obj_v[..., 3:6] * _world_vec_to_body(R_before, x_cur[..., 12:15]))
            v_lin_ret = is_obj_1 * v_lin_obj_ret + is_ee_1 * (ret_ee_v[..., 0:3] * x_cur[..., 9:12]) + (1.0 - movable_1) * x_cur[..., 9:12]
            v_ang_ret = is_obj_1 * v_ang_obj_ret + is_ee_1 * (ret_ee_v[..., 3:6] * x_cur[..., 12:15]) + (1.0 - movable_1) * x_cur[..., 12:15]
            v_lin = v_lin_ret + dt_sub * (is_ee_1 * d_ee_s[..., 9:12] + is_obj_1 * dv_obj_s)
            v_ang = v_ang_ret + dt_sub * (is_ee_1 * d_ee_s[..., 12:15] + is_obj_1 * dw_obj_s)
            aux_prop = x_cur[..., 15:18] + dt_sub * (is_ee_1 * d_ee_s[..., 15:18] + is_obj_1 * daux_obj_s)
            x_cur = torch.cat([p_prop, r6_prop, v_lin, v_ang, aux_prop], dim=-1) * movable_1 + x_cur * (1.0 - movable_1)

            # Phase A3: Proprio Self-Dynamics
            pro_in = torch.cat([pro_n.clamp(-10.0, 10.0), a_s[:, 6], a_ps[:, 6], da_s[:, 6], h_k[:, 6], z_kin[:, 6], de_bn[:, 6]], dim=-1)
            hp_self = m.proprio_self_hid(pro_in)
            ret_pro = torch.sigmoid(m.proprio_ret(hp_self))
            pro_next = ret_pro * pro_n + m.proprio_self_delta(hp_self) * dt_sub
            pro_n = (pro_next * has_pro_slot + pro_n * (1.0 - has_pro_slot)).clamp(-12.0, 12.0)
            h_k = (h_k + dt_h_kin * is_pro_1 * hp_self.unsqueeze(-2)) * valid_bk.unsqueeze(-1)

            if m.use_graph:
                # Stage B1: Sparse Kinematic Subgraph (`M_kin`)
                if has_kin:
                    pos_k = x_cur[..., 0:3]
                    v_live_k = (pos_k - p_before) / dt_sub
                    rel_pk = pos_k[:, src_k] - pos_k[:, tgt_k]
                    rel_vk = v_live_k[:, src_k] - v_live_k[:, tgt_k]
                    rel_vck = v_carry[:, src_k] - v_carry[:, tgt_k]
                    x_lin_k = x_cur.clamp(-10.0, 10.0)
                    x_sym_k = symlog(x_cur)
                    pro_src_k = pro_n.clamp(-10.0, 10.0)[:, None, :].expand(bk, ek_cnt, PROPRIO_DIM_S57) * is_pro_j_k
                    kin_in = torch.cat([
                        rel_pk, rel_vk, rel_vck,
                        x_lin_k[:, src_k], x_lin_k[:, tgt_k],
                        x_sym_k[:, src_k], x_sym_k[:, tgt_k],
                        a_s[:, src_k], a_s[:, tgt_k], pro_src_k,
                        h_k[:, tgt_k], h_k[:, src_k], zi_k, zj_k, ri_k, rj_k, de_k,
                    ], dim=-1)
                    k_feat = m.kin_edge_enc(kin_in)
                    ep_k = torch.sigmoid(8.0 * torch.tanh(m.kin_edge_gate(k_feat).squeeze(-1) / 8.0))
                    d_kin_raw = m.kin_impulse_head(torch.cat([k_feat, rel_pk, rel_vk, a_s[:, tgt_k]], dim=-1))
                    d_kin_e = (sclip * sc_tgt_k) * torch.tanh(d_kin_raw / sclip) * ep_k.unsqueeze(-1)
                    d_kin = torch.einsum('ne,bek->bnk', s_agg_k_dt, d_kin_e) * dt_sub * is_actuated_1
                    x_cur = (x_cur + d_kin) * movable_1 + x_cur * (1.0 - movable_1)
                    k_agg = torch.einsum('ne,bek->bnk', s_agg_k_dt, k_feat * ep_k.unsqueeze(-1))
                    pro_n = (pro_n + m.pro_msg_head(torch.cat([k_agg[:, 6], pro_n.clamp(-10.0, 10.0)], dim=-1)) * dt_sub * has_pro_slot).clamp(-12.0, 12.0)
                    h_k = m.h_kin_norm(
                        h_k + dt_h_kin * m.kin_node_upd(torch.cat([h_k, k_agg], dim=-1)) * is_actuated_1
                    ) * valid_bk.unsqueeze(-1)
                else:
                    d_kin = torch.zeros_like(x_cur)
                    k_agg_z = x_cur.new_zeros((bk, N_SLOTS_S57, m.width))
                    pro_n = (pro_n + m.pro_msg_head(torch.cat([k_agg_z[:, 6], pro_n.clamp(-10.0, 10.0)], dim=-1)) * dt_sub * has_pro_slot).clamp(-12.0, 12.0)
                    h_k = m.h_kin_norm(
                        h_k + dt_h_kin * m.kin_node_upd(torch.cat([h_k, k_agg_z], dim=-1)) * is_actuated_1
                    ) * valid_bk.unsqueeze(-1)

                # Refresh `h_c` on non-OBJ nodes + causal `PROPRIO -> EE` posture bridge (ZERO on OBJ!)
                x_for_con = is_ee_1 * x_cur.detach() + (1.0 - is_ee_1) * x_cur
                p_before_con = is_ee_1 * p_before.detach() + (1.0 - is_ee_1) * p_before
                v_live_ee = (x_for_con[..., 0:3] - p_before_con) / dt_sub
                d_kin_con = is_ee_1 * (d_kin[..., 0:3].detach() / dt_sub)
                h_c_ee = m._encode_con_nodes(
                    x_for_con, is_ee_1 * v_live_ee + (1.0 - is_ee_1) * v_carry, attr_bk, valid_bk, de_bn,
                )
                pro_ee_ctx = m.pro_to_ee_con(torch.cat([pro_n.detach().clamp(-10.0, 10.0), de_bn[:, 0]], dim=-1))
                h_c_ee = h_c_ee + has_pro_kin_ee_1 * pro_ee_ctx.unsqueeze(-2)
                h_c = (is_obj_1 * h_c + (1.0 - is_obj_1) * h_c_ee) * valid_bk.unsqueeze(-1)

                # Stage B2: Sparse Swept-Segment Conditional SE(2) Contact Subgraph (`M_contact`)
                if has_con:
                    rel_p0_e = p_before_con[:, src_c] - p_before_con[:, tgt_c]

                    for _hop in range(m.n_hops):
                        pos = x_for_con[..., 0:3]
                        r6_orth = ortho_rot6(x_for_con[..., 3:9])
                        R_all = rot6_to_mat(r6_orth)
                        R_tgt_e = R_all[:, tgt_c]
                        R_src_e = R_all[:, src_c]
                        v_live = (pos - p_before_con) / dt_sub

                        rel_p = pos[:, src_c] - pos[:, tgt_c]
                        rel_v = v_live[:, src_c] - v_live[:, tgt_c]
                        er_x, er_y = _se2_edge_basis(rel_p, rel_v)

                        dist_sq = (rel_p * rel_p).sum(dim=-1, keepdim=True)
                        dist_p = (dist_sq + 1e-6).sqrt()
                        u_p = rel_p / (dist_p + 0.05)
                        prox = m._rbf_prox(dist_sq, dist_p)

                        dr_seg = rel_p - rel_p0_e
                        dr_sq = (dr_seg * dr_seg).sum(dim=-1, keepdim=True)
                        tau = (-(rel_p0_e * dr_seg).sum(dim=-1, keepdim=True) / (dr_sq + 1e-5)).clamp(0.0, 1.0)
                        r_cpa = rel_p0_e + tau * dr_seg
                        cpa_sq = (r_cpa * r_cpa).sum(dim=-1, keepdim=True)
                        cpa_d = (cpa_sq + 1e-6).sqrt()
                        prox_cpa = m._rbf_prox(cpa_sq, cpa_d)

                        r_mid = 0.5 * (rel_p0_e + rel_p)
                        mid_sq = (r_mid * r_mid).sum(dim=-1, keepdim=True)
                        mid_d = (mid_sq + 1e-6).sqrt()
                        prox_mid = m._rbf_prox(mid_sq, mid_d)

                        rel_p_loc_i = _world_to_local_edges(R_tgt_e, rel_p)
                        r_cpa_loc_i = _world_to_local_edges(R_tgt_e, r_cpa)
                        r_mid_loc_i = _world_to_local_edges(R_tgt_e, r_mid)
                        rel_p_loc_j = _world_to_local_edges(R_src_e, -rel_p)
                        r_cpa_loc_j = _world_to_local_edges(R_src_e, -r_cpa)
                        r_mid_loc_j = _world_to_local_edges(R_src_e, -r_mid)

                        gap_i, u_i, prox_i = _local_part_surface_clearance_sparse(rel_p_loc_i, box_lo_i, box_hi_i, pm_i, rad_j)
                        gap_j, u_j, prox_j = _local_part_surface_clearance_sparse(rel_p_loc_j, box_lo_j, box_hi_j, pm_j, rad_i)
                        gap_min = torch.minimum(gap_i, gap_j)

                        gap_ci, u_ci, prox_ci = _local_part_surface_clearance_sparse(r_cpa_loc_i, box_lo_i, box_hi_i, pm_i, rad_j)
                        gap_cj, u_cj, prox_cj = _local_part_surface_clearance_sparse(r_cpa_loc_j, box_lo_j, box_hi_j, pm_j, rad_i)
                        gap_cpa_min = torch.minimum(gap_ci, gap_cj)

                        gap_mi, u_mi, prox_mi = _local_part_surface_clearance_sparse(r_mid_loc_i, box_lo_i, box_hi_i, pm_i, rad_j)
                        gap_mj, u_mj, prox_mj = _local_part_surface_clearance_sparse(r_mid_loc_j, box_lo_j, box_hi_j, pm_j, rad_i)
                        gap_mid_min = torch.minimum(gap_mi, gap_mj)

                        rel_p_q = _world_to_se2(rel_p, er_x, er_y)
                        u_p_q = _world_to_se2(u_p, er_x, er_y)
                        r_cpa_q = _world_to_se2(r_cpa, er_x, er_y)
                        r_mid_q = _world_to_se2(r_mid, er_x, er_y)
                        dr_seg_q = _world_to_se2(dr_seg, er_x, er_y)

                        u_i_q = _world_to_se2(_local_to_world_edges(R_tgt_e, u_i), er_x, er_y)
                        u_ci_q = _world_to_se2(_local_to_world_edges(R_tgt_e, u_ci), er_x, er_y)
                        u_mi_q = _world_to_se2(_local_to_world_edges(R_tgt_e, u_mi), er_x, er_y)
                        u_j_q = _world_to_se2(_local_to_world_edges(R_src_e, u_j), er_x, er_y)
                        u_cj_q = _world_to_se2(_local_to_world_edges(R_src_e, u_cj), er_x, er_y)
                        u_mj_q = _world_to_se2(_local_to_world_edges(R_src_e, u_mj), er_x, er_y)

                        r_i_in_q = _rotmat_to_se2_6d(R_tgt_e, er_x, er_y)
                        r_j_in_q = _rotmat_to_se2_6d(R_src_e, er_x, er_y)
                        R_rel = torch.matmul(R_tgt_e.transpose(-1, -2), R_src_e)
                        r_rel_6 = torch.cat([R_rel[..., :, 0], R_rel[..., :, 1]], dim=-1)
                        g_loc_i = R_tgt_e[..., 2, :]
                        g_loc_j = R_src_e[..., 2, :]

                        rel_v_q = _world_to_se2(rel_v, er_x, er_y)
                        v_src_q = _world_to_se2(v_live[:, src_c], er_x, er_y)
                        v_tgt_q = _world_to_se2(v_live[:, tgt_c], er_x, er_y)
                        d_kin_p_q = _world_to_se2(d_kin_con[:, src_c], er_x, er_y)
                        rel_v_loc_i = _world_to_local_edges(R_tgt_e, rel_v)
                        dist_v = (rel_v * rel_v).sum(dim=-1, keepdim=True).add(1e-6).sqrt()
                        closing = (rel_p * rel_v).sum(dim=-1, keepdim=True) / (dist_p + 0.05)

                        w_src_q = _world_to_se2(x_for_con[:, src_c, 12:15], er_x, er_y)
                        w_tgt_q = _world_to_se2(x_for_con[:, tgt_c, 12:15], er_x, er_y)
                        vlin_src_q = symlog(_world_to_se2(x_for_con[:, src_c, 9:12], er_x, er_y))
                        vlin_tgt_q = symlog(_world_to_se2(x_for_con[:, tgt_c, 9:12], er_x, er_y))
                        rel_vlin_q = symlog(_world_to_se2(x_for_con[:, src_c, 9:12] - x_for_con[:, tgt_c, 9:12], er_x, er_y))
                        rel_vc = v_carry[:, src_c] - v_carry[:, tgt_c]
                        rel_vc_q = _world_to_se2(rel_vc, er_x, er_y)
                        vc_src_q = _world_to_se2(v_carry[:, src_c], er_x, er_y)

                        z_i = symlog(pos[:, tgt_c, 2:3])
                        z_j = symlog(pos[:, src_c, 2:3])
                        aux_src = symlog(x_for_con[:, src_c, 15:18])
                        aux_tgt = symlog(x_for_con[:, tgt_c, 15:18])
                        a_src_norm = a_s[:, src_c, 1:].norm(dim=-1, keepdim=True)

                        e_in = torch.cat([
                            rel_p_q, u_p_q, rel_p_loc_i, r_cpa_q, r_cpa_loc_i, r_mid_q, r_mid_loc_i,
                            prox, prox_cpa, prox_mid,
                            gap_i, u_i_q, prox_i, gap_j, u_j_q, prox_j, gap_min,
                            gap_ci, u_ci_q, prox_ci, gap_cj, u_cj_q, prox_cj, gap_cpa_min,
                            gap_mi, u_mi_q, prox_mi, gap_mj, u_mj_q, prox_mj, gap_mid_min,
                            r_i_in_q, r_j_in_q, r_rel_6, g_loc_i, g_loc_j,
                            rel_v_q, rel_v_loc_i, v_src_q, v_tgt_q, d_kin_p_q, dist_v, closing,
                            vlin_src_q, vlin_tgt_q, rel_vlin_q,
                            w_src_q, w_tgt_q, rel_vc_q, vc_src_q,
                            z_i, z_j, aux_src, aux_tgt, a_src_norm,
                            h_c[:, tgt_c], h_c[:, src_c], zi_c, zj_c, ri_c, rj_c, pg_c, de_c,
                        ], dim=-1)

                        e_feat = m.edge_enc(e_in)
                        raw_c = 12.0 * torch.tanh(m.edge_gate(e_feat).squeeze(-1) / 12.0)
                        g_sig = torch.sigmoid(raw_c)
                        g_hard = (F.relu(g_sig - 0.02) / (1.0 - 0.02)).clamp(0.0, 1.0)
                        g_raw = float(gate_soft) * g_sig + (1.0 - float(gate_soft)) * g_hard
                        ep_c = g_raw * (g_raw > 1e-5).to(g_raw.dtype)

                        m_tot = m.base_msg(e_feat)
                        if m.use_delta_msg:
                            d_rp_q = (rel_p_q - prev_rp_q) * has_prev_flag
                            d_rv_q = (rel_v_q - prev_rv_q) * has_prev_flag
                            m_tot = m_tot + m.delta_msg_scale * m.delta_msg(torch.cat([e_feat, d_rp_q, d_rv_q, dr_seg_q], dim=-1))
                        if m.use_switch_msg:
                            d_ep = (ep_c - prev_ep) * has_prev_flag.squeeze(-1)
                            m_tot = m_tot + m.switch_msg_scale * m.switch_msg(torch.cat([e_feat, ep_c.unsqueeze(-1), d_ep.unsqueeze(-1)], dim=-1))

                        prev_ep = ep_c
                        prev_rp_q = rel_p_q
                        prev_rv_q = rel_v_q
                        has_prev_flag = torch.ones_like(has_prev_flag)

                        imp_in = torch.cat([
                            m_tot, rel_p_q, u_p_q, rel_p_loc_i, r_cpa_q, r_cpa_loc_i, r_mid_q, r_mid_loc_i,
                            rel_v_q, rel_v_loc_i, v_src_q, d_kin_p_q, vlin_src_q, vlin_tgt_q, rel_vlin_q,
                            rel_vc_q, vc_src_q, closing,
                            u_i_q, u_j_q, u_ci_q, u_cj_q, u_mi_q, u_mj_q,
                            gap_i, gap_j, gap_ci, gap_cj, gap_mi, gap_mj,
                        ], dim=-1)
                        dq = m.edge_imp_q_head(imp_in)
                        dloc = m.edge_imp_loc_head(imp_in)

                        dp_w = _se2_to_world(dq[..., 0:3], er_x, er_y) + _local_to_world_edges(R_tgt_e, dloc[..., 0:3])
                        dth_w = _se2_to_world(dq[..., 3:6], er_x, er_y) + _local_to_world_edges(R_tgt_e, dloc[..., 3:6])
                        dv_w = _se2_to_world(dq[..., 6:9], er_x, er_y) + _local_to_world_edges(R_tgt_e, dloc[..., 6:9])
                        dw_w = _se2_to_world(dq[..., 9:12], er_x, er_y) + _local_to_world_edges(R_tgt_e, dloc[..., 9:12])
                        daux = dq[..., 12:15]

                        ep_c_u = ep_c.unsqueeze(-1)
                        dp_e = sc_c_p_iso * _equiv_softclip(dp_w, sclip) * ep_c_u
                        dth_e = _equiv_softclip(dth_w, 1.2) * ep_c_u
                        dv_e = sc_c_v_iso * _equiv_softclip(dv_w, sclip) * ep_c_u
                        dw_e = sc_c_w_iso * _equiv_softclip(dw_w, sclip) * ep_c_u
                        daux_e = (sclip * sc_tgt_c[..., 15:18]) * torch.tanh(daux / sclip) * ep_c_u

                        dp_sum = torch.einsum('ne,bek->bnk', s_agg_c_dt, dp_e) * dt_sub * react_scale_1
                        dth_sum = torch.einsum('ne,bek->bnk', s_agg_c_dt, dth_e) * dt_sub * react_scale_1
                        dv_sum = torch.einsum('ne,bek->bnk', s_agg_c_dt, dv_e) * dt_sub * react_scale_1
                        dw_sum = torch.einsum('ne,bek->bnk', s_agg_c_dt, dw_e) * dt_sub * react_scale_1
                        daux_sum = torch.einsum('ne,bek->bnk', s_agg_c_dt, daux_e) * dt_sub * react_scale_1

                        R_cur_now = rot6_to_mat(ortho_rot6(x_cur[..., 3:9]))
                        r6_after = _apply_equivariant_rot_step(R_cur_now, dth_sum * is_obj_1)
                        r6_next = is_obj_1 * r6_after + (1.0 - is_obj_1) * x_cur[..., 3:9]
                        x_cur = torch.cat([
                            x_cur[..., 0:3] + dp_sum,
                            r6_next,
                            x_cur[..., 9:12] + dv_sum,
                            x_cur[..., 12:15] + dw_sum,
                            x_cur[..., 15:18] + daux_sum,
                        ], dim=-1) * movable_1 + x_cur * (1.0 - movable_1)
                        x_for_con = is_ee_1 * x_cur.detach() + (1.0 - is_ee_1) * x_cur

                        m_agg = torch.einsum('ne,bek->bnk', s_agg_c_dt, m_tot * ep_c_u)
                        inv_after = _se2_invariant_node_state(x_for_con, v_carry, is_obj_1)
                        h_c_next = m.h_con_norm(
                            h_c + dt_h_con * m.con_node_upd(torch.cat([h_c, m_agg, inv_after], dim=-1)) * is_obj_1
                        )
                        h_c = (is_obj_1 * h_c_next + (1.0 - is_obj_1) * h_c) * valid_bk.unsqueeze(-1)

            v_step = (x_cur[..., 0:3] - p_before) / dt_sub
            v_carry = (0.55 * v_carry + 0.45 * v_step) * movable_1
            a_prev_s = a_s

        if use_exo and m.exo_mode == 'neural':
            exo_raw = m.neural_exo_head(u_exo_node)
            R_fin = rot6_to_mat(ortho_rot6(x_cur[..., 3:9]))
            dp_exo = _iso_xy_scale(sc_node_bn[..., 0:3]) * _equiv_softclip(_body_vec_to_world(R_fin, exo_raw[..., 0:3]), 2.5)
            dth_exo = _equiv_softclip(_body_vec_to_world(R_fin, exo_raw[..., 3:6]), 0.5)
            dv_exo = _iso_xy_scale(sc_node_bn[..., 9:12]) * _equiv_softclip(_body_vec_to_world(R_fin, exo_raw[..., 6:9]), 2.5)
            dw_exo = _iso_xy_scale(sc_node_bn[..., 12:15]) * _equiv_softclip(_body_vec_to_world(R_fin, exo_raw[..., 9:12]), 2.5)
            daux_exo = (2.5 * sc_node_bn[..., 15:18]) * torch.tanh(exo_raw[..., 12:15] / 2.5)
            r6_exo = _apply_equivariant_rot_step(R_fin, ew_t * dth_exo * is_obj_1)
            x_cur = torch.cat([
                x_cur[..., 0:3] + ew_t * dp_exo,
                is_obj_1 * r6_exo + (1.0 - is_obj_1) * x_cur[..., 3:9],
                x_cur[..., 9:12] + ew_t * dv_exo,
                x_cur[..., 12:15] + ew_t * dw_exo,
                x_cur[..., 15:18] + ew_t * daux_exo,
            ], dim=-1) * movable_1 + x_cur * (1.0 - movable_1)
            pro_n = (pro_n + ew_t.squeeze(-1) * 0.5 * torch.tanh(m.neural_exo_pro_head(u_exo_pro)) * has_pro_slot).clamp(-12.0, 12.0)

        r6_fin = ortho_rot6(x_cur[..., 3:9])
        x_raw_fin = torch.cat([x_cur[..., 0:3], r6_fin, x_cur[..., 9:18]], dim=-1) * movable_1 + x_cur * (1.0 - movable_1)
        x_cur = x_raw_fin * cm_bk + x_init_bk * (1.0 - cm_bk)
        return x_cur, pro_n, h_k, h_c, v_carry

    def _get_block_runner(self, key):
        if not self.use_compile:
            return self._block_step_v86
        if key not in self._compiled_blocks:
            self._compiled_blocks[key] = torch.compile(self._block_step_v86, mode=self.compile_mode, dynamic=False)
        return self._compiled_blocks[key]

    def rollout_from_cache(
        self, x0, pro0, a_node_seq, attr, valid, dom_id, cache,
        gate_soft=0.25, gate_warmup=False, exo_weight=1.0, return_inv=False,
    ):
        assert not gate_warmup and not return_inv
        m = self.base
        b_sz, k_cnt, h_len = a_node_seq.shape[:3]
        bk = b_sz * k_cnt
        n = x0.shape[1]

        def _exp_b(t):
            return t[:, None].expand(b_sz, k_cnt, *t.shape[1:]).reshape(bk, *t.shape[1:])

        x_cur = _exp_b(x0)
        pro_n = m.norm_pro(_exp_b(pro0), _exp_b(dom_id))
        attr_bk = _exp_b(attr)
        valid_bk = _exp_b(valid)
        h_k = _exp_b(cache['h_kin0'])
        h_c = _exp_b(cache['h_con0'])
        z_kin = _exp_b(cache['z_kin'])
        z_con = _exp_b(cache['z_con'])
        v_carry = _exp_b(cache['v_carry0'])
        de_bn = _exp_b(cache['dom_emb_bn'])
        use_exo = bool(m.exo_mode == 'neural' and float(exo_weight) > 0.0 and cache.get('u_exo_node') is not None)
        u_exo_node = _exp_b(cache['u_exo_node']) if use_exo else x_cur.new_zeros((bk, n, m.con_dim))
        u_exo_pro = _exp_b(cache['u_exo_pro']) if use_exo else x_cur.new_zeros((bk, m.con_dim))
        a_flat = a_node_seq.reshape(bk, h_len, m.n_substeps, n, ACT_DIM_NODE_S57)

        role_1 = attr[0:1, :, :ROLE_DIM_S57]
        is_obj_1 = role_1[..., 0:1]
        is_ee_1 = role_1[..., 1:2]
        is_pro_1 = role_1[..., 3:4]
        movable_1 = (is_obj_1 + is_ee_1).clamp(0.0, 1.0)
        is_actuated_1 = (is_ee_1 + is_pro_1).clamp(0.0, 1.0)
        has_pro_slot = is_pro_1[:, 6, 0:1]
        react_scale_1 = is_obj_1 + 0.15 * is_ee_1
        has_pro_kin_ee_1 = (cache['m_kin'][0:1, :, 6:7] > 0.5).to(x_cur.dtype) * is_ee_1

        sc_ctrl_1 = m.scale_ctrl[dom_id[0:1]][:, None, :]
        sc_dyn_1 = m.scale_dyn[dom_id[0:1]][:, None, :]
        sc_node_1 = is_obj_1 * sc_dyn_1 + (1.0 - is_obj_1) * sc_ctrl_1
        sc_ctrl_bn = sc_ctrl_1.expand(bk, n, STATE_DIM_S57)
        sc_dyn_bn = sc_dyn_1.expand(bk, n, STATE_DIM_S57)
        sc_node_bn = sc_node_1.expand(bk, n, STATE_DIM_S57)
        cm_1 = is_obj_1 * m.ch_mask_dyn[dom_id[0:1]][:, None, :] + (1.0 - is_obj_1) * m.ch_mask_ctrl[dom_id[0:1]][:, None, :]
        cm_bk = cm_1.expand(bk, n, STATE_DIM_S57)

        dom_0 = int(dom_id[0].item())
        tk, sk, sak, tc, sc, sac = self._get_topology(dom_0, cache['m_kin'][0], cache['m_contact'][0])
        has_kin = bool(m.use_graph and tk.numel() > 0)
        has_con = bool(m.use_graph and tc.numel() > 0)
        ek_cnt = int(tk.numel())
        ec_cnt = int(tc.numel())

        de_1 = cache['dom_emb_bn'][0:1]
        ri_k = role_1[:, tk].expand(bk, ek_cnt, ROLE_DIM_S57)
        rj_k = role_1[:, sk].expand(bk, ek_cnt, ROLE_DIM_S57)
        is_pro_j_k = rj_k[..., 3:4]
        de_k = de_1[:, tk].expand(bk, ek_cnt, m.dom_dim)
        zi_k = z_kin[:, tk]
        zj_k = z_kin[:, sk]
        sc_tgt_k = sc_node_1[:, tk]
        s_agg_k_dt = sak.to(x_cur.dtype)

        parts_1 = attr[0:1, :, ROLE_DIM_S57:].reshape(1, n, 2, 6)
        pmask_1 = (parts_1.abs().sum(dim=-1) > 1e-6).to(x_cur.dtype)
        box_lo_i = parts_1[:, tc, :, 0:3]
        box_hi_i = parts_1[:, tc, :, 3:6]
        pm_i = pmask_1[:, tc, :]
        box_lo_j = parts_1[:, sc, :, 0:3]
        box_hi_j = parts_1[:, sc, :, 3:6]
        pm_j = pmask_1[:, sc, :]
        half_all = 0.5 * (parts_1[:, :, 0, 3:6] - parts_1[:, :, 0, 0:3]).clamp_min(0.0)
        rad_all = half_all.mean(dim=-1, keepdim=True)
        rad_j = rad_all[:, sc, :]
        rad_i = rad_all[:, tc, :]

        ri_c = role_1[:, tc].expand(bk, ec_cnt, ROLE_DIM_S57)
        rj_c = role_1[:, sc].expand(bk, ec_cnt, ROLE_DIM_S57)
        de_c = de_1[:, tc].expand(bk, ec_cnt, m.dom_dim)
        zi_c = z_con[:, tc]
        zj_c = z_con[:, sc]
        sc_tgt_c = sc_node_1[:, tc]
        pg_c = _exp_b(cache['prior_g'])[:, tc, sc].unsqueeze(-1)
        s_agg_c_dt = sac.to(x_cur.dtype)

        pro_mean_1 = m.pro_mean[dom_id[0:1]]
        pro_std_1 = m.pro_std[dom_id[0:1]]
        pro_zero_n = -pro_mean_1 / pro_std_1

        with_grad = bool(torch.is_grad_enabled() and a_node_seq.requires_grad)
        use_bf16 = bool(torch.is_autocast_enabled('cuda')) if x0.is_cuda else False
        runner = self._get_block_runner(((ek_cnt, ec_cnt), bk, use_exo, with_grad, use_bf16, has_kin, has_con))

        poses, pros = [], []
        for hi in range(h_len):
            ew_t = x_cur.new_full((1, 1, 1), float(exo_weight) * (0.7 ** hi) if use_exo else 0.0)
            x_init_hi = x_cur
            if self.use_compile and not with_grad and x0.is_cuda:
                torch.compiler.cudagraph_mark_step_begin()
            out_t = runner(
                x_cur, x_init_hi, pro_n, h_k, h_c, v_carry, a_flat[:, hi],
                attr_bk, valid_bk, de_bn, sc_ctrl_bn, sc_dyn_bn, sc_node_bn, cm_bk,
                is_obj_1, is_ee_1, is_pro_1, movable_1, is_actuated_1, has_pro_slot, react_scale_1, has_pro_kin_ee_1,
                z_kin, z_con, u_exo_node, u_exo_pro,
                tk, sk, s_agg_k_dt, ri_k, rj_k, is_pro_j_k, de_k, zi_k, zj_k, sc_tgt_k,
                tc, sc, s_agg_c_dt, box_lo_i, box_hi_i, pm_i, box_lo_j, box_hi_j, pm_j, rad_j, rad_i,
                ri_c, rj_c, de_c, zi_c, zj_c, sc_tgt_c, pg_c,
                float(gate_soft), ew_t, use_exo, has_kin, has_con,
            )
            if self.use_compile and not with_grad and x0.is_cuda:
                out_t = tuple(t.clone() for t in out_t)
            x_cur, pro_n, h_k, h_c, v_carry = out_t
            pro_denorm = (pro_n * pro_std_1 + pro_mean_1) * has_pro_slot
            pro_n = pro_n * has_pro_slot + (1.0 - has_pro_slot) * pro_zero_n
            poses.append(x_cur)
            pros.append(pro_denorm)

        return dict(
            pose=torch.stack(poses, dim=1).unflatten(0, (b_sz, k_cnt)),
            proprio=torch.stack(pros, dim=1).unflatten(0, (b_sz, k_cnt)),
        )


@torch.no_grad()
def verify_and_bench_fast_v86(model_kind='whatif_v86_full', device='cuda:0', out_json=None):
    from whatif.stage54.official_envs_s54 import OFFICIAL_DOMAINS_S54
    from whatif.stage57.whatif_v8_s57 import extract_attr_s57
    from whatif.stage59.train_and_eval_s59 import load_split_all8_s59
    from whatif.stage62.train_and_eval_s62 import load_model_s62

    dev = torch.device(device)
    m, _, _ = load_model_s62(model_kind, dev)
    fast_eager = FastSparseWhatIfV86(m, use_compile=False).to(dev).eval()
    fast_comp = FastSparseWhatIfV86(m, use_compile=True, compile_mode='reduce-overhead').to(dev).eval()
    val_data = load_split_all8_s59('val')

    per_dom = {}
    max_p_e, max_p_c, max_pro_e, max_pro_c = 0.0, 0.0, 0.0, 0.0
    for dom in OFFICIAL_DOMAINS_S54:
        d = val_data[dom]
        b = {k: v[:4].to(dev) for k, v in d.items() if k != 'gt_contact_fut'}
        attr, valid = extract_attr_s57(b)
        c = m.abduct_cached(b['ent_hist'], b['pro_hist'], b['act_hist_node'], attr, valid, b['domain_id'], hist_valid=b['hist_valid'])
        o_dense = m.rollout_from_cache(b['ent_hist'][:, 2], b['pro_hist'][:, 2], b['a_node_seq'], attr, valid, b['domain_id'], c, gate_soft=0.25, exo_weight=1.0)
        o_fe = fast_eager.rollout_from_cache(b['ent_hist'][:, 2], b['pro_hist'][:, 2], b['a_node_seq'], attr, valid, b['domain_id'], c, gate_soft=0.25, exo_weight=1.0)
        o_fc = fast_comp.rollout_from_cache(b['ent_hist'][:, 2], b['pro_hist'][:, 2], b['a_node_seq'], attr, valid, b['domain_id'], c, gate_soft=0.25, exo_weight=1.0)
        de_p = float((o_dense['pose'] - o_fe['pose']).abs().max().item())
        dc_p = float((o_dense['pose'] - o_fc['pose']).abs().max().item())
        de_pr = float((o_dense['proprio'] - o_fe['proprio']).abs().max().item())
        dc_pr = float((o_dense['proprio'] - o_fc['proprio']).abs().max().item())
        per_dom[dom] = dict(
            fp32_eager_pose_max_diff=de_p, fp32_compile_pose_max_diff=dc_p,
            fp32_eager_proprio_max_diff=de_pr, fp32_compile_proprio_max_diff=dc_pr,
        )
        max_p_e = max(max_p_e, de_p)
        max_p_c = max(max_p_c, dc_p)
        max_pro_e = max(max_pro_e, de_pr)
        max_pro_c = max(max_pro_c, dc_pr)

    # Pure rollout latency benchmark: 10 iters x 300 rollouts x H=5 on OGB-Single (`BF16, exo_weight=0.0`)
    d0 = val_data['ogbench_single']
    b1 = {k: v[:1].to(dev) for k, v in d0.items() if k != 'gt_contact_fut'}
    attr1, valid1 = extract_attr_s57(b1)
    c1 = m.abduct_cached(b1['ent_hist'], b1['pro_hist'], b1['act_hist_node'], attr1, valid1, b1['domain_id'], hist_valid=b1['hist_valid'])
    a300 = b1['a_node_seq'][:, :1].expand(1, 300, 5, 5, N_SLOTS_S57, ACT_DIM_NODE_S57).contiguous()

    def _bench(fn, n_warm=2, n_rep=5):
        for _ in range(n_warm):
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                fn()
        if dev.type == 'cuda':
            torch.cuda.synchronize()
        ts = []
        for _ in range(n_rep):
            t0 = time.perf_counter()
            for _it in range(10):
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                    fn()
            if dev.type == 'cuda':
                torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
        return float(np.mean(ts)), float(np.std(ts))

    td_m, td_s = _bench(lambda: m.rollout_from_cache(b1['ent_hist'][:, 2], b1['pro_hist'][:, 2], a300, attr1, valid1, b1['domain_id'], c1, gate_soft=0.25, exo_weight=0.0), n_warm=1, n_rep=3)
    te_m, te_s = _bench(lambda: fast_eager.rollout_from_cache(b1['ent_hist'][:, 2], b1['pro_hist'][:, 2], a300, attr1, valid1, b1['domain_id'], c1, gate_soft=0.25, exo_weight=0.0), n_warm=1, n_rep=3)
    tc_m, tc_s = _bench(lambda: fast_comp.rollout_from_cache(b1['ent_hist'][:, 2], b1['pro_hist'][:, 2], a300, attr1, valid1, b1['domain_id'], c1, gate_soft=0.25, exo_weight=0.0), n_warm=3, n_rep=5)

    res = dict(
        model=model_kind,
        n_params=int(sum(p.numel() for p in m.parameters())),
        gpu_name=torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu',
        fp32_parity_protocol='FP32, exo_weight=1.0, 4 val roots/domain, BOTH pose (7x18) AND proprio (24D)',
        fp32_pose_max_diff_eager=max_p_e,
        fp32_pose_max_diff_compile=max_p_c,
        fp32_proprio_max_diff_eager=max_pro_e,
        fp32_proprio_max_diff_compile=max_pro_c,
        fp32_parity_pass=bool(max(max_p_e, max_p_c, max_pro_e, max_pro_c) < 1e-5),
        per_domain_fp32_diff=per_dom,
        rollout_10x300_ogbench_single_ms=dict(
            protocol='BF16 autocast, exo_weight=0.0, 10x300xH=5 on ogbench_single',
            dense_mean=td_m, dense_std=td_s,
            fast_eager_mean=te_m, fast_eager_std=te_s,
            fast_compile_mean=tc_m, fast_compile_std=tc_s,
            speedup_vs_dense=float(td_m / max(1e-6, tc_m)),
        ),
    )
    out_p = Path(out_json) if out_json else (RES_S62 / 'fast_sparse_v86_verify.json')
    dump_strict_json(out_p, res)
    print(
        f'[FAST-V86] pose_diff={max_p_c:.2e} pro_diff={max_pro_c:.2e} pass={res["fp32_parity_pass"]} | '
        f'dense={td_m:.1f}ms -> compile={tc_m:.1f}ms ({td_m/tc_m:.2f}x)',
        flush=True,
    )
    return res


if __name__ == '__main__':
    verify_and_bench_fast_v86()
