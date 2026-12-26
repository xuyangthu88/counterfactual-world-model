"""Stage 65l Workstream 1: ExpB_v2 Pre-Root Contact/Sliding Excitation Subset & Consistent `prior_g` Re-Evaluator.

Strictly distinguishes:
  - Roots below the pre-root planar sliding threshold (`unexcited_no_slide`; note that roots in this
    complement may still exhibit near-contact proximity without reaching the planar sliding threshold,
    so this slice is strictly defined as "below planar sliding threshold" rather than "zero physical info") vs
  - Roots with verified pre-root planar sliding / contact-and-sliding excitation (`excited_slide`,
    `excited_contact_and_slide`) to test whether the model extracted available pre-root physical info.

Strict Methodological Invariants (Codex Round-2 Hardened):
  1. ZERO FUTURE LEAKAGE IN SLICING STEP: Pre-root excitation masks depend EXCLUSIVELY on pre-root tensors
     `(ent_hist[:, 0:3], hist_valid, role, parts, part_mask)` at frames `t-2, t-1, t` — NEVER on
     `ent_fut`, `pro_fut`, `gt_contact_fut`, `valid_step_fut`, or model predictions.
     (Note: upstream Stage 65e ExpB_v2 seed discovery used future contact/H5 validity when constructing the
     frozen cache; zero future leakage here applies specifically to this pre-root slicing step.)
  2. Exact Per-Domain Contact Geometry & Explicit Physical Threshold Units:
       - Planar pre-root passive-object path length across valid history transitions (`0->1`, `1->2`):
           `d_slide_xy_phys = (hv01 * ||p_xy(t-1) - p_xy(t-2)|| + hv12 * ||p_xy(t) - p_xy(t-1)||) * scale_to_phys`
           * 3D meter domains (`fetch_push`, `fetch_slide`, `cw_pushing`): `tau_slide = 0.02 m` (2.0 cm)
           * 2D pixel domain (`pusht`): `tau_slide = 15.0 px` (1 agent radius)
       - Minimum pre-root EXACT geometric EE-OBJ surface clearance across valid frames `{t-2, t-1, t}`:
           * `pusht`: exact 2D circle (EE radius 15.0 px) to 2-part oriented-rectangle T-block clearance.
           * `cw_pushing`: exact 3D sphere (3 fingertips, radius 0.23 scaled = 0.01495 m) to oriented cube clearance.
           * `fetch_push`, `fetch_slide`: exact 3D OBB-to-OBB Euclidean distance between all valid OBJ/EE box parts
             (via vectorized convex alternating projections onto both oriented boxes, exact to <1e-7 scaled units).
           * 3D meter domains: `tau_contact = 0.015 m` (1.5 cm); 2D pixel domain: `tau_contact = 10.0 px`.
       - Four slices:
           * `full`: all 128 roots/domain
           * `excited_slide`: `d_slide_xy_phys >= tau_slide`
           * `excited_contact_and_slide`: `(d_slide_xy_phys >= tau_slide) & (g_surf_phys <= tau_contact)`
           * `unexcited_no_slide`: `d_slide_xy_phys < tau_slide` (below planar sliding threshold; reported where `n >= 4`)
  3. Exact Paired Donor Seeds & Consistent `prior_g` Recomputation Audit:
       - Asserts identical `ep_seed` ordering across all conditions in every domain.
       - For `z_swap_same` vs `z_swap_cross` on any slice `s` of condition `cond` with opposite regime `opp`:
         takes the EXACT common excited donor intersection `don_pool = mask_s[cond] & mask_s[opp]`.
         Assigns ONE single paired donor index `j(i) in don_pool` (`j(i) != i`, identical `ep_seed` in `cond` and `opp`)
         for BOTH `z_swap_same` and `z_swap_cross`!
       - NEVER falls back to `full`, and NEVER labels same-condition shifts as `z_swap_cross`: if `opp is None`
         or `|don_pool| < 2`, `z_swap_cross` and `delta_zswap_*` are strictly omitted (`None`).
       - Evaluates BOTH legacy (`prior_g` unchanged) and consistent `reprior` (`recompute_prior_g_s65l`).
  4. Exact Paired Common-Seed Interaction Metrics & Honest 3-Domain Gate:
       - All interaction metrics contrasting `cond` vs `fresh_disturbance` (`I_hist_*`) are computed on the
         EXACT common-seed intersection `mask_s[cond] & mask_s['fresh_disturbance']` per domain;
         `I_z_idtwin_*` is computed on `mask_s[cond] & mask_s['id'] & mask_s['fresh_disturbance']`.
       - `common_3dom` summary aggregates are ONLY emitted when all 3 common domains (`fetch_push`, `fetch_slide`,
         `cw_pushing`) are present (`common_3dom_complete == True`); otherwise marks `common_3dom_complete = False`.
  5. Race-Free Per-Model Persistence (`fcntl.flock`) & GPU ECC Telemetry.
"""
import argparse
import fcntl
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from whatif.effects.collect import ROOT
from whatif.stage57.whatif_v8_s57 import extract_attr_s57, ortho_rot6, rot6_to_mat
from whatif.stage59.official_envs_s59 import GOAL_TOL_PHYS_S59
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage63.train_and_eval_s63 import _r2_flat
from whatif.stage65.ablation_loss_s65 import load_any_v92_model
from whatif.stage65d.ablation_tiers_s65d import AblationWhatIfV92Tier
from whatif.stage65d.aligned_baselines_s65d import RES_S65D, load_aligned_baseline_s65d
from whatif.stage65e.expB_unobserved_physics_s65e import (
    EXP_B_CONDITIONS,
    EXP_B_DOMAINS,
    OPPOSITE_COND,
    RES_S65E,
    _make_history_variant,
    _predict_single_domain,
)
from whatif.stage65f.b1_ablations_s65f import load_b1_ablation_s65f
from whatif.stage65g.train_scale_phys_s65g import load_scale_arm_s65g
from whatif.stage65h_combo.combo_b1_s65h import load_combo_model_s65h
from whatif.stage65l_abduct_ctrl.abduct_loss_s65l import (
    PROSPECTIVE_INPUT_WHITELIST_S65L,
    recompute_prior_g_s65l,
)
from whatif.stage65l_abduct_ctrl.gpu_health_s65l import (
    assert_gpu_healthy_s65l,
    query_gpu_by_uuid_or_index_s65l,
    resolve_and_assert_cuda_gpu_s65l,
)
from whatif.stage65l_abduct_ctrl.train_abduct_5x_s65l import (
    ARMS_S65L,
    RES_S65L,
    load_model_s65l,
)

COMMON_3DOMS_EXPB = ('fetch_push', 'fetch_slide', 'cw_pushing')
FROZEN_PHYS_CONDS = ('frozen_friction_low', 'frozen_friction_high', 'frozen_mass_low', 'frozen_mass_high')

# Explicit physical excitation thresholds & exact geometry types per ExpB_v2 domain (STRICTLY pre-root only!)
PREROOT_THRESHOLDS_S65L = {
    'fetch_push':  dict(tau_slide_phys=0.02, tau_contact_phys=0.015, unit='m',  geom='exact_3d_obb_obb',
                        scale_to_phys=float(GOAL_TOL_PHYS_S59['fetch_push']['scale_to_phys'])),
    'fetch_slide': dict(tau_slide_phys=0.02, tau_contact_phys=0.015, unit='m',  geom='exact_3d_obb_obb',
                        scale_to_phys=float(GOAL_TOL_PHYS_S59['fetch_slide']['scale_to_phys'])),
    'cw_pushing':  dict(tau_slide_phys=0.02, tau_contact_phys=0.015, unit='m',  geom='exact_3d_sphere_obb',
                        scale_to_phys=float(GOAL_TOL_PHYS_S59['cw_pushing']['scale_to_phys'])),
    'pusht':       dict(tau_slide_phys=15.0, tau_contact_phys=10.0,  unit='px', geom='exact_2d_circle_multi_obb',
                        scale_to_phys=float(GOAL_TOL_PHYS_S59['pusht']['scale_to_phys'])),
}


def _pt_to_seg_dist_3d_f64(pt: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact float64 Euclidean distance from point `pt` to 3D segment `[a, b]`."""
    ab = b - a
    ab_sq = (ab * ab).sum(dim=-1)
    t = torch.where(ab_sq > 0.0, ((pt - a) * ab).sum(dim=-1) / ab_sq.clamp_min(1e-30), torch.zeros_like(ab_sq))
    t = t.clamp(0.0, 1.0)
    return (pt - (a + t.unsqueeze(-1) * ab)).norm(dim=-1)


def _seg_to_seg_dist_3d_exact(
    p0: torch.Tensor, p1: torch.Tensor, q0: torch.Tensor, q1: torch.Tensor,
) -> torch.Tensor:
    """Exact float64 closed-form Euclidean distance between two 3D line segments `[p0, p1]` and `[q0, q1]`.

    Uses exact cross-product denominator `||d1 x d2||^2` (eliminating `a*e - b^2` cancellation on nearly-parallel
    segments) for interior skew critical points, combined with the exact minimum over all 4 endpoint-to-segment
    boundaries — 100% exact across all parallel, near-parallel, skew, and degenerate configurations!
    """
    d1 = p1 - p0
    d2 = q1 - q0
    r_qp = q0 - p0
    n_vec = torch.cross(d1, d2, dim=-1)
    denom = (n_vec * n_vec).sum(dim=-1)
    a = (d1 * d1).sum(dim=-1)
    e = (d2 * d2).sum(dim=-1)

    # Cancellation-free cross-product numerators: s = ((q0-p0) x d2) . (d1 x d2) / ||d1 x d2||^2
    non_par = denom > (1e-24 * a * e)
    denom_safe = torch.where(non_par, denom, torch.ones_like(denom))
    s_int = (torch.cross(r_qp, d2, dim=-1) * n_vec).sum(dim=-1) / denom_safe
    t_int = (torch.cross(r_qp, d1, dim=-1) * n_vec).sum(dim=-1) / denom_safe
    in_int = non_par & (s_int >= 0.0) & (s_int <= 1.0) & (t_int >= 0.0) & (t_int <= 1.0)
    d_int = (p0 + s_int.clamp(0.0, 1.0).unsqueeze(-1) * d1 - (q0 + t_int.clamp(0.0, 1.0).unsqueeze(-1) * d2)).norm(dim=-1)
    d_int = torch.where(in_int, d_int, torch.full_like(d_int, float('inf')))

    d_b0 = _pt_to_seg_dist_3d_f64(p0, q0, q1)
    d_b1 = _pt_to_seg_dist_3d_f64(p1, q0, q1)
    d_b2 = _pt_to_seg_dist_3d_f64(q0, p0, p1)
    d_b3 = _pt_to_seg_dist_3d_f64(q1, p0, p1)
    d_bnd = torch.minimum(torch.minimum(d_b0, d_b1), torch.minimum(d_b2, d_b3))
    return torch.minimum(d_int, d_bnd)


def _exact_obb_to_obb_dist_3d(
    p_a: torch.Tensor, R_a: torch.Tensor, bmin_a: torch.Tensor, bmax_a: torch.Tensor,
    p_b: torch.Tensor, R_b: torch.Tensor, bmin_b: torch.Tensor, bmax_b: torch.Tensor,
) -> torch.Tensor:
    """EXACT closed-form minimum Euclidean distance between two oriented 3D boxes `(A, B)` returned in float64."""
    dev = p_a.device
    pa = p_a.double()
    Ra = R_a.double()
    ca_loc = 0.5 * (bmin_a.double() + bmax_a.double())
    ha = 0.5 * (bmax_a.double() - bmin_a.double())
    ca_w = pa + torch.einsum('nij,nj->ni', Ra, ca_loc)

    pb = p_b.double()
    Rb = R_b.double()
    cb_loc = 0.5 * (bmin_b.double() + bmax_b.double())
    hb = 0.5 * (bmax_b.double() - bmin_b.double())
    cb_w = pb + torch.einsum('nij,nj->ni', Rb, cb_loc)

    # 1. Exact 15-axis SAT intersection test in float64
    diff_c = cb_w - ca_w
    axes_a = [Ra[:, :, i] for i in range(3)]
    axes_b = [Rb[:, :, j] for j in range(3)]
    sat_axes = list(axes_a) + list(axes_b)
    for ai in axes_a:
        for bj in axes_b:
            sat_axes.append(torch.cross(ai, bj, dim=-1))

    separated = torch.zeros((pa.shape[0],), dtype=torch.bool, device=dev)
    for ax in sat_axes:
        ax_n = ax.norm(dim=-1)
        valid_ax = ax_n > 1e-12
        u = ax / ax_n.clamp_min(1e-12).unsqueeze(-1)
        proj_d = (diff_c * u).sum(dim=-1).abs()
        rad_a = sum(ha[:, i] * (axes_a[i] * u).sum(dim=-1).abs() for i in range(3))
        rad_b = sum(hb[:, j] * (axes_b[j] * u).sum(dim=-1).abs() for j in range(3))
        separated = separated | (valid_ax & (proj_d > (rad_a + rad_b)))

    # 2. Construct exact 8 corners and 12 edges of Box A and Box B
    signs = torch.tensor(
        [[-1, -1, -1], [-1, -1, 1], [-1, 1, -1], [-1, 1, 1],
         [ 1, -1, -1], [ 1, -1, 1], [ 1, 1, -1], [ 1, 1, 1]],
        dtype=torch.float64, device=dev,
    )
    edge_pairs = torch.tensor(
        [[0, 1], [2, 3], [4, 5], [6, 7],
         [0, 2], [1, 3], [4, 6], [5, 7],
         [0, 4], [1, 5], [2, 6], [3, 7]],
        dtype=torch.long, device=dev,
    )

    va_loc = ca_loc[:, None, :] + signs[None, :, :] * ha[:, None, :]
    vb_loc = cb_loc[:, None, :] + signs[None, :, :] * hb[:, None, :]
    va_w = pa[:, None, :] + torch.einsum('nij,nkj->nki', Ra, va_loc)
    vb_w = pb[:, None, :] + torch.einsum('nij,nkj->nki', Rb, vb_loc)

    va_in_b = torch.einsum('nij,nkj->nki', Rb.transpose(-1, -2), va_w - cb_w[:, None, :])
    d_va_b = torch.clamp(va_in_b.abs() - hb[:, None, :], min=0.0).norm(dim=-1).amin(dim=-1)

    vb_in_a = torch.einsum('nij,nkj->nki', Ra.transpose(-1, -2), vb_w - ca_w[:, None, :])
    d_vb_a = torch.clamp(vb_in_a.abs() - ha[:, None, :], min=0.0).norm(dim=-1).amin(dim=-1)

    ea0 = va_w[:, edge_pairs[:, 0], :][:, :, None, :].expand(-1, 12, 12, 3)
    ea1 = va_w[:, edge_pairs[:, 1], :][:, :, None, :].expand(-1, 12, 12, 3)
    eb0 = vb_w[:, edge_pairs[:, 0], :][:, None, :, :].expand(-1, 12, 12, 3)
    eb1 = vb_w[:, edge_pairs[:, 1], :][:, None, :, :].expand(-1, 12, 12, 3)
    d_ee = _seg_to_seg_dist_3d_exact(ea0, ea1, eb0, eb1).amin(dim=(-1, -2))

    d_exact = torch.minimum(torch.minimum(d_va_b, d_vb_a), d_ee)
    return torch.where(separated, d_exact, torch.zeros_like(d_exact))


def _exact_ee_obj_surface_clearance_frame_s65l(
    dom: str,
    pos: torch.Tensor,    # (N, 7, 3)
    r6: torch.Tensor,     # (N, 7, 6)
    parts: torch.Tensor,  # (N, 7, 2, 6) [bmin_xyz, bmax_xyz]
    pmask: torch.Tensor,  # (N, 7, 2)
    is_obj: torch.Tensor, # (7,) bool
    is_ee: torch.Tensor,  # (7,) bool
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact per-domain EE-OBJ surface clearance (in scaled coordinates, float64) and center-to-center distance.

    Returns `(min_surf_gap_scaled_f64 (N,), min_center_dist_scaled_f64 (N,))` — kept in float64 through
    physical threshold comparison to avoid float32 rounding misclassification at boundary tolerances!
    """
    pos_d = pos.double()
    parts_d = parts.double()
    R = rot6_to_mat(ortho_rot6(r6.double()))  # (N, 7, 3, 3) float64
    n_roots = int(pos_d.shape[0])
    obj_ids = torch.nonzero(is_obj, as_tuple=False).squeeze(-1).tolist()
    ee_ids = torch.nonzero(is_ee, as_tuple=False).squeeze(-1).tolist()

    min_gap = torch.full((n_roots,), float('inf'), dtype=torch.float64, device=pos.device)
    min_ctr = torch.full((n_roots,), float('inf'), dtype=torch.float64, device=pos.device)

    for oi in obj_ids:
        p_o = pos_d[:, oi]
        R_o = R[:, oi]
        R_oT = R_o.transpose(-1, -2)
        for ei in ee_ids:
            p_e = pos_d[:, ei]
            R_e = R[:, ei]
            d_ctr = (p_e - p_o).norm(dim=-1)
            min_ctr = torch.minimum(min_ctr, d_ctr)

            if dom == 'pusht':
                p_e_in_o = torch.einsum('nij,nj->ni', R_oT, p_e - p_o)[:, :2]
                r_ee = 0.5 * (parts_d[:, ei, 0, 3] - parts_d[:, ei, 0, 0])
                for k in range(2):
                    vm = pmask[:, oi, k] > 0.5
                    if not bool(vm.any().item()):
                        continue
                    bmin = parts_d[:, oi, k, :2]
                    bmax = parts_d[:, oi, k, 3:5]
                    c = 0.5 * (bmin + bmax)
                    h = 0.5 * (bmax - bmin)
                    q = (p_e_in_o - c).abs() - h
                    d_box = torch.clamp(q, min=0.0).norm(dim=-1) + torch.clamp(q.max(dim=-1).values, max=0.0)
                    gap_k = d_box - r_ee
                    gap_k = torch.where(vm, gap_k, torch.full_like(gap_k, float('inf')))
                    min_gap = torch.minimum(min_gap, gap_k)
            elif dom == 'cw_pushing':
                p_e_in_o = torch.einsum('nij,nj->ni', R_oT, p_e - p_o)
                r_ee = 0.5 * (parts_d[:, ei, 0, 3] - parts_d[:, ei, 0, 0])
                for k in range(2):
                    vm = pmask[:, oi, k] > 0.5
                    if not bool(vm.any().item()):
                        continue
                    bmin = parts_d[:, oi, k, :3]
                    bmax = parts_d[:, oi, k, 3:6]
                    c = 0.5 * (bmin + bmax)
                    h = 0.5 * (bmax - bmin)
                    q = (p_e_in_o - c).abs() - h
                    d_box = torch.clamp(q, min=0.0).norm(dim=-1) + torch.clamp(q.max(dim=-1).values, max=0.0)
                    gap_k = d_box - r_ee
                    gap_k = torch.where(vm, gap_k, torch.full_like(gap_k, float('inf')))
                    min_gap = torch.minimum(min_gap, gap_k)
            else:
                for ko in range(2):
                    v_o = pmask[:, oi, ko] > 0.5
                    if not bool(v_o.any().item()):
                        continue
                    for ke in range(2):
                        v_e = pmask[:, ei, ke] > 0.5
                        vm = v_o & v_e
                        if not bool(vm.any().item()):
                            continue
                        d_obb = _exact_obb_to_obb_dist_3d(
                            p_o, R_o, parts_d[:, oi, ko, :3], parts_d[:, oi, ko, 3:6],
                            p_e, R_e, parts_d[:, ei, ke, :3], parts_d[:, ei, ke, 3:6],
                        )
                        gap_k = torch.where(vm, d_obb, torch.full_like(d_obb, float('inf')))
                        min_gap = torch.minimum(min_gap, gap_k)

    return min_gap, min_ctr


def compute_preroot_excitation_s65l(dom: str, d_cond: dict) -> dict:
    """Compute pre-root contact proximity & passive-object sliding excitation strictly from pre-root tensors.

    ONLY reads `ent_hist[:, 0:3]`, `hist_valid`, `role`, `parts`, `part_mask`.
    NEVER accesses `ent_fut`, `pro_fut`, `gt_contact_fut`, `valid_step_fut`, or any future tensor!
    """
    cfg = PREROOT_THRESHOLDS_S65L[dom]
    sc = float(cfg['scale_to_phys'])
    tau_s = float(cfg['tau_slide_phys'])
    tau_c = float(cfg['tau_contact_phys'])

    eh = d_cond['ent_hist'].double()        # (N, 3, 7, 18) preserved directly in float64!
    hv = d_cond['hist_valid'].float()       # (N, 3)
    role = d_cond['role'].float()           # (N, 7, 4)
    parts = d_cond['parts'].double()        # (N, 7, 2, 6) preserved directly in float64!
    pmask = d_cond['part_mask'].float()     # (N, 7, 2)
    n_roots = int(eh.shape[0])

    is_obj = role[0, :, 0] > 0.5
    is_ee = role[0, :, 1] > 0.5
    assert bool(is_obj.any()) and bool(is_ee.any())

    hv01 = ((hv[:, 0] > 0.5) & (hv[:, 1] > 0.5)).float()
    hv12 = ((hv[:, 1] > 0.5) & (hv[:, 2] > 0.5)).float()

    # Planar XY object displacement in physical units (excludes vertical drop settling)
    p_obj_phys = eh[:, :, is_obj, :3] * sc  # (N, 3, n_obj, 3)
    d01_xy = (p_obj_phys[:, 1, :, :2] - p_obj_phys[:, 0, :, :2]).norm(dim=-1).max(dim=-1).values * hv01
    d12_xy = (p_obj_phys[:, 2, :, :2] - p_obj_phys[:, 1, :, :2]).norm(dim=-1).max(dim=-1).values * hv12
    path_xy_phys = d01_xy + d12_xy

    # Exact per-domain EE-OBJ surface clearance & center-to-center distance across valid frames {0, 1, 2}
    gaps_surf = []
    dists_ctr = []
    for t_i in range(3):
        xt = eh[:, t_i]
        g_sc, d_sc = _exact_ee_obj_surface_clearance_frame_s65l(
            dom, xt[:, :, :3], xt[:, :, 3:9], parts, pmask, is_obj, is_ee,
        )
        g_eo = g_sc * sc
        d_eo = d_sc * sc
        fr_valid = hv[:, t_i] > 0.5
        g_eo = torch.where(fr_valid, g_eo, torch.full_like(g_eo, float('inf')))
        d_eo = torch.where(fr_valid, d_eo, torch.full_like(d_eo, float('inf')))
        gaps_surf.append(g_eo)
        dists_ctr.append(d_eo)

    min_surf_gap_phys = torch.stack(gaps_surf, dim=1).amin(dim=1)
    min_center_dist_phys = torch.stack(dists_ctr, dim=1).amin(dim=1)

    mask_slide = (path_xy_phys >= tau_s)
    mask_contact = (min_surf_gap_phys <= tau_c)
    mask_both = mask_slide & mask_contact
    mask_unexcited = ~mask_slide
    mask_unexcited_with_contact = mask_unexcited & mask_contact

    return dict(
        n_total=n_roots,
        unit=cfg['unit'],
        geom=cfg['geom'],
        tau_slide_phys=tau_s,
        tau_contact_phys=tau_c,
        path_xy_phys=path_xy_phys,
        d01_xy_phys=d01_xy,
        d12_xy_phys=d12_xy,
        min_surf_gap_phys=min_surf_gap_phys,
        min_center_dist_phys=min_center_dist_phys,
        masks=dict(
            full=torch.ones((n_roots,), dtype=torch.bool),
            excited_slide=mask_slide,
            excited_contact_and_slide=mask_both,
            unexcited_no_slide=mask_unexcited,
        ),
        counts=dict(
            full=n_roots,
            excited_slide=int(mask_slide.sum().item()),
            excited_contact=int(mask_contact.sum().item()),
            excited_contact_and_slide=int(mask_both.sum().item()),
            unexcited_no_slide=int(mask_unexcited.sum().item()),
            unexcited_no_slide_but_contact=int(mask_unexcited_with_contact.sum().item()),
        ),
    )


def _score_pose_subset_s65l(dom: str, d: dict, pose_p: torch.Tensor, mask: torch.Tensor) -> Optional[dict]:
    """Compute ExpB_v2 H1/H5 RMSE & R2 metrics restricted to boolean root mask `mask (N,)`."""
    n_sel = int(mask.sum().item())
    if n_sel == 0:
        return None
    idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
    role = d['role'][0]
    is_obj = role[:, 0] > 0.5
    is_ee = role[:, 1] > 0.5
    x0 = d['ent_hist'][idx, 2:3].float()
    pt = d['ent_fut'][idx].float()
    pp = pose_p[idx].float()
    vs = d['valid_step_fut'][idx] > 0.5
    spec = GOAL_TOL_PHYS_S59[dom]
    phys_mul = float(spec['scale_to_phys']) * (100.0 if spec['unit'] == 'm' else 1.0)

    out = dict(n_samples=n_sel)
    for h_idx, h_tag in ((0, 'H1'), (4, 'H5')):
        vh = vs[:, :, h_idx]
        if int(vh.sum().item()) == 0:
            out[h_tag] = None
            continue
        dp_obj_p = (pp[:, :, h_idx, is_obj, :3] - x0[:, :, is_obj, :3])[vh]
        dp_obj_t = (pt[:, :, h_idx, is_obj, :3] - x0[:, :, is_obj, :3])[vh]
        dp_ee_p = (pp[:, :, h_idx, is_ee, :3] - x0[:, :, is_ee, :3])[vh]
        dp_ee_t = (pt[:, :, h_idx, is_ee, :3] - x0[:, :, is_ee, :3])[vh]

        obj_disp_rmse = float((dp_obj_p - dp_obj_t).pow(2).mean().sqrt().item())
        ee_disp_rmse = float((dp_ee_p - dp_ee_t).pow(2).mean().sqrt().item())

        ep_l, et_l = [], []
        for ba, bb in ((0, 1), (0, 2), (1, 2)):
            vp = vs[:, ba, h_idx] & vs[:, bb, h_idx]
            if int(vp.sum().item()) > 0:
                ep_l.append((pp[:, ba, h_idx, is_obj, :3] - pp[:, bb, h_idx, is_obj, :3])[vp])
                et_l.append((pt[:, ba, h_idx, is_obj, :3] - pt[:, bb, h_idx, is_obj, :3])[vp])
        ep_all = torch.cat(ep_l, dim=0)
        et_all = torch.cat(et_l, dim=0)
        obj_eff_rmse = float((ep_all - et_all).pow(2).mean().sqrt().item())
        obj_eff_r2 = float(_r2_flat(ep_all, et_all))

        out[h_tag] = dict(
            n_samples=n_sel,
            obj_disp_rmse_scaled=obj_disp_rmse,
            obj_disp_rmse_phys=obj_disp_rmse * phys_mul,
            ee_disp_rmse_scaled=ee_disp_rmse,
            ee_disp_rmse_phys=ee_disp_rmse * phys_mul,
            obj_eff_rmse_scaled=obj_eff_rmse,
            obj_eff_rmse_phys=obj_eff_rmse * phys_mul,
            obj_eff_r2=obj_eff_r2,
        )
    return out


def _build_paired_swap_donors_s65l(
    target_mask: torch.Tensor,
    opp_mask: Optional[torch.Tensor],
    ep_seed_cond: torch.Tensor,
    ep_seed_opp: Optional[torch.Tensor],
    shift: int = 1,
) -> Tuple[Optional[torch.Tensor], int]:
    """Build ONE single paired donor index vector `(n_target,)` shared identically by `z_swap_same` & `z_swap_cross`.

    Guarantees (when opposite condition exists):
      1. `ep_seed_cond` and `ep_seed_opp` are strictly identical (verified by assertion).
      2. Every donor index `j` belongs to the exact common donor intersection `target_mask & opp_mask`
         (ZERO fallback to `full`!).
      3. Every target `i` receives a donor `j != i` with identical `ep_seed` in BOTH `cond` (`z_swap_same`)
         and `opp` (`z_swap_cross`), cleanly isolating ONLY the physics/gain regime swap!
      4. If `opp_mask is None` or `|don_pool| < 2`, returns `(None, n_pool)` -> strictly skips cross-swap!
    """
    if opp_mask is None or ep_seed_opp is None:
        return None, 0
    assert torch.equal(ep_seed_cond, ep_seed_opp), 'Opposite conditions must share exact ep_seed ordering!'
    tgt_idx = torch.nonzero(target_mask, as_tuple=False).squeeze(-1)
    don_pool_mask = target_mask & opp_mask
    pool_idx = torch.nonzero(don_pool_mask, as_tuple=False).squeeze(-1)
    n_t = int(tgt_idx.numel())
    n_p = int(pool_idx.numel())
    if n_t == 0 or n_p < 2:
        return None, n_p

    out = []
    for k in range(n_t):
        ti = int(tgt_idx[k].item())
        cand = int(pool_idx[(k + int(shift)) % n_p].item())
        if cand == ti:
            cand = int(pool_idx[(k + int(shift) + 1) % n_p].item())
        assert cand != ti
        out.append(cand)
    don_idx = torch.tensor(out, dtype=torch.long)
    assert bool((don_idx != tgt_idx).all().item())
    assert bool(target_mask[don_idx].all().item()) and bool(opp_mask[don_idx].all().item())
    assert torch.equal(ep_seed_cond[don_idx], ep_seed_opp[don_idx])
    return don_idx, n_p


def _index_dataset(d: dict, idx: torch.Tensor) -> dict:
    n = int(len(d['domain_id']))
    return {k: (v[idx] if torch.is_tensor(v) and v.shape[0] == n else v) for k, v in d.items()}


@torch.no_grad()
def _predict_whatif_swap_s65l(
    model,
    d_target: dict,
    device: torch.device,
    d_donor: Optional[dict] = None,
    recompute_prior_g: bool = True,
) -> Tuple[torch.Tensor, float]:
    """Predict with a WhatIf B1/v9.2 model using strict prospective whitelist, optionally swapping `(z_kin, z_con)`
    from `d_donor` with explicit control over consistent `prior_g` recomputation."""
    model.eval()
    ps = []
    max_pg_delta = 0.0
    n = int(len(d_target['domain_id']))
    for lo in range(0, n, 32):
        hi = min(n, lo + 32)
        b = {k: d_target[k][lo:hi].to(device) for k in PROSPECTIVE_INPUT_WHITELIST_S65L if k in d_target}
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
            if d_donor is None:
                out = model.forward_batch(b, gate_soft=0.25, gate_warmup=False, return_inv=False)
            else:
                attr, valid = extract_attr_s57(b)
                cache = model.abduct_cached(
                    b['ent_hist'], b['pro_hist'], b['act_hist_node'], attr, valid, b['domain_id'],
                    prev_mem=None, hist_valid=b.get('hist_valid', None),
                )
                bd = {k: d_donor[k][lo:hi].to(device) for k in PROSPECTIVE_INPUT_WHITELIST_S65L if k in d_donor}
                attr_d, valid_d = extract_attr_s57(bd)
                cache_d = model.abduct_cached(
                    bd['ent_hist'], bd['pro_hist'], bd['act_hist_node'], attr_d, valid_d, bd['domain_id'],
                    prev_mem=None, hist_valid=bd.get('hist_valid', None),
                )
                pg_old = cache['prior_g'].detach().float()
                cache = dict(cache)
                cache['z_kin'] = cache_d['z_kin']
                cache['z_con'] = cache_d['z_con']
                if recompute_prior_g:
                    pg_new = recompute_prior_g_s65l(
                        model, b['ent_hist'][:, 2], cache['h_con0'], cache['z_con'],
                        attr, cache['dom_emb_bn'], cache['m_contact'],
                    )
                    cache['prior_g'] = pg_new
                    max_pg_delta = max(max_pg_delta, float((pg_new.float() - pg_old).abs().max().item()))
                out = model.rollout_from_cache(
                    b['ent_hist'][:, 2], b['pro_hist'][:, 2], b['a_node_seq'], attr, valid, b['domain_id'],
                    cache, gate_soft=0.25, gate_warmup=False, return_inv=False,
                )
        ps.append(out['pose'].float().cpu())
    return torch.cat(ps, dim=0), float(max_pg_delta)


def load_existing_model_for_expB_s65l(name: str, dev: torch.device, seed: int = 6501):
    """Load any existing completed model (WhatIf B1 family, Stage 65h/65g/65l, or canonical JEPA baselines)."""
    if name == 'b1_canon':
        ck = torch.load(RES_S65D / 'wm_s65d_tierB1_no_eng_geom_no_inv.pt', map_location='cpu', weights_only=False)
        m = AblationWhatIfV92Tier(**ck['model_cfg']).to(dev)
        m.load_state_dict(ck['state_dict'], strict=True)
        return m.eval(), True, dict(family='whatif_b1', source='stage65d', steps=5000, use_dom_emb=True, hdrop=0.0)
    if name == 'ab_v92_no_inv':
        m, _, _ = load_any_v92_model('ab_v92_no_inv', dev)
        return m.eval(), True, dict(family='whatif_v92', source='stage65', steps=5000, use_dom_emb=True, hdrop=0.0)
    if name in ('b1_no_dom_emb', 'b1_no_dom_emb_hdrop', 'b1_no_dom_emb_phys_abd', 'b1_numerics_min'):
        m, ck = load_b1_ablation_s65f(name, dev, seed=seed)
        return m.eval(), True, dict(family='whatif_b1', source='stage65f', steps=int(ck.get('steps', 5000)),
                                     use_dom_emb=bool(ck['model_cfg']['use_dom_emb']),
                                     hdrop=float(ck['model_cfg'].get('train_hist_drop_prob', 0.0)))
    if name == 'b1_numerics_min_no_dom_emb_hdrop':
        m, ck = load_combo_model_s65h(dev, seed=seed)
        return m.eval(), True, dict(family='whatif_b1', source='stage65h', steps=int(ck.get('steps', 5000)),
                                     use_dom_emb=False, hdrop=0.10)
    if name in ('b1_nodom_oldphys_5k', 'b1_nodom_5xphys_5k', 'b1_nodom_5xphys_20k', 'b1_oldphys_5k', 'b1_5xphys_5k', 'b1_5xphys_20k', 'b1_nodom_oldfixed_20k'):
        m, ck = load_scale_arm_s65g(name, dev, seed=seed)
        return m.eval(), True, dict(family='whatif_b1', source='stage65g', steps=int(ck['steps']),
                                     best_step=int(ck['best_step']), use_dom_emb=bool(ck['model_cfg']['use_dom_emb']),
                                     data_regime=ck['spec']['data_regime'], hdrop=0.0)
    if name in ARMS_S65L:
        m, ck = load_model_s65l(name, dev, seed=seed)
        return m.eval(), True, dict(family='whatif_b1', source='stage65l', steps=int(ck['steps']),
                                     best_step=int(ck['best_step']), use_dom_emb=False,
                                     hdrop=float(ck['train_hist_drop_prob']),
                                     abduct_loss_weight=float(ck['abduct_loss_weight']))
    if name in ('fork_jepa_s65d_5k_matched', 'lewm_s65d_5k'):
        jm, jrd, _ = load_aligned_baseline_s65d(name, dev)
        return (jm.eval(), jrd.eval()), False, dict(family='jepa', source='stage65d', steps=5000)
    if name == 'cf_jepa_s65d_5k_prospective':
        cm, _, _ = load_aligned_baseline_s65d('cf_jepa_s65d_5k', dev)
        return cm.eval(), False, dict(family='cf_jepa', source='stage65d', steps=5000)
    raise ValueError(f'Unknown model={name}')


def verify_expB_preroot_s65l(device: str = 'cuda:0', seed: int = 6501, gpu_uuid: Optional[str] = None) -> dict:
    """Verify zero future leakage in pre-root slicing, exact PushT geometry (seed 9840012), exact 3D OBB-OBB
    geometry (1-deg tilt counterexample), exact paired donor isolation (100% seed match), GPU ECC, and `prior_g` recompute."""
    dev = torch.device(device)
    RES_S65L.mkdir(parents=True, exist_ok=True)
    verify_ecc_p = RES_S65L / f'ecc_anomaly_ws1_verify_s{int(seed)}.json'
    ecc_trace = []
    ecc_start = resolve_and_assert_cuda_gpu_s65l(
        dev, gpu_uuid=gpu_uuid, event='start', ecc_trace=ecc_trace,
        anomaly_save_path=verify_ecc_p, context='ws1_verify_start',
    )
    gpu_ref = ecc_start['uuid'] if ecc_start is not None else gpu_uuid
    ds_all = torch.load(RES_S65E / 'expB_datasets_v2_n128_s65e.pt', map_location='cpu', weights_only=False)

    # 1. Strict zero-future-leakage & exact ep_seed ordering across ALL 4 domains
    leak_checks = {}
    counts_summary = {}
    for dom in EXP_B_DOMAINS:
        counts_summary[dom] = {}
        ref_seeds = ds_all[dom]['id']['ep_seed']
        for cond, d in ds_all[dom].items():
            assert torch.equal(d['ep_seed'], ref_seeds), f'ep_seed mismatch in {dom}/{cond}!'
            ex_orig = compute_preroot_excitation_s65l(dom, d)
            counts_summary[dom][cond] = ex_orig['counts']
            if cond == 'id':
                d_corrupt = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in d.items()}
                d_corrupt['ent_fut'] = torch.randn_like(d_corrupt['ent_fut']) * 99.0
                d_corrupt['pro_fut'] = torch.randn_like(d_corrupt['pro_fut']) * 99.0
                d_corrupt['gt_contact_fut'] = torch.zeros_like(d_corrupt['gt_contact_fut'])
                d_corrupt['valid_step_fut'] = torch.zeros_like(d_corrupt['valid_step_fut'])
                ex_cor = compute_preroot_excitation_s65l(dom, d_corrupt)
                for mk in ex_orig['masks']:
                    assert torch.equal(ex_orig['masks'][mk], ex_cor['masks'][mk]), f'Future leakage on {dom}/{mk}!'
                leak_checks[dom] = dict(future_corruption_mask_identical=True, counts_id=ex_orig['counts'])

    # 2. Exact PushT contact geometry check on Codex-flagged seed 9840012 (`persistent_gain_high`)
    d_pg = ds_all['pusht']['persistent_gain_high']
    ex_pg = compute_preroot_excitation_s65l('pusht', d_pg)
    idx_984 = int((d_pg['ep_seed'] == 9840012).nonzero(as_tuple=False).squeeze(-1).item())
    gap_984 = float(ex_pg['min_surf_gap_phys'][idx_984].item())
    in_contact_984 = bool(ex_pg['masks']['excited_contact_and_slide'][idx_984].item())
    assert gap_984 > 20.0 and not in_contact_984, (
        f'PushT seed 9840012 false contact! expected exact circle-to-T gap ~23.32px, got {gap_984:.3f}px'
    )

    # 2b. Exact 3D OBB-to-OBB geometry check on Codex-flagged 1-deg Z-rotation counterexample (FetchPush scale=0.2m)
    ang_rad = float(np.deg2rad(1.0))
    pa_t = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32)
    pb_t = torch.tensor([[0.0, 0.2765, 0.0]], dtype=torch.float32)
    Ra_t = torch.eye(3, dtype=torch.float32).unsqueeze(0)
    Rb_t = torch.tensor(
        [[[np.cos(ang_rad), -np.sin(ang_rad), 0.0],
          [np.sin(ang_rad),  np.cos(ang_rad), 0.0],
          [0.0, 0.0, 1.0]]],
        dtype=torch.float32,
    )
    bmin_t = torch.tensor([[-0.1, -0.1, -0.1]], dtype=torch.float32)
    bmax_t = torch.tensor([[ 0.1,  0.1,  0.1]], dtype=torch.float32)
    obb_dist_sc = float(_exact_obb_to_obb_dist_3d(pa_t, Ra_t, bmin_t, bmax_t, pb_t, Rb_t, bmin_t, bmax_t)[0].item())
    obb_dist_mm = obb_dist_sc * float(PREROOT_THRESHOLDS_S65L['fetch_push']['scale_to_phys']) * 1000.0
    assert abs(obb_dist_mm - 14.9539) < 0.01 and obb_dist_mm <= 15.0, (
        f'Exact 3D OBB-OBB 1-deg counterexample failed: got {obb_dist_mm:.4f} mm (expected ~14.954 mm <= 15.0 mm)'
    )
    # 2c. Cancellation-free near-parallel segment check (Codex Round-5 counterexample: exact dist == 0.0!)
    seg_ce = float(_seg_to_seg_dist_3d_exact(
        torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float64),
        torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64),
        torch.tensor([[0.25, -1e-9, 0.0]], dtype=torch.float64),
        torch.tensor([[1.25,  1e-9, 0.0]], dtype=torch.float64),
    )[0].item())
    assert seg_ce < 1e-15, f'Near-parallel segment cancellation check failed: got {seg_ce}'

    # 3. Verify EXACT paired donor builder on cw_pushing (100% seed match between z_swap_same & z_swap_cross, zero fallback!)
    d_fl = ds_all['cw_pushing']['frozen_friction_low']
    d_fh = ds_all['cw_pushing']['frozen_friction_high']
    ex_fl = compute_preroot_excitation_s65l('cw_pushing', d_fl)
    ex_fh = compute_preroot_excitation_s65l('cw_pushing', d_fh)
    m_fl = ex_fl['masks']['excited_slide']
    m_fh = ex_fh['masks']['excited_slide']
    don_paired, n_pool = _build_paired_swap_donors_s65l(m_fl, m_fh, d_fl['ep_seed'], d_fh['ep_seed'], shift=1)
    assert don_paired is not None and n_pool >= 2
    assert bool(m_fl[don_paired].all().item()) and bool(m_fh[don_paired].all().item())
    assert torch.equal(d_fl['ep_seed'][don_paired], d_fh['ep_seed'][don_paired])
    # Also verify zero fallback when opp is None or intersection < 2
    don_none, _ = _build_paired_swap_donors_s65l(m_fl, None, d_fl['ep_seed'], None, shift=1)
    don_empty, _ = _build_paired_swap_donors_s65l(m_fl, torch.zeros_like(m_fl), d_fl['ep_seed'], d_fh['ep_seed'], shift=1)
    assert don_none is None and don_empty is None

    # 4. Verify `prior_g` recomputation changes `prior_g` during latent swap on `b1_nodom_5xphys_20k`
    m_20k, is_wi, _ = load_existing_model_for_expB_s65l('b1_nodom_5xphys_20k', dev, seed=seed)
    assert is_wi
    d_sub = _index_dataset(d_fl, torch.arange(16))
    d_don = _index_dataset(d_fh, torch.arange(16))
    p_leg, pg_d_leg = _predict_whatif_swap_s65l(m_20k, d_sub, dev, d_donor=d_don, recompute_prior_g=False)
    p_rep, pg_d_rep = _predict_whatif_swap_s65l(m_20k, d_sub, dev, d_donor=d_don, recompute_prior_g=True)
    pose_diff_reprior = float((p_rep - p_leg).abs().max().item())
    assert pg_d_leg == 0.0 and pg_d_rep > 1e-4 and pose_diff_reprior > 1e-5
    del m_20k
    torch.cuda.empty_cache()

    resolve_and_assert_cuda_gpu_s65l(
        dev, gpu_uuid=gpu_ref, event='end', ecc_trace=ecc_trace,
        anomaly_save_path=verify_ecc_p, context='ws1_verify_end',
    )

    rep = dict(
        verified_at=time.strftime('%Y-%m-%d %H:%M:%S +08'),
        ecc_trace=ecc_trace,
        thresholds=PREROOT_THRESHOLDS_S65L,
        future_leakage_checks=leak_checks,
        pusht_seed_9840012_exact_geom_check=dict(
            ep_seed=9840012,
            exact_circle_to_T_min_gap_px=gap_984,
            in_excited_contact_and_slide=in_contact_984,
            pass_flag=True,
        ),
        fetch_exact_obb_1deg_counterexample_check=dict(
            exact_obb_gap_mm=obb_dist_mm,
            tau_contact_mm=15.0,
            is_contact=bool(obb_dist_mm <= 15.0),
            near_parallel_seg_counterexample_dist=seg_ce,
            pass_flag=True,
        ),
        paired_donor_swap_check=dict(
            cw_pushing_fl_fh_common_excited_pool=int(n_pool),
            same_and_cross_donor_seed_match_frac=1.0,
            no_fallback_on_empty_or_none_opp=True,
            pass_flag=True,
        ),
        prior_g_recompute_check=dict(
            legacy_prior_g_delta=pg_d_leg,
            reprior_prior_g_delta=pg_d_rep,
            pose_max_abs_diff_reprior_vs_legacy=pose_diff_reprior,
            pass_flag=True,
        ),
        per_domain_condition_counts=counts_summary,
        all_checks_pass=True,
    )
    out_p = RES_S65L / 'verify_ws1_expB_preroot_s65l.json'
    dump_strict_json(out_p, rep)
    print(
        f'[VERIFY-WS1-EXPB-PREROOT] ALL PASS -> {out_p} '
        f'(seed9840012_gap={gap_984:.2f}px, paired_pool={n_pool}, pg_delta={pg_d_rep:.4f})',
        flush=True,
    )
    return rep


def _summarize_slice_across_domains(
    per_dom_cond: dict,
    phys_sanity: dict,
    slice_name: str,
    dom_filter: Tuple[str, ...],
    has_zswap: bool,
    require_complete_filter: bool = False,
) -> dict:
    """Aggregate condition & EXACT paired common-seed interaction metrics across `dom_filter`.

    When `require_complete_filter=True` (used for `common_3dom`), refuses to emit misleading 3-domain
    aggregates if fewer than `len(dom_filter)` domains are present, marking `common_3dom_complete=False`!
    """
    summary_by_cond = {}
    for cond in EXP_B_CONDITIONS:
        doms_c = []
        for dom in dom_filter:
            if cond in per_dom_cond.get(dom, {}) and phys_sanity[dom][cond]['active']:
                rec = per_dom_cond[dom][cond]['slices'].get(slice_name)
                if rec is not None and rec.get('H1') is not None and rec.get('H5') is not None:
                    doms_c.append(dom)
        complete_flag = (len(doms_c) == len(dom_filter)) if require_complete_filter else (len(doms_c) > 0)
        sum_c = dict(
            expected_n_domains=len(dom_filter),
            n_domains=len(doms_c),
            domains=doms_c,
            complete_domain_coverage=bool(complete_flag),
            per_domain_n={d: int(per_dom_cond[d][cond]['slices'][slice_name]['n_samples']) for d in doms_c},
            per_domain_paired_fresh_n={
                d: int(per_dom_cond[d][cond]['slices'][slice_name].get('n_common_seeds_with_fresh', 0))
                for d in doms_c
            },
        )
        if doms_c and complete_flag:
            for h_tag in ('H1', 'H5'):
                sample_rec = per_dom_cond[doms_c[0]][cond]['slices'][slice_name][h_tag]
                sum_c[h_tag] = dict(modes={}, deltas={}, paired_interactions={})
                for mk in sample_rec['modes'].keys():
                    vals_m = [per_dom_cond[d][cond]['slices'][slice_name][h_tag]['modes'].get(mk) for d in doms_c]
                    if all(v is not None for v in vals_m):
                        sum_c[h_tag]['modes'][mk] = {
                            k: float(np.mean([v[k] for v in vals_m]))
                            for k in ('obj_disp_rmse_scaled', 'ee_disp_rmse_scaled', 'obj_eff_rmse_scaled', 'obj_eff_r2')
                        }
                for dk in sample_rec['deltas'].keys():
                    vals_d = [per_dom_cond[d][cond]['slices'][slice_name][h_tag]['deltas'].get(dk) for d in doms_c]
                    if all(v is not None for v in vals_d):
                        sum_c[h_tag]['deltas'][dk] = float(np.mean(vals_d))
                for pk in sample_rec.get('paired_interactions', {}).keys():
                    vals_p = [per_dom_cond[d][cond]['slices'][slice_name][h_tag].get('paired_interactions', {}).get(pk) for d in doms_c]
                    if all(v is not None for v in vals_p):
                        sum_c[h_tag]['paired_interactions'][pk] = float(np.mean(vals_p))
        summary_by_cond[cond] = sum_c

    interaction = {}
    for h_tag in ('H1', 'H5'):
        sc = summary_by_cond
        if require_complete_filter and not sc.get('fresh_disturbance', {}).get('complete_domain_coverage', False):
            interaction[h_tag] = dict(
                common_3dom_complete=False,
                active_fresh_domains=sc.get('fresh_disturbance', {}).get('domains', []),
                note='Fewer than 3 common domains have valid samples on this slice; inspect per_domain directly.',
            )
            continue
        if not sc.get('fresh_disturbance', {}).get(h_tag):
            continue
        inter_h = dict(
            common_3dom_complete=bool(len(dom_filter) == 3) if require_complete_filter else None,
            interaction_pairing_rule='exact_common_seed_per_domain_then_equal_domain_mean',
        )
        if sc.get('id', {}).get(h_tag):
            inter_h['id_full_obj_eff_r2'] = float(sc['id'][h_tag]['modes']['full_history']['obj_eff_r2'])
            inter_h['id_full_obj_eff_rmse'] = float(sc['id'][h_tag]['modes']['full_history']['obj_eff_rmse_scaled'])

        # Frozen physics (4 conditions) — using EXACT paired common-seed interactions!
        if all(sc.get(c, {}).get(h_tag) for c in FROZEN_PHYS_CONDS):
            inter_h['frozen_phys_mean_full_obj_eff_r2'] = float(np.mean([sc[c][h_tag]['modes']['full_history']['obj_eff_r2'] for c in FROZEN_PHYS_CONDS]))
            inter_h['frozen_phys_mean_full_obj_eff_rmse'] = float(np.mean([sc[c][h_tag]['modes']['full_history']['obj_eff_rmse_scaled'] for c in FROZEN_PHYS_CONDS]))
            inter_h['frozen_phys_mean_dHist_obj_eff'] = float(np.mean([sc[c][h_tag]['deltas']['delta_hist_obj_eff'] for c in FROZEN_PHYS_CONDS]))
            inter_h['fresh_dHist_obj_eff'] = float(sc['fresh_disturbance'][h_tag]['deltas']['delta_hist_obj_eff'])
            if all('paired_I_hist_obj_eff' in sc[c][h_tag]['paired_interactions'] for c in FROZEN_PHYS_CONDS):
                inter_h['I_hist_phys_obj_eff'] = float(np.mean([sc[c][h_tag]['paired_interactions']['paired_I_hist_obj_eff'] for c in FROZEN_PHYS_CONDS]))
                inter_h['I_hist_phys_obj_disp'] = float(np.mean([sc[c][h_tag]['paired_interactions']['paired_I_hist_obj_disp'] for c in FROZEN_PHYS_CONDS]))
            if has_zswap:
                for suf in ('legacy', 'reprior'):
                    kp = f'paired_I_z_idtwin_{suf}_obj_eff'
                    k_zd = f'delta_zswap_{suf}_obj_disp'
                    k_ze = f'delta_zswap_{suf}_obj_eff'
                    if all(kp in sc[c][h_tag]['paired_interactions'] for c in FROZEN_PHYS_CONDS):
                        inter_h[f'I_z_idtwin_phys_{suf}_obj_eff'] = float(np.mean([sc[c][h_tag]['paired_interactions'][kp] for c in FROZEN_PHYS_CONDS]))
                    if all(k_zd in sc[c][h_tag]['deltas'] for c in FROZEN_PHYS_CONDS):
                        inter_h[f'zswap_phys_{suf}_obj_disp'] = float(np.mean([sc[c][h_tag]['deltas'][k_zd] for c in FROZEN_PHYS_CONDS]))
                    if all(k_ze in sc[c][h_tag]['deltas'] for c in FROZEN_PHYS_CONDS):
                        inter_h[f'zswap_phys_{suf}_obj_eff'] = float(np.mean([sc[c][h_tag]['deltas'][k_ze] for c in FROZEN_PHYS_CONDS]))

        # Persistent gain (low + high) — using EXACT paired common-seed interactions!
        if sc.get('persistent_gain_low', {}).get(h_tag) and sc.get('persistent_gain_high', {}).get(h_tag):
            pgl, pgh = sc['persistent_gain_low'][h_tag], sc['persistent_gain_high'][h_tag]
            inter_h['persistent_gain_mean_dHist_obj_eff'] = float(0.5 * (pgl['deltas']['delta_hist_obj_eff'] + pgh['deltas']['delta_hist_obj_eff']))
            inter_h['persistent_gain_mean_dHist_ee_disp'] = float(0.5 * (pgl['deltas']['delta_hist_ee_disp'] + pgh['deltas']['delta_hist_ee_disp']))
            if 'paired_I_hist_obj_eff' in pgl['paired_interactions'] and 'paired_I_hist_obj_eff' in pgh['paired_interactions']:
                inter_h['I_hist_gain_obj_eff'] = float(0.5 * (pgl['paired_interactions']['paired_I_hist_obj_eff'] + pgh['paired_interactions']['paired_I_hist_obj_eff']))
                inter_h['I_hist_gain_ee_disp'] = float(0.5 * (pgl['paired_interactions']['paired_I_hist_ee_disp'] + pgh['paired_interactions']['paired_I_hist_ee_disp']))
            if has_zswap:
                for suf in ('legacy', 'reprior'):
                    kp = f'paired_I_z_idtwin_{suf}_obj_eff'
                    k_zg = f'delta_zswap_{suf}_ee_disp'
                    if kp in pgl['paired_interactions'] and kp in pgh['paired_interactions']:
                        inter_h[f'I_z_idtwin_gain_{suf}_obj_eff'] = float(0.5 * (pgl['paired_interactions'][kp] + pgh['paired_interactions'][kp]))
                    if k_zg in pgl['deltas'] and k_zg in pgh['deltas']:
                        inter_h[f'zswap_gain_{suf}_ee_disp'] = float(0.5 * (pgl['deltas'][k_zg] + pgh['deltas'][k_zg]))
        interaction[h_tag] = inter_h

    return dict(summary_by_condition=summary_by_cond, interaction_summary=interaction)


def _atomic_merge_ws1_aggregate_s65l(agg_path: Path, protocol: dict, preroot_counts: dict, model_name: str, model_entry: dict):
    """Race-free per-model merge into aggregate JSON using `fcntl.flock` + atomic temp-file replace."""
    agg_path.parent.mkdir(parents=True, exist_ok=True)
    lock_p = agg_path.with_suffix('.lock')
    with lock_p.open('w', encoding='utf-8') as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            agg = json.loads(agg_path.read_text(encoding='utf-8')) if agg_path.exists() else dict(
                protocol=protocol,
                preroot_sample_stats=preroot_counts,
                models={},
            )
            agg['protocol'] = protocol
            agg['preroot_sample_stats'] = preroot_counts
            agg.setdefault('models', {})[model_name] = model_entry
            agg['updated_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
            tmp_p = agg_path.with_suffix('.json.tmp')
            dump_strict_json(tmp_p, agg)
            os.replace(tmp_p, agg_path)
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def eval_expB_preroot_models_s65l(
    models: Optional[List[str]] = None,
    seed: int = 6501,
    device: str = 'cuda:0',
    out_path: Optional[Path] = None,
    gpu_uuid: Optional[str] = None,
) -> dict:
    """Re-evaluate existing (and newly trained) models on ExpB_v2 across full set & pre-root excitation slices."""
    dev = torch.device(device)
    RES_S65L.mkdir(parents=True, exist_ok=True)
    ecc_anomaly_p = RES_S65L / f'ecc_anomaly_ws1_eval_s{int(seed)}_pid{os.getpid()}.json'
    ecc_trace = []
    gpu_start = resolve_and_assert_cuda_gpu_s65l(
        dev, gpu_uuid=gpu_uuid, event='start', ecc_trace=ecc_trace,
        anomaly_save_path=ecc_anomaly_p, context='ws1_eval_start',
    )
    gpu_ref = gpu_start['uuid'] if gpu_start is not None else gpu_uuid

    ds_p = RES_S65E / 'expB_datasets_v2_n128_s65e.pt'
    base_p = RES_S65E / 'expB_unobserved_physics_v2_n128_s65e.json'
    ds_all = torch.load(ds_p, map_location='cpu', weights_only=False)
    phys_sanity = json.loads(base_p.read_text(encoding='utf-8'))['physics_sanity']

    # Precompute strictly pre-root excitation masks ONCE across all domains & conditions
    preroot_info = {}
    preroot_counts = {}
    for dom in EXP_B_DOMAINS:
        preroot_info[dom] = {}
        preroot_counts[dom] = {}
        ref_seeds = ds_all[dom]['id']['ep_seed']
        for cond, d in ds_all[dom].items():
            assert torch.equal(d['ep_seed'], ref_seeds), f'ep_seed ordering mismatch on {dom}/{cond}'
            ex = compute_preroot_excitation_s65l(dom, d)
            preroot_info[dom][cond] = ex
            preroot_counts[dom][cond] = dict(
                counts=ex['counts'],
                path_xy_q25=float(torch.quantile(ex['path_xy_phys'], 0.25).item()),
                path_xy_q50=float(torch.quantile(ex['path_xy_phys'], 0.50).item()),
                path_xy_q75=float(torch.quantile(ex['path_xy_phys'], 0.75).item()),
                surf_gap_q50=float(ex['min_surf_gap_phys'].median().item()),
            )

    default_existing = [
        'b1_canon',
        'b1_no_dom_emb',
        'b1_no_dom_emb_hdrop',
        'b1_no_dom_emb_phys_abd',
        'b1_numerics_min',
        'b1_numerics_min_no_dom_emb_hdrop',
        'b1_nodom_oldphys_5k',
        'b1_nodom_5xphys_5k',
        'b1_nodom_5xphys_20k',
        'b1_5xphys_5k',
        'ab_v92_no_inv',
        'cf_jepa_s65d_5k_prospective',
        'fork_jepa_s65d_5k_matched',
        'lewm_s65d_5k',
    ]
    req_models = list(models) if models else default_existing
    out_p = Path(out_path) if out_path is not None else (RES_S65L / f'ws1_expB_v2_preroot_eval_s{int(seed)}.json')

    protocol = dict(
        dataset=str(ds_p),
        seed=int(seed),
        domains=list(EXP_B_DOMAINS),
        common_3doms=list(COMMON_3DOMS_EXPB),
        conditions=list(EXP_B_CONDITIONS),
        thresholds=PREROOT_THRESHOLDS_S65L,
        slice_definitions=dict(
            full='All 128 ExpB_v2 roots per domain/condition.',
            excited_slide='Strictly pre-root passive-object planar XY path length across valid history transitions (t-2->t-1->t) >= tau_slide_phys (0.02 m for Fetch/CW, 15.0 px for PushT). Captures both active contact pushing and post-impact free sliding.',
            excited_contact_and_slide='Strictly pre-root excited_slide AND minimum pre-root exact geometric EE-OBJ surface clearance across valid frames {t-2,t-1,t} <= tau_contact_phys (0.015 m for Fetch/CW, 10.0 px for PushT; PushT: 2D circle-to-2-OBB, CW: 3D sphere-to-OBB, Fetch: 3D OBB-to-OBB).',
            unexcited_no_slide='Complement (d_slide_xy_phys < tau_slide_phys), strictly meaning below pre-root planar sliding displacement threshold (NOT asserting zero physical info, as near-contact roots without >=tau_slide motion may still reside here). Reported per domain where n >= 4.',
        ),
        zero_future_leakage_scope='Pre-root slicing masks depend strictly on pre-root tensors (ent_hist[:,0:3], hist_valid, role, parts, part_mask). Upstream Stage 65e benchmark seed curation used future contact/H5 validity when constructing the frozen cache.',
        paired_donor_policy='On every slice, z_swap_same and z_swap_cross share the EXACT SAME paired donor ep_seed vector drawn strictly from (mask_s[cond] & mask_s[opp]) with donor != self; zero fallback to full; omitted when opp is None or |don_pool| < 2.',
        paired_interaction_policy='All I_hist_* and I_z_idtwin_* interaction metrics contrast cond vs fresh_disturbance on the EXACT common-seed mask per domain before averaging across domains.',
        prior_g_recompute_note='Both legacy (fixed prior_g) and reprior (recompute_prior_g_s65l) latent swaps are reported side-by-side.',
    )

    slice_names = ('full', 'excited_slide', 'excited_contact_and_slide', 'unexcited_no_slide')
    for mname in req_models:
        t0 = time.monotonic()
        model_obj, is_whatif, meta = load_existing_model_for_expB_s65l(mname, dev, seed=seed)
        per_dom = {}
        max_pg_delta_all = 0.0

        for dom in EXP_B_DOMAINS:
            per_dom[dom] = {}
            # First pass per domain: compute all base predictions (so fresh_disturbance & id are ready for exact paired interactions!)
            base_preds_dom = {}
            for cond, d_cond in ds_all[dom].items():
                opp = OPPOSITE_COND.get(cond, None)
                donor_opp = ds_all[dom].get(opp, None) if opp is not None else None
                bp = {}
                for hm in ('full_history', 'no_history', 'shuffled_history', 'mismatched_history'):
                    dv = _make_history_variant(d_cond, hm, donor_d=donor_opp)
                    if is_whatif:
                        bp[hm], _ = _predict_whatif_swap_s65l(model_obj, dv, dev, d_donor=None)
                    else:
                        bp[hm] = _predict_single_domain(mname, model_obj, dom, dv, dev)
                if is_whatif:
                    for suf, rep_flag in (('legacy', False), ('reprior', True)):
                        pp_id, pgd = _predict_whatif_swap_s65l(
                            model_obj, d_cond, dev, d_donor=ds_all[dom]['id'], recompute_prior_g=rep_flag,
                        )
                        bp[f'z_swap_id_twin_{suf}'] = pp_id
                        if rep_flag:
                            max_pg_delta_all = max(max_pg_delta_all, pgd)
                base_preds_dom[cond] = bp

            # Second pass: evaluate every condition & slice with EXACT paired donor swaps and EXACT common-seed interactions!
            d_fresh = ds_all[dom]['fresh_disturbance']
            bp_fresh = base_preds_dom['fresh_disturbance']
            for cond, d_cond in ds_all[dom].items():
                opp = OPPOSITE_COND.get(cond, None)
                ex_c = preroot_info[dom][cond]
                bp_c = base_preds_dom[cond]
                slices_out = {}

                for sname in slice_names:
                    mask_s = ex_c['masks'][sname]
                    n_s = int(mask_s.sum().item())
                    if n_s == 0 or (sname == 'unexcited_no_slide' and n_s < 4):
                        slices_out[sname] = dict(n_samples=n_s, skipped_reason=('empty' if n_s == 0 else 'n_lt_4'))
                        continue

                    idx_s = torch.nonzero(mask_s, as_tuple=False).squeeze(-1)
                    d_sub = _index_dataset(d_cond, idx_s)
                    s_modes_h = {'H1': {}, 'H5': {}}
                    for mk, pp_full in bp_c.items():
                        sc_m = _score_pose_subset_s65l(dom, d_cond, pp_full, mask_s)
                        for h_tag in ('H1', 'H5'):
                            s_modes_h[h_tag][mk] = sc_m[h_tag] if sc_m is not None else None

                    # Paired donor z_swap_same & z_swap_cross (EXACT same donor ep_seed vector, ZERO fallback!)
                    n_paired_donor_pool = 0
                    if is_whatif and opp is not None and opp in preroot_info[dom]:
                        opp_mask = preroot_info[dom][opp]['masks'][sname]
                        don_paired, n_paired_donor_pool = _build_paired_swap_donors_s65l(
                            mask_s, opp_mask, d_cond['ep_seed'], ds_all[dom][opp]['ep_seed'], shift=1,
                        )
                        if don_paired is not None:
                            all_true_sub = torch.ones((n_s,), dtype=torch.bool)
                            d_don_same = _index_dataset(d_cond, don_paired)
                            d_don_cross = _index_dataset(ds_all[dom][opp], don_paired)
                            for suf, rep_flag in (('legacy', False), ('reprior', True)):
                                pp_zs, pgd_s = _predict_whatif_swap_s65l(
                                    model_obj, d_sub, dev, d_donor=d_don_same, recompute_prior_g=rep_flag,
                                )
                                pp_zc, pgd_c = _predict_whatif_swap_s65l(
                                    model_obj, d_sub, dev, d_donor=d_don_cross, recompute_prior_g=rep_flag,
                                )
                                if rep_flag:
                                    max_pg_delta_all = max(max_pg_delta_all, pgd_s, pgd_c)
                                sc_zs = _score_pose_subset_s65l(dom, d_sub, pp_zs, all_true_sub)
                                sc_zc = _score_pose_subset_s65l(dom, d_sub, pp_zc, all_true_sub)
                                for h_tag in ('H1', 'H5'):
                                    s_modes_h[h_tag][f'z_swap_same_{suf}'] = sc_zs[h_tag]
                                    s_modes_h[h_tag][f'z_swap_cross_{suf}'] = sc_zc[h_tag]

                    # Exact common-seed paired interaction masks against `fresh_disturbance` (and `id` for id_twin)
                    mask_pair_fresh = mask_s & preroot_info[dom]['fresh_disturbance']['masks'][sname]
                    n_pair_fresh = int(mask_pair_fresh.sum().item())
                    mask_pair_id_fresh = mask_pair_fresh & preroot_info[dom]['id']['masks'][sname]
                    n_pair_id_fresh = int(mask_pair_id_fresh.sum().item())

                    paired_h = {'H1': {}, 'H5': {}}
                    if cond != 'fresh_disturbance' and n_pair_fresh >= 1:
                        c_fh = _score_pose_subset_s65l(dom, d_cond, bp_c['full_history'], mask_pair_fresh)
                        c_nh = _score_pose_subset_s65l(dom, d_cond, bp_c['no_history'], mask_pair_fresh)
                        f_fh = _score_pose_subset_s65l(dom, d_fresh, bp_fresh['full_history'], mask_pair_fresh)
                        f_nh = _score_pose_subset_s65l(dom, d_fresh, bp_fresh['no_history'], mask_pair_fresh)
                        for h_tag in ('H1', 'H5'):
                            if all(x and x.get(h_tag) for x in (c_fh, c_nh, f_fh, f_nh)):
                                dh_c_eff = float(c_nh[h_tag]['obj_eff_rmse_scaled'] - c_fh[h_tag]['obj_eff_rmse_scaled'])
                                dh_f_eff = float(f_nh[h_tag]['obj_eff_rmse_scaled'] - f_fh[h_tag]['obj_eff_rmse_scaled'])
                                dh_c_od = float(c_nh[h_tag]['obj_disp_rmse_scaled'] - c_fh[h_tag]['obj_disp_rmse_scaled'])
                                dh_f_od = float(f_nh[h_tag]['obj_disp_rmse_scaled'] - f_fh[h_tag]['obj_disp_rmse_scaled'])
                                dh_c_ee = float(c_nh[h_tag]['ee_disp_rmse_scaled'] - c_fh[h_tag]['ee_disp_rmse_scaled'])
                                dh_f_ee = float(f_nh[h_tag]['ee_disp_rmse_scaled'] - f_fh[h_tag]['ee_disp_rmse_scaled'])
                                paired_h[h_tag]['paired_I_hist_obj_eff'] = float(dh_c_eff - dh_f_eff)
                                paired_h[h_tag]['paired_I_hist_obj_disp'] = float(dh_c_od - dh_f_od)
                                paired_h[h_tag]['paired_I_hist_ee_disp'] = float(dh_c_ee - dh_f_ee)
                    if is_whatif and cond != 'fresh_disturbance' and n_pair_id_fresh >= 1:
                        c_fh_id = _score_pose_subset_s65l(dom, d_cond, bp_c['full_history'], mask_pair_id_fresh)
                        f_fh_id = _score_pose_subset_s65l(dom, d_fresh, bp_fresh['full_history'], mask_pair_id_fresh)
                        for suf in ('legacy', 'reprior'):
                            c_zi = _score_pose_subset_s65l(dom, d_cond, bp_c[f'z_swap_id_twin_{suf}'], mask_pair_id_fresh)
                            f_zi = _score_pose_subset_s65l(dom, d_fresh, bp_fresh[f'z_swap_id_twin_{suf}'], mask_pair_id_fresh)
                            for h_tag in ('H1', 'H5'):
                                if all(x and x.get(h_tag) for x in (c_fh_id, f_fh_id, c_zi, f_zi)):
                                    dz_c = float(c_zi[h_tag]['obj_eff_rmse_scaled'] - c_fh_id[h_tag]['obj_eff_rmse_scaled'])
                                    dz_f = float(f_zi[h_tag]['obj_eff_rmse_scaled'] - f_fh_id[h_tag]['obj_eff_rmse_scaled'])
                                    paired_h[h_tag][f'paired_I_z_idtwin_{suf}_obj_eff'] = float(dz_c - dz_f)

                    sl_rec = dict(
                        n_samples=n_s,
                        n_paired_donor_pool=int(n_paired_donor_pool),
                        n_common_seeds_with_fresh=int(n_pair_fresh),
                        n_common_seeds_with_id_and_fresh=int(n_pair_id_fresh),
                    )
                    for h_tag in ('H1', 'H5'):
                        ms = s_modes_h[h_tag]
                        fh, nh, sh, mh = ms['full_history'], ms['no_history'], ms['shuffled_history'], ms['mismatched_history']
                        deltas = dict(
                            delta_hist_obj_disp=float(nh['obj_disp_rmse_scaled'] - fh['obj_disp_rmse_scaled']),
                            delta_hist_ee_disp=float(nh['ee_disp_rmse_scaled'] - fh['ee_disp_rmse_scaled']),
                            delta_hist_obj_eff=float(nh['obj_eff_rmse_scaled'] - fh['obj_eff_rmse_scaled']),
                            delta_shuf_obj_disp=float(sh['obj_disp_rmse_scaled'] - fh['obj_disp_rmse_scaled']),
                            delta_mismatch_obj_disp=float(mh['obj_disp_rmse_scaled'] - fh['obj_disp_rmse_scaled']),
                        )
                        if is_whatif:
                            for suf in ('legacy', 'reprior'):
                                zid = ms.get(f'z_swap_id_twin_{suf}')
                                zs = ms.get(f'z_swap_same_{suf}')
                                zc = ms.get(f'z_swap_cross_{suf}')
                                if zid is not None:
                                    deltas[f'delta_z_idtwin_{suf}_obj_disp'] = float(zid['obj_disp_rmse_scaled'] - fh['obj_disp_rmse_scaled'])
                                    deltas[f'delta_z_idtwin_{suf}_obj_eff'] = float(zid['obj_eff_rmse_scaled'] - fh['obj_eff_rmse_scaled'])
                                    deltas[f'delta_z_idtwin_{suf}_ee_disp'] = float(zid['ee_disp_rmse_scaled'] - fh['ee_disp_rmse_scaled'])
                                if zs is not None and zc is not None:
                                    deltas[f'delta_zswap_{suf}_obj_disp'] = float(zc['obj_disp_rmse_scaled'] - zs['obj_disp_rmse_scaled'])
                                    deltas[f'delta_zswap_{suf}_obj_eff'] = float(zc['obj_eff_rmse_scaled'] - zs['obj_eff_rmse_scaled'])
                                    deltas[f'delta_zswap_{suf}_ee_disp'] = float(zc['ee_disp_rmse_scaled'] - zs['ee_disp_rmse_scaled'])
                        sl_rec[h_tag] = dict(modes=ms, deltas=deltas, paired_interactions=paired_h[h_tag])
                    slices_out[sname] = sl_rec
                per_dom[dom][cond] = dict(counts=ex_c['counts'], slices=slices_out)

        summaries = dict(common_3dom={}, all_active_dom={})
        for sname in slice_names:
            summaries['common_3dom'][sname] = _summarize_slice_across_domains(
                per_dom, phys_sanity, sname, COMMON_3DOMS_EXPB, has_zswap=is_whatif, require_complete_filter=True,
            )
            summaries['all_active_dom'][sname] = _summarize_slice_across_domains(
                per_dom, phys_sanity, sname, EXP_B_DOMAINS, has_zswap=is_whatif, require_complete_filter=False,
            )

        ecc_model = list(ecc_trace)
        gpu_end = resolve_and_assert_cuda_gpu_s65l(
            dev, gpu_uuid=gpu_ref, event='end', ecc_trace=ecc_model,
            anomaly_save_path=RES_S65L / f'ecc_anomaly_ws1_eval_{mname}_s{int(seed)}_pid{os.getpid()}.json',
            context=f'ws1_eval_end_{mname}',
        )

        model_entry = dict(
            meta=meta,
            is_whatif=is_whatif,
            max_prior_g_delta_on_swap=float(max_pg_delta_all),
            wall_sec=float(time.monotonic() - t0),
            gpu_ecc_start=gpu_start,
            gpu_ecc_end=gpu_end,
            ecc_trace=ecc_model,
            summaries=summaries,
            per_domain=per_dom,
        )
        # Save per-model standalone JSON + race-free locked merge into aggregate JSON
        per_model_p = RES_S65L / f'ws1_expB_v2_preroot_model_{mname}_s{int(seed)}.json'
        dump_strict_json(per_model_p, dict(model=mname, protocol=protocol, preroot_sample_stats=preroot_counts, result=model_entry))
        _atomic_merge_ws1_aggregate_s65l(out_p, protocol, preroot_counts, mname, model_entry)

        c3_full = summaries['common_3dom']['full']['interaction_summary'].get('H1', {})
        c3_exc = summaries['common_3dom']['excited_slide']['interaction_summary'].get('H1', {})
        c3_both = summaries['common_3dom']['excited_contact_and_slide']['interaction_summary'].get('H1', {})
        print(
            f'[WS1-EXPB-PREROOT] {mname:32s} | 3Dom H1 OOD_Phys R2 full/exc/con+sl='
            f'{c3_full.get("frozen_phys_mean_full_obj_eff_r2", 0)*100:+5.2f}%/'
            f'{c3_exc.get("frozen_phys_mean_full_obj_eff_r2", 0)*100:+5.2f}%/'
            f'{c3_both.get("frozen_phys_mean_full_obj_eff_r2", 0)*100:+5.2f}% '
            f'| paired I_hist_phys full/exc={c3_full.get("I_hist_phys_obj_eff", 0):+.4f}/{c3_exc.get("I_hist_phys_obj_eff", 0):+.4f} '
            f'| zSwap_reprior(exc)={c3_exc.get("zswap_phys_reprior_obj_disp", 0):+.4f} (pg_d={max_pg_delta_all:.3f})',
            flush=True,
        )
        del model_obj
        torch.cuda.empty_cache()

    print(f'[SAVED-WS1-EXPB-PREROOT] {out_p}', flush=True)
    return json.loads(out_p.read_text(encoding='utf-8'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['verify', 'eval'])
    ap.add_argument('--models', nargs='*', default=None)
    ap.add_argument('--seed', type=int, default=6501)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out', default=None)
    ap.add_argument('--gpu-uuid', default=None)
    args = ap.parse_args()
    if args.mode == 'verify':
        verify_expB_preroot_s65l(device=args.device, seed=args.seed, gpu_uuid=args.gpu_uuid)
    else:
        eval_expB_preroot_models_s65l(
            models=args.models, seed=args.seed, device=args.device, out_path=args.out, gpu_uuid=args.gpu_uuid,
        )


if __name__ == '__main__':
    main()
