"""Stage 62 Pre-Training Hard Verification Gates (`WhatIf-v8.6`).

Verifies all 6 structural, parity, and geometric gates BEFORE any Stage 62 training launches:
  - Gate 1: Exact disjointness of `M_kin` and `M_contact` (`PROPRIO -> OBJ == 0`, `M_kin ∩ M_contact == 0`).
  - Gate 2: Exact 18D zero-shortcut property (`no_graph` and zeroed `edge_gate` both give `0.0` passive CF diff).
  - Gate 3: Zero dead parameters across ALL 5 variants (`full`, `no_exo`, `no_delta`, `no_switch`, `no_graph`).
  - Gate 4: Exact 16-key single-factor exo parity (`Full` vs `No-Exo`, shared init max diff == `0.0`).
  - Gate 5: Exact multi-object slot permutation equivariance (`OGB-Double` cube swap `< 1e-5`).
  - Gate 6: Conditional SE(2) contact subnetwork rotation+translation equivariance at init (`< 1e-5` on CW-Push
    `val` roots with fixed-base `M_kin` heads zeroed).
"""
import math

import torch

from whatif.stage54.official_envs_s54 import OFFICIAL_DOMAINS_S54
from whatif.stage57.whatif_v8_s57 import extract_attr_s57, ortho_rot6, rot6_to_mat
from whatif.stage59.train_and_eval_s59 import load_split_all8_s59
from whatif.stage60.whatif_v84_s60 import build_kinematic_and_contact_masks_s60
from whatif.stage62.official_rewards_s62 import RES_S62, dump_strict_json
from whatif.stage62.whatif_v86_s62 import PureNeuralSCMWhatIfV86, compute_whatif_v86_loss

VARIANTS_S62 = {
    'whatif_v86_full': dict(exo_mode='neural', use_graph=True, use_delta_msg=True, use_switch_msg=True),
    'whatif_v86_no_exo': dict(exo_mode='none', use_graph=True, use_delta_msg=True, use_switch_msg=True),
    'ab_v86_no_delta': dict(exo_mode='neural', use_graph=True, use_delta_msg=False, use_switch_msg=True),
    'ab_v86_no_switch': dict(exo_mode='neural', use_graph=True, use_delta_msg=True, use_switch_msg=False),
    'whatif_v86_no_graph': dict(exo_mode='none', use_graph=False, use_delta_msg=False, use_switch_msg=False),
}


def build_variant_s62(variant_name: str, seed: int = 6201, device='cpu') -> PureNeuralSCMWhatIfV86:
    cfg = VARIANTS_S62[variant_name]
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    return PureNeuralSCMWhatIfV86(**cfg).to(device)


def _se2_rotate_entities(x, theta: float, shift_xy=(0.0, 0.0), movable_mask=None):
    c, s = math.cos(theta), math.sin(theta)
    R2 = x.new_tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    sh = x.new_tensor([float(shift_xy[0]), float(shift_xy[1]), 0.0])

    def _rot_v(v):
        return torch.einsum('ij,...j->...i', R2, v)

    pos = _rot_v(x[..., 0:3]) + sh
    R = rot6_to_mat(ortho_rot6(x[..., 3:9]))
    R_new = torch.einsum('ij,...jk->...ik', R2, R)
    r6_new = torch.cat([R_new[..., :, 0], R_new[..., :, 1]], dim=-1)
    v_lin = _rot_v(x[..., 9:12])
    v_ang = _rot_v(x[..., 12:15])
    out = torch.cat([pos, r6_new, v_lin, v_ang, x[..., 15:18]], dim=-1)
    if movable_mask is not None:
        m = movable_mask
        while m.ndim < out.ndim:
            m = m.unsqueeze(1)
        out = out * m + x * (1.0 - m)
    return out


def run_all_gates_s62(device='cuda:3'):
    dev = torch.device(device if torch.cuda.is_available() else 'cpu')
    val_data = load_split_all8_s59('val')
    report = {}

    # Gate 1: Exact disjointness of M_kin & M_contact across all 8 domains
    max_ov, max_ko, max_cp, max_po = 0.0, 0.0, 0.0, 0.0
    for dom in OFFICIAL_DOMAINS_S54:
        role = val_data[dom]['role'][:4].to(dev)
        mk, mc = build_kinematic_and_contact_masks_s60(role)
        is_obj = role[:, :, 0] > 0.5
        is_pro = role[:, :, 3] > 0.5
        max_ov = max(max_ov, float((mk * mc).max().item()))
        max_ko = max(max_ko, float(mk[is_obj].max().item()) if is_obj.any() else 0.0)
        max_cp = max(max_cp, float(mc[is_pro].max().item()) if is_pro.any() else 0.0)
        u = mk + mc
        if is_obj.any() and is_pro.any():
            for bi in range(role.shape[0]):
                po = u[bi][is_obj[bi]][:, is_pro[bi]]
                if po.numel() > 0:
                    max_po = max(max_po, float(po.max().item()))
    assert max_ov == 0.0 and max_ko == 0.0 and max_cp == 0.0 and max_po == 0.0
    report['gate1_disjoint_masks'] = dict(
        status='PASS', overlap=max_ov, kin_obj_max=max_ko, contact_pro_max=max_cp, union_pro_obj_max=max_po,
    )

    # Mixed 8-domain batch (2 roots per domain = 16 roots)
    mb = {}
    for k in val_data['fetch_push'].keys():
        if k == 'gt_contact_fut':
            continue
        mb[k] = torch.cat([val_data[dom][k][:2] for dom in OFFICIAL_DOMAINS_S54], dim=0).to(dev)

    # Gate 2: Exact 18D zero-shortcut (both `no_graph` and zeroed `edge_gate` on `full`)
    m_ng = build_variant_s62('whatif_v86_no_graph', seed=6201, device=dev).eval()
    m_full = build_variant_s62('whatif_v86_full', seed=6201, device=dev).eval()
    with torch.no_grad():
        o_ng = m_ng.forward_batch(mb, gate_soft=0.25, exo_weight=0.0)['pose']
        is_obj = (mb['role'][:, :, 0] > 0.5)[:, None, :, None]
        diff_ng = ((o_ng[:, 1] - o_ng[:, 2]).abs() * is_obj).max().item()

        # Zero contact gate on `full`
        orig_eg_w = m_full.edge_gate.weight.data.clone()
        orig_eg_b = m_full.edge_gate.bias.data.clone()
        m_full.edge_gate.weight.data.zero_()
        m_full.edge_gate.bias.data.fill_(-100.0)
        o_zg = m_full.forward_batch(mb, gate_soft=0.0, exo_weight=1.0)['pose']
        diff_zg = ((o_zg[:, 1] - o_zg[:, 2]).abs() * is_obj).max().item()
        m_full.edge_gate.weight.data.copy_(orig_eg_w)
        m_full.edge_gate.bias.data.copy_(orig_eg_b)
    assert diff_ng == 0.0 and diff_zg == 0.0, f'Zero shortcut failed: ng={diff_ng}, zg={diff_zg}'
    report['gate2_zero_shortcut_18d'] = dict(
        status='PASS', no_graph_18d_diff=diff_ng, zeroed_contact_gate_18d_diff=diff_zg,
    )

    # Gate 3: Zero dead parameters across ALL 5 variants
    g3_models = {}
    for vname in VARIANTS_S62:
        mv = build_variant_s62(vname, seed=6201, device=dev).train()
        mv.fit_scales_s62(val_data)
        mv.zero_grad(set_to_none=True)
        loss = compute_whatif_v86_loss(mv, mb, step=600, total_steps=2000, tf_h_indices=[2])
        loss.backward()
        dead = [n for n, p in mv.named_parameters() if p.requires_grad and (p.grad is None or float(p.grad.abs().sum().item()) == 0.0)]
        assert len(dead) == 0, f'Dead params in {vname}: {dead}'
        g3_models[vname] = dict(
            n_params=int(sum(p.numel() for p in mv.parameters())),
            n_dead=len(dead),
            loss=float(loss.item()),
        )
    report['gate3_zero_dead_params'] = dict(status='PASS', models=g3_models)

    # Gate 4: Exact 16-key single-factor parity (`Full` vs `No-Exo`, shared init max diff == 0.0)
    m_f = build_variant_s62('whatif_v86_full', seed=6201, device='cpu')
    m_ne = build_variant_s62('whatif_v86_no_exo', seed=6201, device='cpu')
    sd_f, sd_ne = m_f.state_dict(), m_ne.state_dict()
    diff_keys = sorted(set(sd_f.keys()) ^ set(sd_ne.keys()))
    assert len(diff_keys) == 16 and all(k.startswith('neural_exo_') for k in diff_keys), f'Bad exo keys: {diff_keys}'
    shared_max = max(float((sd_f[k] - sd_ne[k]).abs().max().item()) for k in sd_ne.keys())
    assert shared_max == 0.0, f'Shared init diff={shared_max}'
    report['gate4_single_factor_parity'] = dict(status='PASS', n_diff_keys=len(diff_keys), shared_init_max_diff=shared_max)

    # Gate 5: Exact multi-object slot permutation equivariance (`OGB-Double` swap slots 1 <-> 2)
    m_p = build_variant_s62('whatif_v86_full', seed=6201, device=dev).eval()
    m_p.fit_scales_s62(val_data)
    d_og = {k: v[:4].to(dev) for k, v in val_data['ogbench_double'].items() if k != 'gt_contact_fut'}
    perm = torch.tensor([0, 2, 1, 3, 4, 5, 6], device=dev)
    d_og_p = dict(d_og)
    d_og_p['ent_hist'] = d_og['ent_hist'][:, :, perm]
    d_og_p['a_node_seq'] = d_og['a_node_seq'][:, :, :, :, perm]
    d_og_p['act_hist_node'] = d_og['act_hist_node'][:, :, :, perm]
    d_og_p['role'] = d_og['role'][:, perm]
    d_og_p['parts'] = d_og['parts'][:, perm]
    d_og_p['part_mask'] = d_og['part_mask'][:, perm]
    with torch.no_grad():
        o1 = m_p.forward_batch(d_og, gate_soft=0.25, exo_weight=1.0)
        o2 = m_p.forward_batch(d_og_p, gate_soft=0.25, exo_weight=1.0)
        pose_err = float((o1['pose'][:, :, :, perm] - o2['pose']).abs().max().item())
        ep_err = float((o1['e_prob'][:, :, :, perm][:, :, :, :, perm] - o2['e_prob']).abs().max().item())
    assert pose_err < 1e-5 and ep_err < 1e-5, f'Slot perm err pose={pose_err} ep={ep_err}'
    report['gate5_exact_slot_permutation_equivariance'] = dict(
        status='PASS', ogb_double_cube_swap_pose_err=pose_err, e_prob_err=ep_err,
    )

    # Gate 6: Conditional SE(2) contact equivariance at init (freeze fixed-base M_kin, verify M_contact + obj NeuralExo < 1e-5)
    m_se = build_variant_s62('whatif_v86_full', seed=6201, device=dev).eval()
    m_se.fit_scales_s62(val_data)
    with torch.no_grad():
        for head in (m_se.ee_self_delta, m_se.ee_vel_damp, m_se.kin_impulse_head[-1], m_se.pro_msg_head[-1], m_se.proprio_self_delta, m_se.neural_exo_pro_head):
            head.weight.zero_()
            head.bias.zero_()
        m_se.ee_vel_damp.bias.fill_(100.0)
        m_se.proprio_ret.weight.zero_()
        m_se.proprio_ret.bias.fill_(100.0)
        # Non-zero contact & obj self heads so equivariance is non-trivial!
        torch.nn.init.normal_(m_se.edge_imp_q_head[-1].weight, std=0.12)
        torch.nn.init.normal_(m_se.edge_imp_loc_head[-1].weight, std=0.12)
        torch.nn.init.normal_(m_se.obj_self_delta_loc.weight, std=0.08)
        torch.nn.init.normal_(m_se.neural_exo_head.weight, std=0.05)

        b_cw = {k: v[:4].to(dev) for k, v in val_data['cw_pushing'].items() if k != 'gt_contact_fut'}
        b_cw['a_node_seq'] = torch.zeros_like(b_cw['a_node_seq'])
        b_cw['act_hist_node'] = torch.zeros_like(b_cw['act_hist_node'])
        theta, shift = 1.17, (0.37, -0.52)
        b_rot = dict(b_cw)
        b_rot['ent_hist'] = _se2_rotate_entities(b_cw['ent_hist'], theta, shift, movable_mask=None)

        oa = m_se.forward_batch(b_cw, gate_soft=0.25, exo_weight=1.0)
        ob = m_se.forward_batch(b_rot, gate_soft=0.25, exo_weight=1.0)
        oa_rot = _se2_rotate_entities(oa['pose'], theta, shift, movable_mask=None)
        oi_cw = (b_cw['role'][0, :, 0] > 0.5)
        pos_e = float((oa_rot[:, :, :, oi_cw, 0:3] - ob['pose'][:, :, :, oi_cw, 0:3]).abs().max().item())
        rot_e = float((oa_rot[:, :, :, oi_cw, 3:9] - ob['pose'][:, :, :, oi_cw, 3:9]).abs().max().item())
        vel_e = float((oa_rot[:, :, :, oi_cw, 9:15] - ob['pose'][:, :, :, oi_cw, 9:15]).abs().max().item())
        ep_e = float((oa['e_prob'][:, :, :, oi_cw] - ob['e_prob'][:, :, :, oi_cw]).abs().max().item())
    assert pos_e < 1e-5 and rot_e < 1e-5 and vel_e < 1e-5 and ep_e < 1e-5, f'SE2 fail: {pos_e}, {rot_e}, {vel_e}, {ep_e}'
    report['gate6_conditional_se2_contact_equivariance'] = dict(
        status='PASS', theta_rad=theta, shift_xy=list(shift),
        obj_pos_err=pos_e, obj_rot6_err=rot_e, obj_vel_err=vel_e, e_prob_err=ep_e,
    )

    dump_strict_json(RES_S62 / 'verification_stage62.json', report)
    print('[VERIFY-S62] ALL 6 GATES PASSED!', flush=True)
    for k, v in report.items():
        print(f'  {k}: {v}', flush=True)
    return report


if __name__ == '__main__':
    run_all_gates_s62()
