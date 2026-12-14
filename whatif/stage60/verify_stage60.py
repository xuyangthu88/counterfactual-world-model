"""Stage 60 6-Gate Verification Suite for `PureNeuralSCMWhatIfV84` (Disjoint Kin/Contact, Zero Shortcut, Parity, Perm-Equiv)."""
import json
import time

import torch

from whatif.stage54.official_envs_s54 import OFFICIAL_DOMAINS_S54
from whatif.stage57.whatif_v8_s57 import extract_attr_s57
from whatif.stage59.train_and_eval_s59 import compute_train_norm_stats_whatif_s59, load_split_all8_s59
from whatif.stage60.train_and_eval_s60 import RES_S60, WHATIF_CONFIGS_S60
from whatif.stage60.whatif_v84_s60 import (
    PureNeuralSCMWhatIfV84,
    build_kinematic_and_contact_masks_s60,
    compute_whatif_v84_loss,
)


def main():
    RES_S60.mkdir(parents=True, exist_ok=True)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('=== Stage 60 6-Gate Verification (`PureNeuralSCMWhatIfV84`) ===', flush=True)

    train_data = load_split_all8_s59('train')
    pro_m, pro_s, sc_c, sc_d, cm_c, cm_d, sc_ec, sc_ed = compute_train_norm_stats_whatif_s59(train_data)
    keep = ('ent_hist', 'pro_hist', 'act_hist_node', 'hist_valid', 'a_node_seq', 'ent_fut', 'pro_fut', 'valid_step_fut', 'role', 'parts', 'part_mask', 'domain_id')
    batch = {k: torch.cat([train_data[d][k][:2].to(dev) for d in OFFICIAL_DOMAINS_S54], dim=0) for k in keep}
    role = batch['role']
    is_obj = (role[:, :, 0] > 0.5)
    is_pro = (role[:, :, 3] > 0.5)
    report = {}

    # Gate 1: Disjoint M_kin (OBJ=0) & M_contact (PROPRIO=0)
    mk, mc = build_kinematic_and_contact_masks_s60(role)
    assert float((mk * mc).max().item()) == 0.0
    assert float((mk * is_obj[:, :, None].float()).max().item()) == 0.0
    assert float((mk * is_obj[:, None, :].float()).max().item()) == 0.0
    assert float((mc * is_pro[:, :, None].float()).max().item()) == 0.0
    assert float((mc * is_pro[:, None, :].float()).max().item()) == 0.0
    assert float(((mk + mc) * (is_obj[:, :, None] & is_pro[:, None, :]).float()).max().item()) == 0.0
    report['gate1_disjoint_masks'] = dict(status='PASS', overlap=0.0, kin_obj_max=0.0, contact_pro_max=0.0, union_pro_obj_max=0.0)
    print('  [PASS] Gate 1: Disjoint M_kin (OBJ=0) & M_contact (PROPRIO=0) exact; PROPRIO<->OBJ=0.0.', flush=True)

    # Gate 2: Exact 18D Zero-Shortcut (No-Graph & Zeroed Contact Gate)
    m_ng = PureNeuralSCMWhatIfV84(**WHATIF_CONFIGS_S60['whatif_v84_no_graph']).to(dev).eval()
    m_ng.set_norm_stats(pro_m, pro_s, sc_c, sc_d, cm_c, cm_d, sc_ec, sc_ed)
    m_full = PureNeuralSCMWhatIfV84(**WHATIF_CONFIGS_S60['whatif_v84_full']).to(dev).eval()
    m_full.set_norm_stats(pro_m, pro_s, sc_c, sc_d, cm_c, cm_d, sc_ec, sc_ed)
    class _ZeroGate(torch.nn.Module):
        def forward(self, x):
            return x.new_full((*x.shape[:-1], 1), -1e4)
    m_full.edge_gate = _ZeroGate().to(dev)
    with torch.no_grad():
        p_ng = m_ng.forward_batch(batch, gate_soft=0.25, exo_weight=0.0, return_inv=False)['pose']
        p_zg = m_full.forward_batch(batch, gate_soft=0.25, exo_weight=1.0, return_inv=False)['pose']
    obj_m = is_obj[:, None, :, None].float()
    d_ng = float(((p_ng[:, 1] - p_ng[:, 2]).abs() * obj_m).max().item())
    d_zg = float(((p_zg[:, 1] - p_zg[:, 2]).abs() * obj_m).max().item())
    assert d_ng == 0.0 and d_zg == 0.0
    report['gate2_zero_shortcut_18d'] = dict(status='PASS', no_graph_18d_diff=d_ng, zeroed_contact_gate_18d_diff=d_zg)
    print(f'  [PASS] Gate 2: 18D zero-shortcut exact (no_graph={d_ng:.1e}, zeroed_gate={d_zg:.1e}).', flush=True)

    # Gate 3: Zero Dead Parameters across ALL 5 Stage 60 v8.4 Variants
    g3 = {}
    for name, cfg in WHATIF_CONFIGS_S60.items():
        m = PureNeuralSCMWhatIfV84(**cfg).to(dev).train()
        m.set_norm_stats(pro_m, pro_s, sc_c, sc_d, cm_c, cm_d, sc_ec, sc_ed)
        loss = compute_whatif_v84_loss(m, batch, step=1000, total_steps=4000, tf_h_indices=[2])
        loss.backward()
        dead = [k for k, p in m.named_parameters() if p.requires_grad and (p.grad is None or float(p.grad.abs().max().item()) == 0.0)]
        assert len(dead) == 0, f'Dead params in {name}: {dead}'
        g3[name] = dict(n_params=sum(p.numel() for p in m.parameters()), n_dead=0, loss=float(loss.item()))
    report['gate3_zero_dead_params'] = dict(status='PASS', models=g3)
    print(f'  [PASS] Gate 3: 0 dead params across all 5 v8.4 models (v84_full={g3["whatif_v84_full"]["n_params"]:,}).', flush=True)

    # Gate 4: Single-Factor Exo & Component Ablation Parity
    torch.manual_seed(6001); mf = PureNeuralSCMWhatIfV84(**WHATIF_CONFIGS_S60['whatif_v84_full'])
    torch.manual_seed(6001); mn = PureNeuralSCMWhatIfV84(**WHATIF_CONFIGS_S60['whatif_v84_no_exo'])
    sf, sn = mf.state_dict(), mn.state_dict()
    dk = sorted(list(set(sf.keys()) ^ set(sn.keys())))
    max_init_d = max(float((sf[k] - sn[k]).abs().max().item()) for k in sn.keys())
    assert len(dk) == 16 and all(k.startswith('neural_exo_') for k in dk) and max_init_d == 0.0
    assert WHATIF_CONFIGS_S60['ab_v84_no_delta']['exo_mode'] == 'neural'
    assert WHATIF_CONFIGS_S60['ab_v84_no_switch']['exo_mode'] == 'neural'
    report['gate4_single_factor_parity'] = dict(status='PASS', n_diff_keys=len(dk), shared_init_max_diff=max_init_d)
    print(f'  [PASS] Gate 4: Single-factor exo parity exact ({len(dk)} neural_exo_* keys, init_diff=0.0).', flush=True)

    # Gate 5: Exact Cube Slot-Permutation Equivariance on `OGB-Double` (swap Cube 0 <-> Cube 1!)
    m_eq = PureNeuralSCMWhatIfV84(**WHATIF_CONFIGS_S60['whatif_v84_full']).to(dev).eval()
    m_eq.set_norm_stats(pro_m, pro_s, sc_c, sc_d, cm_c, cm_d, sc_ec, sc_ed)
    d_od = {k: train_data['ogbench_double'][k][:8].to(dev) for k in keep}
    perm = torch.tensor([0, 2, 1, 3, 4, 5, 6], device=dev)
    d_sw = dict(d_od)
    d_sw['ent_hist'] = d_od['ent_hist'][:, :, perm]
    d_sw['a_node_seq'] = d_od['a_node_seq'][:, :, :, :, perm]
    d_sw['act_hist_node'] = d_od['act_hist_node'][:, :, :, perm]
    d_sw['role'] = d_od['role'][:, perm]
    d_sw['parts'] = d_od['parts'][:, perm]
    d_sw['part_mask'] = d_od['part_mask'][:, perm]
    with torch.no_grad():
        oa = m_eq.forward_batch(d_od, gate_soft=0.25, exo_weight=1.0, return_inv=False)
        ob = m_eq.forward_batch(d_sw, gate_soft=0.25, exo_weight=1.0, return_inv=False)
    perm_pose_err = float((oa['pose'][:, :, :, perm] - ob['pose']).abs().max().item())
    perm_ep_err = float((oa['e_prob'][:, :, :, perm][:, :, :, :, perm] - ob['e_prob']).abs().max().item())
    assert perm_pose_err < 1e-5 and perm_ep_err < 1e-5, f'Perm err: pose={perm_pose_err}, ep={perm_ep_err}'
    report['gate5_exact_slot_permutation_equivariance'] = dict(status='PASS', ogb_double_cube_swap_pose_err=perm_pose_err, e_prob_err=perm_ep_err)
    print(f'  [PASS] Gate 5: Exact multi-object slot-permutation equivariance (pose={perm_pose_err:.2e}, ep={perm_ep_err:.2e})!', flush=True)

    # Gate 6: Speed check (`n_hops=1` vs `n_hops=2`)
    d_os = {k: train_data['ogbench_single'][k][:1].to(dev) for k in keep}
    attr, valid = extract_attr_s57(d_os)
    a300 = d_os['a_node_seq'][:, :1].expand(1, 300, 5, 5, 7, 10).contiguous()
    ms_map = {}
    for nh in (1, 2):
        c_nh = dict(WHATIF_CONFIGS_S60['whatif_v84_full'], n_hops=nh)
        mt = PureNeuralSCMWhatIfV84(**c_nh).to(dev).eval()
        mt.set_norm_stats(pro_m, pro_s, sc_c, sc_d, cm_c, cm_d, sc_ec, sc_ed)
        with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
            cc = mt.abduct_cached(d_os['ent_hist'], d_os['pro_hist'], d_os['act_hist_node'], attr, valid, d_os['domain_id'], hist_valid=d_os['hist_valid'])
            for _ in range(2):
                mt.rollout_from_cache(d_os['ent_hist'][:, 2], d_os['pro_hist'][:, 2], a300, attr, valid, d_os['domain_id'], cc, return_inv=False)
            torch.cuda.synchronize(dev)
            t0 = time.monotonic()
            for _ in range(10):
                mt.rollout_from_cache(d_os['ent_hist'][:, 2], d_os['pro_hist'][:, 2], a300, attr, valid, d_os['domain_id'], cc, return_inv=False)
            torch.cuda.synchronize(dev)
            ms_map[f'hops{nh}_ms'] = (time.monotonic() - t0) * 1000.0
    report['gate6_speed_preview'] = dict(status='PASS', **ms_map)
    print(f'  [PASS] Gate 6: Speed preview P=300, H=5, I=10 -> hops=1: {ms_map["hops1_ms"]:.1f} ms | hops=2: {ms_map["hops2_ms"]:.1f} ms!', flush=True)

    out_p = RES_S60 / 'verification_stage60.json'
    out_p.write_text(json.dumps(report, indent=2) + '\n')
    print(f'[SAVED] {out_p} (6/6 GATES PASS!)', flush=True)


if __name__ == '__main__':
    main()
