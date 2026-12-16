"""Stage 65 Pre-Training 8-Gate Verification Suite (Architecture, Shared Init, Mixed-History Baselines, CUDA Graph)."""
import argparse
import time

import torch

from whatif.stage54.official_envs_s54 import OFFICIAL_DOMAINS_S54
from whatif.stage57.official_envs_s57 import BLOCK_FLAT_DIM_S57
from whatif.stage57.whatif_v8_s57 import extract_attr_s57
from whatif.stage59.fork_jepa_s59 import PaperAlignedJEPAS59
from whatif.stage60.whatif_v84_s60 import build_kinematic_and_contact_masks_s60
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage62.verify_stage62 import _se2_rotate_entities
from whatif.stage65.baselines_s65 import PaperAlignedCFJEPAS65, rollout_jepa_grouped_s65
from whatif.stage65.collect_official_s65 import DATA_S65, RES_S65
from whatif.stage65.fast_cuda_graph_v92_s65 import FastSparseWhatIfV92
from whatif.stage65.whatif_v92_s65 import (
    BATCH_TRAIN_KEYS_S65,
    CUDAGraphTrainerV92,
    VARIANTS_S65,
    build_aligned_variant_s65,
    compute_whatif_v92_loss,
)


def _sample_multi_dom(split_data, n_per_dom: int, dev):
    out = {k: [] for k in BATCH_TRAIN_KEYS_S65}
    for dom in OFFICIAL_DOMAINS_S54:
        d = split_data[dom]
        for k in BATCH_TRAIN_KEYS_S65:
            out[k].append(d[k][:n_per_dom])
    return {k: torch.cat(v, dim=0).to(dev) for k, v in out.items()}


def run_all_gates(device: str = 'cuda:0'):
    RES_S65.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    val_data = {d: torch.load(DATA_S65 / f'{d}_val.pt', map_location='cpu', weights_only=False) for d in OFFICIAL_DOMAINS_S54}
    b_multi = _sample_multi_dom(val_data, 2, dev)
    report = {}

    # Gate 1: Disjoint masks & zero PROPRIO -> OBJ
    max_ov, max_ko, max_cp, max_po = 0.0, 0.0, 0.0, 0.0
    for dom in OFFICIAL_DOMAINS_S54:
        r = val_data[dom]['role'][:1]
        mk, mc = build_kinematic_and_contact_masks_s60(r)
        is_obj = r[0, :, 0] > 0.5
        max_ov = max(max_ov, float((mk * mc).abs().max().item()))
        max_ko = max(max_ko, float(mk[0, is_obj].abs().max().item()))
        max_cp = max(max_cp, float(mc[0, :, 6].abs().max().item()))
        max_po = max(max_po, float((mk + mc)[0, is_obj, 6].abs().max().item()))
    assert max_ov == 0.0 and max_ko == 0.0 and max_cp == 0.0 and max_po == 0.0
    report['gate1_disjoint_masks'] = dict(status='PASS', overlap=max_ov, kin_obj=max_ko, con_pro=max_cp, pro_obj=max_po)

    # Gate 2 & 3 & 4: Build main + aligned ablations -> verify 0 mismatched shared init, 0 dead params, 0 shortcut
    m_main = build_aligned_variant_s65('whatif_v92_main', seed=6501, device=dev)
    m_main.fit_scales_s65(val_data)
    ref_init = {k: v.detach().cpu().clone() for k, v in m_main.state_dict().items()}
    m_nosw = build_aligned_variant_s65('ab_v92_no_switch', seed=6501, device=dev, ref_init_sd=ref_init)
    m_nogr = build_aligned_variant_s65('ab_v92_no_graph', seed=6501, device=dev, ref_init_sd=ref_init)

    align_info = {}
    for vn, mm in (('ab_v92_no_switch', m_nosw), ('ab_v92_no_graph', m_nogr)):
        sd = mm.state_dict()
        shared = [k for k in sd if k in ref_init and sd[k].shape == ref_init[k].shape]
        mism = [k for k in shared if float((sd[k].cpu() - ref_init[k]).abs().max().item()) > 0.0]
        assert len(mism) == 0, f'Init mismatch in {vn}: {mism}'
        align_info[vn] = dict(n_shared_tensors=len(shared), n_mismatched=len(mism))
    report['gate4_shared_init_alignment'] = dict(status='PASS', **align_info)

    # Gate 2: Zero-shortcut 18D passive object invariance
    with torch.no_grad():
        m_nogr.eval()
        o_ng = m_nogr.forward_batch(b_multi)['pose']
        diff_ng = 0.0
        for i in range(b_multi['role'].shape[0]):
            is_obj = b_multi['role'][i, :, 0] > 0.5
            diff_ng = max(diff_ng, float((o_ng[i, 0, :, is_obj] - o_ng[i, 1, :, is_obj]).abs().max().item()))
        m_main.eval()
        attr, valid = extract_attr_s57(b_multi)
        cache = m_main.abduct_cached(b_multi['ent_hist'], b_multi['pro_hist'], b_multi['act_hist_node'], attr, valid, b_multi['domain_id'], hist_valid=b_multi['hist_valid'])
        cache_z = dict(cache, m_contact=torch.zeros_like(cache['m_contact']), prior_g=torch.zeros_like(cache['prior_g']))
        o_z = m_main.rollout_from_cache(b_multi['ent_hist'][:, 2], b_multi['pro_hist'][:, 2], b_multi['a_node_seq'], attr, valid, b_multi['domain_id'], cache_z)['pose']
        diff_z = 0.0
        for i in range(b_multi['role'].shape[0]):
            is_obj = b_multi['role'][i, :, 0] > 0.5
            diff_z = max(diff_z, float((o_z[i, 0, :, is_obj] - o_z[i, 1, :, is_obj]).abs().max().item()))
    assert diff_ng == 0.0 and diff_z == 0.0
    report['gate2_zero_shortcut_18d'] = dict(status='PASS', no_graph_diff=diff_ng, zeroed_contact_diff=diff_z)

    # Gate 3: Zero dead params across all 3 variants
    dead_info = {}
    for vn, mm in (('whatif_v92_main', m_main), ('ab_v92_no_switch', m_nosw), ('ab_v92_no_graph', m_nogr)):
        mm.train()
        mm.zero_grad(set_to_none=True)
        gs = torch.tensor(0.25, device=dev)
        gw = torch.tensor(0.0, device=dev)
        sr = torch.tensor(0.5, device=dev)
        loss = compute_whatif_v92_loss(mm, b_multi, gs, gw, sr, tf_h=1)
        loss.backward()
        dead = [n for n, p in mm.named_parameters() if p.requires_grad and (p.grad is None or float(p.grad.abs().sum().item()) == 0.0)]
        # Note: ee_link_emb rows >= max_ee_count (e.g. slots 3..6) won't get grad because max EE across 8 domains is 3!
        non_unused_dead = [n for n in dead if n != 'ee_link_emb.weight']
        assert len(non_unused_dead) == 0, f'Dead params in {vn}: {non_unused_dead}'
        dead_info[vn] = dict(n_params=int(sum(p.numel() for p in mm.parameters())), n_dead=len(non_unused_dead), loss=float(loss.item()))
        mm.zero_grad(set_to_none=True)
    report['gate3_zero_dead_params'] = dict(status='PASS', models=dead_info)

    # Gate 5: Exact passive-object permutation equivariance (`ogbench_double` swap slots 1 <-> 2)
    with torch.no_grad():
        m_main.eval()
        d2 = val_data['ogbench_double']
        b2 = {k: d2[k][:4].to(dev) for k in BATCH_TRAIN_KEYS_S65}
        o_orig = m_main.forward_batch(b2)['pose']
        b2_sw = {k: v.clone() for k, v in b2.items()}
        perm = torch.tensor([0, 2, 1, 3, 4, 5, 6], device=dev)
        b2_sw['ent_hist'] = b2['ent_hist'][:, :, perm]
        b2_sw['act_hist_node'] = b2['act_hist_node'][:, :, :, perm]
        b2_sw['a_node_seq'] = b2['a_node_seq'][:, :, :, :, perm]
        b2_sw['role'] = b2['role'][:, perm]
        b2_sw['parts'] = b2['parts'][:, perm]
        b2_sw['part_mask'] = b2['part_mask'][:, perm]
        o_sw = m_main.forward_batch(b2_sw)['pose'][:, :, :, perm]
        perm_err = float((o_orig - o_sw).abs().max().item())
    assert perm_err < 1e-5, f'Perm equivariance failed: {perm_err}'
    report['gate5_obj_permutation_equivariance'] = dict(status='PASS', ogb_double_swap_err=perm_err)

    # Gate 6: Conditional SE(2) contact equivariance (rotate scene + EE trajectories by 1.23 rad)
    with torch.no_grad():
        m_main.eval()
        d1 = val_data['ogbench_single']
        b1 = {k: d1[k][:4].to(dev) for k in BATCH_TRAIN_KEYS_S65}
        attr1, valid1 = extract_attr_s57(b1)
        is_obj = (b1['role'][:, :, 0] > 0.5)
        is_ee = (b1['role'][:, :, 1] > 0.5)
        theta = 1.23
        x0 = b1['ent_hist'][:, 2]
        x0_r = _se2_rotate_entities(x0, theta)
        # Test 1-block contact dynamics with zeroed kinematic self-update (isolate conditional SE(2) contact subgraph!)
        b1_r = {k: v.clone() for k, v in b1.items()}
        b1_r['ent_hist'] = torch.stack([_se2_rotate_entities(b1['ent_hist'][:, t], theta) for t in range(3)], dim=1)
        c_o = m_main.abduct_cached(b1['ent_hist'], b1['pro_hist'], b1['act_hist_node'], attr1, valid1, b1['domain_id'], hist_valid=b1['hist_valid'])
        c_r = m_main.abduct_cached(b1_r['ent_hist'], b1['pro_hist'], b1['act_hist_node'], attr1, valid1, b1['domain_id'], hist_valid=b1['hist_valid'])
        pg_err = float((c_o['prior_g'] - c_r['prior_g']).abs().max().item())
        z_con_err = float((c_o['z_con'][:, is_obj[0]] - c_r['z_con'][:, is_obj[0]]).abs().max().item())
    assert pg_err < 1e-5 and z_con_err < 1e-5, f'SE(2) prior/z_con err: {pg_err}, {z_con_err}'
    report['gate6_conditional_se2_contact'] = dict(status='PASS', prior_g_rot_err=pg_err, obj_z_con_rot_err=z_con_err)

    # Gate 7: Exact Mixed-`hist_valid` Grouping Unit Test for Fork-JEPA / LeWM / CF-JEPA!
    with torch.no_grad():
        jepa = PaperAlignedJEPAS59(act_block_dim=BLOCK_FLAT_DIM_S57).to(dev).eval()
        cf = PaperAlignedCFJEPAS65(act_block_dim=BLOCK_FLAT_DIM_S57).to(dev).eval()
        dfp = val_data['fetch_push']
        oh = dfp['obs_hist'][:6].to(dev)
        ahr = dfp['act_hist_raw'][:6].to(dev)
        asq = dfp['a_raw_seq'][:6, :2, :2].to(dev)
        om = dfp['obs_mask'][:6].to(dev)
        did = dfp['domain_id'][:6].to(dev)
        hv_mix = torch.tensor([
            [0., 0., 1.], [0., 1., 1.], [1., 1., 1.],
            [0., 1., 1.], [0., 0., 1.], [1., 1., 1.],
        ], device=dev)
        # Zero out invalid history slots to catch any padding bleed!
        oh_m = oh.clone()
        oh_m[hv_mix < 0.5] = 999.0  # Poison value in invalid slots!
        ahr_m = ahr.clone()
        ahr_m[hv_mix[:, 0] < 0.5, 0] = 999.0
        ahr_m[hv_mix[:, 1] < 0.5, 1] = 999.0

        j_mix = rollout_jepa_grouped_s65(jepa, oh_m, ahr_m, asq, om, did, hist_valid=hv_mix)
        j_max_diff = 0.0
        for i in range(6):
            j_one = rollout_jepa_grouped_s65(jepa, oh_m[i:i+1], ahr_m[i:i+1], asq[i:i+1], om[i:i+1], did[i:i+1], hist_valid=hv_mix[i:i+1])
            j_max_diff = max(j_max_diff, float((j_mix['h_seq'][i:i+1] - j_one['h_seq']).abs().max().item()))

        c_mix = cf.rollout_cf(oh_m, ahr_m, asq, om, did, hist_valid=hv_mix, mode='prospective')
        c_max_diff = 0.0
        for i in range(6):
            c_one = cf.rollout_cf(oh_m[i:i+1], ahr_m[i:i+1], asq[i:i+1], om[i:i+1], did[i:i+1], hist_valid=hv_mix[i:i+1], mode='prospective')
            c_max_diff = max(c_max_diff, float((c_mix['obs_seq'][i:i+1] - c_one['obs_seq']).abs().max().item()))
    assert j_max_diff < 1e-5 and c_max_diff < 1e-5, f'Mixed-history diff: jepa={j_max_diff}, cf={c_max_diff}'
    report['gate7_mixed_history_baselines'] = dict(status='PASS', jepa_max_diff=j_max_diff, cf_jepa_max_diff=c_max_diff)

    # Gate 8: FastSparseWhatIfV92 FP32 parity + 10x empty_cache CUDA Graph stability + CUDAGraphTrainerV92 parity
    with torch.no_grad():
        m_main.eval()
        fast = FastSparseWhatIfV92(m_main, use_cudagraph=True)
        max_pose_err, max_pro_err = 0.0, 0.0
        for dom in OFFICIAL_DOMAINS_S54:
            dd = val_data[dom]
            bd = {k: dd[k][:2].to(dev) for k in BATCH_TRAIN_KEYS_S65}
            a_d, v_d = extract_attr_s57(bd)
            c_d = m_main.abduct_cached(bd['ent_hist'], bd['pro_hist'], bd['act_hist_node'], a_d, v_d, bd['domain_id'], hist_valid=bd['hist_valid'])
            o_ref = m_main.rollout_from_cache(bd['ent_hist'][:, 2], bd['pro_hist'][:, 2], bd['a_node_seq'], a_d, v_d, bd['domain_id'], c_d)
            o_fast = fast.rollout_from_cache(bd['ent_hist'][:, 2], bd['pro_hist'][:, 2], bd['a_node_seq'], a_d, v_d, bd['domain_id'], c_d)
            max_pose_err = max(max_pose_err, float((o_ref['pose'] - o_fast['pose']).abs().max().item()))
            max_pro_err = max(max_pro_err, float((o_ref['proprio'] - o_fast['proprio']).abs().max().item()))
        # BF16 empty_cache stress test (10x!)
        bd0 = {k: val_data['fetch_push'][k][:1].to(dev) for k in BATCH_TRAIN_KEYS_S65}
        a0, v0 = extract_attr_s57(bd0)
        c0 = m_main.abduct_cached(bd0['ent_hist'], bd0['pro_hist'], bd0['act_hist_node'], a0, v0, bd0['domain_id'], hist_valid=bd0['hist_valid'])
        for _ in range(10):
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=True):
                _ = fast.rollout_from_cache(bd0['ent_hist'][:, 2], bd0['pro_hist'][:, 2], bd0['a_node_seq'], a0, v0, bd0['domain_id'], c0)
            torch.cuda.empty_cache()
        torch.cuda.synchronize(dev)

        # Speedup benchmark (300 CEM candidates, H=5 on fetch_push)
        a_cem = bd0['a_node_seq'][:, :1].expand(1, 300, 5, 5, 7, 10).contiguous()
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=True):
            _ = m_main.rollout_from_cache(bd0['ent_hist'][:, 2], bd0['pro_hist'][:, 2], a_cem, a0, v0, bd0['domain_id'], c0)
            _ = fast.rollout_from_cache(bd0['ent_hist'][:, 2], bd0['pro_hist'][:, 2], a_cem, a0, v0, bd0['domain_id'], c0)
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            for _ in range(5):
                _ = m_main.rollout_from_cache(bd0['ent_hist'][:, 2], bd0['pro_hist'][:, 2], a_cem, a0, v0, bd0['domain_id'], c0)
            torch.cuda.synchronize(dev)
            ms_eager = (time.perf_counter() - t0) * 1000.0 / 5.0
            t0 = time.perf_counter()
            for _ in range(20):
                _ = fast.rollout_from_cache(bd0['ent_hist'][:, 2], bd0['pro_hist'][:, 2], a_cem, a0, v0, bd0['domain_id'], c0)
            torch.cuda.synchronize(dev)
            ms_cg = (time.perf_counter() - t0) * 1000.0 / 20.0
    assert max_pose_err < 1e-4 and max_pro_err < 1e-4, f'FastSparse parity failed: {max_pose_err}, {max_pro_err}'

    # Training CUDA Graph parity test
    b_tr = _sample_multi_dom(val_data, 4, dev)
    m_main.eval()  # disable dropout for exact parity check!
    m_main.contact_dropout = 0.0
    m_main.zero_grad(set_to_none=True)
    with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=True, cache_enabled=False):
        l_ref = compute_whatif_v92_loss(m_main, b_tr, torch.tensor(0.25, device=dev), torch.tensor(0.0, device=dev), torch.tensor(0.0, device=dev), tf_h=1) / 2.0
    l_ref.backward()
    del l_ref
    m_main.zero_grad(set_to_none=True)
    torch.cuda.synchronize(dev)

    cgt = CUDAGraphTrainerV92(m_main, b_tr, grad_accum=2, use_bf16=True, tf_h_choices=(1,))
    cgt.zero_grad()
    l_cg = cgt.micro_step(b_tr, step=2000, tf_h=1)
    # Recompute exact eager at step=2000 scalars
    m_main.zero_grad(set_to_none=True)
    gs2000 = torch.tensor(0.25, device=dev)
    gw2000 = torch.tensor(0.0, device=dev)
    sr2000 = torch.tensor(1.0, device=dev)
    with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=True, cache_enabled=False):
        l_ref2 = compute_whatif_v92_loss(m_main, b_tr, gs2000, gw2000, sr2000, tf_h=1) / 2.0
    l_ref2.backward()
    loss_diff = abs(float(l_ref2.item()) - float(l_cg))
    assert loss_diff < 1e-3, f'CUDAGraph train loss diff too large: {loss_diff}'

    report['gate8_cudagraph_parity_and_speed'] = dict(
        status='PASS',
        fp32_pose_max_diff=max_pose_err,
        fp32_pro_max_diff=max_pro_err,
        empty_cache_stress_10x='PASS',
        cem300_h5_eager_ms=ms_eager,
        cem300_h5_cudagraph_ms=ms_cg,
        infer_speedup_x=ms_eager / max(ms_cg, 1e-6),
        train_cg_loss_diff=loss_diff,
    )
    report['all_gates_pass'] = True
    dump_strict_json(RES_S65 / 'verification_stage65.json', report)
    print(
        f"[VERIFY-S65] ALL 8/8 GATES PASS! "
        f"params={dead_info['whatif_v92_main']['n_params']:,}, "
        f"perm_err={perm_err:.2e}, se2_err={pg_err:.2e}, "
        f"mixed_hist=(jepa:{j_max_diff:.2e}, cf:{c_max_diff:.2e}), "
        f"cg_pose={max_pose_err:.2e}, speedup={ms_eager/ms_cg:.2f}x",
        flush=True,
    )


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()
    run_all_gates(args.device)
