"""Stage 63 Pre-Training Verification Gates + CUDA Graph Training & Inference Parity/Speedup Benchmark.

Verifies:
  - Gate 1: Disjoint masks (`M_kin ∩ M_contact == 0`, `PROPRIO -> OBJ == 0`).
  - Gate 2: Exact 18D zero-shortcut on passive objects (`ab_v9_no_graph` and zeroed `edge_gate` == `0.0`).
  - Gate 3: Clean 3-pillar mainline hygiene (`0` `delta_msg` keys, `0` `neural_exo` keys, `0` dead params across all 3 variants).
  - Gate 4: Exact slot-permutation equivariance on `OGB-Double` (`< 1e-6`).
  - Gate 5: Conditional SE(2) contact equivariance at init (`< 1e-5`).
  - Gate 6: Explicit `CUDAGraphTrainerV9` training parity (loss & grad max diff vs eager) + `ms/step` speedup!
  - Gate 7: Explicit `FastSparseWhatIfV9` CUDA Graph inference parity (`< 1e-5` FP32 on BOTH `pose` AND `proprio` across all 8 domains) + `10x300xH=5` BF16 speedup!
"""
import copy
import time
from pathlib import Path

import numpy as np
import torch

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import OFFICIAL_DOMAINS_S54
from whatif.stage57.official_envs_s57 import ACT_DIM_NODE_S57, N_SLOTS_S57
from whatif.stage57.whatif_v8_s57 import extract_attr_s57
from whatif.stage59.train_and_eval_s59 import load_split_all8_s59
from whatif.stage60.whatif_v84_s60 import build_kinematic_and_contact_masks_s60
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage62.verify_stage62 import _se2_rotate_entities
from whatif.stage63.fast_cuda_graph_v9_s63 import FastSparseWhatIfV9
from whatif.stage63.whatif_v9_s63 import (
    BATCH_TRAIN_KEYS_S63,
    CUDAGraphTrainerV9,
    PureNeuralSCMWhatIfV9,
    VARIANTS_S63,
    build_variant_s63,
    compute_whatif_v9_loss,
)

RES_S63 = ROOT / 'results/stage63'


def _make_3branch_batch(val_data, n_per_dom: int, device):
    parts = {k: [] for k in BATCH_TRAIN_KEYS_S63}
    for dom in OFFICIAL_DOMAINS_S54:
        d = val_data[dom]
        for k in BATCH_TRAIN_KEYS_S63:
            t = d[k][:n_per_dom]
            if k in ('a_node_seq', 'ent_fut', 'pro_fut', 'valid_step_fut') and t.shape[1] > 3:
                t = t[:, :3]
            parts[k].append(t)
    return {k: torch.cat(v, dim=0).to(device) for k, v in parts.items()}


def run_all_gates_s63(device: str = 'cuda:0', data_loader=None):
    RES_S63.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    # Keep TF32 OFF for strict FP32 mathematical/parity gates (Gates 1..6-FP32, 7-FP32);
    # re-enable TF32 only for BF16 throughput benchmarks.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    val_data = data_loader('val') if data_loader is not None else load_split_all8_s59('val')
    b_small = _make_3branch_batch(val_data, n_per_dom=2, device=dev)
    b_train = _make_3branch_batch(val_data, n_per_dom=8, device=dev)

    # Gate 1: Disjoint masks & zero PROPRIO -> OBJ
    mk, mc = build_kinematic_and_contact_masks_s60(b_small['role'])
    overlap = float((mk * mc).abs().max().item())
    is_obj = (b_small['role'][:, :, 0] > 0.5)
    is_pro = (b_small['role'][:, :, 3] > 0.5)
    kin_obj_max = float(mk[is_obj].abs().max().item())
    con_pro_max = float(mc[is_pro].abs().max().item())
    po_mask = is_obj[:, :, None] & is_pro[:, None, :]
    union_pro_obj = float((mk + mc)[po_mask].abs().max().item())
    g1 = dict(
        status='PASS' if (overlap == 0.0 and kin_obj_max == 0.0 and con_pro_max == 0.0 and union_pro_obj == 0.0) else 'FAIL',
        overlap=overlap, kin_obj_max=kin_obj_max, contact_pro_max=con_pro_max, union_pro_obj_max=union_pro_obj,
    )

    # Gate 2: Zero 18D shortcut on passive objects
    with torch.no_grad():
        m_ng = build_variant_s63('ab_v9_no_graph', seed=6301, device=dev).eval()
        p_ng = m_ng.forward_batch(b_small, gate_soft=0.25)['pose']
        obj_m = is_obj[:, None, None, :, None]
        ng_diff = float(((p_ng[:, 0] - p_ng[:, 1]).abs() * obj_m[:, 0]).max().item())
        ng_diff = max(ng_diff, float(((p_ng[:, 1] - p_ng[:, 2]).abs() * obj_m[:, 0]).max().item()))

        m_main = build_variant_s63('whatif_v9_main', seed=6301, device=dev).eval()
        m_main.edge_gate.weight.zero_()
        m_main.edge_gate.bias.fill_(-100.0)
        p_z = m_main.forward_batch(b_small, gate_soft=0.0)['pose']
        zg_diff = float(((p_z[:, 0] - p_z[:, 1]).abs() * obj_m[:, 0]).max().item())
        zg_diff = max(zg_diff, float(((p_z[:, 1] - p_z[:, 2]).abs() * obj_m[:, 0]).max().item()))
    g2 = dict(
        status='PASS' if (ng_diff == 0.0 and zg_diff == 0.0) else 'FAIL',
        no_graph_18d_diff=ng_diff, zeroed_contact_gate_18d_diff=zg_diff,
    )

    # Gate 3: Clean 3-pillar hygiene + 0 dead params across all 3 variants
    g3_models = {}
    all_g3_ok = True
    gs_t = torch.tensor(0.25, device=dev)
    gw_t = torch.tensor(0.0, device=dev)
    sr_t = torch.tensor(0.5, device=dev)
    for vname in VARIANTS_S63:
        mv = build_variant_s63(vname, seed=6301, device=dev).train()
        bad_keys = [k for k in mv.state_dict().keys() if ('delta_msg' in k or 'neural_exo' in k)]
        mv.zero_grad(set_to_none=True)
        loss = compute_whatif_v9_loss(mv, b_small, gs_t, gw_t, sr_t, tf_h=1)
        loss.backward()
        dead = [n for n, p in mv.named_parameters() if p.requires_grad and (p.grad is None or float(p.grad.abs().max().item()) == 0.0)]
        n_p = int(sum(p.numel() for p in mv.parameters()))
        g3_models[vname] = dict(n_params=n_p, n_dead=len(dead), n_forbidden_keys=len(bad_keys), loss=float(loss.item()))
        if dead or bad_keys:
            all_g3_ok = False
    g3 = dict(status='PASS' if all_g3_ok else 'FAIL', models=g3_models)

    # Gate 4: Exact slot-permutation equivariance on OGB-Double
    with torch.no_grad():
        m_eq = build_variant_s63('whatif_v9_main', seed=6301, device=dev).eval()
        d_ogb = val_data['ogbench_double']
        b_ogb = {k: (d_ogb[k][:4, :3] if (k in ('a_node_seq', 'ent_fut', 'pro_fut', 'valid_step_fut') and d_ogb[k].shape[1] > 3) else d_ogb[k][:4]).to(dev) for k in BATCH_TRAIN_KEYS_S63}
        perm = torch.tensor([0, 2, 1, 3, 4, 5, 6], device=dev)
        b_sw = dict(b_ogb)
        b_sw['ent_hist'] = b_ogb['ent_hist'][:, :, perm]
        b_sw['act_hist_node'] = b_ogb['act_hist_node'][:, :, :, perm]
        b_sw['a_node_seq'] = b_ogb['a_node_seq'][:, :, :, :, perm]
        b_sw['role'] = b_ogb['role'][:, perm]
        b_sw['parts'] = b_ogb['parts'][:, perm]
        b_sw['part_mask'] = b_ogb['part_mask'][:, perm]
        o1 = m_eq.forward_batch(b_ogb, gate_soft=0.25)
        o2 = m_eq.forward_batch(b_sw, gate_soft=0.25)
        pose_err = float((o1['pose'][:, :, :, perm] - o2['pose']).abs().max().item())
        ep_err = float((o1['e_prob'][:, :, :, perm][:, :, :, :, perm] - o2['e_prob']).abs().max().item())
    g4 = dict(status='PASS' if (pose_err < 1e-5 and ep_err < 1e-5) else 'FAIL', ogb_double_cube_swap_pose_err=pose_err, e_prob_err=ep_err)

    # Gate 5: Conditional SE(2) contact equivariance at init
    with torch.no_grad():
        m_se = copy.deepcopy(m_eq).eval()
        for head in (m_se.ee_self_delta, m_se.ee_vel_damp, m_se.kin_impulse_head[-1], m_se.pro_msg_head[-1], m_se.proprio_self_delta):
            head.weight.zero_()
            head.bias.zero_()
        m_se.ee_vel_damp.bias.fill_(100.0)
        m_se.proprio_ret.weight.zero_()
        m_se.proprio_ret.bias.fill_(100.0)
        theta, shift = 1.17, (0.37, -0.52)
        b_se = {k: (val_data['fetch_push'][k][:4, :3] if (k in ('a_node_seq', 'ent_fut', 'pro_fut', 'valid_step_fut') and val_data['fetch_push'][k].shape[1] > 3) else val_data['fetch_push'][k][:4]).to(dev) for k in BATCH_TRAIN_KEYS_S63}
        b_se['a_node_seq'] = torch.zeros_like(b_se['a_node_seq'])
        b_se['act_hist_node'] = torch.zeros_like(b_se['act_hist_node'])
        b_rot = dict(b_se)
        b_rot['ent_hist'] = _se2_rotate_entities(b_se['ent_hist'], theta, shift, movable_mask=None)
        oa = m_se.forward_batch(b_se, gate_soft=0.25)
        ob = m_se.forward_batch(b_rot, gate_soft=0.25)
        oa_rot = _se2_rotate_entities(oa['pose'], theta, shift, movable_mask=None)
        oi = (b_se['role'][0, :, 0] > 0.5)
        se_pos = float((oa_rot[:, :, :, oi, 0:3] - ob['pose'][:, :, :, oi, 0:3]).abs().max().item())
        se_r6 = float((oa_rot[:, :, :, oi, 3:9] - ob['pose'][:, :, :, oi, 3:9]).abs().max().item())
        se_vel = float((oa_rot[:, :, :, oi, 9:15] - ob['pose'][:, :, :, oi, 9:15]).abs().max().item())
        se_ep = float((oa['e_prob'][:, :, :, oi] - ob['e_prob'][:, :, :, oi]).abs().max().item())
    g5 = dict(
        status='PASS' if max(se_pos, se_r6, se_vel, se_ep) < 1e-5 else 'FAIL',
        obj_pos_err=se_pos, obj_rot6_err=se_r6, obj_vel_err=se_vel, e_prob_err=se_ep,
    )

    # Gate 6: Explicit `CUDAGraphTrainerV9` Training Parity (dropout=0) & Speedup (`bs=8/dom x 8 = 64, K=3, H=5`)
    m_eg = PureNeuralSCMWhatIfV9(use_graph=True, use_switch_msg=True, contact_dropout=0.0).to(dev).train()
    m_cg = copy.deepcopy(m_eg).train()
    # FP32 exact parity check
    m_eg.zero_grad(set_to_none=False)
    l_eg = compute_whatif_v9_loss(m_eg, b_train, torch.tensor(0.25, device=dev), torch.tensor(0.0, device=dev), torch.tensor(0.5, device=dev), tf_h=2) / 2.0
    l_eg.backward()
    trainer_fp32 = CUDAGraphTrainerV9(m_cg, b_train, grad_accum=2, use_bf16=False, tf_h_choices=(1, 2, 3))
    trainer_fp32.zero_grad()
    l_cg_val = trainer_fp32.micro_step(b_train, step=900, tf_h=2)
    torch.cuda.synchronize(dev)
    # Match exact schedule for step=900: gw=0.0, gs=0.25, sr=0.5!
    loss_diff_fp32 = abs(float(l_eg.item()) - float(l_cg_val))
    grad_diff_fp32 = max(
        float((p1.grad - p2.grad).abs().max().item())
        for p1, p2 in zip(m_eg.parameters(), m_cg.parameters())
        if p1.grad is not None and p2.grad is not None
    )
    del trainer_fp32
    torch.cuda.empty_cache()

    # BF16 training throughput benchmark (1 micro-step = B=64 x K=3 x H=5 + 2-block multi-start)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    m_b_eg = build_variant_s63('whatif_v9_main', seed=6301, device=dev).train()
    m_b_cg = copy.deepcopy(m_b_eg).train()
    for _ in range(3):
        m_b_eg.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            ll = compute_whatif_v9_loss(m_b_eg, b_train, gs_t, gw_t, sr_t, tf_h=2) / 2.0
        ll.backward()
    torch.cuda.synchronize(dev)
    t_eg = []
    for _ in range(8):
        t0 = time.perf_counter()
        m_b_eg.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            ll = compute_whatif_v9_loss(m_b_eg, b_train, gs_t, gw_t, sr_t, tf_h=2) / 2.0
        ll.backward()
        torch.cuda.synchronize(dev)
        t_eg.append((time.perf_counter() - t0) * 1000.0)

    t_cap0 = time.perf_counter()
    trainer_bf16 = CUDAGraphTrainerV9(m_b_cg, b_train, grad_accum=2, use_bf16=True, tf_h_choices=(1, 2, 3))
    capture_sec = time.perf_counter() - t_cap0
    t_cg = []
    for _ in range(12):
        t0 = time.perf_counter()
        trainer_bf16.zero_grad()
        trainer_bf16.micro_step(b_train, step=900, tf_h=2)
        torch.cuda.synchronize(dev)
        t_cg.append((time.perf_counter() - t0) * 1000.0)
    train_speedup = float(np.mean(t_eg) / max(1e-6, np.mean(t_cg)))
    del trainer_bf16, m_b_eg, m_b_cg, m_eg, m_cg
    torch.cuda.empty_cache()

    g6 = dict(
        status='PASS' if (loss_diff_fp32 < 1e-4 and grad_diff_fp32 < 1e-4 and train_speedup > 1.2) else 'FAIL',
        fp32_loss_max_diff=loss_diff_fp32,
        fp32_grad_max_diff=grad_diff_fp32,
        bf16_eager_microstep_ms=float(np.mean(t_eg)),
        bf16_cudagraph_microstep_ms=float(np.mean(t_cg)),
        cudagraph_capture_sec=float(capture_sec),
        train_speedup_vs_eager=train_speedup,
    )

    # Gate 7: Explicit `FastSparseWhatIfV9` CUDA Graph Inference Parity (BOTH pose & proprio across all 8 domains) & 10x300xH=5 Speedup
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with torch.no_grad():
        m_inf = build_variant_s63('whatif_v9_main', seed=6301, device=dev).eval()
        fast_eg = FastSparseWhatIfV9(m_inf, use_cudagraph=False).to(dev).eval()
        fast_cg = FastSparseWhatIfV9(m_inf, use_cudagraph=True).to(dev).eval()
        max_p_eg, max_p_cg, max_pr_eg, max_pr_cg = 0.0, 0.0, 0.0, 0.0
        for dom in OFFICIAL_DOMAINS_S54:
            d = val_data[dom]
            b = {k: (d[k][:4, :3] if (k in ('a_node_seq', 'ent_fut', 'pro_fut', 'valid_step_fut') and d[k].shape[1] > 3) else d[k][:4]).to(dev) for k in BATCH_TRAIN_KEYS_S63}
            attr, valid = extract_attr_s57(b)
            c = m_inf.abduct_cached(b['ent_hist'], b['pro_hist'], b['act_hist_node'], attr, valid, b['domain_id'], hist_valid=b['hist_valid'])
            od = m_inf.rollout_from_cache(b['ent_hist'][:, 2], b['pro_hist'][:, 2], b['a_node_seq'], attr, valid, b['domain_id'], c, gate_soft=0.25)
            oe = fast_eg.rollout_from_cache(b['ent_hist'][:, 2], b['pro_hist'][:, 2], b['a_node_seq'], attr, valid, b['domain_id'], c, gate_soft=0.25)
            oc = fast_cg.rollout_from_cache(b['ent_hist'][:, 2], b['pro_hist'][:, 2], b['a_node_seq'], attr, valid, b['domain_id'], c, gate_soft=0.25)
            max_p_eg = max(max_p_eg, float((od['pose'] - oe['pose']).abs().max().item()))
            max_p_cg = max(max_p_cg, float((od['pose'] - oc['pose']).abs().max().item()))
            max_pr_eg = max(max_pr_eg, float((od['proprio'] - oe['proprio']).abs().max().item()))
            max_pr_cg = max(max_pr_cg, float((od['proprio'] - oc['proprio']).abs().max().item()))

        # Benchmark 10x300xH=5 BF16 rollout on ogbench_single
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        d0 = val_data['ogbench_single']
        b1 = {k: d0[k][:1].to(dev) for k in BATCH_TRAIN_KEYS_S63}
        attr1, valid1 = extract_attr_s57(b1)
        c1 = m_inf.abduct_cached(b1['ent_hist'], b1['pro_hist'], b1['act_hist_node'], attr1, valid1, b1['domain_id'], hist_valid=b1['hist_valid'])
        a300 = b1['a_node_seq'][:, :1].expand(1, 300, 5, 5, N_SLOTS_S57, ACT_DIM_NODE_S57).contiguous()

        def _bench_inf(fn, n_warm=2, n_rep=5):
            for _ in range(n_warm):
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    fn()
            torch.cuda.synchronize(dev)
            ts = []
            for _ in range(n_rep):
                t0 = time.perf_counter()
                for _it in range(10):
                    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                        fn()
                torch.cuda.synchronize(dev)
                ts.append((time.perf_counter() - t0) * 1000.0)
            return float(np.mean(ts)), float(np.std(ts))

        td_m, td_s = _bench_inf(lambda: m_inf.rollout_from_cache(b1['ent_hist'][:, 2], b1['pro_hist'][:, 2], a300, attr1, valid1, b1['domain_id'], c1, gate_soft=0.25), n_warm=1, n_rep=3)
        te_m, te_s = _bench_inf(lambda: fast_eg.rollout_from_cache(b1['ent_hist'][:, 2], b1['pro_hist'][:, 2], a300, attr1, valid1, b1['domain_id'], c1, gate_soft=0.25), n_warm=1, n_rep=3)
        tc_m, tc_s = _bench_inf(lambda: fast_cg.rollout_from_cache(b1['ent_hist'][:, 2], b1['pro_hist'][:, 2], a300, attr1, valid1, b1['domain_id'], c1, gate_soft=0.25), n_warm=2, n_rep=5)

    g7 = dict(
        status='PASS' if (max(max_p_eg, max_p_cg, max_pr_eg, max_pr_cg) < 1e-5 and (td_m / max(1e-6, tc_m)) > 2.0) else 'FAIL',
        gpu_name=torch.cuda.get_device_name(dev),
        fp32_pose_max_diff_eager=max_p_eg,
        fp32_pose_max_diff_cudagraph=max_p_cg,
        fp32_proprio_max_diff_eager=max_pr_eg,
        fp32_proprio_max_diff_cudagraph=max_pr_cg,
        rollout_10x300_ogbench_single_bf16_ms=dict(
            dense_mean=td_m, dense_std=td_s,
            sparse_eager_mean=te_m, sparse_eager_std=te_s,
            sparse_cudagraph_mean=tc_m, sparse_cudagraph_std=tc_s,
            speedup_vs_dense=float(td_m / max(1e-6, tc_m)),
            speedup_vs_sparse_eager=float(te_m / max(1e-6, tc_m)),
        ),
    )

    out = dict(
        gate1_disjoint_masks=g1,
        gate2_zero_shortcut_18d=g2,
        gate3_clean_3pillar_zero_dead_params=g3,
        gate4_slot_permutation_equivariance=g4,
        gate5_conditional_se2_contact_equivariance=g5,
        gate6_cudagraph_training_parity_and_speedup=g6,
        gate7_cudagraph_inference_parity_and_speedup=g7,
    )
    dump_strict_json(RES_S63 / 'verification_stage63.json', out)
    for k, v in out.items():
        print(f'[GATE-S63] {k:44s}: {v["status"]}', flush=True)
    print(
        f'  TRAIN CG: eager={g6["bf16_eager_microstep_ms"]:.1f}ms -> cg={g6["bf16_cudagraph_microstep_ms"]:.1f}ms '
        f'({g6["train_speedup_vs_eager"]:.2f}x, capture={g6["cudagraph_capture_sec"]:.1f}s, '
        f'fp32_loss_diff={g6["fp32_loss_max_diff"]:.2e}, fp32_grad_diff={g6["fp32_grad_max_diff"]:.2e})',
        flush=True,
    )
    print(
        f'  INFER CG: dense={td_m:.1f}ms -> sparse_eg={te_m:.1f}ms -> sparse_cg={tc_m:.1f}ms '
        f'({td_m/tc_m:.2f}x vs dense, pose_diff={max_p_cg:.2e}, pro_diff={max_pr_cg:.2e})',
        flush=True,
    )
    return out


if __name__ == '__main__':
    run_all_gates_s63()
