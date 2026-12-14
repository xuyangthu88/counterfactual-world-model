"""Stage 58 Training, Decoupled 3D Evaluation, Final-Weight Audit, Sharded CEM, and Same-GPU Latency for WhatIf-v8.2.

Preserves 100% of Stage 57's frozen dataset (`data/stage57/`), frozen JEPA checkpoints (`results/stage57/`),
exact unconfounded 3D metric helpers (`_compute_metrics_from_predictions`, `evaluate_analytical_baselines_s57`),
and Fork-JEPA-aligned Goal-State CEM (`Stage57GoalStateAdapter`, `evaluate_cem_goal_state_s57`), so EVERY Stage 58
(`v8.2`) vs Stage 57 (`v8.1` / `v8.0`) vs JEPA comparison is 100% apples-to-apples!
"""
import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import OFFICIAL_DOMAINS_S54
from whatif.stage57.collect_official_s57 import DATA_S57
from whatif.stage57.official_envs_s57 import BLOCK_STEPS_S57, OfficialEnvS57
from whatif.stage57.planner_s57 import (
    ForkJEPAAlignedCEMS57,
    Stage57GoalStateAdapter,
    evaluate_cem_goal_state_s57,
)
from whatif.stage57.train_and_eval_s57 import (
    JEPA_CONFIGS_S57,
    RES_S57,
    WHATIF_GPU_KEYS_S57,
    _build_contact_indices,
    _compute_metrics_from_predictions,
    compute_train_norm_stats_whatif_s57,
    evaluate_analytical_baselines_s57,
    evaluate_model_decomposed_s57,
    load_model_s57,
    load_split_all8_s57,
    sample_balanced_batch_s57,
    stage_split_on_gpu_s57,
)
from whatif.stage58.whatif_v82_s58 import (
    PureNeuralSCMWhatIfV82,
    compute_whatif_v82_loss,
)

RES_S58 = ROOT / 'results/stage58'

# Strictly matched unified v8.2 configurations across ALL 5 graph variants
WHATIF_CONFIGS_S58 = {
    'whatif_v82_full':     dict(width=128, edge_dim=256, n_hops=2, exo_mode='neural', use_graph=True,  use_delta_msg=True,  use_switch_msg=True,  use_recurrent_mem=True, use_inv_act=True, dropout=0.02, arch_ver='v8.2'),
    'whatif_v82_no_exo':   dict(width=128, edge_dim=256, n_hops=2, exo_mode='none',   use_graph=True,  use_delta_msg=True,  use_switch_msg=True,  use_recurrent_mem=True, use_inv_act=True, dropout=0.02, arch_ver='v8.2'),
    'whatif_v82_no_graph': dict(width=128, edge_dim=256, n_hops=2, exo_mode='none',   use_graph=False, use_delta_msg=False, use_switch_msg=False, use_recurrent_mem=True, use_inv_act=True, dropout=0.02, arch_ver='v8.2'),
    'ab_v82_no_delta':     dict(width=128, edge_dim=256, n_hops=2, exo_mode='none',   use_graph=True,  use_delta_msg=False, use_switch_msg=True,  use_recurrent_mem=True, use_inv_act=True, dropout=0.02, arch_ver='v8.2'),
    'ab_v82_no_switch':    dict(width=128, edge_dim=256, n_hops=2, exo_mode='none',   use_graph=True,  use_delta_msg=True,  use_switch_msg=False, use_recurrent_mem=True, use_inv_act=True, dropout=0.02, arch_ver='v8.2'),
}


def load_model_s58(model_kind, device, load_readout=False):
    if model_kind in WHATIF_CONFIGS_S58:
        ckpt = torch.load(RES_S58 / f'wm_s58_{model_kind}.pt', map_location='cpu', weights_only=False)
        m = PureNeuralSCMWhatIfV82(**ckpt['config']).to(device)
        m.load_state_dict(ckpt['model_state'], strict=True)
        m.eval()
        return m, None, ckpt
    return load_model_s57(model_kind, device, load_readout=load_readout)


def train_whatif_s58(variant, steps=5000, bs_per_dom=16, lr=1.8e-3, seed=5801, tf_k=2, device='cuda'):
    RES_S58.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)

    train_data = load_split_all8_s57('train')
    val_data = load_split_all8_s57('val')
    contact_idx_np = _build_contact_indices(train_data)
    pro_m, pro_s, sc_c, sc_d, cm_c, cm_d, sc_ec, sc_ed = compute_train_norm_stats_whatif_s57(train_data)
    train_gpu = stage_split_on_gpu_s57(train_data, WHATIF_GPU_KEYS_S57, dev)
    contact_idx_gpu = {dom: torch.as_tensor(arr, device=dev, dtype=torch.long) for dom, arr in contact_idx_np.items()}
    del train_data

    # EXACT Single-Factor Alignment (`full` vs `no_exo` / all ablations):
    #   1. Seed immediately before model init (`neural_exo_*` created LAST) -> 0.0 bit-identical shared init!
    #   2. Dedicated `batch_gen` drives BOTH minibatch sampling AND `tf_h_indices` -> 0.0 bit-identical training stream!
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = WHATIF_CONFIGS_S58[variant]
    model = PureNeuralSCMWhatIfV82(**cfg).to(dev)
    model.set_norm_stats(pro_m, pro_s, sc_c, sc_d, cm_c, cm_d, sc_ec, sc_ed)
    ema_model = copy.deepcopy(model).eval()
    batch_gen = torch.Generator(device=dev).manual_seed(seed + 10000)
    tf_rng = np.random.default_rng(seed + 20000)

    n_params = sum(p.numel() for p in model.parameters())
    print(f'=== Training {variant} ({cfg["arch_ver"]}, {n_params:,} params, steps={steps}, bs={bs_per_dom}/dom, tf_k={tf_k}, dev={dev}) ===', flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)

    def _lr_mult(st):
        if st <= 150:
            return float(st) / 150.0
        prog = float(st - 150) / max(1.0, float(steps - 150))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)

    best_score = -1e9
    best_state = None
    best_step = 0
    t0 = time.monotonic()
    history = []

    for step in range(1, steps + 1):
        model.train()
        batch = sample_balanced_batch_s57(
            train_gpu, bs_per_dom, None, dev,
            contact_idx=contact_idx_gpu, contact_prob=0.60, gpu_staged=True, torch_gen=batch_gen,
        )
        tf_h = tf_rng.choice([1, 2, 3, 4], size=int(tf_k), replace=False).tolist() if tf_k > 0 else []
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
            loss, parts = compute_whatif_v82_loss(
                model, batch, step=step, total_steps=steps, tf_h_indices=tf_h, return_parts=True,
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()

        ema_decay = min(0.995, 1.0 - 1.0 / max(5.0, float(step)))
        with torch.no_grad():
            for pe, pm in zip(ema_model.parameters(), model.parameters()):
                pe.mul_(ema_decay).add_(pm, alpha=1.0 - ema_decay)

        if step in (250, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, steps) or (step % 500 == 0):
            ev = evaluate_model_decomposed_s57(variant, ema_model, val_data, dev, bs=64)
            s1, s5 = ev['summary']['H1'], ev['summary']['H5']
            m1, m5 = ev['summary_mujoco_pusht5']['H1'], ev['summary_mujoco_pusht5']['H5']
            val_score = (
                0.35 * s1['Passive_PosEff_R2'] + 0.35 * s5['Passive_PosEff_R2']
                + 0.15 * s1['Passive_PosDisp_R2'] + 0.15 * s5['Passive_PosDisp_R2']
            )
            gp = s1.get('graph_proxy', {})
            ep_c = gp.get('ep_ee_to_obj_contact', 0.0)
            ep_nc = gp.get('ep_ee_to_obj_noncontact', 0.0)
            auroc = gp.get('ep_contact_proxy_auroc', float('nan'))
            elapsed = time.monotonic() - t0
            print(
                f'  [{variant}] st={step:4d}/{steps} ({elapsed / step:.2f}s) L={float(loss):.2f} '
                f'| 8D H1: PosEff={s1["Passive_PosEff_R2"]*100:5.1f}% (RMSE={s1["Passive_PosEff_RMSE"]:.3f}) '
                f'PosDisp={s1["Passive_PosDisp_R2"]*100:5.1f}% RobEff={s1["Robot_PosEff_R2"]*100:4.1f}% '
                f'| H5: PosEff={s5["Passive_PosEff_R2"]*100:5.1f}% PosDisp={s5["Passive_PosDisp_R2"]*100:5.1f}% '
                f'| 5D H1/H5={m1["Passive_PosEff_R2"]*100:4.1f}%/{m5["Passive_PosEff_R2"]*100:4.1f}% '
                f'| ep={ep_c:.2f}/{ep_nc:.2f} AUC={auroc:.2f}',
                flush=True,
            )
            history.append(dict(step=step, loss=float(loss), val_score=val_score, H1=s1, H5=s5))
            if val_score > best_score:
                best_score = val_score
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}

    ckpt = dict(
        variant=variant,
        config=cfg,
        arch_ver=cfg['arch_ver'],
        n_params=n_params,
        seed=int(seed),
        batch_seed=int(seed + 10000),
        tf_seed=int(seed + 20000),
        tf_k=int(tf_k),
        bs_per_dom=int(bs_per_dom),
        steps=int(steps),
        best_step=best_step,
        best_val_score=best_score,
        train_seconds=float(time.monotonic() - t0),
        model_state=best_state,
        history=history,
    )
    out_p = RES_S58 / f'wm_s58_{variant}.pt'
    torch.save(ckpt, out_p)
    print(f'[SAVED] {out_p} (best_step={best_step}, best_val_score={best_score:.4f}, dt={ckpt["train_seconds"]:.1f}s)', flush=True)


@torch.no_grad()
def run_causal_and_weight_audits_s58(device='cuda'):
    """Post-training audits on FINAL Stage 58 checkpoints (18D graph-zeroing hook, PROPRIO ablation, exo init+batch parity)."""
    dev = torch.device(device)
    test_data = load_split_all8_s57('test')

    full_m, _, full_ckpt = load_model_s58('whatif_v82_full', dev)
    noexo_m, _, noexo_ckpt = load_model_s58('whatif_v82_no_exo', dev)

    # 1. Exact single-factor exo parameter + init parity check
    fk = set(full_ckpt['model_state'].keys())
    nk = set(noexo_ckpt['model_state'].keys())
    diff_keys = sorted(list(fk ^ nk))
    all_exo_only = all(k.startswith('neural_exo_') for k in diff_keys)

    seed_chk = int(full_ckpt.get('seed', 5801))
    torch.manual_seed(seed_chk)
    m_init_f = PureNeuralSCMWhatIfV82(**WHATIF_CONFIGS_S58['whatif_v82_full'])
    torch.manual_seed(seed_chk)
    m_init_n = PureNeuralSCMWhatIfV82(**WHATIF_CONFIGS_S58['whatif_v82_no_exo'])
    sf_init = m_init_f.state_dict()
    sn_init = m_init_n.state_dict()
    max_shared_init_diff = max(float((sf_init[k] - sn_init[k]).abs().max().item()) for k in sn_init.keys())

    # 2. Final-weight 18D causal graph zeroing hook (verifies 100% of passive CF effect flows through contact graph!)
    ev_normal = evaluate_model_decomposed_s57('whatif_v82_full', full_m, test_data, dev)
    orig_eg = full_m.edge_gate

    class _ZeroGate(torch.nn.Module):
        def forward(self, x):
            return x.new_full((*x.shape[:-1], 1), -1e4)

    full_m.edge_gate = _ZeroGate().to(dev)
    ev_zeroed = evaluate_model_decomposed_s57('whatif_v82_full', full_m, test_data, dev)
    max_passive_diff_zeroed_18d = 0.0
    for dom in OFFICIAL_DOMAINS_S54:
        b = {k: v[:32].to(dev) for k, v in test_data[dom].items()}
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
            oz = full_m.forward_batch(b, gate_soft=0.25, exo_weight=1.0, return_inv=False)['pose'].float()
        om = (b['role'][0, :, 0] > 0.5)
        diff = (oz[:, 1, :, om, :] - oz[:, 2, :, om, :]).abs().max().item()
        max_passive_diff_zeroed_18d = max(max_passive_diff_zeroed_18d, float(diff))
    full_m.edge_gate = orig_eg

    # 3. Final-weight native PROPRIO Slot-6 ablation across all 7 proprio-bearing domains
    pro_ablate = {}
    for dom in OFFICIAL_DOMAINS_S54:
        b = {k: v[:64].to(dev) for k, v in test_data[dom].items()}
        if float(b['role'][0, 6, 3].item()) < 0.5:
            continue
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
            o_norm = full_m.forward_batch(b, gate_soft=0.25, exo_weight=1.0, return_inv=False)
        b_z = {k: (v.clone() if k == 'pro_hist' else v) for k, v in b.items()}
        b_z['pro_hist'].zero_()
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
            o_z = full_m.forward_batch(b_z, gate_soft=0.25, exo_weight=1.0, return_inv=False)
        role0 = b['role'][0]
        ee_m = role0[:, 1] > 0.5
        obj_m = role0[:, 0] > 0.5
        pro_ablate[dom] = dict(
            ee_pos_delta_rms=float((o_norm['pose'][:, 1:, 0, ee_m, :3] - o_z['pose'][:, 1:, 0, ee_m, :3]).pow(2).mean().sqrt().item()),
            obj_pos_delta_rms=float((o_norm['pose'][:, 1:, 0, obj_m, :3] - o_z['pose'][:, 1:, 0, obj_m, :3]).pow(2).mean().sqrt().item()),
            proprio_pred_delta_rms=float((o_norm['proprio'][:, 1:, 0] - o_z['proprio'][:, 1:, 0]).pow(2).mean().sqrt().item()),
            ep_pro_to_obj_max=float(o_norm['e_prob'][:, :, :, obj_m, 6].abs().max().item()),
        )

    # 4. Trained weight finiteness across ALL Stage 58 + frozen Stage 57 JEPA checkpoints
    weight_audit = {}
    for var in list(WHATIF_CONFIGS_S58.keys()):
        p = RES_S58 / f'wm_s58_{var}.pt'
        if not p.exists():
            continue
        ck = torch.load(p, map_location='cpu', weights_only=False)
        st = ck['model_state']
        n_nonfinite = sum(1 for v in st.values() if torch.is_floating_point(v) and not torch.isfinite(v).all())
        weight_audit[var] = dict(
            arch_ver=ck.get('arch_ver', 'v8.2'),
            n_params=int(ck['n_params']),
            n_keys=len(st),
            n_nonfinite=int(n_nonfinite),
            seed=ck.get('seed'),
            batch_seed=ck.get('batch_seed'),
            tf_seed=ck.get('tf_seed'),
            best_step=ck.get('best_step'),
        )
    for var in list(JEPA_CONFIGS_S57.keys()):
        p = RES_S57 / f'wm_s57_{var}.pt'
        if not p.exists():
            continue
        ck = torch.load(p, map_location='cpu', weights_only=False)
        st = ck['model_state']
        n_nonfinite = sum(1 for v in st.values() if torch.is_floating_point(v) and not torch.isfinite(v).all())
        weight_audit[var] = dict(
            arch_ver='jepa_s57_frozen',
            n_params=int(ck['n_params']),
            n_keys=len(st),
            n_nonfinite=int(n_nonfinite),
            phase1_drift=float(ck.get('phase1_drift', 0.0)),
        )

    audit = dict(
        exo_single_factor_audit=dict(
            n_diff_keys=len(diff_keys),
            all_neural_exo_only=all_exo_only,
            shared_init_max_diff=max_shared_init_diff,
            same_seed=bool(full_ckpt.get('seed') == noexo_ckpt.get('seed')),
            same_batch_seed=bool(full_ckpt.get('batch_seed') == noexo_ckpt.get('batch_seed')),
            same_tf_seed=bool(full_ckpt.get('tf_seed') == noexo_ckpt.get('tf_seed')),
            diff_keys=diff_keys,
        ),
        causal_graph_zeroing_hook=dict(
            normal_H1_Passive_PosEff_R2=ev_normal['summary']['H1']['Passive_PosEff_R2'],
            zeroed_H1_Passive_PosEff_R2=ev_zeroed['summary']['H1']['Passive_PosEff_R2'],
            normal_H5_Passive_PosEff_R2=ev_normal['summary']['H5']['Passive_PosEff_R2'],
            zeroed_H5_Passive_PosEff_R2=ev_zeroed['summary']['H5']['Passive_PosEff_R2'],
            normal_H1_Passive_PosEff_RMSE=ev_normal['summary']['H1']['Passive_PosEff_RMSE'],
            zeroed_H1_Passive_PosEff_RMSE=ev_zeroed['summary']['H1']['Passive_PosEff_RMSE'],
            max_passive_cf_diff_18d_when_graph_zeroed=max_passive_diff_zeroed_18d,
            zero_shortcut_verified=bool(max_passive_diff_zeroed_18d < 1e-6),
        ),
        final_graph_proxy_summary=dict(
            H1=ev_normal['summary']['H1']['graph_proxy'],
            H5=ev_normal['summary']['H5']['graph_proxy'],
        ),
        proprio_slot6_ablation=pro_ablate,
        weight_audit=weight_audit,
    )
    out_p = RES_S58 / 'trained_weight_audit_s58.json'
    out_p.write_text(json.dumps(audit, indent=2))
    print(f'[SAVED] {out_p}', flush=True)
    print(
        f'  exo diff keys={len(diff_keys)} exo_only={all_exo_only} shared_init_diff={max_shared_init_diff:.1e} '
        f'batch_seed_match={audit["exo_single_factor_audit"]["same_batch_seed"]}',
        flush=True,
    )
    print(
        f'  graph_zeroed 18D max_diff={max_passive_diff_zeroed_18d:.2e} '
        f'(H1 PosEff {ev_normal["summary"]["H1"]["Passive_PosEff_R2"]*100:.1f}% -> {ev_zeroed["summary"]["H1"]["Passive_PosEff_R2"]*100:.2f}%, '
        f'H5 PosEff {ev_normal["summary"]["H5"]["Passive_PosEff_R2"]*100:.1f}% -> {ev_zeroed["summary"]["H5"]["Passive_PosEff_R2"]*100:.2f}%)',
        flush=True,
    )


def run_cem_eval_s58(model_kind, domains=None, n_eps=32, eval_blocks=10, batch_envs=8, shard_tag=None, device='cuda'):
    RES_S58.mkdir(parents=True, exist_ok=True)
    dom_list = list(OFFICIAL_DOMAINS_S54) if not domains else list(domains)
    dev = torch.device(device)
    goals_manifest = torch.load(DATA_S57 / 'eval_goals_s57.pt', map_location='cpu', weights_only=False)
    act_stats = torch.load(DATA_S57 / 'act_norm_stats_s57.pt', map_location='cpu', weights_only=False)

    model, readout, _ = load_model_s58(model_kind, dev, load_readout=False)
    assert readout is None, 'Readout head must NEVER be loaded during Fork-JEPA-aligned CEM!'
    adapter = Stage57GoalStateAdapter(
        model_kind=model_kind, model=model, device=dev,
        cf_jepa_prosp=(model_kind == 'cf_jepa_s57'),
    )

    out_per_dom = {}
    t0 = time.monotonic()
    for dom in dom_list:
        eps = goals_manifest[dom][:n_eps]
        res = evaluate_cem_goal_state_s57(
            domain=dom, adapter=adapter, goal_episodes=eps,
            act_mean=act_stats[dom]['mean'], act_std=act_stats[dom]['std'],
            eval_blocks=eval_blocks, horizon=5, num_samples=300, num_elites=30,
            num_iters=None, batch_envs=batch_envs, device=dev,
        )
        out_per_dom[dom] = res
        print(
            f'  [CEM {model_kind:24s}] {dom:16s}: goal_succ={res["final_success_rate"]*100:5.1f}% '
            f'(any={res["any_success_rate"]*100:5.1f}%) dist_red={res["mean_dist_reduction_pct"]:+6.1f}% '
            f'| blk_off_succ={res["official_env_any_success_rate"]*100:4.1f}% off_rew={res["official_env_reward_mean"]:+6.2f} '
            f'ms={res["plan_ms_per_block"]:.1f}',
            flush=True,
        )

    summary = dict(
        model=model_kind,
        protocol='25-step reachable goal-state CEM (custom goal-state tol + separately logged native env reward & block-endpoint env success; OGB has 3-block approach warmup before 25-step horizon)',
        official_env_success_granularity='block_endpoint (max over 10 executed 5-step block endpoints, not per-substep max)',
        n_domains=len(dom_list),
        n_episodes_per_domain=n_eps,
        eval_blocks=eval_blocks,
        mean_final_success_rate=float(np.mean([out_per_dom[d]['final_success_rate'] for d in dom_list])),
        mean_any_success_rate=float(np.mean([out_per_dom[d]['any_success_rate'] for d in dom_list])),
        mean_dist_reduction_pct=float(np.mean([out_per_dom[d]['mean_dist_reduction_pct'] for d in dom_list])),
        mean_best_dist_reduction_pct=float(np.mean([out_per_dom[d]['mean_best_dist_reduction_pct'] for d in dom_list])),
        mean_official_env_any_success_rate=float(np.mean([out_per_dom[d]['official_env_any_success_rate'] for d in dom_list])),
        mean_official_env_block_endpoint_any_success_rate=float(np.mean([out_per_dom[d]['official_env_any_success_rate'] for d in dom_list])),
        mean_plan_ms_per_block=float(np.mean([out_per_dom[d]['plan_ms_per_block'] for d in dom_list])),
        total_seconds=float(time.monotonic() - t0),
    )
    fname = f'cem_s58_{model_kind}_{shard_tag}.json' if shard_tag else f'cem_s58_{model_kind}.json'
    out_p = RES_S58 / fname
    out_p.write_text(json.dumps(dict(summary=summary, per_domain=out_per_dom), indent=2))
    print(f'[SAVED] {out_p} | {len(dom_list)}-dom mean: goal_succ={summary["mean_final_success_rate"]*100:.1f}% dist_red={summary["mean_dist_reduction_pct"]:+.1f}%', flush=True)


def merge_cem_shards_s58(model_kind, shard_tags):
    out_per_dom = {}
    tot_sec = 0.0
    for tag in shard_tags:
        p = RES_S58 / f'cem_s58_{model_kind}_{tag}.json'
        d = json.loads(p.read_text())
        out_per_dom.update(d['per_domain'])
        tot_sec += float(d['summary']['total_seconds'])
    assert set(out_per_dom.keys()) == set(OFFICIAL_DOMAINS_S54), f'Missing domains: {set(OFFICIAL_DOMAINS_S54) - set(out_per_dom.keys())}'
    ordered = {dom: out_per_dom[dom] for dom in OFFICIAL_DOMAINS_S54}
    summary = dict(
        model=model_kind,
        protocol='25-step reachable goal-state CEM (custom goal-state tol + separately logged native env reward & block-endpoint env success; OGB has 3-block approach warmup before 25-step horizon)',
        official_env_success_granularity='block_endpoint (max over 10 executed 5-step block endpoints, not per-substep max)',
        n_domains=len(OFFICIAL_DOMAINS_S54),
        n_episodes_per_domain=int(ordered[OFFICIAL_DOMAINS_S54[0]]['n_episodes']),
        eval_blocks=10,
        mean_final_success_rate=float(np.mean([ordered[d]['final_success_rate'] for d in OFFICIAL_DOMAINS_S54])),
        mean_any_success_rate=float(np.mean([ordered[d]['any_success_rate'] for d in OFFICIAL_DOMAINS_S54])),
        mean_dist_reduction_pct=float(np.mean([ordered[d]['mean_dist_reduction_pct'] for d in OFFICIAL_DOMAINS_S54])),
        mean_best_dist_reduction_pct=float(np.mean([ordered[d]['mean_best_dist_reduction_pct'] for d in OFFICIAL_DOMAINS_S54])),
        mean_official_env_any_success_rate=float(np.mean([ordered[d]['official_env_any_success_rate'] for d in OFFICIAL_DOMAINS_S54])),
        mean_official_env_block_endpoint_any_success_rate=float(np.mean([ordered[d]['official_env_any_success_rate'] for d in OFFICIAL_DOMAINS_S54])),
        mean_plan_ms_per_block=float(np.mean([ordered[d]['plan_ms_per_block'] for d in OFFICIAL_DOMAINS_S54])),
        total_seconds=float(tot_sec),
    )
    out_p = RES_S58 / f'cem_s58_{model_kind}.json'
    out_p.write_text(json.dumps(dict(summary=summary, per_domain=ordered), indent=2))
    print(
        f'[MERGED] {out_p} | 8-dom mean: goal_succ={summary["mean_final_success_rate"]*100:.1f}% '
        f'(any={summary["mean_any_success_rate"]*100:.1f}%) dist_red={summary["mean_dist_reduction_pct"]:+.1f}% '
        f'blk_off_succ={summary["mean_official_env_any_success_rate"]*100:.1f}%',
        flush=True,
    )
    # Remove temporary shard JSONs after clean merge
    for tag in shard_tags:
        p = RES_S58 / f'cem_s58_{model_kind}_{tag}.json'
        if p.exists():
            p.unlink()


@torch.no_grad()
def bench_latency_same_gpu_s58(models, device='cuda'):
    dev = torch.device(device)
    goals_manifest = torch.load(DATA_S57 / 'eval_goals_s57.pt', map_location='cpu', weights_only=False)
    act_stats = torch.load(DATA_S57 / 'act_norm_stats_s57.pt', map_location='cpu', weights_only=False)

    dom = 'ogbench_single'
    env = OfficialEnvS57(dom, frameskip=BLOCK_STEPS_S57)
    ep0 = goals_manifest[dom][0]
    obs0 = env.reset(seed=int(ep0['seed']))
    for wb in ep0.get('warmup_actions', []):
        obs0, _, _, _, _ = env.step(wb)
    env.close()

    res = {}
    for mk in models:
        m, _, ck = load_model_s58(mk, dev, load_readout=False)
        ad = Stage57GoalStateAdapter(mk, m, device=dev, cf_jepa_prosp=(mk == 'cf_jepa_s57'))
        ad.prepare_goals_batch(dom, [obs0], [ep0['o_goal']], [int(ep0['seed'])])
        pl = ForkJEPAAlignedCEMS57(
            dom, act_stats[dom]['mean'], act_stats[dom]['std'],
            horizon=5, num_samples=300, num_elites=30, num_iters=10, device=dev,
        )
        for wi in range(2):
            pl.reset(); ad.reset_memory(); ad.prepare_goals_batch(dom, [obs0], [ep0['o_goal']], [int(ep0['seed'])])
            _ = pl.plan_batch(ad, [obs0], [int(ep0['seed'])], rng_seed=wi)
        torch.cuda.synchronize(dev)
        ts = []
        for ri in range(6):
            pl.reset(); ad.reset_memory(); ad.prepare_goals_batch(dom, [obs0], [ep0['o_goal']], [int(ep0['seed'])])
            t0 = time.monotonic()
            _ = pl.plan_batch(ad, [obs0], [int(ep0['seed'])], rng_seed=100 + ri)
            torch.cuda.synchronize(dev)
            ts.append((time.monotonic() - t0) * 1000.0)
        res[mk] = dict(
            n_params=int(ck.get('n_params', 0)),
            cem_bs1_ms_mean=float(np.mean(ts)),
            cem_bs1_ms_std=float(np.std(ts)),
        )
        print(f'  [LATENCY bs=1 {dom}] {mk:26s}: {res[mk]["cem_bs1_ms_mean"]:6.1f} +/- {res[mk]["cem_bs1_ms_std"]:4.1f} ms', flush=True)

    out_p = RES_S58 / 'latency_bs1_same_gpu_s58.json'
    out_p.write_text(json.dumps(dict(domain=dom, budget='P=300,H=5,I=10,bs=1', models=res), indent=2))
    print(f'[SAVED] {out_p}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=[
        'train_whatif', 'eval_r2', 'audit_weights', 'eval_cem', 'merge_cem', 'bench_latency'
    ])
    ap.add_argument('--variant', type=str, default='whatif_v82_full')
    ap.add_argument('--models', nargs='+', default=[
        'whatif_v82_full', 'whatif_v82_no_exo', 'whatif_v82_no_graph', 'ab_v82_no_delta', 'ab_v82_no_switch',
        'whatif_v8_full', 'lewm_s57', 'fork_jepa_s57_forks_only', 'fork_jepa_s57', 'cf_jepa_s57',
    ])
    ap.add_argument('--domains', nargs='+', default=None)
    ap.add_argument('--shard_tag', type=str, default=None)
    ap.add_argument('--shard_tags', nargs='+', default=None)
    ap.add_argument('--steps', type=int, default=5000)
    ap.add_argument('--bs_per_dom', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1.8e-3)
    ap.add_argument('--seed', type=int, default=5801)
    ap.add_argument('--tf_k', type=int, default=2)
    ap.add_argument('--n_eps', type=int, default=32)
    ap.add_argument('--eval_blocks', type=int, default=10)
    ap.add_argument('--batch_envs', type=int, default=8)
    ap.add_argument('--device', type=str, default='cuda')
    args = ap.parse_args()

    if args.mode == 'train_whatif':
        train_whatif_s58(args.variant, steps=args.steps, bs_per_dom=args.bs_per_dom, lr=args.lr, seed=args.seed, tf_k=args.tf_k, device=args.device)
    elif args.mode == 'eval_r2':
        RES_S58.mkdir(parents=True, exist_ok=True)
        dev = torch.device(args.device)
        out = {}
        for split in ('val', 'test'):
            sd = load_split_all8_s57(split)
            out[split] = evaluate_analytical_baselines_s57(sd)
            for mk in args.models:
                m, ro, _ = load_model_s58(mk, dev, load_readout=(mk in JEPA_CONFIGS_S57 or mk == 'cf_jepa_s57'))
                ev = evaluate_model_decomposed_s57(mk, m, sd, dev, readout_head=ro, cf_jepa_prosp=(mk == 'cf_jepa_s57'))
                out[split][mk] = ev
                s1, s5 = ev['summary']['H1'], ev['summary']['H5']
                m1, m5 = ev['summary_mujoco_pusht5']['H1'], ev['summary_mujoco_pusht5']['H5']
                print(
                    f'  [{split.upper():4s}] {mk:26s} | H1 8D PosEff={s1["Passive_PosEff_R2"]*100:5.1f}% (RMSE={s1["Passive_PosEff_RMSE"]:.3f}) '
                    f'PosDisp={s1["Passive_PosDisp_R2"]*100:5.1f}% (RMSE={s1["Passive_PosDisp_RMSE"]:.3f}) AllEff={s1["All_PosEff_R2"]*100:5.1f}% '
                    f'| H5 PosEff={s5["Passive_PosEff_R2"]*100:5.1f}% PosDisp={s5["Passive_PosDisp_R2"]*100:5.1f}% '
                    f'| 5D H1/H5={m1["Passive_PosEff_R2"]*100:4.1f}%/{m5["Passive_PosEff_R2"]*100:4.1f}%',
                    flush=True,
                )
        out_p = RES_S58 / 'decomposed_r2_s58.json'
        out_p.write_text(json.dumps(out, indent=2))
        print(f'[SAVED] {out_p}', flush=True)
    elif args.mode == 'audit_weights':
        run_causal_and_weight_audits_s58(device=args.device)
    elif args.mode == 'eval_cem':
        run_cem_eval_s58(
            args.variant, domains=args.domains, n_eps=args.n_eps,
            eval_blocks=args.eval_blocks, batch_envs=args.batch_envs,
            shard_tag=args.shard_tag, device=args.device,
        )
    elif args.mode == 'merge_cem':
        merge_cem_shards_s58(args.variant, args.shard_tags)
    elif args.mode == 'bench_latency':
        bench_latency_same_gpu_s58([m for m in args.models if m != 'random_ref'], device=args.device)


if __name__ == '__main__':
    main()
