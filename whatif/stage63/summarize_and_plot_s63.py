"""Stage 63 Phase 1 Summary Aggregator & Publication-Grade 4-Panel Figure Generator.

Reads:
  - `results/stage63/dataset_audit_s63.json`
  - `results/stage63/verification_stage63.json`
  - `results/stage63/eval_all_s63.json`
  - `results/stage63/trained_weight_audit_s63.json`

Produces:
  - `results/stage63/summary_stage63.json` (100% strict RFC-8259 JSON, zero NaN/Infinity!)
  - `reports/stages/assets/63-whatif-v9-official-4way.png` (4-panel publication-grade comparison figure)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import OFFICIAL_DOMAINS_S54
from whatif.stage62.official_rewards_s62 import dump_strict_json

RES_S63 = ROOT / 'results/stage63'
FIG_PATH = ROOT / 'reports/stages/assets/63-whatif-v9-official-4way.png'

DOM_SHORT = {
    'fetch_push': 'FetchPush',
    'fetch_slide': 'FetchSlide',
    'ogbench_single': 'OGB-Single',
    'ogbench_double': 'OGB-Double',
    'pusht': 'PushT',
    'cw_pushing': 'CW-Push',
    'cw_picking': 'CW-Pick',
    'cw_stacking2': 'CW-Stack2',
}

MODEL_LABELS = {
    'whatif_v9_main': 'WhatIf-v9 (3-Pillar Main)',
    'ab_v9_no_switch': 'Ab: No-SwitchMsg',
    'ab_v9_no_graph': 'Ab: No-Graph (0-Shortcut)',
    'fork_jepa_s63': 'Fork-JEPA (Alg. S2)',
    'lewm_s63': 'LeWM (le-wm@8edfeb33)',
    'cf_jepa_s63_prospective': 'CF-JEPA (Prospective)',
    'cf_jepa_s63_eq6_hindsight': 'CF-JEPA (Eq.6 Hindsight*)',
}

MODEL_COLORS = {
    'whatif_v9_main': '#1b6ca8',
    'ab_v9_no_switch': '#4a9fd8',
    'ab_v9_no_graph': '#8d99ae',
    'fork_jepa_s63': '#e07a5f',
    'lewm_s63': '#f2cc8f',
    'cf_jepa_s63_prospective': '#81b29a',
    'cf_jepa_s63_eq6_hindsight': '#3d8b6b',
}


def _load(p: Path):
    return json.loads(p.read_text(encoding='utf-8'))


def build_summary_and_plot_s63():
    ds_audit = _load(RES_S63 / 'dataset_audit_s63.json')
    ver = _load(RES_S63 / 'verification_stage63.json')
    ev = _load(RES_S63 / 'eval_all_s63.json')
    aud = _load(RES_S63 / 'trained_weight_audit_s63.json')

    test_ev = ev['test']
    probes = ev['mid_probes_test']
    meta = ev['meta']

    model_order = [
        m for m in (
            'whatif_v9_main', 'ab_v9_no_switch', 'ab_v9_no_graph',
            'fork_jepa_s63', 'lewm_s63', 'cf_jepa_s63_prospective', 'cf_jepa_s63_eq6_hindsight',
        )
        if m in test_ev
    ]

    # Compact headline table for machine-verifiable report cross-checking
    table_8d = {}
    for mk in model_order:
        h1 = test_ev[mk]['summary']['H1']
        h5 = test_ev[mk]['summary']['H5']
        mp5_h1 = test_ev[mk]['summary_mujoco_pusht5']['H1']
        cw3_h1 = test_ev[mk]['summary_cw3']['H1']
        ph1 = probes[mk]['summary']['H1']
        ph5 = probes[mk]['summary']['H5']
        table_8d[mk] = dict(
            n_params=int(meta[mk]['n_params']),
            best_step=int(meta[mk]['best_step']),
            H1_Passive_PosEff_R2=float(h1['Passive_PosEff_R2']),
            H1_Passive_PosDisp_R2=float(h1['Passive_PosDisp_R2']),
            H1_All_PosEff_R2=float(h1['All_PosEff_R2']),
            H1_All_PosDisp_R2=float(h1['All_PosDisp_R2']),
            H1_Robot_PosEff_R2=float(h1['Robot_PosEff_R2']),
            H1_Passive_PosCT_RMSE=float(h1['Passive_PosCT_RMSE']),
            H5_Passive_PosEff_R2=float(h5['Passive_PosEff_R2']),
            H5_Passive_PosDisp_R2=float(h5['Passive_PosDisp_R2']),
            H5_All_PosEff_R2=float(h5['All_PosEff_R2']),
            H5_All_PosDisp_R2=float(h5['All_PosDisp_R2']),
            H1_MP5_Passive_PosEff_R2=float(mp5_h1['Passive_PosEff_R2']),
            H1_CW3_Passive_PosEff_R2=float(cw3_h1['Passive_PosEff_R2']),
            H1_M_ID_FullObs_R2=float(ph1['M_ID_FullObs_R2']),
            H1_M_ID_PassivePos3_R2=float(ph1['M_ID_PassivePos3_R2']),
            H1_M_ID_DELTA_FullObs_R2=float(ph1['M_ID_DELTA_FullObs_R2']),
            H1_M_ID_DELTA_PassivePos3_R2=float(ph1['M_ID_DELTA_PassivePos3_R2']),
            H5_M_ID_FullObs_R2=float(ph5['M_ID_FullObs_R2']),
            H5_M_ID_PassivePos3_R2=float(ph5['M_ID_PassivePos3_R2']),
            H5_M_ID_DELTA_FullObs_R2=float(ph5['M_ID_DELTA_FullObs_R2']),
            H5_M_ID_DELTA_PassivePos3_R2=float(ph5['M_ID_DELTA_PassivePos3_R2']),
        )

    # Best baseline comparisons (prospective 4-way fair set + hindsight reference)
    prosp_bases = [b for b in ('fork_jepa_s63', 'lewm_s63', 'cf_jepa_s63_prospective') if b in table_8d]
    main_row = table_8d['whatif_v9_main']
    margins = {}
    for metric in (
        'H1_Passive_PosEff_R2', 'H1_Passive_PosDisp_R2',
        'H5_Passive_PosEff_R2', 'H5_Passive_PosDisp_R2',
        'H1_M_ID_DELTA_PassivePos3_R2', 'H5_M_ID_DELTA_PassivePos3_R2',
    ):
        best_b = max(prosp_bases, key=lambda b: table_8d[b][metric])
        margins[metric] = dict(
            whatif_v9_main=main_row[metric],
            best_prospective_baseline=best_b,
            best_prospective_val=table_8d[best_b][metric],
            abs_gain_pp=(main_row[metric] - table_8d[best_b][metric]) * 100.0,
        )

    summary = dict(
        stage=63,
        phase='Phase 1: Clean 3-Pillar WhatIf-v9 World Model + Official 8192/256 4-Way Benchmark + CUDA Graph',
        dataset_all_invariants_pass=bool(ds_audit['all_invariants_pass']),
        verification_all7_pass=all(v['status'] == 'PASS' for v in ver.values()),
        cudagraph_training=ver['gate6_cudagraph_training_parity_and_speedup'],
        cudagraph_inference=ver['gate7_cudagraph_inference_parity_and_speedup'],
        headline_8d_test=table_8d,
        margins_vs_best_prospective_baseline=margins,
        directed_causal_audit=aud['directed_causal_zeroing_hook'],
        undirected_contact_proxy_H1=aud['undirected_contact_proxy_summary']['H1'],
        undirected_contact_proxy_H5=aud['undirected_contact_proxy_summary']['H5'],
        trained_se2_diagnostic=dict(
            max_obj_pos_err_all8=aud['trained_se2_contact_diagnostic']['max_obj_pos_err_all8'],
            max_obj_rot6_err_all8=aud['trained_se2_contact_diagnostic']['max_obj_rot6_err_all8'],
            max_e_prob_err_all8=aud['trained_se2_contact_diagnostic']['max_e_prob_err_all8'],
        ),
        mainline_parity_audit=aud['mainline_parity_audit'],
    )
    dump_strict_json(RES_S63 / 'summary_stage63.json', summary)
    print(f'[SUMMARY-S63] Saved strict JSON -> {RES_S63 / "summary_stage63.json"}', flush=True)

    # ── Publication-Grade 4-Panel Figure ────────────────────────────────────────────────────────
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        'font.size': 9.5,
        'axes.titlesize': 11,
        'axes.titleweight': 'bold',
        'axes.spines.top': False,
        'axes.spines.right': False,
    })
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2), dpi=200)
    fig.suptitle(
        'Stage 63 Phase 1: Clean 3-Pillar WhatIf-v9 vs Paper-Aligned Fork-JEPA / LeWM / CF-JEPA\n'
        '(8 Official Benchmarks, 8,192 Train / 256 Test Roots/Domain, K=3 Block-1 Fork + Shared Continuation)',
        fontsize=12.5, fontweight='bold', y=0.985,
    )

    # Panel A: 8-Domain Mean Physical Passive-Object R² (H1 & H5, PosEff & PosDisp)
    ax = axes[0, 0]
    plot_models_4way = [
        m for m in ('whatif_v9_main', 'ab_v9_no_switch', 'fork_jepa_s63', 'lewm_s63', 'cf_jepa_s63_prospective', 'cf_jepa_s63_eq6_hindsight')
        if m in table_8d
    ]
    metric_keys = [
        ('H1_Passive_PosEff_R2', 'H1 PosEff'),
        ('H1_Passive_PosDisp_R2', 'H1 PosDisp'),
        ('H5_Passive_PosEff_R2', 'H5 PosEff'),
        ('H5_Passive_PosDisp_R2', 'H5 PosDisp'),
    ]
    x = np.arange(len(metric_keys))
    w = 0.82 / max(1, len(plot_models_4way))
    for i, mk in enumerate(plot_models_4way):
        vals = [max(-50.0, table_8d[mk][k] * 100.0) for k, _ in metric_keys]
        raw_vals = [table_8d[mk][k] * 100.0 for k, _ in metric_keys]
        offs = x + (i - (len(plot_models_4way) - 1) / 2.0) * w
        bars = ax.bar(offs, vals, width=w * 0.92, label=MODEL_LABELS[mk], color=MODEL_COLORS[mk], edgecolor='#222', linewidth=0.4)
        for b_rect, rv in zip(bars, raw_vals):
            if rv >= 0:
                ax.text(b_rect.get_x() + b_rect.get_width() / 2.0, b_rect.get_height() + 1.5, f'{rv:.1f}', ha='center', va='bottom', fontsize=6.5, rotation=90)
            else:
                ax.text(b_rect.get_x() + b_rect.get_width() / 2.0, max(b_rect.get_height(), -50.0) - 1.5, f'{rv:.1f}', ha='center', va='top', fontsize=6.2, rotation=90, color='#333')
    ax.axhline(0.0, color='#333', linewidth=0.8)
    ax.axhline(50.0, color='#1b6ca8', linestyle='--', linewidth=0.9, alpha=0.65, label='50% Target Ref')
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in metric_keys])
    ax.set_ylabel('Passive-Object 3D Pos R² (%) [clipped at -50]')
    ax.set_ylim(-64, 110)
    ax.set_title('A. 8-Domain Passive-Object Counterfactual Effect & Displacement R²')
    ax.legend(fontsize=7.0, loc='upper right', ncol=2, frameon=True)
    ax.grid(axis='y', alpha=0.25)

    # Panel B: Fork-JEPA App. C.1 M-ID & M-ID-DELTA Probes (H1 & H5, PassivePos3 & FullObs)
    ax = axes[0, 1]
    probe_keys = [
        ('H1_M_ID_DELTA_PassivePos3_R2', 'H1 M-ID-Δ\n(Passive)'),
        ('H5_M_ID_DELTA_PassivePos3_R2', 'H5 M-ID-Δ\n(Passive)'),
        ('H1_M_ID_DELTA_FullObs_R2', 'H1 M-ID-Δ\n(FullObs)'),
        ('H1_M_ID_PassivePos3_R2', 'H1 M-ID\n(Passive)'),
    ]
    x2 = np.arange(len(probe_keys))
    for i, mk in enumerate(plot_models_4way):
        vals = [max(-50.0, table_8d[mk][k] * 100.0) for k, _ in probe_keys]
        raw_vals = [table_8d[mk][k] * 100.0 for k, _ in probe_keys]
        offs = x2 + (i - (len(plot_models_4way) - 1) / 2.0) * w
        bars = ax.bar(offs, vals, width=w * 0.92, label=MODEL_LABELS[mk], color=MODEL_COLORS[mk], edgecolor='#222', linewidth=0.4)
        for b_rect, rv in zip(bars, raw_vals):
            if rv >= 0:
                ax.text(b_rect.get_x() + b_rect.get_width() / 2.0, b_rect.get_height() + 1.5, f'{rv:.1f}', ha='center', va='bottom', fontsize=6.5, rotation=90)
            else:
                ax.text(b_rect.get_x() + b_rect.get_width() / 2.0, max(b_rect.get_height(), -50.0) - 1.5, f'{rv:.1f}', ha='center', va='top', fontsize=6.2, rotation=90, color='#333')
    ax.axhline(0.0, color='#333', linewidth=0.8)
    ax.set_xticks(x2)
    ax.set_xticklabels([lbl for _, lbl in probe_keys])
    ax.set_ylabel('RidgeCV Probe R² (%) [App. C.1 Per-Dim, clipped at -50]')
    ax.set_ylim(-60, 114)
    ax.set_title('B. Fork-JEPA App. C.1 Probes: M-ID & M-ID-DELTA (4-Way Same Protocol)')
    ax.grid(axis='y', alpha=0.25)

    # Panel C: Per-Domain H1 Passive PosEff R² Breakdown Across All 8 Official Benchmarks
    ax = axes[1, 0]
    dom_models = [m for m in ('whatif_v9_main', 'fork_jepa_s63', 'lewm_s63', 'cf_jepa_s63_prospective') if m in test_ev]
    xd = np.arange(len(OFFICIAL_DOMAINS_S54))
    wd = 0.80 / max(1, len(dom_models))
    for i, mk in enumerate(dom_models):
        vals = [max(-35.0, test_ev[mk]['per_domain'][d]['H1']['Passive_PosEff_R2'] * 100.0) for d in OFFICIAL_DOMAINS_S54]
        raw_vals = [test_ev[mk]['per_domain'][d]['H1']['Passive_PosEff_R2'] * 100.0 for d in OFFICIAL_DOMAINS_S54]
        offs = xd + (i - (len(dom_models) - 1) / 2.0) * wd
        bars = ax.bar(offs, vals, width=wd * 0.92, label=MODEL_LABELS[mk], color=MODEL_COLORS[mk], edgecolor='#222', linewidth=0.4)
        if mk == 'whatif_v9_main':
            for b_rect, rv in zip(bars, raw_vals):
                ax.text(b_rect.get_x() + b_rect.get_width() / 2.0, max(b_rect.get_height(), 0.0) + 1.2, f'{rv:.1f}', ha='center', va='bottom', fontsize=7.0, fontweight='bold', color='#10456c')
    ax.axhline(0.0, color='#333', linewidth=0.8)
    ax.set_xticks(xd)
    ax.set_xticklabels([DOM_SHORT[d] for d in OFFICIAL_DOMAINS_S54], rotation=20, ha='right')
    ax.set_ylabel('H1 Passive PosEff R² (%) [clipped at -35]')
    ax.set_ylim(-38, 104)
    ax.set_title('C. Per-Domain H1 Passive Counterfactual Effect R² (Prospective 4-Way)')
    ax.legend(fontsize=7.6, loc='upper right', frameon=True)
    ax.grid(axis='y', alpha=0.25)

    # Panel D: CUDA Graph Training & Inference Speedup + Causal Contact Gate Audit
    ax = axes[1, 1]
    cg_tr = ver['gate6_cudagraph_training_parity_and_speedup']
    cg_in = ver['gate7_cudagraph_inference_parity_and_speedup']['rollout_10x300_ogbench_single_bf16_ms']
    cats = ['Train Micro-Step\n(B=64xK3xH5+2TF)', 'Infer Planning\n(10x300xH5 BF16)']
    eager_ms = [cg_tr['bf16_eager_microstep_ms'], cg_in['dense_mean']]
    cg_ms = [cg_tr['bf16_cudagraph_microstep_ms'], cg_in['sparse_cudagraph_mean']]
    xc = np.arange(len(cats))
    b1 = ax.bar(xc - 0.18, eager_ms, width=0.34, label='Eager / Dense Baseline', color='#adb5bd', edgecolor='#222', linewidth=0.5)
    b2 = ax.bar(xc + 0.18, cg_ms, width=0.34, label='Explicit CUDA Graph (WhatIf-v9)', color='#1b6ca8', edgecolor='#222', linewidth=0.5)
    for rect, ms in zip(b1, eager_ms):
        ax.text(rect.get_x() + rect.get_width() / 2.0, ms + 180, f'{ms:.0f} ms', ha='center', va='bottom', fontsize=8.0)
    for rect, ms, ems in zip(b2, cg_ms, eager_ms):
        ax.text(rect.get_x() + rect.get_width() / 2.0, ms + 180, f'{ms:.0f} ms\n({ems/ms:.2f}x)', ha='center', va='bottom', fontsize=8.0, fontweight='bold', color='#10456c')

    # Annotate causal verification box
    zh = aud['directed_causal_zeroing_hook']
    gp1 = aud['undirected_contact_proxy_summary']['H1']
    box_txt = (
        f"Causal Graph Audit (2048/2048):\n"
        f"• Gate Zeroing: {zh['normal_H1_Passive_PosEff_R2']*100:+.1f}% → {zh['zeroed_H1_Passive_PosEff_R2']*100:+.1f}%\n"
        f"• Max 18D Shortcut: {zh['max_passive_cf_diff_18d_when_graph_zeroed']:.1e}\n"
        f"• Sim Contact AUROC/AP (H1): {gp1.get('gt_sim_edge_auroc', 0.0):.3f} / {gp1.get('gt_sim_edge_ap', 0.0):.3f}\n"
        f"• Train CG FP32 Parity: {cg_tr['fp32_grad_max_diff']:.1e} | Infer: {ver['gate7_cudagraph_inference_parity_and_speedup']['fp32_pose_max_diff_cudagraph']:.1e}"
    )
    ax.text(
        0.03, 0.95, box_txt, transform=ax.transAxes, va='top', ha='left', fontsize=7.6,
        bbox=dict(boxstyle='round,pad=0.45', facecolor='#f8f9fa', edgecolor='#1b6ca8', linewidth=0.9),
    )
    ax.set_xticks(xc)
    ax.set_xticklabels(cats)
    ax.set_ylabel('Latency (ms, lower is better)')
    ax.set_ylim(0, max(eager_ms) * 1.28)
    ax.set_title('D. CUDA Graph Speedup (Train & Infer) & Directed Causal Verification')
    ax.legend(fontsize=7.8, loc='upper right', frameon=True)
    ax.grid(axis='y', alpha=0.25)

    plt.tight_layout(rect=[0, 0.01, 1, 0.94])
    fig.savefig(FIG_PATH, dpi=200)
    plt.close(fig)
    print(f'[PLOT-S63] Saved 4-panel figure -> {FIG_PATH}', flush=True)
    return summary


if __name__ == '__main__':
    build_summary_and_plot_s63()
