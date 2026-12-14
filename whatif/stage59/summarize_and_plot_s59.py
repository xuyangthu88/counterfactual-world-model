"""Stage 59 Summary Aggregator & 4-Panel Publication-Quality Visualization (`WhatIf-v8.3` vs `v8.1` Ref & JEPA)."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import OFFICIAL_DOMAINS_S54

RES_S59 = ROOT / 'results/stage59'
ASSET_PNG = ROOT / 'reports/stages/assets/59-bugfixed-pure-graph-v83-and-cem.png'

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

MODEL_LABEL = {
    'whatif_v83_full': 'WhatIf-v8.3 Full (Stage 59)',
    'whatif_v83_no_exo': 'WhatIf-v8.3 No-Exo',
    'ab_v83_no_delta': 'v8.3 Ab: No-DeltaMsg',
    'ab_v83_no_switch': 'v8.3 Ab: No-SwitchMsg',
    'whatif_v81_s59ref': 'WhatIf-v8.1 Arch (S59 Data)',
    'whatif_v83_no_graph': 'WhatIf-v8.3 No-Graph (Ctrl)',
    'fork_jepa_s59': 'Fork-JEPA (Alg.S2, ActStd)',
    'fork_jepa_s59_forks_only': 'Fork-JEPA (ForksOnly, ActStd)',
    'lewm_s59': 'LeWM (ActStd)',
    'cf_jepa_s59': 'CF-JEPA (ActStd)',
    'random_ref': 'Random Ref',
}

MODEL_COLOR = {
    'whatif_v83_full': '#0d47a1',
    'whatif_v83_no_exo': '#00acc1',
    'ab_v83_no_delta': '#7b1fa2',
    'ab_v83_no_switch': '#6d4c41',
    'whatif_v81_s59ref': '#64b5f6',
    'whatif_v83_no_graph': '#757575',
    'fork_jepa_s59': '#d62728',
    'fork_jepa_s59_forks_only': '#ff7f0e',
    'lewm_s59': '#2ca02c',
    'cf_jepa_s59': '#e377c2',
    'random_ref': '#bcbd22',
}


def main():
    r2 = json.loads((RES_S59 / 'decomposed_r2_s59.json').read_text())
    aud = json.loads((RES_S59 / 'trained_weight_audit_s59.json').read_text()) if (RES_S59 / 'trained_weight_audit_s59.json').exists() else {}
    lat = json.loads((RES_S59 / 'latency_bs1_same_gpu_s59.json').read_text()) if (RES_S59 / 'latency_bs1_same_gpu_s59.json').exists() else {}
    ver = json.loads((RES_S59 / 'verification_stage59.json').read_text()) if (RES_S59 / 'verification_stage59.json').exists() else {}
    retro = json.loads((RES_S59 / 'retroactive_s57_s58_corrections.json').read_text()) if (RES_S59 / 'retroactive_s57_s58_corrections.json').exists() else {}

    cem_models = [
        'whatif_v83_full', 'whatif_v83_no_exo', 'ab_v83_no_delta', 'ab_v83_no_switch',
        'whatif_v81_s59ref', 'whatif_v83_no_graph',
        'fork_jepa_s59', 'fork_jepa_s59_forks_only', 'lewm_s59', 'cf_jepa_s59', 'random_ref',
    ]
    cem = {}
    for mk in cem_models:
        p = RES_S59 / f'cem_s59_{mk}.json'
        if p.exists():
            cem[mk] = json.loads(p.read_text())

    summary = dict(
        verification=ver,
        retroactive_s57_s58_corrections=retro,
        r2_test_summary={m: r2['test'][m]['summary'] for m in r2['test']},
        r2_test_mujoco_pusht5={m: r2['test'][m]['summary_mujoco_pusht5'] for m in r2['test']},
        r2_val_summary={m: r2['val'][m]['summary'] for m in r2['val']},
        cem_summary={m: cem[m]['summary'] for m in cem},
        audit=aud,
        latency=lat,
    )
    (RES_S59 / 'summary_stage59.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f'[SAVED] {RES_S59 / "summary_stage59.json"}', flush=True)

    plt.rcParams.update({'font.size': 9.6, 'axes.titlesize': 10.8, 'axes.labelsize': 9.6})
    fig, axes = plt.subplots(2, 2, figsize=(16.8, 11.8), dpi=160)
    fig.suptitle(
        'Stage 59: Bug-Fixed Unified 8-Domain Pure-Graph WhatIf-v8.3 vs WhatIf-v8.1 Ref & Paper-Aligned JEPA',
        fontsize=12.8, fontweight='bold', y=0.985,
    )

    # Panel A: Per-Domain H1 Passive-Object 3D PosEff R² (Test, valid_step-masked)
    ax = axes[0, 0]
    cmp_r2 = [m for m in ['whatif_v83_full', 'whatif_v83_no_exo', 'whatif_v81_s59ref', 'fork_jepa_s59', 'lewm_s59'] if m in r2['test']]
    x = np.arange(len(OFFICIAL_DOMAINS_S54))
    w = 0.16
    for idx, mk in enumerate(cmp_r2):
        vals = [max(-50.0, r2['test'][mk]['per_domain'][d]['H1']['Passive_PosEff_R2'] * 100.0) for d in OFFICIAL_DOMAINS_S54]
        ax.bar(x + (idx - (len(cmp_r2) - 1) / 2.0) * w, vals, width=w, label=MODEL_LABEL[mk], color=MODEL_COLOR[mk], alpha=0.93)
    ax.axhline(50.0, color='#333333', linestyle='--', linewidth=1.1, label='50% Target')
    ax.axhline(0.0, color='#888888', linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([DOM_SHORT[d] for d in OFFICIAL_DOMAINS_S54], rotation=24, ha='right')
    ax.set_ylim(-54, 92)
    ax.set_ylabel('H1 Passive 3D PosEff R² (%, clipped >= -50%)')
    ax.set_title('(A) Per-Domain H1 Passive-Object 3D Action-Effect R² (Test, All-Bug-Fixed Data)')
    ax.grid(axis='y', alpha=0.25)
    ax.legend(fontsize=7.6, loc='upper right', ncol=2, framealpha=0.92)

    # Panel B: 8-Domain Mean Passive 3D PosEff & PosDisp R² (Test)
    ax = axes[0, 1]
    all_r2_m = [m for m in [
        'whatif_v83_full', 'whatif_v83_no_exo', 'ab_v83_no_delta', 'ab_v83_no_switch',
        'whatif_v81_s59ref', 'whatif_v83_no_graph',
        'fork_jepa_s59', 'fork_jepa_s59_forks_only', 'lewm_s59', 'cf_jepa_s59',
    ] if m in r2['test']]
    y_pos = np.arange(len(all_r2_m))
    h1_eff = [max(-60.0, r2['test'][m]['summary']['H1']['Passive_PosEff_R2'] * 100.0) for m in all_r2_m]
    h5_eff = [max(-60.0, r2['test'][m]['summary']['H5']['Passive_PosEff_R2'] * 100.0) for m in all_r2_m]
    h1_disp = [max(-60.0, r2['test'][m]['summary']['H1']['Passive_PosDisp_R2'] * 100.0) for m in all_r2_m]
    ax.barh(y_pos - 0.24, h1_eff, height=0.23, color='#0d47a1', alpha=0.92, label='H1 Passive 3D PosEff R²')
    ax.barh(y_pos + 0.00, h5_eff, height=0.23, color='#ff7f0e', alpha=0.90, label='H5 Passive 3D PosEff R²')
    ax.barh(y_pos + 0.24, h1_disp, height=0.23, color='#2ca02c', alpha=0.84, label='H1 Passive 3D PosDisp R²')
    if 'baseline_oracle_no_act' in r2['test']:
        noa_h1 = r2['test']['baseline_oracle_no_act']['summary']['H1']['Passive_PosDisp_R2'] * 100.0
        ax.axvline(noa_h1, color='#2ca02c', linestyle=':', linewidth=1.3, label=f'Fixed Oracle-NoAct b1-3 ({noa_h1:.1f}%)')
    ax.axvline(50.0, color='#333333', linestyle='--', linewidth=1.0)
    ax.axvline(0.0, color='#888888', linewidth=0.8)
    for i, m in enumerate(all_r2_m):
        v1 = r2['test'][m]['summary']['H1']['Passive_PosEff_R2'] * 100.0
        v5 = r2['test'][m]['summary']['H5']['Passive_PosEff_R2'] * 100.0
        vd = r2['test'][m]['summary']['H1']['Passive_PosDisp_R2'] * 100.0
        ax.text(max(h1_eff[i], 0) + 1.0, i - 0.24, f'{v1:+.1f}%', va='center', fontsize=7.3)
        ax.text(max(h5_eff[i], 0) + 1.0, i + 0.00, f'{v5:+.1f}%', va='center', fontsize=7.3)
        ax.text(max(h1_disp[i], 0) + 1.0, i + 0.24, f'{vd:+.1f}%', va='center', fontsize=7.3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([MODEL_LABEL[m] for m in all_r2_m], fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlim(-65, 108)
    ax.set_xlabel('8-Domain Mean Passive-Object 3D R² (%, bars clipped >= -60%)')
    ax.set_title('(B) 8-Domain Mean Passive 3D Action-Effect & Direct Displacement R² (Test)')
    ax.grid(axis='x', alpha=0.25)
    ax.legend(fontsize=7.4, loc='lower right', framealpha=0.92)

    # Panel C: Final-Weight Causal Edge Activity vs TRUE Simulator Contact & Motion Proxy AUROC
    ax = axes[1, 0]
    gp_dom = r2['test']['whatif_v83_full']['per_domain']
    c_vals = [gp_dom[d]['H1']['graph_proxy']['ep_ee_to_obj_contact_gt_sim'] for d in OFFICIAL_DOMAINS_S54]
    nc_vals = [gp_dom[d]['H1']['graph_proxy']['ep_ee_to_obj_noncontact_gt_sim'] for d in OFFICIAL_DOMAINS_S54]
    pe_vals = [gp_dom[d]['H1']['graph_proxy']['ep_pro_to_ee'] for d in OFFICIAL_DOMAINS_S54]
    po_vals = [gp_dom[d]['H1']['graph_proxy']['ep_pro_to_obj'] for d in OFFICIAL_DOMAINS_S54]
    gt_aucs = [gp_dom[d]['H1']['graph_proxy']['gt_sim_obj_auroc'] for d in OFFICIAL_DOMAINS_S54]
    mot_aucs = [gp_dom[d]['H1']['graph_proxy']['motion_proxy_auroc'] for d in OFFICIAL_DOMAINS_S54]
    w2 = 0.20
    ax.bar(x - 1.5 * w2, c_vals, width=w2, color='#d62728', label='EE->OBJ (True Sim Contact)')
    ax.bar(x - 0.5 * w2, nc_vals, width=w2, color='#ff9896', label='EE->OBJ (No Sim Contact)')
    ax.bar(x + 0.5 * w2, pe_vals, width=w2, color='#2ca02c', label='PROPRIO->EE')
    ax.bar(x + 1.5 * w2, po_vals, width=w2, color='#000000', label='PROPRIO->OBJ (Masked=0.0)')
    ymax_c = max(max(c_vals), max(pe_vals), 0.12)
    for i, (ga, ma) in enumerate(zip(gt_aucs, mot_aucs)):
        lbl = f'GT {ga:.2f}\nM {ma:.2f}' if not np.isnan(ga) else f'M {ma:.2f}'
        ax.text(i, max(c_vals[i], pe_vals[i]) + ymax_c * 0.02, lbl, ha='center', va='bottom', fontsize=6.9, color='#222222')
    ax.set_ylim(0.0, ymax_c * 1.28)
    ax.set_xticks(x)
    ax.set_xticklabels([DOM_SHORT[d] for d in OFFICIAL_DOMAINS_S54], rotation=24, ha='right')
    ax.set_ylabel('Mean Learned Edge-Gate Activity e_prob')
    ax.set_title('(C) WhatIf-v8.3 Final-Weight Edge Activity vs Ground-Truth Sim Contact AUROC (PROPRIO->OBJ=0)')
    ax.grid(axis='y', alpha=0.25)
    ax.legend(fontsize=7.6, loc='upper right', framealpha=0.92)

    # Panel D: Disjoint 256-Episode 25-Step Goal-State CEM (`21446f1e`-Aligned)
    ax = axes[1, 1]
    cem_plot = [m for m in [
        'whatif_v83_full', 'whatif_v83_no_exo', 'ab_v83_no_delta', 'ab_v83_no_switch',
        'whatif_v81_s59ref', 'fork_jepa_s59', 'fork_jepa_s59_forks_only', 'lewm_s59',
        'cf_jepa_s59', 'whatif_v83_no_graph', 'random_ref',
    ] if m in cem]
    if cem_plot:
        yc = np.arange(len(cem_plot))
        fs = [cem[m]['summary']['mean_final_success_rate'] * 100.0 for m in cem_plot]
        bs_ = [cem[m]['summary']['mean_block_any_success_rate'] * 100.0 for m in cem_plot]
        dr = [cem[m]['summary']['mean_dist_reduction_pct'] for m in cem_plot]
        ax.barh(yc - 0.20, fs, height=0.35, color='#0d47a1', alpha=0.92, label='Final Goal-State Success (%)')
        ax.barh(yc + 0.20, dr, height=0.35, color='#2ca02c', alpha=0.85, label='Obj Dist Reduction (%)')
        ax.axvline(0.0, color='#888888', linewidth=0.8)
        for i, (v1, v2, vb) in enumerate(zip(fs, dr, bs_)):
            ax.text(max(v1, 0) + 1.0, i - 0.20, f'{v1:.1f}% (blk {vb:.1f}%)', va='center', fontsize=7.4)
            ax.text(max(v2, 0) + 1.0, i + 0.20, f'{v2:+.1f}%', va='center', fontsize=7.4)
        ax.set_yticks(yc)
        ax.set_yticklabels([MODEL_LABEL[m] for m in cem_plot], fontsize=7.9)
        ax.invert_yaxis()
        ax.set_xlim(-28, max(72.0, max(dr) + 16.0))
        ax.set_xlabel('8-Domain Mean (256 Disjoint 25-Step Goal-State Episodes)')
        ax.set_title('(D) 21446f1e-Aligned Goal-State CEM (Custom Goal Tol; JEPA = Pure (E,F))')
        ax.grid(axis='x', alpha=0.25)
        ax.legend(fontsize=7.6, loc='lower right', framealpha=0.92)

    plt.tight_layout(rect=[0, 0, 1, 0.965])
    ASSET_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ASSET_PNG, dpi=160)
    plt.close(fig)
    print(f'[SAVED] {ASSET_PNG}', flush=True)


if __name__ == '__main__':
    main()
