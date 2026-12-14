"""Stage 58 Summary Aggregator & 4-Panel Publication-Quality Visualization (`WhatIf-v8.2` vs `v8.1` vs JEPA)."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import OFFICIAL_DOMAINS_S54

RES_S57 = ROOT / 'results/stage57'
RES_S58 = ROOT / 'results/stage58'
ASSET_PNG = ROOT / 'reports/stages/assets/58-pure-graph-v82-causal-substep-and-cem.png'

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
    'whatif_v82_full': 'WhatIf-v8.2 Full (Stage 58)',
    'whatif_v82_no_exo': 'WhatIf-v8.2 No-Exo',
    'ab_v82_no_delta': 'v8.2 Ab: No-DeltaMsg',
    'ab_v82_no_switch': 'v8.2 Ab: No-SwitchMsg',
    'whatif_v82_no_graph': 'WhatIf-v8.2 No-Graph (Ctrl)',
    'whatif_v8_full': 'WhatIf-v8.1 Full (Stage 57)',
    'whatif_v8_no_exo': 'WhatIf-v8.1 No-Exo (Stage 57)',
    'fork_jepa_s57': 'Fork-JEPA (Alg.S2)',
    'fork_jepa_s57_forks_only': 'Fork-JEPA (ForksOnly)',
    'lewm_s57': 'LeWM',
    'cf_jepa_s57': 'CF-JEPA',
    'random_ref': 'Random Ref',
}

MODEL_COLOR = {
    'whatif_v82_full': '#0d47a1',
    'whatif_v82_no_exo': '#00acc1',
    'ab_v82_no_delta': '#7b1fa2',
    'ab_v82_no_switch': '#6d4c41',
    'whatif_v82_no_graph': '#757575',
    'whatif_v8_full': '#64b5f6',
    'whatif_v8_no_exo': '#80deea',
    'fork_jepa_s57': '#d62728',
    'fork_jepa_s57_forks_only': '#ff7f0e',
    'lewm_s57': '#2ca02c',
    'cf_jepa_s57': '#e377c2',
    'random_ref': '#bcbd22',
}


def _load_cem_any(mk):
    p58 = RES_S58 / f'cem_s58_{mk}.json'
    if p58.exists():
        return json.loads(p58.read_text())
    p57 = RES_S57 / f'cem_s57_{mk}.json'
    if p57.exists():
        return json.loads(p57.read_text())
    return None


def main():
    r2 = json.loads((RES_S58 / 'decomposed_r2_s58.json').read_text())
    aud = json.loads((RES_S58 / 'trained_weight_audit_s58.json').read_text()) if (RES_S58 / 'trained_weight_audit_s58.json').exists() else {}
    lat = json.loads((RES_S58 / 'latency_bs1_same_gpu_s58.json').read_text()) if (RES_S58 / 'latency_bs1_same_gpu_s58.json').exists() else {}
    ver = json.loads((RES_S58 / 'verification_stage58.json').read_text()) if (RES_S58 / 'verification_stage58.json').exists() else {}

    cem_models = [
        'whatif_v82_full', 'whatif_v82_no_exo', 'ab_v82_no_delta', 'whatif_v82_no_graph',
        'whatif_v8_full', 'whatif_v8_no_exo',
        'fork_jepa_s57', 'fork_jepa_s57_forks_only', 'lewm_s57', 'cf_jepa_s57', 'random_ref',
    ]
    cem = {}
    for mk in cem_models:
        c = _load_cem_any(mk)
        if c is not None:
            cem[mk] = c

    summary = dict(
        verification=ver,
        r2_test_summary={m: r2['test'][m]['summary'] for m in r2['test']},
        r2_test_mujoco_pusht5={m: r2['test'][m]['summary_mujoco_pusht5'] for m in r2['test']},
        r2_val_summary={m: r2['val'][m]['summary'] for m in r2['val']},
        cem_summary={
            m: {
                **cem[m]['summary'],
                'official_env_block_endpoint_any_success_rate': cem[m]['summary']['mean_official_env_any_success_rate'],
                'official_env_success_granularity': 'block_endpoint (max over 10 executed 5-step block endpoints, not per-substep max)',
            }
            for m in cem
        },
        audit=aud,
        latency=lat,
    )
    (RES_S58 / 'summary_stage58.json').write_text(json.dumps(summary, indent=2))
    print(f'[SAVED] {RES_S58 / "summary_stage58.json"}', flush=True)

    plt.rcParams.update({'font.size': 9.8, 'axes.titlesize': 11.0, 'axes.labelsize': 9.8})
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.5), dpi=160)
    fig.suptitle(
        'Stage 58: Pure-Graph WhatIf-v8.2 (Causal Two-Stage Substep + Carried Momentum + TF-1Block) vs v8.1 & JEPA',
        fontsize=12.8, fontweight='bold', y=0.985,
    )

    # Panel A: Per-Domain H1 Passive-Object 3D PosEff R² (`v8.2` vs `v8.1` vs JEPA)
    ax = axes[0, 0]
    cmp_r2 = [m for m in ['whatif_v82_full', 'whatif_v82_no_exo', 'whatif_v8_full', 'fork_jepa_s57', 'lewm_s57'] if m in r2['test']]
    x = np.arange(len(OFFICIAL_DOMAINS_S54))
    w = 0.16
    for idx, mk in enumerate(cmp_r2):
        vals = [max(-50.0, r2['test'][mk]['per_domain'][d]['H1']['Passive_PosEff_R2'] * 100.0) for d in OFFICIAL_DOMAINS_S54]
        ax.bar(x + (idx - (len(cmp_r2) - 1) / 2.0) * w, vals, width=w, label=MODEL_LABEL[mk], color=MODEL_COLOR[mk], alpha=0.93)
    ax.axhline(50.0, color='#333333', linestyle='--', linewidth=1.1, label='Target (50%)')
    ax.axhline(0.0, color='#888888', linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([DOM_SHORT[d] for d in OFFICIAL_DOMAINS_S54], rotation=24, ha='right')
    ax.set_ylim(-54, 88)
    ax.set_ylabel('H1 Passive 3D PosEff R² (%, clipped >= -50%)')
    ax.set_title('(A) Per-Domain H1 Passive-Object 3D Action-Effect R² (Test, Independent 5-Action Pairs)')
    ax.grid(axis='y', alpha=0.25)
    ax.legend(fontsize=7.7, loc='upper right', ncol=2, framealpha=0.92)

    # Panel B: 8-Domain Mean Passive 3D PosEff & PosDisp R² (`Test`)
    ax = axes[0, 1]
    all_r2_m = [m for m in [
        'whatif_v82_full', 'whatif_v82_no_exo', 'ab_v82_no_delta', 'ab_v82_no_switch',
        'whatif_v8_full', 'whatif_v82_no_graph', 'fork_jepa_s57', 'fork_jepa_s57_forks_only', 'lewm_s57', 'cf_jepa_s57',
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
        ax.axvline(noa_h1, color='#2ca02c', linestyle=':', linewidth=1.3, label=f'Oracle-NoAct H1 Disp ({noa_h1:.1f}%)')
    ax.axvline(50.0, color='#333333', linestyle='--', linewidth=1.0)
    ax.axvline(0.0, color='#888888', linewidth=0.8)
    for i, m in enumerate(all_r2_m):
        v1 = r2['test'][m]['summary']['H1']['Passive_PosEff_R2'] * 100.0
        v5 = r2['test'][m]['summary']['H5']['Passive_PosEff_R2'] * 100.0
        vd = r2['test'][m]['summary']['H1']['Passive_PosDisp_R2'] * 100.0
        ax.text(max(h1_eff[i], 0) + 1.0, i - 0.24, f'{v1:+.1f}%', va='center', fontsize=7.4)
        ax.text(max(h5_eff[i], 0) + 1.0, i + 0.00, f'{v5:+.1f}%', va='center', fontsize=7.4)
        ax.text(max(h1_disp[i], 0) + 1.0, i + 0.24, f'{vd:+.1f}%', va='center', fontsize=7.4)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([MODEL_LABEL[m] for m in all_r2_m], fontsize=8.1)
    ax.invert_yaxis()
    ax.set_xlim(-65, 102)
    ax.set_xlabel('8-Domain Mean Passive-Object 3D R² (%, bars clipped >= -60%)')
    ax.set_title('(B) 8-Domain Mean Passive 3D Action-Effect & Direct Displacement R² (Test)')
    ax.grid(axis='x', alpha=0.25)
    ax.legend(fontsize=7.5, loc='lower right', framealpha=0.92)

    # Panel C: Final-Weight Causal Edge Activity & Contact-Event Proxy AUROC (`WhatIf-v8.2 Full`)
    ax = axes[1, 0]
    gp_dom = r2['test']['whatif_v82_full']['per_domain']
    c_vals = [gp_dom[d]['H1']['graph_proxy']['ep_ee_to_obj_contact'] for d in OFFICIAL_DOMAINS_S54]
    nc_vals = [gp_dom[d]['H1']['graph_proxy']['ep_ee_to_obj_noncontact'] for d in OFFICIAL_DOMAINS_S54]
    pe_vals = [gp_dom[d]['H1']['graph_proxy']['ep_pro_to_ee'] for d in OFFICIAL_DOMAINS_S54]
    po_vals = [gp_dom[d]['H1']['graph_proxy']['ep_pro_to_obj'] for d in OFFICIAL_DOMAINS_S54]
    aucs = [gp_dom[d]['H1']['graph_proxy']['ep_contact_proxy_auroc'] for d in OFFICIAL_DOMAINS_S54]
    w2 = 0.20
    ax.bar(x - 1.5 * w2, c_vals, width=w2, color='#d62728', label='EE->OBJ (Contact)')
    ax.bar(x - 0.5 * w2, nc_vals, width=w2, color='#ff9896', label='EE->OBJ (Non-Contact)')
    ax.bar(x + 0.5 * w2, pe_vals, width=w2, color='#2ca02c', label='PROPRIO->EE')
    ax.bar(x + 1.5 * w2, po_vals, width=w2, color='#000000', label='PROPRIO->OBJ (Masked=0.0)')
    ymax_c = max(max(c_vals), max(pe_vals), 0.12)
    for i, a in enumerate(aucs):
        if not np.isnan(a):
            ax.text(i, max(c_vals[i], pe_vals[i]) + ymax_c * 0.03, f'AUC {a:.2f}', ha='center', va='bottom', fontsize=7.6, color='#222222')
    ax.set_ylim(0.0, ymax_c * 1.24)
    ax.set_xticks(x)
    ax.set_xticklabels([DOM_SHORT[d] for d in OFFICIAL_DOMAINS_S54], rotation=24, ha='right')
    ax.set_ylabel('Mean Learned Edge-Gate Activity e_prob')
    ax.set_title('(C) WhatIf-v8.2 Final-Weight Causal Edge Activity & Contact Proxy AUROC (PROPRIO->OBJ=0)')
    ax.grid(axis='y', alpha=0.25)
    ax.legend(fontsize=7.9, loc='upper right', framealpha=0.92)

    # Panel D: Disjoint 32-Episode 25-Step Goal-State CEM (`v8.2` vs `v8.1` vs JEPA)
    ax = axes[1, 1]
    cem_plot = [m for m in [
        'whatif_v82_full', 'whatif_v82_no_exo', 'ab_v82_no_delta', 'whatif_v8_full', 'whatif_v8_no_exo',
        'fork_jepa_s57', 'fork_jepa_s57_forks_only', 'lewm_s57', 'cf_jepa_s57',
        'whatif_v82_no_graph', 'random_ref',
    ] if m in cem]
    if cem_plot:
        yc = np.arange(len(cem_plot))
        fs = [cem[m]['summary']['mean_final_success_rate'] * 100.0 for m in cem_plot]
        as_ = [cem[m]['summary']['mean_any_success_rate'] * 100.0 for m in cem_plot]
        dr = [cem[m]['summary']['mean_dist_reduction_pct'] for m in cem_plot]
        ax.barh(yc - 0.20, fs, height=0.35, color='#0d47a1', alpha=0.92, label='Final Goal-State Success (%)')
        ax.barh(yc + 0.20, dr, height=0.35, color='#2ca02c', alpha=0.85, label='Obj Dist Reduction (%)')
        ax.axvline(0.0, color='#888888', linewidth=0.8)
        for i, (v1, v2, va) in enumerate(zip(fs, dr, as_)):
            ax.text(max(v1, 0) + 1.0, i - 0.20, f'{v1:.1f}% (any {va:.1f}%)', va='center', fontsize=7.6)
            ax.text(max(v2, 0) + 1.0, i + 0.20, f'{v2:+.1f}%', va='center', fontsize=7.6)
        ax.set_yticks(yc)
        ax.set_yticklabels([MODEL_LABEL[m] for m in cem_plot], fontsize=8.0)
        ax.invert_yaxis()
        ax.set_xlim(-26, max(65.0, max(dr) + 14.0))
        ax.set_xlabel('8-Domain Mean (32 Disjoint 25-Step Goal-State Episodes / Domain)')
        ax.set_title('(D) Fork-JEPA-Aligned Goal-State CEM (Custom Goal Tol; JEPA = Pure (E,F))')
        ax.grid(axis='x', alpha=0.25)
        ax.legend(fontsize=7.8, loc='lower right', framealpha=0.92)

    plt.tight_layout(rect=[0, 0, 1, 0.965])
    ASSET_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ASSET_PNG, dpi=160)
    plt.close(fig)
    print(f'[SAVED] {ASSET_PNG}', flush=True)


if __name__ == '__main__':
    main()
