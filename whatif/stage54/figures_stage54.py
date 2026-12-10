"""Stage 54 Publication-Grade 4-Panel Figure Generator (Zero Overlap, Clean Typography)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import OFFICIAL_DOMAINS_S54

OUT_S54 = ROOT / 'results/stage54'
ASSET_PNG = ROOT / 'reports/stages/assets/54-forkjepa-ablations-official-control.png'


def _load_cem(tag):
    p = OUT_S54 / f'off8_cem_{tag}.json'
    return json.loads(p.read_text())


def _cem_mean(d, key='official_return_mean'):
    return float(np.mean([d[dom][key] for dom in OFFICIAL_DOMAINS_S54]))


def main():
    ASSET_PNG.parent.mkdir(parents=True, exist_ok=True)
    r2_test = json.loads((OUT_S54 / 'r2_s54_test.json').read_text())
    lat_same = json.loads((OUT_S54 / 'latency_bs1_same_gpu_s54.json').read_text())
    h5 = r2_test['h5_heldout23']

    tags_cem = [
        'whatif_v6_full', 'ab_no_exo', 'ab_no_mem', 'ab_no_delta',
        'ab_no_switch', 'ab_no_inv', 'ab_hop1', 'ab_sub4',
        'fork_jepa_faithful', 'lewm_faithful', 'cf_jepa_faithful', 'hold_still',
    ]
    cem = {t: _load_cem(t) for t in tags_cem}

    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 9.5,
        'axes.titlesize': 11,
        'axes.titleweight': 'bold',
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': True,
        'grid.alpha': 0.25,
        'grid.linestyle': '--',
    })

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.6), dpi=180)
    plt.subplots_adjust(left=0.06, right=0.935, top=0.915, bottom=0.08, wspace=0.25, hspace=0.35)

    fig.suptitle(
        'Stage 54: Paper-Exact Fork-JEPA Alignment, Full-Obs WhatIf-v6, 7 Single-Factor Ablations & Official-8 CEM Control',
        fontsize=13, fontweight='bold', y=0.97,
    )

    # ------------------------------------------------------------------
    # Panel A: Per-Domain H=5 Counterfactual Effect R^2 (8/8 Sweep vs Paper-Exact JEPA!)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    dom_labels = ['Fetch\nPush', 'Fetch\nSlide', 'OGB\nSingle', 'OGB\nDouble', 'PushT', 'CW\nPush', 'CW\nPick', 'CW\nStack2']
    x = np.arange(len(OFFICIAL_DOMAINS_S54))
    w = 0.20
    m_specs = [
        ('whatif_v6_full', 'WhatIf-v6 Full (2.04M)', '#1f77b4'),
        ('ab_no_exo', 'WhatIf-v6 w/o Exo (2.02M)', '#17becf'),
        ('fork_jepa_faithful', 'Fork-JEPA Paper (4.59M)', '#ff7f0e'),
        ('lewm_faithful', 'LeWM Paper (4.40M)', '#7f7f7f'),
    ]
    for i, (mk, lbl, col) in enumerate(m_specs):
        vals = [h5[mk]['per_domain'][d]['cf_effect_r2_pct'] for d in OFFICIAL_DOMAINS_S54]
        ax.bar(x + (i - 1.5) * w, vals, width=w, label=lbl, color=col, edgecolor='white', linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(dom_labels, fontsize=8.5)
    ax.set_ylabel('H=5 Counterfactual Effect R² (%)')
    ax.set_ylim(0, 106)
    ax.set_title('A. Multi-Step (H=5) Counterfactual Effect R² (Held-Out Test: 8/8 Sweep)')
    ax.legend(loc='upper right', fontsize=8, frameon=True, framealpha=0.92, ncol=2)

    # ------------------------------------------------------------------
    # Panel B: Paper-Exact JEPA vs WhatIf-v6 Overall Prediction & Crosstalk Summary
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    comp_models = [
        ('whatif_v6_full', 'WhatIf-v6\nFull (R2)', '#1f77b4'),
        ('whatif_v6_full_r3', 'WhatIf-v6\nFull (R3)', '#0b4f8a'),
        ('ab_no_exo', 'WhatIf\nw/o Exo', '#17becf'),
        ('fork_jepa_faithful', 'Fork-JEPA\n(Paper)', '#ff7f0e'),
        ('lewm_faithful', 'LeWM\n(Paper)', '#7f7f7f'),
        ('cf_jepa_faithful', 'CF-JEPA\n(Eq.2)', '#d62728'),
    ]
    xc = np.arange(len(comp_models))
    out5 = [h5[m]['mean']['cf_outcome_r2_pct'] for m, _, _ in comp_models]
    eff5 = [h5[m]['mean']['cf_effect_r2_pct'] for m, _, _ in comp_models]
    ct5 = [h5[m]['mean']['crosstalk_rmse'] for m, _, _ in comp_models]

    b1 = ax.bar(xc - 0.19, out5, width=0.36, color=[c for _, _, c in comp_models], alpha=0.92, label='H=5 Outcome R² (%)')
    b2 = ax.bar(xc + 0.19, eff5, width=0.36, color=[c for _, _, c in comp_models], alpha=0.52, hatch='//', edgecolor='black', linewidth=0.5, label='H=5 Effect R² (%)')
    for rect, v in zip(b1, out5):
        ax.text(rect.get_x() + rect.get_width() / 2.0, v + 1.2, f'{v:.1f}', ha='center', va='bottom', fontsize=7.5, fontweight='bold')
    for rect, v in zip(b2, eff5):
        ax.text(rect.get_x() + rect.get_width() / 2.0, v + 1.2, f'{v:.1f}', ha='center', va='bottom', fontsize=7.2)

    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, lbl, _ in comp_models], fontsize=8.2)
    ax.set_ylabel('H=5 R² (%)')
    ax.set_ylim(45, 104)
    ax.set_title('B. H=5 Counterfactual Prediction R² & Passive-Object Crosstalk (Test)')

    ax2 = ax.twinx()
    ax2.spines['top'].set_visible(False)
    ax2.grid(False)
    ax2.plot(xc, ct5, color='#9467bd', marker='D', linewidth=2.0, markersize=6, label='H=5 Crosstalk RMSE ↓')
    for xi, v in zip(xc, ct5):
        ax2.text(
            xi, v + 0.032, f'{v:.3f}', color='#4a1f73', ha='center', va='bottom',
            fontsize=7.5, fontweight='bold',
            bbox=dict(facecolor='white', edgecolor='none', alpha=0.78, pad=0.7),
        )
    ax2.set_ylabel('H=5 Passive-Object Crosstalk RMSE (lower better)', color='#5b2c86')
    ax2.set_ylim(0.0, 0.92)

    h_l1, l_l1 = ax.get_legend_handles_labels()
    h_l2, l_l2 = ax2.get_legend_handles_labels()
    ax.legend(h_l1 + h_l2, l_l1 + l_l2, loc='upper center', ncol=3, fontsize=7.6, frameon=True, framealpha=0.94)

    # ------------------------------------------------------------------
    # Panel C: 7 Single-Factor Ablations off WhatIf-v6 Full (Prediction TgtEff & Official-8 CEM Return!)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    ab_specs = [
        ('ab_no_exo', 'w/o Exo\nResidual'),
        ('ab_no_mem', 'w/o Rec.\nMemory'),
        ('ab_no_delta', 'w/o Delta\nMsg'),
        ('ab_no_switch', 'w/o Switch\nMsg'),
        ('ab_no_inv', 'w/o Inv-Act\nLoss'),
        ('ab_hop1', '1-Hop\n(vs 2)'),
        ('ab_sub4', '4-Substeps\n(vs 8)'),
    ]
    full_tgteff = h5['whatif_v6_full']['mean']['target_eff_r2_pct']
    full_cem = _cem_mean(cem['whatif_v6_full'])
    full_ms = lat_same['whatif_v6_full']['mean_ms']

    xa = np.arange(len(ab_specs))
    d_tgteff = [h5[k]['mean']['target_eff_r2_pct'] - full_tgteff for k, _ in ab_specs]
    d_cem = [_cem_mean(cem[k]) - full_cem for k, _ in ab_specs]
    lat_ms = [lat_same[k]['mean_ms'] for k, _ in ab_specs]

    ba1 = ax.bar(xa - 0.19, d_tgteff, width=0.36, color='#2ca02c', alpha=0.85, label='Δ H=5 Target-Obj Eff R² (pts)')
    ba2 = ax.bar(xa + 0.19, d_cem, width=0.36, color='#1f77b4', alpha=0.88, label='Δ Official-8 CEM Mean Return')
    ax.axhline(0.0, color='black', linewidth=0.9)
    for rect, v in zip(ba1, d_tgteff):
        va = 'top' if v < 0 else 'bottom'
        off = -0.10 if v < 0 else 0.08
        ax.text(rect.get_x() + rect.get_width() / 2.0, v + off, f'{v:+.2f}', ha='center', va=va, fontsize=7.5, color='#1b6e1b', fontweight='bold')
    for rect, v in zip(ba2, d_cem):
        va = 'top' if v < 0 else 'bottom'
        off = -0.10 if v < 0 else 0.08
        ax.text(rect.get_x() + rect.get_width() / 2.0, v + off, f'{v:+.2f}', ha='center', va=va, fontsize=7.5, color='#104a78', fontweight='bold')

    ax.set_xticks(xa)
    ax.set_xticklabels([f'{lbl}\n({ms:.0f}ms)' for (_, lbl), ms in zip(ab_specs, lat_ms)], fontsize=7.8)
    ax.set_ylabel('Change vs WhatIf-v6 Full (Negative = Full Better)')
    y_lo = min(min(d_tgteff), min(d_cem), -2.2) - 0.55
    y_hi = max(max(d_tgteff), max(d_cem), 0.1) + 0.35
    ax.set_ylim(y_lo, y_hi)
    ax.set_title(f'C. 7 Single-Factor Ablations vs WhatIf-v6 Full (Full: TgtEff={full_tgteff:+.2f}%, Ret={full_cem:+.2f}, {full_ms:.0f}ms)')
    ax.legend(loc='lower left', fontsize=8.0, frameon=True, framealpha=0.94)

    # ------------------------------------------------------------------
    # Panel D: Official-Reward Closed-Loop CEM Control Comparison (Mean & Key Dense Tasks)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    ctrl_models = [
        ('whatif_v6_full', 'WhatIf-v6\nFull', '#1f77b4'),
        ('ab_no_exo', 'WhatIf\nw/o Exo', '#17becf'),
        ('ab_no_delta', 'w/o\nDelta', '#2ca02c'),
        ('ab_sub4', '4-Sub\n(Fast)', '#8c564b'),
        ('fork_jepa_faithful', 'Fork-JEPA\n(Paper)', '#ff7f0e'),
        ('lewm_faithful', 'LeWM\n(Paper)', '#7f7f7f'),
        ('cf_jepa_faithful', 'CF-JEPA\n(Eq.2)', '#d62728'),
        ('hold_still', 'Hold\nStill', '#bcbd22'),
    ]
    xd = np.arange(len(ctrl_models))
    mean_rets = [_cem_mean(cem[m]) for m, _, _ in ctrl_models]
    cw_push_rets = [cem[m]['cw_pushing']['official_return_mean'] for m, _, _ in ctrl_models]
    cw_pick_rets = [cem[m]['cw_picking']['official_return_mean'] for m, _, _ in ctrl_models]

    w_c = 0.27
    bd1 = ax.bar(xd - w_c, mean_rets, width=w_c, color=[c for _, _, c in ctrl_models], alpha=0.95, label='Official-8 Mean Return')
    bd2 = ax.bar(xd, cw_push_rets, width=w_c, color=[c for _, _, c in ctrl_models], alpha=0.58, hatch='..', edgecolor='black', linewidth=0.4, label='CW-Pushing Return')
    bd3 = ax.bar(xd + w_c, cw_pick_rets, width=w_c, color=[c for _, _, c in ctrl_models], alpha=0.35, hatch='xx', edgecolor='black', linewidth=0.4, label='CW-Picking Return')
    ax.axhline(0.0, color='black', linewidth=0.9)
    for rect, v in zip(bd1, mean_rets):
        va = 'bottom' if v >= 0 else 'top'
        off = 0.55 if v >= 0 else -0.65
        ax.text(
            rect.get_x() + rect.get_width() / 2.0, v + off, f'{v:+.2f}',
            ha='center', va=va, fontsize=6.9, fontweight='bold',
            bbox=dict(facecolor='white', edgecolor='none', alpha=0.82, pad=0.6),
        )

    ax.set_xticks(xd)
    ax.set_xticklabels([lbl for _, lbl, _ in ctrl_models], fontsize=8.0)
    ax.set_ylabel('Official Simulator Episode Return (16 Seeds)')
    ax.set_ylim(-13.5, 27.5)
    ax.set_title('D. Unified Official-Reward CEM Control (H=5, P=128, I=6, True Hold-Still)')
    ax.legend(loc='upper right', fontsize=8.0, frameon=True, framealpha=0.92)

    fig.savefig(ASSET_PNG, dpi=180)
    plt.close(fig)
    print(f'[SAVED] {ASSET_PNG}')


if __name__ == '__main__':
    main()
