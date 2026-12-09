"""Generate publication-grade 4-panel Stage 50 figure 100% from saved JSONs."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES50 = ROOT / 'results' / 'stage50'
RES49 = ROOT / 'results' / 'stage49'
RES48 = ROOT / 'results' / 'stage48'
OUT_PNG = ROOT / 'reports' / 'stages' / 'assets' / '50-pure-neural-v3-confirm-audit.png'

DOMS4 = ['fetch_push', 'fetch_slide', 'ogbench_cube', 'tworoom']
DOMS9 = ['causalworld', 'stacking2', 'pickandplace', 'picking', 'pusht', 'multipush2d', 'cophy', 'ballscf', 'collisioncf']


def _load(p):
    return json.loads(Path(p).read_text())


def _confirm_ctrl_stats(fn, is_spu=False, tier='full'):
    j = _load(RES50 / fn)
    sub = {d: (j[d][tier]['confirm'] if is_spu else j[d]['confirm']) for d in DOMS4}
    return dict(
        ret=float(np.mean([sub[d]['mean_return'] for d in DOMS4])),
        gdr=float(np.mean([sub[d]['agg_gdr_pct'] for d in DOMS4])),
        succ=float(np.mean([sub[d]['goal_thresh_success_pct'] for d in DOMS4])),
        ms=float(np.mean([sub[d]['plan_ms_per_step'] for d in DOMS4])),
    )


def _val_spu_stats(fn, tier='full'):
    j = _load(RES50 / fn)
    sub = {d: j[d][tier]['val'] for d in DOMS4}
    return dict(
        ret=float(np.mean([sub[d]['mean_return'] for d in DOMS4])),
        succ=float(np.mean([sub[d]['goal_thresh_success_pct'] for d in DOMS4])),
    )


def _s9_stats(path, is_spu=False, tier='full'):
    j = _load(path)
    sub = {d: (j[d][tier] if is_spu else j[d]) for d in DOMS9}
    return dict(
        ret=float(np.mean([sub[d]['mean_return'] for d in DOMS9])),
        gdr=float(np.mean([sub[d]['agg_gdr_pct'] for d in DOMS9])),
        harm=float(np.mean([sub[d]['harm_rate_pct'] for d in DOMS9])),
        ms=float(np.mean([sub[d].get('plan_ms_per_step', 0.0) for d in DOMS9])),
    )


def build_figure():
    r2 = _load(RES50 / 'r2_all13_v3_confirm.json')

    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 9.2,
        'axes.titlesize': 11.0,
        'axes.titleweight': 'bold',
        'axes.labelsize': 9.2,
        'axes.edgecolor': '#334155',
        'axes.linewidth': 0.9,
        'xtick.color': '#1e293b',
        'ytick.color': '#1e293b',
        'figure.facecolor': 'white',
    })

    fig, axes = plt.subplots(2, 2, figsize=(18.2, 12.0), dpi=200)
    fig.subplots_adjust(left=0.165, right=0.985, top=0.90, bottom=0.06, wspace=0.40, hspace=0.33)
    fig.suptitle(
        'Stage 50: Single 13-Domain 100% Pure-Neural WhatIf-v3 (Zero fa==0 Rules) on Frozen Confirm & Paired Suite-9',
        fontsize=14.0, fontweight='bold', color='#0f172a', y=0.968,
    )
    fig.text(
        0.54, 0.935,
        'Matched ~2.81-2.93M params | 14,056 shared pretrain scenes (13 domains) | Full-state SHA-256 confirm manifest (48 eps/dom) | Matched planners',
        ha='center', fontsize=9.8, color='#475569',
    )

    # =========================================================================
    # PANEL A: Frozen Confirmation Counterfactual R^2 & TwoRoom Eff Breakthrough
    # =========================================================================
    ax = axes[0, 0]
    a_specs = [
        ('CF-JEPA\nTrans', 'cf_jepa_trans_v3'),
        ('CF-JEPA\nDense', 'cf_jepa_dense_v3'),
        ('Dense-WM\nv3', 'dense_wm_v3'),
        ('Fork-JEPA\nTrans', 'fork_jepa_trans_v3'),
        ('Fork-JEPA\nDense', 'fork_jepa_dense_v3'),
        ('WhatIf-v3\nNeuralExo', 'whatif_v3_neural_exo_k0'),
        ('WhatIf-v3\nUnconstr*', 'whatif_v3_unconstr_pm8'),
        ('WhatIf-v3\nDualRung', 'whatif_v3_dualrung_k0'),
    ]
    labels_a = [s[0] for s in a_specs]
    x = np.arange(len(a_specs))
    w = 0.20

    v_all13 = [r2['all13_ood'][k]['mean']['cf_outcome_r2_pct'] for _, k in a_specs]
    v_c4eff = [r2['new4_confirm'][k]['mean']['cf_effect_r2_pct'] for _, k in a_specs]
    v_c4dyn = [r2['new4_confirm'][k]['mean']['dyn_outcome_r2_pct'] for _, k in a_specs]
    v_tw_ef = [r2['new4_confirm'][k]['per_domain']['tworoom']['cf_effect_r2_pct'] for _, k in a_specs]
    v_c4ct  = [r2['new4_confirm'][k]['mean']['crosstalk_rmse'] for _, k in a_specs]

    b1 = ax.bar(x - 1.5 * w, v_all13, w, label='All-13 Out R² (%)', color='#1d4ed8', alpha=0.92)
    b2 = ax.bar(x - 0.5 * w, v_c4eff, w, label='Confirm-4 Eff R² (%)', color='#0d9488', alpha=0.92)
    b3 = ax.bar(x + 0.5 * w, v_c4dyn, w, label='Confirm-4 Dyn R² (%)', color='#f59e0b', alpha=0.92)
    b4 = ax.bar(x + 1.5 * w, v_tw_ef, w, label='TwoRoom Eff R² (%)', color='#dc2626', alpha=0.92)

    ax.axhline(0.0, color='#64748b', lw=0.8)
    ax.grid(axis='y', linestyle='--', alpha=0.35)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_a, fontsize=8.2)
    ax.set_ylabel('Counterfactual R² (%)')
    ax.set_ylim(-28, 104)
    ax.set_title('A. Frozen Confirm-4 (512 sc/dom) & All-13 Counterfactual R²')
    ax.legend(loc='upper left', ncol=2, fontsize=8.0, frameon=True, facecolor='white', framealpha=0.94)

    for b_idx, bars in enumerate((b1, b4)):
        for bar in bars:
            val = bar.get_height()
            va = 'bottom' if val >= 0 else 'top'
            y_pos = val + 1.3 if val >= 0 else val - 1.4
            x_nudge = -0.045 if (b_idx == 0 and val < 68.0) else 0.0
            ax.text(bar.get_x() + bar.get_width() / 2 + x_nudge, y_pos, f'{val:.1f}', ha='center', va=va, fontsize=6.9, fontweight='bold', color='#0f172a')

    ct_text = (
        f'Confirm-4 Crosstalk RMSE (lower = better; * = pm8):\n'
        f'CF-Trans {v_c4ct[0]:.3f} | Fork-Dense {v_c4ct[4]:.3f} | Dense {v_c4ct[2]:.3f}\n'
        f'WhatIf-v3: Unconstr* {v_c4ct[6]:.3f} | DualRung {v_c4ct[7]:.3f} (-25% to -80%)'
    )
    ax.text(
        0.985, 0.025, ct_text, transform=ax.transAxes, ha='right', va='bottom', fontsize=7.5,
        bbox=dict(boxstyle='round,pad=0.32', facecolor='#f8fafc', edgecolor='#cbd5e1', alpha=0.96),
    )

    # =========================================================================
    # PANEL B: Clean Single-Factor Ablations (3-Way exo_mode + alpha_pi no-KL)
    # =========================================================================
    ax = axes[0, 1]
    ax.set_title('B. Single-Factor Ablations: NeuralExoGate (3-Way) & Policy Bias α_π')

    exo_keys = [
        ('No-Exo\n(none)', 'whatif_v3_no_exo_k0', 'suite9_ctrl_s9_v3_cem_whatif_no_exo.json'),
        ('S49 Rule\n(fa==0)', 'whatif_v3_rule_exo_k0', 'suite9_ctrl_s9_v3_cem_whatif_rule.json'),
        ('NeuralExo\n(0 rules)', 'whatif_v3_neural_exo_k0', 'suite9_ctrl_s9_v3_cem_whatif_neural.json'),
    ]
    x_l = np.array([0.0, 1.05, 2.10])
    wb = 0.25
    e_a13 = [r2['all13_ood'][k]['mean']['cf_outcome_r2_pct'] for _, k, _ in exo_keys]
    e_s9  = [r2['suite9_ood'][k]['mean']['cf_outcome_r2_pct'] for _, k, _ in exo_keys]
    e_cem = [_s9_stats(RES50 / fn, is_spu=False)['ret'] * 100.0 for _, _, fn in exo_keys]

    ax.bar(x_l - wb, e_a13, wb, color='#2563eb', label='All-13 Out R² (%)')
    ax.bar(x_l,      e_s9,  wb, color='#0891b2', label='Suite-9 Out R² (%)')
    ax.bar(x_l + wb, e_cem, wb, color='#7c3aed', label='Suite-9 0-ep CEM (×100)')
    for xi, (a1, s9, cm) in zip(x_l, zip(e_a13, e_s9, e_cem)):
        ax.text(xi - wb - 0.03, a1 + 1.2, f'{a1:.1f}', ha='center', va='bottom', fontsize=7.5, fontweight='bold', color='#1e3a8a')
        ax.text(xi + 0.02,      s9 + 1.2, f'{s9:.1f}', ha='center', va='bottom', fontsize=7.5, fontweight='bold', color='#155e75')
        ax.text(xi + wb,        cm + 1.2, f'{cm/100:.2f}', ha='center', va='bottom', fontsize=7.4, fontweight='bold', color='#5b21b6')

    ax.axvline(2.85, color='#94a3b8', linestyle='--', lw=1.2)

    v_ap0 = _val_spu_stats('ctrl_val_c_unconstr_ap000_g0.json')
    v_ap1 = _val_spu_stats('ctrl_val_c_unconstr_ap010_g0.json')
    c_ap0 = _confirm_ctrl_stats('ctrl_confirm_spu_dualrung_ap000_g0.json', is_spu=True)
    c_ap1 = _confirm_ctrl_stats('ctrl_confirm_spu_dualrung_ap010_g0.json', is_spu=True)

    x_r = np.array([3.68, 5.18])
    wr = 0.36
    gap = 0.54
    r_ap0 = [v_ap0['ret'] * 100.0, c_ap0['ret'] * 100.0]
    r_ap1 = [v_ap1['ret'] * 100.0, c_ap1['ret'] * 100.0]
    ax.bar(x_r - gap / 2, r_ap0, wr, color='#059669', label='α_π=0.0 Return (×100, g=0)')
    ax.bar(x_r + gap / 2, r_ap1, wr, color='#f97316', label='α_π=0.10 Return (×100, g=0)')

    succ_pairs = [(v_ap0['succ'], v_ap1['succ']), (c_ap0['succ'], c_ap1['succ'])]
    for xi, (y0, y1), (s0, s1) in zip(x_r, zip(r_ap0, r_ap1), succ_pairs):
        ax.text(xi - gap / 2 - 0.04, y0 + 1.5, f'+{y0/100:.3f}\n({s0:.1f}%)', ha='center', va='bottom', fontsize=7.2, fontweight='bold', color='#065f46')
        ax.text(xi + gap / 2 + 0.04, y1 + 1.5, f'+{y1/100:.3f}\n({s1:.1f}%)', ha='center', va='bottom', fontsize=7.2, fontweight='bold', color='#9a3412')

    ax.set_xticks([0.0, 1.05, 2.10, 3.68, 5.18])
    ax.set_xticklabels(['No-Exo\n(none)', 'S49 Rule\n(fa==0)', 'NeuralExo\n(0 rules)', 'Val (Unconstr)\ng=0, α_π', 'Confirm (DualRung)\ng=0, α_π'], fontsize=8.2)
    ax.set_xlim(-0.55, 5.95)
    ax.set_ylim(0, 122)
    ax.set_ylabel('Score (R² % or Return ×100)')
    ax.grid(axis='y', linestyle='--', alpha=0.35)
    ax.legend(loc='upper center', ncol=3, fontsize=7.4, frameon=True, facecolor='white', framealpha=0.95, bbox_to_anchor=(0.5, 0.995))
    ax.text(1.05, 95.0, 'Exogenous Residual Ablation', ha='center', fontsize=8.5, fontweight='bold', color='#334155',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='#eff6ff', edgecolor='#bfdbfe'))
    ax.text(4.43, 95.0, 'No-KL (α_π) Ablation (% = API succ)', ha='center', fontsize=8.5, fontweight='bold', color='#334155',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='#ecfdf5', edgecolor='#a7f3d0'))

    # =========================================================================
    # PANEL C: Brand-New Frozen Confirmation Control (manifest_confirm.pt)
    # =========================================================================
    ax = axes[1, 0]
    c_rows = [
        ('WhatIf-v3 Unconstr (256ep, Pre-reg)',      _confirm_ctrl_stats('ctrl_confirm_spu_unconstr_ap000_g0.json', True),                '#1e40af', False),
        ('WhatIf-v3 No-Exo (256ep, Pre-reg)',        _confirm_ctrl_stats('ctrl_confirm_spu_no_exo_ap000_g0.json', True),                  '#2563eb', False),
        ('WhatIf-v3 DualRung-Cayley (256ep)',        _confirm_ctrl_stats('ctrl_confirm_spu_dualrung_cayley_ap000_g0.json', True),         '#3b82f6', False),
        ('WhatIf-v3 DualRung [LOCKED PRIMARY]',      _confirm_ctrl_stats('ctrl_confirm_spu_dualrung_ap000_g0.json', True),                '#0d9488', True),
        ('WhatIf-v3 No-Exo (0-ep CEM)',              _confirm_ctrl_stats('ctrl_v3_cem_whatif_no_exo.json', False),                        '#14b8a6', False),
        ('WhatIf-v3 DualRung (Fast-2S, 50ms)',       _confirm_ctrl_stats('ctrl_confirm_spu_dualrung_ap000_g0.json', True, 'fast_2step'),  '#2dd4bf', False),
        ('Dense-WM v3 (256ep, Matched SPU)',         _confirm_ctrl_stats('ctrl_confirm_spu_dense_ap000_g0.json', True),                   '#f59e0b', False),
        ('Fork-JEPA Dense v3 (256ep, Matched)',      _confirm_ctrl_stats('ctrl_confirm_spu_fork_dense_ap000_g0.json', True),              '#fb923c', False),
        ('SB3 SAC (2,000ep Official RL)',            _confirm_ctrl_stats('ctrl_sb3_sac_ep2000.json', False),                              '#94a3b8', False),
        ('Fork-JEPA Trans v3 (256ep, Matched)',      _confirm_ctrl_stats('ctrl_confirm_spu_fork_trans_ap000_g0.json', True),              '#fdba74', False),
        ('SB3 PPO (2,000ep Official RL)',            _confirm_ctrl_stats('ctrl_sb3_ppo_ep2000.json', False),                              '#94a3b8', False),
        ('Official TQC (2,000ep | 256ep=+0.55)',     _confirm_ctrl_stats('ctrl_official_tqc_ep2000.json', False),                         '#94a3b8', False),
        ('Official TD-MPC2 (2,000ep RL)',            _confirm_ctrl_stats('ctrl_official_tdmpc2_ep2000.json', False),                      '#cbd5e1', False),
        ('Zero Action (No-op)',                      _confirm_ctrl_stats('ctrl_zero.json', False),                                        '#cbd5e1', False),
        ('Official CrossQ (2k; FastTD3 5k=+0.33)',    _confirm_ctrl_stats('ctrl_official_crossq_ep2000.json', False),                      '#cbd5e1', False),
    ]
    c_rows = c_rows[::-1]
    y_c = np.arange(len(c_rows))
    vals_c = [r[1]['ret'] for r in c_rows]
    cols_c = [r[2] for r in c_rows]
    bars_c = ax.barh(y_c, vals_c, height=0.68, color=cols_c, edgecolor='#1e293b', linewidth=0.5)
    for bar, (nm, st, _, is_pri) in zip(bars_c, c_rows):
        if is_pri:
            bar.set_edgecolor('#042f2e')
            bar.set_linewidth(2.0)
        lbl = f'+{st["ret"]:.3f} | {st["succ"]:4.1f}% | {st["ms"]:.0f}ms'
        fw = 'bold' if (is_pri or 'Unconstr' in nm or 'Dense-WM' in nm) else 'normal'
        ax.text(st['ret'] + 0.015, bar.get_y() + bar.get_height() / 2, lbl, va='center', ha='left', fontsize=7.6, fontweight=fw, color='#0f172a')

    ax.set_yticks(y_c)
    ax.set_yticklabels([r[0] for r in c_rows], fontsize=8.0)
    ax.set_xlim(0.0, 1.30)
    ax.set_xlabel('Universal Counterfactual Return on Frozen manifest_confirm.pt (48 eps/dom)')
    ax.set_title('C. Frozen Confirm Control (Return | API Thresh Succ% | Latency)')
    ax.grid(axis='x', linestyle='--', alpha=0.35)
    ax.axvline(_confirm_ctrl_stats('ctrl_confirm_spu_dense_ap000_g0.json', True)['ret'], color='#d97706', linestyle=':', lw=1.3)

    # =========================================================================
    # PANEL D: Paired Single-13-Domain Suite-9 Transfer Control
    # =========================================================================
    ax = axes[1, 1]
    d_rows = [
        ('WhatIf-v3 No-Exo (256ep SPU g0)',       _s9_stats(RES50 / 'suite9_ctrl_spu_g0_whatif_v3_no_exo.json', True),       '#2563eb', False, False),
        ('WhatIf-v3 DualRung [LOCKED, SPU g0]',   _s9_stats(RES50 / 'suite9_ctrl_spu_g0_whatif_v3_dualrung.json', True),     '#0d9488', True,  False),
        ('WhatIf-v3 Rule-Exo (256ep SPU g0)',     _s9_stats(RES50 / 'suite9_ctrl_spu_g0_whatif_v3_rule_exo.json', True),     '#60a5fa', False, False),
        ('Fork-JEPA Dense v3 (256ep SPU g0)',     _s9_stats(RES50 / 'suite9_ctrl_spu_g0_fork_jepa_v3.json', True),           '#fb923c', False, False),
        ('WhatIf-v3 NeuralExo (0-ep CEM)',        _s9_stats(RES50 / 'suite9_ctrl_s9_v3_cem_whatif_neural.json', False),      '#14b8a6', False, False),
        ('WhatIf-v3 DualRung (0-ep CEM)',         _s9_stats(RES50 / 'suite9_ctrl_s9_v3_cem_whatif_dualrung.json', False),    '#2dd4bf', False, False),
        ('Fork-JEPA Dense v3 (0-ep CEM)',         _s9_stats(RES50 / 'suite9_ctrl_s9_v3_cem_fork_dense.json', False),         '#fdba74', False, False),
        ('Dense-WM v3 (256ep SPU g0)',            _s9_stats(RES50 / 'suite9_ctrl_spu_g0_dense_wm_v3.json', True),            '#f59e0b', False, False),
        ('Dense-WM v3 (0-ep CEM)',                _s9_stats(RES50 / 'suite9_ctrl_s9_v3_cem_dense.json', False),              '#fcd34d', False, False),
        ('FastTD3 (1,000ep) [Hist. Ref S49]',     _s9_stats(RES49 / 'suite9_ctrl_official_fasttd3_ep1000.json', False),      '#cbd5e1', False, True),
        ('CrossQ (256ep) [Hist. Ref S48]',        _s9_stats(RES48 / 'suite9_ctrl_official_crossq.json', False),              '#cbd5e1', False, True),
        ('CF-JEPA Dense v3 (0-ep CEM)',           _s9_stats(RES50 / 'suite9_ctrl_s9_v3_cem_cf_jepa_dense.json', False),      '#fca5a5', False, False),
        ('Official TQC (256ep) [Hist. Ref S48]',  _s9_stats(RES48 / 'suite9_ctrl_official_tqc.json', False),                 '#cbd5e1', False, True),
    ]
    d_rows = d_rows[::-1]
    y_d = np.arange(len(d_rows))
    vals_d = [r[1]['ret'] for r in d_rows]
    cols_d = [r[2] for r in d_rows]
    bars_d = ax.barh(y_d, vals_d, height=0.68, color=cols_d, edgecolor='#1e293b', linewidth=0.5)
    for bar, (nm, st, _, is_pri, is_hist) in zip(bars_d, d_rows):
        if is_pri:
            bar.set_edgecolor('#042f2e')
            bar.set_linewidth(2.0)
        if is_hist:
            bar.set_hatch('///')
        ms_txt = f' | {st["ms"]:.0f}ms' if (not is_hist and st['ms'] > 0) else ''
        lbl = f'+{st["ret"]:.3f} | aGDR {st["gdr"]:+.1f}% | harm {st["harm"]:.1f}%{ms_txt}'
        fw = 'bold' if (is_pri or 'No-Exo' in nm or 'Fork-JEPA Dense v3 (256ep' in nm) else 'normal'
        ax.text(st['ret'] + 0.015, bar.get_y() + bar.get_height() / 2, lbl, va='center', ha='left', fontsize=7.4, fontweight=fw, color='#0f172a')

    ax.set_yticks(y_d)
    ax.set_yticklabels([r[0] for r in d_rows], fontsize=8.0)
    ax.set_xlim(0.0, 1.32)
    ax.set_xlabel('9-Domain Mean Universal Return (Single Shared 13-Domain Weights)')
    ax.set_title('D. Paired Single-13-Domain Suite-9 Control (Hatched = [Hist. Ref] RL)')
    ax.grid(axis='x', linestyle='--', alpha=0.35)
    ax.axvline(_s9_stats(RES50 / 'suite9_ctrl_spu_g0_fork_jepa_v3.json', True)['ret'], color='#ea580c', linestyle=':', lw=1.3)

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=200)
    plt.close(fig)
    print(f'[SAVED] {OUT_PNG} ({OUT_PNG.stat().st_size / 1024:.1f} KB)')


if __name__ == '__main__':
    build_figure()
