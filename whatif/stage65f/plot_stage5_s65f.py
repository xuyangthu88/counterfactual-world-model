"""Generate Stage 65f Staged Report #5 figure (`65f-fig8-p3-all8-all-families-and-p1-ablations.png`)."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/NFS/T5/kailais/others/WM/whatif-pushing')
RES = ROOT / 'results/stage65f'
ASSETS = ROOT / 'reports/stages/assets'
ASSETS.mkdir(parents=True, exist_ok=True)

DOMAINS = [
    'fetch_push', 'fetch_slide', 'ogbench_single', 'ogbench_double',
    'pusht', 'cw_pushing', 'cw_picking', 'cw_stacking2',
]
DOM_SHORT = ['FPush', 'FSlide', 'OGB-1', 'OGB-2', 'PushT', 'CW-Push', 'CW-Pick', 'CW-Stk2']

plt.rcParams.update({
    'font.size': 9.2,
    'axes.titlesize': 10.6,
    'axes.labelsize': 9.5,
    'legend.fontsize': 7.4,
    'figure.dpi': 160,
    'axes.spines.top': False,
    'axes.spines.right': False,
})


def fig8_p3_all8_and_p1_ablations():
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 4.9), gridspec_kw={'width_ratios': [1.45, 1.0]})

    # Left: Protocol 3 Frozen WM-Swap ALL 8 Domains across ALL 5 canonical families + 20k + Prior + Hold
    cw3 = json.loads((RES / 'p3_acmpc_frozen_wm_swap_b1_canon_cw3__phitb_0p15_n32_off6000_on0_s6501.json').read_text())['per_domain']
    b1_nat = [90.6, 18.8, 68.8, 93.8, 61.5] + [cw3[d]['official_native_primary_score'] * 100.0 for d in DOMAINS[5:]]
    b1_nat.append(float(np.mean(b1_nat)))

    def _load_p3_nat(fn):
        d = json.loads((RES / fn).read_text())
        vals = [d['per_domain'][dom]['official_native_primary_score'] * 100.0 for dom in DOMAINS]
        vals.append(d['summary']['official_native_primary_score'] * 100.0)
        return vals

    p3_series = [
        ('WhatIf-B1 (5k, 1x)', b1_nat, '#1f77b4'),
        ('CF-JEPA 20k (8x)', _load_p3_nat('p3_acmpc_frozen_wm_swap_cf_jepa_canon_20k_full__phitb_0p15_n32_off6000_on0_s6501.json'), '#ff7f0e'),
        ('LeWM Canon (5k)', _load_p3_nat('p3_acmpc_frozen_wm_swap_lewm_canon_full__phitb_0p15_n32_off6000_on0_s6501.json'), '#2ca02c'),
        ('CF-JEPA 5k (1x)', _load_p3_nat('p3_acmpc_frozen_wm_swap_cf_jepa_canon_full__phitb_0p15_n32_off6000_on0_s6501.json'), '#ffb347'),
        ('Fork-JEPA Canon (5k)', _load_p3_nat('p3_acmpc_frozen_wm_swap_fork_jepa_canon_full__phitb_0p15_n32_off6000_on0_s6501.json'), '#d62728'),
        ('Offline Prior Only', _load_p3_nat('p3_acmpc_frozen_wm_swap_prior_only_full_n32_off6000_on0_s6501.json'), '#9467bd'),
        ('Brake Hold A^0', _load_p3_nat('p3_acmpc_frozen_wm_swap_semantic_hold_a0_full_n32_off6000_on0_s6501.json'), '#7f7f7f'),
    ]
    x = np.arange(len(DOMAINS) + 1)
    w = 0.115
    for i, (lbl, vals, col) in enumerate(p3_series):
        offset = (i - (len(p3_series) - 1) / 2.0) * w
        bars = axes[0].bar(x + offset, vals, width=w, color=col, edgecolor='black', linewidth=0.3, label=lbl)
        if i == 0:
            for b_bar, v in zip(bars, vals):
                axes[0].text(b_bar.get_x() + b_bar.get_width() / 2, v + 1.4, f'{v:.1f}',
                             ha='center', va='bottom', fontsize=6.9, fontweight='bold', color='#0b559f')
    axes[0].axvline(len(DOMAINS) - 0.5, color='gray', linestyle='--', linewidth=0.8, alpha=0.6)
    axes[0].set_title('Protocol 3 Frozen WM-Swap (ALL 8 Doms, n=32, phitb=0.15, 0 Online Steps)')
    axes[0].set_ylabel('Official Native Primary Score (%)')
    axes[0].set_ylim(0, 108)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(DOM_SHORT + ['8-Dom\nMean'], fontsize=8.3)
    axes[0].grid(axis='y', alpha=0.25)
    axes[0].legend(loc='upper right', frameon=False, ncol=2)

    # Right: Protocol 1 Mechanism & Causal Ablation Ladder (Early & Strict %)
    d_full = json.loads((RES / 'p1_acmpc_b1_canon_full_ep50_s6501.json').read_text())
    d_nosh = json.loads((RES / 'p1_acmpc_b1_canon_full__nosh_ep50_s6501.json').read_text())
    d_z0 = json.loads((RES / 'p1_acmpc_b1_canon_full__z0con_ep50_s6501.json').read_text())
    d_nocwcs = json.loads((RES / 'p1_acmpc_b1_canon_full__nocwcs_ep50_s6501.json').read_text())
    d_nodel = json.loads((RES / 'p1_acmpc_b1_canon_full__nocwcs__nodelta_ep50_s6501.json').read_text())
    d_cf20 = json.loads((RES / 'p1_acmpc_cf_jepa_canon_20k_full_ep50_s6501.json').read_text())
    d_hold = json.loads((RES / 'p1_acmpc_semantic_hold_a0_full_ep50_s6501.json').read_text())

    # Compute matched 4-domain abs4 & 3-domain CW means for codec ablations
    abs4 = ['pusht', 'cw_pushing', 'cw_picking', 'cw_stacking2']
    cw3_d = ['cw_pushing', 'cw_picking', 'cw_stacking2']
    full_abs4_e = np.mean([d_full['per_domain'][k]['early_stop_subgoal_success'] * 100 for k in abs4])
    full_abs4_s = np.mean([d_full['per_domain'][k]['strict_final_subgoal_success'] * 100 for k in abs4])
    full_cw3_e = np.mean([d_full['per_domain'][k]['early_stop_subgoal_success'] * 100 for k in cw3_d])
    full_cw3_s = np.mean([d_full['per_domain'][k]['strict_final_subgoal_success'] * 100 for k in cw3_d])

    rows = [
        ('B1 Full (8-Dom)', d_full['summary']['early_stop_subgoal_success'] * 100, d_full['summary']['strict_final_subgoal_success'] * 100),
        ('B1 No Shrink-H (8-Dom)', d_nosh['summary']['early_stop_subgoal_success'] * 100, d_nosh['summary']['strict_final_subgoal_success'] * 100),
        ('CF-JEPA 20k 8x (8-Dom)', d_cf20['summary']['early_stop_subgoal_success'] * 100, d_cf20['summary']['strict_final_subgoal_success'] * 100),
        ('B1 Zero-Contact (8-Dom)', d_z0['summary']['early_stop_subgoal_success'] * 100, d_z0['summary']['strict_final_subgoal_success'] * 100),
        ('Brake Hold A^0 (8-Dom)', d_hold['summary']['early_stop_subgoal_success'] * 100, d_hold['summary']['strict_final_subgoal_success'] * 100),
        ('B1 Full (CW3 matched)', full_cw3_e, full_cw3_s),
        ('B1 No CW-CS (CW3)', d_nocwcs['summary']['early_stop_subgoal_success'] * 100, d_nocwcs['summary']['strict_final_subgoal_success'] * 100),
        ('B1 Full (Abs4 matched)', full_abs4_e, full_abs4_s),
        ('B1 No CW-CS/Delta (Abs4)', d_nodel['summary']['early_stop_subgoal_success'] * 100, d_nodel['summary']['strict_final_subgoal_success'] * 100),
    ]
    y = np.arange(len(rows))
    h = 0.36
    be = axes[1].barh(y - h / 2, [r[1] for r in rows], height=h, color='#6baed6', edgecolor='black', linewidth=0.35, label='EarlyStop Success (%)')
    bs = axes[1].barh(y + h / 2, [r[2] for r in rows], height=h, color='#1f77b4', edgecolor='black', linewidth=0.35, label='StrictFinal Success (%)')
    for b_bar, r in zip(bs, rows):
        axes[1].text(r[2] + 0.9, b_bar.get_y() + b_bar.get_height() / 2, f'{r[2]:.1f}%', va='center', fontsize=7.2, fontweight='bold', color='#0b559f')
    axes[1].axhline(4.5, color='gray', linestyle='--', linewidth=0.8, alpha=0.6)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([r[0] for r in rows], fontsize=8.0)
    axes[1].invert_yaxis()
    axes[1].set_xlabel('Subgoal Reaching Success (%) — 50 eps/dom')
    axes[1].set_xlim(0, 78)
    axes[1].set_title('Protocol 1 AC-MPC Causal & Mechanism Ablations')
    axes[1].grid(axis='x', alpha=0.25)
    axes[1].legend(loc='lower right', frameon=False, fontsize=7.6)

    plt.tight_layout()
    out_p = ASSETS / '65f-fig8-p3-all8-all-families-and-p1-ablations.png'
    plt.savefig(out_p)
    plt.close(fig)
    print('SAVED', out_p)


if __name__ == '__main__':
    fig8_p3_all8_and_p1_ablations()
