"""Generate Stage 65f Staged Report #3 figures (`65f-fig5*.png`, `65f-fig6*.png`)."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/NFS/T5/kailais/others/WM/whatif-pushing')
ASSETS = ROOT / 'reports/stages/assets'
ASSETS.mkdir(parents=True, exist_ok=True)

DOMAINS = [
    'fetch_push', 'fetch_slide', 'ogbench_single', 'ogbench_double',
    'pusht', 'cw_pushing', 'cw_picking', 'cw_stacking2',
]
DOM_SHORT = ['FPush', 'FSlide', 'OGB-1', 'OGB-2', 'PushT', 'CW-Push', 'CW-Pick', 'CW-Stk2']

plt.rcParams.update({
    'font.size': 9.5,
    'axes.titlesize': 10.8,
    'axes.labelsize': 9.8,
    'legend.fontsize': 7.8,
    'figure.dpi': 160,
    'axes.spines.top': False,
    'axes.spines.right': False,
})


def fig5_p1_and_p3_all_families():
    fig, axes = plt.subplots(1, 2, figsize=(15.2, 4.7), gridspec_kw={'width_ratios': [1.35, 1.0]})

    # Left: Protocol 1 (ALL 8 domains, Strict Final Subgoal Success %, 5 canonical families + 20k + Hold)
    p1_arms = [
        ('WhatIf-B1 (5k, 1x)', 'p1_acmpc_b1_canon_full_ep50_s6501.json', '#1f77b4'),
        ('CF-JEPA 20k (8x)', 'p1_acmpc_cf_jepa_canon_20k_full_ep50_s6501.json', '#ff7f0e'),
        ('CF-JEPA 5k (1x)', 'p1_acmpc_cf_jepa_canon_full_ep50_s6501.json', '#ffb347'),
        ('LeWM Canon (5k)', 'p1_acmpc_lewm_canon_full_ep50_s6501.json', '#2ca02c'),
        ('Fork-JEPA Canon (5k)', 'p1_acmpc_fork_jepa_canon_full_ep50_s6501.json', '#d62728'),
        ('Brake Hold A^0', 'p1_acmpc_semantic_hold_a0_full_ep50_s6501.json', '#7f7f7f'),
    ]
    x = np.arange(len(DOMAINS) + 1)
    w = 0.13
    for i, (lbl, fn, col) in enumerate(p1_arms):
        d = json.load(open(ROOT / 'results/stage65f' / fn))
        vals = [d['per_domain'][dom]['strict_final_subgoal_success'] * 100.0 for dom in DOMAINS]
        vals.append(d['summary']['strict_final_subgoal_success'] * 100.0)
        offset = (i - (len(p1_arms) - 1) / 2.0) * w
        bars = axes[0].bar(x + offset, vals, width=w, color=col, edgecolor='black', linewidth=0.35, label=lbl)
        if i == 0:
            axes[0].text(bars[-1].get_x() + bars[-1].get_width() / 2, vals[-1] + 1.5, f'{vals[-1]:.1f}%',
                         ha='center', va='bottom', fontsize=7.6, fontweight='bold', color='#0b559f')
    axes[0].axvline(len(DOMAINS) - 0.5, color='gray', linestyle='--', linewidth=0.8, alpha=0.6)
    axes[0].set_title('Protocol 1 AC-MPC (50 eps/dom): Strict Final Subgoal Success (%)')
    axes[0].set_ylabel('Strict Final Success (%)')
    axes[0].set_ylim(0, 102)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(DOM_SHORT + ['8-Dom\nMean'], fontsize=8.5)
    axes[0].grid(axis='y', alpha=0.25)
    axes[0].legend(loc='upper right', frameon=False, ncol=2)

    # Right: Protocol 3 Frozen WM-Swap (--p3-phi-tiebreak 0.15, 32 official seeds, 5 non-CW domains completed so far)
    doms5 = ['fetch_push', 'fetch_slide', 'ogbench_single', 'ogbench_double', 'pusht']
    lbls5 = ['FPush\n(Fin)', 'FSlide\n(Fin)', 'OGB-1\n(Fin)', 'OGB-2\n(Fin)', 'PushT\n(Nat)', '5-Dom\nMean']
    b1_p3 = [90.6, 18.8, 68.8, 93.8, 61.5]
    b1_p3.append(float(np.mean(b1_p3)))
    cf20_p3 = [37.5, 3.1, 0.0, 0.0, 28.8]
    cf20_p3.append(float(np.mean(cf20_p3)))
    d_cf5 = json.load(open(ROOT / 'results/stage65f/p3_acmpc_frozen_wm_swap_cf_jepa_canon_full__phitb_0p15_n32_off6000_on0_s6501.json'))
    cf5_p3 = [d_cf5['per_domain'][d]['official_native_primary_score'] * 100.0 for d in doms5]
    cf5_p3.append(float(np.mean(cf5_p3)))
    d_pr = json.load(open(ROOT / 'results/stage65f/p3_acmpc_frozen_wm_swap_prior_only_full_n32_off6000_on0_s6501.json'))
    pr_p3 = [d_pr['per_domain'][d]['official_native_primary_score'] * 100.0 for d in doms5]
    pr_p3.append(float(np.mean(pr_p3)))
    d_hd = json.load(open(ROOT / 'results/stage65f/p3_acmpc_frozen_wm_swap_semantic_hold_a0_full_n32_off6000_on0_s6501.json'))
    hd_p3 = [d_hd['per_domain'][d]['official_native_primary_score'] * 100.0 for d in doms5]
    hd_p3.append(float(np.mean(hd_p3)))

    xp = np.arange(len(lbls5))
    wp = 0.16
    p3_series = [
        ('WhatIf-B1 (5k, Frozen Swap)', b1_p3, '#1f77b4'),
        ('CF-JEPA 20k (8x, Frozen Swap)', cf20_p3, '#ff7f0e'),
        ('CF-JEPA 5k (Frozen Swap)', cf5_p3, '#ffb347'),
        ('Offline Prior Only (pi_phi)', pr_p3, '#9467bd'),
        ('Brake Hold A^0', hd_p3, '#7f7f7f'),
    ]
    for i, (lbl, vals, col) in enumerate(p3_series):
        offset = (i - (len(p3_series) - 1) / 2.0) * wp
        bars = axes[1].bar(xp + offset, vals, width=wp, color=col, edgecolor='black', linewidth=0.35, label=lbl)
        if i == 0:
            for b_bar, v in zip(bars, vals):
                axes[1].text(b_bar.get_x() + b_bar.get_width() / 2, v + 1.5, f'{v:.1f}',
                             ha='center', va='bottom', fontsize=7.2, fontweight='bold', color='#0b559f')
    axes[1].axvline(4.5, color='gray', linestyle='--', linewidth=0.8, alpha=0.6)
    axes[1].set_title('Protocol 3 Frozen WM-Swap (n=32, phitb=0.15, 0 Online Steps)')
    axes[1].set_ylabel('Official Native Primary Score (%)')
    axes[1].set_ylim(0, 108)
    axes[1].set_xticks(xp)
    axes[1].set_xticklabels(lbls5, fontsize=8.3)
    axes[1].grid(axis='y', alpha=0.25)
    axes[1].legend(loc='upper right', frameon=False, fontsize=7.4)

    plt.tight_layout()
    out_p = ASSETS / '65f-fig5-p1-and-p3-acmpc-all-families.png'
    plt.savefig(out_p)
    plt.close(fig)
    print('SAVED', out_p)


def fig6_q1_ablations_and_p2_mechanisms():
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 4.7), gridspec_kw={'width_ratios': [1.05, 1.15]})

    # Left: Completed Q1 / Q5 B1 Variants vs b1_canon on Held-Out Stage 65 Test
    u_base = json.load(open(ROOT / 'results/stage65f/unified_contact_eval_baselines_s65f.json'))['models']
    u_l4 = json.load(open(ROOT / 'results/stage65f/unified_contact_eval_b1_l4_true4loss_s65f.json'))['models']['b1_l4_true4loss']
    u_sg = json.load(open(ROOT / 'results/stage65f/unified_contact_eval_b1_single_gru_s65f.json'))['models']['b1_single_gru']
    u_nd = json.load(open(ROOT / 'results/stage65f/unified_contact_eval_b1_no_dom_emb_s65f.json'))['models']['b1_no_dom_emb']
    variants = [
        ('b1_canon\n(13-loss, 2-GRU)', u_base['b1_canon'], '#1f77b4'),
        ('b1_l4_true4loss\n(True 4-Loss)', u_l4, '#ff7f0e'),
        ('b1_single_gru\n(1-Stream GRU)', u_sg, '#2ca02c'),
        ('b1_no_dom_emb\n(No Dom Emb)', u_nd, '#9467bd'),
    ]
    m_lbls = ['H1 PE R²', 'H5 PE R²', 'Switch R²', 'EE->OBJ\nMax AP', 'EE->OBJ\nMean AP', 'OBJ<->OBJ\nMax AP']
    xm = np.arange(len(m_lbls))
    wm = 0.19
    for i, (lbl, m, col) in enumerate(variants):
        vals = [
            m['dynamics_summary']['H1']['Passive_PosEff_R2'] * 100.0,
            m['dynamics_summary']['H5']['Passive_PosEff_R2'] * 100.0,
            m['contact_switch_strata']['summary']['H1']['any_contact_switch']['pos_eff_r2'] * 100.0,
            m['contact_native_max']['summary']['H1']['ee_to_obj_ap'] * 100.0,
            m['contact_native_mean']['summary']['H1']['ee_to_obj_ap'] * 100.0,
            m['contact_native_max']['summary']['H1']['obj_obj_sym_ap'] * 100.0,
        ]
        offset = (i - (len(variants) - 1) / 2.0) * wm
        bars = axes[0].bar(xm + offset, vals, width=wm, color=col, edgecolor='black', linewidth=0.35, label=lbl.replace('\n', ' '))
        for b_bar, v in zip(bars, vals):
            axes[0].text(b_bar.get_x() + b_bar.get_width() / 2, v + 0.9, f'{v:.1f}',
                         ha='center', va='bottom', fontsize=6.4, rotation=90)
    axes[0].set_title('Q1 & Q5 B1 Independent Ablations: Held-Out Test Dynamics & Contact (%)')
    axes[0].set_ylabel('Score (% or AP x 100)')
    axes[0].set_ylim(0, 96)
    axes[0].set_xticks(xm)
    axes[0].set_xticklabels(m_lbls, fontsize=8.5)
    axes[0].grid(axis='y', alpha=0.25)
    axes[0].legend(loc='upper right', frameon=False, fontsize=7.3, ncol=2)

    # Right: Protocol 2 Complete Mechanism Ablation Ladder (All 14 Arms condensed into key mechanisms)
    p2_mech = [
        ('B1 Full (Prosp)', 'p2_acmpc_b1_canon_full_ev48_s6501.json', '#1f77b4'),
        ('B1 kappa=0', 'p2_acmpc_b1_canon_full__kap_0p0_ev48_s6501.json', '#4c94c8'),
        ('B1 neg_rms', 'p2_acmpc_b1_canon_full__sc_neg_rms_ev48_s6501.json', '#6baed6'),
        ('B1 Ret: Factual', 'p2_acmpc_b1_canon_full__ret_factual_ev48_s6501.json', '#9ecae1'),
        ('B1 Ret: Shuffled', 'p2_acmpc_b1_canon_full__ret_shuffled_feedback_ev48_s6501.json', '#c6dbef'),
        ('CF-JEPA 20k Eq.6', 'p2_acmpc_cf_jepa_canon_20k_full_ev48_s6501.json', '#ff7f0e'),
        ('CF-JEPA 20k Prosp', 'p2_acmpc_cf_jepa_canon_20k_full__cf_prospective_ev48_s6501.json', '#ffb347'),
        ('LeWM 5k', 'p2_acmpc_lewm_canon_full_ev48_s6501.json', '#2ca02c'),
        ('Fork-JEPA 5k', 'p2_acmpc_fork_jepa_canon_full_ev48_s6501.json', '#d62728'),
        ('B1 Zero-Contact', 'p2_acmpc_b1_canon_full__z0con_ev48_s6501.json', '#8c564b'),
        ('Brake Hold A^0', 'p2_acmpc_semantic_hold_a0_full_ev48_s6501.json', '#7f7f7f'),
    ]
    y = np.arange(len(p2_mech))
    h = 0.27
    nt_vals, any3_vals, t17_vals = [], [], []
    for _, fn, _ in p2_mech:
        s = json.load(open(ROOT / 'results/stage65f' / fn))['summary']
        nt_vals.append(s['oneshot_nontrivial_complete'] * 100.0)
        any3_vals.append(s['t16_any3_all'] * 100.0)
        t17_vals.append(s['t17_complete'] * 100.0)
    axes[1].barh(y - h, nt_vals, height=h, color='#1f77b4', edgecolor='black', linewidth=0.3, label='1S Non-Trivial (D>=0.2)')
    axes[1].barh(y, any3_vals, height=h, color='#ff7f0e', edgecolor='black', linewidth=0.3, label='T16 Any-of-3')
    axes[1].barh(y + h, t17_vals, height=h, color='#2ca02c', edgecolor='black', linewidth=0.3, label='T17 3-Step Zero-Shot')
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([m[0] for m in p2_mech], fontsize=8.3)
    axes[1].invert_yaxis()
    axes[1].set_xlabel('Success Rate (%) — 8-Domain Mean (384 Events/Arm)')
    axes[1].set_xlim(0, 82)
    axes[1].set_title('Protocol 2 Complete 8-Domain AC-MPC Ladder & Ablations')
    axes[1].grid(axis='x', alpha=0.25)
    axes[1].legend(loc='lower right', frameon=False, fontsize=7.6)

    plt.tight_layout()
    out_p = ASSETS / '65f-fig6-q1-q4-b1-ablations-and-p2-mechanisms.png'
    plt.savefig(out_p)
    plt.close(fig)
    print('SAVED', out_p)


if __name__ == '__main__':
    fig5_p1_and_p3_all_families()
    fig6_q1_ablations_and_p2_mechanisms()
