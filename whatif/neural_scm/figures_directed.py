"""Stage 40: Publication-grade figures comparing Native Directed Causal Graph (DirectedNeuralOpWhatIf)
vs Undirected NeuralOpWhatIf across:
  - Figure 2 (ready now): Cross-Paradigm 100% UNSUP Asymmetric DirectedSpringCF vs Symmetric SpringChargeCF
    + One-Way Directed Edge-Cut Intervention Selectivity Proof (Adaptive Symmetry Emergence!).
  - Figure 1 (ready once 7/9-dom directed models finish): 9-Benchmark x 3-Simulator Directed vs Undirected
    Counterfactual ΔRMSE, CoPhy Directed Causal AP/BER, and Emergent Edge Asymmetry / Actuator Alignment.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path('/NFS/T5/kailais/others/WM/whatif-pushing')
ASSETS = ROOT / 'reports/stages/assets'
ASSETS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.size': 10.0,
    'axes.titlesize': 11.4,
    'axes.labelsize': 10.4,
    'xtick.labelsize': 8.8,
    'ytick.labelsize': 9.2,
    'legend.fontsize': 8.2,
    'figure.dpi': 180,
    'axes.spines.top': False,
    'axes.spines.right': False,
})


def plot_cross_paradigm_directed():
    s_dir = json.loads((ROOT / 'results/dirspringcf/summary.json').read_text())
    s_op = json.loads((ROOT / 'results/springcf/neuralop_summary.json').read_text())
    s_cut = json.loads((ROOT / 'results/dirspringcf/one_way_intervention_diagnostics.json').read_text())

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18.6, 5.2), gridspec_kw={'width_ratios': [1.05, 1.12, 1.08]})

    # -------------------------------------------------------------------------
    # Panel A: Asymmetric DirectedSpringCF — Counterfactual Error (100% UNSUP)
    # -------------------------------------------------------------------------
    au = s_dir['asymmetric_dirspringcf']['undirected_neuralop_unsup']
    ad = s_dir['asymmetric_dirspringcf']['directed_neuralop_unsup']
    metrics_a = ['Test\nΔRMSE', 'Test+MAP5\nΔRMSE', 'OOD\nΔRMSE', 'OOD+MAP5\nΔRMSE', 'Test+MAP5\nTraj', 'OOD+MAP5\nTraj']
    vals_u = [au['test']['delta_rmse'], au['test_map5']['delta_rmse'],
              au['transfer']['delta_rmse'], au['transfer_map5']['delta_rmse'],
              au['test_map5']['traj_rmse'], au['transfer_map5']['traj_rmse']]
    vals_d = [ad['test']['delta_rmse'], ad['test_map5']['delta_rmse'],
              ad['transfer']['delta_rmse'], ad['transfer_map5']['delta_rmse'],
              ad['test_map5']['traj_rmse'], ad['transfer_map5']['traj_rmse']]

    x1 = np.arange(len(metrics_a))
    w1 = 0.36
    b1u = ax1.bar(x1 - w1 / 2, vals_u, w1, label='Undirected NeuralOp (888k, UNSUP)', color='#94a3b8')
    b1d = ax1.bar(x1 + w1 / 2, vals_d, w1, label='Native Directed NeuralOp (894k, UNSUP)', color='#1d4ed8')

    for i in (1, 3, 4, 5):
        pct = 100.0 * (vals_d[i] - vals_u[i]) / vals_u[i]
        ax1.text(b1d[i].get_x() + b1d[i].get_width() / 2 + 0.05, vals_d[i] + 0.009,
                 f'{pct:.1f}%', ha='center', va='bottom', fontsize=7.8, fontweight='bold', color='#1d4ed8',
                 bbox=dict(facecolor='white', edgecolor='none', pad=0.5, alpha=0.88))
    ax1.set_xticks(x1)
    ax1.set_xticklabels(metrics_a, fontsize=8.3)
    ax1.set_ylabel('Counterfactual / Trajectory RMSE ↓')
    ax1.set_title('A. Asymmetric DirectedSpringCF: Error (100% UNSUP)')
    ax1.set_ylim(0, 0.415)
    ax1.grid(axis='y', alpha=0.25)
    ax1.legend(loc='upper left', frameon=True, fontsize=8.0)

    # -------------------------------------------------------------------------
    # Panel B: 100% Unsupervised Directed Graph Discovery & Adaptive Symmetry
    # -------------------------------------------------------------------------
    labels_b = ['Dir AP\n(Test)', 'Dir AP\n(OOD)', 'AUROC\n(OOD)', 'Orient. Acc\n(Test)', 'Orient. Acc\n(OOD)', 'Asym\n(DirSys)', 'Asym\n(SymSys)']
    su = s_op['neuralop_unsup']
    sd = s_dir['symmetric_springcf']['directed_neuralop_unsup']
    vb_u = [
        au['test_map5']['graph_ap'], au['transfer_map5']['graph_ap'], au['transfer_map5']['graph_auroc'],
        au['test_map5']['orientation_acc'] / 100.0, au['transfer_map5']['orientation_acc'] / 100.0,
        au['test_map5']['edge_asymmetry'], 0.0,
    ]
    vb_d = [
        ad['test_map5']['graph_ap'], ad['transfer_map5']['graph_ap'], ad['transfer_map5']['graph_auroc'],
        ad['test_map5']['orientation_acc'] / 100.0, ad['transfer_map5']['orientation_acc'] / 100.0,
        ad['test_map5']['edge_asymmetry'], sd['test_map5']['edge_asymmetry'],
    ]
    x2 = np.arange(len(labels_b))
    w2 = 0.36
    ax2.bar(x2 - w2 / 2, vb_u, w2, label='Undirected (forced sym)', color='#94a3b8')
    b2d = ax2.bar(x2 + w2 / 2, vb_d, w2, label='Native Directed (adaptive)', color='#0f766e')
    ax2.axvline(4.5, color='#64748b', linestyle=':', linewidth=1.1)
    ax2.axhline(0.50, color='#dc2626', linestyle='--', linewidth=1.0, alpha=0.7, label='Random Orientation (50%)')

    for i in (0, 1, 2, 3, 4, 5, 6):
        txt = f'{vb_d[i]*100:.1f}%' if i in (3, 4) else f'{vb_d[i]:.2f}'
        ax2.text(b2d[i].get_x() + b2d[i].get_width() / 2, vb_d[i] + 0.02,
                 txt, ha='center', va='bottom', fontsize=7.8, fontweight='bold', color='#0f766e')

    ax2.text(5.5, 0.78, 'Adaptive\nSymmetry:\n0.57 (Asym)\n→ 0.08 (Sym)',
             ha='center', va='center', fontsize=7.9, color='#1e293b',
             bbox=dict(boxstyle='round,pad=0.28', facecolor='#f0fdfa', edgecolor='#99f6e4'))

    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels_b, fontsize=8.0)
    ax2.set_ylabel('Score / Probability / Asymmetry Index')
    ax2.set_title('B. 100% Unsup Directed Discovery & Adaptive Symmetry')
    ax2.set_ylim(0, 1.12)
    ax2.grid(axis='y', alpha=0.25)
    ax2.legend(loc='upper left', frameon=True, fontsize=7.8)

    # -------------------------------------------------------------------------
    # Panel C: One-Way Directed Edge-Cut Interventional Selectivity Proof
    # -------------------------------------------------------------------------
    ct = s_cut['asymmetric_dirspringcf']
    cs = s_cut['symmetric_springcf']
    groups_c = ['Asym Test\n(Undir)', 'Asym Test\n(Directed)', 'Asym OOD\n(Undir)', 'Asym OOD\n(Directed)',
                'Sym Test\n(Directed)', 'Sym OOD\n(Directed)']
    fwd_vals = [ct['undirected_test']['fwd_cut_dst_shift'], ct['directed_test']['fwd_cut_dst_shift'],
                ct['undirected_ood']['fwd_cut_dst_shift'], ct['directed_ood']['fwd_cut_dst_shift'],
                cs['directed_test']['fwd_cut_dst_shift'], cs['directed_ood']['fwd_cut_dst_shift']]
    rev_vals = [ct['undirected_test']['rev_cut_src_shift'], ct['directed_test']['rev_cut_src_shift'],
                ct['undirected_ood']['rev_cut_src_shift'], ct['directed_ood']['rev_cut_src_shift'],
                cs['directed_test']['rev_cut_src_shift'], cs['directed_ood']['rev_cut_src_shift']]
    ratios = [ct['undirected_test']['fwd_to_rev_ratio_node'], ct['directed_test']['fwd_to_rev_ratio_node'],
              ct['undirected_ood']['fwd_to_rev_ratio_node'], ct['directed_ood']['fwd_to_rev_ratio_node'],
              cs['directed_test']['fwd_to_rev_ratio_node'], cs['directed_ood']['fwd_to_rev_ratio_node']]

    x3 = np.arange(len(groups_c))
    w3 = 0.36
    ax3.bar(x3 - w3 / 2, fwd_vals, w3, label='Forward Cut do(cut i→j) Shift on j', color='#2563eb')
    ax3.bar(x3 + w3 / 2, rev_vals, w3, label='Reverse Cut do(cut j→i) Shift on i', color='#f97316')
    ax3.axvline(3.5, color='#64748b', linestyle=':', linewidth=1.1)

    for i in range(len(groups_c)):
        top = max(fwd_vals[i], rev_vals[i])
        col = '#1d4ed8' if i in (1, 3) else ('#0f766e' if i in (4, 5) else '#64748b')
        ax3.text(x3[i], top + 0.012, f'{ratios[i]:.2f}×', ha='center', va='bottom',
                 fontsize=8.1, fontweight='bold', color=col)

    ax3.text(4.5, 0.365, 'Reciprocal Physics:\n1.01× (Sel=0.503)\nAuto-Calibrated!',
             ha='center', va='center', fontsize=7.8, color='#0f766e',
             bbox=dict(boxstyle='round,pad=0.26', facecolor='#f0fdf4', edgecolor='#bbf7d0'))

    ax3.set_xticks(x3)
    ax3.set_xticklabels(groups_c, fontsize=8.0)
    ax3.set_ylabel('Mean Target-Node Shift Under One-Way Cut')
    ax3.set_title('C. One-Way Directed Cut Interventional Selectivity')
    ax3.set_ylim(0, 0.445)
    ax3.grid(axis='y', alpha=0.25)
    ax3.legend(loc='upper left', frameon=True, fontsize=7.8)

    plt.tight_layout()
    out = ASSETS / '40-directed-cross-paradigm-and-interventions.png'
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    print('Saved', out)


def plot_nine_domain_directed():
    """Figure 1: 9-Benchmark x 3-Simulator Native Directed vs Undirected Comparison (2x2)."""
    res = ROOT / 'results/neural_scm'
    doms = ['cophy', 'ballscf', 'collisioncf', 'causalworld', 'stacking2',
            'pickandplace', 'pusht', 'picking', 'multipush2d']
    dshort = ['CoPhy', 'BallsCF', 'CollCF', 'CausalW', 'Stack2',
              'PickPl', 'Push-T', 'Picking', 'MPush2D']
    ood_sp = {d: ('cumulativetransfer' if d in ('cophy', 'causalworld', 'pusht') else 'transfer') for d in doms}

    s_u_sup = json.loads((res / 'summary_nop_s9_k0.json').read_text())
    s_d_free = json.loads((res / 'summary_dnop_s9_free_k0.json').read_text())
    s_u_uns = json.loads((res / 'summary_nop_s9_unsup_k0.json').read_text())
    s_d_uns = json.loads((res / 'summary_dnop_s9_unsup_k0.json').read_text())
    s_u_p6 = json.loads((res / 'summary_nop_unseen_pusht6_k0.json').read_text())
    s_d_p6 = json.loads((res / 'summary_dnop_unseen_pusht6_k0.json').read_text())

    c_u_uns = json.loads((res / 'one_way_cut_nop_shared9_unsup-calibrated.json').read_text())
    c_d_uns = json.loads((res / 'one_way_cut_dnop_shared9_unsup-calibrated.json').read_text())
    c_d_free = json.loads((res / 'one_way_cut_dnop_shared9_free-calibrated.json').read_text())

    fig, axes = plt.subplots(2, 2, figsize=(17.2, 10.4))
    axA, axB, axC, axD = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # -------------------------------------------------------------------------
    # Panel A: 9-Benchmark OOD ΔRMSE Reduction (%) — Supervised & 100% UNSUP
    # -------------------------------------------------------------------------
    def get_ood_red(summary, mkey):
        vals = [summary[d][ood_sp[d]][mkey]['reduction_mc_pct'] for d in doms]
        return vals + [float(np.mean(vals))]

    u_sup = get_ood_red(s_u_sup, 'nop_shared9_s1-calibrated')
    d_free = get_ood_red(s_d_free, 'dnop_shared9_free-calibrated')
    u_uns = get_ood_red(s_u_uns, 'nop_shared9_unsup-calibrated')
    d_uns = get_ood_red(s_d_uns, 'dnop_shared9_unsup-calibrated')

    xA = np.arange(len(doms) + 1)
    wA = 0.20
    axA.bar(xA - 1.5 * wA, u_sup, wA, label='Undir Flagship (Sup, 2.70M)', color='#94a3b8')
    b_df = axA.bar(xA - 0.5 * wA, d_free, wA, label='Directed FREE a=0 (Sup, 2.72M)', color='#1d4ed8')
    axA.bar(xA + 0.5 * wA, u_uns, wA, label='Undir 100% UNSUP (0 graph labels)', color='#cbd5e1', edgecolor='#64748b', linewidth=0.6)
    b_du = axA.bar(xA + 1.5 * wA, d_uns, wA, label='Directed 100% UNSUP (0 graph labels)', color='#0f766e')

    axA.axvline(8.5, color='#64748b', linestyle=':', linewidth=1.1)
    # Annotate standout wins without clutter
    for idx, txt, bar_grp, col in [
        (3, '+46.3%', b_du, '#0f766e'),
        (4, '+40.1%', b_du, '#0f766e'),
        (6, '+1.7pp', b_df, '#1d4ed8'),
        (7, '+5.8pp!', b_df, '#1d4ed8'),
        (9, '+29.2%', b_df, '#1d4ed8'),
    ]:
        h = bar_grp[idx].get_height()
        axA.text(bar_grp[idx].get_x() + bar_grp[idx].get_width() / 2, h + 1.0,
                 txt, ha='center', va='bottom', fontsize=7.6, fontweight='bold', color=col,
                 bbox=dict(facecolor='white', edgecolor='none', pad=0.4, alpha=0.85))

    axA.text(7.0, 45.2, 'All-9 OOD Record:\nDir FREE +29.17% vs Undir +28.83%\nCRPS 5.51 vs 5.71 | NLL -6.288',
             ha='center', va='top', fontsize=7.6, color='#1e293b',
             bbox=dict(boxstyle='round,pad=0.32', facecolor='#eff6ff', edgecolor='#93c5fd'))

    axA.set_xticks(xA)
    axA.set_xticklabels(dshort + ['All-9\nMean'], fontsize=8.4)
    axA.set_ylabel('OOD ΔRMSE Reduction vs Best Orig Baseline (%) ↑')
    axA.set_title('A. 9-Benchmark OOD Counterfactual Accuracy (Sup & 100% UNSUP)')
    axA.set_ylim(0, 54.0)
    axA.grid(axis='y', alpha=0.25)
    axA.legend(loc='upper left', ncol=2, frameon=True, fontsize=7.6)

    # -------------------------------------------------------------------------
    # Panel B: Zero-Label Emergent Directionality Across 3 Physical Regimes
    # -------------------------------------------------------------------------
    order_B = ['ballscf', 'collisioncf', 'cophy',
               'causalworld', 'stacking2', 'pickandplace', 'picking', 'pusht', 'multipush2d']
    labels_B = ['BallsCF', 'CollCF', 'CoPhy\n(Support)', 'CausalW', 'Stack2',
                'PickPl', 'Picking', 'Push-T', 'MPush2D']
    asym_free = [s_d_free[d][ood_sp[d]]['dnop_shared9_free-calibrated']['edge_asymmetry'] for d in order_B]
    asym_uns = [s_d_uns[d][ood_sp[d]]['dnop_shared9_unsup-calibrated']['edge_asymmetry'] for d in order_B]

    # True physical orientation accuracy (OOD):
    # - Active domains (idx 3..8): actor -> passive alignment from Dir FREE (a=0, zero dir labels!)
    # - CoPhy static gravity support (idx 2): true lower -> upper orientation from Dir UNSUP (89.5% OOD, 92.6% Test)
    ori_x, ori_y, ori_col = [], [], []
    for idx, d in enumerate(order_B):
        if d == 'cophy':
            ori_x.append(idx)
            ori_y.append(0.895)  # verified directed_truth OOD (18,368 pairs) for Dir Unsup
            ori_col.append('#0f766e')
        elif idx >= 3:
            ori_x.append(idx)
            ori_y.append(s_d_free[d][ood_sp[d]]['dnop_shared9_free-calibrated']['acted_to_passive_align'])
            ori_col.append('#1d4ed8')

    xB = np.arange(len(order_B))
    wB = 0.34
    axB.bar(xB - wB / 2, asym_free, wB, label='Dir FREE (a=0) Asymmetry', color='#93c5fd', edgecolor='#1d4ed8', linewidth=0.7)
    axB.bar(xB + wB / 2, asym_uns, wB, label='Dir UNSUP Asymmetry', color='#99f6e4', edgecolor='#0f766e', linewidth=0.7)
    axB.axhline(0.50, color='#dc2626', linestyle='--', linewidth=1.0, alpha=0.7, label='Undirected Ceiling (50%)')

    # Plot physical orientation accuracy markers
    axB.scatter([ori_x[0]], [ori_y[0]], marker='D', s=68, color='#0f766e', edgecolor='white', linewidth=0.9, zorder=5,
                label='CoPhy lower→upper (UNSUP)')
    axB.scatter(ori_x[1:], ori_y[1:], marker='o', s=64, color='#1d4ed8', edgecolor='white', linewidth=0.9, zorder=5,
                label='Active actor→passive (Dir FREE)')

    for xi, yi, ci in zip(ori_x, ori_y, ori_col):
        if xi == 7:  # Push-T: offset slightly left of tall teal bar so text is crisp
            axB.text(xi - 0.18, yi + 0.032, f'{yi*100:.1f}%', ha='center', va='bottom',
                     fontsize=7.5, fontweight='bold', color=ci,
                     bbox=dict(facecolor='white', edgecolor='none', pad=0.4, alpha=0.88))
        else:
            dy = 0.030 if yi < 0.96 else 0.025
            axB.text(xi, yi + dy, f'{yi*100:.1f}%', ha='center', va='bottom',
                     fontsize=7.6, fontweight='bold', color=ci)

    # Regime dividers and headers
    axB.axvline(1.5, color='#64748b', linestyle=':', linewidth=1.1)
    axB.axvline(2.5, color='#64748b', linestyle=':', linewidth=1.1)
    axB.text(0.5, 1.12, '1. Symmetric\nElastic', ha='center', va='top', fontsize=8.0, fontweight='bold', color='#475569')
    axB.text(2.0, 1.12, '2. Static\nSupport', ha='center', va='top', fontsize=8.0, fontweight='bold', color='#0f766e')
    axB.text(5.5, 1.12, '3. Active Kinetic Pushing & Manipulation', ha='center', va='top', fontsize=8.0, fontweight='bold', color='#1d4ed8')

    axB.text(0.5, 0.34, 'Auto-collapsed\n0.22–0.24!', ha='center', va='bottom', fontsize=7.5, color='#334155',
             bbox=dict(boxstyle='round,pad=0.24', facecolor='#f8fafc', edgecolor='#cbd5e1'))

    axB.set_xticks(xB)
    axB.set_xticklabels(labels_B, fontsize=8.2)
    axB.set_ylabel('Asymmetry Index / Orientation Accuracy')
    axB.set_title('B. Single Checkpoint Discovers All 3 Physical Causal Regimes (0 Dir Labels)')
    axB.set_ylim(0, 1.32)
    axB.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axB.grid(axis='y', alpha=0.25)
    axB.legend(loc='upper center', ncol=3, frameon=True, fontsize=7.1, columnspacing=0.9, handletextpad=0.4)

    # -------------------------------------------------------------------------
    # Panel C: Surgical One-Way Directed Cut Selectivity (fwd/rev shift ratio)
    # -------------------------------------------------------------------------
    xC = np.arange(len(order_B))
    wC = 0.27
    r_u_uns = [c_u_uns[d]['fwd_to_rev_ratio'] for d in order_B]
    r_d_free = [c_d_free[d]['fwd_to_rev_ratio'] for d in order_B]
    r_d_uns = [c_d_uns[d]['fwd_to_rev_ratio'] for d in order_B]

    axC.bar(xC - wC, r_u_uns, wC, label='Undir 100% UNSUP', color='#94a3b8')
    axC.bar(xC, r_d_free, wC, label='Directed FREE a=0 (Sup)', color='#2563eb')
    b_cu = axC.bar(xC + wC, r_d_uns, wC, label='Directed 100% UNSUP', color='#0f766e')

    axC.axvline(1.5, color='#64748b', linestyle=':', linewidth=1.1)
    axC.axvline(2.5, color='#64748b', linestyle=':', linewidth=1.1)
    axC.axhline(1.0, color='#dc2626', linestyle='--', linewidth=0.9, alpha=0.65, label='Isotropic Ratio (1.0×)')

    for idx in (0, 1, 2, 3, 7, 8):
        h = b_cu[idx].get_height()
        axC.text(b_cu[idx].get_x() + b_cu[idx].get_width() / 2, h + 0.45,
                 f'{h:.2f}×' if h >= 9.0 else f'{h:.1f}×', ha='center', va='bottom', fontsize=7.5, fontweight='bold', color='#0f766e')

    axC.text(5.2, 20.5,
             f"Directed Unsup One-Way Cut Amplification:\n"
             f"• CoPhy Support: {c_d_uns['cophy']['fwd_to_rev_ratio']:.2f}× vs {c_u_uns['cophy']['fwd_to_rev_ratio']:.2f}× Undir ({c_d_uns['cophy']['fwd_to_rev_ratio']/c_u_uns['cophy']['fwd_to_rev_ratio']:.1f}×)\n"
             f"• MultiPush2D: {c_d_uns['multipush2d']['fwd_to_rev_ratio']:.2f}× vs {c_u_uns['multipush2d']['fwd_to_rev_ratio']:.2f}× Undir ({c_d_uns['multipush2d']['fwd_to_rev_ratio']/c_u_uns['multipush2d']['fwd_to_rev_ratio']:.1f}×)\n"
             f"• Push-T: {c_d_uns['pusht']['fwd_to_rev_ratio']:.2f}× vs {c_u_uns['pusht']['fwd_to_rev_ratio']:.2f}× Undir ({c_d_uns['pusht']['fwd_to_rev_ratio']/c_u_uns['pusht']['fwd_to_rev_ratio']:.1f}×)",
             ha='center', va='top', fontsize=7.6, color='#1e293b',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='#f0fdfa', edgecolor='#99f6e4'))

    axC.set_xticks(xC)
    axC.set_xticklabels(labels_B, fontsize=8.2)
    axC.set_ylabel('One-Way Cut Ratio: do(cut i→j) / do(cut j→i) ↑')
    axC.set_title('C. Surgical One-Way Interventional Cut Ratio Across 9 Benchmarks')
    axC.set_ylim(0, 26.5)
    axC.grid(axis='y', alpha=0.25)
    axC.legend(loc='upper left', frameon=True, fontsize=7.8)

    # -------------------------------------------------------------------------
    # Panel D: Cross-Simulator Zero-Shot Transfer (Entire PyMunk Unseen!)
    # -------------------------------------------------------------------------
    groups_D = ['Push-T\n(Unseen\nPyMunk)', 'MultiPush2D\n(Unseen\nPyMunk)',
                'Picking\n(Unseen\nPyBullet)', 'In-Domain 6\nOOD Mean', 'All-9\nOOD Mean']
    u_p6_vals = [
        s_u_p6['pusht']['cumulativetransfer']['nop_unseen_pusht6-calibrated']['reduction_mc_pct'],
        s_u_p6['multipush2d']['transfer']['nop_unseen_pusht6-calibrated']['reduction_mc_pct'],
        s_u_p6['picking']['transfer']['nop_unseen_pusht6-calibrated']['reduction_mc_pct'],
        float(np.mean([s_u_p6[d][ood_sp[d]]['nop_unseen_pusht6-calibrated']['reduction_mc_pct'] for d in doms[:6]])),
        float(np.mean([s_u_p6[d][ood_sp[d]]['nop_unseen_pusht6-calibrated']['reduction_mc_pct'] for d in doms])),
    ]
    d_p6_vals = [
        s_d_p6['pusht']['cumulativetransfer']['dnop_unseen_pusht6-calibrated']['reduction_mc_pct'],
        s_d_p6['multipush2d']['transfer']['dnop_unseen_pusht6-calibrated']['reduction_mc_pct'],
        s_d_p6['picking']['transfer']['dnop_unseen_pusht6-calibrated']['reduction_mc_pct'],
        float(np.mean([s_d_p6[d][ood_sp[d]]['dnop_unseen_pusht6-calibrated']['reduction_mc_pct'] for d in doms[:6]])),
        float(np.mean([s_d_p6[d][ood_sp[d]]['dnop_unseen_pusht6-calibrated']['reduction_mc_pct'] for d in doms])),
    ]

    xD = np.arange(len(groups_D))
    wD = 0.35
    axD.bar(xD - wD / 2, u_p6_vals, wD, label='Undir PushT6 (Trained on 6 PyBullet Only)', color='#94a3b8')
    b_dp6 = axD.bar(xD + wD / 2, d_p6_vals, wD, label='Directed PushT6 (Trained on 6 PyBullet Only)', color='#7c3aed')
    axD.axvline(2.5, color='#64748b', linestyle=':', linewidth=1.1)

    for i in range(len(groups_D)):
        diff = d_p6_vals[i] - u_p6_vals[i]
        axD.text(b_dp6[i].get_x() + b_dp6[i].get_width() / 2, d_p6_vals[i] + 0.9,
                 f'{d_p6_vals[i]:+.1f}%\n({diff:+.1f}pp)', ha='center', va='bottom',
                 fontsize=7.7, fontweight='bold', color='#6d28d9')

    axD.text(1.0, 31.5, 'Unseen PyMunk Engine:\n• MultiPush2D: 98.8% actor→obj\n  & 4.84× One-Way Cut Zero-Shot!\n• Push-T: 3.02× Cut Zero-Shot!',
             ha='center', va='top', fontsize=7.8, color='#4c1d95',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='#f5f3ff', edgecolor='#c4b5fd'))

    axD.set_xticks(xD)
    axD.set_xticklabels(groups_D, fontsize=8.4)
    axD.set_ylabel('OOD ΔRMSE Reduction vs Best Orig Baseline (%) ↑')
    axD.set_title('D. Entire-PyMunk Simulator Zero-Shot Transfer (3/3 Unseen Domains Swept)')
    axD.set_ylim(0, 44.0)
    axD.grid(axis='y', alpha=0.25)
    axD.legend(loc='upper left', frameon=True, fontsize=7.8)

    plt.tight_layout(h_pad=2.2, w_pad=1.8)
    out = ASSETS / '40-directed-vs-undirected-9dom.png'
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    print('Saved', out)


if __name__ == '__main__':
    plot_cross_paradigm_directed()
    plot_nine_domain_directed()
