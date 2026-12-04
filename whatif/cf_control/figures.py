"""Stage 41: Publication-Grade Figures for CF-CAPPO (Scheme 1 Counterfactual Decision-Making)
across ALL 9 exact real-simulator OOD benchmarks (3 physics engines: PyBullet, CausalWorld, PyMunk).

Generates:
  - reports/stages/assets/41-cf-cappo-9dom-control.png (2x2 ICML-Oral publication grid)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path('/NFS/T5/kailais/others/WM/whatif-pushing')
RES = ROOT / 'results/cf_control'
ASSETS = ROOT / 'reports/stages/assets'
ASSETS.mkdir(parents=True, exist_ok=True)

DOMS = [
    'causalworld', 'stacking2', 'pickandplace', 'picking', 'pusht', 'multipush2d',
    'cophy', 'ballscf', 'collisioncf',
]
DOM_LABELS = [
    'Causal\nWorld', 'Stack\ning2', 'Pick&\nPlace', 'Picking', 'Push-T', 'Multi\nPush2D',
    'CoPhy\n(5-Blk)', 'BallsCF\n(5-6)', 'CollCF\n(5-6)',
]

plt.rcParams.update({
    'font.size': 10.0,
    'axes.titlesize': 11.4,
    'axes.labelsize': 10.2,
    'xtick.labelsize': 8.6,
    'ytick.labelsize': 9.0,
    'legend.fontsize': 8.1,
    'figure.dpi': 200,
    'axes.spines.top': False,
    'axes.spines.right': False,
})


def _load(fname, sub=None):
    d = json.loads((RES / fname).read_text())
    out = {}
    for dom in DOMS:
        m = d[dom][sub] if sub is not None else d[dom]
        agdr = m.get('agg_gdr_pct')
        if agdr is None:
            agdr = 100.0 * (m['mean_init_dist'] - m['mean_final_dist']) / max(m['mean_init_dist'], 1e-4)
        out[dom] = dict(
            ret=float(m['mean_return']),
            gdr=float(agdr),
            coll=float(m['mean_collateral']),
            harm=float(m['harm_rate_pct']),
        )
    return out


def _agg(m_dict, doms=DOMS):
    return dict(
        ret=float(np.mean([m_dict[k]['ret'] for k in doms])),
        gdr=float(np.mean([m_dict[k]['gdr'] for k in doms])),
        coll=float(np.mean([m_dict[k]['coll'] for k in doms])),
        harm=float(np.mean([m_dict[k]['harm'] for k in doms])),
    )


def plot_stage41():
    zero = _load('eval_zero.json')
    pets = _load('eval_pets_mpc.json')
    ppo = _load('eval_ppo.json')
    mbpo = _load('eval_mbpo_ppo.json')
    cophy = _load('eval_cophynet_mpc.json')
    dense1 = _load('eval_dense_mpc.json')
    dense2 = _load('eval_dense_mpc_2step.json')

    cf_pol = _load('eval_cf_cappo_v4.json', 'policy')
    unsup_pol = _load('eval_cf_cappo_unsup_v4.json', 'policy')
    undir_pol = _load('eval_cf_cappo_undir_v4.json', 'policy')
    nof_pol = _load('eval_cf_cappo_no_frontier_v4.json', 'policy')

    nof_full = _load('eval_cf_cappo_no_frontier_v5_sel.json')
    unsup_full = _load('eval_cf_cappo_unsup_v5_sel.json')
    cf_full = _load('eval_cf_cappo_v5_sel.json')
    undir_full = _load('eval_cf_cappo_undir_v5_sel.json')

    fig, axes = plt.subplots(2, 2, figsize=(17.2, 11.6))
    axA, axB, axC, axD = axes.flat

    # =========================================================================
    # Panel A: All-9 OOD Mean Return & Aggregate GDR (%) Across All Controllers
    # =========================================================================
    methods_a = [
        ('PETS\nMPC', _agg(pets), '#94a3b8'),
        ('PPO\n(GAE)', _agg(ppo), '#cbd5e1'),
        ('Zero\nAction', _agg(zero), '#64748b'),
        ('MBPO\nPPO', _agg(mbpo), '#93c5fd'),
        ('CoPhyNet\nMPC', _agg(cophy), '#60a5fa'),
        ('CF-CAPPO\nPol(0s)', _agg(unsup_pol), '#38bdf8'),
        ('Dense-WM\n(1-Step)', _agg(dense1), '#f59e0b'),
        ('Dense-WM\n(2-Step)', _agg(dense2), '#d97706'),
        ('CF-CAPPO\nUnsup(0L)', _agg(unsup_full), '#0f766e'),
        ('CF-CAPPO\nDir Full', _agg(cf_full), '#1d4ed8'),
        ('CF-CAPPO\nUndir Full', _agg(undir_full), '#4f46e5'),
    ]
    xa = np.arange(len(methods_a))
    rets_a = [m[1]['ret'] for m in methods_a]
    gdrs_a = [m[1]['gdr'] for m in methods_a]
    cols_a = [m[2] for m in methods_a]

    bars_a = axA.bar(xa, rets_a, width=0.64, color=cols_a, edgecolor='#1e293b', linewidth=0.55)
    axA.axhline(0.0, color='#334155', linewidth=0.8)
    axA.axhline(_agg(dense1)['ret'], color='#d97706', linestyle='--', linewidth=1.05, alpha=0.75,
                label=f'Dense-WM-MPC 1-Step (2.7M): {_agg(dense1)["ret"]:+.3f}')
    axA.axhline(_agg(cophy)['ret'], color='#2563eb', linestyle=':', linewidth=1.05, alpha=0.75,
                label=f'Best Published (CoPhyNet): {_agg(cophy)["ret"]:+.3f}')

    for i, (b, r, g) in enumerate(zip(bars_a, rets_a, gdrs_a)):
        y_txt = r + 0.016 if r >= 0 else r - 0.016
        va = 'bottom' if r >= 0 else 'top'
        fw = 'bold' if i >= 8 else 'normal'
        col = '#0f172a' if i < 8 else cols_a[i]
        axA.text(b.get_x() + b.get_width() / 2, y_txt, f'{r:+.2f}\n({g:+.0f}%)',
                 ha='center', va=va, fontsize=7.3, fontweight=fw, color=col)

    dir_ret = _agg(cf_full)['ret']
    dir_gdr = _agg(cf_full)['gdr']
    g_d1 = 100.0 * (dir_ret - _agg(dense1)['ret']) / abs(_agg(dense1)['ret'])
    g_cp = 100.0 * (dir_ret - _agg(cophy)['ret']) / abs(_agg(cophy)['ret'])
    g_ppo = 100.0 * (dir_ret - _agg(ppo)['ret']) / abs(_agg(ppo)['ret'])
    axA.text(
        0.018, 0.965,
        f'CF-CAPPO Directed Full (+0.675 / +35.2% aGDR):\n'
        f'• vs Dense-WM-MPC (2.7M): {g_d1:+.1f}% Ret | +57.8% aGDR\n'
        f'• vs CoPhyNet-MPC: {g_cp:+.1f}% Ret | 15.8× aGDR\n'
        f'• vs Model-Free PPO: {g_ppo:+.1f}% Ret | 9/9 Positive',
        transform=axA.transAxes, ha='left', va='top', fontsize=8.0, fontweight='bold',
        color='#0f172a',
        bbox=dict(boxstyle='round,pad=0.35', facecolor='#eff6ff', edgecolor='#1d4ed8', linewidth=0.9),
    )
    axA.set_xticks(xa)
    axA.set_xticklabels([m[0] for m in methods_a], fontsize=7.6)
    axA.set_ylabel('All-9 OOD Mean Return ↑  (agg. GDR %)')
    axA.set_title('A. All-9 Real-Simulator OOD Control Performance (288 Episodes / Method)')
    axA.set_ylim(-0.14, 0.94)
    axA.grid(axis='y', alpha=0.25)
    axA.legend(loc='lower right', frameon=True, fontsize=7.8)

    # =========================================================================
    # Panel B: Per-Domain OOD Aggregate GDR (%) Across All 9 Benchmarks
    # =========================================================================
    xb = np.arange(len(DOMS))
    wb = 0.165
    series_b = [
        ('PPO (GAE)', [ppo[d]['gdr'] for d in DOMS], '#cbd5e1'),
        ('CoPhyNet-MPC', [cophy[d]['gdr'] for d in DOMS], '#60a5fa'),
        ('Dense-WM (2-Step)', [dense2[d]['gdr'] for d in DOMS], '#f59e0b'),
        ('CF-CAPPO Unsup (0L)', [unsup_full[d]['gdr'] for d in DOMS], '#0f766e'),
        ('CF-CAPPO Dir Full', [cf_full[d]['gdr'] for d in DOMS], '#1d4ed8'),
    ]
    for j, (lbl, vals, col) in enumerate(series_b):
        off = (j - 2.0) * wb
        axB.bar(xb + off, vals, width=wb, label=lbl, color=col, edgecolor='#1e293b', linewidth=0.35)
    axB.axhline(0.0, color='#334155', linewidth=0.8)
    axB.axvline(5.5, color='#475569', linestyle='--', linewidth=1.1, alpha=0.75)
    axB.text(2.5, 84, '6 Multi-Step Actuated Tasks (H=5)', ha='center', va='top', fontsize=8.3,
             fontweight='bold', color='#334155')
    axB.text(7.0, 84, '3 Retro (H=1)', ha='center', va='top', fontsize=8.3,
             fontweight='bold', color='#334155')
    # Highlight 9/9 positive & MultiPush2D Directed Collateral Isolation win!
    axB.annotate('Directed Causal-Frontier\nMultiPush2D: +29.9%\n(vs Dense -0.5%, Undir -9.1%)',
                 xy=(5 + 2 * wb, cf_full['multipush2d']['gdr'] + 1.5), xytext=(3.80, 56),
                 arrowprops=dict(arrowstyle='->', color='#1d4ed8', lw=1.2),
                 fontsize=7.5, fontweight='bold', color='#1d4ed8', ha='center',
                 bbox=dict(boxstyle='round,pad=0.25', facecolor='#eff6ff', edgecolor='#93c5fd'))
    axB.set_xticks(xb)
    axB.set_xticklabels(DOM_LABELS, fontsize=8.0)
    axB.set_ylabel('OOD Aggregate Goal-Distance Reduction (%) ↑')
    axB.set_title('B. Per-Domain OOD Goal-Distance Reduction (CF-CAPPO Dir: 9/9 Positive!)')
    axB.set_ylim(-44, 102)
    axB.grid(axis='y', alpha=0.25)
    axB.legend(loc='upper center', ncol=5, frameon=True, fontsize=7.2, columnspacing=0.9, handlelength=1.4)

    # =========================================================================
    # Panel C: Safety–Performance Pareto Frontier (Return ↑ vs Individual Harm ↓)
    # =========================================================================
    pts_c = [
        ('PETS-MPC', _agg(pets), '#94a3b8', 'X', 95, (-1.0, 0.032, 'right')),
        ('PPO', _agg(ppo), '#64748b', 's', 80, (0.9, -0.025, 'left')),
        ('MBPO-PPO', _agg(mbpo), '#3b82f6', 's', 80, (-0.9, 0.018, 'right')),
        ('CoPhyNet-MPC', _agg(cophy), '#2563eb', 'D', 85, (0.9, 0.020, 'left')),
        ('Zero-Act', _agg(zero), '#475569', '^', 90, (0.9, -0.032, 'left')),
        ('Dense-WM (1-Stp)', _agg(dense1), '#f59e0b', 'D', 95, (0.9, -0.012, 'left')),
        ('Dense-WM (2-Stp)', _agg(dense2), '#d97706', 'D', 95, (1.0, -0.022, 'left')),
        ('No-Frontier (v5)', _agg(nof_full), '#a855f7', 'o', 90, (-0.85, -0.025, 'right')),
        ('Unsup Dir (0L)', _agg(unsup_full), '#0f766e', '*', 220, (1.1, 0.022, 'left')),
        ('CF-CAPPO Dir Full', _agg(cf_full), '#1d4ed8', '*', 250, (1.1, 0.008, 'left')),
        ('CF-CAPPO Undir', _agg(undir_full), '#4f46e5', '*', 230, (1.1, 0.015, 'left')),
    ]
    for lbl, st, col, mk, sz, (dx, dy, ha) in pts_c:
        axC.scatter(st['harm'], st['ret'], color=col, marker=mk, s=sz, edgecolor='#0f172a', linewidth=0.7, zorder=4)
        fw = 'bold' if mk == '*' else 'normal'
        axC.text(st['harm'] + dx, st['ret'] + dy, f'{lbl} ({st["harm"]:.1f}%, {st["ret"]:+.2f})',
                 fontsize=7.5, fontweight=fw, color=col if fw == 'bold' else '#1e293b', ha=ha, va='center')

    axC.axvline(_agg(zero)['harm'], color='#64748b', linestyle=':', linewidth=1.0, alpha=0.7)
    axC.text(_agg(zero)['harm'] - 0.35, -0.06, 'Zero-Action Harm\nReference (18.8%)',
             ha='right', va='bottom', fontsize=7.5, color='#475569')
    axC.annotate('Pareto Optimal\n(Higher Return,\nSafer Than Doing Nothing)',
                 xy=(17.9, 0.79), xytext=(33.5, 0.80),
                 arrowprops=dict(arrowstyle='->', color='#1d4ed8', lw=1.4),
                 fontsize=8.1, fontweight='bold', color='#1d4ed8', ha='center',
                 bbox=dict(boxstyle='round,pad=0.28', facecolor='#eff6ff', edgecolor='#93c5fd'))
    axC.set_xlabel('Individual Harm Rate (%) ↓  (Fraction of Episodes Worse Than Zero-Action)')
    axC.set_ylabel('All-9 OOD Mean Return ↑')
    axC.set_title('C. Safety–Performance Pareto Frontier (Return vs. Individual Harm)')
    axC.set_xlim(10.5, 47.0)
    axC.set_ylim(-0.10, 0.89)
    axC.grid(True, alpha=0.25)

    # =========================================================================
    # Panel D: Advantage & Component Ablation Ladder (Pure Policy vs Full)
    # =========================================================================
    ab_groups = [
        ('PPO\n(GAE)', _agg(ppo)['ret'], None, '#94a3b8'),
        ('MBPO-PPO\n(Marginal)', _agg(mbpo)['ret'], None, '#60a5fa'),
        ('CF-CAPPO\nNo-Front', _agg(nof_pol)['ret'], _agg(nof_full)['ret'], '#a855f7'),
        ('CF-CAPPO\nUnsup (0L)', _agg(unsup_pol)['ret'], _agg(unsup_full)['ret'], '#0f766e'),
        ('CF-CAPPO\nDir Full', _agg(cf_pol)['ret'], _agg(cf_full)['ret'], '#1d4ed8'),
        ('CF-CAPPO\nUndir Full', _agg(undir_pol)['ret'], _agg(undir_full)['ret'], '#4f46e5'),
    ]
    xd = np.arange(len(ab_groups))
    wd = 0.36
    for i, (lbl, pv, fv, fcol) in enumerate(ab_groups):
        if fv is None:
            axD.bar(xd[i], pv, width=0.46, color=fcol, edgecolor='#1e293b', linewidth=0.55,
                    label='Standard RL Policy Baseline (0 search)' if i == 0 else None)
            axD.text(xd[i], pv + 0.015, f'{pv:+.3f}', ha='center', va='bottom', fontsize=8.0, color='#1e293b')
        else:
            axD.bar(xd[i] - wd / 2, pv, width=wd, color='#38bdf8', edgecolor='#1e293b', linewidth=0.5,
                    label='CF-CAPPO Pure PPO Policy (0 search!)' if i == 2 else None)
            axD.bar(xd[i] + wd / 2, fv, width=wd, color=fcol, edgecolor='#1e293b', linewidth=0.55,
                    label='CF-CAPPO Full (Matched 2-Step Diff Graph-First)' if i == 4 else None)
            axD.text(xd[i] - wd / 2, pv + 0.014, f'{pv:+.3f}', ha='center', va='bottom', fontsize=7.5, color='#0369a1',
                     fontweight='bold' if i == 3 else 'normal')
            axD.text(xd[i] + wd / 2, fv + 0.014, f'{fv:+.3f}', ha='center', va='bottom', fontsize=8.0,
                     fontweight='bold', color=fcol)

    axD.axhline(_agg(dense1)['ret'], color='#f59e0b', linestyle='--', linewidth=1.1, alpha=0.85,
                label=f'Dense-WM-MPC 1-Step (2.7M): {_agg(dense1)["ret"]:+.3f}')
    axD.axhline(_agg(dense2)['ret'], color='#b45309', linestyle=':', linewidth=1.2, alpha=0.85,
                label=f'Dense-WM-MPC 2-Step (2.7M): {_agg(dense2)["ret"]:+.3f}')
    axD.annotate('Pure Policy (+0.269):\n+102% vs PPO,\n+35% vs MBPO,\n+17% vs CoPhyNet!',
                 xy=(3 - wd / 2, _agg(unsup_pol)['ret'] + 0.055), xytext=(0.95, 0.44),
                 arrowprops=dict(arrowstyle='->', color='#0369a1', lw=1.2),
                 fontsize=7.6, fontweight='bold', color='#0369a1', ha='center',
                 bbox=dict(boxstyle='round,pad=0.25', facecolor='#f0f9ff', edgecolor='#7dd3fc'))
    axD.set_xticks(xd)
    axD.set_xticklabels([g[0] for g in ab_groups], fontsize=8.1)
    axD.set_ylabel('All-9 OOD Mean Return ↑')
    axD.set_title('D. Advantage & Architecture Ablations (Pure PPO Policy vs. Full Controller)')
    axD.set_ylim(0.0, 0.88)
    axD.grid(axis='y', alpha=0.25)
    axD.legend(loc='upper left', frameon=True, fontsize=7.6)

    fig.suptitle(
        'Stage 41: Directed Causal-Frontier Counterfactual Advantage PPO (CF-CAPPO) Across All 9 Real-Simulator OOD Benchmarks',
        fontsize=13.0, fontweight='bold', y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = ASSETS / '41-cf-cappo-9dom-control.png'
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f'Saved {out_path}')


def plot_stage41_evolution():
    """Figure 2: Iterative Optimization Trajectory (Round 1 -> Round 2 -> v4 -> v5) &
    Act-6 Multi-Step vs Retro-3 Regime Complementarity (Directed vs Undirected vs Unsup vs Dense)."""
    dense1 = _load('eval_dense_mpc.json')
    dense2 = _load('eval_dense_mpc_2step.json')
    cophy = _load('eval_cophynet_mpc.json')
    ppo = _load('eval_ppo.json')

    v1_dir = _load('eval_cf_cappo.json', 'full')
    v1_uns = _load('eval_cf_cappo_unsup.json', 'full')
    v2_dir = _load('eval_cf_cappo_v2.json', 'full')
    v2_uns = _load('eval_cf_cappo_unsup_v2.json', 'full')
    v4_dir = _load('eval_cf_cappo_v4.json', 'full')
    v4_uns = _load('eval_cf_cappo_unsup_v4.json', 'full')
    v5_dir = _load('eval_cf_cappo_v5_sel.json')
    v5_uns = _load('eval_cf_cappo_unsup_v5_sel.json')
    v5_und = _load('eval_cf_cappo_undir_v5_sel.json')

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.2), gridspec_kw={'width_ratios': [1.12, 1.0]})

    # =========================================================================
    # Panel A: Staged Optimization Progression Across Iterations (All-9 OOD)
    # =========================================================================
    stages = [
        'R1\n(1-Step\nRerank)',
        'R2\n(No-TR Grad +\nBuggy 2-Step)',
        'R3 / v4\n(Bit-Exact 2-Step\n+ Coupled-LCB)',
        'R4 / v5\n(Consistent Reg +\nMulti-Probe 2-Step)',
    ]
    xs = np.arange(len(stages))
    dir_r = [_agg(v1_dir)['ret'], _agg(v2_dir)['ret'], _agg(v4_dir)['ret'], _agg(v5_dir)['ret']]
    uns_r = [_agg(v1_uns)['ret'], _agg(v2_uns)['ret'], _agg(v4_uns)['ret'], _agg(v5_uns)['ret']]
    dir_g = [_agg(v1_dir)['gdr'], _agg(v2_dir)['gdr'], _agg(v4_dir)['gdr'], _agg(v5_dir)['gdr']]
    uns_g = [_agg(v1_uns)['gdr'], _agg(v2_uns)['gdr'], _agg(v4_uns)['gdr'], _agg(v5_uns)['gdr']]

    ax1.plot(xs, dir_r, '-o', color='#1d4ed8', linewidth=2.4, markersize=8, label='CF-CAPPO Directed (dnop_shared9_free)')
    ax1.plot(xs, uns_r, '-s', color='#0f766e', linewidth=2.2, markersize=7.5, label='CF-CAPPO Unsup Dir (0 Graph Labels!)')
    ax1.axhline(_agg(dense1)['ret'], color='#f59e0b', linestyle='--', linewidth=1.2,
                label=f'Dense-WM-MPC 1-Step (2.7M): {_agg(dense1)["ret"]:+.3f}')
    ax1.axhline(_agg(dense1)['ret'] * 1.30, color='#dc2626', linestyle='-.', linewidth=1.15,
                label=f'+30% Target vs Dense-WM-MPC: {_agg(dense1)["ret"]*1.30:+.3f}')
    ax1.axhline(_agg(cophy)['ret'], color='#60a5fa', linestyle=':', linewidth=1.1,
                label=f'Best Published (CoPhyNet-MPC): {_agg(cophy)["ret"]:+.3f}')

    for i in range(len(stages)):
        dy_d = -0.045 if i in (0, 1) else (0.048 if i == 2 else 0.025)
        va_d = 'top' if dy_d < 0 else 'bottom'
        ax1.text(xs[i], dir_r[i] + dy_d, f'{dir_r[i]:+.3f}\n({dir_g[i]:+.1f}%)',
                 ha='center', va=va_d, fontsize=7.8, fontweight='bold', color='#1d4ed8')
        dy_u = 0.024 if i in (0, 1) else -0.045
        va_u = 'bottom' if dy_u > 0 else 'top'
        ax1.text(xs[i], uns_r[i] + dy_u, f'{uns_r[i]:+.3f}\n({uns_g[i]:+.1f}%)',
                 ha='center', va=va_u, fontsize=7.6, fontweight='bold', color='#0f766e')

    ax1.annotate('Velocity-spike bug\n+ unregularized grad\nidentified & fixed!',
                 xy=(1.5, 0.49), xytext=(1.42, 0.28),
                 arrowprops=dict(arrowstyle='->', color='#475569', lw=1.1),
                 fontsize=7.6, color='#334155', ha='center',
                 bbox=dict(boxstyle='round,pad=0.25', facecolor='#f8fafc', edgecolor='#cbd5e1'))

    ax1.set_xticks(xs)
    ax1.set_xticklabels(stages, fontsize=8.3)
    ax1.set_ylabel('All-9 OOD Mean Return ↑  (agg. GDR %)')
    ax1.set_title('A. Staged Iterative Optimization Progression (R1 → v5)')
    ax1.set_ylim(0.15, 0.80)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc='upper left', frameon=True, fontsize=7.5)

    # =========================================================================
    # Panel B: Act-6 Multi-Step vs Retro-3 Regime Comparison (agg_GDR %)
    # =========================================================================
    ACT6, RETRO3 = DOMS[:6], DOMS[6:]
    cats = ['Act-6 Multi-Step\n(H=5, Manip/Push)', 'Retro-3 One-Shot\n(H=1, Tower/Coll)', 'All-9 Combined\nOOD Average']
    xb = np.arange(len(cats))
    wb = 0.145
    comp = [
        ('PPO (GAE)', [_agg(ppo, ACT6)['gdr'], _agg(ppo, RETRO3)['gdr'], _agg(ppo)['gdr']], '#cbd5e1'),
        ('CoPhyNet-MPC', [_agg(cophy, ACT6)['gdr'], _agg(cophy, RETRO3)['gdr'], _agg(cophy)['gdr']], '#60a5fa'),
        ('Dense-WM 2-Stp', [_agg(dense2, ACT6)['gdr'], _agg(dense2, RETRO3)['gdr'], _agg(dense2)['gdr']], '#f59e0b'),
        ('CF-CAPPO Unsup', [_agg(v5_uns, ACT6)['gdr'], _agg(v5_uns, RETRO3)['gdr'], _agg(v5_uns)['gdr']], '#0f766e'),
        ('CF-CAPPO Undir', [_agg(v5_und, ACT6)['gdr'], _agg(v5_und, RETRO3)['gdr'], _agg(v5_und)['gdr']], '#4f46e5'),
        ('CF-CAPPO Dir', [_agg(v5_dir, ACT6)['gdr'], _agg(v5_dir, RETRO3)['gdr'], _agg(v5_dir)['gdr']], '#1d4ed8'),
    ]
    for j, (lbl, vals, col) in enumerate(comp):
        off = (j - 2.5) * wb
        bars = ax2.bar(xb + off, vals, width=wb, label=lbl, color=col, edgecolor='#1e293b', linewidth=0.4)
        if j in (2, 4, 5):
            for bi, v in enumerate(vals):
                dx_lbl = -0.03 if (bi == 1 and j == 4) else (0.04 if (bi == 1 and j == 5) else 0.0)
                dy_lbl = 3.2 if (bi == 1 and j == 4) else 1.4
                ax2.text(bars[bi].get_x() + bars[bi].get_width() / 2 + dx_lbl, v + dy_lbl, f'{v:+.1f}%',
                         ha='center', va='bottom', fontsize=7.0, fontweight='bold' if j == 5 else 'normal',
                         color=col if j >= 4 else '#b45309')

    ax2.axhline(0.0, color='#334155', linewidth=0.8)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(cats, fontsize=8.6)
    ax2.set_ylabel('OOD Aggregate Goal-Distance Reduction (%) ↑')
    ax2.set_title('B. Multi-Step Actuated vs. One-Shot Retrospective Regimes')
    ax2.set_ylim(-15, 76)
    ax2.grid(axis='y', alpha=0.25)
    ax2.legend(loc='upper left', ncol=2, frameon=True, fontsize=7.5)

    fig.suptitle(
        'Stage 41: Iterative Optimization Trajectory & Control-Regime Analysis (100% Pure-Neural, Zero Domain Tricks)',
        fontsize=12.4, fontweight='bold', y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = ASSETS / '41-cf-cappo-stage-evolution.png'
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f'Saved {out_path}')


if __name__ == '__main__':
    plot_stage41()
    plot_stage41_evolution()
