"""Stage 36: Publication-quality figures for the 7-Benchmark Multi-Simulator World Model Suite."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / 'reports/stages/assets'


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    s6_sum = json.loads((ROOT / 'results/suite6/summary.json').read_text())
    s6_met = json.loads((ROOT / 'results/suite6/metrics.json').read_text())
    s35_sum = json.loads((ROOT / 'results/multiconvex/summary.json').read_text())
    s34_sum = json.loads((ROOT / 'results/geometry/summary.json').read_text())
    s33_sum = json.loads((ROOT / 'results/benchmarks/summary.json').read_text())
    s33_met = json.loads((ROOT / 'results/benchmarks/metrics.json').read_text())
    s32_met = json.loads((ROOT / 'results/deltagraph/metrics.json').read_text())

    domains = ['cophy', 'ballscf', 'collisioncf', 'causalworld', 'stacking2', 'pickandplace', 'pusht']
    labels = [
        'CoPhy\nBlocktower\n(5-blk)', 'CoPhy\nBallsCF\n(5–6 balls)', 'CoPhy\nCollisionCF\n(5–6 3D)',
        'CW\nPushing\n(P2/P8)', 'CW\nStacking2\n(P2/P8)', 'CW\nPick&Place\n(P2/P11)', 'Push-T\nPlanar\n(damp=.25)'
    ]
    tr_sp = {d: ('transfer' if d in ('ballscf', 'collisioncf', 'stacking2', 'pickandplace') else 'cumulativetransfer') for d in domains}

    def orig9d_base(dom, sp):
        if dom in ('collisioncf', 'pickandplace'):
            tbl = s6_met[dom][sp]
            return min(tbl['cophynet_orig']['delta_rmse'], tbl['pets_orig']['delta_rmse'])
        tbl = s33_met[dom][sp] if dom in ('ballscf', 'stacking2') else s32_met[dom][sp]
        return min(tbl['cophynet']['delta_rmse'], tbl['pets']['delta_rmse'])

    model_key = 'mc_shared7_hop3-calibrated'

    # ================= FIGURE 1: 7-BENCHMARK FLAGSHIP SUMMARY =================
    fig, axes = plt.subplots(1, 2, figsize=(17.2, 6.3), dpi=180)

    ax = axes[0]
    x = np.arange(len(domains))
    w = 0.26
    red_test = [s6_sum[d]['test'][model_key]['reduction_pct'] for d in domains]
    red_ood = [s6_sum[d][tr_sp[d]][model_key]['reduction_pct'] for d in domains]
    red_ood_9d = [100.0 * (orig9d_base(d, tr_sp[d]) - s6_met[d][tr_sp[d]][model_key]['delta_rmse']) / orig9d_base(d, tr_sp[d]) for d in domains]

    b1 = ax.bar(x - w, red_test, w, label=f'In-Dist Test vs fair MC (mean {np.mean(red_test):+.1f}%)', color='#2563eb')
    b2 = ax.bar(x, red_ood, w, label=f'OOD Transfer vs fair MC (mean {np.mean(red_ood):+.1f}%)', color='#dc2626')
    b3 = ax.bar(x + w, red_ood_9d, w, label=f'OOD Transfer vs orig 9D (mean {np.mean(red_ood_9d):+.1f}%)', color='#f59e0b')
    ax.axhline(30.0, color='#16a34a', ls='--', lw=1.7, label='30% Target', zorder=1)
    for rect in b1:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2 - 0.03, h + 1.0, f'{h:+.1f}%',
                ha='center', va='bottom', fontsize=6.7, fontweight='bold', color='#1d4ed8',
                bbox=dict(boxstyle='round,pad=0.08', fc='white', ec='none', alpha=0.8))
    for rect in b2:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2 + 0.05, h + 1.0, f'{h:+.1f}%',
                ha='center', va='bottom', fontsize=6.7, fontweight='bold', color='#b91c1c',
                bbox=dict(boxstyle='round,pad=0.08', fc='white', ec='none', alpha=0.8))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylabel('Delta RMSE Reduction vs Better Baseline (%)', fontsize=10)
    ax.set_title('Stage 36 Flagship: Single Shared World Model Across 7 Benchmarks\n(CoPhy PyBullet, TriFinger CausalWorld, Pymunk Push-T)', fontsize=10.5, pad=44)
    ymax = max(max(red_test), max(red_ood), max(red_ood_9d)) + 11.0
    ax.set_ylim(0, ymax)
    ax.grid(axis='y', alpha=0.25)
    ax.legend(fontsize=8.0, loc='upper center', bbox_to_anchor=(0.5, 1.135), ncol=2, frameon=True)

    ax2 = axes[1]
    ap_ncii = [s6_met[d][tr_sp[d]]['ncii_mc']['graph']['contact']['ap'] for d in domains]
    ap_ours = [s6_met[d][tr_sp[d]][model_key]['graph']['contact']['ap'] for d in domains]
    b_n = ax2.bar(x - 0.18, ap_ncii, 0.34, label=f'NCII-MC (domain-specific, mean {np.mean(ap_ncii):.3f})', color='#94a3b8')
    b_o = ax2.bar(x + 0.18, ap_ours, 0.34, label=f'WhatIf Shared 7-Dom (single ckpt, mean {np.mean(ap_ours):.3f})', color='#16a34a')
    for bars in (b_n, b_o):
        for rect in bars:
            h = rect.get_height()
            ax2.text(rect.get_x() + rect.get_width() / 2, h + 0.015, f'{h:.2f}',
                     ha='center', va='bottom', fontsize=7.6, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.3)
    ax2.set_ylabel('OOD Transfer Contact Graph AP (↑)', fontsize=10)
    ax2.set_ylim(0.0, 1.09)
    ax2.set_title('Causal Contact Graph Discovery Across All 7 OOD Benchmarks\n(Single Shared Model vs 7 Separate Domain-Trained NCII Models)', fontsize=10.5, pad=44)
    ax2.grid(axis='y', alpha=0.25)
    ax2.legend(fontsize=8.2, loc='upper center', bbox_to_anchor=(0.5, 1.12), ncol=2, frameon=True)

    plt.tight_layout()
    plt.savefig(ASSETS / '36-suite7-summary.png')
    plt.close(fig)

    # ================= FIGURE 2: 4-WAY ZERO-SHOT + STAGE 30->36 EVOLUTION =================
    fig2, axes2 = plt.subplots(1, 2, figsize=(17.0, 6.2), dpi=180)

    # Panel A: 4-Way Cross-Simulator Zero-Shot Transfer vs In-Domain Baselines
    ax_z = axes2[0]
    zs_specs = [
        ('Unseen Push-T\n(Pymunk 2D\nnon-convex)',
         s35_sum['pusht']['cumulativetransfer']['mc_unseen_pusht4-calibrated']['reduction_pct'],
         s6_sum['pusht']['cumulativetransfer'][model_key]['reduction_pct'],
         s35_sum['pusht']['cumulativetransfer']['mc_unseen_pusht4-calibrated']['contact_ap']),
        ('Unseen CW\nStacking2\n(2-blk TriFinger)',
         s35_sum['stacking2']['transfer']['mc_unseen_stacking2-calibrated']['reduction_pct'],
         s6_sum['stacking2']['transfer'][model_key]['reduction_pct'],
         s35_sum['stacking2']['transfer']['mc_unseen_stacking2-calibrated']['contact_ap']),
        ('Unseen CW\nPick&Place\n(3D wall obstacle)',
         s6_sum['pickandplace']['transfer']['mc_unseen_pickandplace6-calibrated']['reduction_pct'],
         s6_sum['pickandplace']['transfer'][model_key]['reduction_pct'],
         s6_sum['pickandplace']['transfer']['mc_unseen_pickandplace6-calibrated']['contact_ap']),
        ('Unseen CoPhy\nCollisionCF\n(3D mixed shapes)',
         s6_sum['collisioncf']['transfer']['mc_shared5_hop3-calibrated']['reduction_pct'],
         s6_sum['collisioncf']['transfer'][model_key]['reduction_pct'],
         s6_sum['collisioncf']['transfer']['mc_shared5_hop3-calibrated']['contact_ap']),
    ]
    zx = np.arange(len(zs_specs))
    zw = 0.32
    zs_red = [r[1] for r in zs_specs]
    in_red = [r[2] for r in zs_specs]
    zs_ap = [r[3] for r in zs_specs]
    bz1 = ax_z.bar(zx - zw / 2, zs_red, zw, label=f'Zero-Shot WhatIf (0 target frames, mean {np.mean(zs_red):+.1f}%)', color='#7c3aed')
    bz2 = ax_z.bar(zx + zw / 2, in_red, zw, label=f'In-Domain Shared-7 WhatIf (mean {np.mean(in_red):+.1f}%)', color='#2563eb')
    ax_z.axhline(0.0, color='#334155', lw=1.2, ls=':', label='In-Domain Trained CoPhyNet-MC / PETS-MC (0%)', zorder=1)
    ax_z.axhline(30.0, color='#16a34a', lw=1.5, ls='--', label='30% Target', zorder=1)
    for i, rect in enumerate(bz1):
        h = rect.get_height()
        ax_z.text(rect.get_x() + rect.get_width() / 2, h + 0.9, f'{h:+.1f}%\n(AP {zs_ap[i]:.2f})',
                  ha='center', va='bottom', fontsize=7.5, fontweight='bold', color='#5b21b6',
                  bbox=dict(boxstyle='round,pad=0.14', fc='white', ec='none', alpha=0.88), zorder=5)
    for rect in bz2:
        h = rect.get_height()
        ax_z.text(rect.get_x() + rect.get_width() / 2, h + 0.9, f'{h:+.1f}%',
                  ha='center', va='bottom', fontsize=7.8, fontweight='bold', color='#1d4ed8',
                  bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none', alpha=0.88), zorder=5)
    ax_z.set_xticks(zx)
    ax_z.set_xticklabels([r[0] for r in zs_specs], fontsize=8.5)
    ax_z.set_ylabel('OOD Delta RMSE Reduction vs In-Domain Baseline (%)', fontsize=9.8)
    ax_z.set_ylim(0, max(max(in_red), max(zs_red)) + 14.0)
    ax_z.set_title('Zero-Shot Cross-Task & Cross-Simulator Transfer (0 Target Frames)\nBeating In-Domain Trained Baselines Across All 4 Held-Out Benchmarks', fontsize=10.2, pad=44)
    ax_z.grid(axis='y', alpha=0.25)
    ax_z.legend(fontsize=7.8, loc='upper center', bbox_to_anchor=(0.5, 1.135), ncol=2, frameon=True)

    # Panel B: Stage 30 -> Stage 36 Full Research Progression (OOD Mean Reduction %)
    ax_e = axes2[1]
    stages = ['S30\nBase', 'S31\nStab', 'S32\nDeltaG', 'S33\n5-Dom\n(9D)', 'S34\n3D SAT\n(Geo)', 'S35\nMultiCvx\n+Exo', 'S36\n7-Bench\nSuite']
    def red_9d_3dom(mkey):
        vals = []
        for d in ('cophy', 'causalworld', 'pusht'):
            tbl = s32_met[d]['cumulativetransfer']
            b = min(tbl['cophynet']['delta_rmse'], tbl['pets']['delta_rmse'])
            vals.append(100.0 * (b - tbl[mkey]['delta_rmse']) / b)
        return float(np.mean(vals))

    # Core 3-domain OOD mean (CoPhy + CW Push + Push-T) vs own protocol baseline
    core3 = [
        red_9d_3dom('continued-calibrated'),
        red_9d_3dom('inertial_hop2-calibrated'),
        red_9d_3dom('deltagraph_hop2-calibrated'),
        np.mean([s33_sum[d]['cumulativetransfer']['shared5_hop2-calibrated']['reduction_pct'] for d in ('cophy', 'causalworld', 'pusht')]),
        np.mean([s34_sum[d]['cumulativetransfer']['geo_shared5_hop3-calibrated']['reduction_pct'] for d in ('cophy', 'causalworld', 'pusht')]),
        np.mean([s35_sum[d]['cumulativetransfer']['mc_shared5_hop3-calibrated']['reduction_pct'] for d in ('cophy', 'causalworld', 'pusht')]),
        np.mean([s6_sum[d]['cumulativetransfer'][model_key]['reduction_pct'] for d in ('cophy', 'causalworld', 'pusht')]),
    ]
    # Multi-domain OOD mean (5-domain for S33-S35, 7-domain for S36)
    multi_x = [3, 4, 5, 6]
    multi_y = [
        np.mean([s33_sum[d][tr_sp[d]]['shared5_hop2-calibrated']['reduction_pct'] for d in ('cophy', 'ballscf', 'causalworld', 'stacking2', 'pusht')]),
        np.mean([s34_sum[d][tr_sp[d]]['geo_shared5_hop3-calibrated']['reduction_pct'] for d in ('cophy', 'ballscf', 'causalworld', 'stacking2', 'pusht')]),
        np.mean([s35_sum[d][tr_sp[d]]['mc_shared5_hop3-calibrated']['reduction_pct'] for d in ('cophy', 'ballscf', 'causalworld', 'stacking2', 'pusht')]),
        float(np.mean(red_ood)),
    ]
    sx = np.arange(len(stages))
    ax_e.plot(sx, core3, '-o', color='#2563eb', lw=2.3, ms=6.5, label='Core 3-Domain OOD Mean (CoPhy + CW + Push-T)')
    ax_e.plot(multi_x, multi_y, '-s', color='#dc2626', lw=2.5, ms=7.2, label='Full Multi-Benchmark OOD Mean (5-Dom → 7-Dom)')
    ax_e.axhline(30.0, color='#16a34a', lw=1.7, ls='--', label='30% OOD Target')
    for i, v in enumerate(core3):
        offset = -3.4 if (i in (3, 4, 5, 6)) else 1.4
        ax_e.text(i, v + offset, f'{v:+.1f}%', ha='center', va='bottom' if offset > 0 else 'top', fontsize=7.6, color='#1d4ed8', fontweight='bold')
    for x_i, v in zip(multi_x, multi_y):
        ax_e.text(x_i, v + 1.4, f'{v:+.1f}%', ha='center', va='bottom', fontsize=8.0, color='#b91c1c', fontweight='bold')
    ax_e.set_xticks(sx)
    ax_e.set_xticklabels(stages, fontsize=8.3)
    ax_e.set_ylabel('OOD Mean Delta RMSE Reduction (%)', fontsize=9.8)
    ax_e.set_ylim(12, max(max(multi_y), max(core3)) + 9.0)
    ax_e.set_title('Stage 30 → Stage 36 Iterative Research Progression\n(Every Stage Verified Against Same-Protocol Unmodified Baselines)', fontsize=10.2, pad=44)
    ax_e.grid(alpha=0.25)
    ax_e.legend(fontsize=8.0, loc='upper center', bbox_to_anchor=(0.5, 1.135), ncol=2, frameon=True)

    plt.tight_layout()
    plt.savefig(ASSETS / '36-zeroshot-and-evolution.png')
    plt.close(fig2)
    print('Saved Stage 36 figures to', ASSETS / '36-suite7-summary.png', 'and', ASSETS / '36-zeroshot-and-evolution.png')


if __name__ == '__main__':
    main()
