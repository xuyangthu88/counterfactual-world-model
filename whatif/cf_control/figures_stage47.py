"""Stage 47 Aggregator & Clean Visual Comparison Figure Generator:
Single-Factor Ablation of Graph Propagation (`lam_topo`), Harm Probability (`lam_harm`),
and Coupled Uncertainty Penalty (`b_lcb`) on top of the Simple 2-Term CF-CAPPO (`minimal_2term`).

Primary selection lens: Planning (`Fast-2S` & `Full`) + `Policy` (0-search) reference.

Generates:
  - results/cf_control/stage47_summary.json
  - reports/stages/assets/47-simple-single-factor-ablation.png
"""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from whatif.effects.collect import ROOT
from .sim_worker import ALL_CTRL_DOMAINS

OUT = ROOT / 'results/cf_control'
ASSETS = ROOT / 'reports/stages/assets'

VARIANT_FILES = [
    ('simple_base',         'eval_s46_abl_minimal_2term.json',  'Simple Base\n(Topo+Harm+LCB)'),
    ('simple_wo_topo',      'eval_s47_simple_wo_topo.json',     'w/o Graph Prop\n(Harm+LCB)'),
    ('simple_wo_harm',      'eval_s47_simple_wo_harm.json',     'w/o Harm Prob\n(Topo+LCB)'),
    ('simple_wo_lcb',       'eval_s47_simple_wo_lcb.json',      'w/o Coupled LCB\n(Topo+Harm)'),
    ('simple_wo_topo_harm', 'eval_s47_simple_wo_topo_harm.json','Only LCB\n(No Topo, No Harm)'),
    ('simple_pure_util',    'eval_s47_simple_pure_util.json',   'Pure Utility\n(None of the 3)'),
]


def _agg(raw, tier):
    return dict(
        mean_return=round(float(np.mean([raw[d][tier]['mean_return'] for d in ALL_CTRL_DOMAINS])), 4),
        agg_gdr_pct=round(float(np.mean([raw[d][tier]['agg_gdr_pct'] for d in ALL_CTRL_DOMAINS])), 2),
        harm_rate_pct=round(float(np.mean([raw[d][tier]['harm_rate_pct'] for d in ALL_CTRL_DOMAINS])), 2),
        per_domain={
            d: dict(
                ret=round(float(raw[d][tier]['mean_return']), 4),
                gdr=round(float(raw[d][tier]['agg_gdr_pct']), 2),
                harm=round(float(raw[d][tier]['harm_rate_pct']), 2),
            )
            for d in ALL_CTRL_DOMAINS
        },
    )


def compute_stage47_summary():
    out = {}
    for key, fname, _ in VARIANT_FILES:
        raw = json.loads((OUT / fname).read_text())
        tiers = ('policy', 'fast_2step', 'full')
        rec = {t: _agg(raw, t) for t in tiers}
        if 'fast_1pass' in raw[ALL_CTRL_DOMAINS[0]]:
            rec['fast_1pass'] = _agg(raw, 'fast_1pass')
        rec['total_train_min'] = round(float(np.sum([raw[d]['train_sec'] for d in ALL_CTRL_DOMAINS])) / 60.0, 1)
        out[key] = rec
    (OUT / 'stage47_summary.json').write_text(json.dumps(out, indent=2) + '\n')
    return out


def make_stage47_figure(summary):
    ASSETS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 9.8,
        'axes.titlesize': 11.2,
        'axes.titleweight': 'bold',
        'axes.labelsize': 9.5,
        'xtick.labelsize': 8.2,
        'ytick.labelsize': 8.6,
        'axes.spines.top': False,
        'axes.spines.right': False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(20.6, 6.2), gridspec_kw={'width_ratios': [1.22, 1.15, 0.98]})
    plt.subplots_adjust(left=0.052, right=0.985, top=0.83, bottom=0.20, wspace=0.25)

    keys = [k for k, _, _ in VARIANT_FILES]
    labels = [lbl for _, _, lbl in VARIANT_FILES]

    # -------------------------------------------------------------------------
    # Panel A: All-9 Return across Planning (Full & Fast-2S) + 0-Search Policy
    # -------------------------------------------------------------------------
    ax = axes[0]
    x = np.arange(len(keys))
    w = 0.25
    v_full = [summary[k]['full']['mean_return'] for k in keys]
    v_f2   = [summary[k]['fast_2step']['mean_return'] for k in keys]
    v_pol  = [summary[k]['policy']['mean_return'] for k in keys]
    h_full = [summary[k]['full']['harm_rate_pct'] for k in keys]

    ax.bar(x - w, v_pol,  width=w, color='#9ecae1', edgecolor='#333333', lw=0.45, label='Policy (0-Search ref)')
    ax.bar(x,     v_f2,   width=w, color='#31a354', edgecolor='#333333', lw=0.45, label='Fast-2S Plan (0 backprop)')
    ax.bar(x + w, v_full, width=w, color='#08519c', edgecolor='#111111', lw=0.55, label='Full Plan (Primary)')

    ax.axhline(0.0, color='#333333', lw=0.8)
    ax.axhline(v_full[0], color='#08519c', ls='--', lw=1.0, alpha=0.65)

    for xi in range(len(keys)):
        ax.text(xi + w, v_full[xi] + 0.015, f'{v_full[xi]:+.3f}\n(h={h_full[xi]:.1f}%)',
                ha='center', va='bottom', fontsize=7.0, fontweight='bold', color='#08306b')
        ax.text(xi, v_f2[xi] + 0.012, f'{v_f2[xi]:+.2f}',
                ha='center', va='bottom', fontsize=6.9, color='#005a32')

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha='right', fontsize=8.0)
    ax.set_ylim(-0.06, 0.98)
    ax.set_ylabel('All-9 Real OOD Mean Return')
    ax.set_title('A. Single-Factor Ablation on Simple 2-Term (All 9 Domains)', pad=22)
    ax.grid(axis='y', alpha=0.22, ls='--')
    ax.legend(loc='upper center', bbox_to_anchor=(0.50, 1.075), ncol=3, fontsize=7.6, frameon=False)

    # -------------------------------------------------------------------------
    # Panel B: Full Planning Breakdown on 4 Key Diagnostic Benchmarks
    # -------------------------------------------------------------------------
    ax = axes[1]
    diag_doms = [
        ('causalworld', 'CausalWorld\n(Low Coll.)'),
        ('cophy',       'CoPhy\n(Tower)'),
        ('pusht',       'Push-T\n(Non-Convex)'),
        ('multipush2d', 'MultiPush2D\n(5-Body Contact)'),
    ]
    xd = np.arange(len(diag_doms))
    bw = 0.13
    colors = ['#08519c', '#e6550d', '#3182bd', '#d62728', '#31a354', '#756bb1']
    short_names = ['Simple Base', 'w/o Graph Prop', 'w/o Harm Prob', 'w/o LCB', 'Only LCB', 'Pure Util']

    for i, (k, cname, col) in enumerate(zip(keys, short_names, colors)):
        vals = [summary[k]['full']['per_domain'][d]['ret'] for d, _ in diag_doms]
        offset = (i - 2.5) * bw
        ax.bar(xd + offset, vals, width=bw, color=col, edgecolor='white', lw=0.4, label=cname)

    ax.axhline(0.0, color='#333333', lw=0.8)
    ax.annotate('w/o LCB\ncrash (-0.28)',
                xy=(2 + 0.5 * bw, summary['simple_wo_lcb']['full']['per_domain']['pusht']['ret']),
                xytext=(1.35, -0.30),
                arrowprops=dict(arrowstyle='->', color='#b30000', lw=1.0),
                fontsize=7.3, fontweight='bold', color='#b30000', ha='center', va='center')
    ax.set_xticks(xd)
    ax.set_xticklabels([lbl for _, lbl in diag_doms], fontsize=8.4)
    ax.set_ylim(-0.42, 2.08)
    ax.set_ylabel('Full Planning OOD Mean Return')
    ax.set_title('B. Where Each Term Matters (Full Planning)', pad=12)
    ax.grid(axis='y', alpha=0.22, ls='--')
    ax.legend(loc='upper right', ncol=2, fontsize=7.4, frameon=True, facecolor='white', framealpha=0.92)

    # -------------------------------------------------------------------------
    # Panel C: Planning Safety-Efficiency Tradeoff (agg_GDR vs Harm Rate)
    # -------------------------------------------------------------------------
    ax = axes[2]
    label_pos = {
        'simple_base':         (18.60, 35.55, 'left'),
        'simple_wo_topo':      (19.65, 30.80, 'right'),
        'simple_wo_harm':      (20.70, 33.15, 'right'),
        'simple_wo_lcb':       (18.90, 29.15, 'left'),
        'simple_wo_topo_harm': (19.58, 34.75, 'left'),
        'simple_pure_util':    (20.68, 36.65, 'right'),
    }
    for i, (k, cname, col) in enumerate(zip(keys, short_names, colors)):
        g_full = summary[k]['full']['agg_gdr_pct']
        h_full = summary[k]['full']['harm_rate_pct']
        g_f2   = summary[k]['fast_2step']['agg_gdr_pct']
        h_f2   = summary[k]['fast_2step']['harm_rate_pct']
        ax.scatter(h_full, g_full, s=115, color=col, marker='o', edgecolor='#111111', lw=0.9, zorder=5)
        ax.scatter(h_f2, g_f2, s=75, color=col, marker='^', edgecolor='#333333', lw=0.7, alpha=0.82, zorder=4)
        ax.plot([h_f2, h_full], [g_f2, g_full], color=col, ls=':', lw=1.0, alpha=0.50)

        lx, ly, ha = label_pos[k]
        ax.text(lx, ly, f'{cname}\n({g_full:+.1f}%, h={h_full:.1f}%)',
                fontsize=7.3, fontweight='bold' if k in ('simple_base', 'simple_wo_topo_harm', 'simple_pure_util') else 'normal',
                color=col, ha=ha, va='center')

    ax.scatter([], [], s=90, color='#555555', marker='o', label='Full Plan (Circle)')
    ax.scatter([], [], s=65, color='#555555', marker='^', label='Fast-2S Plan (Triangle)')
    ax.set_xlim(18.45, 21.45)
    ax.set_ylim(25.3, 37.8)
    ax.set_xlabel('Individual Harm Rate (%) — Lower is Better')
    ax.set_ylabel('Scale-Invariant agg_GDR (%) — Higher is Better')
    ax.set_title('C. Planning Safety-Performance Tradeoff', pad=12)
    ax.grid(alpha=0.22, ls='--')
    ax.legend(loc='lower left', fontsize=7.6, frameon=True, facecolor='white', framealpha=0.92)

    fig.suptitle(
        'Stage 47: Single-Factor Ablation of Graph Propagation, Harm Probability & Coupled-LCB on Simple 2-Term CF-CAPPO',
        fontsize=12.6, fontweight='bold', y=0.955,
    )
    out_png = ASSETS / '47-simple-single-factor-ablation.png'
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    print(f'Saved {out_png}', flush=True)


if __name__ == '__main__':
    s = compute_stage47_summary()
    make_stage47_figure(s)
    for k, _, _ in VARIANT_FILES:
        r = s[k]
        print(
            f'{k:20s} | F2={r["fast_2step"]["mean_return"]:+.4f}({r["fast_2step"]["agg_gdr_pct"]:+5.2f}%,h={r["fast_2step"]["harm_rate_pct"]:5.2f}%) '
            f'| Full={r["full"]["mean_return"]:+.4f}({r["full"]["agg_gdr_pct"]:+5.2f}%,h={r["full"]["harm_rate_pct"]:5.2f}%) '
            f'| Pol={r["policy"]["mean_return"]:+.4f}(h={r["policy"]["harm_rate_pct"]:5.2f}%)'
        )
