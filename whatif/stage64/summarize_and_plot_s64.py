"""Stage 64 Phase 2 Summary Aggregator & Publication-Grade 4-Panel Control Figure Generator.

Reads:
  - `results/stage64/manifest_audit_s64.json`
  - `results/stage64/protocol1_fork25_*.json`
  - `results/stage64/protocol2_cf_rewind_*.json`
  - `results/stage64/protocol3_official_cappo_*.json`

Produces:
  - `results/stage64/summary_stage64.json` (100% strict RFC-8259 JSON)
  - `reports/stages/assets/64-block-cf-cappo-3protocols.png` (4-panel control comparison figure)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import OFFICIAL_DOMAINS_S54
from whatif.stage62.official_rewards_s62 import dump_strict_json

RES_S64 = ROOT / 'results/stage64'
FIG_PATH = ROOT / 'reports/stages/assets/64-block-cf-cappo-3protocols.png'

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

LABELS = {
    'whatif_v9_main': 'WhatIf-v9 (CUDA Graph)',
    'fork_jepa_s63': 'Fork-JEPA (Native Latent)',
    'fork_jepa_s63_physical_decoded': 'Fork-JEPA (Decoded Phys)',
    'lewm_s63': 'LeWM (Native Latent)',
    'lewm_s63_physical_decoded': 'LeWM (Decoded Phys)',
    'cf_jepa_s63_prospective': 'CF-JEPA (Prospective)',
    'cf_jepa_s63_eq6_hindsight': 'CF-JEPA (Eq.6 Hindsight)',
    'cf_jepa_s63': 'CF-JEPA (Block-CF-CAPPO)',
    'sac_her': 'SAC+HER (Model-Free)',
}

COLORS = {
    'whatif_v9_main': '#1b6ca8',
    'fork_jepa_s63': '#e07a5f',
    'fork_jepa_s63_physical_decoded': '#f4a261',
    'lewm_s63': '#f2cc8f',
    'lewm_s63_physical_decoded': '#e9c46a',
    'cf_jepa_s63_prospective': '#81b29a',
    'cf_jepa_s63_eq6_hindsight': '#3d8b6b',
    'cf_jepa_s63': '#81b29a',
    'sac_her': '#6c757d',
}


def _load_if(p: Path):
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None


def build_summary_and_plot_s64():
    man_aud = _load_if(RES_S64 / 'manifest_audit_s64.json') or {}

    p1 = {}
    for k in ('whatif_v9_main', 'fork_jepa_s63', 'fork_jepa_s63_physical_decoded', 'lewm_s63', 'lewm_s63_physical_decoded', 'cf_jepa_s63_prospective'):
        d = _load_if(RES_S64 / f'protocol1_fork25_{k}.json')
        if d is not None:
            p1[k] = d

    p2 = {}
    for k in ('whatif_v9_main', 'fork_jepa_s63', 'lewm_s63', 'cf_jepa_s63_prospective', 'cf_jepa_s63_eq6_hindsight'):
        d = _load_if(RES_S64 / f'protocol2_cf_rewind_{k}.json')
        if d is not None:
            p2[k] = d

    p3 = {}
    for k in ('whatif_v9_main', 'fork_jepa_s63', 'lewm_s63', 'cf_jepa_s63', 'sac_her'):
        d = _load_if(RES_S64 / f'protocol3_official_cappo_{k}.json')
        if d is not None:
            p3[k] = d

    summary = dict(
        stage=64,
        phase='Phase 2: Block-CF-CAPPO & 3-Protocol Control Evaluation (Fork25, CF-Rewind/3-Step, Official Task)',
        manifest_audit=man_aud,
        protocol1_fork25_summary={k: v['summary'] for k, v in p1.items()},
        protocol2_cf_rewind_summary={k: v['summary'] for k, v in p2.items()},
        protocol3_official_cappo_summary={k: v['summary'] for k, v in p3.items()},
    )
    dump_strict_json(RES_S64 / 'summary_stage64.json', summary)
    print(f'[SUMMARY-S64] Saved strict JSON -> {RES_S64 / "summary_stage64.json"}', flush=True)

    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        'font.size': 9.5, 'axes.titlesize': 11, 'axes.titleweight': 'bold',
        'axes.spines.top': False, 'axes.spines.right': False,
    })
    fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.2), dpi=200)
    fig.suptitle(
        'Stage 64 Phase 2: WhatIf-v9 + Block-CF-CAPPO Across All Three Decision Protocols\n'
        '(Fork-JEPA 25-Step Subgoals | CF-JEPA Rewind & 3-Step Replanning | Official Native Task Success)',
        fontsize=12.5, fontweight='bold', y=0.985,
    )

    # Panel A: Protocol 1 — Per-Domain Fork-JEPA 25-Step Subgoal Early-Stop Arrival Rate (%)
    ax = axes[0, 0]
    p1_keys = [k for k in ('whatif_v9_main', 'fork_jepa_s63', 'lewm_s63', 'cf_jepa_s63_prospective') if k in p1]
    xd = np.arange(len(OFFICIAL_DOMAINS_S54))
    wd = 0.80 / max(1, len(p1_keys))
    for i, mk in enumerate(p1_keys):
        vals = [p1[mk]['per_domain'][d]['early_stop_success_rate'] * 100.0 for d in OFFICIAL_DOMAINS_S54]
        offs = xd + (i - (len(p1_keys) - 1) / 2.0) * wd
        bars = ax.bar(offs, vals, width=wd * 0.92, label=f"{LABELS[mk]} ({p1[mk]['summary']['mean_early_stop_success_rate']*100:.1f}%)", color=COLORS[mk], edgecolor='#222', linewidth=0.4)
        if mk == 'whatif_v9_main':
            for br, rv in zip(bars, vals):
                ax.text(br.get_x() + br.get_width() / 2.0, rv + 1.5, f'{rv:.0f}', ha='center', va='bottom', fontsize=7.0, fontweight='bold', color='#10456c')
    ax.set_xticks(xd)
    ax.set_xticklabels([DOM_SHORT[d] for d in OFFICIAL_DOMAINS_S54], rotation=20, ha='right')
    ax.set_ylabel('Early-Stop Arrival Rate (%) [50-Step Budget]')
    ax.set_ylim(0, 108)
    ax.set_title('A. Protocol 1: Fork-JEPA 25-Step Expert Subgoal Reaching (50-Step Budget)')
    ax.legend(fontsize=7.6, loc='upper right', frameon=True)
    ax.grid(axis='y', alpha=0.25)

    # Panel B: Protocol 2 — CF-JEPA One-Shot, Same-Event Rewind Retry (1/2/3), & 3-Step Replanning
    ax = axes[0, 1]
    p2_labels = {
        'whatif_v9_main': 'WhatIf-v9 (CUDA Graph)',
        'cf_jepa_s63_eq6_hindsight': 'CF-JEPA (Eq.6 Hindsight*)',
        'cf_jepa_s63_prospective': 'CF-JEPA (Prospective)',
        'fork_jepa_s63': 'Fork-JEPA (Decoded Phys)',
        'lewm_s63': 'LeWM (Decoded Phys)',
    }
    p2_keys = [k for k in ('whatif_v9_main', 'cf_jepa_s63_eq6_hindsight', 'cf_jepa_s63_prospective', 'fork_jepa_s63', 'lewm_s63') if k in p2]
    p2_metrics = [
        ('mean_oneshot_std02', 'One-Shot\n(Table 15)'),
        ('mean_retry1_std02', 'Retry Att.1\n(Prosp.)'),
        ('mean_retry3_std02', 'Retry Att.3\n(Table 16)'),
        ('mean_replan3_std02', '3-Step Replan\n(Table 17)'),
    ]
    x2 = np.arange(len(p2_metrics))
    w2 = 0.82 / max(1, len(p2_keys))
    for i, mk in enumerate(p2_keys):
        vals = [p2[mk]['summary'][m] * 100.0 for m, _ in p2_metrics]
        offs = x2 + (i - (len(p2_keys) - 1) / 2.0) * w2
        bars = ax.bar(offs, vals, width=w2 * 0.92, label=p2_labels[mk], color=COLORS[mk], edgecolor='#222', linewidth=0.4)
        for br, rv in zip(bars, vals):
            ax.text(br.get_x() + br.get_width() / 2.0, rv + 1.2, f'{rv:.1f}', ha='center', va='bottom', fontsize=6.8, rotation=90)
    ax.set_xticks(x2)
    ax.set_xticklabels([lbl for _, lbl in p2_metrics])
    ax.set_ylabel('8-Domain Mean Success Rate (%) [RMS std < 0.2]')
    ax.set_ylim(0, 108)
    ax.set_title('B. Protocol 2: CF-JEPA One-Shot / Same-Event Rewind & 3-Step Replanning')
    ax.legend(fontsize=7.4, loc='upper right', frameon=True)
    ax.grid(axis='y', alpha=0.25)

    # Panel C: Protocol 3 — Per-Domain Official Native Task Success (Block-CF-CAPPO vs Baselines)
    ax = axes[1, 0]
    p3_keys = [k for k in ('whatif_v9_main', 'fork_jepa_s63', 'lewm_s63', 'cf_jepa_s63', 'sac_her') if k in p3]
    w3 = 0.82 / max(1, len(p3_keys))
    for i, mk in enumerate(p3_keys):
        vals = [p3[mk]['per_domain'][d]['cappo_mppi']['official_substep_any_success_rate'] * 100.0 for d in OFFICIAL_DOMAINS_S54]
        offs = xd + (i - (len(p3_keys) - 1) / 2.0) * w3
        lbl = f"Block-CF-CAPPO ({mk.split('_')[0].upper()})" if mk != 'sac_her' else 'SAC+HER (Model-Free)'
        if mk == 'whatif_v9_main':
            lbl = f"Block-CF-CAPPO + WhatIf-v9 ({p3[mk]['summary']['cappo_mppi_mean_substep_any']*100:.1f}%)"
        else:
            lbl = f"{lbl} ({p3[mk]['summary']['cappo_mppi_mean_substep_any']*100:.1f}%)"
        bars = ax.bar(offs, vals, width=w3 * 0.92, label=lbl, color=COLORS[mk], edgecolor='#222', linewidth=0.4)
        if mk == 'whatif_v9_main':
            for br, rv in zip(bars, vals):
                ax.text(br.get_x() + br.get_width() / 2.0, rv + 1.5, f'{rv:.0f}', ha='center', va='bottom', fontsize=7.0, fontweight='bold', color='#10456c')
    ax.set_xticks(xd)
    ax.set_xticklabels([DOM_SHORT[d] for d in OFFICIAL_DOMAINS_S54], rotation=20, ha='right')
    ax.set_ylabel('Official Native Task Success Rate (%) [Substep-Any]')
    ax.set_ylim(0, 108)
    ax.set_title('C. Protocol 3: Official Native Task Success (Block-CF-CAPPO + CF-MPPI)')
    ax.legend(fontsize=7.3, loc='upper right', frameon=True)
    ax.grid(axis='y', alpha=0.25)

    # Panel D: Block-CF-CAPPO Pure Policy vs +CF-MPPI & 8-Domain Protocol Overview
    ax = axes[1, 1]
    if p3:
        arms_p3 = p3_keys
        xp = np.arange(len(arms_p3))
        pure_v = [p3[k]['summary']['pure_policy_mean_substep_any'] * 100.0 for k in arms_p3]
        mppi_v = [p3[k]['summary']['cappo_mppi_mean_substep_any'] * 100.0 if k != 'sac_her' else 0.0 for k in arms_p3]
        pure_ms = [p3[k]['summary']['pure_policy_mean_ms'] for k in arms_p3]
        mppi_ms = [p3[k]['summary']['cappo_mppi_mean_ms'] for k in arms_p3]
        b1 = ax.bar(xp - 0.19, pure_v, width=0.36, label='Zero-Search Pure Policy', color='#6ca6cd', edgecolor='#222', linewidth=0.5)
        wm_idx = [i for i, k in enumerate(arms_p3) if k != 'sac_her']
        b2 = ax.bar(
            [xp[i] + 0.19 for i in wm_idx],
            [mppi_v[i] for i in wm_idx],
            width=0.36, label='Block-CF-CAPPO + CF-MPPI (World-Model Arms)', color='#1b6ca8', edgecolor='#222', linewidth=0.5,
        )
        for br, rv, ms in zip(b1, pure_v, pure_ms):
            ax.text(br.get_x() + br.get_width() / 2.0, rv + 0.6, f'{rv:.1f}%\n({ms:.1f}ms)', ha='center', va='bottom', fontsize=7.0)
        for br, i in zip(b2, wm_idx):
            rv, ms = mppi_v[i], mppi_ms[i]
            ax.text(br.get_x() + br.get_width() / 2.0, rv + 0.6, f'{rv:.1f}%\n({ms:.0f}ms)', ha='center', va='bottom', fontsize=7.0, fontweight='bold', color='#10456c')
        for i, k in enumerate(arms_p3):
            if k == 'sac_her':
                ax.text(xp[i] + 0.19, 0.8, 'N/A\n(Model-Free)', ha='center', va='bottom', fontsize=6.5, color='#666', style='italic')
        ax.set_xticks(xp)
        ax.set_xticklabels([LABELS[k].split(' ')[0] for k in arms_p3], rotation=15, ha='right')
        ax.set_ylabel('8-Domain Mean Official Task Success (%)')
        ax.set_ylim(0, max(max(mppi_v + pure_v) * 1.30, 35.0))
        ax.set_title('D. Protocol 3 Summary: Pure Policy Speed vs Block-CF-CAPPO + CF-MPPI')
        ax.legend(fontsize=8.0, loc='upper right', frameon=True)
        ax.grid(axis='y', alpha=0.25)

    plt.tight_layout(rect=[0, 0.01, 1, 0.94])
    fig.savefig(FIG_PATH, dpi=200)
    plt.close(fig)
    print(f'[PLOT-S64] Saved 4-panel figure -> {FIG_PATH}', flush=True)
    return summary


if __name__ == '__main__':
    build_summary_and_plot_s64()
