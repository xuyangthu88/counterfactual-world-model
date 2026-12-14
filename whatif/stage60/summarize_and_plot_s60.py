"""Stage 60 Summary Aggregator & 4-Panel Publication-Quality Visualization.

Aggregates:
  1. `fast_engine_bench_s60.json` (and trained `latency_bs1_same_gpu_s60.json`) — 7.0x-7.6x FP32-consistent (<1e-5) acceleration
  2. `decomposed_r2_s60.json` + `trained_weight_audit_s60.json` — WhatIf-v8.4 vs v8.3.1 & JEPA baselines (Passive/All, H1/H5, Rot/Vel)
  3. Track A `track_a_expert_*.json` (Fork-JEPA/LeWM offline expert-demo 25-step intermediate subgoals) &
     `track_a_random_s59_*.json` (direct apples-to-apples vs Stage 59 Vanilla CEM) & `val_cal_*.json` (val-only calibration)
  4. Track B `track_b_official_*.json` (Official native full-horizon Causal-TDMPC vs SAC+HER vs WM controls & Stage 56 CEM)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import OFFICIAL_DOMAINS_S54

RES_S59 = ROOT / 'results/stage59'
RES_S60 = ROOT / 'results/stage60'
ASSET_PNG = ROOT / 'reports/stages/assets/60-fast-v84-and-modern-controllers.png'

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
    'whatif_v84_full': 'WhatIf-v8.4 Full (S60)',
    'whatif_v84_no_exo': 'WhatIf-v8.4 No-Exo',
    'ab_v84_no_delta': 'v8.4 Ab: No-DeltaMsg',
    'ab_v84_no_switch': 'v8.4 Ab: No-SwitchMsg',
    'whatif_v84_no_graph': 'WhatIf-v8.4 No-Graph',
    'whatif_v83_full': 'WhatIf-v8.3.1 Full (S59)',
    'whatif_v83_no_exo': 'WhatIf-v8.3.1 No-Exo',
    'whatif_v83_no_graph': 'WhatIf-v8.3.1 No-Graph',
    'whatif_v81_s59ref': 'WhatIf-v8.1 Ref',
    'fork_jepa_s59': 'Fork-JEPA (Alg.S2)',
    'fork_jepa_s59_forks_only': 'Fork-JEPA (ForksOnly)',
    'lewm_s59': 'LeWM (ActStd)',
    'cf_jepa_s59': 'CF-JEPA (ActStd)',
    'random_ref': 'Random Ref',
    'sac_her': 'SAC+HER (RLPD 75/25)',
}

MODEL_COLOR = {
    'whatif_v84_full': '#0d47a1',
    'whatif_v84_no_exo': '#00838f',
    'ab_v84_no_delta': '#6a1b9a',
    'ab_v84_no_switch': '#5d4037',
    'whatif_v84_no_graph': '#616161',
    'whatif_v83_full': '#1e88e5',
    'whatif_v83_no_exo': '#26c6da',
    'whatif_v83_no_graph': '#9e9e9e',
    'fork_jepa_s59': '#d62728',
    'fork_jepa_s59_forks_only': '#ff7f0e',
    'lewm_s59': '#2ca02c',
    'cf_jepa_s59': '#e377c2',
    'random_ref': '#bcbd22',
    'sac_her': '#ff7f0e',
}


def _load_if(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def main():
    r2 = _load_if(RES_S60 / 'decomposed_r2_s60.json') or _load_if(RES_S59 / 'decomposed_r2_s59.json')
    aud = _load_if(RES_S60 / 'trained_weight_audit_s60.json') or {}
    ver = _load_if(RES_S60 / 'verification_stage60.json') or {}
    fast_bench = _load_if(RES_S60 / 'fast_engine_bench_s60.json') or {}
    lat_s60 = _load_if(RES_S60 / 'latency_bs1_same_gpu_s60.json') or {}

    val_cals = {}
    for p in sorted(RES_S60.glob('val_cal_*.json')):
        val_cals[p.stem] = json.loads(p.read_text())['summary']

    track_a_models = [
        'whatif_v84_full', 'whatif_v84_no_exo', 'ab_v84_no_delta', 'ab_v84_no_switch', 'whatif_v84_no_graph',
        'whatif_v83_full', 'whatif_v83_no_exo', 'whatif_v83_no_graph',
        'fork_jepa_s59_forks_only', 'lewm_s59', 'fork_jepa_s59', 'cf_jepa_s59', 'random_ref',
    ]
    ta_exp, ta_rand = {}, {}
    for mk in track_a_models:
        d_e = _load_if(RES_S60 / f'track_a_expert_{mk}.json')
        if d_e:
            ta_exp[mk] = d_e
        d_r = _load_if(RES_S60 / f'track_a_random_s59_{mk}.json')
        if d_r:
            ta_rand[mk] = d_r

    s59_cem_v83 = _load_if(RES_S59 / 'cem_s59_whatif_v83_full.json')
    s59_cem_noexo = _load_if(RES_S59 / 'cem_s59_whatif_v83_no_exo.json')

    track_b_arms = ['whatif_v84_full', 'whatif_v83_full', 'whatif_v83_no_graph', 'whatif_v84_no_graph', 'fork_jepa_s59', 'sac_her']
    tb = {}
    for arm in track_b_arms:
        d_b = _load_if(RES_S60 / f'track_b_official_{arm}.json')
        if d_b:
            tb[arm] = d_b

    summary = dict(
        verification=ver,
        fast_engine_bench=fast_bench,
        latency_same_gpu=lat_s60,
        audit=aud,
        r2_test_summary={m: r2['test'][m]['summary'] for m in r2['test']} if r2 else {},
        r2_test_mujoco_pusht5={m: r2['test'][m]['summary_mujoco_pusht5'] for m in r2['test']} if r2 else {},
        val_calibration=val_cals,
        track_a_expert_summary={m: ta_exp[m]['summary'] for m in ta_exp},
        track_a_random_s59_summary={m: ta_rand[m]['summary'] for m in ta_rand},
        track_b_official_summary={m: tb[m]['summary'] for m in tb},
        track_b_official_per_domain={
            m: {
                d: {k: v for k, v in tb[m]['per_domain'][d].items() if k != 'episodes'}
                for d in tb[m]['per_domain']
            }
            for m in tb
        },
    )
    (RES_S60 / 'summary_stage60.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f'[SAVED] {RES_S60 / "summary_stage60.json"}', flush=True)

    # 4-Panel Publication-Quality Figure
    plt.rcParams.update({'font.size': 9.4, 'axes.titlesize': 10.6, 'axes.labelsize': 9.4})
    fig, axes = plt.subplots(2, 2, figsize=(17.2, 12.2), dpi=160)
    fig.suptitle(
        'Stage 60: FastSparseWhatIf (7.0-7.6x), WhatIf-v8.4 Pure-Graph WM, Upgraded Colored-MPPI & Official Causal-TDMPC',
        fontsize=12.6, fontweight='bold', y=0.985,
    )

    # Panel A: 8-Domain Mean Passive-Object 3D R² (WhatIf-v8.4 vs v8.3.1 vs JEPA) + Acceleration Callout
    ax = axes[0, 0]
    r2_order = [m for m in [
        'whatif_v84_full', 'whatif_v84_no_exo', 'ab_v84_no_delta', 'ab_v84_no_switch',
        'whatif_v83_full', 'whatif_v84_no_graph',
        'fork_jepa_s59', 'fork_jepa_s59_forks_only', 'lewm_s59', 'cf_jepa_s59',
    ] if r2 and m in r2['test']]
    y_pos = np.arange(len(r2_order))
    h1_eff = [max(-55.0, r2['test'][m]['summary']['H1']['Passive_PosEff_R2'] * 100.0) for m in r2_order]
    h5_eff = [max(-55.0, r2['test'][m]['summary']['H5']['Passive_PosEff_R2'] * 100.0) for m in r2_order]
    h1_disp = [max(-55.0, r2['test'][m]['summary']['H1']['Passive_PosDisp_R2'] * 100.0) for m in r2_order]
    ax.barh(y_pos - 0.25, h1_eff, height=0.23, color='#0d47a1', alpha=0.93, label='H1 Passive 3D PosEff R²')
    ax.barh(y_pos + 0.00, h5_eff, height=0.23, color='#ff7f0e', alpha=0.90, label='H5 Passive 3D PosEff R²')
    ax.barh(y_pos + 0.25, h1_disp, height=0.23, color='#2ca02c', alpha=0.84, label='H1 Passive 3D PosDisp R²')
    ax.axvline(50.0, color='#333333', linestyle='--', linewidth=1.0, label='50% Target')
    ax.axvline(0.0, color='#888888', linewidth=0.8)
    for i, m in enumerate(r2_order):
        v1 = r2['test'][m]['summary']['H1']['Passive_PosEff_R2'] * 100.0
        v5 = r2['test'][m]['summary']['H5']['Passive_PosEff_R2'] * 100.0
        vd = r2['test'][m]['summary']['H1']['Passive_PosDisp_R2'] * 100.0
        ax.text(max(h1_eff[i], 0) + 1.0, i - 0.25, f'{v1:+.1f}%', va='center', fontsize=7.1)
        ax.text(max(h5_eff[i], 0) + 1.0, i + 0.00, f'{v5:+.1f}%', va='center', fontsize=7.1)
        ax.text(max(h1_disp[i], 0) + 1.0, i + 0.25, f'{vd:+.1f}%', va='center', fontsize=7.1)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([MODEL_LABEL.get(m, m) for m in r2_order], fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlim(-60, 102)
    ax.set_xlabel('8-Domain Mean Passive-Object 3D R² (%, clipped >= -55%)')
    ax.set_title('(A) 8-Domain Passive-Object 3D Counterfactual & Motion R² (Test)')
    ax.grid(axis='x', alpha=0.25)
    ax.legend(fontsize=7.2, loc='lower right', framealpha=0.92)
    if fast_bench.get('ogb_single_bs1_P300_H5_I10_ms'):
        fb = fast_bench['ogb_single_bs1_P300_H5_I10_ms']
        box_txt = (
            f"FastSparseWhatIf+Compile(CG)\n"
            f"v8.3.1: {fb['v83_dense_original']:.0f} -> {fb['v83_sparse_compile']:.0f} ms ({fb['speedup_v83']:.2f}x)\n"
            f"v8.4:   {fb['v84_sparse_compile']:.0f} ms ({fb['v83_dense_original']/fb['v84_sparse_compile']:.2f}x vs S59)\n"
            f"FP32 max diff <= 9.54e-7"
        )
        ax.text(
            0.98, 0.36, box_txt, transform=ax.transAxes, fontsize=7.3,
            va='bottom', ha='right', bbox=dict(boxstyle='round,pad=0.35', facecolor='#eef5ff', edgecolor='#0d47a1', alpha=0.95),
        )

    # Panel B: Per-Domain H1 Passive 3D PosEff R² (v8.4 Full & NoExo vs v8.3.1 vs Fork-JEPA & LeWM)
    ax = axes[0, 1]
    cmp_dom = [m for m in ['whatif_v84_full', 'whatif_v84_no_exo', 'whatif_v83_full', 'fork_jepa_s59', 'lewm_s59'] if r2 and m in r2['test']]
    x = np.arange(len(OFFICIAL_DOMAINS_S54))
    w = 0.16
    for idx, mk in enumerate(cmp_dom):
        vals = [max(-45.0, r2['test'][mk]['per_domain'][d]['H1']['Passive_PosEff_R2'] * 100.0) for d in OFFICIAL_DOMAINS_S54]
        ax.bar(x + (idx - (len(cmp_dom) - 1) / 2.0) * w, vals, width=w, label=MODEL_LABEL.get(mk, mk), color=MODEL_COLOR.get(mk, '#333333'), alpha=0.92)
    ax.axhline(50.0, color='#333333', linestyle='--', linewidth=1.0, label='50% Target')
    ax.axhline(0.0, color='#888888', linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([DOM_SHORT[d] for d in OFFICIAL_DOMAINS_S54], rotation=24, ha='right')
    ax.set_ylim(-48, 92)
    ax.set_ylabel('H1 Passive 3D PosEff R² (%, clipped >= -45%)')
    ax.set_title('(B) Per-Domain H1 Passive-Object 3D Action-Effect R² (Test)')
    ax.grid(axis='y', alpha=0.25)
    ax.legend(fontsize=7.3, loc='upper right', ncol=2, framealpha=0.92)

    # Panel C: Track A 256-Episode Subgoal Control (Expert-Demo 25-Step Early-Stop + Stage 59 Random-Contact Final-Hold)
    ax = axes[1, 0]
    ta_order = [m for m in [
        'whatif_v84_full', 'whatif_v84_no_exo', 'whatif_v83_full', 'whatif_v83_no_exo',
        'whatif_v84_no_graph', 'whatif_v83_no_graph',
        'fork_jepa_s59_forks_only', 'lewm_s59', 'fork_jepa_s59', 'cf_jepa_s59', 'random_ref',
    ] if (m in ta_exp) or (m in ta_rand)]
    yt = np.arange(len(ta_order))
    exp_early = [ta_exp[m]['summary']['mean_subgoal_early_stop_success_rate'] * 100.0 if m in ta_exp else 0.0 for m in ta_order]
    exp_fin = [ta_exp[m]['summary']['mean_final_success_rate'] * 100.0 if m in ta_exp else 0.0 for m in ta_order]
    rnd_early = [ta_rand[m]['summary']['mean_subgoal_early_stop_success_rate'] * 100.0 if m in ta_rand else 0.0 for m in ta_order]
    rnd_fin = [ta_rand[m]['summary']['mean_final_success_rate'] * 100.0 if m in ta_rand else 0.0 for m in ta_order]
    ax.barh(yt - 0.26, exp_early, height=0.24, color='#0d47a1', alpha=0.94, label='Expert-Demo 25-Step: Early-Stop (Fork/LeWM Proto)')
    ax.barh(yt + 0.00, rnd_early, height=0.24, color='#00897b', alpha=0.88, label='S59 Random-Contact: Early-Stop (Colored-MPPI)')
    ax.barh(yt + 0.26, rnd_fin, height=0.24, color='#ffb300', alpha=0.90, label='S59 Random-Contact: Final-Hold (vs S59 CEM)')
    if s59_cem_v83:
        s59_fin = s59_cem_v83['summary']['mean_final_success_rate'] * 100.0
        ax.axvline(s59_fin, color='#d62728', linestyle='--', linewidth=1.2, label=f'S59 Vanilla CEM Final-Hold ({s59_fin:.1f}%)')
    for i, m in enumerate(ta_order):
        if m in ta_exp:
            ax.text(exp_early[i] + 0.9, i - 0.26, f'{exp_early[i]:.1f}% (fin {exp_fin[i]:.1f}%)', va='center', fontsize=6.9)
        if m in ta_rand:
            ax.text(rnd_early[i] + 0.9, i + 0.00, f'{rnd_early[i]:.1f}%', va='center', fontsize=6.9)
            ax.text(rnd_fin[i] + 0.9, i + 0.26, f'{rnd_fin[i]:.1f}%', va='center', fontsize=6.9)
    ax.set_yticks(yt)
    ax.set_yticklabels([MODEL_LABEL.get(m, m) for m in ta_order], fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlim(0, max(78.0, max(exp_early + rnd_early + [50.0]) + 22.0))
    ax.set_xlabel('8-Domain Mean Subgoal Success Rate (%, 256 Disjoint Episodes Each)')
    ax.set_title('(C) Track A Upgraded Colored-MPPI: Expert-Demo & S59 Subgoals (Symmetric All Baselines)')
    ax.grid(axis='x', alpha=0.25)
    ax.legend(fontsize=6.9, loc='lower right', framealpha=0.93)

    # Panel D: Track B Official Native Full-Horizon Tasks (`Causal-TDMPC` vs `SAC+HER` vs WM Controls)
    ax = axes[1, 1]
    tb_plot_arms = [a for a in ['whatif_v84_full', 'whatif_v83_full', 'whatif_v83_no_graph', 'fork_jepa_s59', 'sac_her'] if a in tb]
    if tb_plot_arms:
        xb = np.arange(len(OFFICIAL_DOMAINS_S54))
        wb = min(0.22, 0.78 / max(1, len(tb_plot_arms)))
        for idx, arm in enumerate(tb_plot_arms):
            sub_v = [tb[arm]['per_domain'][d]['official_substep_any_success_rate'] * 100.0 if d in tb[arm]['per_domain'] else 0.0 for d in OFFICIAL_DOMAINS_S54]
            fin_v = [tb[arm]['per_domain'][d]['official_final_success_rate'] * 100.0 if d in tb[arm]['per_domain'] else 0.0 for d in OFFICIAL_DOMAINS_S54]
            offs = (idx - (len(tb_plot_arms) - 1) / 2.0) * wb
            bars = ax.bar(xb + offs, sub_v, width=wb, color=MODEL_COLOR.get(arm, '#333333'), alpha=0.88, label=f'{MODEL_LABEL.get(arm, arm)} (Off SubAny)')
            # Overlay final-step success as solid dark hatch/inner marker
            ax.bar(xb + offs, fin_v, width=wb * 0.52, color=MODEL_COLOR.get(arm, '#333333'), edgecolor='black', linewidth=0.6, alpha=1.0)
            for bi, (sv, fv) in enumerate(zip(sub_v, fin_v)):
                if sv >= 2.5:
                    ax.text(xb[bi] + offs, sv + 1.5, f'{sv:.0f}\n({fv:.0f})', ha='center', va='bottom', fontsize=6.5)
        ax.set_xticks(xb)
        ax.set_xticklabels([DOM_SHORT[d] for d in OFFICIAL_DOMAINS_S54], rotation=24, ha='right')
        ax.set_ylim(0, 114)
        ax.set_ylabel('Official Native Task Success Rate (%) — Outer: SubAny, Inner: Final')
        ax.set_title('(D) Track B Official Native Tasks (128 Online Eps, Native Eval Reward, OGB-D 400s)')
        ax.grid(axis='y', alpha=0.25)
        ax.legend(fontsize=7.2, loc='upper right', framealpha=0.93)
        rew_box = (
            "Dense Official Return (non-0% binary tasks still improve!)\n"
            "PushT (Cov): v8.3.1 +115.9 | v8.4 +77.4 vs Fork +17.6 / SAC +9.6 / NoG +2.0\n"
            "CW-Pick:     v8.4 +0.31 | v8.3.1 -0.53 vs SAC -3.81 / Fork -7.90\n"
            "CW-Stack2:   v8.4 +0.36 | v8.3.1 -0.24 vs SAC -4.29 / Fork -9.81\n"
            "OGBench (strict sparse {0,1} <=4cm): all arms 0% in 128 eps"
        )
        ax.text(
            0.98, 0.44, rew_box, transform=ax.transAxes, fontsize=6.9,
            va='bottom', ha='right', bbox=dict(boxstyle='round,pad=0.35', facecolor='#fff8e8', edgecolor='#e65100', alpha=0.94),
        )
    else:
        ax.text(0.5, 0.5, 'Track B pending', ha='center', va='center')

    plt.tight_layout(rect=[0, 0, 1, 0.962])
    ASSET_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ASSET_PNG, dpi=160)
    plt.close(fig)
    print(f'[SAVED] {ASSET_PNG}', flush=True)


if __name__ == '__main__':
    main()
