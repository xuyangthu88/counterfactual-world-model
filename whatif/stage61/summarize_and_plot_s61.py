"""Stage 61 Summary Aggregator & 4-Panel Publication-Quality Visualization (`WhatIf-v8.5` SE(2)-Equivariant Pure-Graph SCM)."""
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
RES_S61 = ROOT / 'results/stage61'
ASSET_PNG = ROOT / 'reports/stages/assets/61-se2-equivariant-v85.png'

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
    'whatif_v85_full': 'WhatIf-v8.5 Full (SE2)',
    'whatif_v85_no_exo': 'WhatIf-v8.5 No-Exo (SE2)',
    'ab_v85_no_delta': 'v8.5 Ab: No-DeltaMsg',
    'ab_v85_no_switch': 'v8.5 Ab: No-SwitchMsg',
    'whatif_v85_no_graph': 'WhatIf-v8.5 No-Graph',
    'whatif_v84_full': 'WhatIf-v8.4 Full (S60)',
    'whatif_v84_no_exo': 'WhatIf-v8.4 No-Exo',
    'whatif_v84_no_graph': 'WhatIf-v8.4 No-Graph',
    'whatif_v83_full': 'WhatIf-v8.3.1 Full (S59)',
    'whatif_v83_no_graph': 'WhatIf-v8.3.1 No-Graph',
    'fork_jepa_s59': 'Fork-JEPA (Alg.S2)',
    'fork_jepa_s59_forks_only': 'Fork-JEPA (ForksOnly)',
    'lewm_s59': 'LeWM (ActStd)',
    'cf_jepa_s59': 'CF-JEPA (ActStd)',
    'random_ref': 'Random Ref',
    'sac_her': 'SAC+HER (RLPD 75/25)',
}

MODEL_COLOR = {
    'whatif_v85_full': '#004d40',
    'whatif_v85_no_exo': '#00897b',
    'ab_v85_no_delta': '#6a1b9a',
    'ab_v85_no_switch': '#5d4037',
    'whatif_v85_no_graph': '#546e7a',
    'whatif_v84_full': '#0d47a1',
    'whatif_v84_no_exo': '#1976d2',
    'whatif_v84_no_graph': '#78909c',
    'whatif_v83_full': '#42a5f5',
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
    r2 = _load_if(RES_S61 / 'decomposed_r2_s61.json')
    aud = _load_if(RES_S61 / 'trained_weight_audit_s61.json') or {}
    ver = _load_if(RES_S61 / 'verification_stage61.json') or {}
    fast_v85 = _load_if(RES_S61 / 'fast_sparse_v85_verify.json') or {}
    lat_s61 = _load_if(RES_S61 / 'latency_bs1_same_gpu_s61.json') or {}

    ta_exp, ta_rand = {}, {}
    for mk in ('whatif_v85_full', 'whatif_v85_no_exo', 'whatif_v85_no_graph', 'ab_v85_no_delta', 'ab_v85_no_switch'):
        d_e = _load_if(RES_S61 / f'track_a_s61_expert_s60_{mk}.json')
        if d_e:
            ta_exp[mk] = d_e
        d_r = _load_if(RES_S61 / f'track_a_s61_random_s59_{mk}.json')
        if d_r:
            ta_rand[mk] = d_r
    for mk in (
        'whatif_v84_full', 'whatif_v84_no_exo', 'whatif_v83_full', 'whatif_v84_no_graph',
        'fork_jepa_s59_forks_only', 'lewm_s59', 'fork_jepa_s59', 'cf_jepa_s59', 'random_ref',
    ):
        d_e = _load_if(RES_S60 / f'track_a_expert_{mk}.json')
        if d_e:
            ta_exp[mk] = d_e
        d_r = _load_if(RES_S60 / f'track_a_random_s59_{mk}.json')
        if d_r:
            ta_rand[mk] = d_r

    tb = {}
    for arm in ('whatif_v85_full', 'whatif_v85_no_exo'):
        d_b = _load_if(RES_S61 / f'track_b_s61_{arm}.json')
        if d_b:
            tb[arm] = d_b
    for arm in ('whatif_v84_full', 'whatif_v83_full', 'whatif_v83_no_graph', 'fork_jepa_s59', 'sac_her'):
        d_b = _load_if(RES_S60 / f'track_b_official_{arm}.json')
        if d_b:
            tb[arm] = d_b

    summary = dict(
        verification=ver,
        fast_sparse_v85_verify=fast_v85,
        latency_same_gpu=lat_s61,
        audit=aud,
        r2_test_summary={m: r2['test'][m]['summary'] for m in r2['test']} if r2 else {},
        r2_test_mujoco_pusht5={m: r2['test'][m]['summary_mujoco_pusht5'] for m in r2['test']} if r2 else {},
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
    (RES_S61 / 'summary_stage61.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f'[SAVED] {RES_S61 / "summary_stage61.json"}', flush=True)

    plt.rcParams.update({'font.size': 9.2, 'axes.titlesize': 10.5, 'axes.labelsize': 9.2})
    fig, axes = plt.subplots(2, 2, figsize=(17.6, 12.4), dpi=160)
    fig.suptitle(
        'Stage 61: WhatIf-v8.5 SE(2)-Equivariant Contact Pure-Graph SCM (3.02M Params) vs v8.4/v8.3.1 & JEPA Baselines',
        fontsize=12.4, fontweight='bold', y=0.985,
    )

    # Panel A: 8-Domain Mean Passive-Object 3D R²
    ax = axes[0, 0]
    r2_order = [m for m in [
        'whatif_v85_full', 'whatif_v85_no_exo', 'ab_v85_no_delta', 'ab_v85_no_switch',
        'whatif_v84_full', 'whatif_v83_full', 'whatif_v85_no_graph',
        'fork_jepa_s59', 'fork_jepa_s59_forks_only', 'lewm_s59', 'cf_jepa_s59',
    ] if r2 and m in r2['test']]
    yp = np.arange(len(r2_order))
    h1_eff = [max(-55.0, r2['test'][m]['summary']['H1']['Passive_PosEff_R2'] * 100.0) for m in r2_order]
    h5_eff = [max(-55.0, r2['test'][m]['summary']['H5']['Passive_PosEff_R2'] * 100.0) for m in r2_order]
    h1_disp = [max(-55.0, r2['test'][m]['summary']['H1']['Passive_PosDisp_R2'] * 100.0) for m in r2_order]
    ax.barh(yp - 0.25, h1_eff, height=0.23, color='#004d40', alpha=0.93, label='H1 Passive 3D PosEff R²')
    ax.barh(yp + 0.00, h5_eff, height=0.23, color='#ff7f0e', alpha=0.90, label='H5 Passive 3D PosEff R²')
    ax.barh(yp + 0.25, h1_disp, height=0.23, color='#2ca02c', alpha=0.84, label='H1 Passive 3D PosDisp R²')
    ax.axvline(50.0, color='#333333', linestyle='--', linewidth=1.0, label='50% Target')
    ax.axvline(0.0, color='#888888', linewidth=0.8)
    for i, m in enumerate(r2_order):
        v1 = r2['test'][m]['summary']['H1']['Passive_PosEff_R2'] * 100.0
        v5 = r2['test'][m]['summary']['H5']['Passive_PosEff_R2'] * 100.0
        vd = r2['test'][m]['summary']['H1']['Passive_PosDisp_R2'] * 100.0
        kw = dict(va='center', fontsize=6.8, bbox=dict(facecolor='white', edgecolor='none', pad=0.35, alpha=0.82))
        ax.text(max(h1_eff[i], 0) + 1.1, i - 0.25, f'{v1:+.1f}%', **kw)
        ax.text(max(h5_eff[i], 0) + 1.1, i + 0.00, f'{v5:+.1f}%', **kw)
        ax.text(max(h1_disp[i], 0) + 1.1, i + 0.25, f'{vd:+.1f}%', **kw)
    ax.set_yticks(yp)
    ax.set_yticklabels([MODEL_LABEL.get(m, m) for m in r2_order], fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlim(-60, 102)
    ax.set_xlabel('8-Domain Mean Passive-Object 3D R² (%, clipped >= -55%)')
    ax.set_title('(A) 8-Domain Passive-Object 3D Counterfactual & Motion R² (Test)')
    ax.grid(axis='x', alpha=0.25)
    ax.legend(fontsize=7.0, loc='lower right', framealpha=0.92)
    if fast_v85.get('rollout_10x300_ogbench_single_ms') and aud.get('trained_se2_contact_equivariance_audit'):
        rb = fast_v85['rollout_10x300_ogbench_single_ms']
        se2a = aud['trained_se2_contact_equivariance_audit']
        g6 = ver.get('gate6_exact_se2_contact_equivariance', {})
        box_txt = (
            f"WhatIf-v8.5 Verified Properties\n"
            f"Params: {fast_v85['n_params']:,} (4.5x < Fork-JEPA)\n"
            f"Contact SE(2) Init: {g6.get('obj_pos_err', 0.0):.1e}\n"
            f"Trained (25 substeps): max {se2a['max_obj_pos_err_all8']:.2e}\n"
            f"FastSparse+CG (BF16,exo=0): {rb['dense_mean']:.0f}->{rb['fast_compile_mean']:.0f}ms ({rb['speedup_vs_dense']:.1f}x)"
        )
        ax.text(
            0.98, 0.22, box_txt, transform=ax.transAxes, fontsize=6.9,
            va='bottom', ha='right', bbox=dict(boxstyle='round,pad=0.35', facecolor='#e0f2f1', edgecolor='#004d40', alpha=0.95),
        )

    # Panel B: Per-Domain H1 Passive 3D PosEff R² (v8.5 Full & No-Exo vs v8.4 vs Fork-JEPA & LeWM)
    ax = axes[0, 1]
    cmp_dom = [m for m in ['whatif_v85_full', 'whatif_v85_no_exo', 'whatif_v84_full', 'fork_jepa_s59', 'lewm_s59'] if r2 and m in r2['test']]
    x = np.arange(len(OFFICIAL_DOMAINS_S54))
    w = 0.16
    for idx, mk in enumerate(cmp_dom):
        vals = [max(-45.0, r2['test'][mk]['per_domain'][d]['H1']['Passive_PosEff_R2'] * 100.0) for d in OFFICIAL_DOMAINS_S54]
        ax.bar(x + (idx - (len(cmp_dom) - 1) / 2.0) * w, vals, width=w, label=MODEL_LABEL.get(mk, mk), color=MODEL_COLOR.get(mk, '#333333'), alpha=0.92)
    ax.axhline(50.0, color='#333333', linestyle='--', linewidth=1.0, label='50% Target')
    ax.axhline(0.0, color='#888888', linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([DOM_SHORT[d] for d in OFFICIAL_DOMAINS_S54], rotation=24, ha='right')
    ax.set_ylim(-48, 95)
    ax.set_ylabel('H1 Passive 3D PosEff R² (%, clipped >= -45%)')
    ax.set_title('(B) Per-Domain H1 Passive-Object 3D Action-Effect R² (Test)')
    ax.grid(axis='y', alpha=0.25)
    ax.legend(fontsize=7.2, loc='upper right', ncol=2, framealpha=0.92)

    # Panel C: Track A 256-Episode Subgoal Control
    ax = axes[1, 0]
    ta_order = [m for m in [
        'whatif_v85_full', 'whatif_v85_no_exo', 'whatif_v84_full', 'whatif_v83_full',
        'whatif_v85_no_graph', 'whatif_v84_no_graph',
        'fork_jepa_s59_forks_only', 'lewm_s59', 'fork_jepa_s59', 'cf_jepa_s59', 'random_ref',
    ] if (m in ta_exp) or (m in ta_rand)]
    yt = np.arange(len(ta_order))
    exp_early = [ta_exp[m]['summary']['mean_subgoal_early_stop_success_rate'] * 100.0 if m in ta_exp else 0.0 for m in ta_order]
    exp_fin = [ta_exp[m]['summary']['mean_final_success_rate'] * 100.0 if m in ta_exp else 0.0 for m in ta_order]
    rnd_early = [ta_rand[m]['summary']['mean_subgoal_early_stop_success_rate'] * 100.0 if m in ta_rand else 0.0 for m in ta_order]
    rnd_fin = [ta_rand[m]['summary']['mean_final_success_rate'] * 100.0 if m in ta_rand else 0.0 for m in ta_order]
    ax.barh(yt - 0.26, exp_early, height=0.24, color='#004d40', alpha=0.94, label='Expert-Demo 25-Step: Early-Stop')
    ax.barh(yt + 0.00, rnd_early, height=0.24, color='#1565c0', alpha=0.88, label='S59 Random-Contact: Early-Stop')
    ax.barh(yt + 0.26, rnd_fin, height=0.24, color='#ffb300', alpha=0.90, label='S59 Random-Contact: Final-Hold')
    for i, m in enumerate(ta_order):
        if m in ta_exp:
            ax.text(exp_early[i] + 0.9, i - 0.26, f'{exp_early[i]:.1f}% (fin {exp_fin[i]:.1f}%)', va='center', fontsize=6.7)
        if m in ta_rand:
            ax.text(rnd_early[i] + 0.9, i + 0.00, f'{rnd_early[i]:.1f}%', va='center', fontsize=6.7)
            ax.text(rnd_fin[i] + 0.9, i + 0.26, f'{rnd_fin[i]:.1f}%', va='center', fontsize=6.7)
    ax.set_yticks(yt)
    ax.set_yticklabels([MODEL_LABEL.get(m, m) for m in ta_order], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(0, max(78.0, max(exp_early + rnd_early + [50.0]) + 22.0))
    ax.set_xlabel('8-Domain Mean Subgoal Success Rate (%, 256 Disjoint Episodes Each)')
    ax.set_title('(C) Track A Colored-MPPI: Expert-Demo & S59 Subgoals (Locked Protocol)')
    ax.grid(axis='x', alpha=0.25)
    ax.legend(fontsize=6.9, loc='lower right', framealpha=0.93)

    # Panel D: Track B Official Native Full-Horizon Tasks
    ax = axes[1, 1]
    tb_plot_arms = [a for a in ['whatif_v85_full', 'whatif_v84_full', 'whatif_v83_full', 'whatif_v83_no_graph', 'fork_jepa_s59', 'sac_her'] if a in tb]
    if tb_plot_arms:
        xb = np.arange(len(OFFICIAL_DOMAINS_S54))
        wb = min(0.18, 0.80 / max(1, len(tb_plot_arms)))
        for idx, arm in enumerate(tb_plot_arms):
            sub_v = [tb[arm]['per_domain'][d]['official_substep_any_success_rate'] * 100.0 if d in tb[arm]['per_domain'] else 0.0 for d in OFFICIAL_DOMAINS_S54]
            fin_v = [tb[arm]['per_domain'][d]['official_final_success_rate'] * 100.0 if d in tb[arm]['per_domain'] else 0.0 for d in OFFICIAL_DOMAINS_S54]
            offs = (idx - (len(tb_plot_arms) - 1) / 2.0) * wb
            ax.bar(xb + offs, sub_v, width=wb, color=MODEL_COLOR.get(arm, '#333333'), alpha=0.88, label=f'{MODEL_LABEL.get(arm, arm)}')
            ax.bar(xb + offs, fin_v, width=wb * 0.50, color=MODEL_COLOR.get(arm, '#333333'), edgecolor='black', linewidth=0.5, alpha=1.0)
            for bi, (sv, fv) in enumerate(zip(sub_v, fin_v)):
                if sv >= 10.0:
                    ax.text(xb[bi] + offs, sv + 1.5, f'{sv:.0f}\n({fv:.0f})', ha='center', va='bottom', fontsize=6.2)
        ax.set_xticks(xb)
        ax.set_xticklabels([DOM_SHORT[d] for d in OFFICIAL_DOMAINS_S54], rotation=24, ha='right')
        ax.set_ylim(0, 114)
        ax.set_ylabel('Official Native Task Success Rate (%) — Outer: SubAny, Inner: Final')
        ax.set_title('(D) Track B Official Native Tasks (Causal-TDMPC, 128 Online Eps, OGB-D 400 steps)')
        ax.grid(axis='y', alpha=0.25)
        ax.legend(fontsize=6.9, loc='upper right', framealpha=0.93)
        if 'whatif_v85_full' in tb and 'whatif_v84_full' in tb and 'sac_her' in tb:
            p85 = tb['whatif_v85_full']['per_domain']
            p84 = tb['whatif_v84_full']['per_domain']
            psac = tb['sac_her']['per_domain']
            pfj = tb['fork_jepa_s59']['per_domain']
            rew_box = (
                "8D Mean Official Final / SubAny:\n"
                f"  v8.5 Full: {tb['whatif_v85_full']['summary']['mean_official_final_success_rate']*100:.2f}% / {tb['whatif_v85_full']['summary']['mean_official_substep_any_success_rate']*100:.2f}%\n"
                f"  v8.4 Full: {tb['whatif_v84_full']['summary']['mean_official_final_success_rate']*100:.2f}% / {tb['whatif_v84_full']['summary']['mean_official_substep_any_success_rate']*100:.2f}%\n"
                f"  SAC+HER:   {tb['sac_her']['summary']['mean_official_final_success_rate']*100:.2f}% / {tb['sac_her']['summary']['mean_official_substep_any_success_rate']*100:.2f}%\n"
                f"  Fork-JEPA: {tb['fork_jepa_s59']['summary']['mean_official_final_success_rate']*100:.2f}% / {tb['fork_jepa_s59']['summary']['mean_official_substep_any_success_rate']*100:.2f}%\n"
                "Per-Domain Native Return (v8.5 vs v8.4 / SAC / Fork):\n"
                f"  FetchPush: {p85['fetch_push']['official_reward_mean']:+.2f} vs {p84['fetch_push']['official_reward_mean']:+.2f} / {psac['fetch_push']['official_reward_mean']:+.2f} / {pfj['fetch_push']['official_reward_mean']:+.2f}\n"
                f"  FetchSlide:{p85['fetch_slide']['official_reward_mean']:+.2f} vs {p84['fetch_slide']['official_reward_mean']:+.2f} / {psac['fetch_slide']['official_reward_mean']:+.2f} / {pfj['fetch_slide']['official_reward_mean']:+.2f}\n"
                f"  PushT(cov):{p85['pusht']['official_reward_mean']:+.1f} vs {p84['pusht']['official_reward_mean']:+.1f} / {psac['pusht']['official_reward_mean']:+.1f} / {pfj['pusht']['official_reward_mean']:+.1f}\n"
                f"  CW-Stack2: {p85['cw_stacking2']['official_reward_mean']:+.2f} vs {p84['cw_stacking2']['official_reward_mean']:+.2f} / {psac['cw_stacking2']['official_reward_mean']:+.2f} / {pfj['cw_stacking2']['official_reward_mean']:+.2f}"
            )
            ax.text(
                0.98, 0.24, rew_box, transform=ax.transAxes, fontsize=6.6, family='monospace',
                va='bottom', ha='right',
                bbox=dict(boxstyle='round,pad=0.38', facecolor='#fffde7', edgecolor='#f9a825', alpha=0.95),
            )

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    ASSET_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ASSET_PNG, dpi=160)
    plt.close(fig)
    print(f'[SAVED] {ASSET_PNG}', flush=True)


if __name__ == '__main__':
    main()
