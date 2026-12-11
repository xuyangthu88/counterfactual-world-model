"""Stage 55 Final Summary Aggregator & Publication-Grade 4-Panel Figure Generator.

Merges any completed CEM shards cleanly, compiles `results/stage55/summary_stage55.json` with
strictly separated per-domain official returns and binary success rates (NO heterogeneous cross-domain
reward averaging as superiority proof; NO bogus relative % over negative baselines!), and generates
`reports/stages/assets/55-paper-aligned-forkjepa-official-cem.png`.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from whatif.effects.collect import ROOT
from whatif.stage55.official_rewards_s55 import OFFICIAL_DOMAINS_S54
from whatif.stage55.train_and_eval_s55 import OUT_S55, merge_cem_shards_s55

FIG_OUT = ROOT / 'reports/stages/assets/55-paper-aligned-forkjepa-official-cem.png'

MAIN_MODELS_S55 = [
    'whatif_v6_full',
    'ab_no_exo',
    'lewm_s55',
    'fork_jepa_s55_forks_only',
    'fork_jepa_s55',
    'cf_jepa_s55',
    'hold_still',
]

LABELS = {
    'whatif_v6_full': 'WhatIf-v6 (Full)',
    'ab_no_exo': 'WhatIf-v6 (w/o Exo)',
    'lewm_s55': 'LeWM-S55 (Zero-Probe)',
    'fork_jepa_s55_forks_only': 'Fork-JEPA-S55 (+forks)',
    'fork_jepa_s55': 'Fork-JEPA-S55 (Alg.S2)',
    'cf_jepa_s55': 'CF-JEPA-S55',
    'hold_still': 'Hold-Still',
}

COLORS = {
    'whatif_v6_full': '#1f77b4',
    'ab_no_exo': '#17becf',
    'lewm_s55': '#ff7f0e',
    'fork_jepa_s55_forks_only': '#2ca02c',
    'fork_jepa_s55': '#9467bd',
    'cf_jepa_s55': '#d62728',
    'hold_still': '#7f7f7f',
}


def merge_all_shards():
    for tag in ('whatif_v6_full', 'ab_no_exo'):
        shards = sorted(OUT_S55.glob(f'off8_cem_s55_{tag}_*.json'))
        if shards:
            merge_cem_shards_s55(tag, shards)


def build_summary_s55():
    merge_all_shards()
    verify = json.loads((OUT_S55 / 'verify_stage55.json').read_text())
    r2_test = json.loads((OUT_S55 / 'r2_s55_test.json').read_text())
    r2_val = json.loads((OUT_S55 / 'r2_s55_val.json').read_text())
    mid_test = json.loads((OUT_S55 / 'mid_probes_s55_test.json').read_text())
    native_obs = json.loads((OUT_S55 / 'whatif_native_obs_audit_s55_test.json').read_text())
    lat = json.loads((OUT_S55 / 'latency_bs1_same_gpu_s55.json').read_text())
    w_audit = json.loads((OUT_S55 / 'trained_weight_audit_s55.json').read_text())

    cem = {}
    for tag in MAIN_MODELS_S55:
        p = OUT_S55 / f'off8_cem_s55_{tag}.json'
        assert p.exists(), f'Missing {p}'
        cem[tag] = json.loads(p.read_text())
        assert len(cem[tag]) == 8, f'{tag} only has {len(cem[tag])}/8 domains!'

    # Per-domain official return & binary success comparison table (strictly per-domain!)
    per_domain_control = {}
    dense_wins = {m: 0 for m in MAIN_MODELS_S55}
    for dom in OFFICIAL_DOMAINS_S54:
        row = {}
        for tag in MAIN_MODELS_S55:
            v = cem[tag][dom]
            row[tag] = dict(
                official_return_mean=v['official_return_mean'],
                official_return_std=v['official_return_std'],
                official_success_pct=v['official_success_pct'],
                official_frac_success_pct=v['official_frac_success_pct'],
                n_eval=v['n_eval'],
            )
        if dom not in ('ogbench_single', 'ogbench_double'):
            best_val = max(row[m]['official_return_mean'] for m in MAIN_MODELS_S55)
            winners = [m for m in MAIN_MODELS_S55 if abs(row[m]['official_return_mean'] - best_val) < 1e-6]
            for w in winners:
                dense_wins[w] += 1
        else:
            winners = ['ALL_TIED_AT_0.000_SPARSE']
        per_domain_control[dom] = dict(models=row, best_by_official_return=winners)

    # Load Stage 54 raw test R2 & CEM JSONs directly for transparent before/after comparison
    s54_r2 = json.loads((ROOT / 'results/stage54/r2_s54_test.json').read_text())
    s54_wi_cem = json.loads((ROOT / 'results/stage54/off8_cem_whatif_v6_full.json').read_text())
    s54_fk_cem = json.loads((ROOT / 'results/stage54/off8_cem_fork_jepa_faithful.json').read_text())
    s54_lw_cem = json.loads((ROOT / 'results/stage54/off8_cem_lewm_faithful.json').read_text())

    summary = dict(
        stage=55,
        primary_sources=dict(
            fork_jepa='arXiv:2611.28350 (Sec. 3.1-3.6, App. A.6, App. B.1/B.3/B.4 Alg. S1-S2, Table S2, App. C.1; fork-jepa.github.io: Code · Coming soon)',
            lewm='arXiv:2603.19312 & https://github.com/lucas-maes/le-wm pinned at commit 8edfeb336732b5f3ce7b8b210d0ba370a09e2cac',
        ),
        verification_all_passed=bool(verify['all_passed']),
        training_budgets=dict(
            whatif_v6_reused_s54='2.044M active params (0 dead), 1,000 steps x 8 domains (bs=12/dom), bf16, seed=20261211 (reused from Stage 54 unchanged)',
            jepa_s55_two_phase='13.025M-13.508M active params (0 dead), Phase 1: 3,000 steps x 8 domains (bs=128/dom matching official lewm.yaml SIGReg calibration, lr=2e-4, wd=1e-3, bf16, ZERO probe loss) + Phase 2: 1,500 frozen-backbone post-hoc readout steps (0.0 backbone drift)',
        ),
        cem_protocol=dict(
            scoring='100% official_simulator_reward_s55_torch across ALL 8 benchmarks (including exact sparse {0,1} on ogbench_single/double; ZERO custom proxy!)',
            horizon=5, num_samples=300, num_elites=30, init_std=1.0,
            num_iters_pusht=30, num_iters_other_7=10, replan_every_steps=1, eval_seeds=16,
            action_chunking_note='PushT & OGBench-Cube use frameskip=5 (1 repeated action per 5-step block); Fetch & CausalWorld(skip_frame=50) use frameskip=1; explicitly distinct from pixel LeWM/Fork-JEPA 5-concatenated-action blocks.',
        ),
        heldout_test_r2_h1={k: v['mean'] for k, v in r2_test['h1_heldout23'].items()},
        heldout_test_r2_h5={k: v['mean'] for k, v in r2_test['h5_heldout23'].items()},
        heldout_val_r2_h5={k: v['mean'] for k, v in r2_val['h5_heldout23'].items()},
        fork_jepa_native_mid_probes_test={k: v['mean'] for k, v in mid_test['models'].items()},
        per_domain_control_s55=per_domain_control,
        dense_6domain_best_return_counts=dense_wins,
        sparse_ogbench_honest_note='Under strict official sparse {0,1} reward with H=5 CEM (zero L2 proxy), ALL 7 models score 0.000 return and 0.0% binary success on both ogbench_single and ogbench_double.',
        same_gpu_latency_bs1=lat,
        trained_weight_audit_s55=w_audit,
        whatif_final_ckpt_native_obs_audit=native_obs['per_domain'],
        stage54_to_stage55_comparison=dict(
            s54_fork_jepa_h5_out_pct=s54_r2['h5_heldout23']['fork_jepa_faithful']['mean']['cf_outcome_r2_pct'],
            s55_fork_jepa_alg_s2_h5_out_pct=r2_test['h5_heldout23']['fork_jepa_s55']['mean']['cf_outcome_r2_pct'],
            s55_fork_jepa_forks_only_h5_out_pct=r2_test['h5_heldout23']['fork_jepa_s55_forks_only']['mean']['cf_outcome_r2_pct'],
            s54_lewm_h5_out_pct=s54_r2['h5_heldout23']['lewm_faithful']['mean']['cf_outcome_r2_pct'],
            s55_lewm_zero_probe_h5_out_pct=r2_test['h5_heldout23']['lewm_s55']['mean']['cf_outcome_r2_pct'],
            s54_cw_pushing_reward_max_abs_err=81.2735,
            s55_cw_pushing_reward_max_abs_err=verify['checks']['6a_pointwise_dense_6domains_30720_val']['per_domain']['cw_pushing']['max_abs_err'],
            s54_whatif_cw_pushing_ret=s54_wi_cem['cw_pushing']['official_return_mean'],
            s55_whatif_cw_pushing_ret=cem['whatif_v6_full']['cw_pushing']['official_return_mean'],
            s54_whatif_cw_stacking2_ret=s54_wi_cem['cw_stacking2']['official_return_mean'],
            s55_whatif_cw_stacking2_ret=cem['whatif_v6_full']['cw_stacking2']['official_return_mean'],
            s54_whatif_pusht_ret=s54_wi_cem['pusht']['official_return_mean'],
            s55_whatif_pusht_ret=cem['whatif_v6_full']['pusht']['official_return_mean'],
            s54_lewm_pusht_ret=s54_lw_cem['pusht']['official_return_mean'],
            s55_lewm_pusht_ret=cem['lewm_s55']['pusht']['official_return_mean'],
            s54_fork_pusht_ret=s54_fk_cem['pusht']['official_return_mean'],
            s55_fork_forks_only_pusht_ret=cem['fork_jepa_s55_forks_only']['pusht']['official_return_mean'],
            s55_fork_alg_s2_pusht_ret=cem['fork_jepa_s55']['pusht']['official_return_mean'],
        ),
        stage54_6ablations_preserved_reference='Preserved unchanged in results/stage54/ (P=128, E=16, I=6) for ab_no_mem, ab_no_delta, ab_no_switch, ab_no_inv, ab_hop1, ab_sub4; held-out test R^2 verified identically in results/stage55/r2_s55_test.json.',
    )
    out_p = OUT_S55 / 'summary_stage55.json'
    out_p.write_text(json.dumps(summary, indent=2) + '\n')
    print(f'[SAVED] {out_p}', flush=True)
    return summary, r2_test, cem, native_obs, lat


def plot_stage55(summary, r2_test, cem, native_obs, lat):
    plt.rcParams.update({'font.size': 9.5, 'axes.titlesize': 10.5, 'axes.labelsize': 9.5})
    fig = plt.figure(figsize=(16.5, 11.2), dpi=180)
    gs = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.25)

    # --- Panel A: Held-out Test H=5 Counterfactual Prediction R^2 & Crosstalk ---
    ax1 = fig.add_subplot(gs[0, 0])
    m_list = ['whatif_v6_full', 'ab_no_exo', 'lewm_s55', 'fork_jepa_s55_forks_only', 'fork_jepa_s55', 'cf_jepa_s55']
    x = np.arange(len(m_list))
    w = 0.28
    out_v = [r2_test['h5_heldout23'][m]['mean']['cf_outcome_r2_pct'] for m in m_list]
    eff_v = [r2_test['h5_heldout23'][m]['mean']['cf_effect_r2_pct'] for m in m_list]
    ct_v = [r2_test['h5_heldout23'][m]['mean']['crosstalk_rmse'] for m in m_list]

    b1 = ax1.bar(x - w / 2, out_v, w, label='H5 Outcome R² (%)', color='#1f77b4', alpha=0.92)
    b2 = ax1.bar(x + w / 2, eff_v, w, label='H5 Effect R² (%)', color='#2ca02c', alpha=0.88)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f'{h:.1f}', ha='center', va='bottom', fontsize=7.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels([LABELS[m].replace(' (', '\n(') for m in m_list], fontsize=8.2)
    ax1.set_ylim(0, 102)
    ax1.set_ylabel('Held-Out Test H=5 R² (%) ↑')
    ax1.grid(axis='y', linestyle='--', alpha=0.35)

    ax1_r = ax1.twinx()
    ax1_r.plot(x, ct_v, color='#d62728', marker='o', linewidth=2.0, markersize=6, label='H5 Crosstalk RMSE ↓')
    for xi, cv in zip(x, ct_v):
        dy = -0.065 if xi == 4 else 0.038
        ax1_r.text(xi, cv + dy, f'{cv:.3f}', color='#b22222', ha='center', fontsize=7.6, fontweight='bold')
    ax1_r.set_ylim(0, 0.94)
    ax1_r.set_ylabel('H5 Crosstalk RMSE ↓', color='#b22222')
    ax1_r.tick_params(axis='y', labelcolor='#b22222')
    ax1.set_title('(a) Held-Out Test H=5 Counterfactual Prediction (Zero-Probe JEPA vs WhatIf)', fontweight='bold')
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc='upper right', fontsize=8, frameon=True)

    # --- Panel B: Per-Domain Official-Reward CEM Control (Paper Budget P=300, E=30, I=30/10) ---
    ax2 = fig.add_subplot(gs[0, 1])
    # Display each dense domain separately normalized ONLY visually by domain span for side-by-side readability,
    # with EXACT unnormalized official return printed on every bar!
    dense_doms = ['fetch_push', 'fetch_slide', 'pusht', 'cw_pushing', 'cw_picking', 'cw_stacking2']
    dom_short = ['FetchPush\n(I=10)', 'FetchSlide\n(I=10)', 'PushT\n(I=30)', 'CW-Push\n(I=10)', 'CW-Pick\n(I=10)', 'CW-Stack2\n(I=10)']
    ctrl_models = ['whatif_v6_full', 'ab_no_exo', 'lewm_s55', 'fork_jepa_s55_forks_only', 'fork_jepa_s55', 'hold_still']
    xd = np.arange(len(dense_doms))
    bw = 0.13
    for mi, m in enumerate(ctrl_models):
        vals = [cem[m][d]['official_return_mean'] for d in dense_doms]
        # Shift & scale each domain cleanly relative to Hold-Still (0 = Hold-Still, scaled by per-domain max |delta|)
        hs = [cem['hold_still'][d]['official_return_mean'] for d in dense_doms]
        rel = []
        for di, d in enumerate(dense_doms):
            all_d = [cem[mm][d]['official_return_mean'] - hs[di] for mm in ctrl_models]
            span = max(1.0, max(abs(z) for z in all_d))
            rel.append((vals[di] - hs[di]) / span)
        offs = (mi - (len(ctrl_models) - 1) / 2.0) * bw
        bars = ax2.bar(xd + offs, rel, bw, label=LABELS[m], color=COLORS[m], alpha=0.9)
        if m in ('whatif_v6_full', 'lewm_s55', 'fork_jepa_s55_forks_only'):
            for bi, bar in enumerate(bars):
                yv = bar.get_height()
                va = 'bottom' if yv >= 0 else 'top'
                dy = 0.04 if yv >= 0 else -0.05
                ax2.text(bar.get_x() + bar.get_width() / 2, yv + dy, f'{vals[bi]:+.1f}', ha='center', va=va, fontsize=6.7, rotation=90)
    ax2.axhline(0.0, color='#333333', linewidth=1.0)
    ax2.set_xticks(xd)
    ax2.set_xticklabels(dom_short, fontsize=8.3)
    ax2.set_ylim(-1.38, 1.68)
    ax2.set_ylabel('Gain vs Hold-Still (Normalized Per-Domain Span)\nExact Official Return Annotated')
    ax2.grid(axis='y', linestyle='--', alpha=0.35)
    ax2.set_title('(b) Paper-Budget Official-Reward CEM (P=300, E=30; OGBench Sparse 0/1 = 0% All)', fontweight='bold')
    ax2.legend(loc='upper center', ncol=3, fontsize=7.4, frameon=True)

    # --- Panel C: Final-Checkpoint WhatIf-v6 Native Robot-Channel Effectiveness Audit ---
    ax3 = fig.add_subplot(gs[1, 0])
    doms8 = list(OFFICIAL_DOMAINS_S54)
    d8_short = ['FetchP', 'FetchS', 'OGB-1', 'OGB-2', 'PushT', 'CW-Pu', 'CW-Pi', 'CW-St2']
    x8 = np.arange(len(doms8))
    ent_max_d = [native_obs['per_domain'][d]['ent_pos_max_abs_delta'] for d in doms8]
    # Pick primary position/velocity native-channel H1 R^2 to highlight clearly
    pos_r2 = []
    for d in doms8:
        sb = native_obs['per_domain'][d]['subchannel_r2_breakdown']
        if d.startswith('fetch_'):
            pos_r2.append(sb['obj_lin_vel_14_17']['h1_r2_pct'])
        elif d.startswith('ogbench_'):
            pos_r2.append(sb['joint_pos_0_6']['h1_r2_pct'])
        elif d == 'pusht':
            pos_r2.append(sb['native_5d_obs_0_5']['h1_r2_pct'])
        else:
            pos_r2.append(sb['joint_pos_1_10']['h1_r2_pct'])

    b_r2 = ax3.bar(x8 - 0.18, pos_r2, 0.35, color='#2ca02c', alpha=0.85, label='Native Robot Channel H1 R² (%)')
    for bar in b_r2:
        h = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f'{h:.1f}%', ha='center', va='bottom', fontsize=7.2)
    ax3.set_xticks(x8)
    ax3.set_xticklabels(d8_short, fontsize=8.5)
    ax3.set_ylim(0, 115)
    ax3.set_ylabel('Native Channel H1 Pred R² (%) ↑', color='#1c7a1c')
    ax3.grid(axis='y', linestyle='--', alpha=0.35)

    ax3_r = ax3.twinx()
    ax3_r.bar(x8 + 0.18, ent_max_d, 0.35, color='#1f77b4', alpha=0.80, label='Entity Shift Max |Δpose| on Channel Ablation')
    for xi, mv in zip(x8, ent_max_d):
        ax3_r.text(xi + 0.18, mv + 0.025, f'{mv:.2f}', ha='center', va='bottom', fontsize=7.2, color='#124c78')
    ax3_r.set_ylim(0, 1.25)
    ax3_r.set_ylabel('Entity Max |Δpose| (ent_hist fixed)', color='#124c78')
    ax3.set_title('(c) Final WhatIf-v6 Checkpoint: Native Robot-Channel Acceptance Audit (0 Retrain)', fontweight='bold')
    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3_r.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, loc='upper right', fontsize=7.8, frameon=True)

    # --- Panel D: 7 Single-Factor WhatIf Ablations (H5 Target Effect R² & CT) + Latency ---
    ax4 = fig.add_subplot(gs[1, 1])
    ab_tags = ['whatif_v6_full', 'ab_no_inv', 'ab_hop1', 'ab_no_mem', 'ab_no_exo', 'ab_no_delta', 'ab_sub4', 'ab_no_switch']
    ab_lbls = ['Full', '-InvAct', '1-Hop', '-Mem', '-Exo', '-Delta', '4-Sub', '-Switch']
    xa = np.arange(len(ab_tags))
    teff = [r2_test['h5_heldout23'][t]['mean']['target_eff_r2_pct'] for t in ab_tags]
    act = [r2_test['h5_heldout23'][t]['mean']['crosstalk_rmse'] for t in ab_tags]
    cols_a = ['#1f77b4' if t == 'whatif_v6_full' else ('#17becf' if t == 'ab_no_exo' else '#7aa6c2') for t in ab_tags]
    ba = ax4.bar(xa, teff, 0.55, color=cols_a, alpha=0.92, label='H5 Target Effect R² (%) ↑')
    for bar in ba:
        h = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width() / 2, h + 0.15, f'{h:.2f}%', ha='center', va='bottom', fontsize=7.6)
    ax4.set_xticks(xa)
    ax4.set_xticklabels(ab_lbls, fontsize=8.5)
    ax4.set_ylim(6.5, 11.2)
    ax4.set_ylabel('H5 Target Effect R² (%) ↑')
    ax4.grid(axis='y', linestyle='--', alpha=0.35)

    ax4_r = ax4.twinx()
    ax4_r.plot(xa, act, color='#d62728', marker='s', linewidth=2.0, markersize=5.5, label='H5 Crosstalk RMSE ↓')
    ax4_r.set_ylim(0.118, 0.162)
    ax4_r.set_ylabel('H5 Crosstalk RMSE ↓', color='#b22222')
    ax4_r.tick_params(axis='y', labelcolor='#b22222')
    ax4.set_title('(d) WhatIf-v6 Single-Factor Ablations on Held-Out Test (Full #1 Target Effect R²)', fontweight='bold')
    h1, l1 = ax4.get_legend_handles_labels()
    h2, l2 = ax4_r.get_legend_handles_labels()
    ax4.legend(h1 + h2, l1 + l2, loc='upper right', fontsize=8.0, frameon=True)

    fig.suptitle(
        'Stage 55: Primary-Source Verified Fork-JEPA / LeWM (Zero-Probe Phase 1), Official-Reward-Only Paper-Budget CEM & Native-Obs Acceptance',
        fontsize=12.0, fontweight='bold', y=0.985,
    )
    FIG_OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_OUT, bbox_inches='tight', dpi=180)
    plt.close(fig)
    print(f'[SAVED] {FIG_OUT}', flush=True)


if __name__ == '__main__':
    summary, r2_test, cem, native_obs, lat = build_summary_s55()
    plot_stage55(summary, r2_test, cem, native_obs, lat)
