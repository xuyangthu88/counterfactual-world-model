"""Stage 56 Summary Aggregator & Publication-Grade 4-Panel Visualization.

Strictly enforces scientific reporting integrity:
  - Reports every domain's official return (`mean ± std`), binary success %, and fractional success %
    SEPARATELY (NEVER pools heterogeneous cross-domain rewards; NEVER computes bogus relative % on
    negative baselines!).
  - Clearly separates Stage 56 true multi-action-block results (`m=10` PushT, `m=25` OGBench) from
    Stage 55 single-action-repeat results (`m=2 / m=5`) and Stage 54 historical 6-ablation reference.
  - Saves `results/stage56/summary_stage56.json` and
    `reports/stages/assets/56-multi-action-block-official-cem.png`.
"""
import argparse
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from whatif.effects.collect import ROOT
from whatif.stage56.official_envs_s56 import OFFICIAL_DOMAINS_S54, OFFICIAL_SPEC_S54, block_act_dim
from whatif.stage56.train_and_eval_s56 import OUT_S56

FIG_PATH = ROOT / 'reports/stages/assets/56-multi-action-block-official-cem.png'

MODEL_ORDER = [
    'whatif_v6_full',
    'ab_no_exo',
    'lewm_s56',
    'fork_jepa_s56_forks_only',
    'fork_jepa_s56',
    'cf_jepa_s56',
    'hold_still',
]

MODEL_LABELS = {
    'whatif_v6_full': 'WhatIf-v6 Full (S56)',
    'ab_no_exo': 'WhatIf-v6 w/o Exo (S56)',
    'lewm_s56': 'LeWM (S56, 45D blk)',
    'fork_jepa_s56_forks_only': 'Fork-JEPA +forks (S56)',
    'fork_jepa_s56': 'Fork-JEPA Alg.S2 (S56)',
    'cf_jepa_s56': 'CF-JEPA (S56, lin.res)',
    'hold_still': 'Hold-Still Ref.',
}

MODEL_COLORS = {
    'whatif_v6_full': '#1f77b4',
    'ab_no_exo': '#6baed6',
    'lewm_s56': '#ff7f0e',
    'fork_jepa_s56_forks_only': '#2ca02c',
    'fork_jepa_s56': '#d62728',
    'cf_jepa_s56': '#9467bd',
    'hold_still': '#7f7f7f',
}


def _load_opt(p):
    return json.loads(p.read_text()) if p.exists() else None


def build_summary_s56():
    r2_val = _load_opt(OUT_S56 / 'r2_s56_val.json')
    r2_test = _load_opt(OUT_S56 / 'r2_s56_test.json')
    mid_val = _load_opt(OUT_S56 / 'mid_probes_s56_val.json')
    mid_test = _load_opt(OUT_S56 / 'mid_probes_s56_test.json')
    native_test = _load_opt(OUT_S56 / 'whatif_native_obs_audit_s56_test.json')
    lat_s56 = _load_opt(OUT_S56 / 'latency_bs1_same_gpu_s56.json')
    w_audit = _load_opt(OUT_S56 / 'trained_weight_audit_s56.json')
    v_s56 = _load_opt(OUT_S56 / 'verify_stage56.json')
    spec_s56 = _load_opt(OUT_S56 / 'action_block_spec_s56.json')
    s55_sum = _load_opt(ROOT / 'results/stage55/summary_stage55.json')
    s54_r2 = _load_opt(ROOT / 'results/stage54/r2_s54_test.json')

    cem = {}
    for tag in MODEL_ORDER:
        d = _load_opt(OUT_S56 / f'off8_cem_s56_{tag}.json')
        if d is not None:
            cem[tag] = d

    # Per-domain leaderboard (strictly per-domain official metrics — NO cross-domain reward pooling!)
    per_domain_control = {}
    for dom in OFFICIAL_DOMAINS_S54:
        per_domain_control[dom] = dict(
            upstream=OFFICIAL_SPEC_S54[dom]['upstream'],
            frameskip=int(OFFICIAL_SPEC_S54[dom]['frameskip']),
            native_act_dim=int(OFFICIAL_SPEC_S54[dom]['act_dim']),
            block_act_dim=int(block_act_dim(dom)),
            models={},
        )
        for tag in MODEL_ORDER:
            if tag in cem and dom in cem[tag]:
                e = cem[tag][dom]
                per_domain_control[dom]['models'][tag] = dict(
                    official_return_mean=e['official_return_mean'],
                    official_return_std=e['official_return_std'],
                    official_sparse_return_mean=e['official_sparse_return_mean'],
                    official_success_pct=e['official_success_pct'],
                    official_frac_success_pct=e['official_frac_success_pct'],
                    plan_ms_bs1=e.get('plan_ms_bs1'),
                    eval_sec=e.get('eval_sec'),
                )

    # Extract clean Stage 55 -> Stage 56 before/after comparison on affected frameskip=5 domains + 8-dom means
    s55_vs_s56 = {}
    if s55_sum and r2_test:
        s55_r2 = _load_opt(ROOT / 'results/stage55/r2_s55_test.json')
        tag_map = [
            ('whatif_v6_full', 'whatif_v6_full'),
            ('ab_no_exo', 'ab_no_exo'),
            ('lewm_s56', 'lewm_s55'),
            ('fork_jepa_s56_forks_only', 'fork_jepa_s55_forks_only'),
            ('fork_jepa_s56', 'fork_jepa_s55'),
            ('cf_jepa_s56', 'cf_jepa_s55'),
        ]
        s55_vs_s56['prediction_h5_heldout23'] = {}
        for t56, t55 in tag_map:
            if t56 in r2_test['h5_heldout23'] and s55_r2 and t55 in s55_r2['h5_heldout23']:
                m56 = r2_test['h5_heldout23'][t56]
                m55 = s55_r2['h5_heldout23'][t55]
                s55_vs_s56['prediction_h5_heldout23'][t56] = dict(
                    s55_8dom_out_r2=m55['mean']['cf_outcome_r2_pct'],
                    s56_8dom_out_r2=m56['mean']['cf_outcome_r2_pct'],
                    s55_8dom_eff_r2=m55['mean']['cf_effect_r2_pct'],
                    s56_8dom_eff_r2=m56['mean']['cf_effect_r2_pct'],
                    s55_pusht_out_r2=m55['per_domain']['pusht']['cf_outcome_r2_pct'],
                    s56_pusht_out_r2=m56['per_domain']['pusht']['cf_outcome_r2_pct'],
                    s55_ogb1_out_r2=m55['per_domain']['ogbench_single']['cf_outcome_r2_pct'],
                    s56_ogb1_out_r2=m56['per_domain']['ogbench_single']['cf_outcome_r2_pct'],
                    s55_ogb2_out_r2=m55['per_domain']['ogbench_double']['cf_outcome_r2_pct'],
                    s56_ogb2_out_r2=m56['per_domain']['ogbench_double']['cf_outcome_r2_pct'],
                )
        s55_vs_s56['pusht_control_I30'] = {}
        for t56, t55 in tag_map + [('hold_still', 'hold_still')]:
            c55 = _load_opt(ROOT / f'results/stage55/off8_cem_s55_{t55}.json')
            if t56 in cem and 'pusht' in cem[t56] and c55 and 'pusht' in c55:
                s55_vs_s56['pusht_control_I30'][t56] = dict(
                    s55_ret=c55['pusht']['official_return_mean'],
                    s56_ret=cem[t56]['pusht']['official_return_mean'],
                    s55_frac_pct=c55['pusht']['official_frac_success_pct'],
                    s56_frac_pct=cem[t56]['pusht']['official_frac_success_pct'],
                    s55_succ_pct=c55['pusht']['official_success_pct'],
                    s56_succ_pct=cem[t56]['pusht']['official_success_pct'],
                )

    summary = dict(
        stage=56,
        protocol='True Multi-Action-Block (PushT m=10, OGBench m=25, Fetch m=4, CW m=9) + 100% Official Rewards (OGBench Sparse {0,1}) + Paper CEM Budget (P=300, E=30, init_std=1.0, I=30 PushT / I=10 Other 7)',
        all_verify_pass=bool(v_s56 and v_s56.get('ALL_PASS')),
        action_block_spec=spec_s56,
        trained_weight_audit=w_audit,
        r2_val=r2_val,
        r2_test=r2_test,
        mid_probes_val=mid_val,
        mid_probes_test=mid_test,
        native_obs_audit_test=native_test,
        latency_bs1_same_gpu=lat_s56,
        per_domain_control=per_domain_control,
        stage55_vs_stage56_comparison=s55_vs_s56,
        historical_stage54_single_repeat_ablations=(
            dict(
                warning='HISTORICAL REFERENCE ONLY (Stage 54 single-action-repeat m=2/5 interface; NOT mixed into Stage 56 tables!)',
                source='results/stage54/r2_s54_test.json',
                r2_test_h5_heldout23={
                    k: s54_r2['h5_heldout23'][k]['mean']
                    for k in ('whatif_v6_full', 'ab_no_exo', 'ab_no_mem', 'ab_no_delta', 'ab_no_switch', 'ab_no_inv', 'ab_hop1', 'ab_sub4')
                    if s54_r2 and 'h5_heldout23' in s54_r2 and k in s54_r2['h5_heldout23']
                },
            ) if s54_r2 else None
        ),
    )

    out_p = OUT_S56 / 'summary_stage56.json'
    out_p.write_text(json.dumps(summary, indent=2) + '\n')
    print(f'[SAVED] {out_p}', flush=True)
    return summary


def plot_stage56(summary):
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 9.5, 'axes.titlesize': 10.5, 'axes.labelsize': 9.5})
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.8), dpi=180)
    fig.suptitle(
        'Stage 56: True Multi-Action-Block Official Benchmark (PushT m=10, OGBench m=25, Official Rewards & Paper CEM)',
        fontsize=12.5, fontweight='bold', y=0.985,
    )

    # --- Panel A: Held-out Test H=5 (k={2,3}) Outcome R² & Effect R² (Stage 56 vs Stage 55 markers) ---
    ax = axes[0, 0]
    r2_t = summary['r2_test']['h5_heldout23']
    s55_cmp = summary.get('stage55_vs_stage56_comparison', {}).get('prediction_h5_heldout23', {})
    tags_pred = ['whatif_v6_full', 'ab_no_exo', 'lewm_s56', 'fork_jepa_s56_forks_only', 'fork_jepa_s56', 'cf_jepa_s56']
    short_l = ['WhatIf\nFull', 'WhatIf\nw/o Exo', 'LeWM\n(45D)', 'Fork\n+forks', 'Fork\nAlg.S2', 'CF-JEPA\n(lin.res)']
    x = np.arange(len(tags_pred))
    w = 0.34
    out_vals = [r2_t[t]['mean']['cf_outcome_r2_pct'] for t in tags_pred]
    eff_vals = [r2_t[t]['mean']['cf_effect_r2_pct'] for t in tags_pred]
    b1 = ax.bar(x - w / 2, out_vals, w, label='S56 Outcome R² (%)', color='#1f77b4', alpha=0.9)
    b2 = ax.bar(x + w / 2, eff_vals, w, label='S56 Effect R² (%)', color='#2ca02c', alpha=0.85)
    # Overlay Stage 55 single-action-repeat markers for exact before/after reference
    if s55_cmp:
        s55_out = [s55_cmp[t]['s55_8dom_out_r2'] if t in s55_cmp else np.nan for t in tags_pred]
        ax.scatter(x - w / 2, s55_out, marker='D', s=36, color='black', zorder=5, label='S55 Single-Repeat Out R²')
    for idx_r, rect in enumerate(list(b1) + list(b2)):
        h = rect.get_height()
        # Avoid overlapping black S55 diamond on b1 bars when S55 > S56
        y_off = 1.5
        if idx_r < len(tags_pred) and s55_cmp and tags_pred[idx_r] in s55_cmp:
            s55_v = s55_cmp[tags_pred[idx_r]]['s55_8dom_out_r2']
            if s55_v > h and (s55_v - h) < 8.0:
                y_off = -5.8
        ax.text(rect.get_x() + rect.get_width() / 2, h + (y_off if h >= 0 else -5.0), f'{h:.1f}', ha='center', va='bottom', fontsize=7.6, color=('white' if y_off < 0 else 'black'), fontweight=('bold' if y_off < 0 else 'normal'))
    ax.axhline(0, color='black', lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(short_l)
    ax.set_ylabel('8-Domain Mean R² (%)')
    ax.set_title('A. Held-Out Test H=5 (k={2,3}) Counterfactual Prediction (S56 vs S55)')
    ax.set_ylim(min(-15, min(out_vals + eff_vals) - 12), 102)
    ax.grid(axis='y', alpha=0.25)
    ax.legend(loc='lower left', fontsize=8)

    # --- Panel B: Frameskip=5 Action-Block Upgrade Impact (PushT m=10 & OGBench m=25 H=5 Out R²) ---
    ax = axes[0, 1]
    f5_doms = ['pusht', 'ogbench_single', 'ogbench_double']
    f5_names = ['PushT\n(m=10, 5×2D)', 'OGBench Single\n(m=25, 5×5D)', 'OGBench Double\n(m=25, 5×5D)']
    xm = np.arange(len(f5_doms))
    tags_b = ['whatif_v6_full', 'ab_no_exo', 'lewm_s56', 'fork_jepa_s56_forks_only', 'fork_jepa_s56']
    wb = 0.155
    for idx, t in enumerate(tags_b):
        vals = [r2_t[t]['per_domain'][d]['cf_outcome_r2_pct'] for d in f5_doms]
        off = (idx - (len(tags_b) - 1) / 2.0) * wb
        bars = ax.bar(xm + off, vals, wb, label=MODEL_LABELS[t], color=MODEL_COLORS[t], alpha=0.9)
        for rect in bars:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + (1.5 if h >= 0 else -5.5), f'{h:.0f}', ha='center', va='bottom', fontsize=7.2)
    ax.axhline(0, color='black', lw=0.8)
    ax.set_xticks(xm); ax.set_xticklabels(f5_names)
    ax.set_ylabel('H=5 Counterfactual Outcome R² (%)')
    ax.set_title('B. Multi-Action-Block Prediction on Upgraded frameskip=5 Domains')
    ax.set_ylim(-26, 108)
    ax.grid(axis='y', alpha=0.25)
    ax.legend(loc='lower left', fontsize=7.4, ncol=2, framealpha=0.92)

    # --- Panel C: Per-Domain Official-Reward CEM Returns (Normalized ONLY visually within each domain row, raw values annotated!) ---
    ax = axes[1, 0]
    pdc = summary['per_domain_control']
    dom_short = {
        'fetch_push': 'FetchPush\n(m=4, I=10)',
        'fetch_slide': 'FetchSlide\n(m=4, I=10)',
        'pusht': 'PushT\n(m=10, I=30)',
        'cw_pushing': 'CW Push\n(m=9, I=10)',
        'cw_picking': 'CW Pick\n(m=9, I=10)',
        'cw_stacking2': 'CW Stack2\n(m=9, I=10)',
        'ogbench_single': 'OGB Single\n(m=25, Sp0/1)',
        'ogbench_double': 'OGB Double\n(m=25, Sp0/1)',
    }
    tags_c = ['whatif_v6_full', 'ab_no_exo', 'lewm_s56', 'fork_jepa_s56_forks_only', 'fork_jepa_s56', 'cf_jepa_s56', 'hold_still']
    c_short = ['WI-Full', 'WI-NoExo', 'LeWM', 'Fork+f', 'ForkS2', 'CF-JEPA', 'Hold']
    mat_raw = np.zeros((len(OFFICIAL_DOMAINS_S54), len(tags_c)))
    mat_norm = np.zeros_like(mat_raw)
    succ_txt = [['' for _ in tags_c] for _ in OFFICIAL_DOMAINS_S54]
    for di, dom in enumerate(OFFICIAL_DOMAINS_S54):
        vals = [pdc[dom]['models'][t]['official_return_mean'] for t in tags_c]
        mat_raw[di] = vals
        lo, hi = float(np.min(vals)), float(np.max(vals))
        mat_norm[di] = 0.5 if abs(hi - lo) < 1e-8 else (np.array(vals) - lo) / (hi - lo)
        for ti, t in enumerate(tags_c):
            sc = pdc[dom]['models'][t]['official_success_pct']
            fr = pdc[dom]['models'][t]['official_frac_success_pct']
            if dom == 'pusht':
                succ_txt[di][ti] = f'{vals[ti]:+.1f}\n({fr:.0f}%f)'
            elif dom.startswith('ogbench_'):
                succ_txt[di][ti] = f'{vals[ti]:.2f}\n({sc:.0f}%)'
            else:
                succ_txt[di][ti] = f'{vals[ti]:+.1f}\n({sc:.0f}%)'

    im = ax.imshow(mat_norm, cmap='YlGnBu', aspect='auto', vmin=0.0, vmax=1.0)
    ax.set_xticks(np.arange(len(tags_c))); ax.set_xticklabels(c_short, fontsize=8.5)
    ax.set_yticks(np.arange(len(OFFICIAL_DOMAINS_S54))); ax.set_yticklabels([dom_short[d] for d in OFFICIAL_DOMAINS_S54], fontsize=8)
    for di in range(len(OFFICIAL_DOMAINS_S54)):
        for ti in range(len(tags_c)):
            col = 'white' if mat_norm[di, ti] > 0.62 else 'black'
            ax.text(ti, di, succ_txt[di][ti], ha='center', va='center', fontsize=6.9, color=col, fontweight=('bold' if mat_norm[di, ti] > 0.99 else 'normal'))
    ax.set_title('C. Per-Domain Official Return & Success% (Row-Shaded Only; Raw Values Shown)')

    # --- Panel D: Same-GPU bs=1 Planning Latency (ms/plan): Stage 54 WhatIf vs Stage 56 WhatIf vs Stage 56 JEPA ---
    ax = axes[1, 1]
    lat = summary.get('latency_bs1_same_gpu', {}).get('models', {})
    lat_keys = ['cw_pushing_I10_ms', 'ogbench_single_I10_ms', 'pusht_I30_ms']
    lat_labels = ['CW Pushing\n(m=9, I=10)', 'OGBench Single\n(m=25, I=10)', 'PushT\n(m=10, I=30)']
    lat_models = [
        ('whatif_v6_full_s54_baseline', 'WhatIf S54 (sub=8, loop)', '#b2182b'),
        ('whatif_v6_full', 'WhatIf S56 (sub=5, batched)', '#1f77b4'),
        ('ab_no_exo', 'WhatIf S56 w/o Exo', '#6baed6'),
        ('lewm_s56', 'LeWM S56 (JEPA+Readout)', '#ff7f0e'),
        ('fork_jepa_s56', 'Fork-JEPA Alg.S2 S56', '#d62728'),
    ]
    lat_models = [m for m in lat_models if m[0] in lat]
    xl = np.arange(len(lat_keys))
    wl = 0.155
    for idx, (mk, ml, mc) in enumerate(lat_models):
        vals = [lat[mk][k] for k in lat_keys]
        off = (idx - (len(lat_models) - 1) / 2.0) * wl
        bars = ax.bar(xl + off, vals, wl, label=ml, color=mc, alpha=0.9)
        for rect in bars:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 60, f'{h:.0f}', ha='center', va='bottom', fontsize=7.0, rotation=45)
    sp = summary.get('latency_bs1_same_gpu', {}).get('whatif_speedup_vs_s54', {})
    sp_vals = list(sp.values()) if sp else []
    sp_str = f'{min(sp_vals):.2f}x-{max(sp_vals):.2f}x faster vs S54' if sp_vals else ''
    ax.set_xticks(xl); ax.set_xticklabels(lat_labels)
    ax.set_ylabel('Same-GPU bs=1 Plan Latency (ms / step)')
    ax.set_title(f'D. Same-GPU bs=1 Latency (P=300, E=30) | WhatIf S56: {sp_str}')
    ax.grid(axis='y', alpha=0.25)
    ax.legend(loc='upper left', fontsize=7.8)
    ax.set_ylim(0, max(lat[m[0]][k] for m in lat_models for k in lat_keys) * 1.24)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_PATH, dpi=180)
    plt.close(fig)
    print(f'[SAVED] {FIG_PATH}', flush=True)


def print_tables(summary):
    print('\n=== TABLE 1: HELD-OUT TEST R^2 (H1 & H5, k={2,3}) ===')
    for m in ['whatif_v6_full', 'whatif_v6_full_r3', 'ab_no_exo', 'ab_no_exo_r3', 'lewm_s56', 'fork_jepa_s56_forks_only', 'fork_jepa_s56', 'cf_jepa_s56']:
        if m not in summary['r2_test']['h5_heldout23']:
            continue
        m1 = summary['r2_test']['h1_heldout23'][m]['mean']
        m5 = summary['r2_test']['h5_heldout23'][m]['mean']
        print(f'| {m:24s} | H1 Out={m1["cf_outcome_r2_pct"]:+6.2f}% Eff={m1["cf_effect_r2_pct"]:+6.2f}% Tgt={m1["target_eff_r2_pct"]:+6.2f}% CT={m1["crosstalk_rmse"]:.4f} | H5 Out={m5["cf_outcome_r2_pct"]:+6.2f}% Eff={m5["cf_effect_r2_pct"]:+6.2f}% Tgt={m5["target_eff_r2_pct"]:+6.2f}% CT={m5["crosstalk_rmse"]:.4f} |')

    print('\n=== TABLE 2: PER-DOMAIN OFFICIAL CEM (RETURN mean±std | SUCC% | FRAC%) ===')
    for dom in OFFICIAL_DOMAINS_S54:
        print(f'\n-- {dom} (m={block_act_dim(dom)}) --')
        for tag in MODEL_ORDER:
            e = summary['per_domain_control'][dom]['models'].get(tag)
            if e:
                print(f'  {tag:24s}: Ret={e["official_return_mean"]:+8.3f} ± {e["official_return_std"]:6.3f} | SpRet={e["official_sparse_return_mean"]:+6.3f} | Succ={e["official_success_pct"]:5.2f}% | Frac={e["official_frac_success_pct"]:5.2f}% | bs1={e["plan_ms_bs1"]}ms')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--print_tables', action='store_true')
    args = p.parse_args()
    s = build_summary_s56()
    plot_stage56(s)
    if args.print_tables:
        print_tables(s)
