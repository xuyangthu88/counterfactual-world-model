"""Stage 62 Strict-JSON Summary Aggregator & 4-Panel Visualization (`WhatIf-v8.6` & All 10 Audit Fixes).

Ensures:
  - 100% strict RFC-8259 JSON compliance (`allow_nan=False`, ZERO bare `NaN`/`Inf` across all Stage 62 JSONs!).
  - Explicit `valid_domain_counts` preserved alongside every 8-domain aggregate (Audit Item #10).
  - Clean separation between Stage 62 fixed `prev_mem=None` Track A runs (vs stateless baselines) and Stage 62
    all-5-bugs-fixed Track B runs (never silently mixing unfixed Stage 60/61 control numbers).
  - Accurate conditional SE(2) wording and crisp, non-overlapping 4-panel PNG output.
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import OFFICIAL_DOMAINS_S54
from whatif.stage62.official_rewards_s62 import RES_S62, dump_strict_json

RES_S60 = ROOT / 'results/stage60'
RES_S61 = ROOT / 'results/stage61'
ASSET_PNG = ROOT / 'reports/stages/assets/62-v86-pure-graph-and-control-fixes.png'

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
    'whatif_v86_full': 'WhatIf-v8.6 Full (1.67M)',
    'whatif_v86_no_exo': 'WhatIf-v8.6 No-Exo (1.63M)',
    'ab_v86_no_delta': 'v8.6 Ab: No-DeltaMsg',
    'ab_v86_no_switch': 'v8.6 Ab: No-SwitchMsg',
    'whatif_v86_no_graph': 'WhatIf-v8.6 No-Graph',
    'whatif_v85_full': 'WhatIf-v8.5 Full (S61)',
    'whatif_v85_no_exo': 'WhatIf-v8.5 No-Exo (S61)',
    'whatif_v84_full': 'WhatIf-v8.4 Full (S60)',
    'whatif_v83_full': 'WhatIf-v8.3.1 Full (S59)',
    'fork_jepa_s59': 'Fork-JEPA (Alg.S2, 13.5M)',
    'fork_jepa_s59_forks_only': 'Fork-JEPA (ForksOnly)',
    'lewm_s59': 'LeWM (ActStd, 12.6M)',
    'cf_jepa_s59': 'CF-JEPA (ActStd)',
    'random_ref': 'Random Ref',
    'sac_her': 'SAC+HER (RLPD 75/25)',
}

MODEL_COLOR = {
    'whatif_v86_full': '#004d40',
    'whatif_v86_no_exo': '#00897b',
    'ab_v86_no_delta': '#6a1b9a',
    'ab_v86_no_switch': '#5d4037',
    'whatif_v86_no_graph': '#546e7a',
    'whatif_v85_full': '#0d47a1',
    'whatif_v85_no_exo': '#1976d2',
    'whatif_v84_full': '#42a5f5',
    'whatif_v83_full': '#90caf9',
    'fork_jepa_s59': '#d62728',
    'fork_jepa_s59_forks_only': '#ff7f0e',
    'lewm_s59': '#2ca02c',
    'cf_jepa_s59': '#e377c2',
    'random_ref': '#bcbd22',
    'sac_her': '#ff7f0e',
}


def _load_if(p: Path):
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None


def _is_valid_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _compute_valid_domain_counts(model_eval: dict) -> dict:
    """Record valid-domain denominators (out of 8) per metric for H1 and H5 (Audit Item #10)."""
    out = {}
    per_d = model_eval.get('per_domain', {})
    for hk in ('H1', 'H5'):
        counts = {}
        sample_d = next(iter(per_d.values())).get(hk, {})
        for k, v in sample_d.items():
            if k == 'graph_proxy' and isinstance(v, dict):
                counts['graph_proxy'] = {
                    gk: int(sum(1 for d in OFFICIAL_DOMAINS_S54 if _is_valid_num(per_d[d][hk]['graph_proxy'].get(gk))))
                    for gk in v.keys()
                }
            elif k != 'phys_unit':
                counts[k] = int(sum(1 for d in OFFICIAL_DOMAINS_S54 if _is_valid_num(per_d[d][hk].get(k))))
        out[hk] = counts
    return out


def verify_all_stage62_jsons_strict() -> dict:
    """Verify every JSON file under `results/stage62/` parses under strict RFC-8259 (no NaN/Infinity)."""
    def _reject_const(s):
        raise ValueError(f'Forbidden JSON constant: {s}')

    checked = []
    for p in sorted(RES_S62.glob('*.json')):
        json.loads(p.read_text(encoding='utf-8'), parse_constant=_reject_const)
        checked.append(p.name)
    return dict(strict_rfc8259_all_pass=True, n_files_checked=len(checked), files=checked)


def main():
    r2 = _load_if(RES_S62 / 'decomposed_r2_s62.json')
    aud = _load_if(RES_S62 / 'trained_weight_audit_s62.json') or {}
    ver = _load_if(RES_S62 / 'verification_stage62.json') or {}
    pusht_fix = _load_if(RES_S62 / 'pusht_contact_fix_audit_s62.json') or {}
    rew_ver = _load_if(RES_S62 / 'reward_timescale_verify_s62.json') or {}
    fast_v86 = _load_if(RES_S62 / 'fast_sparse_v86_verify.json') or {}
    lat_s62 = _load_if(RES_S62 / 'latency_bs1_same_gpu_s62.json') or {}

    # Track A: Stage 62 fixed `prev_mem=None` runs + stateless baselines (explicitly never mixing unfixed S60/S61 WhatIf runs!)
    ta_exp, ta_rand = {}, {}
    fixed_s62_models = (
        'whatif_v86_full', 'whatif_v86_no_exo', 'ab_v86_no_delta', 'ab_v86_no_switch', 'whatif_v86_no_graph',
        'whatif_v85_full', 'whatif_v85_no_exo', 'whatif_v84_full',
    )
    for mk in fixed_s62_models:
        d_e = _load_if(RES_S62 / f'track_a_s62_expert_s60_{mk}.json')
        if d_e:
            ta_exp[mk] = d_e
        d_r = _load_if(RES_S62 / f'track_a_s62_random_s59_{mk}.json')
        if d_r:
            ta_rand[mk] = d_r
    for mk in ('fork_jepa_s59_forks_only', 'lewm_s59', 'fork_jepa_s59', 'cf_jepa_s59', 'random_ref'):
        d_e = _load_if(RES_S60 / f'track_a_expert_{mk}.json')
        if d_e:
            ta_exp[mk] = d_e
        d_r = _load_if(RES_S60 / f'track_a_random_s59_{mk}.json')
        if d_r:
            ta_rand[mk] = d_r

    # Track B: ONLY Stage 62 all-5-bugs-fixed runs!
    tb = {}
    for arm in ('whatif_v86_full', 'whatif_v86_no_exo', 'whatif_v86_no_graph', 'fork_jepa_s59', 'sac_her'):
        d_b = _load_if(RES_S62 / f'track_b_s62_{arm}.json')
        if d_b:
            tb[arm] = d_b

    valid_counts = {}
    if r2:
        for mk, mv in r2['test'].items():
            valid_counts[mk] = _compute_valid_domain_counts(mv)

    summary = dict(
        verification=ver,
        pusht_contact_fix_audit=pusht_fix,
        reward_timescale_verify=rew_ver,
        fast_sparse_v86_verify=fast_v86,
        latency_same_gpu=lat_s62,
        audit=aud,
        r2_test_summary={m: r2['test'][m]['summary'] for m in r2['test']} if r2 else {},
        r2_test_mujoco_pusht5={m: r2['test'][m]['summary_mujoco_pusht5'] for m in r2['test']} if r2 else {},
        r2_test_valid_domain_counts=valid_counts,
        track_a_s62_expert_summary={m: ta_exp[m]['summary'] for m in ta_exp},
        track_a_s62_random_s59_summary={m: ta_rand[m]['summary'] for m in ta_rand},
        track_b_s62_official_summary={m: tb[m]['summary'] for m in tb},
        track_b_s62_official_per_domain={
            m: {
                d: {k: v for k, v in tb[m]['per_domain'][d].items() if k != 'episodes'}
                for d in tb[m]['per_domain']
            }
            for m in tb
        },
    )
    dump_strict_json(RES_S62 / 'summary_stage62.json', summary)
    strict_check = verify_all_stage62_jsons_strict()
    print(f'[SAVED-STRICT-JSON] {RES_S62 / "summary_stage62.json"} | checked={strict_check["n_files_checked"]} files PASS', flush=True)

    # ── 4-Panel Publication-Quality PNG ────────────────────────────────────────────────────────
    plt.rcParams.update({'font.size': 9.0, 'axes.titlesize': 10.3, 'axes.labelsize': 9.0})
    fig, axes = plt.subplots(2, 2, figsize=(18.2, 12.8), dpi=160)
    fig.suptitle(
        'Stage 62: WhatIf-v8.6 Pure-Graph SCM (1.67M Params, Conditional SE(2) Contact) & Bug-Fixed Controls',
        fontsize=12.4, fontweight='bold', y=0.985,
    )

    # Panel A: 8-Domain Mean Passive-Object 3D R²
    ax = axes[0, 0]
    r2_order = [m for m in [
        'whatif_v86_full', 'whatif_v86_no_exo', 'ab_v86_no_delta', 'ab_v86_no_switch',
        'whatif_v85_full', 'whatif_v84_full', 'whatif_v86_no_graph',
        'fork_jepa_s59', 'fork_jepa_s59_forks_only', 'lewm_s59', 'cf_jepa_s59',
    ] if r2 and m in r2['test']]
    yp = np.arange(len(r2_order))
    h1_eff = [max(-55.0, r2['test'][m]['summary']['H1']['Passive_PosEff_R2'] * 100.0) for m in r2_order]
    h5_eff = [max(-55.0, r2['test'][m]['summary']['H5']['Passive_PosEff_R2'] * 100.0) for m in r2_order]
    h1_disp = [max(-55.0, r2['test'][m]['summary']['H1']['Passive_PosDisp_R2'] * 100.0) for m in r2_order]
    ax.barh(yp - 0.25, h1_eff, height=0.23, color='#004d40', alpha=0.93, label='H1 Passive 3D PosEff R²')
    ax.barh(yp + 0.00, h5_eff, height=0.23, color='#ff7f0e', alpha=0.90, label='H5 Passive 3D PosEff R²')
    ax.barh(yp + 0.25, h1_disp, height=0.23, color='#2ca02c', alpha=0.84, label='H1 Passive 3D PosDisp R²')
    ax.axvline(50.0, color='#222222', linestyle='--', linewidth=1.1, label='50% Target')
    ax.axvline(0.0, color='#888888', linewidth=0.8)
    for i, m in enumerate(r2_order):
        v1 = r2['test'][m]['summary']['H1']['Passive_PosEff_R2'] * 100.0
        v5 = r2['test'][m]['summary']['H5']['Passive_PosEff_R2'] * 100.0
        vd = r2['test'][m]['summary']['H1']['Passive_PosDisp_R2'] * 100.0
        kw = dict(va='center', fontsize=6.7, bbox=dict(facecolor='white', edgecolor='none', pad=0.28, alpha=0.85))
        ax.text(max(h1_eff[i], 0.0) + 1.0, i - 0.25, f'{v1:+.1f}%', **kw)
        ax.text(max(h5_eff[i], 0.0) + 1.0, i + 0.00, f'{v5:+.1f}%', **kw)
        ax.text(max(h1_disp[i], 0.0) + 1.0, i + 0.25, f'{vd:+.1f}%', **kw)
    ax.set_yticks(yp)
    ax.set_yticklabels([MODEL_LABEL.get(m, m) for m in r2_order], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(-60, 108)
    ax.set_xlabel('8-Domain Mean Passive-Object 3D R² (%, clipped >= -55%)')
    ax.set_title('(A) 8-Domain Passive-Object 3D Counterfactual & Motion R² (Test)')
    ax.grid(axis='x', alpha=0.25)
    ax.legend(fontsize=6.9, loc='lower right', framealpha=0.93)
    if fast_v86.get('rollout_10x300_ogbench_single_ms') and aud.get('trained_se2_contact_diagnostic'):
        rb = fast_v86['rollout_10x300_ogbench_single_ms']
        se2a = aud['trained_se2_contact_diagnostic']
        box_txt = (
            f"WhatIf-v8.6 Verified Properties\n"
            f"Params: {fast_v86['n_params']:,} (8.1x < Fork-JEPA)\n"
            f"FP32 Parity Pose/Pro: {fast_v86['fp32_pose_max_diff_compile']:.1e} / {fast_v86['fp32_proprio_max_diff_compile']:.1e}\n"
            f"Cond. SE(2) 25-substep Diag: {se2a['max_obj_pos_err_all8']:.2e}\n"
            f"Pure Rollout (BF16,exo=0): {rb['dense_mean']:.0f}->{rb['fast_compile_mean']:.0f}ms ({rb['speedup_vs_dense']:.1f}x)"
        )
        ax.text(
            0.985, 0.23, box_txt, transform=ax.transAxes, fontsize=6.6,
            va='bottom', ha='right', bbox=dict(boxstyle='round,pad=0.35', facecolor='#e0f2f1', edgecolor='#004d40', alpha=0.94),
        )

    # Panel B: Per-Domain H1 Passive 3D PosEff R²
    ax = axes[0, 1]
    cmp_dom = [m for m in ['whatif_v86_full', 'whatif_v86_no_exo', 'whatif_v85_full', 'fork_jepa_s59', 'lewm_s59'] if r2 and m in r2['test']]
    x = np.arange(len(OFFICIAL_DOMAINS_S54))
    w = 0.16
    for idx, mk in enumerate(cmp_dom):
        raw_vals = [r2['test'][mk]['per_domain'][d]['H1']['Passive_PosEff_R2'] * 100.0 for d in OFFICIAL_DOMAINS_S54]
        vals = [max(-45.0, v) for v in raw_vals]
        xs = x + (idx - (len(cmp_dom) - 1) / 2.0) * w
        ax.bar(xs, vals, width=w, label=MODEL_LABEL.get(mk, mk), color=MODEL_COLOR.get(mk, '#333333'), alpha=0.92)
        if mk in ('whatif_v86_full', 'whatif_v86_no_exo'):
            for xi, rv in zip(xs, raw_vals):
                ax.text(xi, max(rv, 0.0) + 1.4, f'{rv:.0f}', ha='center', va='bottom', fontsize=6.0, fontweight='bold', color=MODEL_COLOR[mk])
    ax.axhline(50.0, color='#222222', linestyle='--', linewidth=1.1, label='50% Target')
    ax.axhline(0.0, color='#888888', linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([DOM_SHORT[d] for d in OFFICIAL_DOMAINS_S54], rotation=22, ha='right')
    ax.set_ylim(-48, 102)
    ax.set_ylabel('H1 Passive 3D PosEff R² (%, clipped >= -45%)')
    ax.set_title('(B) Per-Domain H1 Passive-Object 3D Action-Effect R² (Test)')
    ax.grid(axis='y', alpha=0.25)
    ax.legend(fontsize=7.0, loc='upper right', ncol=2, framealpha=0.93)

    # Panel C: Track A 256-Episode Subgoal Control (Fixed Sliding-Window prev_mem=None!)
    ax = axes[1, 0]
    ta_order = [m for m in [
        'whatif_v86_full', 'whatif_v86_no_exo', 'ab_v86_no_delta', 'ab_v86_no_switch',
        'whatif_v85_full', 'whatif_v84_full', 'whatif_v86_no_graph',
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
            ax.text(exp_early[i] + 0.9, i - 0.26, f'{exp_early[i]:.1f}% (fin {exp_fin[i]:.1f}%)', va='center', fontsize=6.5)
        if m in ta_rand:
            ax.text(rnd_early[i] + 0.9, i + 0.00, f'{rnd_early[i]:.1f}%', va='center', fontsize=6.5)
            ax.text(rnd_fin[i] + 0.9, i + 0.26, f'{rnd_fin[i]:.1f}%', va='center', fontsize=6.5)
    ax.set_yticks(yt)
    ax.set_yticklabels([MODEL_LABEL.get(m, m) for m in ta_order], fontsize=7.3)
    ax.invert_yaxis()
    ax.set_xlim(0, max(82.0, max(exp_early + rnd_early + [50.0]) + 24.0))
    ax.set_xlabel('8-Domain Mean Subgoal Success Rate (%, 256 Disjoint Episodes Each)')
    ax.set_title('(C) Track A Colored-MPPI (Fixed Sliding Window prev_mem=None)')
    ax.grid(axis='x', alpha=0.25)
    ax.legend(fontsize=6.8, loc='lower right', framealpha=0.93)

    # Panel D: Track B Official Native Tasks (ALL 5 Bugs Fixed!)
    ax = axes[1, 1]
    tb_plot_arms = [a for a in ['whatif_v86_full', 'whatif_v86_no_exo', 'whatif_v86_no_graph', 'fork_jepa_s59', 'sac_her'] if a in tb]
    if tb_plot_arms:
        xb = np.arange(len(OFFICIAL_DOMAINS_S54))
        wb = min(0.16, 0.78 / max(1, len(tb_plot_arms)))
        for idx, arm in enumerate(tb_plot_arms):
            sub_v = [tb[arm]['per_domain'][d]['official_substep_any_success_rate'] * 100.0 if d in tb[arm]['per_domain'] else 0.0 for d in OFFICIAL_DOMAINS_S54]
            fin_v = [tb[arm]['per_domain'][d]['official_final_success_rate'] * 100.0 if d in tb[arm]['per_domain'] else 0.0 for d in OFFICIAL_DOMAINS_S54]
            offs = (idx - (len(tb_plot_arms) - 1) / 2.0) * wb
            ax.bar(xb + offs, sub_v, width=wb, color=MODEL_COLOR.get(arm, '#333333'), alpha=0.88, label=f'{MODEL_LABEL.get(arm, arm)}')
            ax.bar(xb + offs, fin_v, width=wb * 0.50, color=MODEL_COLOR.get(arm, '#333333'), edgecolor='black', linewidth=0.5, alpha=1.0)
            for bi, (sv, fv) in enumerate(zip(sub_v, fin_v)):
                if sv >= 6.0:
                    ax.text(xb[bi] + offs, sv + 1.4, f'{sv:.0f}\n({fv:.0f})', ha='center', va='bottom', fontsize=6.0)
        ax.set_xticks(xb)
        ax.set_xticklabels([DOM_SHORT[d] for d in OFFICIAL_DOMAINS_S54], rotation=22, ha='right')
        ax.set_ylim(0, 114)
        ax.set_ylabel('Official Native Task Success Rate (%) — Outer: SubAny, Inner: Final')
        ax.set_title('(D) Track B Official Native Tasks (All 5 Bugs Fixed, 128 Online Eps, OGB-D 400 steps)')
        ax.grid(axis='y', alpha=0.25)
        ax.legend(fontsize=6.8, loc='upper right', framealpha=0.93)

        lines = ['8D Mean Official Final / SubAny (S62 Fixed):']
        for arm, short in (
            ('whatif_v86_full', 'v8.6 Full '),
            ('whatif_v86_no_exo', 'v8.6 NoExo'),
            ('whatif_v86_no_graph', 'v8.6 NoGrp'),
            ('fork_jepa_s59', 'Fork-JEPA '),
            ('sac_her', 'SAC+HER   '),
        ):
            if arm in tb:
                s = tb[arm]['summary']
                lines.append(f'  {short}: {s["mean_official_final_success_rate"]*100:5.2f}% / {s["mean_official_substep_any_success_rate"]*100:5.2f}%')
        if all(a in tb for a in ('whatif_v86_full', 'fork_jepa_s59', 'sac_her')):
            pf = tb['whatif_v86_full']['per_domain']
            pj = tb['fork_jepa_s59']['per_domain']
            ps = tb['sac_her']['per_domain']
            lines.append('Native Return (v8.6F / Fork / SAC):')
            lines.append(f'  FetchPush: {pf["fetch_push"]["official_reward_mean"]:+.2f} / {pj["fetch_push"]["official_reward_mean"]:+.2f} / {ps["fetch_push"]["official_reward_mean"]:+.2f}')
            lines.append(f'  FetchSlide:{pf["fetch_slide"]["official_reward_mean"]:+.2f} / {pj["fetch_slide"]["official_reward_mean"]:+.2f} / {ps["fetch_slide"]["official_reward_mean"]:+.2f}')
            lines.append(f'  PushT(cov):{pf["pusht"]["official_reward_mean"]:+.1f} / {pj["pusht"]["official_reward_mean"]:+.1f} / {ps["pusht"]["official_reward_mean"]:+.1f}')
            lines.append(f'  CW-Stack2: {pf["cw_stacking2"]["official_reward_mean"]:+.2f} / {pj["cw_stacking2"]["official_reward_mean"]:+.2f} / {ps["cw_stacking2"]["official_reward_mean"]:+.2f}')
        ax.text(
            0.985, 0.24, '\n'.join(lines), transform=ax.transAxes, fontsize=6.4, family='monospace',
            va='bottom', ha='right',
            bbox=dict(boxstyle='round,pad=0.36', facecolor='#fffde7', edgecolor='#f9a825', alpha=0.95),
        )

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    ASSET_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ASSET_PNG, dpi=160)
    plt.close(fig)
    print(f'[SAVED-PNG] {ASSET_PNG}', flush=True)


if __name__ == '__main__':
    main()
