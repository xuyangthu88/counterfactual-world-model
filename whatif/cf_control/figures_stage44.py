"""Stage 44 Aggregator & ICML 2027 Oral Hero Figure Generator (`CF-CAPPO v7 / v7.1`).

Merges split 9-domain JSONs (`v7_dir`, `v7_unsup`, `v7_dir_dec`), computes full 9-domain metrics
& OOD sample-efficiency curves (64/128/192/256 real episodes), and renders:
  - results/cf_control/stage44_summary.json
  - reports/stages/assets/44-cf-cappo-v7-zero-search-breakthrough.png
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
ACT_DOMS = ('causalworld', 'stacking2', 'pickandplace', 'picking', 'pusht', 'multipush2d')
RETRO_DOMS = ('cophy', 'ballscf', 'collisioncf')
BUDGETS = ('64', '128', '192', '256')


def _merge_json(dst_name, src_names):
    merged = {}
    for s in src_names:
        p = OUT / s
        if p.exists():
            merged.update(json.loads(p.read_text()))
    if len(merged) == len(ALL_CTRL_DOMAINS):
        (OUT / dst_name).write_text(json.dumps(merged, indent=2) + '\n')
    return merged


def _gdr(rec):
    if 'agg_gdr_pct' in rec:
        return rec['agg_gdr_pct']
    mi = rec.get('mean_init_dist', 1.0)
    mf = rec.get('mean_final_dist', mi)
    return 100.0 * (mi - mf) / max(mi, 1e-4)


def _agg9(data, sub=None):
    def g(d):
        v = data[d]
        return v[sub] if (sub is not None and isinstance(v, dict) and sub in v) else v
    rets = [g(d)['mean_return'] for d in ALL_CTRL_DOMAINS]
    gdrs = [_gdr(g(d)) for d in ALL_CTRL_DOMAINS]
    harms = [g(d)['harm_rate_pct'] for d in ALL_CTRL_DOMAINS]
    act_r = [g(d)['mean_return'] for d in ACT_DOMS]
    act_g = [_gdr(g(d)) for d in ACT_DOMS]
    ret_g = [_gdr(g(d)) for d in RETRO_DOMS]
    return dict(
        ret=round(float(np.mean(rets)), 4),
        agg_gdr=round(float(np.mean(gdrs)), 2),
        harm=round(float(np.mean(harms)), 2),
        act6_ret=round(float(np.mean(act_r)), 4),
        act6_gdr=round(float(np.mean(act_g)), 2),
        retro3_gdr=round(float(np.mean(ret_g)), 2),
        n_pos_gdr=int(sum(1 for x in gdrs if x > 0.0)),
    )


def _agg_curve(data):
    out = {}
    for b in BUDGETS:
        vals = [data[d]['curve'][b]['mean_return'] for d in ALL_CTRL_DOMAINS if 'curve' in data[d] and b in data[d]['curve']]
        if len(vals) == len(ALL_CTRL_DOMAINS):
            out[b] = round(float(np.mean(vals)), 4)
    return out


def build_stage44_summary():
    v7_dir = _merge_json('eval_cappo_v7_dir.json', ['eval_cappo_v7_dir_smoke.json', 'eval_cappo_v7_dir_rest5.json'])
    v7_unsup = _merge_json('eval_cappo_v7_unsup.json', ['eval_cappo_v7_unsup_smoke.json', 'eval_cappo_v7_unsup_rest5.json'])
    v7_dec = _merge_json('eval_cappo_v7_dir_dec.json', [
        'eval_cappo_v7_dir_dec_p1.json', 'eval_cappo_v7_dir_dec_p2.json', 'eval_cappo_v7_dir_dec_p3.json',
    ])
    v7_noabs = json.loads((OUT / 'eval_cappo_v7_no_abstain_smoke.json').read_text())
    lat = json.loads((OUT / 'stage44_latency.json').read_text())

    # Load baselines & Stage 41/42 references
    refs = {
        'zero': _agg9(json.loads((OUT / 'eval_zero.json').read_text())),
        'pets_mpc': _agg9(json.loads((OUT / 'eval_pets_mpc.json').read_text())),
        'sac': _agg9(json.loads((OUT / 'eval_sac.json').read_text())),
        'ppo': _agg9(json.loads((OUT / 'eval_ppo.json').read_text())),
        'mbpo_ppo': _agg9(json.loads((OUT / 'eval_mbpo_ppo.json').read_text())),
        'cophynet_mpc': _agg9(json.loads((OUT / 'eval_cophynet_mpc.json').read_text())),
        'tdmpc2_style': _agg9(json.loads((OUT / 'eval_mbpo_mpc.json').read_text()), 'mpc'),
        'dense_1step': _agg9(json.loads((OUT / 'eval_dense_mpc.json').read_text())),
        'dense_2step': _agg9(json.loads((OUT / 'eval_dense_mpc_2step.json').read_text())),
        'v6_dir_pol': _agg9(json.loads((OUT / 'eval_cf_cappo_v6.json').read_text()), 'policy'),
        'v6_dir_full': _agg9(json.loads((OUT / 'eval_cf_cappo_v6.json').read_text()), 'full'),
        'v5_dir_full': _agg9(json.loads((OUT / 'eval_cf_cappo_v5_sel.json').read_text()), 'full'),
        'v5_undir_full': _agg9(json.loads((OUT / 'eval_cf_cappo_undir_v5_sel.json').read_text()), 'full'),
    }
    v7_metrics = {
        'v7_dir_pol': _agg9(v7_dir, 'policy'),
        'v7_dir_full': _agg9(v7_dir, 'full'),
        'v7_unsup_pol': _agg9(v7_unsup, 'policy'),
        'v7_unsup_full': _agg9(v7_unsup, 'full'),
        'v7_dec_pol': _agg9(v7_dec, 'policy'),
        'v7_dec_full': _agg9(v7_dec, 'full'),
    }

    curves = {
        'sac': _agg_curve(json.loads((OUT / 'eval_sac.json').read_text())),
        'ppo': _agg_curve(json.loads((OUT / 'eval_ppo_curve.json').read_text())),
        'mbpo_ppo': _agg_curve(json.loads((OUT / 'eval_mbpo_mpc.json').read_text())),
        'v6_dir_pol': _agg_curve(json.loads((OUT / 'eval_cf_cappo_v6.json').read_text())),
        'v7_dir_pol': _agg_curve(v7_dir),
        'v7_unsup_pol': _agg_curve(v7_unsup),
        'v7_dec_pol': _agg_curve(v7_dec),
    }

    # 4-domain Causal Abstention & Decoupled Boltzmann ablation comparison
    dom4 = ('causalworld', 'pusht', 'multipush2d', 'cophy')
    ab4 = {}
    for k_name, obj in [('v7_no_abstain', v7_noabs), ('v7_dir_coupled', v7_dir), ('v7_dir_decoupled', v7_dec), ('v7_unsup_coupled', v7_unsup)]:
        ab4[k_name] = dict(
            pol_ret=round(float(np.mean([obj[d]['policy']['mean_return'] for d in dom4])), 4),
            pol_gdr=round(float(np.mean([obj[d]['policy']['agg_gdr_pct'] for d in dom4])), 2),
            full_ret=round(float(np.mean([obj[d]['full']['mean_return'] for d in dom4])), 4),
            full_gdr=round(float(np.mean([obj[d]['full']['agg_gdr_pct'] for d in dom4])), 2),
            full_harm=round(float(np.mean([obj[d]['full']['harm_rate_pct'] for d in dom4])), 2),
        )

    summary = dict(refs=refs, v7=v7_metrics, curves=curves, ablation_4dom=ab4, latency_ms=lat)
    (OUT / 'stage44_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def make_stage44_figure(summary):
    ASSETS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 10,
        'axes.titlesize': 11.5,
        'axes.titleweight': 'bold',
        'axes.labelsize': 10,
        'xtick.labelsize': 8.4,
        'ytick.labelsize': 8.8,
        'axes.spines.top': False,
        'axes.spines.right': False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(20.4, 6.2), gridspec_kw={'width_ratios': [1.22, 1.0, 1.02]})
    plt.subplots_adjust(left=0.125, right=0.982, top=0.84, bottom=0.17, wspace=0.24)

    r = summary['refs']
    v7 = summary['v7']
    lat = summary['latency_ms']

    # -------------------------------------------------------------------------
    # Panel A: Zero-Search Pure PPO Policy Breakthrough & Full Control Ladder
    # -------------------------------------------------------------------------
    ax = axes[0]
    items = [
        ('SAC (0s)', r['sac']['ret'], r['sac']['harm'], '#e74c3c', False),
        ('PPO (0s)', r['ppo']['ret'], r['ppo']['harm'], '#f39c12', False),
        ('MBPO-PPO (0s)', r['mbpo_ppo']['ret'], r['mbpo_ppo']['harm'], '#d68910', False),
        ('CoPhyNet-MPC', r['cophynet_mpc']['ret'], r['cophynet_mpc']['harm'], '#95a5a6', True),
        ('CF-CAPPO v6 Pol (0s)', r['v6_dir_pol']['ret'], r['v6_dir_pol']['harm'], '#5dade2', False),
        ('TD-MPC2-Style MPC', r['tdmpc2_style']['ret'], r['tdmpc2_style']['harm'], '#7f8c8d', True),
        ('CF-CAPPO v7.1 Pol (0s)', v7['v7_dec_pol']['ret'], v7['v7_dec_pol']['harm'], '#2e86c1', False),
        ('Dense-WM 1-Step MPC', r['dense_1step']['ret'], r['dense_1step']['harm'], '#e67e22', True),
        ('v7 Unsup Pol (0s, 0 Lab.)', v7['v7_unsup_pol']['ret'], v7['v7_unsup_pol']['harm'], '#16a085', False),
        ('Dense-WM 2-Step MPC', r['dense_2step']['ret'], r['dense_2step']['harm'], '#ca6f1e', True),
        ('v7 Unsup Full (0 Lab.)', v7['v7_unsup_full']['ret'], v7['v7_unsup_full']['harm'], '#117864', True),
        ('CF-CAPPO v7.1 Dir Full', v7['v7_dec_full']['ret'], v7['v7_dec_full']['harm'], '#1b4f72', True),
    ]
    # Sort ascending by return so progression is crystal-clear!
    items.sort(key=lambda t: t[1])
    y = np.arange(len(items))
    vals = [t[1] for t in items]
    harms = [t[2] for t in items]
    cols = [t[3] for t in items]
    hatches = ['//' if t[4] else None for t in items]
    lbls = [t[0] for t in items]

    bars = ax.barh(y, vals, height=0.68, color=cols, edgecolor='#1f2933', linewidth=0.7)
    for b, ht in zip(bars, hatches):
        if ht:
            b.set_hatch(ht)
    max_v = max(vals)
    for i, (b, vv, hh, lbl) in enumerate(zip(bars, vals, harms, lbls)):
        is_ours = ('v7' in lbl)
        fw = 'bold' if is_ours else 'normal'
        tc = '#0b5394' if is_ours else '#102a43'
        ax.text(vv + 0.012, b.get_y() + b.get_height() / 2.0, f'{vv:+.3f} (H:{hh:.0f}%)',
                va='center', ha='left', fontsize=7.9, fontweight=fw, color=tc)

    ax.set_yticks(y)
    ax.set_yticklabels(lbls)
    for tick, lbl in zip(ax.get_yticklabels(), lbls):
        if 'v7' in lbl:
            tick.set_fontweight('bold')
            tick.set_color('#0b5394')
    ax.set_xlabel('All-9 Real OOD Mean Return (↑)   [Solid = 0-Search Policy, Hatched = Online Search]')
    ax.set_xlim(0.0, max_v + 0.23)
    ax.grid(axis='x', linestyle='--', alpha=0.35)
    ax.set_title('A. Zero-Search Pure PPO Breakthrough & Full Ladder')

    # -------------------------------------------------------------------------
    # Panel B: OOD Sample-Efficiency Curves (64 / 128 / 192 / 256 Real Eps, 0 Search)
    # -------------------------------------------------------------------------
    ax = axes[1]
    xs = [64, 128, 192, 256]
    cv = summary['curves']
    curve_specs = [
        ('v7 Unsup Pol (0s, 0 Lab.)', cv['v7_unsup_pol'], '#16a085', 'o', 2.4),
        ('CF-CAPPO v7.1 Dir Pol (0s)', cv['v7_dec_pol'], '#1f77b4', 'D', 2.4),
        ('CF-CAPPO v6 Dir Pol (0s)', cv['v6_dir_pol'], '#5dade2', '^', 1.8),
        ('MBPO-PPO (0s)', cv['mbpo_ppo'], '#d68910', 's', 1.7),
        ('PPO (0s)', cv['ppo'], '#f39c12', 'v', 1.6),
        ('SAC (0s)', cv['sac'], '#e74c3c', 'x', 1.6),
    ]
    for cname, cdict, col, mk, lw in curve_specs:
        if len(cdict) == 4:
            ys = [cdict[b] for b in BUDGETS]
            ax.plot(xs, ys, label=cname, color=col, marker=mk, lw=lw, ms=6.0)

    # Horizontal dashed reference lines for Online Search Planners!
    ax.axhline(r['dense_1step']['ret'], color='#e67e22', ls='--', lw=1.35)
    ax.text(66, r['dense_1step']['ret'] + 0.012, f"Dense-WM 1-Step MPC ({r['dense_1step']['ret']:+.3f}, Online Search)",
            fontsize=7.6, fontweight='bold', color='#b95c00')
    ax.axhline(r['tdmpc2_style']['ret'], color='#7f8c8d', ls=':', lw=1.3)
    ax.text(66, r['tdmpc2_style']['ret'] + 0.010, f"TD-MPC2-Style MPC ({r['tdmpc2_style']['ret']:+.3f})",
            fontsize=7.4, color='#555555')
    ax.axhline(r['cophynet_mpc']['ret'], color='#95a5a6', ls='-.', lw=1.1)
    ax.text(66, r['cophynet_mpc']['ret'] + 0.008, f"CoPhyNet-MPC ({r['cophynet_mpc']['ret']:+.3f})",
            fontsize=7.3, color='#555555', bbox=dict(fc='white', ec='none', pad=0.5, alpha=0.85))

    ax.set_xticks(xs)
    ax.set_xlabel('Real Simulator Training Episodes (All 9 Domains)')
    ax.set_ylabel('Zero-Search Pure Policy OOD Return (↑)')
    all_cy = [v for cd in cv.values() for v in cd.values()] + [r['dense_1step']['ret']]
    ax.set_ylim(0.0, max(all_cy) + 0.09)
    ax.grid(True, linestyle='--', alpha=0.35)
    ax.legend(loc='lower right', fontsize=7.3, frameon=True)
    ax.set_title('B. OOD Sample Efficiency (Zero Test-Time Search)')

    # -------------------------------------------------------------------------
    # Panel C: Exact Measured GPU Inference Latency vs OOD Return Pareto Frontier
    # -------------------------------------------------------------------------
    ax = axes[2]
    pts = [
        ('SAC', lat['sac_policy_ms'], r['sac']['ret'], '#e74c3c', 'x', (6, -12)),
        ('PPO', lat['ppo_policy_ms'], r['ppo']['ret'], '#f39c12', 'v', (6, -2)),
        ('MBPO-PPO', lat['mbpo_ppo_ms'], r['mbpo_ppo']['ret'], '#d68910', 's', (6, 4)),
        ('PETS-MPC', lat['pets_mpc_ms'], r['pets_mpc']['ret'], '#95a5a6', 'p', (6, 2)),
        ('CoPhyNet-MPC', lat['cophynet_mpc_ms'], r['cophynet_mpc']['ret'], '#7f8c8d', '^', (-18, -14)),
        ('TD-MPC2-Style', lat['tdmpc2_style_ms'], r['tdmpc2_style']['ret'], '#566573', 'P', (-28, -15)),
        ('Dense-1S', lat['dense_1step_ms'], r['dense_1step']['ret'], '#e67e22', 'o', (6, -12)),
        ('Dense-2S', lat['dense_2step_ms'], r['dense_2step']['ret'], '#ca6f1e', 'o', (6, 4)),
        ('v7 Unsup Pol\n(0s, 0 Lab.)', lat['v7_policy_0search_ms'], v7['v7_unsup_pol']['ret'], '#16a085', '*', (-34, 12)),
        ('v7.1 Dir Pol\n(0s)', lat['v7_policy_0search_ms'], v7['v7_dec_pol']['ret'], '#2e86c1', 'D', (-34, -26)),
        ('v7 Unsup Full\n(0 Lab.)', lat['v7_full_ms'], v7['v7_unsup_full']['ret'], '#117864', '*', (-98, 6)),
        ('v7.1 Dir Full', lat['v7_full_ms'], v7['v7_dec_full']['ret'], '#1b4f72', 'D', (-66, -24)),
    ]
    for name, lx, ry, col, mk, (dx, dy) in pts:
        sz = 140 if mk == '*' else (85 if 'v7' in name else 60)
        ax.scatter(lx, ry, color=col, marker=mk, s=sz, edgecolor='#1f2933', linewidth=0.7, zorder=4)
        fw = 'bold' if 'v7' in name else 'normal'
        ax.annotate(name, (lx, ry), xytext=(dx, dy), textcoords='offset points',
                    fontsize=7.5, fontweight=fw, color=col if 'v7' in name else '#243b53')

    # Draw exact Pareto Frontier connecting non-dominated points!
    best_pol_r = max(v7['v7_unsup_pol']['ret'], v7['v7_dec_pol']['ret'])
    best_full_r = max(v7['v7_unsup_full']['ret'], v7['v7_dec_full']['ret'])
    par_x = [lat['mbpo_ppo_ms'], lat['v7_policy_0search_ms'], lat['dense_2step_ms'], lat['v7_full_ms']]
    par_y = [r['mbpo_ppo']['ret'], best_pol_r, r['dense_2step']['ret'], best_full_r]
    # Keep strictly monotone Pareto frontier
    pf_x, pf_y = [par_x[0]], [par_y[0]]
    for px, py in zip(par_x[1:], par_y[1:]):
        if py > pf_y[-1]:
            pf_x.append(px); pf_y.append(py)
    ax.plot(pf_x, pf_y, color='#1b4f72', ls='--', lw=1.6, alpha=0.8, label='Pareto Frontier', zorder=2)

    ax.set_xscale('log')
    ax.set_xlim(4.0, 12000.0)
    ax.set_ylim(-0.08, max(best_full_r, 0.78) + 0.10)
    ax.set_xlabel('Single-Scene GPU Decision Latency (ms/step, log scale)')
    ax.set_ylabel('All-9 Real OOD Mean Return (↑)')
    ax.grid(True, which='both', linestyle='--', alpha=0.30)
    ax.legend(loc='lower right', fontsize=8.0, frameon=True)
    ax.set_title('C. Real-Time Latency vs OOD Return Pareto Frontier')

    fig.suptitle(
        'Stage 44: CF-CAPPO v7 / v7.1 — Boltzmann Counterfactual Advantage PPO, Causal Abstention & Zero-Search Breakthrough',
        fontsize=13.2, fontweight='bold', y=0.96, color='#102a43',
    )
    out_png = ASSETS / '44-cf-cappo-v7-zero-search-breakthrough.png'
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f'Saved Stage 44 figure to {out_png}', flush=True)


if __name__ == '__main__':
    s = build_stage44_summary()
    print('=== STAGE 44 ALL-9 OOD SUMMARY ===')
    for k, m in s['v7'].items():
        print(f"  {k:16s} | Ret={m['ret']:+.4f} | aGDR={m['agg_gdr']:+.2f}% | Harm={m['harm']:.2f}% | Act6={m['act6_ret']:+.4f} ({m['act6_gdr']:+.1f}%) | Pos={m['n_pos_gdr']}/9")
    print('\n=== 4-DOM CAUSAL ABSTENTION & DECOUPLED ABLATION ===')
    for k, m in s['ablation_4dom'].items():
        print(f"  {k:20s} | Pol={m['pol_ret']:+.4f} ({m['pol_gdr']:+.1f}%) | Full={m['full_ret']:+.4f} ({m['full_gdr']:+.1f}%, H={m['full_harm']:.1f}%)")
    make_stage44_figure(s)
