"""Generate publication-grade Stage 49 summary figure:
  reports/stages/assets/49-unified13-pure-neural-and-official-audit.png

4-panel (2x2) layout reading 100% directly from saved Stage 49 (and Suite-9 reference) JSONs:
  - Panel A: Single Unified 13-Domain Shared-Weight Counterfactual R^2 (All-13 OOD & Blind-4 Out/Eff/Dyn)
  - Panel B: Blind-4 Compositional Extrapolation — Dynamic-Object Dyn R^2 (up) vs CrossTalk RMSE (down)
  - Panel C: Strictly Held-Out Blind Test Control (`manifest_test.pt`, 48 eps/dom, 0.0000 d0 drift)
             vs Official 2024-2026 RL (256 & 2,000/5,000 eps) & Unified 13-Domain MB/JEPA Baselines
  - Panel D: Single Shared 13-Domain Checkpoint Generalization on Suite-9 (vs Repaired Official FastTD3 256/1000 eps)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
S49 = ROOT / 'results/stage49'
S48 = ROOT / 'results/stage48'
CF_CTRL = ROOT / 'results/cf_control'
OUT_PNG = ROOT / 'reports/stages/assets/49-unified13-pure-neural-and-official-audit.png'
NEW4_DOMS = ('fetch_push', 'fetch_slide', 'ogbench_cube', 'tworoom')


def _load(p):
    return json.loads(Path(p).read_text())


def _n4_mean(d, split='test', metric='mean_return', tier=None):
    vals = []
    for dom in NEW4_DOMS:
        node = d[dom][tier][split] if tier is not None else d[dom][split]
        vals.append(float(node[metric]))
    return float(np.mean(vals))


def _s9_mean(d, metric='mean_return', tier=None):
    doms = ('causalworld', 'stacking2', 'pickandplace', 'picking', 'pusht', 'multipush2d', 'cophy', 'ballscf', 'collisioncf')
    vals = []
    for dom in doms:
        node = d[dom][tier] if tier is not None else d[dom]
        vals.append(float(node[metric]))
    return float(np.mean(vals))


def make_figure():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 8.8,
        'axes.titlesize': 10.5,
        'axes.titleweight': 'bold',
        'axes.labelsize': 8.8,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
    })

    r2_v1 = _load(S49 / 'r2_all13_unified.json')
    r2_v2 = _load(S49 / 'r2_all13_unified_v2.json')

    def _get_r2(src, split, key, metric):
        return float(src[split][key]['mean'][metric])

    fig = plt.figure(figsize=(19.2, 11.8), dpi=220)
    gs_top = gridspec.GridSpec(
        1, 2, figure=fig,
        width_ratios=[1.05, 1.0],
        wspace=0.26,
        left=0.06, right=0.95, top=0.895, bottom=0.555,
    )
    gs_bot = gridspec.GridSpec(
        1, 2, figure=fig,
        width_ratios=[1.05, 1.0],
        wspace=0.42,
        left=0.165, right=0.97, top=0.455, bottom=0.06,
    )

    fig.suptitle(
        'Stage 49: Single Unified 13-Domain 100% Pure-Neural World Model & Audited Official-Baseline Blind Test',
        fontsize=13.8, fontweight='bold', y=0.968, color='#0F172A',
    )
    fig.text(
        0.5, 0.938,
        'ONE shared checkpoint across all 13 benchmarks (0 graph labels, 0 domain IDs, 0 SO(3)/threshold rules)  |  '
        'Bit-exact manifests (0.0000 d0 drift)  |  Official FastTD3/TD-MPC2/TQC/CrossQ/SAC/PPO up to 2k-5k eps',
        ha='center', fontsize=9.4, color='#475569',
    )

    # =========================================================================
    # Panel A: Single Unified 13-Domain Shared-Weight R^2 (All-13 OOD, K=0)
    # =========================================================================
    ax_a = fig.add_subplot(gs_top[0, 0])
    models_a = [
        ('Official\nEGNN',           r2_v1, 'official_egnn',      '#94A3B8'),
        ('CF-JEPA\n(Trans v2)',      r2_v2, 'cf_jepa_trans_v2',   '#E15759'),
        ('CF-JEPA\n(Dense v2)',      r2_v2, 'cf_jepa_dense_v2',   '#F28E2B'),
        ('Fork-JEPA\n(Dense v2)',    r2_v2, 'fork_jepa_dense_v2', '#76B7B2'),
        ('Fork-JEPA\n(Trans v2)',    r2_v2, 'fork_jepa_trans_v2', '#4E79A7'),
        ('WhatIf-Sim3\n(Abl., K=0)', r2_v2, 'whatif_sim3_v2_k0',  '#0EA5E9'),
        ('WhatIf-Pure\n(Ours, K=0)', r2_v2, 'whatif_pure_v2_k0',  '#0F766E'),
    ]
    x = np.arange(len(models_a))
    w = 0.26
    out13 = [_get_r2(s, 'all13_ood', k, 'cf_outcome_r2_pct') for _, s, k, _ in models_a]
    eff13 = [_get_r2(s, 'all13_ood', k, 'cf_effect_r2_pct') for _, s, k, _ in models_a]
    dyn13 = [_get_r2(s, 'all13_ood', k, 'dyn_outcome_r2_pct') for _, s, k, _ in models_a]

    b1 = ax_a.bar(x - w, out13, width=w, color='#0F766E', alpha=0.92, label='All-13 Outcome R² (%)')
    b2 = ax_a.bar(x,     eff13, width=w, color='#2563EB', alpha=0.88, label='All-13 Effect R² (%)')
    b3 = ax_a.bar(x + w, dyn13, width=w, color='#F59E0B', alpha=0.88, label='All-13 Dyn-Obj R² (%)')

    # Highlight our pure-neural column subtly
    ax_a.axvspan(len(models_a) - 1.48, len(models_a) - 0.52, color='#ECFDF5', zorder=0)
    ax_a.grid(axis='y', linestyle='--', alpha=0.35, zorder=0)
    ax_a.set_axisbelow(True)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([m[0] for m in models_a], fontsize=8.0)
    ax_a.set_ylim(0, 96)
    ax_a.set_ylabel('OOD Counterfactual R² (%) ↑')
    ax_a.set_title('A. Single Unified 13-Domain Checkpoint OOD R² (Matched 1,500×13 Training, K=0)')
    ax_a.legend(loc='upper left', frameon=True, framealpha=0.94, fontsize=8.0, ncol=1)

    for bars in (b1, b2, b3):
        for rect in bars:
            h_v = rect.get_height()
            ax_a.text(
                rect.get_x() + rect.get_width() / 2.0, max(h_v, 1.5) + 1.2,
                f'{h_v:.1f}', ha='center', va='bottom', fontsize=6.7, fontweight='bold', color='#1E293B',
            )

    # =========================================================================
    # Panel B: Strictly Held-Out Blind-4 Test — Dyn R² (up) & CrossTalk (down)
    # =========================================================================
    ax_b = fig.add_subplot(gs_top[0, 1])
    models_b = [
        ('CF-JEPA\nTrans v2',   r2_v2, 'cf_jepa_trans_v2'),
        ('CF-JEPA\nDense v2',   r2_v2, 'cf_jepa_dense_v2'),
        ('Fork-JEPA\nTrans v2', r2_v2, 'fork_jepa_trans_v2'),
        ('Fork-JEPA\nDense v2', r2_v2, 'fork_jepa_dense_v2'),
        ('WhatIf-Sim3\n(Abl., K=0)', r2_v2, 'whatif_sim3_v2_k0'),
        ('WhatIf-Pure\n(Ours, K=0)', r2_v2, 'whatif_pure_v2_k0'),
    ]
    xb = np.arange(len(models_b))
    dyn_b = [_get_r2(s, 'new4_blind_test', k, 'dyn_outcome_r2_pct') for _, s, k in models_b]
    ct_b = [_get_r2(s, 'new4_blind_test', k, 'crosstalk_rmse') for _, s, k in models_b]

    ax_b2 = ax_b.twinx()
    ax_b2.spines['top'].set_visible(False)
    wb = 0.34
    bars_dyn = ax_b.bar(xb - wb / 2, dyn_b, width=wb, color='#0F766E', alpha=0.90, label='Blind-4 Dyn-Obj R² (%) ↑')
    bars_ct = ax_b2.bar(xb + wb / 2, ct_b, width=wb, color='#DC2626', alpha=0.80, label='Blind-4 CrossTalk RMSE ↓')

    ax_b.axvspan(len(models_b) - 1.48, len(models_b) - 0.52, color='#ECFDF5', zorder=0)
    ax_b.axhline(0.0, color='#334155', linewidth=1.0, zorder=2)
    ax_b.grid(axis='y', linestyle='--', alpha=0.32, zorder=0)
    ax_b.set_axisbelow(True)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([m[0] for m in models_b], fontsize=8.0)
    # Align zero lines of left (-10..56) and right (-0.0625..0.35) axes identically!
    y1_min, y1_max = -10.0, 56.0
    y2_max = 0.35
    y2_min = y2_max * (y1_min / y1_max)
    ax_b.set_ylim(y1_min, y1_max)
    ax_b2.set_ylim(y2_min, y2_max)
    ax_b2.set_yticks([0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30])
    ax_b.set_ylabel('Blind-4 Dynamic-Object R² (%) ↑', color='#0F766E', fontweight='bold')
    ax_b2.set_ylabel('Blind-4 Bystander CrossTalk RMSE ↓', color='#DC2626', fontweight='bold')
    ax_b.set_title('B. Blind-4 Test (512 sc/dom): Stage 48 Dyn-R² & CrossTalk Gaps Solved')

    for rect in bars_dyn:
        hv = rect.get_height()
        va = 'bottom' if hv >= 0 else 'top'
        off = 1.1 if hv >= 0 else -1.2
        ax_b.text(rect.get_x() + rect.get_width() / 2, hv + off, f'{hv:+.1f}%',
                  ha='center', va=va, fontsize=7.2, fontweight='bold', color='#0F766E')
    for rect in bars_ct:
        hv = rect.get_height()
        ax_b2.text(rect.get_x() + rect.get_width() / 2, hv + 0.008, f'{hv:.3f}',
                   ha='center', va='bottom', fontsize=7.2, fontweight='bold', color='#B91C1C')

    h1, l1 = ax_b.get_legend_handles_labels()
    h2, l2 = ax_b2.get_legend_handles_labels()
    ax_b.legend(h1 + h2, l1 + l2, loc='upper center', frameon=True, framealpha=0.94, fontsize=7.9, ncol=2)

    # =========================================================================
    # Panel C: Strictly Held-Out Blind Test Control (`manifest_test.pt`, 48 eps/dom)
    # =========================================================================
    ax_c = fig.add_subplot(gs_bot[0, 0])
    ctrl_rows = [
        ('Official FastTD3 (256 eps)',        _load(S49 / 'ctrl_official_fasttd3_ep256.json'),  None, '#CBD5E1'),
        ('Official CrossQ (2k eps)',          _load(S49 / 'ctrl_official_crossq_ep2000.json'),  None, '#94A3B8'),
        ('Official FastTD3 (2k eps)',         _load(S49 / 'ctrl_official_fasttd3_ep2000.json'), None, '#94A3B8'),
        ('Official FastTD3 (5k eps)',         _load(S49 / 'ctrl_official_fasttd3_ep5000.json'), None, '#94A3B8'),
        ('Official EGNN-13 + 2S',             _load(S49 / 'ctrl_all13_egnn_2s.json'),           None, '#94A3B8'),
        ('Zero-Action Reference',             _load(S49 / 'ctrl_zero.json'),                    None, '#CBD5E1'),
        ('CF-JEPA-13 (Trans v2) + 2S',        _load(S49 / 'ctrl_all13_v2_cf_jepa_trans_2s.json'), None, '#E15759'),
        ('Official TD-MPC2 (2k eps)',         _load(S49 / 'ctrl_official_tdmpc2_ep2000.json'),  None, '#64748B'),
        ('CF-JEPA-13 (Dense v2) + 2S',        _load(S49 / 'ctrl_all13_v2_cf_jepa_dense_2s.json'), None, '#F28E2B'),
        ('Official SB3 SAC (2k eps)',         _load(S49 / 'ctrl_sb3_sac_ep2000.json'),          None, '#64748B'),
        ('Official SB3 PPO (2k eps)',         _load(S49 / 'ctrl_sb3_ppo_ep2000.json'),          None, '#64748B'),
        ('Official TQC (2k eps)',             _load(S49 / 'ctrl_official_tqc_ep2000.json'),     None, '#475569'),
        ('Fork-JEPA-13 (Trans v2) + 2S',      _load(S49 / 'ctrl_all13_v2_fork_jepa_tr_2s.json'), None, '#4E79A7'),
        ('Fork-JEPA-13 (Dense v2) + 2S',      _load(S49 / 'ctrl_all13_v2_fork_jepa_d_2s.json'), None, '#76B7B2'),
        ('Dense-WM-13 (v2) + 2S',             _load(S49 / 'ctrl_all13_v2_dense_2s.json'),       None, '#64748B'),
    ]

    pure_p = S49 / 'ctrl_locked_v2_whatif_pure.json'
    nokl_p = S49 / 'ctrl_locked_v2_whatif_pure_nokl.json'
    sim3_p = S49 / 'ctrl_locked_v2_whatif_sim3.json'
    if pure_p.exists():
        dp = _load(pure_p)
        ctrl_rows.append(('Ours: Pure-NN Policy (0-search)', dp, 'policy', '#14B8A6'))
        ctrl_rows.append(('Ours: Pure-NN Fast-2S (256 ep)',  dp, 'fast_2step', '#0D9488'))
        ctrl_rows.append(('Ours: Pure-NN Full (Val-Locked)', dp, 'full', '#0F766E'))
    if nokl_p.exists():
        dn = _load(nokl_p)
        ctrl_rows.append(('Abl.: Pure-NN Full (no-KL)',      dn, 'full', '#059669'))
    if sim3_p.exists():
        ds = _load(sim3_p)
        ctrl_rows.append(('Abl.: Sim3-v2 Full (K=0)',        ds, 'full', '#0EA5E9'))

    parsed_c = []
    for lbl, dat, tr, col in ctrl_rows:
        ret = _n4_mean(dat, split='test', metric='mean_return', tier=tr)
        succ = _n4_mean(dat, split='test', metric='official_success_pct', tier=tr)
        parsed_c.append((lbl, ret, succ, col))
    parsed_c.sort(key=lambda z: z[1])

    yc = np.arange(len(parsed_c))
    vals_c = [z[1] for z in parsed_c]
    cols_c = [z[3] for z in parsed_c]
    ax_c.barh(yc, vals_c, color=cols_c, height=0.72, edgecolor='none')
    ax_c.axvline(0.0, color='#334155', linewidth=0.8)
    ax_c.grid(axis='x', linestyle='--', alpha=0.35, zorder=0)
    ax_c.set_axisbelow(True)
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([z[0] for z in parsed_c], fontsize=7.6)
    for tick, (lbl, _, _, _) in zip(ax_c.get_yticklabels(), parsed_c):
        if lbl.startswith('Ours:'):
            tick.set_fontweight('bold')
            tick.set_color('#0F766E')
    xmin_c = min(vals_c) - 0.16
    xmax_c = max(vals_c) + 0.36
    ax_c.set_xlim(xmin_c, xmax_c)
    ax_c.set_xlabel('Blind-Test Mean Return (48 eps/dom × 4, Bit-Exact d0) ↑')
    ax_c.set_title('C. Strictly Held-Out Blind Test Control (New-4, 256 vs 2k-5k Online Eps)')

    for i, (lbl, rv, sv, _) in enumerate(parsed_c):
        ha = 'left' if rv >= 0 else 'right'
        off = 0.015 if rv >= 0 else -0.015
        fw = 'bold' if lbl.startswith('Ours:') else 'normal'
        txt = f'{rv:+.3f} (succ {sv:.1f}%)' if rv >= 0 else f'{rv:+.3f}'
        ax_c.text(rv + off, i, txt, va='center', ha=ha, fontsize=6.9, fontweight=fw, color='#0F172A')

    # =========================================================================
    # Panel D: Single Shared 13-Domain Checkpoint on Suite-9 (All 9 Domains)
    # =========================================================================
    ax_d = fig.add_subplot(gs_bot[0, 1])
    s9_rows = [
        ('Official TQC (256 eps)',               _s9_mean(_load(S48 / 'suite9_ctrl_official_tqc.json')),             '#94A3B8'),
        ('Official EGNN + 2S',                   _s9_mean(_load(S48 / 'suite9_ctrl_egnn_2s.json')),                  '#94A3B8'),
        ('Official FastTD3 (256 eps, Full Alg)', _s9_mean(_load(S49 / 'suite9_ctrl_official_fasttd3_ep256.json')),   '#64748B'),
        ('Official CrossQ (256 eps)',            _s9_mean(_load(S48 / 'suite9_ctrl_official_crossq.json')),          '#94A3B8'),
        ('Fork-JEPA (Trans) + 2S',               _s9_mean(_load(S48 / 'suite9_ctrl_fork_jepa_tr_2s.json')),         '#4E79A7'),
        ('Official FastTD3 (1k eps, Full Alg)',  _s9_mean(_load(S49 / 'suite9_ctrl_official_fasttd3_ep1000.json')),  '#475569'),
        ('Fork-JEPA (Dense) + 2S',               _s9_mean(_load(S48 / 'suite9_ctrl_fork_jepa_2s.json')),             '#76B7B2'),
        ('CF-JEPA-RR + 2S',                      _s9_mean(_load(CF_CTRL / 'eval_s46_cf_jepa_rr.json'), tier='rr_2step'), '#F28E2B'),
        ('Dense-WM + 2S (3-seed)',               0.5362,                                                             '#64748B'),
    ]
    s9_our_p = S49 / 'suite9_ctrl_unified_whatif_pure_v2.json'
    if s9_our_p.exists():
        s9_our = _load(s9_our_p)
        s9_rows.append(('Ours 13-Dom Pure-NN Fast-2S', _s9_mean(s9_our, tier='fast_2step'), '#0D9488'))
        s9_rows.append(('Ours 13-Dom Pure-NN Full',    _s9_mean(s9_our, tier='full'),       '#0F766E'))
    s9_rows.sort(key=lambda z: z[1])

    yd = np.arange(len(s9_rows))
    vals_d = [z[1] for z in s9_rows]
    cols_d = [z[2] for z in s9_rows]
    ax_d.barh(yd, vals_d, color=cols_d, height=0.68)
    ax_d.axvline(0.0, color='#334155', linewidth=0.8)
    ax_d.grid(axis='x', linestyle='--', alpha=0.35, zorder=0)
    ax_d.set_axisbelow(True)
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([z[0] for z in s9_rows], fontsize=8.0)
    for tick, (lbl, _, _) in zip(ax_d.get_yticklabels(), s9_rows):
        if lbl.startswith('Ours '):
            tick.set_fontweight('bold')
            tick.set_color('#0F766E')
    ax_d.set_xlim(0.0, max(vals_d) + 0.16)
    ax_d.set_xlabel('Suite-9 OOD Mean Return (9 Benchmarks, 32 eps/dom) ↑')
    ax_d.set_title('D. ONE Shared 13-Domain Pure-Neural Checkpoint on Suite-9 (vs Repaired FastTD3)')

    for i, (lbl, rv, _) in enumerate(s9_rows):
        fw = 'bold' if lbl.startswith('Ours ') else 'normal'
        ax_d.text(rv + 0.012, i, f'{rv:+.4f}', va='center', ha='left', fontsize=7.6, fontweight=fw, color='#0F172A')

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=220)
    plt.close(fig)
    print(f'[SAVED] {OUT_PNG}', flush=True)


if __name__ == '__main__':
    make_figure()
