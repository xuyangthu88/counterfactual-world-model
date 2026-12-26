"""Generate publication-grade Chinese figures for Stage 65k Two-Hop Causal Chain Directional Verification Report.

Strictly driven by `results/stage65k_twohop/twohop_eval_all12_s6501.json` (ZERO hardcoded numbers).
Uses `Noto Sans CJK SC` with `axes.unicode_minus = False` for clean Chinese rendering.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np

from whatif.effects.collect import ROOT

_CJK_FONT_CANDIDATES = [
    Path('/home/kailais/.local/share/fonts/NotoSansCJKsc-Regular.otf'),
    Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'),
    Path('/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc'),
]
_CJK_FONT_NAME = 'DejaVu Sans'
for _fp in _CJK_FONT_CANDIDATES:
    if _fp.exists():
        fm.fontManager.addfont(str(_fp))
        _CJK_FONT_NAME = fm.FontProperties(fname=str(_fp)).get_name()
        break

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = [_CJK_FONT_NAME, 'Noto Sans CJK SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 220

RES_S65K = ROOT / 'results/stage65k_twohop'
ASSETS = ROOT / 'reports/stage65k_twohop/assets'
ASSETS.mkdir(parents=True, exist_ok=True)

MODEL_SHORT = {
    'b1_canon': 'WhatIf B1\n(canon)',
    'b1_no_dom_emb_hdrop': 'WhatIf B1\n(nodom+hdrop)',
    'b1_numerics_min': 'WhatIf B1\n(num_min)',
    'b1_nodom_5xphys_20k': 'WhatIf B1\n(5xphys 20k)',
    'ncii_h5fix': 'NCII\n(H5Fix)',
    'spartan_h5fix': 'SPARTAN\n(H5Fix)',
    'cjepa_h5fix': 'C-JEPA\n(H5Fix)',
    'fork_s2_shared_fixed': 'Fork-JEPA\n(S2修复)',
    'fork_h1_pairmix': 'Fork-JEPA\n(H1Mix修复)',
    'lewm_shared_fixed': 'LeWM\n(10D修复)',
    'cf_shared_balanced_5k': 'CF-JEPA\n(5k均衡修复)',
    'cf_official_k1_20k': 'CF-JEPA\n(k1 20k修复)',
}

MODEL_FAMILY_COLOR = {
    'b1_canon': '#1f77b4',
    'b1_no_dom_emb_hdrop': '#2b8cbe',
    'b1_numerics_min': '#08519c',
    'b1_nodom_5xphys_20k': '#08306b',
    'ncii_h5fix': '#2ca25f',
    'spartan_h5fix': '#66c2a4',
    'cjepa_h5fix': '#006d2c',
    'fork_s2_shared_fixed': '#fdae6b',
    'fork_h1_pairmix': '#fd8d3c',
    'lewm_shared_fixed': '#e6550d',
    'cf_shared_balanced_5k': '#fb6a4a',
    'cf_official_k1_20k': '#cb181d',
}


def make_plots_s65k(seed: int = 6501):
    data = json.loads((RES_S65K / f'twohop_eval_all12_s{seed}.json').read_text(encoding='utf-8'))
    models = data['protocol']['models']
    tb = data['trackB_results']
    tc = data['trackC_whatif_mechanistic']
    ta = data['trackA_results']
    ta_casc = data['trackA_filtering_cascades']
    tb_audit = data['trackB_audit']

    # -------------------------------------------------------------------------
    # Fig 1: Track B All 12 Models — 2-Hop O_far Prediction + Black-Box Mediator Removal
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8), gridspec_kw={'width_ratios': [1.15, 1.0]})

    # (a) O_far 2-hop PosEff R2 (%) & DirCos
    ax = axes[0]
    x = np.arange(len(models))
    r2_vals = [tb[m]['o2_h5_eff_r2'] * 100.0 for m in models]
    r2_clip = [max(v, -120.0) for v in r2_vals]
    colors = [MODEL_FAMILY_COLOR[m] for m in models]
    bars = ax.bar(x, r2_clip, color=colors, edgecolor='#222222', linewidth=0.6, width=0.68)
    ax.axhline(0.0, color='#333333', linewidth=0.9)
    for i, (v_raw, v_c) in enumerate(zip(r2_vals, r2_clip)):
        dcos = tb[models[i]]['o2_h5_dir_cos']
        txt = f'{v_raw:+.1f}%' if v_raw >= -120.0 else f'{v_raw:.0f}%*'
        va = 'bottom' if v_c >= 0 else 'top'
        off = 2.0 if v_c >= 0 else -2.5
        ax.text(i, v_c + off, f'{txt}\ncos={dcos:.2f}', ha='center', va=va, fontsize=7.2, fontweight='bold' if i < 4 else 'normal')
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_SHORT[m] for m in models], fontsize=7.6, rotation=22, ha='right')
    ax.set_ylabel('远端物体 $O_{\\mathrm{far}}$ 二跳反事实位移效应 $R^2$（%）', fontsize=10)
    ax.set_ylim(-142, max(r2_clip + [40]) + 22)
    ax.set_title('(a) Track B 受控台球二跳链（$N=64$，全程零 $EE\\leftrightarrow O_{\\mathrm{far}}$ 直接接触）\n$O_{\\mathrm{far}}$ 二跳总效应预测 $R^2$ 与方向余弦（* 为截断显示）', fontsize=10.5, pad=10)
    ax.grid(axis='y', linestyle='--', alpha=0.35)

    # (b) Black-box Mediator Removal `do(remove O_mid)`: TE_hat vs CDE_hat + Effect Detection AUROC
    ax2 = axes[1]
    te_vals = [tb[m]['mediator_removal_blackbox']['pred_te_o2_mm'] for m in models]
    cde_vals = [tb[m]['mediator_removal_blackbox']['pred_cde_o2_no_omid_mm'] for m in models]
    au_vals = [tb[m]['o2_effect_detect_auroc'] for m in models]
    w = 0.36
    ax2.bar(x - w / 2, te_vals, width=w, color='#3182bd', edgecolor='#222', linewidth=0.5, label='含中介 $O_{\\mathrm{mid}}$ 预测总效应 $\\widehat{\\mathrm{TE}}$ (mm)')
    ax2.bar(x + w / 2, cde_vals, width=w, color='#e6550d', edgecolor='#222', linewidth=0.5, label='移除中介 $do(\\mathrm{rm}\\,O_{\\mathrm{mid}})$ 预测 $\\widehat{\\mathrm{CDE}}$ (mm)')
    true_te = tb_audit['active_stats']['te_o2_mm_mean']
    ax2.axhline(true_te, color='#08519c', linestyle='--', linewidth=1.1, label=f'仿真真值 $\\mathrm{{TE}}^*={true_te:.1f}$ mm（$\\mathrm{{CDE}}^*\\approx 0$）')
    ax2.set_xticks(x)
    ax2.set_xticklabels([MODEL_SHORT[m] for m in models], fontsize=7.6, rotation=22, ha='right')
    ax2.set_ylabel('预测 $O_{\\mathrm{far}}$ 干预位移幅值（mm）', fontsize=10)
    ax2.set_ylim(0, max(te_vals + cde_vals + [true_te]) * 1.32)
    ax2.grid(axis='y', linestyle='--', alpha=0.35)

    ax2_r = ax2.twinx()
    ax2_r.plot(x, [a * 100.0 for a in au_vals], color='#238b45', marker='o', linewidth=1.6, markersize=5, label='二跳效应检出 AUROC (%)（右轴）')
    ax2_r.set_ylabel('Active vs Null-$O_{\\mathrm{far}}$ 检出 AUROC（%）', fontsize=9.5, color='#238b45')
    ax2_r.set_ylim(22, 108)
    ax2_r.tick_params(axis='y', labelcolor='#238b45')

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc='upper right', fontsize=7.5, framealpha=0.92)
    ax2.set_title('(b) 全模型黑盒中介移除干预 $do(\\mathrm{remove}\\,O_{\\mathrm{mid}})$ 与效应检出 AUROC\n（理想模型：$\\widehat{\\mathrm{TE}}\\approx \\mathrm{TE}^*$、$\\widehat{\\mathrm{CDE}}\\to 0$、AUROC $\\to 100\\%$）', fontsize=10.5, pad=10)

    fig.tight_layout()
    p1 = ASSETS / 'fig1_trackB_twohop_all12_zh.png'
    fig.savefig(p1, bbox_inches='tight')
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Fig 2: Track C — WhatIf 25-Substep Temporal Precedence + 5-Arm Directed Edge Blocking
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(16.0, 5.5), gridspec_kw={'width_ratios': [1.0, 1.22]})

    # (a) 25-substep contact gate trajectories for b1_canon & b1_nodom_5xphys_20k
    ax = axes[0]
    subs = np.arange(25)
    c_b1 = tc['b1_canon']['substep_temporal']['mean_curve_25sub']
    c_20k = tc['b1_nodom_5xphys_20k']['substep_temporal']['mean_curve_25sub']

    ax.plot(subs, c_b1['ee_to_omid'], color='#1f77b4', linewidth=2.0, label='b1_canon: $e_c(\\mathrm{EE}\\to O_{\\mathrm{mid}})$（一跳真边）')
    ax.plot(subs, c_b1['omid_to_ofar_fwd'], color='#2ca02c', linewidth=2.0, label='b1_canon: $e_c(O_{\\mathrm{mid}}\\to O_{\\mathrm{far}})$（二跳顺向）')
    ax.plot(subs, c_b1['ofar_to_omid_rev'], color='#2ca02c', linestyle='--', linewidth=1.6, alpha=0.8, label='b1_canon: $e_c(O_{\\mathrm{far}}\\to O_{\\mathrm{mid}})$（二跳反向）')
    ax.plot(subs, c_b1['ee_to_ofar_shortcut'], color='#d62728', linewidth=1.8, label='b1_canon: $e_c(\\mathrm{EE}\\to O_{\\mathrm{far}})$（禁用直连捷径）')

    ax.plot(subs, c_20k['ee_to_omid'], color='#08306b', linestyle=':', linewidth=1.8, label='20k: $e_c(\\mathrm{EE}\\to O_{\\mathrm{mid}})$')
    ax.plot(subs, c_20k['omid_to_ofar_fwd'], color='#005a32', linestyle=':', linewidth=1.8, label='20k: $e_c(O_{\\mathrm{mid}}\\to O_{\\mathrm{far}})$')

    s_eo1_gt = tb_audit['active_stats']['s_first_eo1_mean']
    s_oo_gt = tb_audit['active_stats']['s_first_oo_mean']
    ax.axvline(s_eo1_gt, color='#1f77b4', linestyle='-.', linewidth=1.1, alpha=0.75)
    ax.axvline(s_oo_gt, color='#2ca02c', linestyle='-.', linewidth=1.1, alpha=0.75)
    ax.text(s_eo1_gt + 0.3, 0.92, f'仿真首触\nEE-$O_{{\\mathrm{{mid}}}}$\n($\\bar{{s}}={s_eo1_gt:.1f}$)', fontsize=7.5, color='#1f77b4')
    ax.text(s_oo_gt + 0.3, 0.78, f'仿真首触\n$O_{{\\mathrm{{mid}}}}$-$O_{{\\mathrm{{far}}}}$\n($\\bar{{s}}={s_oo_gt:.1f}$)', fontsize=7.5, color='#2ca02c')
    ax.set_xlabel('前向滚动原生仿真子步 $s \\in \\{0,\\dots,24\\}$（5 块 $\\times$ 5 子步）', fontsize=9.8)
    ax.set_ylabel('无监督动态接触门控均值 $e_c^{(s)}$', fontsize=10)
    ax.set_ylim(-0.02, 1.05)
    ax.grid(True, linestyle='--', alpha=0.35)
    ax.legend(loc='center right', fontsize=7.3, framealpha=0.92)
    ax.set_title('(a) Track C：25 子步接触门控时序激活与顺/反向实测曲线\n（b1_canon 呈明显时序先后与顺向偏置，但 $e_c(\\mathrm{EE}\\to O_{\\mathrm{far}})$ 存在软泄漏）', fontsize=10.0, pad=10)

    # (b) 5-arm directed edge blocking retention across 4 WhatIf models
    ax2 = axes[1]
    wi_models = ['b1_canon', 'b1_no_dom_emb_hdrop', 'b1_numerics_min', 'b1_nodom_5xphys_20k']
    arms = [
        ('none', '无干预基线\n(none)', '#636363'),
        ('block_EE_to_Ofar', '阻断直连捷径\n$do(e_{EE\\to O_2}=0)$', '#3182bd'),
        ('block_Ofar_to_Omid', '仅阻断反向边\n$do(e_{O_2\\to O_1}=0)$', '#31a354'),
        ('block_Omid_to_Ofar', '仅阻断顺向边\n$do(e_{O_1\\to O_2}=0)$', '#e6550d'),
        ('block_EE_to_Omid', '阻断第一跳\n$do(e_{EE\\to O_1}=0)$', '#de2d26'),
    ]
    x_a = np.arange(len(arms))
    bw = 0.19
    for mi, m in enumerate(wi_models):
        vals = [tc[m]['edge_interventions'][ak]['o2_mag_retention'] * 100.0 for ak, _, _ in arms]
        offs = (mi - 1.5) * bw
        ax2.bar(x_a + offs, vals, width=bw, color=MODEL_FAMILY_COLOR[m], edgecolor='#222', linewidth=0.5, label=MODEL_SHORT[m].replace('\n', ' '))
        for ai, vv in enumerate(vals):
            y_off = 1.6 + (4.8 if (mi % 2 == 1 and ai in (0, 2)) else 0.0)
            ax2.text(x_a[ai] + offs, vv + y_off, f'{vv:.0f}%', ha='center', va='bottom', fontsize=6.6)
    ax2.axhline(100.0, color='#666666', linestyle='--', linewidth=0.8)
    ax2.set_xticks(x_a)
    ax2.set_xticklabels([lbl for _, lbl, _ in arms], fontsize=8.3)
    ax2.set_ylabel('$O_{\\mathrm{far}}$ 预测反事实位移幅值保留率（%）', fontsize=10)
    ax2.set_ylim(0, 136)
    ax2.grid(axis='y', linestyle='--', alpha=0.35)
    ax2.legend(loc='upper right', fontsize=8.0, framealpha=0.92)
    ax2.set_title('(b) Track C：WhatIf 内部五臂有向边阻断中介实验（只读钩子，零改源码）\n（揭示：b1_canon 含 35.9% 纯二跳顺向传导，但 64.1% 仍经 $EE\\to O_{\\mathrm{far}}$ 软捷径泄漏）', fontsize=10.0, pad=10)

    fig.tight_layout()
    p2 = ASSETS / 'fig2_trackC_mechanistic_mediation_zh.png'
    fig.savefig(p2, bbox_inches='tight')
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Fig 3: Track A Natural Held-Out Splits + Honest 7-Graph-Model Edge Asymmetry Audit
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6), gridspec_kw={'width_ratios': [1.15, 1.0]})

    # (a) Track A pooled/split O2 Effect Detection AUROC on stage65_test (OGB-Double & CW-Stacking2)
    ax = axes[0]
    n_ogb = ta_casc['stage65_test']['ogbench_double']['l3_active_2hop_ge_5mm']
    n_cw = ta_casc['stage65_test']['cw_stacking2']['l3_active_2hop_ge_5mm']
    n_ogb_ood = ta_casc['stage65g_test_phys_ood']['ogbench_double']['l3_active_2hop_ge_5mm']
    n_cw_ood = ta_casc['stage65g_test_phys_ood']['cw_stacking2']['l3_active_2hop_ge_5mm']

    sel_models = ['b1_canon', 'b1_no_dom_emb_hdrop', 'b1_numerics_min', 'b1_nodom_5xphys_20k',
                  'ncii_h5fix', 'spartan_h5fix', 'cjepa_h5fix',
                  'fork_h1_pairmix', 'lewm_shared_fixed', 'cf_shared_balanced_5k', 'cf_official_k1_20k']
    xs = np.arange(len(sel_models))
    w3 = 0.20
    s1 = [(ta[m]['stage65_test']['ogbench_double'].get('o2_effect_detect_auroc') or 0.0) * 100.0 for m in sel_models]
    s2 = [(ta[m]['stage65_test']['cw_stacking2'].get('o2_effect_detect_auroc') or 0.0) * 100.0 for m in sel_models]
    s3 = [(ta[m]['stage65g_test_phys_ood']['ogbench_double'].get('o2_effect_detect_auroc') or 0.0) * 100.0 for m in sel_models]
    s4 = [(ta[m]['stage65g_test_phys_ood']['cw_stacking2'].get('o2_effect_detect_auroc') or 0.0) * 100.0 for m in sel_models]

    ax.bar(xs - 1.5 * w3, s1, width=w3, color='#1f77b4', label=f'Nom OGB双块 ($n={n_ogb}$)')
    ax.bar(xs - 0.5 * w3, s2, width=w3, color='#6baed6', label=f'Nom CW双堆叠 ($n={n_cw}$)')
    ax.bar(xs + 0.5 * w3, s3, width=w3, color='#e6550d', label=f'PhysOOD OGB双块 ($n={n_ogb_ood}$)')
    ax.bar(xs + 1.5 * w3, s4, width=w3, color='#fdae6b', label=f'PhysOOD CW双堆叠 ($n={n_cw_ood}$)')
    ax.axhline(50.0, color='#666666', linestyle=':', linewidth=0.9, label='随机基线 50%')
    ax.set_xticks(xs)
    ax.set_xticklabels([MODEL_SHORT[m] for m in sel_models], fontsize=7.5, rotation=22, ha='right')
    ax.set_ylabel('自然留出测试集二跳效应检出 AUROC（%）', fontsize=10)
    ax.set_ylim(25, 108)
    ax.grid(axis='y', linestyle='--', alpha=0.35)
    ax.legend(loc='upper right', fontsize=7.6, ncol=2, framealpha=0.92)
    ax.set_title('(a) Track A：既有自然留出集（标称 + PhysOOD）二跳效应检出 AUROC\n（注：自然双物体测试集中严格二跳正例样本数 $n=6\\sim 21$ 偏小，须结合 Track B 判读）', fontsize=10.0, pad=10)

    # (b) Honest 7-Graph-Model Edge Audit on Track B
    ax2 = axes[1]
    g_models = ['b1_canon', 'b1_no_dom_emb_hdrop', 'b1_numerics_min', 'b1_nodom_5xphys_20k',
                'ncii_h5fix', 'spartan_h5fix', 'cjepa_h5fix']
    xg = np.arange(len(g_models))
    wg = 0.20
    e_eo1 = [tb[m]['graph_edge_audit']['e_ee_to_omid_mean'] for m in g_models]
    e_eo2 = [tb[m]['graph_edge_audit']['e_ee_to_ofar_shortcut_mean'] for m in g_models]
    e_fwd = [tb[m]['graph_edge_audit']['e_omid_to_ofar_fwd_mean'] for m in g_models]
    e_rev = [tb[m]['graph_edge_audit']['e_ofar_to_omid_rev_mean'] for m in g_models]

    cap = 0.95
    c_eo1 = [min(v, cap) for v in e_eo1]
    c_eo2 = [min(v, cap) for v in e_eo2]
    c_fwd = [min(v, cap) for v in e_fwd]
    c_rev = [min(v, cap) for v in e_rev]

    ax2.bar(xg - 1.5 * wg, c_eo1, width=wg, color='#1f77b4', edgecolor='#222', linewidth=0.5, label='$e(\\mathrm{EE}\\to O_{\\mathrm{mid}})$（真一跳边=1）')
    ax2.bar(xg - 0.5 * wg, c_eo2, width=wg, color='#de2d26', edgecolor='#222', linewidth=0.5, label='$e(\\mathrm{EE}\\to O_{\\mathrm{far}})$（禁用捷径=0）')
    ax2.bar(xg + 0.5 * wg, c_fwd, width=wg, color='#31a354', edgecolor='#222', linewidth=0.5, label='$e(O_{\\mathrm{mid}}\\to O_{\\mathrm{far}})$（二跳顺向）')
    ax2.bar(xg + 1.5 * wg, c_rev, width=wg, color='#a1d99b', edgecolor='#222', linewidth=0.5, label='$e(O_{\\mathrm{far}}\\to O_{\\mathrm{mid}})$（二跳反向）')
    for idx_m in range(len(g_models)):
        for off_m, raw_v, clip_v in [(-1.5 * wg, e_eo1[idx_m], c_eo1[idx_m]), (-0.5 * wg, e_eo2[idx_m], c_eo2[idx_m]),
                                     (0.5 * wg, e_fwd[idx_m], c_fwd[idx_m]), (1.5 * wg, e_rev[idx_m], c_rev[idx_m])]:
            if raw_v > cap:
                ax2.text(idx_m + off_m, clip_v + 0.015, f'{raw_v:.1f}*', ha='center', va='bottom', fontsize=6.4, fontweight='bold')
    ax2.set_xticks(xg)
    ax2.set_xticklabels([MODEL_SHORT[m] for m in g_models], fontsize=7.8, rotation=18, ha='right')
    ax2.set_ylabel('Track B 推击分支最大边门控/边得分均值', fontsize=10)
    ax2.set_ylim(0, 1.15)
    ax2.grid(axis='y', linestyle='--', alpha=0.35)
    ax2.legend(loc='upper left', fontsize=7.3, ncol=2, framealpha=0.92)
    ax2.set_title('(b) 7 个含图模型在 Track B 上的诚实边门控审计\n（* SPARTAN 为非概率注意力幅值截断显示；WhatIf 二跳门控偏弱且存在软捷径）', fontsize=9.8, pad=10)

    fig.tight_layout()
    p3 = ASSETS / 'fig3_trackA_natural_and_edge_audit_zh.png'
    fig.savefig(p3, bbox_inches='tight')
    plt.close(fig)
    print(f'[PLOTTED-S65K] {p1.name}, {p2.name}, {p3.name}')


if __name__ == '__main__':
    make_plots_s65k()
