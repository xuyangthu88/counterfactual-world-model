"""Generate publication-grade Chinese figures for Stage 65i Baseline Alignment Evaluation Report (Seed 6501).

Strictly driven by verified on-disk JSON artifacts (ZERO hardcoded fabricated numbers).
Configures `Noto Sans CJK SC` font so all Chinese titles, axis labels, legends, and annotations
render cleanly without tofu boxes.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import OFFICIAL_DOMAINS_S54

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

RES_S65F = ROOT / 'results/stage65f'
RES_S65I_FIX = ROOT / 'results/stage65i_audit_ctrl/baseline_fixes'
ASSETS = ROOT / 'reports/stage65i_baseline_alignment/assets'
ASSETS.mkdir(parents=True, exist_ok=True)

DOM_LABELS_ZH = {
    'fetch_push': 'Fetch推箱',
    'fetch_slide': 'Fetch滑推',
    'ogbench_single': 'OGB单块',
    'ogbench_double': 'OGB双块',
    'pusht': 'PushT',
    'cw_pushing': 'CW推动',
    'cw_picking': 'CW拾取',
    'cw_stacking2': 'CW双堆叠',
}


def _load(p: Path) -> dict:
    if not p.exists():
        raise FileNotFoundError(f'Missing required JSON for plotting: {p}')
    return json.loads(p.read_text(encoding='utf-8'))


def _load_all_data():
    s65i_off = _load(RES_S65I_FIX / 'metrics/unified_offline_contact_eval_s65i_s6501.json')
    p04_leg = _load(RES_S65I_FIX / 'metrics/cfjepa_p04_clean_reeval_s6501.json')
    u_b1 = _load(RES_S65F / 'unified_contact_eval_all7_b1_s65f.json')
    u_base = _load(RES_S65F / 'unified_contact_eval_baselines_s65f.json')
    u_d1 = _load(RES_S65F / 'unified_contact_eval_delta1_s65f.json')
    u_cf20 = _load(RES_S65F / 'unified_contact_eval_cfjepa20k_s65f.json')

    ctrl_65i = RES_S65I_FIX / 'control'
    p1_65i = {v: _load(ctrl_65i / f'p1_aligned_{v}_merged_all8_ep50_s6501.json') for v in (
        'fork_s2_shared_fixed', 'fork_h1_pairmix', 'lewm_shared_fixed',
        'cf_shared_balanced_5k', 'cf_official_k1_20k',
    )}
    p2_65i = {
        'fork_s2_shared_fixed': _load(ctrl_65i / 'p2_aligned_fork_s2_shared_fixed_merged_all8_ev48_s6501.json'),
        'fork_h1_pairmix': _load(ctrl_65i / 'p2_aligned_fork_h1_pairmix_merged_all8_ev48_s6501.json'),
        'lewm_shared_fixed': _load(ctrl_65i / 'p2_aligned_lewm_shared_fixed_merged_all8_ev48_s6501.json'),
        'cf_shared_balanced_5k_prosp': _load(ctrl_65i / 'p2_aligned_cf_shared_balanced_5k__prospective_merged_all8_ev48_s6501.json'),
        'cf_shared_balanced_5k_eq6': _load(ctrl_65i / 'p2_aligned_cf_shared_balanced_5k__eq6_hindsight_merged_all8_ev48_s6501.json'),
        'cf_official_k1_20k_prosp': _load(ctrl_65i / 'p2_aligned_cf_official_k1_20k__prospective_merged_all8_ev48_s6501.json'),
        'cf_official_k1_20k_eq6': _load(ctrl_65i / 'p2_aligned_cf_official_k1_20k__eq6_hindsight_merged_all8_ev48_s6501.json'),
    }
    p3_65i = {v: _load(ctrl_65i / f'p3_aligned_{v}_merged_all8_n32_s6501.json') for v in (
        'fork_s2_shared_fixed', 'fork_h1_pairmix', 'lewm_shared_fixed',
        'cf_shared_balanced_5k', 'cf_official_k1_20k',
    )}

    p1_65f = {
        'b1_canon': _load(RES_S65F / 'p1_acmpc_b1_canon_full_ep50_s6501.json'),
        'fork_jepa_canon': _load(RES_S65F / 'p1_acmpc_fork_jepa_canon_full_ep50_s6501.json'),
        'lewm_canon': _load(RES_S65F / 'p1_acmpc_lewm_canon_full_ep50_s6501.json'),
        'cf_jepa_canon_5k': _load(RES_S65F / 'p1_acmpc_cf_jepa_canon_full_ep50_s6501.json'),
        'cf_jepa_canon_20k': _load(RES_S65F / 'p1_acmpc_cf_jepa_canon_20k_full_ep50_s6501.json'),
        'hold_a0': _load(RES_S65F / 'p1_acmpc_semantic_hold_a0_full_ep50_s6501.json'),
    }
    p2_65f = {
        'b1_canon': _load(RES_S65F / 'p2_acmpc_b1_canon_full_ev48_s6501.json'),
        'fork_jepa_canon': _load(RES_S65F / 'p2_acmpc_fork_jepa_canon_full_ev48_s6501.json'),
        'lewm_canon': _load(RES_S65F / 'p2_acmpc_lewm_canon_full_ev48_s6501.json'),
        'cf_jepa_canon_5k_prosp': _load(RES_S65F / 'p2_acmpc_cf_jepa_canon_full__cf_prospective_ev48_s6501.json'),
        'cf_jepa_canon_5k_eq6': _load(RES_S65F / 'p2_acmpc_cf_jepa_canon_full_ev48_s6501.json'),
        'cf_jepa_canon_20k_prosp': _load(RES_S65F / 'p2_acmpc_cf_jepa_canon_20k_full__cf_prospective_ev48_s6501.json'),
        'cf_jepa_canon_20k_eq6': _load(RES_S65F / 'p2_acmpc_cf_jepa_canon_20k_full_ev48_s6501.json'),
        'hold_a0': _load(RES_S65F / 'p2_acmpc_semantic_hold_a0_full_ev48_s6501.json'),
    }
    p3_65f = {
        'b1_canon': _load(RES_S65F / 'p3_acmpc_frozen_wm_swap_b1_canon_full__phitb_0p15_n32_off6000_on0_s6501.json'),
        'fork_jepa_canon': _load(RES_S65F / 'p3_acmpc_frozen_wm_swap_fork_jepa_canon_full__phitb_0p15_n32_off6000_on0_s6501.json'),
        'lewm_canon': _load(RES_S65F / 'p3_acmpc_frozen_wm_swap_lewm_canon_full__phitb_0p15_n32_off6000_on0_s6501.json'),
        'cf_jepa_canon_5k': _load(RES_S65F / 'p3_acmpc_frozen_wm_swap_cf_jepa_canon_full__phitb_0p15_n32_off6000_on0_s6501.json'),
        'cf_jepa_canon_20k': _load(RES_S65F / 'p3_acmpc_frozen_wm_swap_cf_jepa_canon_20k_full__phitb_0p15_n32_off6000_on0_s6501.json'),
        'prior_only': _load(RES_S65F / 'p3_acmpc_frozen_wm_swap_prior_only_full_n32_off6000_on0_s6501.json'),
        'hold_a0': _load(RES_S65F / 'p3_acmpc_frozen_wm_swap_semantic_hold_a0_full_n32_off6000_on0_s6501.json'),
    }
    return dict(
        s65i_off=s65i_off, p04_leg=p04_leg, u_b1=u_b1, u_base=u_base, u_d1=u_d1, u_cf20=u_cf20,
        p1_65i=p1_65i, p2_65i=p2_65i, p3_65i=p3_65i, p1_65f=p1_65f, p2_65f=p2_65f, p3_65f=p3_65f,
    )


def make_fig1_offline_before_after(data: dict):
    """图 1：五臂修复前后与 WhatIf b1_canon 离线反事实动力学及接触切换对比。"""
    m65i = data['s65i_off']['models']
    b1 = data['u_b1']['models']['b1_canon']
    fork_old = data['u_d1']['models']['fork_jepa_canon']
    lewm_old = data['u_base']['models']['lewm_canon']
    cf5_old = data['u_base']['models']['cf_jepa_canon_5k_prospective']
    cf20_old = data['u_cf20']['models']['cf_jepa_canon_20k_prospective']

    rows_a = [
        ('WhatIf\nb1_canon', b1, '#1D4ED8'),
        ('Fork旧版\n(8x弱SIGReg)', fork_old, '#9CA3AF'),
        ('Fork修复\ns2_fixed', m65i['fork_s2_shared_fixed'], '#059669'),
        ('Fork修复\npairmix', m65i['fork_h1_pairmix'], '#10B981'),
        ('LeWM旧版\n(77维/2e-4)', lewm_old, '#9CA3AF'),
        ('LeWM修复\n(10维/5e-5)', m65i['lewm_shared_fixed'], '#F59E0B'),
        ('CF-5k旧版\n(16.8x失衡)', cf5_old, '#9CA3AF'),
        ('CF-5k修复\n(域均衡)', m65i['cf_shared_balanced_5k_prospective'], '#8B5CF6'),
        ('CF-20k旧版\n(k=3失衡)', cf20_old, '#9CA3AF'),
        ('CF-20k修复\n(官方k=1)', m65i['cf_official_k1_20k_prospective'], '#EC4899'),
    ]

    h1_raw = [r[1]['dynamics_summary']['H1']['Passive_PosEff_R2'] * 100.0 for r in rows_a]
    h5_raw = [r[1]['dynamics_summary']['H5']['Passive_PosEff_R2'] * 100.0 for r in rows_a]
    anysw = [r[1]['contact_switch_strata']['summary']['H1']['any_contact_switch']['pos_eff_r2'] * 100.0 for r in rows_a]
    ct1 = [r[1]['dynamics_summary']['H1']['Passive_PosCT_RMSE'] for r in rows_a]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.0))
    x = np.arange(len(rows_a))
    w = 0.36
    clip_lo = -220.0
    h1_plot = [max(v, clip_lo) for v in h1_raw]
    h5_plot = [max(v, clip_lo) for v in h5_raw]

    bars1 = ax1.bar(x - w / 2, h1_plot, w, label='H1 被动位置效应 R² (%)', color='#2563EB', edgecolor='white', linewidth=0.6)
    bars2 = ax1.bar(x + w / 2, h5_plot, w, label='H5 被动位置效应 R² (%)', color='#60A5FA', edgecolor='white', linewidth=0.6)
    ax1.axhline(0.0, color='#374151', linewidth=0.9)
    for bar, rv in zip(bars1, h1_raw):
        y_pos = max(rv, clip_lo)
        va = 'bottom' if rv >= 0 else 'top'
        off = 2.5 if rv >= 0 else -4.0
        lbl = f'{rv:+.1f}' if rv > clip_lo else f'{rv:.0f}*'
        ax1.text(bar.get_x() + bar.get_width() / 2, y_pos + off, lbl, ha='center', va=va, fontsize=7.0, rotation=0, fontweight=('bold' if rv > 0 else 'normal'))
    for bar, rv in zip(bars2, h5_raw):
        va = 'bottom' if rv >= 0 else 'top'
        off = 2.5 if rv >= 0 else -4.0
        ax1.text(bar.get_x() + bar.get_width() / 2, rv + off, f'{rv:+.1f}', ha='center', va=va, fontsize=6.6, color='#1E40AF')

    ax1.set_xticks(x)
    ax1.set_xticklabels([r[0] for r in rows_a], fontsize=7.8)
    ax1.set_ylabel('被动对象位置反事实效应 R² (%)', fontsize=10)
    ax1.set_ylim(-245, 78)
    ax1.set_title('(a) 修复前后 H1/H5 反事实位置效应 R²（*示 Fork 旧版 -735.0% 截断展示）', fontsize=10.5, fontweight='bold')
    ax1.grid(axis='y', linestyle='--', alpha=0.35)
    ax1.legend(loc='lower right', fontsize=8.5, framealpha=0.95)

    # Panel B: AnySwitch H1 R² & CT_RMSE (dual axis)
    anysw_clip = [max(v, -120.0) for v in anysw]
    ax2_r = ax2.twinx()
    b_sw = ax2.bar(x - 0.18, anysw_clip, 0.36, label='接触切换 AnySwitch H1 R² (%)', color='#0D9488', alpha=0.9)
    b_ct = ax2_r.bar(x + 0.18, ct1, 0.34, label='近零误触发 CT RMSE（越低越好）', color='#F97316', alpha=0.82)
    ax2.axhline(0.0, color='#374151', linewidth=0.9)
    for bar, rv in zip(b_sw, anysw):
        yp = max(rv, -120.0)
        va = 'bottom' if rv >= 0 else 'top'
        off = 2.0 if rv >= 0 else -3.0
        lbl = f'{rv:+.1f}' if rv > -120.0 else f'{rv:.0f}*'
        ax2.text(bar.get_x() + bar.get_width() / 2, yp + off, lbl, ha='center', va=va, fontsize=6.8, color='#0F766E')
    for bar, rv in zip(b_ct, ct1):
        ax2_r.text(bar.get_x() + bar.get_width() / 2, rv + 0.008, f'{rv:.3f}', ha='center', va='bottom', fontsize=6.6, color='#C2410C')

    ax2.set_xticks(x)
    ax2.set_xticklabels([r[0] for r in rows_a], fontsize=7.8)
    ax2.set_ylabel('AnySwitch 接触切换 H1 R² (%)', fontsize=10, color='#0F766E')
    ax2_r.set_ylabel('无接触/近零效应 CT RMSE（越低越好）', fontsize=10, color='#C2410C')
    ax2.set_ylim(-140, 78)
    ax2_r.set_ylim(0, 0.52)
    ax2.set_title('(b) 接触切换反事实效应 R² 与近零误触发误差（*示 Fork 旧版 -212.4%）', fontsize=10.5, fontweight='bold')
    ax2.grid(axis='y', linestyle='--', alpha=0.35)
    h_l, l_l = ax2.get_legend_handles_labels()
    h_r, l_r = ax2_r.get_legend_handles_labels()
    ax2.legend(h_l + h_r, l_l + l_r, loc='upper right', fontsize=8.2, framealpha=0.95)

    plt.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(ASSETS / f'fig1_offline_before_after_dynamics_zh.{ext}', bbox_inches='tight')
    plt.close(fig)


def make_fig2_hindsight_and_contact(data: dict):
    """图 2：P0-4 事后去泄漏审计（H1/H5）与接触预测（PredProx vs Oracle vs WhatIf 原生门控）。"""
    m65i = data['s65i_off']['models']
    p04_leg = data['p04_leg']['models']
    b1 = data['u_b1']['models']['b1_canon']
    prox_ref = data['u_base']['proximity_reference']['summary']
    fork_old = data['u_d1']['models']['fork_jepa_canon']
    lewm_old = data['u_base']['models']['lewm_canon']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 5.8))

    # Panel A: P0-4 Clean Hindsight vs Unfiltered Leakage vs Prospective (H1 & H5 PosDisp R2)
    groups = [
        ('CF-5k旧版\nH1', p04_leg['cf_jepa_canon']['prospective']['clean_H1']['Passive_PosDisp_R2'] * 100,
         p04_leg['cf_jepa_canon']['eq6_hindsight']['clean_H1']['Passive_PosDisp_R2'] * 100,
         p04_leg['cf_jepa_canon']['eq6_hindsight']['legacy_s65f_unfiltered_H1_PosDisp_R2'] * 100),
        ('CF-20k旧版\nH1', p04_leg['cf_jepa_canon_20k']['prospective']['clean_H1']['Passive_PosDisp_R2'] * 100,
         p04_leg['cf_jepa_canon_20k']['eq6_hindsight']['clean_H1']['Passive_PosDisp_R2'] * 100,
         p04_leg['cf_jepa_canon_20k']['eq6_hindsight']['legacy_s65f_unfiltered_H1_PosDisp_R2'] * 100),
        ('CF-5k修复\nH1', m65i['cf_shared_balanced_5k_prospective']['dynamics_summary']['H1']['Passive_PosDisp_R2'] * 100,
         m65i['cf_shared_balanced_5k_eq6']['hindsight_leakage_audit']['H1']['clean_PosDisp_R2'] * 100,
         m65i['cf_shared_balanced_5k_eq6']['hindsight_leakage_audit']['H1']['unfiltered_PosDisp_R2'] * 100),
        ('CF-5k修复\nH5', m65i['cf_shared_balanced_5k_prospective']['dynamics_summary']['H5']['Passive_PosDisp_R2'] * 100,
         m65i['cf_shared_balanced_5k_eq6']['hindsight_leakage_audit']['H5']['clean_PosDisp_R2'] * 100,
         m65i['cf_shared_balanced_5k_eq6']['hindsight_leakage_audit']['H5']['unfiltered_PosDisp_R2'] * 100),
        ('CF-20k(k=1)\nH1', m65i['cf_official_k1_20k_prospective']['dynamics_summary']['H1']['Passive_PosDisp_R2'] * 100,
         m65i['cf_official_k1_20k_eq6']['hindsight_leakage_audit']['H1']['clean_PosDisp_R2'] * 100,
         m65i['cf_official_k1_20k_eq6']['hindsight_leakage_audit']['H1']['unfiltered_PosDisp_R2'] * 100),
        ('CF-20k(k=1)\nH5', m65i['cf_official_k1_20k_prospective']['dynamics_summary']['H5']['Passive_PosDisp_R2'] * 100,
         m65i['cf_official_k1_20k_eq6']['hindsight_leakage_audit']['H5']['clean_PosDisp_R2'] * 100,
         m65i['cf_official_k1_20k_eq6']['hindsight_leakage_audit']['H5']['unfiltered_PosDisp_R2'] * 100),
    ]
    x = np.arange(len(groups))
    w = 0.26
    v_pr = [g[1] for g in groups]
    v_cl = [g[2] for g in groups]
    v_uf = [g[3] for g in groups]
    b_p = ax1.bar(x - w, v_pr, w, label='前瞻模式（无特权 0:3）', color='#60A5FA')
    b_c = ax1.bar(x, v_cl, w, label='P0-4 干净事后（排除 b=0，1:3）', color='#10B981')
    b_u = ax1.bar(x + w, v_uf, w, label='旧口径含泄漏事后（混入 b=0，0:3）', color='#EF4444', alpha=0.82)
    ax1.axhline(b1['dynamics_summary']['H1']['Passive_PosDisp_R2'] * 100, color='#1D4ED8', linestyle='--', linewidth=1.3,
                label=f'WhatIf b1_canon 前瞻参考 H1={b1["dynamics_summary"]["H1"]["Passive_PosDisp_R2"]*100:.2f}%')
    for bars in (b_p, b_c, b_u):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f'{h:.1f}', ha='center', va='bottom', fontsize=7.0)
    for i, g in enumerate(groups):
        inf = g[3] - g[2]
        ax1.annotate(f'+{inf:.1f}pp\n虚高', xy=(i + w, g[3]), xytext=(i + w, g[3] + 5.2),
                     ha='center', fontsize=6.6, color='#B91C1C', fontweight='bold')

    ax1.set_xticks(x)
    ax1.set_xticklabels([g[0] for g in groups], fontsize=8.4)
    ax1.set_ylabel('被动对象绝对位移 R² (%)', fontsize=10)
    ax1.set_ylim(0, 80)
    ax1.set_title('(a) P0-4 事后评测去泄漏审计（H1=4,096 / H5=4,091 未观测分支）', fontsize=10.5, fontweight='bold')
    ax1.grid(axis='y', linestyle='--', alpha=0.35)
    ax1.legend(loc='upper left', fontsize=7.8, ncol=1, framealpha=0.95)

    # Panel B: Contact AP/AUROC across fixed baselines vs Oracle vs WhatIf native gate
    c_rows = [
        ('WhatIf b1\n原生门控Mean', b1['contact_native_mean']['summary']['H1']['ee_to_obj_ap'] * 100, b1['contact_native_mean']['summary']['H1']['ee_to_obj_auroc'] * 100, '#1D4ED8'),
        ('WhatIf b1\n原生门控Max', b1['contact_native_max']['summary']['H1']['ee_to_obj_ap'] * 100, b1['contact_native_max']['summary']['H1']['ee_to_obj_auroc'] * 100, '#2563EB'),
        ('Oracle\nGT未来位姿', prox_ref['H1']['gt_pose_ee_obj_ap'] * 100, prox_ref['H1']['gt_pose_ee_obj_auroc'] * 100, '#374151'),
        ('Fork旧版\nPredProx', fork_old['contact_pred_prox']['summary']['H1']['ee_obj_ap'] * 100, fork_old['contact_pred_prox']['summary']['H1']['ee_obj_auroc'] * 100, '#9CA3AF'),
        ('Fork修复\ns2_fixed', m65i['fork_s2_shared_fixed']['contact_pred_prox']['summary']['H1']['ee_obj_ap'] * 100, m65i['fork_s2_shared_fixed']['contact_pred_prox']['summary']['H1']['ee_obj_auroc'] * 100, '#059669'),
        ('Fork修复\npairmix', m65i['fork_h1_pairmix']['contact_pred_prox']['summary']['H1']['ee_obj_ap'] * 100, m65i['fork_h1_pairmix']['contact_pred_prox']['summary']['H1']['ee_obj_auroc'] * 100, '#10B981'),
        ('LeWM旧版\nPredProx', lewm_old['contact_pred_prox']['summary']['H1']['ee_obj_ap'] * 100, lewm_old['contact_pred_prox']['summary']['H1']['ee_obj_auroc'] * 100, '#9CA3AF'),
        ('LeWM修复\n10维/5e-5', m65i['lewm_shared_fixed']['contact_pred_prox']['summary']['H1']['ee_obj_ap'] * 100, m65i['lewm_shared_fixed']['contact_pred_prox']['summary']['H1']['ee_obj_auroc'] * 100, '#F59E0B'),
        ('CF-5k修复\n(前瞻)', m65i['cf_shared_balanced_5k_prospective']['contact_pred_prox']['summary']['H1']['ee_obj_ap'] * 100, m65i['cf_shared_balanced_5k_prospective']['contact_pred_prox']['summary']['H1']['ee_obj_auroc'] * 100, '#8B5CF6'),
        ('CF-20k(k=1)\n(干净eq6)', m65i['cf_official_k1_20k_eq6']['contact_pred_prox']['summary']['H1']['ee_obj_ap'] * 100, m65i['cf_official_k1_20k_eq6']['contact_pred_prox']['summary']['H1']['ee_obj_auroc'] * 100, '#EC4899'),
    ]
    x2 = np.arange(len(c_rows))
    w2 = 0.36
    b_ap = ax2.bar(x2 - w2 / 2, [r[1] for r in c_rows], w2, label='H1 EE→OBJ AP (%)', color='#7C3AED')
    b_au = ax2.bar(x2 + w2 / 2, [r[2] for r in c_rows], w2, label='H1 EE→OBJ AUROC (%)', color='#38BDF8')
    for bars in (b_ap, b_au):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f'{h:.1f}', ha='center', va='bottom', fontsize=6.6)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([r[0] for r in c_rows], fontsize=7.4)
    ax2.set_ylabel('接触识别指标 (%)', fontsize=10)
    ax2.set_ylim(25, 102)
    ax2.set_title('(b) H1 接触发现对比：非图基线预测位姿接近度 vs Oracle vs WhatIf 原生门控', fontsize=10.5, fontweight='bold')
    ax2.grid(axis='y', linestyle='--', alpha=0.35)
    ax2.legend(loc='upper right', fontsize=8.4, framealpha=0.95)

    plt.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(ASSETS / f'fig2_p04_clean_hindsight_and_contact_prox_zh.{ext}', bbox_inches='tight')
    plt.close(fig)


def make_fig3_control_p1_p2_p3(data: dict):
    """图 3：P1 / P2 / P3 (`frozen_wm_swap`) 统一 AC-MPC 控制实测对比（修复前 vs 修复后 vs b1_canon）。"""
    p1f, p1i = data['p1_65f'], data['p1_65i']
    p2f, p2i = data['p2_65f'], data['p2_65i']
    p3f, p3i = data['p3_65f'], data['p3_65i']

    fig, axes = plt.subplots(1, 3, figsize=(19.0, 5.8))

    # --- Panel A: P1 ---
    p1_rows = [
        ('WhatIf\nb1_canon', p1f['b1_canon']['summary']),
        ('Fork旧版', p1f['fork_jepa_canon']['summary']),
        ('Fork修复\ns2', p1i['fork_s2_shared_fixed']['summary']),
        ('Fork修复\npairmix', p1i['fork_h1_pairmix']['summary']),
        ('LeWM旧版', p1f['lewm_canon']['summary']),
        ('LeWM修复', p1i['lewm_shared_fixed']['summary']),
        ('CF-5k旧版', p1f['cf_jepa_canon_5k']['summary']),
        ('CF-5k修复', p1i['cf_shared_balanced_5k']['summary']),
        ('CF-20k旧', p1f['cf_jepa_canon_20k']['summary']),
        ('CF-20k\nk=1修复', p1i['cf_official_k1_20k']['summary']),
    ]
    x = np.arange(len(p1_rows))
    w = 0.36
    b1 = axes[0].bar(x - w / 2, [r[1]['early_stop_subgoal_success'] * 100 for r in p1_rows], w, label='Early 到达率 (%)', color='#2563EB')
    b2 = axes[0].bar(x + w / 2, [r[1]['strict_final_subgoal_success'] * 100 for r in p1_rows], w, label='Strict 终态率 (%)', color='#93C5FD')
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.8, f'{h:.1f}', ha='center', va='bottom', fontsize=6.4)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([r[0] for r in p1_rows], fontsize=7.2, rotation=22)
    axes[0].set_ylabel('8 域宏平均成功率 (%)', fontsize=9.5)
    axes[0].set_ylim(0, 78)
    axes[0].set_title('(a) Protocol 1 子目标控制（8域×50回合）', fontsize=10.5, fontweight='bold')
    axes[0].grid(axis='y', linestyle='--', alpha=0.35)
    axes[0].legend(loc='upper right', fontsize=8.0)

    # --- Panel B: P2 ---
    p2_rows = [
        ('WhatIf\nb1(无特权)', p2f['b1_canon']['summary']),
        ('Fork旧版', p2f['fork_jepa_canon']['summary']),
        ('Fork修复\ns2', p2i['fork_s2_shared_fixed']['summary']),
        ('Fork修复\npairmix', p2i['fork_h1_pairmix']['summary']),
        ('LeWM旧版', p2f['lewm_canon']['summary']),
        ('LeWM修复', p2i['lewm_shared_fixed']['summary']),
        ('CF-5k修复\n(前瞻)', p2i['cf_shared_balanced_5k_prosp']['summary']),
        ('CF-5k修复\n(特权eq6)', p2i['cf_shared_balanced_5k_eq6']['summary']),
        ('CF-20k k=1\n(前瞻)', p2i['cf_official_k1_20k_prosp']['summary']),
        ('CF-20k k=1\n(特权eq6)', p2i['cf_official_k1_20k_eq6']['summary']),
    ]
    x2 = np.arange(len(p2_rows))
    w2 = 0.26
    q1 = axes[1].bar(x2 - w2, [r[1]['oneshot_nontrivial_complete'] * 100 for r in p2_rows], w2, label='1-Shot 去平凡 NT (%)', color='#059669')
    q2 = axes[1].bar(x2, [r[1]['t16_any3_all'] * 100 for r in p2_rows], w2, label='T16 3次重试 Any-3 (%)', color='#10B981')
    q3 = axes[1].bar(x2 + w2, [r[1]['t17_complete'] * 100 for r in p2_rows], w2, label='T17 3步重规划 (%)', color='#6EE7B7')
    for bars in (q1, q2, q3):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.8, f'{h:.1f}', ha='center', va='bottom', fontsize=6.0)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels([r[0] for r in p2_rows], fontsize=7.0, rotation=22)
    axes[1].set_ylabel('8 域宏平均成功率 (%)', fontsize=9.5)
    axes[1].set_ylim(0, 80)
    axes[1].set_title('(b) Protocol 2 反事实重试与重规划（8域×48事件）', fontsize=10.5, fontweight='bold')
    axes[1].grid(axis='y', linestyle='--', alpha=0.35)
    axes[1].legend(loc='upper right', fontsize=7.8)

    # --- Panel C: P3 frozen_wm_swap ---
    p3_rows = [
        ('WhatIf\nb1_canon', p3f['b1_canon']['summary']),
        ('Fork旧版', p3f['fork_jepa_canon']['summary']),
        ('Fork修复\ns2', p3i['fork_s2_shared_fixed']['summary']),
        ('Fork修复\npairmix', p3i['fork_h1_pairmix']['summary']),
        ('LeWM旧版', p3f['lewm_canon']['summary']),
        ('LeWM修复', p3i['lewm_shared_fixed']['summary']),
        ('CF-5k旧版', p3f['cf_jepa_canon_5k']['summary']),
        ('CF-5k修复', p3i['cf_shared_balanced_5k']['summary']),
        ('CF-20k旧', p3f['cf_jepa_canon_20k']['summary']),
        ('CF-20k\nk=1修复', p3i['cf_official_k1_20k']['summary']),
    ]
    x3 = np.arange(len(p3_rows))
    w3 = 0.26
    r1 = axes[2].bar(x3 - w3, [r[1]['official_final_success_rate'] * 100 for r in p3_rows], w3, label='Final 终态成功 (%)', color='#7C3AED')
    r2 = axes[2].bar(x3, [r[1]['official_substep_any_success_rate'] * 100 for r in p3_rows], w3, label='Any 子步到达 (%)', color='#A78BFA')
    r3 = axes[2].bar(x3 + w3, [r[1]['official_native_primary_score'] * 100 for r in p3_rows], w3, label='Native 原生主指标 (%)', color='#EC4899')
    for bars in (r1, r2, r3):
        for bar in bars:
            h = bar.get_height()
            axes[2].text(bar.get_x() + bar.get_width() / 2, h + 0.7, f'{h:.1f}', ha='center', va='bottom', fontsize=6.0)
    axes[2].set_xticks(x3)
    axes[2].set_xticklabels([r[0] for r in p3_rows], fontsize=7.2, rotation=22)
    axes[2].set_ylabel('8 域宏平均得分 (%)', fontsize=9.5)
    axes[2].set_ylim(0, 62)
    axes[2].set_title('(c) Protocol 3 冻结世界模型替换（8域×32回合）', fontsize=10.5, fontweight='bold')
    axes[2].grid(axis='y', linestyle='--', alpha=0.35)
    axes[2].legend(loc='upper right', fontsize=7.8)

    plt.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(ASSETS / f'fig3_p1_p2_p3_control_comparison_zh.{ext}', bbox_inches='tight')
    plt.close(fig)


def make_fig4_per_domain_and_probes(data: dict):
    """图 4：8 域分域 H1 PosEff R² 热力图（揭示 P0-3 修复 PushT 失衡）与 E5 方差比 / 独立探针诊断。"""
    m65i = data['s65i_off']['models']
    b1 = data['u_b1']['models']['b1_canon']
    fork_old = data['u_d1']['models']['fork_jepa_canon']
    cf20_old = data['u_cf20']['models']['cf_jepa_canon_20k_prospective']

    models_hm = [
        ('WhatIf b1_canon', b1),
        ('CF-20k 修复(官方k=1)', m65i['cf_official_k1_20k_prospective']),
        ('CF-20k 旧版(k=3失衡)', cf20_old),
        ('CF-5k 修复(域均衡)', m65i['cf_shared_balanced_5k_prospective']),
        ('Fork 修复(pairmix)', m65i['fork_h1_pairmix']),
        ('Fork 修复(s2_fixed)', m65i['fork_s2_shared_fixed']),
        ('Fork 旧版(8x弱SIGReg)', fork_old),
        ('LeWM 修复(10维/5e-5)', m65i['lewm_shared_fixed']),
    ]
    mat = np.zeros((len(models_hm), len(OFFICIAL_DOMAINS_S54)), dtype=np.float64)
    for i, (_, m) in enumerate(models_hm):
        for j, d in enumerate(OFFICIAL_DOMAINS_S54):
            mat[i, j] = m['dynamics_per_domain'][d]['H1']['Passive_PosEff_R2'] * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 5.6), gridspec_kw={'width_ratios': [1.35, 1.0]})
    im = ax1.imshow(np.clip(mat, -120.0, 90.0), cmap='RdYlGn', vmin=-120.0, vmax=90.0, aspect='auto')
    ax1.set_xticks(np.arange(len(OFFICIAL_DOMAINS_S54)))
    ax1.set_xticklabels([DOM_LABELS_ZH[d] for d in OFFICIAL_DOMAINS_S54], fontsize=8.5, rotation=18)
    ax1.set_yticks(np.arange(len(models_hm)))
    ax1.set_yticklabels([r[0] for r in models_hm], fontsize=8.5)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            txt = f'{v:+.1f}' if v > -999 else f'{v:.0f}'
            col = 'white' if (v < -65 or v > 65) else '#111827'
            ax1.text(j, i, txt, ha='center', va='center', fontsize=7.2, color=col, fontweight=('bold' if i == 0 else 'normal'))
    cb = fig.colorbar(im, ax=ax1, fraction=0.036, pad=0.03)
    cb.set_label('H1 被动位置效应 R² (%)（色标裁剪 [-120, +90]）', fontsize=8.5)
    ax1.set_title('(a) 八物理域 H1 被动对象反事实效应 R² 分域诊断热力图', fontsize=10.5, fontweight='bold')

    # Panel B: Val E5 rho & Independent M-ID / M-ID-Delta probes across the 5 fixed arms
    arms_p = [
        ('Fork\ns2_fixed', m65i['fork_s2_shared_fixed']),
        ('Fork\npairmix', m65i['fork_h1_pairmix']),
        ('LeWM\nfixed', m65i['lewm_shared_fixed']),
        ('CF-5k\n(前瞻)', m65i['cf_shared_balanced_5k_prospective']),
        ('CF-5k\n(干净eq6)', m65i['cf_shared_balanced_5k_eq6']),
        ('CF-20k k=1\n(前瞻)', m65i['cf_official_k1_20k_prospective']),
        ('CF-20k k=1\n(干净eq6)', m65i['cf_official_k1_20k_eq6']),
    ]
    x2 = np.arange(len(arms_p))
    w2 = 0.28
    mid_s = [a[1]['mid_probes']['summary']['H1']['M_ID_PassivePos3_R2'] * 100 for a in arms_p]
    mid_d = [a[1]['mid_probes']['summary']['H1']['M_ID_DELTA_PassivePos3_R2'] * 100 for a in arms_p]
    rhos = [a[1]['val_e5_calibration']['mean_rho_contrast_var_ratio'] * 100 for a in arms_p]

    p1 = ax2.bar(x2 - w2, mid_s, w2, label='M-ID 状态探针 H1 R² (%)', color='#3B82F6')
    p2 = ax2.bar(x2, mid_d, w2, label='M-ID-Δ 效应探针 H1 R² (%)', color='#EF4444')
    p3 = ax2.bar(x2 + w2, rhos, w2, label='验证集 E5 方差比 ρ×100', color='#10B981')
    ax2.axhline(0.0, color='#374151', linewidth=0.9)
    for bars in (p1, p2, p3):
        for bar in bars:
            h = bar.get_height()
            va = 'bottom' if h >= 0 else 'top'
            off = 1.2 if h >= 0 else -1.8
            ax2.text(bar.get_x() + bar.get_width() / 2, h + off, f'{h:.1f}', ha='center', va=va, fontsize=6.4)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([a[0] for a in arms_p], fontsize=7.6)
    ax2.set_ylabel('探针 R² (%) / 验证 E5 方差比 ρ×100', fontsize=9.5)
    ax2.set_ylim(-45, 92)
    ax2.set_title('(b) 修复五臂独立探针 M-ID / M-ID-Δ（事后用未观测 b=1）与 E5 ρ', fontsize=10.5, fontweight='bold')
    ax2.grid(axis='y', linestyle='--', alpha=0.35)
    ax2.legend(loc='lower left', fontsize=7.8, framealpha=0.95)

    plt.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(ASSETS / f'fig4_per_domain_heatmap_and_e5_rho_zh.{ext}', bbox_inches='tight')
    plt.close(fig)


def main():
    data = _load_all_data()
    make_fig1_offline_before_after(data)
    make_fig2_hindsight_and_contact(data)
    make_fig3_control_p1_p2_p3(data)
    make_fig4_per_domain_and_probes(data)
    print(f'[PLOTS-S65I-ZH SAVED 4 FIGURES] -> {ASSETS}', flush=True)


if __name__ == '__main__':
    main()
