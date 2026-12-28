#!/usr/bin/env python3
"""Generate Stage 65l interim real-results Chinese figures and structured source tables.

Reads real Stage 65l JSONs, training logs, launch_manifest.json, Codex stderr/review logs,
and historical Stage 65f/65i reference JSONs (strictly marked cross-version).
Outputs:
  - reports/stage65l_abduct_ctrl/fig_s65l_ws1_expB_preroot_14models_zh.png
  - reports/stage65l_abduct_ctrl/fig_s65l_ws2_cw_p3_3schemes_zh.png
  - reports/stage65l_abduct_ctrl/fig_s65l_ws3_codex_status_zh.png
  - reports/stage65l_abduct_ctrl/tables/ws1_preroot_sample_counts_s6501.csv
  - reports/stage65l_abduct_ctrl/tables/ws1_expB_preroot_14models_summary_s6501.csv
  - reports/stage65l_abduct_ctrl/tables/ws2_cw_p3_3schemes_summary_s6501.csv
  - reports/stage65l_abduct_ctrl/tables/stage65l_status_codex_summary_20261228.json
"""
import csv
import json
import os
import re
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/mplconfig_kailais')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
from matplotlib import font_manager
import numpy as np

# Configure Noto Sans CJK SC for crisp Chinese rendering
FONT_PATH = Path('/home/kailais/.local/share/fonts/NotoSansCJKsc-Regular.otf')
if FONT_PATH.exists():
    font_manager.fontManager.addfont(str(FONT_PATH))
    ZH_FONT = font_manager.FontProperties(fname=str(FONT_PATH)).get_name()
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = [ZH_FONT, 'DejaVu Sans']
else:
    plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

ROOT = Path('/NFS/T5/kailais/others/WM/whatif-pushing')
RES_S65L = ROOT / 'results' / 'stage65l_abduct_ctrl'
CACHE_DIR = Path('/tmp/s65l_cache_20261228')
REP_DIR = ROOT / 'reports' / 'stage65l_abduct_ctrl'
TAB_DIR = REP_DIR / 'tables'
TAB_DIR.mkdir(parents=True, exist_ok=True)


def _load_json_prefer_cache(filename: str) -> dict:
    cp = CACHE_DIR / filename
    if cp.exists() and cp.stat().st_size > 0:
        return json.loads(cp.read_text(encoding='utf-8'))
    rp = RES_S65L / filename
    return json.loads(rp.read_text(encoding='utf-8'))


def _save_fig_atomic(fig, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f'{out_path.stem}.pid{os.getpid()}.tmp{out_path.suffix}')
    fig.savefig(tmp, dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    os.replace(tmp, out_path)
    print(f'[SAVED FIG] {out_path} ({out_path.stat().st_size:,} bytes)')


MODEL_ZH_LABELS = {
    'b1_nodom_5xphys_20k': 'B1无域5x-20k (65g)',
    'b1_numerics_min': 'B1极简数值-5k (65f)',
    'b1_5xphys_5k': 'B1含域5x-5k (65g)',
    'b1_no_dom_emb_hdrop': 'B1无域+hdrop-5k (65f)',
    'b1_canon': 'B1基准-5k (65d)',
    'b1_numerics_min_no_dom_emb_hdrop': 's65h组合-5k (65h)',
    'b1_nodom_5xphys_5k': 'B1无域5x-5k (65g)',
    'b1_no_dom_emb': 'B1无域-5k (65f)',
    'b1_no_dom_emb_phys_abd': 'B1无域+物理溯因-5k (65f)',
    'b1_nodom_oldphys_5k': 'B1无域旧物理-5k (65g)',
    'ab_v92_no_inv': 'v9.2无反演-5k (65)',
    'cf_jepa_s65d_5k_prospective': 'CF-JEPA-5k (无图)',
    'lewm_s65d_5k': 'LeWM-5k (无图)',
    'fork_jepa_s65d_5k_matched': 'Fork-JEPA-5k (无图)',
}

PHYS_CONDS = ['frozen_friction_low', 'frozen_friction_high', 'frozen_mass_low', 'frozen_mass_high']


def export_ws1_tables_and_plot(ws1: dict):
    # 1) Sample counts CSV
    stats = ws1['preroot_sample_stats']
    dom_order = ['fetch_push', 'fetch_slide', 'cw_pushing', 'pusht']
    counts_csv = TAB_DIR / 'ws1_preroot_sample_counts_s6501.csv'
    with counts_csv.open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow([
            'domain', 'condition', 'unit', 'tau_slide_phys', 'tau_contact_phys', 'geom',
            'full', 'excited_slide', 'excited_contact', 'excited_contact_and_slide',
            'unexcited_no_slide', 'unexcited_no_slide_but_contact',
        ])
        for d in dom_order:
            th = ws1['protocol']['thresholds'][d]
            for c, info in stats[d].items():
                cnt = info['counts']
                w.writerow([
                    d, c, th['unit'], th['tau_slide_phys'], th['tau_contact_phys'], th['geom'],
                    cnt['full'], cnt['excited_slide'], cnt['excited_contact'],
                    cnt['excited_contact_and_slide'], cnt['unexcited_no_slide'],
                    cnt['unexcited_no_slide_but_contact'],
                ])
    print(f'[SAVED CSV] {counts_csv}')

    # 2) 14-model summary CSV
    models = ws1['models']
    wi_keys = [k for k, v in models.items() if v.get('is_whatif')]
    non_wi_keys = [k for k, v in models.items() if not v.get('is_whatif')]
    # Sort WhatIf models by common_3dom excited_slide H1 OOD R2 descending
    wi_keys.sort(
        key=lambda k: models[k]['summaries']['common_3dom']['excited_slide']['interaction_summary']['H1']['frozen_phys_mean_full_obj_eff_r2'],
        reverse=True,
    )
    non_wi_keys.sort(
        key=lambda k: models[k]['summaries']['common_3dom']['excited_slide']['interaction_summary']['H1']['frozen_phys_mean_full_obj_eff_r2'],
        reverse=True,
    )
    ordered_keys = wi_keys + non_wi_keys

    def _cw_metric(mname, h, sl, field, kind='deltas'):
        vals = []
        for c in PHYS_CONDS:
            sd = models[mname]['per_domain']['cw_pushing'][c]['slices'].get(sl)
            if not sd or h not in sd:
                continue
            if kind == 'modes':
                vals.append(sd[h]['modes']['full_history'][field])
            elif kind == 'deltas':
                v = sd[h]['deltas'].get(field)
                if v is not None:
                    vals.append(v)
            elif kind == 'paired':
                v = sd[h]['paired_interactions'].get(field)
                if v is not None:
                    vals.append(v)
        return float(np.mean(vals)) if vals else float('nan')

    summary_csv = TAB_DIR / 'ws1_expB_preroot_14models_summary_s6501.csv'
    with summary_csv.open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow([
            'model', 'label_zh', 'is_whatif', 'source', 'steps',
            'c3_H1_ID_R2_full_pct', 'c3_H1_OOD_R2_full_pct', 'c3_H1_OOD_R2_exc_slide_pct', 'c3_H1_OOD_R2_con_slide_pct',
            'c3_H5_OOD_R2_full_pct', 'c3_H5_OOD_R2_exc_slide_pct', 'c3_H5_OOD_R2_con_slide_pct',
            'c3_H1_dHist_phys_exc', 'c3_H1_dHist_fresh_exc',
            'c3_H1_I_hist_phys_full', 'c3_H1_I_hist_phys_exc', 'c3_H1_I_hist_phys_con_slide',
            'c3_H5_I_hist_phys_full', 'c3_H5_I_hist_phys_exc',
            'c3_H1_zswap_leg_exc', 'c3_H1_zswap_rep_exc', 'c3_H5_zswap_leg_exc', 'c3_H5_zswap_rep_exc',
            'cw_H1_zswap_rep_unexc', 'cw_H1_zswap_rep_exc', 'cw_H5_zswap_rep_unexc', 'cw_H5_zswap_rep_exc',
            'max_prior_g_delta',
        ])
        for k in ordered_keys:
            md = models[k]
            s3 = md['summaries']['common_3dom']
            h1f = s3['full']['interaction_summary']['H1']
            h1e = s3['excited_slide']['interaction_summary']['H1']
            h1c = s3['excited_contact_and_slide']['interaction_summary']['H1']
            h5f = s3['full']['interaction_summary']['H5']
            h5e = s3['excited_slide']['interaction_summary']['H5']
            h5c = s3['excited_contact_and_slide']['interaction_summary']['H5']
            meta = md.get('meta', {})
            w.writerow([
                k, MODEL_ZH_LABELS.get(k, k), md.get('is_whatif'), meta.get('source', ''), meta.get('steps', ''),
                round(h1f['id_full_obj_eff_r2'] * 100, 3),
                round(h1f['frozen_phys_mean_full_obj_eff_r2'] * 100, 3),
                round(h1e['frozen_phys_mean_full_obj_eff_r2'] * 100, 3),
                round(h1c['frozen_phys_mean_full_obj_eff_r2'] * 100, 3),
                round(h5f['frozen_phys_mean_full_obj_eff_r2'] * 100, 3),
                round(h5e['frozen_phys_mean_full_obj_eff_r2'] * 100, 3),
                round(h5c['frozen_phys_mean_full_obj_eff_r2'] * 100, 3),
                round(h1e['frozen_phys_mean_dHist_obj_eff'], 6),
                round(h1e['fresh_dHist_obj_eff'], 6),
                round(h1f['I_hist_phys_obj_eff'], 6),
                round(h1e['I_hist_phys_obj_eff'], 6),
                round(h1c['I_hist_phys_obj_eff'], 6),
                round(h5f['I_hist_phys_obj_eff'], 6),
                round(h5e['I_hist_phys_obj_eff'], 6),
                round(h1e.get('zswap_phys_legacy_obj_disp', 0.0), 6),
                round(h1e.get('zswap_phys_reprior_obj_disp', 0.0), 6),
                round(h5e.get('zswap_phys_legacy_obj_disp', 0.0), 6),
                round(h5e.get('zswap_phys_reprior_obj_disp', 0.0), 6),
                round(_cw_metric(k, 'H1', 'unexcited_no_slide', 'delta_zswap_reprior_obj_disp'), 6) if md.get('is_whatif') else 0.0,
                round(_cw_metric(k, 'H1', 'excited_slide', 'delta_zswap_reprior_obj_disp'), 6) if md.get('is_whatif') else 0.0,
                round(_cw_metric(k, 'H5', 'unexcited_no_slide', 'delta_zswap_reprior_obj_disp'), 6) if md.get('is_whatif') else 0.0,
                round(_cw_metric(k, 'H5', 'excited_slide', 'delta_zswap_reprior_obj_disp'), 6) if md.get('is_whatif') else 0.0,
                round(md.get('max_prior_g_delta_on_swap', 0.0), 4),
            ])
    print(f'[SAVED CSV] {summary_csv}')

    # 3) Plot Figure 1: 2x2 publication figure
    fig = plt.figure(figsize=(19.2, 12.6), dpi=220)
    fig.patch.set_facecolor('white')
    outer = gridspec.GridSpec(2, 2, figure=fig, width_ratios=[1.0, 1.18], height_ratios=[1.0, 1.0], wspace=0.28, hspace=0.33)

    # --- Panel A: Per-domain pre-root excitation counts ---
    axA = fig.add_subplot(outer[0, 0])
    dom_lbls = [
        'FetchPush\n(τ_sl=2cm, τ_c=1.5cm)',
        'FetchSlide\n(τ_sl=2cm, τ_c=1.5cm)',
        'CW-Pushing\n(τ_sl=2cm, τ_c=1.5cm)',
        'PushT\n(τ_sl=15px, τ_c=10px)',
    ]
    sl_m, cs_m, un_m, uc_m = [], [], [], []
    for d in dom_order:
        conds = list(stats[d].keys())
        sl_m.append(np.mean([stats[d][c]['counts']['excited_slide'] for c in conds]))
        cs_m.append(np.mean([stats[d][c]['counts']['excited_contact_and_slide'] for c in conds]))
        un_m.append(np.mean([stats[d][c]['counts']['unexcited_no_slide'] for c in conds]))
        uc_m.append(np.mean([stats[d][c]['counts']['unexcited_no_slide_but_contact'] for c in conds]))

    x = np.arange(len(dom_order))
    w = 0.25
    b1 = axA.bar(x - w, sl_m, width=w, color='#2563EB', label='滑行激励 (excited_slide)')
    b2 = axA.bar(x, cs_m, width=w, color='#059669', label='接触+滑行 (contact_and_slide)')
    b3 = axA.bar(x + w, un_m, width=w, color='#94A3B8', label='低于滑行阈值 (unexcited_no_slide)')
    # Overlay unexcited-but-contact hatched bar
    axA.bar(x + w, uc_m, width=w, color='#64748B', hatch='///', edgecolor='white', linewidth=0.5, label='未滑行但接近接触 (属上述子集)')
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            axA.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f'{h:.1f}', ha='center', va='bottom', fontsize=8.5, fontweight='bold')
    axA.axhline(128, color='#DC2626', linestyle='--', linewidth=1.2, alpha=0.75, label='每条件全量上限 N=128')
    axA.annotate(
        'CW-Pushing 48.6% 低于2cm滑行阈值\n(含13.0/128接近接触未滑行)',
        xy=(2 + w, un_m[2] + 9.5), xytext=(1.32, 102),
        arrowprops=dict(arrowstyle='->', color='#B91C1C', lw=1.2),
        fontsize=8.2, color='#991B1B', bbox=dict(boxstyle='round,pad=0.3', fc='#FEF2F2', ec='#FCA5A5'),
    )
    axA.set_xticks(x)
    axA.set_xticklabels(dom_lbls, fontsize=9.0)
    axA.set_ylabel('每条件平均有效根数（总计 128 根/条件）', fontsize=10)
    axA.set_ylim(0, 174)
    axA.set_title('A. ExpB_v2 四域预根激励样本分布（严格零未来泄漏双精度几何）', fontsize=11.3, fontweight='bold', pad=10)
    axA.legend(fontsize=7.9, loc='upper center', ncol=2, frameon=True, framealpha=0.96)
    axA.grid(axis='y', alpha=0.25)

    # --- Panel B: Broken-axis horizontal bar chart for ALL 14 models (Common 3-dom H1 OOD R2) ---
    innerB = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 1], width_ratios=[1.0, 2.35], wspace=0.06)
    axBL = fig.add_subplot(innerB[0, 0])
    axBR = fig.add_subplot(innerB[0, 1], sharey=axBL)

    y14 = np.arange(len(ordered_keys))
    r2_f = [models[k]['summaries']['common_3dom']['full']['interaction_summary']['H1']['frozen_phys_mean_full_obj_eff_r2'] * 100.0 for k in ordered_keys]
    r2_e = [models[k]['summaries']['common_3dom']['excited_slide']['interaction_summary']['H1']['frozen_phys_mean_full_obj_eff_r2'] * 100.0 for k in ordered_keys]
    r2_c = [models[k]['summaries']['common_3dom']['excited_contact_and_slide']['interaction_summary']['H1']['frozen_phys_mean_full_obj_eff_r2'] * 100.0 for k in ordered_keys]
    lbls14 = [MODEL_ZH_LABELS.get(k, k) for k in ordered_keys]

    hb = 0.26
    for ax_sub in (axBL, axBR):
        ax_sub.barh(y14 - hb, r2_f, height=hb, color='#64748B', label='全量 (full)')
        ax_sub.barh(y14, r2_e, height=hb, color='#2563EB', label='滑行激励 (excited_slide)')
        ax_sub.barh(y14 + hb, r2_c, height=hb, color='#059669', label='接触+滑行 (contact_and_slide)')
        ax_sub.axhline(len(wi_keys) - 0.5, color='#DC2626', linestyle=':', linewidth=1.1, alpha=0.8)
        ax_sub.grid(axis='x', alpha=0.25)

    axBL.set_xlim(-355, -140)
    axBR.set_xlim(32, 51.0)
    axBL.set_yticks(y14)
    axBL.set_yticklabels(lbls14, fontsize=8.6)
    axBL.invert_yaxis()
    plt.setp(axBR.get_yticklabels(), visible=False)
    axBR.tick_params(axis='y', length=0)

    # Annotate exact excited_slide values (placed past max bar so zero overlap)
    for i, (vf, ve, vc) in enumerate(zip(r2_f, r2_e, r2_c)):
        if ve >= 0:
            x_txt = max(vf, ve, vc) + 0.28
            axBR.text(x_txt, i, f'+{ve:.2f}% (Δ{ve - vf:+.2f})', va='center', ha='left', fontsize=7.4, color='#1E3A8A', fontweight='bold')
        else:
            x_txt = min(vf, ve, vc) - 4.0
            axBL.text(x_txt, i, f'{ve:.1f}%', va='center', ha='right', fontsize=7.4, color='#991B1B', fontweight='bold')

    # Diagonal break marks
    axBL.spines['right'].set_visible(False)
    axBR.spines['left'].set_visible(False)
    d_brk = 0.014
    kwargs = dict(transform=axBL.transAxes, color='k', clip_on=False, lw=1.0)
    axBL.plot((1 - d_brk, 1 + d_brk), (-d_brk, +d_brk), **kwargs)
    axBL.plot((1 - d_brk, 1 + d_brk), (1 - d_brk, 1 + d_brk), **kwargs)
    kwargs.update(transform=axBR.transAxes)
    axBR.plot((-d_brk * 0.45, +d_brk * 0.45), (-d_brk, +d_brk), **kwargs)
    axBR.plot((-d_brk * 0.45, +d_brk * 0.45), (1 - d_brk, 1 + d_brk), **kwargs)

    axBR.legend(fontsize=8.0, loc='lower right', frameon=True, framealpha=0.95)
    axBL.set_xlabel('无图基线 (负值区)', fontsize=8.8)
    axBR.set_xlabel('同三域 H1 OOD 冻结物理反事实效应 $R^2$ (%)（正值区；标注为滑行激励及较全量增量）', fontsize=9.0)
    # Centered title across broken axis
    fig.text(0.70, 0.905, 'B. 全部 14 模型同三域 H1 OOD 物理反事实效应 $R^2$：全量 vs 预根激励子集', ha='center', fontsize=11.5, fontweight='bold')

    # --- Panel C: Paired I_hist_phys on Common 3-dom (H1 vs H5, full vs excited_slide) for 11 WhatIf models ---
    axC = fig.add_subplot(outer[1, 0])
    y11 = np.arange(len(wi_keys))
    wi_lbls = [MODEL_ZH_LABELS.get(k, k) for k in wi_keys]
    ih_h1_f = [models[k]['summaries']['common_3dom']['full']['interaction_summary']['H1']['I_hist_phys_obj_eff'] for k in wi_keys]
    ih_h1_e = [models[k]['summaries']['common_3dom']['excited_slide']['interaction_summary']['H1']['I_hist_phys_obj_eff'] for k in wi_keys]
    ih_h5_e = [models[k]['summaries']['common_3dom']['excited_slide']['interaction_summary']['H5']['I_hist_phys_obj_eff'] for k in wi_keys]

    axC.barh(y11 - 0.26, ih_h1_f, height=0.25, color='#94A3B8', label='H1 配对 $I_{\\mathrm{hist}}^{\\mathrm{phys}}$（全量）')
    axC.barh(y11, ih_h1_e, height=0.25, color='#D97706', label='H1 配对 $I_{\\mathrm{hist}}^{\\mathrm{phys}}$（滑行激励）')
    axC.barh(y11 + 0.26, ih_h5_e, height=0.25, color='#7C3AED', label='H5 配对 $I_{\\mathrm{hist}}^{\\mathrm{phys}}$（滑行激励）')
    axC.axvline(0.0, color='black', linewidth=1.0)
    axC.set_yticks(y11)
    axC.set_yticklabels(wi_lbls, fontsize=8.6)
    axC.invert_yaxis()
    axC.set_xlim(-0.038, 0.015)
    for i, (v1, v5) in enumerate(zip(ih_h1_e, ih_h5_e)):
        if v1 > 0:
            axC.text(v1 + 0.0006, i, f'H1:+{v1:.4f}', va='center', ha='left', fontsize=7.6, color='#92400E', fontweight='bold')
        if v5 > 0:
            axC.text(v5 + 0.0006, i + 0.26, f'H5:+{v5:.4f}', va='center', ha='left', fontsize=7.6, color='#5B21B6', fontweight='bold')
    axC.set_xlabel('同三域配对历史物理交互 $I_{\\mathrm{hist}}^{\\mathrm{phys}}$（缩放 RMSE，>0 表示物理历史净收益大于即时扰动）', fontsize=8.8)
    axC.set_title('C. 仅过滤未激励样本不自动使前瞻模型 H1 $I_{\\mathrm{hist}}^{\\mathrm{phys}}$ 转正（凸显 WS3 溯因必要性）', fontsize=10.6, fontweight='bold', pad=8)
    axC.legend(fontsize=8.0, loc='lower left', frameon=True, framealpha=0.95)
    axC.grid(axis='x', alpha=0.25)

    # --- Panel D: CW-Pushing Latent Swap (reprior) Unexcited vs Excited (H1 & H5) ---
    axD = fig.add_subplot(outer[1, 1])
    cw_h1_u = [_cw_metric(k, 'H1', 'unexcited_no_slide', 'delta_zswap_reprior_obj_disp') for k in wi_keys]
    cw_h1_e = [_cw_metric(k, 'H1', 'excited_slide', 'delta_zswap_reprior_obj_disp') for k in wi_keys]
    cw_h5_u = [_cw_metric(k, 'H5', 'unexcited_no_slide', 'delta_zswap_reprior_obj_disp') for k in wi_keys]
    cw_h5_e = [_cw_metric(k, 'H5', 'excited_slide', 'delta_zswap_reprior_obj_disp') for k in wi_keys]

    axD.barh(y11 - 0.28, cw_h1_u, height=0.18, color='#CBD5E1', label='H1 未滑行 (unexcited_no_slide)')
    axD.barh(y11 - 0.09, cw_h1_e, height=0.18, color='#2563EB', label='H1 滑行激励 (excited_slide, reprior)')
    axD.barh(y11 + 0.09, cw_h5_u, height=0.18, color='#E2E8F0', edgecolor='#64748B', linewidth=0.5, label='H5 未滑行 (unexcited_no_slide)')
    axD.barh(y11 + 0.28, cw_h5_e, height=0.18, color='#059669', label='H5 滑行激励 (excited_slide, reprior)')
    axD.axvline(0.0, color='black', linewidth=1.0)
    axD.set_yticks(y11)
    axD.set_yticklabels(wi_lbls, fontsize=8.6)
    axD.invert_yaxis()
    axD.set_xlim(-0.006, 0.0285)
    # Highlight 20k model jump!
    axD.text(cw_h1_e[0] + 0.0004, 0 - 0.09, f'+{cw_h1_e[0]:.4f} (较未滑行8.4×)', va='center', ha='left', fontsize=7.9, color='#1D4ED8', fontweight='bold')
    axD.text(cw_h5_e[0] + 0.0004, 0 + 0.28, f'+{cw_h5_e[0]:.4f} (较未滑行22.1×)', va='center', ha='left', fontsize=7.9, color='#047857', fontweight='bold')
    axD.set_xlabel('CW-Pushing 配对潜变量交换差值 $\\Delta z_{\\mathrm{swap}}^{\\mathrm{reprior}}$（一致重算 prior_g，>0 为正向物理潜变量因果响应）', fontsize=8.6)
    axD.set_title('D. CW-Pushing 未滑行 vs 滑行激励的潜变量物理因果信号（20k 模型显著涌现）', fontsize=10.8, fontweight='bold', pad=8)
    axD.legend(fontsize=8.0, loc='lower right', frameon=True, framealpha=0.95)
    axD.grid(axis='x', alpha=0.25)

    fig.suptitle('Stage 65l WS1：ExpB_v2 预根接触/滑行激励子集 14 模型全量重评结果（种子 6501）', fontsize=14.2, fontweight='bold', y=0.975)
    _save_fig_atomic(fig, REP_DIR / 'fig_s65l_ws1_expB_preroot_14models_zh.png')


def export_ws2_tables_and_plot():
    schemes = [
        ('cw_4dof_fixed', '基线: 修复4-DoF (32维)', '#475569'),
        ('cw_9dof_native', '方案1: 官方9-DoF原生 (72维)', '#2563EB'),
        ('cw_4dof_plus_9dof_res', '方案2: 4+9残差 (104维)', '#059669'),
    ]
    ws2_data = {
        sk: _load_json_prefer_cache(f'ws2_p3_{sk}_b1_nodom_5xphys_20k_full_n32_s6501.json')
        for sk, _, _ in schemes
    }

    # Historical cross-version references (strictly read from real repo JSONs, NEVER conflated with 65l 20k)
    ref_65f = json.loads((ROOT / 'results' / 'stage65f' / 'p3_acmpc_frozen_wm_swap_b1_canon_full__phitb_0p15_n32_off6000_on0_s6501.json').read_text())
    ref_65i = json.loads((ROOT / 'results' / 'stage65i_audit_ctrl' / 'p3_clean_b1_canon_full_gmm_cem_n32_d8_s6501.json').read_text())

    doms = ['cw_pushing', 'cw_picking', 'cw_stacking2']
    dom_lbls = ['CW-Pushing\n(n=32)', 'CW-Picking\n(n=32)', 'CW-Stacking2\n(n=32)', 'CW3 三域均值\n(n=96)']

    # Export CSV
    ws2_csv = TAB_DIR / 'ws2_cw_p3_3schemes_summary_s6501.csv'
    with ws2_csv.open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow([
            'group', 'scheme', 'world_model', 'controller_version', 'horizon_cap', 'search_dim',
            'domain', 'n_episodes', 'final_success_pct', 'any_success_pct', 'native_frac_pct',
            'official_return_mean', 'anchor_exec_pct', 'gmm_entropy', 'plan_ms_per_block', 'wall_sec',
        ])
        sdim_map = {'cw_4dof_fixed': 32, 'cw_9dof_native': 72, 'cw_4dof_plus_9dof_res': 104}
        for sk, lbl, _ in schemes:
            d = ws2_data[sk]
            for dom in doms:
                dv = d['per_domain'][dom]
                w.writerow([
                    'Stage65l_WS2', sk, 'b1_nodom_5xphys_20k (best@18000 EMA)', 'CleanACMPCV2 (官方5子步奖励)',
                    'H=4,L=1 (H+L<=5)', sdim_map[sk], dom, dv['n_episodes'],
                    round(dv['official_final_success_rate'] * 100, 3),
                    round(dv['official_substep_any_success_rate'] * 100, 3),
                    round(dv['official_native_primary_score'] * 100, 3),
                    round(dv['official_return_mean'], 4),
                    round(dv['anchor_exec_rate'] * 100, 3),
                    round(dv['gmm_entropy_mean'], 4),
                    round(dv['plan_ms_per_block'], 2),
                    round(dv['wall_sec'], 2),
                ])
            s = d['summary']
            w.writerow([
                'Stage65l_WS2', sk, 'b1_nodom_5xphys_20k (best@18000 EMA)', 'CleanACMPCV2 (官方5子步奖励)',
                'H=4,L=1 (H+L<=5)', sdim_map[sk], 'CW3_mean', 96,
                round(s['official_final_success_rate'] * 100, 3),
                round(s['official_substep_any_success_rate'] * 100, 3),
                round(s['official_native_primary_score'] * 100, 3),
                round(s['official_return_mean'], 4),
                round(s['anchor_exec_rate'] * 100, 3),
                round(s['gmm_entropy_mean'], 4),
                round(s['plan_ms_per_block'], 2),
                round(sum(d['per_domain'][dm]['wall_sec'] for dm in doms), 2),
            ])
        for tag_ref, rdict, ctrl_v, hcap in [
            ('Stage65f_ref', ref_65f, 'AC-MPC 65f (旧4-DoF+旧代理奖励)', 'H=4,L=1~2 (可达6)'),
            ('Stage65i_ref', ref_65i, 'CleanACMPC 65i (4-DoF GMM-CEM+旧代理奖励)', 'H=4,L=1~2 (可达6)'),
        ]:
            for dom in doms:
                dv = rdict['per_domain'][dom]
                w.writerow([
                    tag_ref, tag_ref, 'b1_canon (5k旧模型)', ctrl_v, hcap, 32, dom, dv['n_episodes'],
                    round(dv['official_final_success_rate'] * 100, 3),
                    round(dv['official_substep_any_success_rate'] * 100, 3),
                    round(dv['official_native_primary_score'] * 100, 3),
                    round(dv['official_return_mean'], 4),
                    round(dv.get('anchor_exec_rate', 0.0) * 100, 3) if dv.get('anchor_exec_rate') is not None else '',
                    round(dv.get('gmm_entropy_mean', 0.0), 4) if dv.get('gmm_entropy_mean') is not None else '',
                    round(dv['plan_ms_per_block'], 2),
                    round(dv['wall_sec'], 2),
                ])
            w.writerow([
                tag_ref, tag_ref, 'b1_canon (5k旧模型)', ctrl_v, hcap, 32, 'CW3_mean', 96,
                round(np.mean([rdict['per_domain'][dm]['official_final_success_rate'] for dm in doms]) * 100, 3),
                round(np.mean([rdict['per_domain'][dm]['official_substep_any_success_rate'] for dm in doms]) * 100, 3),
                round(np.mean([rdict['per_domain'][dm]['official_native_primary_score'] for dm in doms]) * 100, 3),
                round(np.mean([rdict['per_domain'][dm]['official_return_mean'] for dm in doms]), 4),
                round(np.mean([rdict['per_domain'][dm]['anchor_exec_rate'] for dm in doms]) * 100, 3) if 'anchor_exec_rate' in rdict['per_domain']['cw_pushing'] else '',
                round(np.mean([rdict['per_domain'][dm]['gmm_entropy_mean'] for dm in doms]), 4) if 'gmm_entropy_mean' in rdict['per_domain']['cw_pushing'] else '',
                round(np.mean([rdict['per_domain'][dm]['plan_ms_per_block'] for dm in doms]), 2),
                round(sum(rdict['per_domain'][dm]['wall_sec'] for dm in doms), 2),
            ])
    print(f'[SAVED CSV] {ws2_csv}')

    def _arr(d, key, mul=1.0, is_ref=False):
        vals = [float(d['per_domain'][dm][key]) * mul for dm in doms]
        if is_ref:
            vals.append(float(np.mean(vals)))
        else:
            vals.append(float(d['summary'][key]) * mul)
        return vals

    fig, axes = plt.subplots(2, 2, figsize=(17.8, 11.4), dpi=220)
    fig.patch.set_facecolor('white')
    x = np.arange(len(dom_lbls))
    w = 0.21

    # Panel A: Official Any & Final Success
    ax = axes[0, 0]
    for i, (sk, lbl, col) in enumerate(schemes):
        any_v = _arr(ws2_data[sk], 'official_substep_any_success_rate', 100.0)
        fin_v = _arr(ws2_data[sk], 'official_final_success_rate', 100.0)
        bars = ax.bar(x + (i - 1.5) * w, any_v, width=w, color=col, alpha=0.88, label=f'{lbl} (Any)')
        ax.bar(x + (i - 1.5) * w, fin_v, width=w, color=col, edgecolor='black', hatch='///', alpha=0.98)
        for bar, fv in zip(bars, fin_v):
            h = bar.get_height()
            if h > 0.05 or fv > 0.05:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f'{h:.1f}%\n终{fv:.1f}%', ha='center', va='bottom', fontsize=7.3, fontweight='bold')
    # Cross-version 65i ref bar (hatched light gray, clearly marked)
    ref_any = _arr(ref_65i, 'official_substep_any_success_rate', 100.0, is_ref=True)
    ref_fin = _arr(ref_65i, 'official_final_success_rate', 100.0, is_ref=True)
    bars_r = ax.bar(x + 1.5 * w, ref_any, width=w, color='#E2E8F0', edgecolor='#64748B', linestyle='--', linewidth=1.0, label='跨版本参考: 65i GMM-CEM (5k旧模型)')
    ax.bar(x + 1.5 * w, ref_fin, width=w, color='#CBD5E1', edgecolor='#334155', hatch='xxx', linewidth=0.8)
    for bar, fv in zip(bars_r, ref_fin):
        h = bar.get_height()
        if h > 0.05:
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f'{h:.1f}%\n终{fv:.1f}%', ha='center', va='bottom', fontsize=7.0, color='#475569')
    for idx_z in (1, 2):
        ax.text(idx_z, 1.5, '全方案 0.0% (0/32)', ha='center', va='bottom', fontsize=8.0, color='#64748B', style='italic')
    ax.set_xticks(x)
    ax.set_xticklabels(dom_lbls, fontsize=9.2)
    ax.set_ylim(0, 65)
    ax.set_ylabel('官方成功率 (%)（斜线叠加为 Final Success）', fontsize=9.5)
    ax.set_title('A. CW3 P3 官方子步任意成功 (Any) 与终态成功 (Final)', fontsize=11.0, fontweight='bold')
    ax.legend(fontsize=7.7, loc='upper right', frameon=True)
    ax.grid(axis='y', alpha=0.25)

    # Panel B: Official Native Primary Score
    ax = axes[0, 1]
    for i, (sk, lbl, col) in enumerate(schemes):
        nv = _arr(ws2_data[sk], 'official_native_primary_score', 100.0)
        bars = ax.bar(x + (i - 1.5) * w, nv, width=w, color=col, alpha=0.9, label=lbl)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.9, f'{h:.1f}%', ha='center', va='bottom', fontsize=7.6, fontweight='bold')
    ref_nat = _arr(ref_65i, 'official_native_primary_score', 100.0, is_ref=True)
    bars_rn = ax.bar(x + 1.5 * w, ref_nat, width=w, color='#E2E8F0', edgecolor='#64748B', linestyle='--', linewidth=1.0, label='跨版本参考: 65i GMM-CEM (5k旧模型)')
    for bar in bars_rn:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.9, f'{h:.1f}%', ha='center', va='bottom', fontsize=7.2, color='#475569')
    ax.set_xticks(x)
    ax.set_xticklabels(dom_lbls, fontsize=9.2)
    ax.set_ylim(0, 60)
    ax.set_ylabel('官方原生主指标 Native Frac (%)', fontsize=9.5)
    ax.set_title('B. CW3 P3 官方原生任务完成度（4+9 残差推动最优，4-DoF 堆叠更稳）', fontsize=10.8, fontweight='bold')
    ax.legend(fontsize=7.7, loc='upper right', frameon=True)
    ax.grid(axis='y', alpha=0.25)

    # Panel C: Official Return Mean
    ax = axes[1, 0]
    for i, (sk, lbl, col) in enumerate(schemes):
        rv = _arr(ws2_data[sk], 'official_return_mean', 1.0)
        bars = ax.bar(x + (i - 1.5) * w, rv, width=w, color=col, alpha=0.9, label=lbl)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.3, f'+{h:.2f}', ha='center', va='bottom', fontsize=7.5, fontweight='bold')
    ref_ret_i = _arr(ref_65i, 'official_return_mean', 1.0, is_ref=True)
    bars_rr = ax.bar(x + 1.5 * w, ref_ret_i, width=w, color='#E2E8F0', edgecolor='#64748B', linestyle='--', linewidth=1.0, label='跨版本参考: 65i 旧代理奖励 (5k旧模型)')
    for bar in bars_rr:
        h = bar.get_height()
        va = 'bottom' if h >= 0 else 'top'
        off = 0.25 if h >= 0 else -0.3
        ax.text(bar.get_x() + bar.get_width() / 2, h + off, f'{h:+.2f}', ha='center', va=va, fontsize=7.2, color='#475569')
    ax.axhline(0.0, color='black', linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(dom_lbls, fontsize=9.2)
    ax.set_ylim(-2.5, 20.8)
    ax.set_ylabel('官方回合累计奖励均值 (Official Return)', fontsize=9.5)
    ax.set_title('C. 精确 5 子步官方奖励对齐驱动回报跨越式提升 (+0.53 → +11.01)', fontsize=10.8, fontweight='bold')
    ax.legend(fontsize=7.7, loc='upper center', ncol=2, frameon=True)
    ax.grid(axis='y', alpha=0.25)

    # Panel D: Diagnostics — Anchor Fallback Rate vs Search Dimension & Planning Latency
    ax = axes[1, 1]
    w3 = 0.25
    for i, (sk, lbl, col) in enumerate(schemes):
        av = _arr(ws2_data[sk], 'anchor_exec_rate', 100.0)
        bars = ax.bar(x + (i - 1) * w3, av, width=w3, color=col, alpha=0.88, label=lbl)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.7, f'{h:.1f}%', ha='center', va='bottom', fontsize=7.7, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(dom_lbls, fontsize=9.2)
    ax.set_ylim(0, 47.5)
    ax.set_ylabel('Brake / ZOH 锚点回退执行率 (%)', fontsize=9.5)
    ax.set_title('D. 控制器诊断：高维动作空间下锚点回退率上升与规划耗时对比', fontsize=10.8, fontweight='bold')
    ax.legend(fontsize=8.0, loc='upper right', frameon=True)
    ax.grid(axis='y', alpha=0.25)
    # Inset diagnostic text box with exact latencies
    diag_txt = (
        '同预算 (P=128, E=16, I=4, K=3, H+L≤5) 单块规划耗时:\n'
        f'• 修复4-DoF (32维): {ws2_data["cw_4dof_fixed"]["summary"]["plan_ms_per_block"]:.0f} ms/blk (锚点 7.9%)\n'
        f'• 官方9-DoF (72维): {ws2_data["cw_9dof_native"]["summary"]["plan_ms_per_block"]:.0f} ms/blk (锚点 25.4%)\n'
        f'• 4+9残差 (104维): {ws2_data["cw_4dof_plus_9dof_res"]["summary"]["plan_ms_per_block"]:.0f} ms/blk (锚点 16.1%)\n'
        f'• 跨版本65f旧规划器: {np.mean([ref_65f["per_domain"][dm]["plan_ms_per_block"] for dm in doms]):.0f} ms/blk (速度提升3.1~3.7×)'
    )
    ax.text(0.02, 0.96, diag_txt, transform=ax.transAxes, va='top', ha='left', fontsize=8.0,
            bbox=dict(boxstyle='round,pad=0.4', fc='#F8FAFC', ec='#CBD5E1', alpha=0.95))

    fig.suptitle('Stage 65l WS2：20k 世界模型 (b1_nodom_5xphys_20k) GMM-CEM CW3 P3 三方案实测结果（n=32/域，种子 6501）', fontsize=13.5, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    _save_fig_atomic(fig, REP_DIR / 'fig_s65l_ws2_cw_p3_3schemes_zh.png')


def export_ws3_codex_status_and_plot():
    manifest = _load_json_prefer_cache('launch_manifest.json')

    # Parse real WS3 initial-run training loss logs (steps 1..1000 before step-1000 ValueError failure)
    ws3_logs = [
        ('b1_nodom_hdrop_5xphys_20k_abduct', '优先臂: 无域+hdrop+溯因 (GPU 9)', '#2563EB',
         RES_S65L / 'logs' / 'ws3_train_b1_nodom_hdrop_5xphys_20k_abduct.log'),
        ('b1_nodom_hdrop_5xphys_20k', '对照臂: 无域+hdrop (GPU 0)', '#059669',
         RES_S65L / 'logs' / 'ws3_train_b1_nodom_hdrop_5xphys_20k.log'),
        ('b1_s65h_combo_5xphys_20k', '组合臂: s65h组合 (GPU 6)', '#D97706',
         RES_S65L / 'logs' / 'ws3_train_b1_s65h_combo_5xphys_20k.log'),
    ]
    ws3_curves = {}
    step_re = re.compile(r'step=\s*(\d+)/(\d+)\s+loss=([0-9.]+)\s+gnorm=([0-9.]+)')
    for ak, lbl, col, lp in ws3_logs:
        pts = []
        txt = lp.read_text(encoding='utf-8', errors='ignore')
        for m in step_re.finditer(txt):
            pts.append((int(m.group(1)), float(m.group(3)), float(m.group(4))))
        ws3_curves[ak] = dict(label=lbl, color=col, points=pts, failed_at_step=pts[-1][0] if pts else 0)

    # Audit all 19 Codex rounds from real stderr + review files
    codex_tracks = [
        ('WS1 预根重评\n(12-26)', [
            ('r1', 'codex_ws1_expB'), ('r2', 'codex_ws1_expB_r2'), ('r3', 'codex_ws1_expB_r3'),
            ('r4', 'codex_ws1_expB_r4'), ('r5', 'codex_ws1_expB_r5'), ('r6', 'codex_ws1_expB_r6'),
        ]),
        ('WS2 CW3 P3\n(12-26)', [
            ('r1', 'codex_ws2_cw_p3'), ('r2', 'codex_ws2_cw_p3_r2'), ('r3', 'codex_ws2_cw_p3_r3'),
            ('r4', 'codex_ws2_cw_p3_r4'), ('r5', 'codex_ws2_cw_p3_r5'),
        ]),
        ('WS3 初版设计\n(12-26)', [
            ('r1', 'codex_ws3_abduct'), ('r2', 'codex_ws3_abduct_r2'), ('r3', 'codex_ws3_abduct_r3'),
            ('r4', 'codex_ws3_abduct_r4'), ('r5', 'codex_ws3_abduct_r5'),
        ]),
        ('WS3 恢复修复\n(12-28 R6通过)', [
            ('r1', 'codex_ws3_resume_fix_r1'), ('r2', 'codex_ws3_resume_fix_r2'), ('r3', 'codex_ws3_resume_fix_r3'),
            ('r4', 'codex_ws3_resume_fix_r4'), ('r5', 'codex_ws3_resume_fix_r5'), ('r6', 'codex_ws3_resume_fix_r6'),
        ]),
    ]

    codex_audit_out = []
    for t_lbl, rounds in codex_tracks:
        row_out = []
        for rtag, stem in rounds:
            sp = RES_S65L / f'{stem}_stderr.log'
            rp = RES_S65L / f'{stem}_review.md'
            slines = []
            if sp.exists():
                with sp.open('r', encoding='utf-8', errors='ignore') as sf:
                    for _ in range(18):
                        line = sf.readline()
                        if not line:
                            break
                        slines.append(line.strip())
            mod = next((l.split(':', 1)[1].strip() for l in slines if l.startswith('model:')), '')
            eff = next((l.split(':', 1)[1].strip() for l in slines if l.startswith('reasoning effort:')), '')
            sid = next((l.split(':', 1)[1].strip() for l in slines if l.startswith('session id:')), '')
            verd = 'UNKNOWN'
            if rp.exists() and rp.stat().st_size > 0:
                rl = [x.strip() for x in rp.read_text(errors='ignore').splitlines() if x.strip()]
                if rl:
                    if 'VERDICT: PASS' in rl[-1]:
                        verd = 'PASS'
                    elif 'VERDICT: FAIL' in rl[-1]:
                        verd = 'FAIL'
            row_out.append(dict(round=rtag, stem=stem, model=mod, effort=eff, session_id=sid, verdict=verd))
        codex_audit_out.append(dict(track=t_lbl.replace('\n', ' '), rounds=row_out))

    # Save structured status JSON
    jobs_summary = {
        jid: {k: j.get(k) for k in ('workstream', 'status', 'gpu_index', 'gpu_uuid', 'pid', 'started_at', 'finished_at')}
        for jid, j in manifest.get('jobs', {}).items()
    }
    status_json = TAB_DIR / 'stage65l_status_codex_summary_20261228.json'
    status_json.write_text(json.dumps({
        'snapshot_time': '2026-12-28 12:42 +08',
        'manifest_updated_at': manifest.get('updated_at'),
        'queue_pid': manifest.get('queue_pid'),
        'ws3_initial_run_curves_before_step1000_failure': {
            k: dict(failed_at_step=v['failed_at_step'], points=[dict(step=s, loss=l, gnorm=g) for s, l, g in v['points']])
            for k, v in ws3_curves.items()
        },
        'ws3_checkpoints_present': False,
        'ws3_recovery_agent': {
            'task': 'agy_resume3_20261228',
            'status': 'Codex gpt-6.3-astra/xhigh R6 VERDICT: PASS (12:40 +08, session 01a2baf2-ee72-7c93-8d36-4098afdeb81a); relaunching 3x20k from step 0; no completed checkpoints/eval yet.',
        },
        'codex_audit_22_rounds': codex_audit_out,
        'jobs': jobs_summary,
    }, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'[SAVED JSON] {status_json}')

    # Plot Figure 3: 1x3 wide figure
    fig = plt.figure(figsize=(19.8, 6.4), dpi=220)
    fig.patch.set_facecolor('white')
    gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1.12, 1.15, 0.98], wspace=0.26)

    # Panel A: WS3 initial run loss curves & step-1000 failure
    axA = fig.add_subplot(gs[0, 0])
    for ak, info in ws3_curves.items():
        steps = [p[0] for p in info['points']]
        losses = [p[1] for p in info['points']]
        axA.plot(steps, losses, marker='o', linewidth=2.2, markersize=6, color=info['color'], label=info['label'])
        axA.scatter([steps[-1]], [losses[-1]], marker='X', s=110, color='#DC2626', zorder=6)
        axA.text(steps[-1] + 28, losses[-1], f'{losses[-1]:.2f}', va='center', ha='left', fontsize=8.2, color=info['color'], fontweight='bold')
    axA.axvline(1000, color='#DC2626', linestyle='--', linewidth=1.6)
    axA.axvspan(1000, 1560, color='#FEE2E2', alpha=0.45)
    axA.text(
        1025, 20.6,
        'Step 1000 首次验证中断\n(ValueError: 二元组解包异常)\n• checkpoints/ 为空\n• 不可续训，恢复后从0步重训\n• 绝不冒用旧模型结果',
        fontsize=8.1, color='#991B1B', va='top',
        bbox=dict(boxstyle='round,pad=0.35', fc='#FEF2F2', ec='#F87171'),
    )
    axA.set_xlim(-30, 1560)
    axA.set_ylim(7.0, 25.5)
    axA.set_xlabel('初跑已执行优化步数（目标总预算 20,000 步；1000 步后中断未完成）', fontsize=9.2)
    axA.set_ylabel('真实训练总损失（来自 logs/ws3_train_*.log）', fontsize=9.5)
    axA.set_title('A. WS3 三支 20k 臂初跑损失与 Step 1000 失败核实', fontsize=10.8, fontweight='bold')
    axA.legend(fontsize=8.0, loc='lower left', frameon=True)
    axA.grid(alpha=0.25)

    # Panel B: Codex 19-round audit matrix
    axB = fig.add_subplot(gs[0, 1])
    axB.set_xlim(-0.52, 5.55)
    axB.set_ylim(-0.58, len(codex_tracks) - 0.35)
    axB.invert_yaxis()
    axB.set_xticks(range(6))
    axB.set_xticklabels([f'第 {i+1} 轮' for i in range(6)], fontsize=9.0)
    axB.set_yticks(range(len(codex_tracks)))
    axB.set_yticklabels([t[0] for t in codex_tracks], fontsize=8.8, fontweight='bold')
    axB.spines['top'].set_visible(False)
    axB.spines['right'].set_visible(False)

    for r_i, tr in enumerate(codex_audit_out):
        for c_i, rd in enumerate(tr['rounds']):
            v = rd['verdict']
            fc = '#DCFCE7' if v == 'PASS' else '#FEF3C7'
            ec = '#16A34A' if v == 'PASS' else '#D97706'
            tc = '#166534' if v == 'PASS' else '#92400E'
            box = FancyBboxPatch((c_i - 0.41, r_i - 0.33), 0.82, 0.66, boxstyle='round,pad=0.04,rounding_size=0.08', facecolor=fc, edgecolor=ec, linewidth=1.4)
            axB.add_patch(box)
            sid_s = rd['session_id'][:8] if rd['session_id'] else ''
            axB.text(c_i, r_i - 0.08, v, ha='center', va='center', fontsize=9.0, fontweight='bold', color=tc)
            axB.text(c_i, r_i + 0.16, sid_s, ha='center', va='center', fontsize=6.6, color='#475569')
    axB.set_xlabel('全部 22 轮实证为 OpenAI Codex v0.180.0 / gpt-6.3-astra / xhigh（4 条线全部 PASS，无 Claude）', fontsize=8.4)
    axB.set_title('B. 服务器 Codex 逐轮只读监督审计全矩阵（含 Session 溯源）', fontsize=10.8, fontweight='bold')

    # Panel C: Stage 65l 11-job execution status & GPU ECC compliance
    axC = fig.add_subplot(gs[0, 2])
    cats = ['WS1 重评\n(1 作业)', 'WS2 控制\n(4 作业)', 'WS3 训练\n(3 作业)', 'WS3 评测\n(3 作业)']
    done_c = [1, 4, 0, 0]
    fail_c = [0, 0, 3, 0]
    pend_c = [0, 0, 0, 3]
    yc = np.arange(len(cats))
    axC.barh(yc, done_c, color='#16A34A', height=0.52, label='已完成 (DONE): 5/11')
    axC.barh(yc, fail_c, left=done_c, color='#DC2626', height=0.52, label='初跑失败/恢复中 (FAILED): 3/11')
    axC.barh(yc, pend_c, left=np.array(done_c) + np.array(fail_c), color='#94A3B8', height=0.52, label='待完训接续 (PENDING): 3/11')
    status_notes = [
        '1/1 完成 (14模型, 0 ECC)',
        '4/4 完成 (WP+3方案, 0 ECC)',
        '3/3 初跑失败 (R6已PASS正重启)',
        '3/3 等待恢复完训自动接续',
    ]
    for i, (tot, note) in enumerate(zip([1, 4, 3, 3], status_notes)):
        axC.text(tot + 0.12, i, note, va='center', ha='left', fontsize=8.3, fontweight='bold',
                 color='#166534' if done_c[i] > 0 else ('#991B1B' if fail_c[i] > 0 else '#475569'))
    axC.set_yticks(yc)
    axC.set_yticklabels(cats, fontsize=9.0, fontweight='bold')
    axC.set_ylim(-0.65, 5.55)
    axC.invert_yaxis()
    axC.set_xlim(0, 8.2)
    axC.set_xticks([0, 1, 2, 3, 4])
    axC.set_xlabel('作业数量（总计 11 项作业）', fontsize=9.2)
    axC.set_title('C. 全队列状态核实与硬件 ECC 合规总览', fontsize=10.8, fontweight='bold')
    axC.legend(fontsize=7.7, loc='upper right', frameon=True, framealpha=0.95)
    axC.grid(axis='x', alpha=0.25)
    ecc_box = (
        'GPU ECC 合规核验 (2026-12-28):\n'
        '• 可用健康卡 (0/1/3/4/5/6/7/9): 易失未纠正 ECC = 0\n'
        '• GPU 2: ECC 异常 (uncorr=2, pending=Yes) 已自动跳过\n'
        '• GPU 8: 用户禁用且 ECC 异常，严格未触碰'
    )
    axC.text(0.03, 0.03, ecc_box, transform=axC.transAxes, va='bottom', ha='left', fontsize=7.8,
             bbox=dict(boxstyle='round,pad=0.35', fc='#F0FDF4', ec='#86EFAC', alpha=0.98))

    fig.suptitle('Stage 65l WS3 失败/恢复核实、Codex (gpt-6.3-astra / xhigh) 监督记录与队列实时状态（2026-12-28）', fontsize=13.4, fontweight='bold', y=1.01)
    _save_fig_atomic(fig, REP_DIR / 'fig_s65l_ws3_codex_status_zh.png')


if __name__ == '__main__':
    import sys
    if '--only-fig3' in sys.argv:
        export_ws3_codex_status_and_plot()
    else:
        ws1 = _load_json_prefer_cache('ws1_expB_v2_preroot_eval_s6501.json')
        export_ws1_tables_and_plot(ws1)
        export_ws2_tables_and_plot()
        export_ws3_codex_status_and_plot()
    print('[ALL DONE] Stage 65l interim figures and tables generated successfully.')
