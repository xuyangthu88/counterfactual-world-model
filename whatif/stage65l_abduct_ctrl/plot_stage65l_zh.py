"""Generate Chinese publication figures for Stage 65l (WS1 ExpB_v2 Pre-Root Excitation & live summary)."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

_zh_fp = Path('/home/kailais/.local/share/fonts/NotoSansCJKsc-Regular.otf')
if _zh_fp.exists():
    font_manager.fontManager.addfont(str(_zh_fp))
    _zh_name = font_manager.FontProperties(fname=str(_zh_fp)).get_name()
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = [_zh_name, 'DejaVu Sans']
else:
    plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

ROOT = Path('/NFS/T5/kailais/others/WM/whatif-pushing')
RES_S65L = ROOT / 'results' / 'stage65l_abduct_ctrl'
REP_DIR = ROOT / 'reports' / 'stage65l_abduct_ctrl'


def plot_ws1_preroot_zh(json_path: Path, out_png: Path):
    data = json.loads(json_path.read_text(encoding='utf-8'))
    out_png.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(19.5, 6.2), dpi=200)
    fig.patch.set_facecolor('white')

    # --- Panel A: Per-domain pre-root excitation counts (mean across active conditions, N=128) ---
    ax = axes[0]
    doms = ['fetch_push', 'fetch_slide', 'cw_pushing', 'pusht']
    dom_labels = ['FetchPush\n(米)', 'FetchSlide\n(米)', 'CW-Pushing\n(米)', 'PushT\n(像素)']
    stats = data['preroot_sample_stats']
    slide_means, both_means, unexc_means = [], [], []
    slide_mins, slide_maxs = [], []
    for d in doms:
        conds = list(stats[d].keys())
        s_vals = [stats[d][c]['counts']['excited_slide'] for c in conds]
        b_vals = [stats[d][c]['counts']['excited_contact_and_slide'] for c in conds]
        u_vals = [stats[d][c]['counts']['unexcited_no_slide'] for c in conds]
        slide_means.append(np.mean(s_vals))
        both_means.append(np.mean(b_vals))
        unexc_means.append(np.mean(u_vals))
        slide_mins.append(np.min(s_vals))
        slide_maxs.append(np.max(s_vals))

    x = np.arange(len(doms))
    w = 0.26
    b1 = ax.bar(x - w, slide_means, width=w, color='#2563EB', label='滑行激励 (excited_slide)')
    b2 = ax.bar(x, both_means, width=w, color='#059669', label='接触+滑行 (contact_and_slide)')
    b3 = ax.bar(x + w, unexc_means, width=w, color='#9CA3AF', label='低于滑行阈值 (unexcited_no_slide)')
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f'{h:.0f}', ha='center', va='bottom', fontsize=8.5)
    ax.axhline(128, color='#DC2626', linestyle='--', linewidth=1.0, alpha=0.6, label='每条件全量 N=128')
    ax.set_xticks(x)
    ax.set_xticklabels(dom_labels, fontsize=9.5)
    ax.set_ylabel('各条件平均有效根数（总计 128）', fontsize=10)
    ax.set_ylim(0, 146)
    ax.set_title('A. ExpB_v2 预根激励样本分布（零未来泄漏）', fontsize=11, fontweight='bold')
    ax.legend(fontsize=8, loc='lower left', frameon=True)
    ax.grid(axis='y', alpha=0.25)

    # --- Panel B: Common 3-dom H1 OOD Frozen-Physics Obj Eff R2 (full vs excited_slide vs contact+slide) ---
    ax = axes[1]
    models_dict = data['models']
    pref_order = [
        ('b1_nodom_5xphys_20k', 'B1无域5x-20k'),
        ('b1_nodom_5xphys_5k', 'B1无域5x-5k'),
        ('b1_5xphys_5k', 'B1含域5x-5k'),
        ('b1_numerics_min_no_dom_emb_hdrop', 's65h组合-5k'),
        ('b1_no_dom_emb_hdrop', 'B1无域+hdrop-5k'),
        ('b1_no_dom_emb', 'B1无域-5k'),
        ('b1_canon', 'B1基准-5k'),
        ('ab_v92_no_inv', 'v9.2-5k'),
        ('cf_jepa_s65d_5k_prospective', 'CF-JEPA-5k'),
        ('fork_jepa_s65d_5k_matched', 'Fork-JEPA-5k'),
        ('lewm_s65d_5k', 'LeWM-5k'),
    ]
    sel = [(k, lbl) for k, lbl in pref_order if k in models_dict]
    y = np.arange(len(sel))
    r2_full, r2_exc, r2_both = [], [], []
    for k, _ in sel:
        s3 = models_dict[k]['summaries']['common_3dom']
        r2_full.append(s3['full']['interaction_summary'].get('H1', {}).get('frozen_phys_mean_full_obj_eff_r2', np.nan) * 100.0)
        r2_exc.append(s3['excited_slide']['interaction_summary'].get('H1', {}).get('frozen_phys_mean_full_obj_eff_r2', np.nan) * 100.0)
        r2_both.append(s3['excited_contact_and_slide']['interaction_summary'].get('H1', {}).get('frozen_phys_mean_full_obj_eff_r2', np.nan) * 100.0)

    h_bar = 0.26
    ax.barh(y - h_bar, r2_full, height=h_bar, color='#64748B', label='全量 (full)')
    ax.barh(y, r2_exc, height=h_bar, color='#2563EB', label='滑行激励子集 (excited_slide)')
    ax.barh(y + h_bar, r2_both, height=h_bar, color='#059669', label='接触+滑行子集 (contact_and_slide)')
    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in sel], fontsize=9)
    ax.invert_yaxis()
    ax.axvline(0.0, color='black', linewidth=0.8)
    ax.set_xlabel('同三域 H1 OOD 冻结物理反事实效应 $R^2$ (%)', fontsize=10)
    ax.set_title('B. 同三域 OOD 物理反事实预测：全量 vs 预根激励子集', fontsize=11, fontweight='bold')
    ax.legend(fontsize=8, loc='lower right', frameon=True)
    ax.grid(axis='x', alpha=0.25)

    # --- Panel C: Paired I_hist_phys & Consistent reprior zSwap on excited_slide (WhatIf family) ---
    ax = axes[2]
    wi_sel = [(k, lbl) for k, lbl in sel if models_dict[k].get('is_whatif', False)]
    y2 = np.arange(len(wi_sel))
    ih_full, ih_exc, zs_leg, zs_rep = [], [], [], []
    for k, _ in wi_sel:
        s3 = models_dict[k]['summaries']['common_3dom']
        ih_full.append(s3['full']['interaction_summary'].get('H1', {}).get('I_hist_phys_obj_eff', 0.0))
        ih_exc.append(s3['excited_slide']['interaction_summary'].get('H1', {}).get('I_hist_phys_obj_eff', 0.0))
        zs_leg.append(s3['excited_slide']['interaction_summary'].get('H1', {}).get('zswap_phys_legacy_obj_disp', 0.0))
        zs_rep.append(s3['excited_slide']['interaction_summary'].get('H1', {}).get('zswap_phys_reprior_obj_disp', 0.0))

    ax.barh(y2 - 0.25, ih_full, height=0.24, color='#94A3B8', label='配对 $I_{\\mathrm{hist}}^{\\mathrm{phys}}$（全量）')
    ax.barh(y2, ih_exc, height=0.24, color='#D97706', label='配对 $I_{\\mathrm{hist}}^{\\mathrm{phys}}$（滑行激励）')
    ax.barh(y2 + 0.25, zs_rep, height=0.24, color='#7C3AED', label='一致重算 $z\\mathrm{-swap}$ 差值（滑行激励）')
    ax.set_yticks(y2)
    ax.set_yticklabels([lbl for _, lbl in wi_sel], fontsize=9)
    ax.invert_yaxis()
    ax.axvline(0.0, color='black', linewidth=0.9)
    ax.set_xlabel('同三域 H1 配对历史交互与一致潜变量交换差值（缩放位移 RMSE，>0 为正向物理利用）', fontsize=9)
    ax.set_title('C. 预根激励子集历史物理利用与一致 $prior\\_g$ 重算验证', fontsize=11, fontweight='bold')
    ax.legend(fontsize=8, loc='lower right', frameon=True)
    ax.grid(axis='x', alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_png, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'[PLOT-WS1-ZH] Saved {out_png}', flush=True)


if __name__ == '__main__':
    jp = RES_S65L / 'ws1_expB_v2_preroot_eval_s6501.json'
    if jp.exists():
        plot_ws1_preroot_zh(jp, REP_DIR / 'fig_ws1_expB_preroot_zh.png')
    else:
        print(f'[PLOT-WS1-ZH] Waiting for {jp}', flush=True)
