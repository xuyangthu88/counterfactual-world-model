"""Generate Chinese publication figures & complete real-data Stage 65l Chinese report (WS1 + WS2 + WS3)."""
import argparse
import json
import math
import os
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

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

WS3_ARMS_ORDER = (
    ('b1_nodom_hdrop_5xphys_20k_abduct', 'B1无域+hdrop+溯因(20k)'),
    ('b1_nodom_hdrop_5xphys_20k', 'B1无域+hdrop对照(20k)'),
    ('b1_s65h_combo_5xphys_20k', 's65h组合(20k)'),
)

WS2_SCHEMES_ORDER = (
    ('cw_4dof_fixed', '基线: 修复4-DoF'),
    ('cw_9dof_native', '方案1: 官方9-DoF原生'),
    ('cw_4dof_plus_9dof_res', '方案2: 4+9残差'),
)

REQUIRED_EXISTING_WS1_MODELS_S65L = (
    'b1_nodom_5xphys_20k',
    'b1_nodom_5xphys_5k',
    'b1_5xphys_5k',
    'b1_nodom_oldphys_5k',
    'b1_numerics_min_no_dom_emb_hdrop',
    'b1_numerics_min',
    'b1_no_dom_emb_phys_abd',
    'b1_no_dom_emb_hdrop',
    'b1_no_dom_emb',
    'b1_canon',
    'ab_v92_no_inv',
    'cf_jepa_s65d_5k_prospective',
    'fork_jepa_s65d_5k_matched',
    'lewm_s65d_5k',
)

REQUIRED_NEW_WS3_MODELS_S65L = tuple(k for k, _ in WS3_ARMS_ORDER)
REQUIRED_CODEX_REVIEW_KEYS_S65L = ('WS1', 'WS2', 'WS3', 'WS3_resume_fix')


def _verify_required_ws1_models_s65l(models_dict: dict):
    missing_existing = [m for m in REQUIRED_EXISTING_WS1_MODELS_S65L if m not in models_dict]
    missing_new = [m for m in REQUIRED_NEW_WS3_MODELS_S65L if m not in models_dict]
    if missing_existing or missing_new:
        raise RuntimeError(
            f'WS1 ExpB_v2 model coverage incomplete: missing_existing={missing_existing}, missing_new={missing_new}'
        )


def _verify_required_codex_reviews_s65l(manifest: dict) -> list:
    """Verify ALL required Codex review records (WS1, WS2, WS3, WS3_resume_fix) exist in manifest AND pass on disk."""
    codex_revs = manifest.get('codex_reviews', {})
    missing_keys = [k for k in REQUIRED_CODEX_REVIEW_KEYS_S65L if k not in codex_revs]
    if missing_keys:
        raise RuntimeError(f'launch_manifest.json missing required codex_reviews entries: {missing_keys}')
    verified_rows = []
    for rev_k, rev_info in codex_revs.items():
        rpath = Path(rev_info.get('review_path', ''))
        if not rpath.exists():
            raise FileNotFoundError(f'Missing Codex review file referenced in manifest for {rev_k}: {rpath}')
        rtxt = [ln.strip() for ln in rpath.read_text(encoding='utf-8').splitlines() if ln.strip()]
        last_line = rtxt[-1] if rtxt else ''
        file_verdict = 'PASS' if last_line == 'VERDICT: PASS' else ('FAIL' if last_line == 'VERDICT: FAIL' else 'UNKNOWN')
        man_verdict = rev_info.get('verdict')
        if file_verdict != man_verdict:
            raise RuntimeError(f'Manifest vs file Codex verdict mismatch for {rev_k}: {man_verdict} vs {file_verdict}')
        if rev_k in REQUIRED_CODEX_REVIEW_KEYS_S65L and file_verdict != 'PASS':
            raise RuntimeError(f'Required Codex review {rev_k} is not PASS (verdict={file_verdict})')
        verified_rows.append(dict(
            key=rev_k,
            model_verified=rev_info.get('model_verified', ''),
            rounds=rev_info.get('rounds', '-'),
            verdict=file_verdict,
            review_name=rpath.name,
        ))
    return verified_rows


def _save_fig_atomic(fig, out_png: Path):
    out_png.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_png.with_name(f'{out_png.stem}.pid{os.getpid()}.tmp{out_png.suffix}')
    fig.savefig(tmp_p, dpi=200, bbox_inches='tight')
    plt.close(fig)
    os.replace(tmp_p, out_png)


def plot_ws1_preroot_zh(json_path: Path, out_png: Path):
    data = json.loads(json_path.read_text(encoding='utf-8'))
    _verify_required_ws1_models_s65l(data.get('models', {}))
    out_png.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(20.5, 7.2), dpi=200)
    fig.patch.set_facecolor('white')

    # --- Panel A: Per-domain pre-root excitation counts (mean across active conditions, N=128) ---
    ax = axes[0]
    doms = ['fetch_push', 'fetch_slide', 'cw_pushing', 'pusht']
    dom_labels = ['FetchPush\n(米)', 'FetchSlide\n(米)', 'CW-Pushing\n(米)', 'PushT\n(像素)']
    stats = data['preroot_sample_stats']
    slide_means, both_means, unexc_means = [], [], []
    for d in doms:
        conds = list(stats[d].keys())
        slide_means.append(np.mean([stats[d][c]['counts']['excited_slide'] for c in conds]))
        both_means.append(np.mean([stats[d][c]['counts']['excited_contact_and_slide'] for c in conds]))
        unexc_means.append(np.mean([stats[d][c]['counts']['unexcited_no_slide'] for c in conds]))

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
        ('b1_nodom_hdrop_5xphys_20k_abduct', 'WS3: 无域+hdrop+溯因-20k'),
        ('b1_nodom_hdrop_5xphys_20k', 'WS3: 无域+hdrop对照-20k'),
        ('b1_s65h_combo_5xphys_20k', 'WS3: s65h组合-20k'),
        ('b1_nodom_5xphys_20k', 'B1无域5x-20k'),
        ('b1_nodom_5xphys_5k', 'B1无域5x-5k'),
        ('b1_5xphys_5k', 'B1含域5x-5k'),
        ('b1_nodom_oldphys_5k', 'B1无域旧物理-5k'),
        ('b1_numerics_min_no_dom_emb_hdrop', 's65h组合-5k'),
        ('b1_numerics_min', 'B1极简数值-5k'),
        ('b1_no_dom_emb_phys_abd', 'B1无域+物理溯因-5k'),
        ('b1_no_dom_emb_hdrop', 'B1无域+hdrop-5k'),
        ('b1_no_dom_emb', 'B1无域-5k'),
        ('b1_canon', 'B1基准-5k'),
        ('ab_v92_no_inv', 'v9.2-5k'),
        ('cf_jepa_s65d_5k_prospective', 'CF-JEPA-5k'),
        ('fork_jepa_s65d_5k_matched', 'Fork-JEPA-5k'),
        ('lewm_s65d_5k', 'LeWM-5k'),
    ]
    seen_m = {k for k, _ in pref_order}
    sel = [(k, lbl) for k, lbl in pref_order if k in models_dict]
    for extra_k in models_dict.keys():
        if extra_k not in seen_m:
            sel.append((extra_k, extra_k))
    assert len(sel) == len(models_dict), f'WS1 figure model coverage mismatch: {len(sel)} vs {len(models_dict)}'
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
    ax.set_yticklabels([lbl for _, lbl in sel], fontsize=8.8)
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
    ih_full, ih_exc, zs_rep = [], [], []
    for k, _ in wi_sel:
        s3 = models_dict[k]['summaries']['common_3dom']
        ih_full.append(s3['full']['interaction_summary'].get('H1', {}).get('I_hist_phys_obj_eff', 0.0))
        ih_exc.append(s3['excited_slide']['interaction_summary'].get('H1', {}).get('I_hist_phys_obj_eff', 0.0))
        zs_rep.append(s3['excited_slide']['interaction_summary'].get('H1', {}).get('zswap_phys_reprior_obj_disp', 0.0))

    ax.barh(y2 - 0.25, ih_full, height=0.24, color='#94A3B8', label='配对 $I_{\\mathrm{hist}}^{\\mathrm{phys}}$（全量）')
    ax.barh(y2, ih_exc, height=0.24, color='#D97706', label='配对 $I_{\\mathrm{hist}}^{\\mathrm{phys}}$（滑行激励）')
    ax.barh(y2 + 0.25, zs_rep, height=0.24, color='#7C3AED', label='一致重算 $z\\mathrm{-swap}$ 差值（滑行激励）')
    ax.set_yticks(y2)
    ax.set_yticklabels([lbl for _, lbl in wi_sel], fontsize=8.8)
    ax.invert_yaxis()
    ax.axvline(0.0, color='black', linewidth=0.9)
    ax.set_xlabel('同三域 H1 配对历史交互与一致潜变量交换差值（缩放位移 RMSE，>0 为正向物理利用）', fontsize=9)
    ax.set_title('C. 预根激励子集历史物理利用与一致 $prior\\_g$ 重算验证', fontsize=11, fontweight='bold')
    ax.legend(fontsize=8, loc='lower right', frameon=True)
    ax.grid(axis='x', alpha=0.25)

    plt.tight_layout()
    _save_fig_atomic(fig, out_png)
    print(f'[PLOT-WS1-ZH] Saved {out_png}', flush=True)


def plot_ws2_cw_p3_zh(res_dir: Path, out_png: Path, seed: int = 6501):
    schemes = {}
    for sk, _ in WS2_SCHEMES_ORDER:
        jp = res_dir / f'ws2_p3_{sk}_b1_nodom_5xphys_20k_full_n32_s{int(seed)}.json'
        if not jp.exists():
            raise FileNotFoundError(f'Missing WS2 P3 result JSON: {jp}')
        schemes[sk] = json.loads(jp.read_text(encoding='utf-8'))

    doms = ['cw_pushing', 'cw_picking', 'cw_stacking2']
    dom_lbls = ['CW-Pushing', 'CW-Picking', 'CW-Stacking2', 'CW3 均值']
    colors = ['#64748B', '#2563EB', '#059669']

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.6), dpi=200)
    fig.patch.set_facecolor('white')
    x = np.arange(len(dom_lbls))
    w = 0.26

    def _vals(sk, metric_k, mul=1.0):
        d = schemes[sk]
        arr = [float(d['per_domain'][dom][metric_k]) * mul for dom in doms]
        arr.append(float(d['summary'][metric_k]) * mul)
        return arr

    # Panel A: Official Final Success & Substep Any Success
    ax = axes[0]
    for i, (sk, lbl) in enumerate(WS2_SCHEMES_ORDER):
        any_v = _vals(sk, 'official_substep_any_success_rate', 100.0)
        fin_v = _vals(sk, 'official_final_success_rate', 100.0)
        bars = ax.bar(x + (i - 1) * w, any_v, width=w, color=colors[i], alpha=0.85, label=f'{lbl} (Any)')
        ax.bar(x + (i - 1) * w, fin_v, width=w, color=colors[i], edgecolor='black', hatch='///', alpha=0.95)
        for bar, fv in zip(bars, fin_v):
            h = bar.get_height()
            if h > 0.05 or fv > 0.05:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f'{h:.1f}%\n(终{fv:.1f}%)', ha='center', va='bottom', fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(dom_lbls, fontsize=9.5)
    ax.set_ylabel('官方成功率 (%)（斜线叠加为 Final Success）', fontsize=9.5)
    ax.set_ylim(0, 62)
    ax.set_title('A. CW3 P3 官方子步任意成功与终态成功率 (n=32/域)', fontsize=10.8, fontweight='bold')
    ax.legend(fontsize=8, loc='upper right', frameon=True)
    ax.grid(axis='y', alpha=0.25)

    # Panel B: Official Native Primary Score
    ax = axes[1]
    for i, (sk, lbl) in enumerate(WS2_SCHEMES_ORDER):
        nv = _vals(sk, 'official_native_primary_score', 100.0)
        bars = ax.bar(x + (i - 1) * w, nv, width=w, color=colors[i], label=lbl)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f'{h:.1f}%', ha='center', va='bottom', fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(dom_lbls, fontsize=9.5)
    ax.set_ylabel('官方原生主指标 (Native Frac, %)', fontsize=9.5)
    ax.set_ylim(0, 48)
    ax.set_title('B. CW3 P3 官方原生任务完成度（20k 世界模型）', fontsize=10.8, fontweight='bold')
    ax.legend(fontsize=8, loc='upper right', frameon=True)
    ax.grid(axis='y', alpha=0.25)

    # Panel C: Official Return Mean
    ax = axes[2]
    for i, (sk, lbl) in enumerate(WS2_SCHEMES_ORDER):
        rv = _vals(sk, 'official_return_mean', 1.0)
        bars = ax.bar(x + (i - 1) * w, rv, width=w, color=colors[i], label=lbl)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.25, f'{h:.2f}', ha='center', va='bottom', fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(dom_lbls, fontsize=9.5)
    ax.set_ylabel('官方回合累计奖励均值 (Return)', fontsize=9.5)
    ax.set_ylim(0, 17.5)
    ax.set_title('C. CW3 P3 官方奖励回报均值（同清单同预算）', fontsize=10.8, fontweight='bold')
    ax.legend(fontsize=8, loc='upper left', frameon=True)
    ax.grid(axis='y', alpha=0.25)

    plt.tight_layout()
    _save_fig_atomic(fig, out_png)
    print(f'[PLOT-WS2-ZH] Saved {out_png}', flush=True)


def plot_ws3_5x_20k_zh(ws3_agg_json: Path, out_png: Path):
    data = json.loads(ws3_agg_json.read_text(encoding='utf-8'))
    models = data['models']
    arms = [(k, lbl) for k, lbl in WS3_ARMS_ORDER if k in models]
    if len(arms) != 3:
        raise RuntimeError(f'Expected all 3 WS3 arms in {ws3_agg_json}, got {list(models.keys())}')

    colors = ['#2563EB', '#059669', '#D97706']
    fig, axes = plt.subplots(1, 3, figsize=(19.5, 5.8), dpi=200)
    fig.patch.set_facecolor('white')

    # Panel A: Online Prospective Nominal / Phys-ID / Phys-OOD H1 & H5 Passive PosEff R2
    ax = axes[0]
    cats = ['Nominal\nH1', 'Nominal\nH5', 'Phys-ID\nH1', 'Phys-ID\nH5', 'Phys-OOD\nH1', 'Phys-OOD\nH5']
    x = np.arange(len(cats))
    w = 0.25
    for i, (ak, lbl) in enumerate(arms):
        rec = models[ak]
        vals = [
            float(rec['nominal_test']['summary']['H1']['Passive_PosEff_R2']) * 100.0,
            float(rec['nominal_test']['summary']['H5']['Passive_PosEff_R2']) * 100.0,
            float(rec['phys_id_test']['summary']['H1']['Passive_PosEff_R2']) * 100.0,
            float(rec['phys_id_test']['summary']['H5']['Passive_PosEff_R2']) * 100.0,
            float(rec['phys_ood_test']['summary']['H1']['Passive_PosEff_R2']) * 100.0,
            float(rec['phys_ood_test']['summary']['H5']['Passive_PosEff_R2']) * 100.0,
        ]
        bars = ax.bar(x + (i - 1) * w, vals, width=w, color=colors[i], label=lbl)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f'{h:.1f}', ha='center', va='bottom', fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=9)
    ax.margins(y=0.15)
    ax.set_ylabel('在线前瞻被动对象反事实效应 $R^2$ (%)', fontsize=9.5)
    ax.set_title('A. WS3 三臂在线反事实预测（Nominal / Phys-ID / Phys-OOD）', fontsize=10.5, fontweight='bold')
    ax.legend(fontsize=8, loc='upper right', frameon=True)
    ax.grid(axis='y', alpha=0.25)

    # Panel B: Unified Contact Discovery (H1 AP & AUROC)
    ax = axes[1]
    c_metrics = [
        ('H1_max_ee_to_obj_ap', 'Max EE→OBJ\nAP'),
        ('H1_mean_ee_to_obj_ap', 'Mean EE→OBJ\nAP'),
        ('H1_max_obj_obj_ap', 'Max OBJ-OBJ\nAP'),
        ('H1_max_all_legal_ap', 'All-Legal\nAP'),
        ('H1_max_ee_to_obj_auroc', 'Max EE→OBJ\nAUROC'),
    ]
    x2 = np.arange(len(c_metrics))
    for i, (ak, lbl) in enumerate(arms):
        uc = models[ak]['nominal_unified_contact']['summary']
        vals = [float(uc[mk]) for mk, _ in c_metrics]
        bars = ax.bar(x2 + (i - 1) * w, vals, width=w, color=colors[i], label=lbl)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f'{h:.3f}', ha='center', va='bottom', fontsize=7.5)
    ax.set_xticks(x2)
    ax.set_xticklabels([m[1] for m in c_metrics], fontsize=8.8)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel('统一接触发现指标 (AP / AUROC)', fontsize=9.5)
    ax.set_title('B. WS3 三臂统一因果接触图发现（Nominal Test H1）', fontsize=10.5, fontweight='bold')
    ax.legend(fontsize=8, loc='lower right', frameon=True)
    ax.grid(axis='y', alpha=0.25)

    # Panel C: Post-Hoc Cross-Branch (f=0 -> eval b in {1,2}) on Phys-ID & Phys-OOD (H1 Obj Eff R2)
    ax = axes[2]
    p_cats = ['Phys-ID\n在线前瞻', 'Phys-ID\n事后(f=0)', 'Phys-ID\n错物理负对照', 'Phys-OOD\n在线前瞻', 'Phys-OOD\n事后(f=0)', 'Phys-OOD\n错物理负对照']
    x3 = np.arange(len(p_cats))
    for i, (ak, lbl) in enumerate(arms):
        rec = models[ak]
        pid_s = rec['posthoc_cross_branch_phys_id']['summary']['H1']
        ood_s = rec['posthoc_cross_branch_phys_ood']['summary']['H1']
        vals = [
            float(pid_s['prospective_b12']['obj_eff_r2']) * 100.0,
            float(pid_s['posthoc_given_f0_b12']['obj_eff_r2']) * 100.0,
            float(pid_s['posthoc_wrong_physics_donor_b12']['obj_eff_r2']) * 100.0,
            float(ood_s['prospective_b12']['obj_eff_r2']) * 100.0,
            float(ood_s['posthoc_given_f0_b12']['obj_eff_r2']) * 100.0,
            float(ood_s['posthoc_wrong_physics_donor_b12']['obj_eff_r2']) * 100.0,
        ]
        bars = ax.bar(x3 + (i - 1) * w, vals, width=w, color=colors[i], label=lbl)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f'{h:.1f}', ha='center', va='bottom', fontsize=7.2)
    ax.set_xticks(x3)
    ax.set_xticklabels(p_cats, fontsize=8.3)
    ax.margins(y=0.15)
    ax.set_ylabel('未观察分支 b∈{1,2} H1 效应 $R^2$ (%)', fontsize=9.5)
    ax.set_title('C. 严格分离事后跨分支溯因（给定 f=0 测 b∈{1,2} vs 错物理）', fontsize=10.3, fontweight='bold')
    ax.legend(fontsize=8, loc='lower right', frameon=True)
    ax.grid(axis='y', alpha=0.25)

    plt.tight_layout()
    _save_fig_atomic(fig, out_png)
    print(f'[PLOT-WS3-ZH] Saved {out_png}', flush=True)


def build_final_report_s65l_zh(seed: int = 6501) -> Path:
    """Build all 3 Chinese publication figures & the complete real-data Stage 65l Chinese report."""
    from whatif.stage65l_abduct_ctrl.train_abduct_5x_s65l import ARMS_S65L, ckpt_path_s65l

    seed = int(seed)
    ws1_json = RES_S65L / f'ws1_expB_v2_preroot_eval_s{seed}.json'
    ws3_agg_json = RES_S65L / f'ws3_5x_20k_eval_s{seed}.json'
    manifest_json = RES_S65L / 'launch_manifest.json'

    required_files = [ws1_json, ws3_agg_json, manifest_json]
    for ak in ARMS_S65L.keys():
        required_files.append(ckpt_path_s65l(ak, seed=seed))
        required_files.append(RES_S65L / f'ws3_eval_{ak}_s{seed}.json')
        required_files.append(RES_S65L / f'ecc_trace_{ak}_s{seed}.json')
    for sk, _ in WS2_SCHEMES_ORDER:
        required_files.append(RES_S65L / f'ws2_p3_{sk}_b1_nodom_5xphys_20k_full_n32_s{seed}.json')

    missing = [str(p) for p in required_files if not p.exists()]
    if missing:
        raise FileNotFoundError(f'Cannot build final Stage 65l report; missing required artifacts: {missing}')

    import torch

    ws1 = json.loads(ws1_json.read_text(encoding='utf-8'))
    ws3 = json.loads(ws3_agg_json.read_text(encoding='utf-8'))
    manifest = json.loads(manifest_json.read_text(encoding='utf-8'))
    ws2 = {
        sk: json.loads((RES_S65L / f'ws2_p3_{sk}_b1_nodom_5xphys_20k_full_n32_s{seed}.json').read_text(encoding='utf-8'))
        for sk, _ in WS2_SCHEMES_ORDER
    }

    # Strictly verify ALL 14 existing models + ALL 3 new WS3 models exist in WS1, and ALL required Codex reviews (incl. WS3_resume_fix) are PASS!
    _verify_required_ws1_models_s65l(ws1.get('models', {}))
    verified_codex_rows = _verify_required_codex_reviews_s65l(manifest)
    resume_codex_row = next(r for r in verified_codex_rows if r['key'] == 'WS3_resume_fix')

    ecc_records_by_arm = {}
    for ak in ARMS_S65L.keys():
        if ak not in ws3.get('models', {}):
            raise RuntimeError(f'WS3 aggregate JSON missing arm {ak}')
        if ak not in ws1.get('models', {}):
            raise RuntimeError(f'WS1 ExpB_v2 pre-root JSON missing newly trained arm {ak}')
        # Verify checkpoint reached full 20,000 updates on exact 5x = 327,680 roots
        ck = torch.load(ckpt_path_s65l(ak, seed=seed), map_location='cpu', weights_only=False)
        exp_steps = int(ARMS_S65L[ak]['steps'])
        if int(ck.get('actual_optimizer_updates', -1)) != exp_steps:
            raise RuntimeError(f'Checkpoint {ak} incomplete: updates={ck.get("actual_optimizer_updates")} != {exp_steps}')
        if int(ck.get('n_train_roots', -1)) != 327680:
            raise RuntimeError(f'Checkpoint {ak} root count mismatch: {ck.get("n_train_roots")} != 327680')
        # Verify per-arm eval JSON matches aggregate JSON strictly
        per_arm = json.loads((RES_S65L / f'ws3_eval_{ak}_s{seed}.json').read_text(encoding='utf-8'))
        agg_arm = ws3['models'][ak]
        for sec_k in ('meta', 'nominal_test', 'nominal_unified_contact', 'phys_id_test', 'phys_ood_test',
                      'posthoc_cross_branch_phys_id', 'posthoc_cross_branch_phys_ood'):
            if per_arm.get(sec_k) != agg_arm.get(sec_k):
                raise RuntimeError(f'Per-arm vs aggregate WS3 JSON mismatch on {ak}.{sec_k}!')
        # Verify ECC trace is non-empty, contains start & end events, and has zero active ECC faults
        ep = RES_S65L / f'ecc_trace_{ak}_s{seed}.json'
        ed = json.loads(ep.read_text(encoding='utf-8'))
        tr = ed.get('ecc_trace')
        if not isinstance(tr, list) or len(tr) < 2:
            raise RuntimeError(f'Incomplete/empty ECC trace for {ak}: {ep}')
        events = {x.get('event') for x in tr if isinstance(x, dict)}
        if 'start' not in events or 'end' not in events:
            raise RuntimeError(f'ECC trace for {ak} missing start/end events: {events}')
        for rec in tr:
            if (
                rec.get('usable') is not True
                or int(rec.get('ecc_uncorr_volatile', 1)) != 0
                or str(rec.get('remapped_rows_pending', 'Yes')) != 'No'
                or str(rec.get('remapped_rows_failure', 'Yes')) != 'No'
            ):
                raise RuntimeError(f'Unhealthy ECC record detected in {ep}: {rec}')
        ecc_records_by_arm[ak] = ed

    n_ws1_models = len(ws1.get('models', {}))

    # 1. Generate all 3 Chinese figures
    fig_ws1 = REP_DIR / 'fig_ws1_expB_preroot_zh.png'
    fig_ws2 = REP_DIR / 'fig_ws2_cw_p3_schemes_zh.png'
    fig_ws3 = REP_DIR / 'fig_ws3_5x_20k_abduct_zh.png'
    plot_ws1_preroot_zh(ws1_json, fig_ws1)
    plot_ws2_cw_p3_zh(RES_S65L, fig_ws2, seed=seed)
    plot_ws3_5x_20k_zh(ws3_agg_json, fig_ws3)

    for fp in (fig_ws1, fig_ws2, fig_ws3):
        if (not fp.exists()) or fp.stat().st_size < 20000:
            raise RuntimeError(f'Generated figure invalid or too small: {fp}')

    # 2. Assemble full real-data Chinese Markdown report
    now_s = time.strftime('%Y-%m-%d %H:%M:%S +08')
    lines = [
        '# Stage 65l 完整最终中文报告：跨分支溯因 5×20k 三臂完训评测、ExpB_v2 预根激励重评与 CausalWorld P3 官方对齐控制',
        '',
        f'> **生成时间**：`{now_s}`  ',
        f'> **随机种子**：`{seed}`（单种子全流程实测；零防御性实验；无 Claude 调用；5× 物理随机化数据严格为既有 `327,680` 根 = `40,960`/域 × 8 域）  ',
        f'> **状态口径**：WS1（{n_ws1_models} 模型完整 `ExpB_v2` 预根重评，含 14 既有模型 + 3 新完训 WS3 20k 模型）、WS2（已完成 20k 模型 `b1_nodom_5xphys_20k` `best@18000` 上 CW3 P3 三方案 `n=32`/域完整评测）、WS3（三支 5×20k 臂从 0 步重新训练至 20,000 步及完整接触/反事实/物理 ID/OOD/事后跨分支评测）均已 **【100% 实测完成】**。',
        '',
        '---',
        '',
        '## 一、论文核心主线与恢复训练溯源',
        '',
        '本阶段全部实验严格围绕唯一论文核心叙事主线展开：',
        '',
        '$$\\text{因果图建立} \\longrightarrow \\text{事实轨迹溯因} \\longrightarrow \\text{依据因果图进行反事实预测} \\longrightarrow \\text{提升非平滑接触物理过程的反事实预测精度与决策质量}$$',
        '',
        '### 1.1 历史失败根因与诚实重训声明',
        '',
        '- **历史失败事实（`2026-12-26 23:49–2026-12-27 00:03 +08`）**：三项 WS3 20k 训练臂均在训练前 1,000 步顺利步进，于 `step=1000` 首次验证时在同一调用链 `train_abduct_5x_s65l.py:647` → `compute_decomposed_metrics_s63` 抛出 `ValueError: too many values to unpack (expected 3)`。根因为 `abduct_loss_s65l.py` 中严格白名单前瞻推理函数 `predict_whatif_prospective_strict_s65l` 仅返回了 `pose` 单张量，未按 `compute_decomposed_metrics_s63` 约定返回 `(pose, proprio, e_prob)` 三元组。',
        f'- **检查点与重训口径**：由于首次检查点保存步为 `step=2000`，旧失败运行未生成任何 `.resume.pt` 优化器/EMA/RNG 状态文件，亦无最终模型检查点；本次恢复在完成最小源码修复、全 8 域端到端验证及服务器 Codex（`{resume_codex_row["model_verified"]}`，第 {resume_codex_row["rounds"]} 轮 `{resume_codex_row["review_name"]}`，动态核验结论 **`{resume_codex_row["verdict"]}`**）后，**三臂均从 `step=0` 完整重新训练至 `20,000` 步**，绝不冒用任何旧 `best` 模型替代续训。',
        '',
        '---',
        '',
        '## 二、WS3：跨分支溯因训练（$\\mathcal{L}_{\\mathrm{abduct}}$）与三支 5×20k 臂全套评测结果',
        '',
        '跨分支预测溯因损失严格排除事实分支本身（$b \\neq f$），保持根时刻运动学缓存不变并一致重算图先验 $\\mathbf{g}_{\\mathrm{prior}}^{(f)}$：',
        '',
        '$$\\mathcal{L}_{\\mathrm{abduct}} = \\mathbb{E}_{b \\neq f}\\!\\left[\\ell\\!\\left(\\widehat{\\mathbf{s}}_{t+1}^{\\,b}, \\mathbf{s}_{t+1}^{\\,b}\\right)\\right]$$',
        '',
        '### 2.1 在线前瞻反事实预测（Nominal / Phys-ID / Phys-OOD）与统一因果接触图发现',
        '',
        '| 训练臂 | 起点变体 | `hdrop` | $\\mathcal{L}_{\\mathrm{abduct}}$ 权重 | `best_step` | Nominal H1 / H5 PosEff $R^2$ | Phys-ID H1 / H5 PosEff $R^2$ | Phys-OOD H1 / H5 PosEff $R^2$ | H1 Max EE→OBJ AP / AUROC | H1 Mean EE→OBJ AP | H1 All-Legal AP |',
        '| :--- | :--- | :---: | :---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |',
    ]

    for ak, _ in WS3_ARMS_ORDER:
        rec = ws3['models'][ak]
        meta = rec['meta']
        n1 = float(rec['nominal_test']['summary']['H1']['Passive_PosEff_R2']) * 100.0
        n5 = float(rec['nominal_test']['summary']['H5']['Passive_PosEff_R2']) * 100.0
        i1 = float(rec['phys_id_test']['summary']['H1']['Passive_PosEff_R2']) * 100.0
        i5 = float(rec['phys_id_test']['summary']['H5']['Passive_PosEff_R2']) * 100.0
        o1 = float(rec['phys_ood_test']['summary']['H1']['Passive_PosEff_R2']) * 100.0
        o5 = float(rec['phys_ood_test']['summary']['H5']['Passive_PosEff_R2']) * 100.0
        uc = rec['nominal_unified_contact']['summary']
        lines.append(
            f'| `{ak}` | `{meta["base_variant"]}` | `{meta["train_hist_drop_prob"]:.2f}` | `{meta["abduct_loss_weight"]:.1f}` | '
            f'`{meta["best_step"]}` | {n1:+.2f}% / {n5:+.2f}% | {i1:+.2f}% / {i5:+.2f}% | {o1:+.2f}% / {o5:+.2f}% | '
            f'{uc["H1_max_ee_to_obj_ap"]:.4f} / {uc["H1_max_ee_to_obj_auroc"]:.4f} | '
            f'{uc["H1_mean_ee_to_obj_ap"]:.4f} | {uc["H1_max_all_legal_ap"]:.4f} |'
        )

    lines.extend([
        '',
        '### 2.2 严格分离的事后跨分支溯因评测（给定 $f=0$，仅评未观察分支 $b \\in \\{1, 2\\}$ + 错物理负对照）',
        '',
        '| 训练臂 | 分割 | 在线前瞻 $b\\in\\{1,2\\}$ H1 效应 $R^2$ | 事后给定 $f=0$ H1 效应 $R^2$ | 错物理负对照 H1 效应 $R^2$ | $\\Delta R^2$（事后 vs 前瞻） | $\\Delta R^2$（事后 vs 错物理） | H1 位移 RMSE 改善（事后 vs 前瞻 / vs 错物理） |',
        '| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |',
    ])

    for ak, _ in WS3_ARMS_ORDER:
        rec = ws3['models'][ak]
        for sp_lbl, sp_k in (('Phys-ID', 'posthoc_cross_branch_phys_id'), ('Phys-OOD', 'posthoc_cross_branch_phys_ood')):
            s1 = rec[sp_k]['summary']['H1']
            pr = float(s1['prospective_b12']['obj_eff_r2']) * 100.0
            po = float(s1['posthoc_given_f0_b12']['obj_eff_r2']) * 100.0
            wr = float(s1['posthoc_wrong_physics_donor_b12']['obj_eff_r2']) * 100.0
            dp = float(s1['delta_posthoc_vs_prosp_obj_eff_r2']) * 100.0
            dw = float(s1['delta_posthoc_vs_wrong_phys_obj_eff_r2']) * 100.0
            rp = float(s1['delta_posthoc_vs_prosp_obj_disp_rmse'])
            rw = float(s1['delta_posthoc_vs_wrong_phys_obj_disp_rmse'])
            lines.append(
                f'| `{ak}` | {sp_lbl} | {pr:+.2f}% | {po:+.2f}% | {wr:+.2f}% | {dp:+.2f} pp | {dw:+.2f} pp | {rp:+.5f} / {rw:+.5f} |'
            )

    lines.extend([
        '',
        '![WS3 三支 5x20k 臂完整评测结果总览](fig_ws3_5x_20k_abduct_zh.png)',
        '',
        f'> **图 1（中文图注）**：Stage 65l WS3 三支 5× 物理随机化 20k 步新训臂（`b1_nodom_hdrop_5xphys_20k_abduct`、`b1_nodom_hdrop_5xphys_20k`、`b1_s65h_combo_5xphys_20k`，单种子 `{seed}`，源 JSON：`results/stage65l_abduct_ctrl/ws3_5x_20k_eval_s{seed}.json`）全套实测对比。  ',
        '> - **子图 A**：在线前瞻（仅用根前历史 $\\mathcal{H}_t$，零未来/零物理真值泄漏）在 Nominal、Phys-ID 与 Phys-OOD 测试集上 H1/H5 被动对象反事实效应 $R^2$（%）。  ',
        '> - **子图 B**：Nominal 测试集 H1 统一因果接触图发现指标（Max/Mean `EE→OBJ AP`、Max `OBJ-OBJ AP`、`All-Legal AP` 与 Max `EE→OBJ AUROC`）。  ',
        '> - **子图 C**：严格分离的事后跨分支评测（给定事实分支 $f=0$ 并一致重算 `prior_g`，仅评分未观察分支 $b \\in \\{1,2\\}$）在 Phys-ID 与 Phys-OOD 上的 H1 效应 $R^2$，并与同分支在线前瞻及 100% 不同回合不同物理参数的错物理负对照同图对比。',
        '',
        '---',
        '',
        f'## 三、WS1：`ExpB_v2` 预根接触/滑行激励子集重评（全部 {n_ws1_models} 个模型）',
        '',
        '| 模型 | 同三域 H1 OOD 冻结物理效应 $R^2$（全量 / 滑行激励 / 接触+滑行） | 配对 $I_{\\mathrm{hist}}^{\\mathrm{phys}}$（全量 / 滑行激励） | 一致重算 `zSwap_reprior`（滑行激励） | `prior_g` 最大变化 |',
        '| :--- | :---: | :---: | :---: | ---: |',
    ])

    ws1_order = [
        'b1_nodom_hdrop_5xphys_20k_abduct',
        'b1_nodom_hdrop_5xphys_20k',
        'b1_s65h_combo_5xphys_20k',
        'b1_nodom_5xphys_20k',
        'b1_nodom_5xphys_5k',
        'b1_5xphys_5k',
        'b1_nodom_oldphys_5k',
        'b1_numerics_min_no_dom_emb_hdrop',
        'b1_numerics_min',
        'b1_no_dom_emb_phys_abd',
        'b1_no_dom_emb_hdrop',
        'b1_no_dom_emb',
        'b1_canon',
        'ab_v92_no_inv',
        'cf_jepa_s65d_5k_prospective',
        'fork_jepa_s65d_5k_matched',
        'lewm_s65d_5k',
    ]
    ws1_seen = set(ws1_order)
    ws1_full_order = [m for m in ws1_order if m in ws1['models']] + [m for m in ws1['models'].keys() if m not in ws1_seen]
    assert len(ws1_full_order) == n_ws1_models
    for mk in ws1_full_order:
        me = ws1['models'][mk]
        s3 = me['summaries']['common_3dom']
        f_r2 = float(s3['full']['interaction_summary']['H1']['frozen_phys_mean_full_obj_eff_r2']) * 100.0
        e_r2 = float(s3['excited_slide']['interaction_summary']['H1']['frozen_phys_mean_full_obj_eff_r2']) * 100.0
        b_r2 = float(s3['excited_contact_and_slide']['interaction_summary']['H1']['frozen_phys_mean_full_obj_eff_r2']) * 100.0
        ih_f_v = s3['full']['interaction_summary']['H1'].get('I_hist_phys_obj_eff')
        ih_e_v = s3['excited_slide']['interaction_summary']['H1'].get('I_hist_phys_obj_eff')
        zs_e_v = s3['excited_slide']['interaction_summary']['H1'].get('zswap_phys_reprior_obj_disp')
        pg_d = float(me.get('max_prior_g_delta_on_swap') or 0.0)
        ih_s = (
            f'{float(ih_f_v):+.4f} / {float(ih_e_v):+.4f}'
            if (ih_f_v is not None and ih_e_v is not None) else '—'
        )
        zs_s = f'{float(zs_e_v):+.4f}' if (me.get('is_whatif', False) and zs_e_v is not None) else '—'
        pg_s = f'{pg_d:.4f}' if me.get('is_whatif', False) else '—'
        lines.append(
            f'| `{mk}` | {f_r2:+.2f}% / {e_r2:+.2f}% / {b_r2:+.2f}% | {ih_s} | {zs_s} | {pg_s} |'
        )

    lines.extend([
        '',
        '![WS1 ExpB_v2 预根接触与滑行激励子集全模型对比](fig_ws1_expB_preroot_zh.png)',
        '',
        f'> **图 2（中文图注）**：`ExpB_v2` 预根接触/滑行激励切片统计与全部 {n_ws1_models} 模型实测对比（源 JSON：`results/stage65l_abduct_ctrl/ws1_expB_v2_preroot_eval_s{seed}.json`）。子图 A 为各域预根滑行与双精度精确几何接触样本分布（总计 128 根/条件，零未来泄漏）；子图 B 为同三域 H1 OOD 冻结物理反事实效应 $R^2$ 在全量、滑行激励与接触+滑行切片上的对比；子图 C 为 WhatIf 家族配对历史交互 $I_{{\\mathrm{{hist}}}}^{{\\mathrm{{phys}}}}$ 与一致重算 `prior_g` 后的受控潜变量交换差值。',
        '',
        '---',
        '',
        '## 四、WS2：CausalWorld P3 官方对齐 GMM-CEM 控制三方案对比（20k 模型 `b1_nodom_5xphys_20k`）',
        '',
        '| 方案 | CW-Pushing (Fin / Any / NatFrac / Ret) | CW-Picking (Fin / Any / NatFrac / Ret) | CW-Stacking2 (Fin / Any / NatFrac / Ret) | CW3 均值 (Fin / Any / NatFrac / Ret) |',
        '| :--- | :---: | :---: | :---: | :---: |',
    ])

    for sk, slbl in WS2_SCHEMES_ORDER:
        d = ws2[sk]
        def _fmt_dom(rec):
            return (
                f'{rec["official_final_success_rate"]*100:.1f}% / '
                f'{rec["official_substep_any_success_rate"]*100:.1f}% / '
                f'{rec["official_native_primary_score"]*100:.1f}% / '
                f'{rec["official_return_mean"]:+.2f}'
            )
        lines.append(
            f'| `{sk}`（{slbl}） | {_fmt_dom(d["per_domain"]["cw_pushing"])} | '
            f'{_fmt_dom(d["per_domain"]["cw_picking"])} | {_fmt_dom(d["per_domain"]["cw_stacking2"])} | '
            f'{_fmt_dom(d["summary"])} |'
        )

    lines.extend([
        '',
        '![WS2 CausalWorld P3 官方对齐 GMM-CEM 控制三方案对比](fig_ws2_cw_p3_schemes_zh.png)',
        '',
        f'> **图 3（中文图注）**：基于已完成 20k 世界模型 `b1_nodom_5xphys_20k`（`best@18000` EMA）的 CausalWorld P3 官方对齐 GMM-CEM（$K=3$，统一候选/锚点目标、硬锁视界 $H+L \\le 5$、热启动保主分量、采样/正则中心分离）三方案同清单（`n=32`/域）同预算对比（源 JSON：`ws2_p3_{{cw_4dof_fixed,cw_9dof_native,cw_4dof_plus_9dof_res}}_b1_nodom_5xphys_20k_full_n32_s{seed}.json`）。',
        '',
        '---',
        '',
        '## 五、Codex（`gpt-6.3-astra / xhigh`）监督通过记录与全卡 GPU ECC 溯源',
        '',
        '以下监督结论均由 `launch_manifest.json` 与对应只读审查原文动态核验生成（无 Claude 调用）：',
        '',
        '| 审查项 | 精确模型与档位 | 轮次 | 终审结论 | 审查原文文件 |',
        '| :--- | :--- | :---: | :---: | :--- |',
    ])

    for row in verified_codex_rows:
        lines.append(
            f'| `{row["key"]}` | `{row["model_verified"]}` | {row["rounds"]} | '
            f'**{row["verdict"]}** | `results/stage65l_abduct_ctrl/{row["review_name"]}` |'
        )

    lines.extend([
        '',
        '- **硬件与 ECC 溯源**：严格禁用 GPU 8（用户禁令且 ECC 异常），自动跳过 GPU 2（`GPU-05d41226-e888-3593-3ffb-26be0ea49d95`，活动未纠正 ECC 错误与待重映射行）；以下为三支 WS3 20k 训练臂全生命周期 ECC 核验摘要（均已校验包含 `start` 与 `end` 且全程零活动未纠正 ECC 错误）：',
        '',
        '| 训练臂 | 绑定物理 GPU UUID | 起点/检查点/终点核验次数 | 易失未纠正 ECC 最大值 | 待重映射行 | 源 ECC 轨迹文件 |',
        '| :--- | :--- | :---: | :---: | :---: | :--- |',
    ])

    for ak, _ in WS3_ARMS_ORDER:
        ep = RES_S65L / f'ecc_trace_{ak}_s{seed}.json'
        ed = ecc_records_by_arm[ak]
        tr = ed['ecc_trace']
        max_uv = max(int(x['ecc_uncorr_volatile']) for x in tr)
        any_pend = any(str(x['remapped_rows_pending']) != 'No' for x in tr)
        lines.append(
            f'| `{ak}` | `{ed.get("gpu_ref")}` | {len(tr)} | {max_uv} | {"Yes" if any_pend else "No"} | `results/stage65l_abduct_ctrl/{ep.name}` |'
        )

    lines.extend([
        '',
        '---',
        '',
        '## 六、可追溯源文件索引',
        '',
        f'- 启动与执行清单：`results/stage65l_abduct_ctrl/launch_manifest.json`',
        f'- WS3 聚合与单臂评测：`results/stage65l_abduct_ctrl/ws3_5x_20k_eval_s{seed}.json`、`ws3_eval_*_s{seed}.json`',
        f'- WS1 预根激励全模型重评：`results/stage65l_abduct_ctrl/ws1_expB_v2_preroot_eval_s{seed}.json`',
        f'- WS2 CW3 P3 三方案评测：`results/stage65l_abduct_ctrl/ws2_p3_*_b1_nodom_5xphys_20k_full_n32_s{seed}.json`',
        '',
    ])

    report_md = '\n'.join(lines)
    import re
    if re.search(r'\b(nan|todo)\b', report_md, flags=re.IGNORECASE) or re.search(r'\bPENDING\b', report_md):
        raise RuntimeError('Generated final report contains NaN/TODO/PENDING placeholder tokens!')

    rep_path = REP_DIR / 'stage65l_final_full_report_zh.md'
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_rep = rep_path.with_name(f'{rep_path.name}.pid{os.getpid()}.tmp')
    tmp_rep.write_text(report_md, encoding='utf-8')
    os.replace(tmp_rep, rep_path)
    if rep_path.stat().st_size < 4000:
        raise RuntimeError(f'Generated final report unexpectedly short: {rep_path}')
    for ak, _ in WS3_ARMS_ORDER:
        if ak not in report_md:
            raise RuntimeError(f'Generated final report missing arm {ak}')
    print(f'[REPORT-S65L-FINAL] Built 3 Chinese figures & final report -> {rep_path}', flush=True)
    return rep_path


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--final-report', action='store_true')
    ap.add_argument('--seed', type=int, default=6501)
    args = ap.parse_args()
    if args.final_report:
        build_final_report_s65l_zh(seed=args.seed)
    else:
        jp = RES_S65L / f'ws1_expB_v2_preroot_eval_s{int(args.seed)}.json'
        if jp.exists():
            plot_ws1_preroot_zh(jp, REP_DIR / 'fig_ws1_expB_preroot_zh.png')
        else:
            print(f'[PLOT-WS1-ZH] Waiting for {jp}', flush=True)
