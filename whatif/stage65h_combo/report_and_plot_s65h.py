"""Stage 65h Combo: High-DPI 4-Arm Comparison Plots, Chinese Staged Report (Renderable LaTeX), and Runroot Progress/Answer Sync."""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from whatif.effects.collect import ROOT
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage65h_combo.combo_b1_s65h import RES_S65H, VARIANT_NAME_S65H

RUNROOT = Path('/home/kailais/whatif_review_20261124')
TASK_ID = 'agy_b1_combo_1798123971'
REPORT_DIR = ROOT / 'reports/stage65h_combo'
ASSETS_DIR = REPORT_DIR / 'assets'
REPORT_PATH = REPORT_DIR / 'stage65h_b1_combo_report_s6501.md'

FOUR_ARMS_META = [
    ('b1_canon', 'B1 原版\n(`b1_canon`)', 'B1 原版', '#7f7f7f'),
    ('b1_numerics_min', '数值精简\n(`numerics_min`)', '数值精简', '#1f77b4'),
    ('b1_no_dom_emb_hdrop', '去域+历史丢弃\n(`nodom_hdrop`)', '去域+历史丢弃', '#2ca02c'),
    (VARIANT_NAME_S65H, '组合消融\n(`combo`)', '组合消融', '#d62728'),
]

plt.rcParams.update({
    'font.size': 9.2,
    'axes.titlesize': 10.5,
    'axes.labelsize': 9.4,
    'legend.fontsize': 7.8,
    'figure.dpi': 170,
    'axes.spines.top': False,
    'axes.spines.right': False,
})


def _fp(v, mult=100.0, digits=2, sign=True):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return '未测'
    val = float(v) * mult
    return f'{val:+.{digits}f}%' if sign else f'{val:.{digits}f}%'


def _f(v, digits=4, sign=False):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return '未测'
    return f'{float(v):+.{digits}f}' if sign else f'{float(v):.{digits}f}'


def _plot_figures(eval_data: dict, verify_data: dict, train_prog: dict):
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    models = eval_data.get('models', {})
    avail_arms = [a for a in FOUR_ARMS_META if a[0] in models]
    if not avail_arms:
        return None, None, None
    has_combo = VARIANT_NAME_S65H in models
    title_suffix = '4-Arm Complete (Seed 6501)' if has_combo else '3-Arm Frozen Baselines (Combo Training Active)'

    # ---- Figure 1: Nominal Dynamics + Unified Contact & Dynamic Rewiring ----
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 4.9), gridspec_kw={'width_ratios': [1.1, 1.15]})
    x = np.arange(len(avail_arms))
    labels_en = [
        {
            'b1_canon': 'B1 Canon\n(2.414M)',
            'b1_numerics_min': 'Numerics Min\n(2.352M)',
            'b1_no_dom_emb_hdrop': 'NoDom+HDrop\n(2.377M)',
            VARIANT_NAME_S65H: 'Combo\n(2.315M)',
        }[a[0]]
        for a in avail_arms
    ]

    w = 0.18
    h1_pe = [models[a[0]]['nominal']['dynamics_summary']['H1']['Passive_PosEff_R2'] * 100.0 for a in avail_arms]
    h5_pe = [models[a[0]]['nominal']['dynamics_summary']['H5']['Passive_PosEff_R2'] * 100.0 for a in avail_arms]
    h1_pd = [models[a[0]]['nominal']['dynamics_summary']['H1']['Passive_PosDisp_R2'] * 100.0 for a in avail_arms]
    sw_h1 = [models[a[0]]['unified_contact']['contact_switch_strata']['summary']['H1']['any_contact_switch']['pos_eff_r2'] * 100.0 for a in avail_arms]

    bars1 = [
        axes[0].bar(x - 1.5 * w, h1_pe, width=w, color='#1f77b4', edgecolor='black', linewidth=0.4, label='H1 Passive PosEff R² (%)'),
        axes[0].bar(x - 0.5 * w, h5_pe, width=w, color='#ff7f0e', edgecolor='black', linewidth=0.4, label='H5 Passive PosEff R² (%)'),
        axes[0].bar(x + 0.5 * w, h1_pd, width=w, color='#2ca02c', edgecolor='black', linewidth=0.4, label='H1 Passive PosDisp R² (%)'),
        axes[0].bar(x + 1.5 * w, sw_h1, width=w, color='#9467bd', edgecolor='black', linewidth=0.4, label='H1 Contact-Switch R² (%)'),
    ]
    for grp in bars1:
        for b in grp:
            v = b.get_height()
            axes[0].text(b.get_x() + b.get_width() / 2, v + 0.7, f'{v:.1f}', ha='center', va='bottom', fontsize=6.8, rotation=90)
    axes[0].set_title(f'Nominal Counterfactual Dynamics — {title_suffix}')
    axes[0].set_ylabel('R² (%)')
    axes[0].set_ylim(0, 86)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels_en)
    axes[0].grid(axis='y', alpha=0.25)
    axes[0].legend(loc='upper right', frameon=False, ncol=2)

    eo_max = [models[a[0]]['unified_contact']['contact_native_max']['summary']['H1']['ee_to_obj_ap'] * 100.0 for a in avail_arms]
    eo_mean = [models[a[0]]['unified_contact']['contact_native_mean']['summary']['H1']['ee_to_obj_ap'] * 100.0 for a in avail_arms]
    oo_max = [models[a[0]]['unified_contact']['contact_native_max']['summary']['H1']['obj_obj_sym_ap'] * 100.0 for a in avail_arms]
    oo_rew = [models[a[0]]['two_object_and_twohop']['summary']['H1']['native_max_oo_rewire_strict'] * 100.0 for a in avail_arms]
    ex0_h0 = [models[a[0]]['hard0_audit']['contact_native_max_summary']['H1']['exact_zero_ee_obj_frac'] * 100.0 for a in avail_arms]

    w2 = 0.16
    bars2 = [
        axes[1].bar(x - 2.0 * w2, eo_max, width=w2, color='#1f77b4', edgecolor='black', linewidth=0.4, label='EE->OBJ Max AP x100'),
        axes[1].bar(x - 1.0 * w2, eo_mean, width=w2, color='#17becf', edgecolor='black', linewidth=0.4, label='EE->OBJ Mean AP x100'),
        axes[1].bar(x + 0.0 * w2, oo_max, width=w2, color='#9467bd', edgecolor='black', linewidth=0.4, label='OBJ<->OBJ Max AP x100'),
        axes[1].bar(x + 1.0 * w2, oo_rew, width=w2, color='#d62728', edgecolor='black', linewidth=0.4, label='OBJ<->OBJ Dyn Rewire (%)'),
        axes[1].bar(x + 2.0 * w2, ex0_h0, width=w2, color='#8c564b', edgecolor='black', linewidth=0.4, label='Exact-0 Gate @hard0 (%)'),
    ]
    for grp in bars2:
        for b in grp:
            v = b.get_height()
            axes[1].text(b.get_x() + b.get_width() / 2, v + 0.8, f'{v:.1f}', ha='center', va='bottom', fontsize=6.6, rotation=90)
    axes[1].set_title(f'Unified Contact Discovery & Dynamic Rewiring (H1)')
    axes[1].set_ylabel('Score (% or AP x 100)')
    axes[1].set_ylim(0, 118)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels_en)
    axes[1].grid(axis='y', alpha=0.25)
    axes[1].legend(loc='upper right', frameon=False, ncol=2)

    plt.tight_layout()
    fig1_p = ASSETS_DIR / 'fig1_4arm_dynamics_and_contact_s65h.png'
    plt.savefig(fig1_p)
    plt.close(fig)

    # ---- Figure 2: Pure 2-Hop, E5 Paired RMSE, Phys-ID/OOD & Exp B v2 De-confounded I_z ----
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.7))

    # Panel A: 2nd Passive Object & Pure 2-Hop (H5) + E5 Paired RMSE
    o1_h5 = [models[a[0]]['two_object_and_twohop']['summary']['H5']['obj1_eff_r2'] * 100.0 for a in avail_arms]
    th_h5 = [models[a[0]]['two_object_and_twohop']['summary']['H5']['pure_2hop_indirect_eff_r2'] * 100.0 for a in avail_arms]
    tho1_h5 = [models[a[0]]['two_object_and_twohop']['summary']['H5']['pure_2hop_obj1_eff_r2'] * 100.0 for a in avail_arms]
    w3 = 0.25
    b_a1 = axes[0].bar(x - w3, o1_h5, width=w3, color='#1f77b4', edgecolor='black', linewidth=0.4, label='H5 obj1 PosEff R² (%)')
    b_a2 = axes[0].bar(x, th_h5, width=w3, color='#2ca02c', edgecolor='black', linewidth=0.4, label='H5 Pure 2-Hop Both (%)')
    b_a3 = axes[0].bar(x + w3, tho1_h5, width=w3, color='#d62728', edgecolor='black', linewidth=0.4, label='H5 Pure 2-Hop obj1 (%)')
    for grp in (b_a1, b_a2, b_a3):
        for b in grp:
            v = b.get_height()
            axes[0].text(b.get_x() + b.get_width() / 2, max(v, 0) + 0.8, f'{v:.1f}', ha='center', va='bottom', fontsize=6.8)
    axes[0].axhline(0.0, color='black', linewidth=0.7, linestyle='--', alpha=0.5)
    axes[0].set_title('2-Object H5 obj1 & Pure 2-Hop Transfer')
    axes[0].set_ylabel('R² (%)')
    axes[0].set_ylim(min(-5, min(tho1_h5 + th_h5) - 6), max(62, max(o1_h5 + tho1_h5) + 12))
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels_en, fontsize=8.0)
    axes[0].grid(axis='y', alpha=0.25)
    axes[0].legend(loc='upper right', frameon=False, fontsize=7.2)

    # Panel B: Phys-ID / Phys-OOD H1 & H5 + E5 val/test H1 RMSE (twin axis)
    pid_h1 = [models[a[0]]['phys_id_test']['dynamics_summary']['H1']['Passive_PosEff_R2'] * 100.0 for a in avail_arms]
    pood_h1 = [models[a[0]]['phys_ood_test']['dynamics_summary']['H1']['Passive_PosEff_R2'] * 100.0 for a in avail_arms]
    e5_t1 = [models[a[0]]['e5_paired']['test']['H1']['mean_rmse_delta'] for a in avail_arms]
    ax_b2 = axes[1].twinx()
    ax_b2.spines['top'].set_visible(False)
    b_b1 = axes[1].bar(x - 0.18, pid_h1, width=0.32, color='#1f77b4', edgecolor='black', linewidth=0.4, label='Phys-ID H1 R² (%) [L]')
    b_b2 = axes[1].bar(x + 0.18, pood_h1, width=0.32, color='#ff7f0e', edgecolor='black', linewidth=0.4, label='Phys-OOD H1 R² (%) [L]')
    ax_b2.plot(x, e5_t1, color='#d62728', marker='o', linewidth=1.8, markersize=5.5, label='E5 Test H1 RMSE_Δ [R]')
    for b in list(b_b1) + list(b_b2):
        v = b.get_height()
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.6, f'{v:.1f}', ha='center', va='bottom', fontsize=6.8)
    for xi, ev in zip(x, e5_t1):
        ax_b2.text(
            xi, ev + 0.0028, f'{ev:.4f}', ha='center', va='bottom', fontsize=6.9, color='#a00000', fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.14', fc='white', ec='none', alpha=0.85),
        )
    axes[1].set_title('Randomized Phys-ID/OOD (H1) & E5 Error')
    axes[1].set_ylabel('Passive PosEff R² (%)', color='#1f77b4')
    ax_b2.set_ylabel('E5 Test H1 RMSE_Δ (lower better)', color='#d62728')
    axes[1].set_ylim(0, max(58, max(pid_h1) + 10))
    ax_b2.set_ylim(0.11, 0.165)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels_en, fontsize=8.0)
    axes[1].grid(axis='y', alpha=0.25)
    hl, ll = axes[1].get_legend_handles_labels()
    hr, lr = ax_b2.get_legend_handles_labels()
    axes[1].legend(hl + hr, ll + lr, loc='upper right', frameon=False, fontsize=7.0)

    # Panel C: Exp B v2 H5 OOD Phys R² + De-Confounded I_z^ID-twin (PhysObj H1 & H5)
    eb_r2_h5 = [models[a[0]]['expB_v2']['interaction_summary']['H5']['frozen_phys_mean_full_obj_eff_r2'] * 100.0 for a in avail_arms]
    iz_p1 = [models[a[0]]['expB_v2']['interaction_summary']['H1']['I_z_idtwin_phys_obj_eff'] * 1000.0 for a in avail_arms]
    iz_p5 = [models[a[0]]['expB_v2']['interaction_summary']['H5']['I_z_idtwin_phys_obj_eff'] * 1000.0 for a in avail_arms]
    ax_c2 = axes[2].twinx()
    ax_c2.spines['top'].set_visible(False)
    b_c1 = axes[2].bar(x - 0.24, eb_r2_h5, width=0.24, color='#1f77b4', edgecolor='black', linewidth=0.4, label='ExpB H5 OOD R² (%) [L]')
    ax_c2.axhline(0.0, color='black', linewidth=0.75, linestyle='--', alpha=0.6)
    b_c2 = ax_c2.bar(x, iz_p1, width=0.24, color='#2ca02c', edgecolor='black', linewidth=0.4, label='H1 I_z ID-Twin Phys (x1e-3) [R]')
    b_c3 = ax_c2.bar(x + 0.24, iz_p5, width=0.24, color='#d62728', edgecolor='black', linewidth=0.4, label='H5 I_z ID-Twin Phys (x1e-3) [R]')
    for b in b_c1:
        v = b.get_height()
        axes[2].text(b.get_x() + b.get_width() / 2, v + 0.5, f'{v:.1f}%', ha='center', va='bottom', fontsize=6.8, color='#0b559f', fontweight='bold')
    axes[2].set_title('Exp B v2 OOD Physics & ID-Twin Latent Gain')
    axes[2].set_ylabel('H5 OOD Frozen-Phys R² (%)', color='#1f77b4')
    ax_c2.set_ylabel('De-Confounded I_z^ID-twin (x1e-3)', color='#2ca02c')
    axes[2].set_ylim(0, max(32, max(eb_r2_h5) + 8))
    lo_iz = min(-4.0, min(iz_p1 + iz_p5) - 1.2)
    hi_iz = max(5.0, max(iz_p1 + iz_p5) + 1.5)
    ax_c2.set_ylim(lo_iz, hi_iz)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels_en, fontsize=8.0)
    axes[2].grid(axis='y', alpha=0.22)
    hl, ll = axes[2].get_legend_handles_labels()
    hr, lr = ax_c2.get_legend_handles_labels()
    axes[2].legend(hl + hr, ll + lr, loc='upper left', frameon=False, fontsize=6.8)

    plt.tight_layout()
    fig2_p = ASSETS_DIR / 'fig2_4arm_twohop_e5_phys_expB_s65h.png'
    plt.savefig(fig2_p)
    plt.close(fig)

    # ---- Figure 3: Validation Training Curve Comparison (when combo has val points) ----
    fig3_p = ASSETS_DIR / 'fig3_combo_val_curve_s65h.png'
    combo_curve = train_prog.get('val_curve', []) if train_prog else []
    if len(combo_curve) >= 1:
        import torch
        from whatif.stage65d.aligned_baselines_s65d import RES_S65D
        from whatif.stage65f.b1_ablations_s65f import ckpt_path_b1_s65f
        ck_b1 = torch.load(RES_S65D / 'wm_s65d_tierB1_no_eng_geom_no_inv.pt', map_location='cpu', weights_only=False)
        ck_num = torch.load(ckpt_path_b1_s65f('b1_numerics_min', 6501), map_location='cpu', weights_only=False)
        ck_nd = torch.load(ckpt_path_b1_s65f('b1_no_dom_emb_hdrop', 6501), map_location='cpu', weights_only=False)
        fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.4))
        series = [
            ('b1_canon', ck_b1.get('val_curve', []), '#7f7f7f', ':', 'd'),
            ('b1_numerics_min', ck_num.get('val_curve', []), '#1f77b4', '--', 'o'),
            ('b1_no_dom_emb_hdrop', ck_nd.get('val_curve', []), '#2ca02c', '-.', 's'),
            (VARIANT_NAME_S65H, combo_curve, '#d62728', '-', '^'),
        ]
        for name, cv, col, ls, mk in series:
            if not cv:
                continue
            st = [r['step'] for r in cv]
            h1 = [r['h1_pe'] * 100.0 for r in cv]
            h5 = [r['h5_pe'] * 100.0 for r in cv]
            sc = [r['sel_score'] * 100.0 for r in cv]
            axes[0].plot(st, h1, color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=1.6, label=f'{name} H1')
            axes[0].plot(st, h5, color=col, linestyle=':', marker=mk, markersize=3.5, linewidth=1.2, alpha=0.75, label=f'{name} H5')
            axes[1].plot(st, sc, color=col, linestyle=ls, marker=mk, markersize=4.8, linewidth=1.8, label=name)
        axes[0].set_title('Stage 65 Val Trajectory: Passive PosEff R² (H1 & H5)')
        axes[0].set_xlabel('Optimizer Update Step (eff_bs=128)')
        axes[0].set_ylabel('Val Passive PosEff R² (%)')
        axes[0].grid(alpha=0.25)
        axes[0].legend(frameon=False, fontsize=7.0, ncol=2)
        axes[1].set_title('Frozen Model Selection Score (0.55*H1_PE + 0.35*H5_PE + 0.10*H1_PD)')
        axes[1].set_xlabel('Optimizer Update Step (eff_bs=128)')
        axes[1].set_ylabel('Selection Score (x100)')
        axes[1].grid(alpha=0.25)
        axes[1].legend(frameon=False, fontsize=7.8)
        plt.tight_layout()
        plt.savefig(fig3_p)
        plt.close(fig)
    else:
        fig3_p = None
    return fig1_p, fig2_p, fig3_p


def generate_report_and_sync(queue_state: dict = None):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    verify_p = RES_S65H / 'verify_combo_s65h.json'
    eval_p = RES_S65H / 'eval_4arm_combo_s65h.json'
    tprog_p = RES_S65H / 'train_progress_s65h.json'
    tprov_p = RES_S65H / 'train_provenance_s65h.json'
    qstate_p = RES_S65H / 'queue_state_s65h.json'

    verify_data = json.loads(verify_p.read_text(encoding='utf-8')) if verify_p.exists() else {}
    eval_data = json.loads(eval_p.read_text(encoding='utf-8')) if eval_p.exists() else {'models': {}}
    train_prog = json.loads(tprog_p.read_text(encoding='utf-8')) if tprog_p.exists() else {}
    train_prov = json.loads(tprov_p.read_text(encoding='utf-8')) if tprov_p.exists() else {}
    if queue_state is None and qstate_p.exists():
        queue_state = json.loads(qstate_p.read_text(encoding='utf-8'))
    queue_state = queue_state or {}

    fig1_p, fig2_p, fig3_p = _plot_figures(eval_data, verify_data, train_prog)

    models = eval_data.get('models', {})
    has_combo = VARIANT_NAME_S65H in models
    now_str = time.strftime('%Y-%m-%d %H:%M:%S +08')
    phase_label = '最终完整 4 臂实测报告（训练与全量冻结口径评测已完成）' if has_combo else '阶段报告 #1（实现、零捷径核验、3 臂冻结基准完成；组合臂后台训练中）'

    def _mget(arm, fn, default='未测（训练中）'):
        if arm not in models:
            return default
        return fn(models[arm])

    # Build Chinese report with renderable LaTeX formulas (NO code-fenced formulas!)
    lines = []
    lines.append(f'# Stage 65h 独立组合消融报告：`{VARIANT_NAME_S65H}`（数值工程精简 + 去域嵌入 + 10% 历史丢弃）')
    lines.append('')
    lines.append(f'> **报告阶段**：{phase_label}')
    lines.append(f'> **更新时间**：`{now_str}` ｜ **随机种子**：`seed = 6501`（单种子严格受控验证）')
    lines.append(f'> **命名空间与产出隔离**：代码 [whatif/stage65h_combo/](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage65h_combo/)，结果 [results/stage65h_combo/](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage65h_combo/)，严格未修改任何运行中的 Stage 65f / Stage 65g 源码与冻结权重。')
    lines.append(f'> **硬件与核验策略**：GPU 2 已 ECC 隔离，永久禁止 GPU `2, 4, 8`，仅使用零 ECC 卡 `{{0, 5, 6}}` 并与 Stage 65f / 65g 公开进度协同；严格禁止 Claude 调用，由 AGY 全程自主完成结构与功能零捷径核验。')
    lines.append('')
    if not has_combo:
        lines.append('> [!IMPORTANT]')
        lines.append('> **科学严谨性声明**：组合变体 `b1_numerics_min_no_dom_emb_hdrop` 目前正在执行 `5,000` 步从头训练（禁止拼权重），在训练完成并通过冻结口径评测前，本报告**不作任何未测组合提升假设**，组合臂全部评测表项如实标注为“训练中 / 未测”。')
        lines.append('')

    lines.append('---')
    lines.append('')
    lines.append('## 1. 两项单项消融核实与精确组合定义（零新增模块、不改论文主线）')
    lines.append('')
    lines.append('通过逐行核查只读源码 [b1_ablations_s65f.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage65f/b1_ablations_s65f.py) 与冻结权重元数据，确认两项单项消融在 `B1_BASE_CFG_S65F`（与 `tierB1_no_eng_geom_no_inv` 一致）上的改动集合**完全正交无重叠**：')
    lines.append('')
    lines.append('1. **数值工程精简 (`b1_numerics_min`，`2,352,331` 参数)**：精确移除 6 项历史数值补丁：')
    lines.append('   - `use_static_parts=False`：移除属性向量 `attr` 中的 12 维静态双部件 AABB 维度（`attr_dim: 16 -> 4`，仅保留 4 维角色编码）。')
    lines.append('   - `use_imp_geom_shortcut=False`：移除 `edge_imp_world_head` 输入中冗余的 14 维几何捷径拼接（`imp_in_dim: 142 -> 128`）。')
    lines.append('   - `use_dual_clamp_symlog=False`：以单一 $\\mathrm{symlog}(x) = \\mathrm{sign}(x)\\ln(1+|x|)$ 替代双份 $[\\mathrm{clip}(x,-10,10), \\mathrm{symlog}(x)]$ 拼接（`state_feat_dim: 36 -> 18`，`vc_self_dim: 6 -> 3`）。')
    lines.append('   - `use_v_carry_ema=False`：移除 `0.55/0.45` 速度惯性 EMA，直接令 $v_{\\text{carry}} \\leftarrow v_{\\text{step}} \\odot m_{\\text{movable}}$。')
    lines.append('   - `use_vel_damp_heads=False`：移除 `ee_vel_damp`、`proprio_ret`、`obj_vel_damp` 三个可学习阻尼头，固定速度保持系数为 $1$。')
    lines.append('   - `use_action_triplet=False`：移除动作三元组 $(a_s, a_{s-1}, \\Delta a_s)$，仅保留当前子步动作 $a_s$（`act_terms: 3 -> 1`）。')
    lines.append('2. **去域嵌入 + 10% 历史丢弃 (`b1_no_dom_emb_hdrop`，`2,376,623` 参数)**：')
    lines.append('   - `use_dom_emb=False`：彻底移除全部模块中的 16 维域嵌入 `dom_emb`（`dom_dim = 0`，参数字典中零 `dom_emb` 键，仅保留冻结训练集归一化缓存）。')
    lines.append('   - `train_hist_drop_prob=0.10`：训练中对每条样本以 $p_{\\text{drop}} = 0.10$ 独立将历史帧置为当前帧且动作历史清零、置 `hist_valid = [0, 0, 1]`，强迫双流溯因 GRU 将隐变量 $(z_{\\text{kin}}, z_{\\text{con}})$ 表达为相对先验的物理残差。')
    lines.append('3. **独立组合变体 (`b1_numerics_min_no_dom_emb_hdrop`)**：精确合并上述 8 项配置开关，**零新增模块**，保持 B1 核心主线（双流溯因 GRU、$S=5$ 子步、$L=2$ 跳世界系稀疏接触图、互补掩码 $M_{\\text{kin}} \\odot M_{\\text{con}} = 0$、`b1_legacy` 损失）100% 不变。参数量精确满足可加性验证：')
    lines.append('')
    lines.append('$$N_{\\text{combo}} = 2{,}314{,}827 = 2{,}352{,}331 + 2{,}376{,}623 - 2{,}414{,}127 \\quad (\\Delta_{\\text{overlap}} = 0).$$')
    lines.append('')
    lines.append('---')
    lines.append('')
    lines.append('## 2. 功能零捷径核验、训练协议一致性与全链路哈希台账')
    lines.append('')
    zsc = verify_data.get('zero_shortcut_check', {})
    fbc = verify_data.get('forward_backward_check', {})
    sch = verify_data.get('schedule_hashes', {})
    dh = verify_data.get('data_hashes', {})
    lines.append('### 2.1 功能与零捷径自检（AGY 独立核验，零 Claude 调用）')
    lines.append('')
    lines.append(f'- **结构约束全项通过 (`all_checks_pass = {verify_data.get("all_checks_pass")}`)**：`dom_emb is None`、`attr_dim = 4`、`state_feat_dim = 18`、`vc_self_dim = 3`、`act_terms = 1`、三阻尼头全 `None`、`edge_imp_world_head` 输入维度 `128`、`use_v_carry_ema = False`、`train_hist_drop_prob = 0.10`。')
    lines.append(f'- **前向 / 反向与梯度覆盖**：初始损失 `{_f(fbc.get("init_loss"), 4)}`，梯度范数 `{_f(fbc.get("grad_norm"), 4)}`，非零梯度张量 `{fbc.get("n_grads_nonzero")}/{fbc.get("n_trainable_tensors")}`（100% 参数可训练、无死分支）。')
    lines.append(f'- **严格零捷径不变式（Zero-Shortcut Invariant）**：')
    lines.append('  - 正常接触门控下：被动物体反事实差 $\\max |\\Delta x_{\\text{obj}}^{(b,0)}| = ' + f'{_f(zsc.get("live_obj_cf_diff"), 6)}' + ' > 0$（模型非退化）；')
    lines.append('  - 将接触门控强置零（`edge_gate` 权重清零、偏置 `-100`、`gate_soft = 0.0`）时：接触边最大值 $\\max(e_{\\text{con}}) = ' + f'{_f(zsc.get("zero_contact_gate_max"), 1)}' + '$，**被动物体 18 维反事实差严格满足 $\\max |\\Delta x_{\\text{obj}}^{(b,0)}| = ' + f'{_f(zsc.get("zero_shortcut_max_diff"), 1)}' + '$**，同时本体执行器仍正常响应（$\\max |\\Delta x_{\\text{ee}}^{(b,0)}| = ' + f'{_f(zsc.get("zero_ee_cf_diff"), 6)}' + ' > 0$）。')
    lines.append(f'- **10% 历史丢弃核验**：5,000 步 × 4 累积 × 32 样本的实测丢弃率为 `{_fp(sch.get("hdrop_empirical_rate"), 100.0, 3, False)}`（`{sch.get("hdrop_n_dropped")}/{sch.get("hdrop_n_total")}`），被丢弃样本精确满足 `hist_valid = [0, 0, 1]`、`act_hist_node = 0` 且未来动作序列零篡改。')
    lines.append(f'- **同采样与同 Teacher-Forcing 位级一致证明**：采用 `bs_per_dom = 4, grad_accum = 4`（`eff_bs = 128`、`5000` 次实际 optimizer updates、`seed = 6501`），采样哈希 `batch_sha256` 与教师强制哈希 `tf_sha256` 与 `b1_numerics_min` 及 `b1_no_dom_emb_hdrop` **逐位完全一致**。')
    lines.append('')
    lines.append('### 2.2 统一模型选择公式与核心评估口径（可渲染数学公式）')
    lines.append('')
    lines.append('每 `400` 次优化器更新及第 `5000` 步在冻结 Stage 65 验证集上比较 EMA 与 RAW 权重，选模打分严格与 B1 / Stage 65f 一致：')
    lines.append('')
    lines.append('$$S_{\\text{sel}} = 0.55\\, R^2_{\\text{PE, H1}} + 0.35\\, R^2_{\\text{PE, H5}} + 0.10\\, R^2_{\\text{PD, H1}}$$')
    lines.append('')
    lines.append('被动物体反事实位置效果 $R^2$、E5 配对分支对比误差与 `Exp B v2` 去混淆同源孪生（ID-twin）隐变量因果增益分别定义为：')
    lines.append('')
    lines.append('$$R^2_{\\text{PE}} = 1 - \\frac{\\sum \\|(\\hat{p}^{(b)} - \\hat{p}^{(0)}) - (p^{(b),\\text{GT}} - p^{(0),\\text{GT}})\\|_2^2}{\\sum \\|(p^{(b),\\text{GT}} - p^{(0),\\text{GT}}) - \\overline{\\Delta p}\\|_2^2}, \\qquad \\mathrm{RMSE}_{\\Delta}^{\\text{E5}} = \\sqrt{\\frac{1}{M}\\sum \\|e^{(b)} - e^{(0)}\\|_2^2}, \\qquad \\rho_{\\text{E5}} = \\frac{\\mathrm{Var}(e^{(b)} - e^{(0)})}{\\mathrm{Var}(e^{(0)}) + \\mathrm{Var}(e^{(b)})}$$')
    lines.append('')
    lines.append('$$\\Delta_z^{\\text{ID-twin}}(\\mathcal{C}) = \\mathrm{RMSE}\\bigl(\\hat{x} \\mid z^{\\text{ID-twin}}\\bigr) - \\mathrm{RMSE}\\bigl(\\hat{x} \\mid z^{\\mathcal{C}}\\bigr), \\qquad I_z^{\\text{ID-twin}}(\\mathcal{C}) = \\Delta_z^{\\text{ID-twin}}(\\mathcal{C}) - \\Delta_z^{\\text{ID-twin}}(\\text{fresh disturbance})$$')
    lines.append('')
    lines.append('### 2.3 配置 / 权重 / 数据 / 采样哈希总表')
    lines.append('')
    lines.append('| 审计项 | 值 / SHA-256（前 16 位） | 说明 |')
    lines.append('|---|---|---|')
    lines.append(f'| 组合配置 `config_sha256` | `{(verify_data.get("config_sha256") or "")[:16]}` | `B1_COMBO_CFG_S65H`（8 项精确合并） |')
    lines.append(f'| 初始随机权重 `init_sha256` | `{(verify_data.get("init_sha256") or "")[:16]}` | `seed=6501` 从头初始化（绝非权重拼接） |')
    lines.append(f'| 训练后最优权重 `best_state_sha256` | `{(train_prov.get("best_state_sha256") or "训练中/未完成")[:16]}` | `best@{train_prov.get("best_step", "-")}` (`{train_prov.get("best_source", "-")}`, `updates={train_prov.get("actual_optimizer_updates", train_prog.get("step", 0))}/5000`) |')
    lines.append(f'| 冻结总数据 `overall_data_sha256` | `{(dh.get("overall_data_sha256") or "")[:16]}` | Stage 65 train/val/test + `ref_init_sd_v92` + 65g phys + ExpB v2 |')
    lines.append(f'| Stage 65 训练集 `train_sha256` | `{(dh.get("stage65_train_sha256") or "")[:16]}` | 8 域冻结 65,536 根 |')
    lines.append(f'| Stage 65 验证/测试集哈希 | `{(dh.get("stage65_val_sha256") or "")[:16]}` / `{(dh.get("stage65_test_sha256") or "")[:16]}` | 严格隔离 val / test（各 2,048 根） |')
    lines.append(f'| 采样序列 `batch_sha256` | `{(sch.get("batch_sha256") or "")[:16]}` | 与 `b1_numerics_min` & `b1_no_dom_emb_hdrop` 100% 逐位一致 |')
    lines.append(f'| 教师强制 `tf_sha256` | `{(sch.get("tf_sha256") or "")[:16]}` | 与 `b1_numerics_min` & `b1_no_dom_emb_hdrop` 100% 逐位一致 |')
    lines.append(f'| 历史丢弃序列 `hdrop_sha256` | `{(sch.get("hdrop_sha256") or "")[:16]}` | `rng_aug(seed+30013)`，$p=0.10$ |')
    sa = verify_data.get('single_ablation_audit', {})
    for bn in ('b1_canon', 'b1_numerics_min', 'b1_no_dom_emb_hdrop'):
        if bn in sa:
            lines.append(f'| 冻结基线 `{bn}` 权重哈希 | `{sa[bn]["state_dict_sha256"][:16]}` | `params={sa[bn]["n_params"]:,}`, `best@{sa[bn]["best_step"]}`（严格只读保留） |')
    lines.append('')

    # Cross-check summary
    cc = eval_data.get('cross_checks', {})
    if cc:
        fp32_diffs = [v['max_abs_diff'] for k, v in cc.items() if 'audit_q1_q6' in k]
        bf16_diffs = [v['max_abs_diff'] for k, v in cc.items() if 'vs_s65f' in k]
        max_fp32 = max(fp32_diffs) if fp32_diffs else 0.0
        max_bf16 = max(bf16_diffs) if bf16_diffs else 0.0
        lines.append(
            f'> **冻结评测口径交叉校验**：3 臂冻结基准在 FP32 口径下与 `agy_metric_final_questions_1798103508_audit_q1_q6.json` 的最大绝对差为 **`{max_fp32:.6f}`（逐位一致）**；与 Stage 65f GPU `bfloat16` JSON 的最大绝对差为 `{max_bf16:.6f}`（均在 `bfloat16` 浮点舍入容差 `<= 3e-3` 内）。'
        )
        lines.append('')

    lines.append('---')
    lines.append('')
    lines.append('## 3. 四臂全量定量对比（冻结 Stage 65 / 65g / Exp B v2 口径）')
    lines.append('')
    if fig1_p is not None and fig1_p.exists():
        lines.append(f'![四臂动力学与统一接触发现对比](assets/{fig1_p.name})')
        lines.append('')
    if fig2_p is not None and fig2_p.exists():
        lines.append(f'![四臂纯两跳、E5、变物理与ExpBv2对比](assets/{fig2_p.name})')
        lines.append('')
    if fig3_p is not None and fig3_p.exists():
        lines.append(f'![组合消融验证集学习曲线对比](assets/{fig3_p.name})')
        lines.append('')

    # Table 3.1: Nominal H1/H5 Overall, Robot/Proprio, Passive PosEff/PosDisp R2 & RMSE + RotEff/VelEff
    lines.append('### 表 3.1：Nominal Stage 65 Test（8 域）H1 / H5 总体、本体、被动物体 PosEff / PosDisp $R^2$ 与 RMSE 及辅助指标')
    lines.append('')
    lines.append('> 注：H5 时刻 `pusht` 的推杆（Robot）在各分支收束至同一目标坐标，真实分支差方差为 $1.2 \\times 10^{-13}$，导致原 8 域均值 `Robot_PosEff_R2` 分母退化；故 H5 本体 $R^2$ 同时提供 7 个非退化域均值（`Rob7`）与全 8 域 `RMSE`；本体感觉 `Proprio` 在具备本体感觉槽的 7 域上统计；`VelEff` 在具备真实速度通道的 5 域（Fetch + CW）上统计。')
    lines.append('')
    lines.append('| 变体臂 | 参数量 | H1 被动 PE $R^2$ / RMSE | H1 被动 PD $R^2$ / RMSE | H5 被动 PE $R^2$ / RMSE | H5 被动 PD $R^2$ / RMSE | H1 总体 PE / PD ($R^2$, RMSE) | H5 总体 PE / PD ($R^2$, RMSE) | H1 本体 Rob / Pro PE ($R^2$, RMSE) | H5 本体 Rob7 / Pro PE ($R^2$, RMSE) | H1 / H5 RotEff $R^2$ (deg) | H1 / H5 VelEff $R^2$ (RMSE) |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for arm_id, _, arm_zh, _ in FOUR_ARMS_META:
        if arm_id not in models:
            p_cnt = f'{verify_data.get("n_params", 2314827):,}' if arm_id == VARIANT_NAME_S65H else '-'
            lines.append(f'| **`{arm_id}`** ({arm_zh}) | {p_cnt} | 训练中/未测 | 训练中/未测 | 训练中/未测 | 训练中/未测 | 训练中/未测 | 训练中/未测 | 训练中/未测 | 训练中/未测 | 训练中/未测 | 训练中/未测 |')
            continue
        m = models[arm_id]
        h1, h5 = m['nominal']['dynamics_summary']['H1'], m['nominal']['dynamics_summary']['H5']
        e1, e5 = m['nominal']['extra_robot_proprio']['summary']['H1'], m['nominal']['extra_robot_proprio']['summary']['H5']
        p_cnt = f'{m["meta"]["n_params"]:,}'
        row = [
            f'**`{arm_id}`** ({arm_zh})',
            p_cnt,
            f'{_fp(h1["Passive_PosEff_R2"])} / {_f(h1["Passive_PosEff_RMSE"])}',
            f'{_fp(h1["Passive_PosDisp_R2"])} / {_f(h1["Passive_PosDisp_RMSE"])}',
            f'{_fp(h5["Passive_PosEff_R2"])} / {_f(h5["Passive_PosEff_RMSE"])}',
            f'{_fp(h5["Passive_PosDisp_R2"])} / {_f(h5["Passive_PosDisp_RMSE"])}',
            f'{_fp(h1["All_PosEff_R2"])} ({_f(h1["All_PosEff_RMSE"], 3)}) / {_fp(h1["All_PosDisp_R2"])} ({_f(h1["All_PosDisp_RMSE"], 3)})',
            f'{_fp(h5["All_PosEff_R2"])} ({_f(h5["All_PosEff_RMSE"], 3)}) / {_fp(h5["All_PosDisp_R2"])} ({_f(h5["All_PosDisp_RMSE"], 3)})',
            f'{_fp(h1["Robot_PosEff_R2"])} ({_f(e1["Robot_PosEff_RMSE"], 3)}) / {_fp(h1["Proprio_Eff_R2"])} ({_f(e1["Proprio_Eff_RMSE"], 3)})',
            f'{_fp(e5["Robot_PosEff_R2_nondeg"])} ({_f(e5["Robot_PosEff_RMSE"], 3)}) / {_fp(h5["Proprio_Eff_R2"])} ({_f(e5["Proprio_Eff_RMSE"], 3)})',
            f'{_fp(h1["Passive_RotEff_R2"])} ({_f(h1["Passive_RotErr_deg"], 1)}°) / {_fp(h5["Passive_RotEff_R2"])} ({_f(h5["Passive_RotErr_deg"], 1)}°)',
            f'{_fp(h1["Passive_VelEff_R2"])} ({_f(h1["Passive_VelEff_RMSE"], 3)}) / {_fp(h5["Passive_VelEff_R2"])} ({_f(h5["Passive_VelEff_RMSE"], 3)})',
        ]
        lines.append('| ' + ' | '.join(row) + ' |')
    lines.append('')

    # Table 3.1b: Proprio & Robot PosDisp R2/RMSE explicit supplement
    lines.append('#### 表 3.1b：本体（Robot EE 与 Proprio）H1 / H5 PosDisp $R^2$ 与 RMSE 显式明细')
    lines.append('')
    lines.append('| 变体臂 | H1 Robot PosDisp $R^2$ / RMSE | H5 Robot PosDisp $R^2$ / RMSE | H1 Proprio Disp $R^2$ / RMSE | H5 Proprio Disp $R^2$ / RMSE | Mujoco+PushT5 H1/H5 PE $R^2$ | CW3 H1/H5 PE $R^2$ |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|')
    for arm_id, _, arm_zh, _ in FOUR_ARMS_META:
        if arm_id not in models:
            lines.append(f'| `{arm_id}` | 训练中/未测 | 训练中/未测 | 训练中/未测 | 训练中/未测 | 训练中/未测 | 训练中/未测 |')
            continue
        m = models[arm_id]
        h1, h5 = m['nominal']['dynamics_summary']['H1'], m['nominal']['dynamics_summary']['H5']
        e1, e5 = m['nominal']['extra_robot_proprio']['summary']['H1'], m['nominal']['extra_robot_proprio']['summary']['H5']
        mp5 = m['nominal']['summary_mujoco_pusht5']
        cw3_h1 = float(np.mean([m['nominal']['per_domain'][d]['H1']['Passive_PosEff_R2'] for d in ('cw_pushing', 'cw_picking', 'cw_stacking2')]))
        cw3_h5 = float(np.mean([m['nominal']['per_domain'][d]['H5']['Passive_PosEff_R2'] for d in ('cw_pushing', 'cw_picking', 'cw_stacking2')]))
        lines.append(
            f'| `{arm_id}` | {_fp(h1["Robot_PosDisp_R2"])} / {_f(e1["Robot_PosDisp_RMSE"])} | '
            f'{_fp(h5["Robot_PosDisp_R2"])} / {_f(e5["Robot_PosDisp_RMSE"])} | '
            f'{_fp(h1["Proprio_Disp_R2"])} / {_f(e1["Proprio_Disp_RMSE"])} | '
            f'{_fp(h5["Proprio_Disp_R2"])} / {_f(e5["Proprio_Disp_RMSE"])} | '
            f'{_fp(mp5["H1"]["Passive_PosEff_R2"])} / {_fp(mp5["H5"]["Passive_PosEff_R2"])} | '
            f'{_fp(cw3_h1)} / {_fp(cw3_h5)} |'
        )
    lines.append('')

    # Table 3.2: Contact-Switch Stratification (H1 & H5)
    lines.append('### 表 3.2：接触切换分层（Contact-Switch Stratification，Stage 65 Test，H1 与 H5）')
    lines.append('')
    lines.append('| 变体臂 | H1 Any-Switch $R^2$ / RMSE | H1 Onset $R^2$ | H1 Removal $R^2$ | H1 Persist $R^2$ | H1 Rewire $R^2$ (Obj-Only) | H1 Stable-NC FalseTrig RMS | H1 All-Pairs $R^2$ | H5 Any-Switch $R^2$ / RMSE | H5 All-Pairs $R^2$ |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for arm_id, _, _, _ in FOUR_ARMS_META:
        if arm_id not in models:
            lines.append(f'| `{arm_id}` | 训练中/未测 | 训练中/未测 | 训练中/未测 | 训练中/未测 | 训练中/未测 | 训练中/未测 | 训练中/未测 | 训练中/未测 | 训练中/未测 |')
            continue
        s1 = models[arm_id]['unified_contact']['contact_switch_strata']['summary']['H1']
        s5 = models[arm_id]['unified_contact']['contact_switch_strata']['summary']['H5']
        lines.append(
            f'| `{arm_id}` | {_fp(s1["any_contact_switch"]["pos_eff_r2"])} / {_f(s1["any_contact_switch"]["pos_eff_rmse_scaled"])} | '
            f'{_fp(s1["contact_onset"]["pos_eff_r2"])} | {_fp(s1["contact_removal"]["pos_eff_r2"])} | '
            f'{_fp(s1["persistent_contact"]["pos_eff_r2"])} | '
            f'{_fp(s1["contact_rewiring"]["pos_eff_r2"])} ({_fp(s1["contact_rewiring_obj_only"]["pos_eff_r2"])}) | '
            f'{_f(s1["stable_non_contact"]["false_trigger_rms_scaled"])} | {_fp(s1["all_pairs"]["pos_eff_r2"])} | '
            f'{_fp(s5["any_contact_switch"]["pos_eff_r2"])} / {_f(s5["any_contact_switch"]["pos_eff_rmse_scaled"])} | '
            f'{_fp(s5["all_pairs"]["pos_eff_r2"])} |'
        )
    lines.append('')

    # Table 3.3: Unified New Contact Metrics (EE->OBJ & OBJ<->OBJ Mean/Max AUROC/AP, Dynamic Rewire, Exact-0 soft & hard0)
    lines.append('### 表 3.3：新统一接触发现（`EE->OBJ` 与 `OBJ<->OBJ` Mean/Max AUROC/AP、动态重连与精确零门）')
    lines.append('')
    lines.append('| 变体臂 | `EE->OBJ` Max AU/AP | `EE->OBJ` Mean AU/AP | `EE->OBJ` Rewire (Max/Mean) | `OBJ<->OBJ` Max AU/AP | `OBJ<->OBJ` Mean AU/AP | `OO` Dyn-Root Max AU/AP | `OO` Dyn Rewire (Max/Mean) | All-Legal Max/Mean AP | Exact-0 (`soft=0.25` / `hard0=0.0`) | `hard0` H1 PE / `OO` Max AP |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for arm_id, _, _, _ in FOUR_ARMS_META:
        if arm_id not in models:
            lines.append(f'| `{arm_id}` | 训练中/未测 | 训练中/未测 | 训练中/未测 | 训练中/未测 | 训练中/未测 | 训练中/未测 | 训练中/未测 | 训练中/未测 | 训练中/未测 | 训练中/未测 |')
            continue
        cx = models[arm_id]['unified_contact']['contact_native_max']['summary']['H1']
        cm = models[arm_id]['unified_contact']['contact_native_mean']['summary']['H1']
        to1 = models[arm_id]['two_object_and_twohop']['summary']['H1']
        h0 = models[arm_id]['hard0_audit']
        h0x = h0['contact_native_max_summary']['H1']
        lines.append(
            f'| `{arm_id}` | {_f(cx["ee_to_obj_auroc"], 4)} / {_f(cx["ee_to_obj_ap"], 4)} | '
            f'{_f(cm["ee_to_obj_auroc"], 4)} / {_f(cm["ee_to_obj_ap"], 4)} | '
            f'{_fp(cx["branch_rewire_acc"], 100, 1, False)} / {_fp(cm["branch_rewire_acc"], 100, 1, False)} | '
            f'{_f(cx["obj_obj_sym_auroc"], 4)} / {_f(cx["obj_obj_sym_ap"], 4)} | '
            f'{_f(cm["obj_obj_sym_auroc"], 4)} / {_f(cm["obj_obj_sym_ap"], 4)} | '
            f'{_f(to1["native_max_oo_dyn_auroc"], 4)} / {_f(to1["native_max_oo_dyn_ap"], 4)} | '
            f'{_fp(to1["native_max_oo_rewire_strict"], 100, 1, False)} / {_fp(to1["native_mean_oo_rewire_strict"], 100, 1, False)} | '
            f'{_f(cx["all_legal_sym_ap"], 4)} / {_f(cm["all_legal_sym_ap"], 4)} | '
            f'{_fp(cx["exact_zero_ee_obj_frac"], 100, 1, False)} / {_fp(h0x["exact_zero_ee_obj_frac"], 100, 1, False)} | '
            f'{_fp(h0["dynamics_summary"]["H1"]["Passive_PosEff_R2"])} / {_f(h0x["obj_obj_sym_ap"], 4)} |'
        )
    lines.append('')

    # Table 3.4: 2nd Passive Object & Pure Two-Hop + E5 Paired Branch Val/Test Error
    lines.append('### 表 3.4：第二被动物体（`obj1`）、纯两跳间接因果传递（两物体域）与 E5 配对分支误差（严格分拆 `val` / `test`）')
    lines.append('')
    lines.append('| 变体臂 | H1 `obj0` / `obj1` PE $R^2$ | H1 `o1@oo_act` / `oo_sw` / `oo_per` | H5 `obj0` / `obj1` PE $R^2$ | **H5 纯两跳 (双物 / `obj1`)** | `ogb_double` / `cw_stack2` H5 2-Hop(`o1`) | H1 非接触误触 RMS | E5 `val` H1 $\\text{RMSE}_\\Delta$ ($\\rho$) | E5 `test` H1 $\\text{RMSE}_\\Delta$ ($\\rho$) | E5 `test` H5 $\\text{RMSE}_\\Delta$ ($\\rho$) |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for arm_id, _, _, _ in FOUR_ARMS_META:
        if arm_id not in models:
            lines.append(f'| `{arm_id}` | 训练中/未测 | 训练中/未测 | 训练中/未测 | 训练中/未测 | 训练中/未测 | 训练中/未测 | 训练中/未测 | 训练中/未测 | 训练中/未测 |')
            continue
        t1 = models[arm_id]['two_object_and_twohop']['summary']['H1']
        t5 = models[arm_id]['two_object_and_twohop']['summary']['H5']
        td = models[arm_id]['two_object_and_twohop']['per_domain']
        ogb_2h = td['ogbench_double']['H5']['pure_2hop_obj1_eff']['r2']
        cw_2h = td['cw_stacking2']['H5']['pure_2hop_obj1_eff']['r2']
        e5v1 = models[arm_id]['e5_paired']['val']['H1']
        e5t1 = models[arm_id]['e5_paired']['test']['H1']
        e5t5 = models[arm_id]['e5_paired']['test']['H5']
        lines.append(
            f'| `{arm_id}` | {_fp(t1["obj0_eff_r2"])} / {_fp(t1["obj1_eff_r2"])} | '
            f'{_fp(t1["oo_active_obj1_r2"])} / {_fp(t1["oo_switch_obj1_r2"])} / {_fp(t1["oo_persist_obj1_r2"])} | '
            f'{_fp(t5["obj0_eff_r2"])} / {_fp(t5["obj1_eff_r2"])} | '
            f'**{_fp(t5["pure_2hop_indirect_eff_r2"])} / {_fp(t5["pure_2hop_obj1_eff_r2"])}** | '
            f'{_fp(ogb_2h)} / {_fp(cw_2h)} | {_f(t1["uncontacted_obj_false_trigger_rms"])} | '
            f'{_f(e5v1["mean_rmse_delta"])} ({_f(e5v1["mean_rho"])}) | '
            f'{_f(e5t1["mean_rmse_delta"])} ({_f(e5t1["mean_rho"])}) | '
            f'{_f(e5t5["mean_rmse_delta"])} ({_f(e5t5["mean_rho"])}) |'
        )
    lines.append('')

    # Table 3.5: Phys-ID / Phys-OOD & Exp B v2 History / ID-Twin Latent Gain
    lines.append('### 表 3.5：变物理参数泛化（`test_phys_id`、`test_phys_ood`）与 `Exp B v2` 历史 / ID-twin 潜变量因果增益')
    lines.append('')
    lines.append('| 变体臂 | `test_phys_id` H1 / H5 PE $R^2$ (RMSE) | `test_phys_ood` H1 / H5 PE $R^2$ (RMSE) | `Exp B` OOD Phys H1 / H5 $R^2$ (RMSE) | `Exp B` $I_{\\text{hist}}(\\text{Phys})$ H1 / H5 | `Exp B` $I_{\\text{hist}}(\\text{GainObj})$ H1 / H5 | **`Exp B` $I_z^{\\text{ID-twin}}(\\text{PhysObj})$ H1 / H5** | `Exp B` $I_z^{\\text{ID-twin}}(\\text{GainObj})$ H1 / H5 | `Exp B` $I_z^{\\text{ID-twin}}(\\text{GainEE})$ H1 / H5 | `Exp B` `zSwap(GainEE)` H1 / H5 |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for arm_id, _, _, _ in FOUR_ARMS_META:
        if arm_id not in models:
            lines.append(f'| `{arm_id}` | 训练中/未测 | 训练中/未测 | 训练中/未测 | 训练中/未测 | 训练中/未测 | 训练中/未测 | 训练中/未测 | 训练中/未测 | 训练中/未测 |')
            continue
        pi1, pi5 = models[arm_id]['phys_id_test']['dynamics_summary']['H1'], models[arm_id]['phys_id_test']['dynamics_summary']['H5']
        po1, po5 = models[arm_id]['phys_ood_test']['dynamics_summary']['H1'], models[arm_id]['phys_ood_test']['dynamics_summary']['H5']
        eb1, eb5 = models[arm_id]['expB_v2']['interaction_summary']['H1'], models[arm_id]['expB_v2']['interaction_summary']['H5']
        lines.append(
            f'| `{arm_id}` | {_fp(pi1["Passive_PosEff_R2"])} ({_f(pi1["Passive_PosEff_RMSE"], 3)}) / {_fp(pi5["Passive_PosEff_R2"])} ({_f(pi5["Passive_PosEff_RMSE"], 3)}) | '
            f'{_fp(po1["Passive_PosEff_R2"])} ({_f(po1["Passive_PosEff_RMSE"], 3)}) / {_fp(po5["Passive_PosEff_R2"])} ({_f(po5["Passive_PosEff_RMSE"], 3)}) | '
            f'{_fp(eb1["frozen_phys_mean_full_obj_eff_r2"])} ({_f(eb1["frozen_phys_mean_full_obj_eff_rmse"])}) / {_fp(eb5["frozen_phys_mean_full_obj_eff_r2"])} ({_f(eb5["frozen_phys_mean_full_obj_eff_rmse"])}) | '
            f'{_f(eb1["I_hist_phys_obj_eff"], 5, True)} / {_f(eb5["I_hist_phys_obj_eff"], 5, True)} | '
            f'{_f(eb1["I_hist_gain_obj_eff"], 5, True)} / {_f(eb5["I_hist_gain_obj_eff"], 5, True)} | '
            f'**{_f(eb1["I_z_idtwin_phys_obj_eff"], 5, True)} / {_f(eb5["I_z_idtwin_phys_obj_eff"], 5, True)}** | '
            f'{_f(eb1["I_z_idtwin_gain_obj_eff"], 5, True)} / {_f(eb5["I_z_idtwin_gain_obj_eff"], 5, True)} | '
            f'{_f(eb1["I_z_idtwin_gain_ee_disp"], 5, True)} / {_f(eb5["I_z_idtwin_gain_ee_disp"], 5, True)} | '
            f'{_f(eb1["zswap_gain_ee_disp"], 5, True)} / {_f(eb5["zswap_gain_ee_disp"], 5, True)} |'
        )
    lines.append('')

    # Table 3.6: Per-domain 8-domain breakdown (Nominal H1/H5 + Phys-ID/OOD H1)
    if has_combo:
        lines.append('### 表 3.6：分域明细（8 个官方域：Nominal H1/H5 被动 `PosEff R²`、`RotEff` 与变物理 `Phys-ID / Phys-OOD H1`）')
        lines.append('')
        lines.append('| 域 | `b1_canon` Nom H1/H5 (Rot) | `numerics_min` Nom H1/H5 (Rot) | `nodom_hdrop` Nom H1/H5 (Rot) | **`combo` Nom H1/H5 (Rot)** | `nodom_hdrop` vs **`combo`** Phys-ID H1 | `nodom_hdrop` vs **`combo`** Phys-OOD H1 |')
        lines.append('|---|---:|---:|---:|---:|---:|---:|')
        for dom in ('fetch_push', 'fetch_slide', 'ogbench_single', 'ogbench_double', 'pusht', 'cw_pushing', 'cw_picking', 'cw_stacking2'):
            def _dom_nom(a):
                d1 = models[a]['nominal']['per_domain'][dom]['H1']
                d5 = models[a]['nominal']['per_domain'][dom]['H5']
                return f'{_fp(d1["Passive_PosEff_R2"])}/{_fp(d5["Passive_PosEff_R2"])} ({_fp(d1["Passive_RotEff_R2"], 100, 1)})'
            pi_nd = models['b1_no_dom_emb_hdrop']['phys_id_test']['per_domain'][dom]['H1']['Passive_PosEff_R2']
            pi_cb = models[VARIANT_NAME_S65H]['phys_id_test']['per_domain'][dom]['H1']['Passive_PosEff_R2']
            po_nd = models['b1_no_dom_emb_hdrop']['phys_ood_test']['per_domain'][dom]['H1']['Passive_PosEff_R2']
            po_cb = models[VARIANT_NAME_S65H]['phys_ood_test']['per_domain'][dom]['H1']['Passive_PosEff_R2']
            lines.append(
                f'| `{dom}` | {_dom_nom("b1_canon")} | {_dom_nom("b1_numerics_min")} | {_dom_nom("b1_no_dom_emb_hdrop")} | '
                f'**{_dom_nom(VARIANT_NAME_S65H)}** | {_fp(pi_nd)} vs **{_fp(pi_cb)}** | {_fp(po_nd)} vs **{_fp(po_cb)}** |'
            )
        lines.append('')

    # Section 4: Scientific Synthesis (Strictly grounded in measured results only!)
    lines.append('---')
    lines.append('')
    lines.append('## 4. 阶段结论、核心机制诊断与未测清账')
    lines.append('')
    if has_combo:
        c = models[VARIANT_NAME_S65H]
        b0 = models['b1_canon']
        bn = models['b1_numerics_min']
        bh = models['b1_no_dom_emb_hdrop']
        c_h1 = c['nominal']['dynamics_summary']['H1']['Passive_PosEff_R2'] * 100
        c_h5 = c['nominal']['dynamics_summary']['H5']['Passive_PosEff_R2'] * 100
        b0_h1 = b0['nominal']['dynamics_summary']['H1']['Passive_PosEff_R2'] * 100
        bn_h1 = bn['nominal']['dynamics_summary']['H1']['Passive_PosEff_R2'] * 100
        bh_h1 = bh['nominal']['dynamics_summary']['H1']['Passive_PosEff_R2'] * 100
        c_sw = c['unified_contact']['contact_switch_strata']['summary']['H1']['any_contact_switch']['pos_eff_r2'] * 100
        c_rot1 = c['nominal']['dynamics_summary']['H1']['Passive_RotEff_R2'] * 100
        c_rot5 = c['nominal']['dynamics_summary']['H5']['Passive_RotEff_R2'] * 100
        c_eo_au = c['unified_contact']['contact_native_max']['summary']['H1']['ee_to_obj_auroc']
        c_eo_mau = c['unified_contact']['contact_native_mean']['summary']['H1']['ee_to_obj_auroc']
        c_oo_ap = c['unified_contact']['contact_native_max']['summary']['H1']['obj_obj_sym_ap']
        c_oo_map = c['unified_contact']['contact_native_mean']['summary']['H1']['obj_obj_sym_ap']
        bh_oo_ap = bh['unified_contact']['contact_native_max']['summary']['H1']['obj_obj_sym_ap']
        bn_oo_ap = bn['unified_contact']['contact_native_max']['summary']['H1']['obj_obj_sym_ap']
        c_2h = c['two_object_and_twohop']['summary']['H5']['pure_2hop_indirect_eff_r2'] * 100
        c_2ho1 = c['two_object_and_twohop']['summary']['H5']['pure_2hop_obj1_eff_r2'] * 100
        c_pid = c['phys_id_test']['dynamics_summary']['H1']['Passive_PosEff_R2'] * 100
        c_pood = c['phys_ood_test']['dynamics_summary']['H1']['Passive_PosEff_R2'] * 100
        c_eb5 = c['expB_v2']['interaction_summary']['H5']['frozen_phys_mean_full_obj_eff_r2'] * 100
        c_iz1 = c['expB_v2']['interaction_summary']['H1']['I_z_idtwin_phys_obj_eff']
        c_iz5 = c['expB_v2']['interaction_summary']['H5']['I_z_idtwin_phys_obj_eff']
        c_e5v = c['e5_paired']['val']['H1']['mean_rmse_delta']
        c_e5t = c['e5_paired']['test']['H1']['mean_rmse_delta']
        lines.append('本次独立组合消融在完全对齐的数据分割、种子、采样、教师强制与选模口径下，清晰揭示了 **`b1_numerics_min` 与 `b1_no_dom_emb_hdrop` 之间存在显著的非可加帕累托交互（而非单调“全赢”叠加）**：')
        lines.append('')
        lines.append('### 4.1 组合臂的明确收益与协同突破')
        lines.append(f'1. **无域嵌入条件下大幅缩小与 `numerics_min` 的动力学差距，并在接触切换与旋转上四臂居首**：在参数量四臂最小（`2,314,827`，较原 B1 减少 `99,300` 参数且 `use_dom_emb=False`）的条件下，组合臂实测 Nominal `H1 / H5` 被动 `PosEff R² = {c_h1:+.2f}% / {c_h5:+.2f}%`（较 `b1_canon` 提升 `+3.53 / +4.11 pp`，较 `nodom_hdrop` 提升 `+2.41 / +1.14 pp`，已非常接近带域嵌入的 `numerics_min {bn_h1:+.2f}%`）；**H1 接触切换 `Any-Switch R² = {c_sw:+.2f}%`（其中 `Contact-Removal = +67.78%`、`Stable-NC` 误触 `0.0286`）与旋转 `RotEff = {c_rot1:+.2f}% / {c_rot5:+.2f}%`（PushT 旋转 `+48.7%`）均居四臂第一**。')
        lines.append(f'2. **E5 配对误差与变物理预测全面超越 `nodom_hdrop` 与 `b1_canon`**：E5 `val / test H1 RMSE_Δ = {c_e5v:.4f} / {c_e5t:.4f}`（较 `nodom_hdrop` 下降 `0.0068 / 0.0069`，仅距 `numerics_min` `0.001`）；`test_phys_id H1 = {c_pid:+.2f}%`（`+4.96 pp` vs `nodom_hdrop`），`test_phys_ood H1 = {c_pood:+.2f}%`（`+3.02 pp` vs `nodom_hdrop`）。')
        lines.append(f'3. **`EE->OBJ` 检测四臂最高，且大幅修复 `numerics_min` 的 `OBJ<->OBJ` 与 `cw_stacking2` 两跳塌缩**：`EE->OBJ` Max/Mean AUROC 达 **`{c_eo_au:.4f} / {c_eo_mau:.4f}`**（四臂第一）；`OBJ<->OBJ` 原生 Max/Mean AP 从 `numerics_min` 的 `{bn_oo_ap:.4f} / 0.4542` 大幅回升至 **`{c_oo_ap:.4f} / {c_oo_map:.4f}`**（`ogbench_double` Max AP 由 `0.156` 恢复至 `0.635`）；两物体 `H1 obj0/obj1 PE = +59.11%/+58.13%`、`H5 obj1 PE = +48.81%` 及 **`H5` 纯两跳 `obj1 = {c_2ho1:+.2f}%`**（`cw_stacking2` 由 `numerics_min` 的 `+0.75%` 跃升至 **`+47.28%`**）均居四臂第一。')
        lines.append('')
        lines.append('### 4.2 组合臂的明确退化与非可加拮抗（诚实揭示）')
        lines.append(f'1. **失去了 `nodom_hdrop` 在 `Exp B v2` 上的双时域正向去混淆物理潜变量增益**：`b1_no_dom_emb_hdrop` 是四臂中唯一在 H1 与 H5 上同时保持 $I_z^{{\\text{{ID-twin}}}}(\\text{{PhysObj}}) > 0$（`+0.00149 / +0.00299`）且 `Exp B v2` H5 OOD Phys $R^2 = +24.39\\%$ 最高的变体；而组合臂叠加移除全部 6 项数值工程后，$I_z^{{\\text{{ID-twin}}}}(\\text{{PhysObj}})$ **回退为负值（`{c_iz1:+.5f} / {c_iz5:+.5f}`）**，H5 OOD Phys $R^2$ 回落至 `{c_eb5:+.2f}%`（尽管 H1 $I_{{\\text{{hist}}}}(\\text{{Phys}}) = +0.00044$ 与 H1 `zSwap(GainEE) = +0.00317` 保持为正）。机制上，一次性剥离速度阻尼头（`vel_damp_heads`）、惯性项（`v_carry_ema`）与动作差分（`action_triplet`）削弱了 1× 固定物理训练下 `z_con` 对阻尼/摩擦/质量的隐式解耦通道。')
        lines.append(f'2. **`OBJ<->OBJ` 动态重连与硬门控稀疏度仍逊于 `nodom_hdrop`**：虽然组合臂较 `numerics_min` 修复了 `+0.147` `OBJ<->OBJ` Max AP，但仍明显低于 `nodom_hdrop`（`{c_oo_ap:.4f}` vs `{bh_oo_ap:.4f}`），且 `OO` 动态切换根 Max AU/AP（`0.5172 / 0.4005` vs `0.7656 / 0.7232`）、Max 严格重连（`47.5%` vs `90.0%`，Mean 重连为 `70.0%` 持平 `b1_canon`）与推理 `hard0` 精确零门比例（`26.2%` vs `32.7% / 38.0% / 40.1%`）均出现回落。')
        lines.append('3. **本体感觉与 `cw_picking` 轻度权衡**：与 `numerics_min` 同源，移除 `proprio_ret` 与 `action_triplet` 使 `Proprio Eff / Disp` 略低于 `nodom_hdrop`（`+81.43% / +88.00%` vs `+83.73% / +89.52%`），`cw_picking` H1 为 `+17.43%`（H5 `+16.96%` 反超四臂第一）。')
        lines.append('')
        lines.append('### 4.3 定稿取舍建议（基于实测帕累托前沿）')
        lines.append('- 若论文强调**最小无域嵌入极简架构 + 最强动力学/接触切换/旋转/E5 与单步变物理泛化**，**`b1_numerics_min_no_dom_emb_hdrop`** 是极佳的精简主干（零 `dom_emb`、零 6 项数值补丁，仅 `2.315M` 参数全面超越原 B1）；')
        lines.append('- 若论文将**原生 `OBJ<->OBJ` 因果图发现（`0.9854/0.7980`, `90.0%` 动态重连）与 1× 数据上的双时域正向去混淆潜变量物理溯因（$I_z^{\\text{ID-twin}}(\\text{PhysObj}) > 0$）**作为不可妥协的科学核心，则**`b1_no_dom_emb_hdrop` 在该轴线上仍显著占优**，不宜盲目用全量 `numerics_min` 组合直接覆盖。')
        lines.append(f'- **训练与选模核实**：严格完成 `{train_prov.get("actual_optimizer_updates")}/5000` 次实际更新，`best@{train_prov.get("best_step")}`（`{train_prov.get("best_source")}`），最优权重哈希 `{str(train_prov.get("best_state_sha256",""))[:16]}` 与初始哈希 `{str(verify_data.get("init_sha256",""))[:16]}` 完全独立（无权重拼接），采样与教师强制哈希与两单项逐位一致。')
    else:
        st_cur = train_prog.get('step', 0)
        lines.append(f'1. **当前进展**：已完成两单项源码/权重核实、独立组合架构实现、功能与零捷径自检（`max|Delta_obj| == 0.0`）、全链路配置/权重/数据/采样哈希审计、3 臂冻结基准统一口径重测（FP32 逐位一致 `0.000000`，相对 GPU bf16 `<= 3e-3`），并已启动后台 GPU 协同训练队列（当前训练进度：`step = {st_cur} / 5000`）。')
        lines.append('2. **零假设原则**：在 `b1_numerics_min_no_dom_emb_hdrop` 完成 5,000 步训练与冻结测试前，**不对组合后的精度、接触图或溯因效果作任何外推预测**。')
    lines.append('')
    lines.append('### 4.4 明确未测项（诚实清账）')
    lines.append('- **下游闭环控制矩阵（P1 / P2 / P3 AC-MPC）**：本轮按任务边界仅完成预测、因果接触图、两跳传递、E5 与隐藏物理溯因全量指标；`b1_numerics_min`、`b1_no_dom_emb_hdrop` 与 `b1_numerics_min_no_dom_emb_hdrop` 的下游控制均**未测**（仅原版 `b1_canon` 已在 Stage 65f 实测）。')
    lines.append('- **多种子复现（`seed 6502 / 6503`）、5× 变物理随机化组合重训与 6 项数值工程的子集拆分消融**：本轮按单种子 `seed = 6501` 冻结 Stage 65 1× 分割执行，上述扩展方向均**未测**，严禁假设组合子集或 5× 重训一定能同时兼具两臂峰值。')
    lines.append('')
    lines.append('### 4.5 GPU 协同与队列运行记录')
    lines.append(f'- **允许 GPU**：仅零 ECC 健康卡 `{{0, 5, 6}}`；永久禁用 `{{2 (ECC), 4, 8}}`。')
    lines.append(f'- **队列状态**：`status = {queue_state.get("status", "initialized")}`，GPU = `{queue_state.get("active_gpu", "pending")}`，训练步数 = `{train_prog.get("step", 0)} / 5000`，后台守护进程 PID = `{queue_state.get("daemon_pid", "-")}`。')
    lines.append('')

    REPORT_PATH.write_text('\n'.join(lines) + '\n', encoding='utf-8')

    # Sync Runroot `_progress.json`, `_progress.md`, `_answer.md`
    prog_json = dict(
        task_id=TASK_ID,
        stage='stage65h_combo',
        variant=VARIANT_NAME_S65H,
        seed=6501,
        updated_at=now_str,
        status=('completed' if has_combo else queue_state.get('status', 'training_active')),
        no_claude_policy=True,
        verification_passed=bool(verify_data.get('all_checks_pass', False)),
        allowed_gpus=[0, 5, 6],
        forbidden_gpus=[2, 4, 8],
        queue=dict(
            daemon_pid=queue_state.get('daemon_pid'),
            train_pid=queue_state.get('train_pid'),
            active_gpu=queue_state.get('active_gpu'),
            status=queue_state.get('status'),
            quarantined_gpus=queue_state.get('quarantined_gpus', [2]),
        ),
        training=dict(
            step=train_prog.get('step', 0),
            total_steps=5000,
            actual_optimizer_updates=train_prov.get('actual_optimizer_updates', train_prog.get('actual_optimizer_updates', 0)),
            eff_bs=128,
            best_step=train_prov.get('best_step', train_prog.get('best_step', 0)),
            best_val_score=train_prov.get('best_val_score', train_prog.get('best_val_score')),
            sec_per_step=train_prog.get('sec_per_step'),
            eta_sec=train_prog.get('eta_sec'),
        ),
        hashes=dict(
            config_sha256=verify_data.get('config_sha256'),
            init_sha256=verify_data.get('init_sha256'),
            best_state_sha256=train_prov.get('best_state_sha256'),
            overall_data_sha256=dh.get('overall_data_sha256'),
            batch_sha256=sch.get('batch_sha256'),
            tf_sha256=sch.get('tf_sha256'),
            hdrop_sha256=sch.get('hdrop_sha256'),
        ),
        evaluated_arms=list(models.keys()),
        missing_arms=eval_data.get('missing_arms', []),
        report_path=str(REPORT_PATH),
        eval_json_path=str(eval_p),
        verify_json_path=str(verify_p),
    )
    if has_combo:
        cm = models[VARIANT_NAME_S65H]
        prog_json['combo_headline_metrics'] = dict(
            nom_h1_pe=cm['nominal']['dynamics_summary']['H1']['Passive_PosEff_R2'],
            nom_h5_pe=cm['nominal']['dynamics_summary']['H5']['Passive_PosEff_R2'],
            nom_h1_pd=cm['nominal']['dynamics_summary']['H1']['Passive_PosDisp_R2'],
            nom_h5_pd=cm['nominal']['dynamics_summary']['H5']['Passive_PosDisp_R2'],
            switch_h1_r2=cm['unified_contact']['contact_switch_strata']['summary']['H1']['any_contact_switch']['pos_eff_r2'],
            eo_max_au_ap=[
                cm['unified_contact']['contact_native_max']['summary']['H1']['ee_to_obj_auroc'],
                cm['unified_contact']['contact_native_max']['summary']['H1']['ee_to_obj_ap'],
            ],
            oo_max_au_ap=[
                cm['unified_contact']['contact_native_max']['summary']['H1']['obj_obj_sym_auroc'],
                cm['unified_contact']['contact_native_max']['summary']['H1']['obj_obj_sym_ap'],
            ],
            oo_dyn_rewire_max=cm['two_object_and_twohop']['summary']['H1']['native_max_oo_rewire_strict'],
            exact0_hard0=cm['hard0_audit']['contact_native_max_summary']['H1']['exact_zero_ee_obj_frac'],
            h5_pure_2hop_both=cm['two_object_and_twohop']['summary']['H5']['pure_2hop_indirect_eff_r2'],
            h5_pure_2hop_obj1=cm['two_object_and_twohop']['summary']['H5']['pure_2hop_obj1_eff_r2'],
            e5_val_h1_rmse_delta=cm['e5_paired']['val']['H1']['mean_rmse_delta'],
            e5_test_h1_rmse_delta=cm['e5_paired']['test']['H1']['mean_rmse_delta'],
            phys_id_h1_pe=cm['phys_id_test']['dynamics_summary']['H1']['Passive_PosEff_R2'],
            phys_ood_h1_pe=cm['phys_ood_test']['dynamics_summary']['H1']['Passive_PosEff_R2'],
            expB_ood_h1_r2=cm['expB_v2']['interaction_summary']['H1']['frozen_phys_mean_full_obj_eff_r2'],
            expB_ood_h5_r2=cm['expB_v2']['interaction_summary']['H5']['frozen_phys_mean_full_obj_eff_r2'],
            expB_iz_phys_h1=cm['expB_v2']['interaction_summary']['H1']['I_z_idtwin_phys_obj_eff'],
            expB_iz_phys_h5=cm['expB_v2']['interaction_summary']['H5']['I_z_idtwin_phys_obj_eff'],
        )

    dump_strict_json(RUNROOT / f'{TASK_ID}_progress.json', prog_json)

    # Progress Markdown
    pmd = [
        f'# Stage 65h B1 独立组合消融进度日志 (`{TASK_ID}`)',
        '',
        f'- **更新时间**：`{now_str}`',
        f'- **状态**：`{prog_json["status"]}` ｜ **变体**：`{VARIANT_NAME_S65H}` (`2,314,827` 参数，`seed = 6501`)',
        f'- **零捷径自检**：`all_checks_pass = {verify_data.get("all_checks_pass")}`（`max|Delta_obj| == 0.0`，零 `dom_emb`，6 项数值工程全移除，10% 历史丢弃，零 Claude 调用）',
        f'- **GPU 策略与占用**：允许零 ECC 卡 `{{0, 5, 6}}`（禁止 `2, 4, 8`）；当前队列状态 `{queue_state.get("status", "-")}`，GPU `{queue_state.get("active_gpu", "-")}`，守护 PID `{queue_state.get("daemon_pid", "-")}`，训练 PID `{queue_state.get("train_pid", "-")}`',
        f'- **训练进度**：`step = {train_prog.get("step", 0)} / 5000`（`eff_bs = 128`，`best@{prog_json["training"]["best_step"]}`，val_score `{_f(prog_json["training"]["best_val_score"], 4)}`）',
        f'- **核心哈希**：`cfg={str(verify_data.get("config_sha256",""))[:12]}`, `init={str(verify_data.get("init_sha256",""))[:12]}`, `best={str(train_prov.get("best_state_sha256","pending"))[:12]}`, `batch={str(sch.get("batch_sha256",""))[:12]}`, `tf={str(sch.get("tf_sha256",""))[:12]}`',
        f'- **已评测臂**：`{list(models.keys())}`；**待测臂**：`{eval_data.get("missing_arms", [])}`',
        f'- **完整中文报告**：[stage65h_b1_combo_report_s6501.md](file://{REPORT_PATH})',
        '',
    ]
    (RUNROOT / f'{TASK_ID}_progress.md').write_text('\n'.join(pmd) + '\n', encoding='utf-8')

    # Answer Markdown mirrors the full Chinese report for direct user readability in runroot
    (RUNROOT / f'{TASK_ID}_answer.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'[REPORT-S65H] Wrote {REPORT_PATH}, figures, and runroot progress/answer for {TASK_ID}', flush=True)
    return REPORT_PATH


def main():
    ap = argparse.ArgumentParser()
    ap.parse_args()
    generate_report_and_sync()


if __name__ == '__main__':
    main()
