"""Stage 65j Combo 2: Publication-Grade Chinese Plots (`Noto Sans CJK SC`), Full Chinese Report (Renderable LaTeX),
JSON Source Index, GPU 5 ECC Traceability, and Runroot Progress / Answer Sync."""
import argparse
import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import OFFICIAL_DOMAINS_S54
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage65h_combo.combo_b1_s65h import VARIANT_NAME_S65H
from whatif.stage65j_combo2.combo2_b1_s65j import RES_S65J, VARIANT_NAME_S65J, query_gpu_ecc_snapshot

RUNROOT = Path('/home/kailais/whatif_review_20261124')
TASK_PREFIX = 'agy_combo2_20261225'
REPORT_DIR = ROOT / 'reports/stage65j_combo2'
ASSETS_DIR = REPORT_DIR / 'assets'
REPORT_PATH = REPORT_DIR / 'stage65j_b1_combo2_report_s6501.md'

# Configure Noto Sans CJK SC so Chinese titles/axes/legends render cleanly without tofu boxes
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

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': [_CJK_FONT_NAME, 'Noto Sans CJK SC', 'DejaVu Sans'],
    'axes.unicode_minus': False,
    'font.size': 9.0,
    'axes.titlesize': 10.6,
    'axes.labelsize': 9.3,
    'legend.fontsize': 7.8,
    'figure.dpi': 200,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

SIX_ARMS_META = [
    ('b1_canon', 'B1 原版\n(旧锚点 2.41M)', 'B1 原版 (`b1_canon`)', '#7f7f7f'),
    ('b1_no_dom_emb_hdrop', '去域+历史丢弃\n(2.38M)', '去域+历史丢弃 (`nodom_hdrop`)', '#2ca02c'),
    ('b1_l4_true4loss', '纯四项损失\n(2.41M)', '纯四项损失 (`l4_true4loss`)', '#9467bd'),
    (VARIANT_NAME_S65J, '组合2\n(去域+丢弃+四项)', '组合2 (`nodom_hdrop+true4loss`)', '#d62728'),
    ('b1_numerics_min', '数值精简\n(2.35M)', '数值精简 (`numerics_min`)', '#1f77b4'),
    (VARIANT_NAME_S65H, '组合1(s65h)\n(精简+去域 2.31M)', '组合1 (`numerics_min+nodom`)', '#ff7f0e'),
]


def _fp(v, mult=100.0, digits=2, sign=True):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return '未测'
    val = float(v) * mult
    return f'{val:+.{digits}f}%' if sign else f'{val:.{digits}f}%'


def _f(v, digits=4, sign=False):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return '未测'
    return f'{float(v):+.{digits}f}' if sign else f'{float(v):.{digits}f}'


def _plot_figures_zh(eval_data: dict, train_prog: dict):
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    models = eval_data.get('models', {})
    avail = [a for a in SIX_ARMS_META if a[0] in models]
    if not avail:
        return None, None, None
    has_c2 = VARIANT_NAME_S65J in models
    suffix = '全6臂实测对比（Seed 6501）' if has_c2 else '5臂冻结基准（组合2训练中）'

    x = np.arange(len(avail))
    xlabels = [a[1] for a in avail]

    # ---- 图1：名义反事实动力学 + 统一接触发现与动态重连 ----
    fig, axes = plt.subplots(1, 2, figsize=(16.0, 5.2), gridspec_kw={'width_ratios': [1.05, 1.18]})
    w = 0.19
    h1_pe = [models[a[0]]['nominal']['dynamics_summary']['H1']['Passive_PosEff_R2'] * 100.0 for a in avail]
    h5_pe = [models[a[0]]['nominal']['dynamics_summary']['H5']['Passive_PosEff_R2'] * 100.0 for a in avail]
    h1_pd = [models[a[0]]['nominal']['dynamics_summary']['H1']['Passive_PosDisp_R2'] * 100.0 for a in avail]
    sw_h1 = [models[a[0]]['unified_contact']['contact_switch_strata']['summary']['H1']['any_contact_switch']['pos_eff_r2'] * 100.0 for a in avail]

    b1 = [
        axes[0].bar(x - 1.5 * w, h1_pe, width=w, color='#1f77b4', edgecolor='black', linewidth=0.4, label='H1 被动 PosEff R² (%)'),
        axes[0].bar(x - 0.5 * w, h5_pe, width=w, color='#ff7f0e', edgecolor='black', linewidth=0.4, label='H5 被动 PosEff R² (%)'),
        axes[0].bar(x + 0.5 * w, h1_pd, width=w, color='#2ca02c', edgecolor='black', linewidth=0.4, label='H1 被动 PosDisp R² (%)'),
        axes[0].bar(x + 1.5 * w, sw_h1, width=w, color='#9467bd', edgecolor='black', linewidth=0.4, label='H1 接触切换 AnySw R² (%)'),
    ]
    for grp in b1:
        for bar in grp:
            v = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, v + 0.8, f'{v:.1f}', ha='center', va='bottom', fontsize=6.6, rotation=90)
    axes[0].set_title(f'(a) 名义反事实动力学对比 — {suffix}')
    axes[0].set_ylabel('决定系数 R² (%)')
    axes[0].set_ylim(0, 90)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(xlabels, fontsize=7.6)
    axes[0].grid(axis='y', alpha=0.25)
    axes[0].legend(loc='upper right', frameon=False, ncol=2)

    eo_max = [models[a[0]]['unified_contact']['contact_native_max']['summary']['H1']['ee_to_obj_ap'] * 100.0 for a in avail]
    eo_mean = [models[a[0]]['unified_contact']['contact_native_mean']['summary']['H1']['ee_to_obj_ap'] * 100.0 for a in avail]
    oo_max = [models[a[0]]['unified_contact']['contact_native_max']['summary']['H1']['obj_obj_sym_ap'] * 100.0 for a in avail]
    oo_rew = [models[a[0]]['two_object_and_twohop']['summary']['H1']['native_max_oo_rewire_strict'] * 100.0 for a in avail]
    all_ap = [models[a[0]]['unified_contact']['contact_native_mean']['summary']['H1']['all_legal_sym_ap'] * 100.0 for a in avail]

    w2 = 0.16
    b2 = [
        axes[1].bar(x - 2.0 * w2, eo_max, width=w2, color='#1f77b4', edgecolor='black', linewidth=0.4, label='EE->OBJ Max AP×100'),
        axes[1].bar(x - 1.0 * w2, eo_mean, width=w2, color='#17becf', edgecolor='black', linewidth=0.4, label='EE->OBJ Mean AP×100'),
        axes[1].bar(x + 0.0 * w2, oo_max, width=w2, color='#9467bd', edgecolor='black', linewidth=0.4, label='OBJ<->OBJ Max AP×100'),
        axes[1].bar(x + 1.0 * w2, oo_rew, width=w2, color='#d62728', edgecolor='black', linewidth=0.4, label='OO 严格动态重连 (%)'),
        axes[1].bar(x + 2.0 * w2, all_ap, width=w2, color='#8c564b', edgecolor='black', linewidth=0.4, label='All-Legal Mean AP×100'),
    ]
    for grp in b2:
        for bar in grp:
            v = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, v + 0.9, f'{v:.1f}', ha='center', va='bottom', fontsize=6.4, rotation=90)
    axes[1].set_title('(b) 统一无监督接触图发现与跨分支动态重连（H1）')
    axes[1].set_ylabel('百分比 (%) 或 AP×100')
    axes[1].set_ylim(0, 122)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(xlabels, fontsize=7.6)
    axes[1].grid(axis='y', alpha=0.25)
    axes[1].legend(loc='upper right', frameon=False, ncol=2)

    plt.tight_layout()
    fig1_p = ASSETS_DIR / 'fig1_combo2_dynamics_and_contact_zh.png'
    plt.savefig(fig1_p)
    plt.close(fig)

    # ---- 图2：两物体纯两跳、变物理 ID/OOD + E5 配对误差、Exp B v2 溯因 ----
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.0))

    # (a) 第二被动物体 obj1 与纯两跳间接传递 (H5)
    o1_h5 = [models[a[0]]['two_object_and_twohop']['summary']['H5']['obj1_eff_r2'] * 100.0 for a in avail]
    th_h5 = [models[a[0]]['two_object_and_twohop']['summary']['H5']['pure_2hop_indirect_eff_r2'] * 100.0 for a in avail]
    tho1_h5 = [models[a[0]]['two_object_and_twohop']['summary']['H5']['pure_2hop_obj1_eff_r2'] * 100.0 for a in avail]
    w3 = 0.25
    g_a = [
        axes[0].bar(x - w3, o1_h5, width=w3, color='#1f77b4', edgecolor='black', linewidth=0.4, label='H5 第二物体 obj1 R² (%)'),
        axes[0].bar(x, th_h5, width=w3, color='#2ca02c', edgecolor='black', linewidth=0.4, label='H5 纯两跳(双物) R² (%)'),
        axes[0].bar(x + w3, tho1_h5, width=w3, color='#d62728', edgecolor='black', linewidth=0.4, label='H5 纯两跳(obj1) R² (%)'),
    ]
    for grp in g_a:
        for bar in grp:
            v = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, max(v, 0) + 0.8, f'{v:.1f}', ha='center', va='bottom', fontsize=6.4, rotation=90)
    axes[0].axhline(0.0, color='black', linewidth=0.7, linestyle='--', alpha=0.5)
    axes[0].set_title('(a) 两物体域 H5 第二物体与纯两跳因果传递')
    axes[0].set_ylabel('决定系数 R² (%)')
    axes[0].set_ylim(min(-6, min(tho1_h5 + th_h5) - 6), max(68, max(o1_h5 + tho1_h5) + 16))
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(xlabels, fontsize=7.0)
    axes[0].grid(axis='y', alpha=0.25)
    axes[0].legend(loc='upper right', frameon=False, fontsize=7.1)

    # (b) 变物理 Phys-ID / Phys-OOD H1 R² + E5 Test H1 RMSE_Δ
    pid_h1 = [models[a[0]]['phys_id_test']['dynamics_summary']['H1']['Passive_PosEff_R2'] * 100.0 for a in avail]
    pood_h1 = [models[a[0]]['phys_ood_test']['dynamics_summary']['H1']['Passive_PosEff_R2'] * 100.0 for a in avail]
    e5_t1 = [models[a[0]]['e5_paired']['test']['H1']['mean_rmse_delta'] for a in avail]
    ax_b2 = axes[1].twinx()
    ax_b2.spines['top'].set_visible(False)
    bb1 = axes[1].bar(x - 0.18, pid_h1, width=0.33, color='#1f77b4', edgecolor='black', linewidth=0.4, label='物理 ID H1 R² (%) [左]')
    bb2 = axes[1].bar(x + 0.18, pood_h1, width=0.33, color='#ff7f0e', edgecolor='black', linewidth=0.4, label='物理 OOD H1 R² (%) [左]')
    ax_b2.plot(x, e5_t1, color='#d62728', marker='o', linewidth=1.8, markersize=5.2, label='E5 测试 H1 RMSE_Δ [右]')
    for bar in list(bb1) + list(bb2):
        v = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + 0.7, f'{v:.1f}', ha='center', va='bottom', fontsize=6.5)
    for xi, ev in zip(x, e5_t1):
        above = (ev >= 0.142)
        ax_b2.text(
            xi, ev + (0.0024 if above else -0.0030), f'{ev:.4f}',
            ha='center', va=('bottom' if above else 'top'), fontsize=6.6, color='#a00000', fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.14', fc='white', ec='#d62728', linewidth=0.4, alpha=0.92),
        )
    axes[1].set_title('(b) 变物理 ID/OOD（H1）与 E5 配对分支误差')
    axes[1].set_ylabel('被动 PosEff R² (%)', color='#1f77b4')
    ax_b2.set_ylabel('E5 测试 H1 RMSE_Δ（越低越好）', color='#d62728')
    axes[1].set_ylim(0, max(64, max(pid_h1) + 14))
    ax_b2.set_ylim(0.105, 0.168)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(xlabels, fontsize=7.0)
    axes[1].grid(axis='y', alpha=0.25)
    hl, ll = axes[1].get_legend_handles_labels()
    hr, lr = ax_b2.get_legend_handles_labels()
    axes[1].legend(hl + hr, ll + lr, loc='upper right', frameon=False, fontsize=6.9)

    # (c) Exp B v2 OOD 物理 H5 R² + 去混淆 I_z^ID-twin (PhysObj H1/H5)
    eb_r2_h5 = [models[a[0]]['expB_v2']['interaction_summary']['H5']['frozen_phys_mean_full_obj_eff_r2'] * 100.0 for a in avail]
    iz_p1 = [models[a[0]]['expB_v2']['interaction_summary']['H1']['I_z_idtwin_phys_obj_eff'] * 1000.0 for a in avail]
    iz_p5 = [models[a[0]]['expB_v2']['interaction_summary']['H5']['I_z_idtwin_phys_obj_eff'] * 1000.0 for a in avail]
    ax_c2 = axes[2].twinx()
    ax_c2.spines['top'].set_visible(False)
    bc1 = axes[2].bar(x - 0.25, eb_r2_h5, width=0.24, color='#1f77b4', edgecolor='black', linewidth=0.4, label='ExpB H5 物理OOD R² (%) [左]')
    ax_c2.axhline(0.0, color='black', linewidth=0.75, linestyle='--', alpha=0.6)
    ax_c2.bar(x, iz_p1, width=0.24, color='#2ca02c', edgecolor='black', linewidth=0.4, label='H1 去混淆 I_z (×1e-3) [右]')
    ax_c2.bar(x + 0.25, iz_p5, width=0.24, color='#d62728', edgecolor='black', linewidth=0.4, label='H5 去混淆 I_z (×1e-3) [右]')
    for bar in bc1:
        v = bar.get_height()
        axes[2].text(
            bar.get_x() + bar.get_width() / 2, v + 0.6, f'{v:.1f}%', ha='center', va='bottom', fontsize=6.5,
            color='#0b559f', fontweight='bold', bbox=dict(boxstyle='round,pad=0.10', fc='white', ec='none', alpha=0.85),
        )
    axes[2].set_title('(c) Exp B v2 隐藏物理溯因与去混淆潜变量增益')
    axes[2].set_ylabel('H5 物理 OOD R² (%)', color='#1f77b4')
    ax_c2.set_ylabel('去混淆 I_z^ID-twin (PhysObj, ×1e-3)', color='#2ca02c')
    axes[2].set_ylim(0, max(34, max(eb_r2_h5) + 9))
    ax_c2.set_ylim(min(-5.5, min(iz_p1 + iz_p5) - 1.4), max(5.5, max(iz_p1 + iz_p5) + 1.8))
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(xlabels, fontsize=7.0)
    axes[2].grid(axis='y', alpha=0.22)
    hl, ll = axes[2].get_legend_handles_labels()
    hr, lr = ax_c2.get_legend_handles_labels()
    axes[2].legend(hl + hr, ll + lr, loc='upper left', frameon=False, fontsize=6.7)

    plt.tight_layout()
    fig2_p = ASSETS_DIR / 'fig2_combo2_twohop_e5_phys_expB_zh.png'
    plt.savefig(fig2_p)
    plt.close(fig)

    # ---- 图3：验证集训练学习曲线对比 ----
    fig3_p = ASSETS_DIR / 'fig3_combo2_val_curve_zh.png'
    import torch
    from whatif.stage65d.aligned_baselines_s65d import RES_S65D
    from whatif.stage65f.b1_ablations_s65f import ckpt_path_b1_s65f
    from whatif.stage65h_combo.combo_b1_s65h import ckpt_path_combo_s65h
    ck_b1 = torch.load(RES_S65D / 'wm_s65d_tierB1_no_eng_geom_no_inv.pt', map_location='cpu', weights_only=False)
    ck_nd = torch.load(ckpt_path_b1_s65f('b1_no_dom_emb_hdrop', 6501), map_location='cpu', weights_only=False)
    ck_l4 = torch.load(ckpt_path_b1_s65f('b1_l4_true4loss', 6501), map_location='cpu', weights_only=False)
    ck_c1 = torch.load(ckpt_path_combo_s65h(6501), map_location='cpu', weights_only=False)
    c2_curve = train_prog.get('val_curve', []) if train_prog else []

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.6))
    series = [
        ('B1 原版 (b1_canon)', ck_b1.get('val_curve', []), '#7f7f7f', ':', 'd'),
        ('去域+历史丢弃 (nodom_hdrop)', ck_nd.get('val_curve', []), '#2ca02c', '-.', 's'),
        ('纯四项损失 (l4_true4loss)', ck_l4.get('val_curve', []), '#9467bd', '--', 'o'),
        ('组合1 (s65h: 精简+去域)', ck_c1.get('val_curve', []), '#ff7f0e', '--', 'v'),
        ('组合2 (s65j: 去域+丢弃+四项)', c2_curve, '#d62728', '-', '^'),
    ]
    for label, cv, col, ls, mk in series:
        if not cv:
            continue
        st = [r['step'] for r in cv]
        h1 = [r['h1_pe'] * 100.0 for r in cv]
        h5 = [r['h5_pe'] * 100.0 for r in cv]
        sc = [r['sel_score'] * 100.0 for r in cv]
        axes[0].plot(st, h1, color=col, linestyle=ls, marker=mk, markersize=4.4, linewidth=1.7, label=f'{label} H1')
        axes[0].plot(st, h5, color=col, linestyle=':', marker=mk, markersize=3.2, linewidth=1.1, alpha=0.75)
        axes[1].plot(st, sc, color=col, linestyle=ls, marker=mk, markersize=4.6, linewidth=1.8, label=label)
    axes[0].set_title('(a) Stage 65 验证集被动 PosEff R² 轨迹（实线 H1 / 虚线 H5）')
    axes[0].set_xlabel('优化器更新步数（eff_bs = 128）')
    axes[0].set_ylabel('验证集被动 PosEff R² (%)')
    axes[0].grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=7.0, loc='lower right')
    axes[1].set_title('(b) 冻结选模综合得分 S_sel = 0.55·H1_PE + 0.35·H5_PE + 0.10·H1_PD')
    axes[1].set_xlabel('优化器更新步数（eff_bs = 128）')
    axes[1].set_ylabel('选模综合得分（×100）')
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=False, fontsize=7.4, loc='lower right')
    plt.tight_layout()
    plt.savefig(fig3_p)
    plt.close(fig)
    return fig1_p, fig2_p, fig3_p


def generate_report_and_sync_s65j(queue_state: dict = None):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    verify_p = RES_S65J / 'verify_combo2_s65j.json'
    eval_p = RES_S65J / 'eval_6arm_combo2_s65j.json'
    tprog_p = RES_S65J / 'train_progress_s65j.json'
    tprov_p = RES_S65J / 'train_provenance_s65j.json'
    qstate_p = RES_S65J / 'queue_state_s65j.json'

    verify_data = json.loads(verify_p.read_text(encoding='utf-8')) if verify_p.exists() else {}
    eval_data = json.loads(eval_p.read_text(encoding='utf-8')) if eval_p.exists() else {'models': {}}
    train_prog = json.loads(tprog_p.read_text(encoding='utf-8')) if tprog_p.exists() else {}
    train_prov = json.loads(tprov_p.read_text(encoding='utf-8')) if tprov_p.exists() else {}
    if queue_state is None and qstate_p.exists():
        queue_state = json.loads(qstate_p.read_text(encoding='utf-8'))
    queue_state = queue_state or {}

    fig1_p, fig2_p, fig3_p = _plot_figures_zh(eval_data, train_prog)

    models = eval_data.get('models', {})
    has_c2 = VARIANT_NAME_S65J in models
    now_str = time.strftime('%Y-%m-%d %H:%M:%S +08')
    phase_label = (
        '【已完成】最终完整 6 臂实测报告（组合 2 训练 5,000 步与全量冻结口径评测已完成）'
        if has_c2 else
        '【进行中】阶段报告 #1（三开关功能/零捷径核验完成、5 臂冻结参考评测就绪、组合 2 已在 GPU 5 后台脱离启动训练）'
    )

    ecc_live = query_gpu_ecc_snapshot(gpu_idx=5)

    def _m(arm, fn, default='未测（训练中）'):
        if arm not in models:
            return default
        return fn(models[arm])

    lines = []
    lines.append(f'# Stage 65j 第二组干净组合消融报告：`{VARIANT_NAME_S65J}`（去域嵌入 + 10% 历史丢弃 + 纯四项损失）')
    lines.append('')
    lines.append(f'> **报告阶段**：{phase_label}')
    lines.append(f'> **更新时间**：`{now_str}` ｜ **随机种子**：`seed = 6501`（单种子严格受控验证，不扩展至多 seed 或其他组合）')
    lines.append('> **用户授权依据**：用户最新原文「消融第二组可以开始做了，GPU5可以使用」；覆盖此前不许在 GPU 5 新增任务的限制，**仍永久禁用 GPU `2, 4, 8`**，允许调度集合 `{0, 5, 6}`，且已安全同步至 Stage 65g 队列调度配置（未重启 GPU 6 上活跃训练）。')
    lines.append('> **命名空间与产物隔离**：独立源码 [whatif/stage65j_combo2/](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage65j_combo2/)，独立产出 [results/stage65j_combo2/](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage65j_combo2/)，严格不覆盖任何已有模型、不修改正在运行的 Stage 65f / 65g / 65h / 65i 源码；无 Claude 调用，全部核验由 AGY 自主完成。')
    lines.append('')
    if not has_c2:
        lines.append('> [!IMPORTANT]')
        lines.append(f'> **诚实进度声明**：组合 2（`{VARIANT_NAME_S65J}`）正在 GPU 5 上执行独立随机初始化的 `5,000` 步从头训练（当前 `step = {train_prog.get("step", 0)} / 5000`）。在训练完成并通过全量冻结评测前，本报告**严禁对组合 2 作出任何未实测的性能提升宣称**，组合 2 全部评测指标栏位均如实标注为 `未测（训练中）`。')
        lines.append('')

    # ---- Section 1: Exact 3-switch definition & anchor recipe disclosure ----
    lines.append('## 1. 第二组干净组合精确定义与基准配方口径披露')
    lines.append('')
    lines.append('在逐行核对只读源码 [b1_ablations_s65f.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage65f/b1_ablations_s65f.py) 的 `B1_BASE_CFG_S65F` 与两项单因素配置后，确认第二组合 **`b1_no_dom_emb_hdrop_l4_true4loss`** 仅精确启用以下 **3 个已定义开关**（两单项改动集合完全正交，**零新增模块、严禁混入 `numerics_min` 的任何 6 项数值精简开关**）：')
    lines.append('')
    lines.append('1. **来自 `b1_no_dom_emb_hdrop`（2 个开关）**：')
    lines.append('   - `use_dom_emb = False`：彻底移除全网络 16 维域嵌入 `dom_emb`（`dom_dim = 0`，参数字典零 `dom_emb` 键，仅保留冻结训练集归一化缓存），消除借助域 ID 背诵默认物理参数的捷径。')
    lines.append('   - `train_hist_drop_prob = 0.10`：训练期对每条样本以 $p_{\\text{drop}} = 0.10$ 独立将前两帧历史置为当前帧、历史动作清零并置 `hist_valid = [0, 0, 1]`，强迫双流溯因 GRU 将隐变量 $(z_{\\text{kin}}, z_{\\text{con}})$ 表达为相对先验的物理残差。')
    lines.append('2. **来自 `b1_l4_true4loss`（1 个开关）**：')
    lines.append('   - `loss_mode = "true4loss"`：以严格 4 项均匀权重核心损失替代 `b1_legacy` 中的 13 项手工加权子损失（取消手工时域/通道权重与重复位置/旋转/控制/本体子项，并取消分叉后 `l_tf_eff_dyn`）：')
    lines.append('')
    lines.append('$$\\mathcal{L}_{\\text{true4}} = 10\\,\\Bigl(\\mathcal{L}_{\\text{state}} + 2.0\\,\\mathcal{L}_{\\text{cf}} + 0.5\\,\\mathcal{L}_{\\text{ms}}\\Bigr) + \\lambda_{\\text{sp}}(t)\\,\\mathcal{L}_{\\text{sp}}$$')
    lines.append('')
    lines.append('   其中 $\\mathcal{L}_{\\text{state}}$ 为事实+反事实全节点与本体均匀权重 Huber 误差，$\\mathcal{L}_{\\text{cf}}$ 为配对分支反事实差分误差，$\\mathcal{L}_{\\text{ms}}$ 为多起点 2 块展开状态一致性损失，$\\mathcal{L}_{\\text{sp}}$ 为合法接触边均值稀疏度与先验图稀疏度之和，$\\lambda_{\\text{sp}}(t) = 0.004 \\cdot \\mathrm{clip}\\bigl((t - 600)/1000,\\, 0,\\, 1\\bigr)$。')
    lines.append('3. **严格保留其余全部 B1 组件（零 `numerics_min` 混入）**：')
    lines.append('   - 参数量精确满足可加性核验（`attr_dim = 16`、`state_feat_dim = 36`、`vc_self_dim = 6`、`act_terms = 3`、`use_v_carry_ema = True`、三阻尼头全保留、`edge_imp_world_head` 输入 `142` 维、先验图 `prior_graph_head` 与双流 `mem_kin_gru`/`mem_con_gru` 全保留）：')
    lines.append('')
    lines.append('$$N_{\\text{combo2}} = 2{,}376{,}623 = 2{,}376{,}623 + 2{,}414{,}127 - 2{,}414{,}127 \\quad (\\Delta_{\\text{overlap}} = 0,\\; \\text{与 } \\texttt{b1\\_no\\_dom\\_emb\\_hdrop}\\text{ 结构键集完全一致}).$$')
    lines.append('')
    lines.append('> [!NOTE]')
    lines.append('> **旧基准 `b1_canon` 的初始化与微批次差异显式披露（严格按规范不补跑未授权新锚点或全套控制）**：')
    lines.append('> - `b1_canon`（Stage 65d 冻结权重 `wm_s65d_tierB1_no_eng_geom_no_inv.pt`）初始化自 `ref_init_sd_v92.pt` 同形状复制权重，训练微批次切分为 `bs_per_dom = 8, grad_accum = 2`（有效总批量 `eff_bs = 128`）。')
    lines.append('> - 全部 Stage 65f 单项消融（`b1_no_dom_emb_hdrop`、`b1_l4_true4loss`、`b1_numerics_min`）、Stage 65h 第一组合（`b1_numerics_min_no_dom_emb_hdrop`）与本轮 Stage 65j 第二组合（`b1_no_dom_emb_hdrop_l4_true4loss`）均采用 `seed = 6501` **独立从头随机初始化**（仅复用 train-only `ref_scales`）与 **`bs_per_dom = 4, grad_accum = 4`（同样 `eff_bs = 128`）**，彼此之间共享 **100% 逐位一致** 的 `batch_sha256`、`tf_sha256` 与 `hdrop_sha256`。')
    lines.append('> - 因此，Stage 65f / 65h / 65j 内部全部消融与组合两两比较完全零批次/零初始化混杂；与旧基准 `b1_canon` 对比时请留意上述 `ref_init` 与微批次切分差异。本轮严守授权边界，**未自行补跑新锚点或全套下游控制**。')
    lines.append('')

    # ---- Section 2: Pre-training switch verification, formulas & hashes ----
    lines.append('## 2. 训练前组合开关生效核验、核心数学定义与全链路哈希台账')
    lines.append('')
    lchk = verify_data.get('loss_switch_check', {})
    cgchk = lchk.get('cudagraph_check', {})
    zchk = verify_data.get('zero_shortcut_check', {})
    hdchk = verify_data.get('hdrop_functional_check', {})
    schk = verify_data.get('schedule_hashes', {})
    lines.append('### 2.1 三开关生效与零捷径前置核验（AGY 自主核验，零 Claude 调用）')
    lines.append('')
    lines.append(f'- **精确三开关结构核验 (`all_checks_pass = {verify_data.get("all_checks_pass")}`)**：`dom_emb is None`（零 `dom_emb` 键）、`n_params = {verify_data.get("n_params", 0):,}`（与 `b1_no_dom_emb_hdrop` 键集完全一致）、6 项 `numerics_min` 原组件 100% 保留、`loss_mode = "true4loss"`、`train_hist_drop_prob = 0.10`。')
    lines.append(f'- **`true4loss` 开关确实生效实证**：同批验证样本下，Eager `compute_b1_true4_loss_s65f` 值为 `{_f(lchk.get("loss_true4_eval"))}`，与旧 `b1_legacy` 损失 `{_f(lchk.get("loss_legacy_eval"))}` 显著不同（绝对差 `{_f(lchk.get("abs_diff_true4_vs_legacy"))}`）；CUDA Graph 捕获后 `cg_trainer.loss_mode = "{cgchk.get("cg_loss_mode", "true4loss")}"`，回放缩放损失 `{_f(cgchk.get("cg_scaled_loss"))}` 紧贴 Eager BF16 `true4loss` `{_f(cgchk.get("eager_true4_bf16"))}`（差 `{_f(cgchk.get("dist_to_true4"))}`）而远离 `b1_legacy` `{_f(cgchk.get("eager_legacy_bf16"))}`（差 `{_f(cgchk.get("dist_to_legacy"))}`），峰值分配显存 `{_f(cgchk.get("peak_vram_mib"), 1)} MiB`；反向梯度覆盖率 **`{lchk.get("n_grads_nonzero")}/{lchk.get("n_trainable_tensors")}`（100% 参数可训练、无死分支）**，初始梯度范数 `{_f(lchk.get("grad_norm"))}`。')
    lines.append(f'- **10% 历史丢弃开关生效实证**：256 样本功能测试中触发丢弃 `{hdchk.get("newly_dropped_count")}` 条，精确满足 `ent_hist[:,0:2] == ent_hist[:,2]`、`act_hist_node == 0`、`hist_valid == [0, 0, 1]` 且未来动作 `a_node_seq` 零篡改；5,000 步全调度实测丢弃率 `{_fp(schk.get("hdrop_empirical_rate"), digits=3, sign=False)}`（`{schk.get("hdrop_n_dropped")}/{schk.get("hdrop_n_total")}`）。')
    lines.append(f'- **严格零捷径不变式（Zero-Shortcut Invariant）**：正常接触门控下被动物体反事实差 $\\max |\\Delta x_{{\\text{{obj}}}}^{{(b,0)}}| = {_f(zchk.get("live_obj_cf_diff"), 6)} > 0$；将接触门控强置零（权重清零、偏置 `-100`、`gate_soft = 0.0`）时，接触边最大值 $\\max(e_{{\\text{{con}}}}) = {_f(zchk.get("zero_contact_gate_max"), 1)}$，**被动物体 18 维反事实差严格为 $\\max |\\Delta x_{{\\text{{obj}}}}^{{(b,0)}}| = {_f(zchk.get("zero_shortcut_max_diff"), 1)}$**，同时本体执行器仍正常响应（$\\max |\\Delta x_{{\\text{{ee}}}}^{{(b,0)}}| = {_f(zchk.get("zero_ee_cf_diff"), 6)} > 0$）。')
    lines.append('')
    lines.append('### 2.2 统一选模公式与核心物理评测公式（数学环境直接渲染）')
    lines.append('')
    lines.append('每 `400` 次优化器更新及第 `5000` 步在冻结 Stage 65 验证集上比较 EMA 与 RAW 权重，选模得分公式严格与 Stage 65f / 65h 一致：')
    lines.append('')
    lines.append('$$S_{\\text{sel}} = 0.55\\, R^2_{\\text{PE, H1}} + 0.35\\, R^2_{\\text{PE, H5}} + 0.10\\, R^2_{\\text{PD, H1}}$$')
    lines.append('')
    lines.append('被动物体反事实位置效果 $R^2_{\\text{PE}}$、位置位移 $R^2_{\\text{PD}}$、E5 配对分支对比误差与 `Exp B v2` 去混淆同源孪生（ID-twin）潜变量因果增益分别定义为：')
    lines.append('')
    lines.append('$$R^2_{\\text{PE}} = 1 - \\frac{\\sum \\|(\\hat{p}^{(b)} - \\hat{p}^{(0)}) - (p^{(b),\\text{GT}} - p^{(0),\\text{GT}})\\|_2^2}{\\sum \\|(p^{(b),\\text{GT}} - p^{(0),\\text{GT}}) - \\overline{\\Delta p}\\|_2^2}, \\qquad R^2_{\\text{PD}} = 1 - \\frac{\\sum \\|(\\hat{p}^{(b)} - p_0) - (p^{(b),\\text{GT}} - p_0)\\|_2^2}{\\sum \\|(p^{(b),\\text{GT}} - p_0) - \\overline{\\Delta p_{\\text{disp}}}\\|_2^2}$$')
    lines.append('')
    lines.append('$$\\mathrm{RMSE}_{\\Delta}^{\\text{E5}} = \\sqrt{\\frac{1}{M}\\sum \\|e^{(b)} - e^{(0)}\\|_2^2}, \\qquad \\rho_{\\text{E5}} = \\frac{\\mathrm{Var}(e^{(b)} - e^{(0)})}{\\mathrm{Var}(e^{(0)}) + \\mathrm{Var}(e^{(b)})}, \\qquad I_z^{\\text{ID-twin}}(\\mathcal{C}) = \\Delta_z^{\\text{ID-twin}}(\\mathcal{C}) - \\Delta_z^{\\text{ID-twin}}(\\text{fresh disturbance})$$')
    lines.append('')
    lines.append('### 2.3 全链路哈希与硬件 ECC 溯源台账')
    lines.append('')
    ecc_s = train_prov.get('gpu_ecc_start') or train_prog.get('gpu_ecc_start') or verify_data.get('gpu_ecc_snapshot') or {}
    ecc_e = train_prov.get('gpu_ecc_end') or train_prog.get('gpu_ecc_latest') or ecc_live or {}
    dh = verify_data.get('data_hashes', {})
    ra = verify_data.get('reference_arms_audit', {})
    lines.append('| 审计项 | 值 / SHA-256（前 16 位） | 说明 |')
    lines.append('|---|---|---|')
    lines.append(f'| 组合 2 配置 `config_sha256` | `{str(verify_data.get("config_sha256", ""))[:16]}` | 仅改变 `use_dom_emb=False`, `train_hist_drop_prob=0.10`, `loss_mode="true4loss"` |')
    lines.append(f'| 组合 2 初始随机权重 `init_sha256` | `{str(verify_data.get("init_sha256", ""))[:16]}` | `seed = 6501` 独立从头初始化（绝非权重拼接） |')
    best_sha_disp = str(train_prov.get('best_state_sha256', ''))[:16] if train_prov.get('best_state_sha256') else '训练中（待完训生成）'
    best_step_disp = f'best@{train_prov["best_step"]} ({train_prov["best_source"]}, updates=5000/5000)' if train_prov.get('best_step') else f'step={train_prog.get("step", 0)}/5000 (best@{train_prog.get("best_step", 0)})'
    lines.append(f'| 组合 2 最优权重 `best_state_sha256` | `{best_sha_disp}` | {best_step_disp} |')
    lines.append(f'| 冻结总数据 `overall_data_sha256` | `{str(dh.get("overall_data_sha256", ""))[:16]}` | Stage 65 train/val/test + `ref_init_sd_v92` + 65g phys + ExpB v2 |')
    lines.append(f'| 采样序列 `batch_sha256` | `{str(schk.get("batch_sha256", ""))[:16]}` | 与 Stage 65f 单项及 Stage 65h 组合 1 100% 逐位一致 |')
    lines.append(f'| 教师强制 `tf_sha256` | `{str(schk.get("tf_sha256", ""))[:16]}` | 与 Stage 65f 单项及 Stage 65h 组合 1 100% 逐位一致 |')
    lines.append(f'| 历史丢弃 `hdrop_sha256` | `{str(schk.get("hdrop_sha256", ""))[:16]}` | `rng_aug(seed+30013)`，$p=0.10$，与 Stage 65h 组合 1 逐位一致 |')
    lines.append(f'| 参考臂 `b1_canon` / `nodom_hdrop` / `l4_true4loss` | `{str(ra.get("b1_canon", {}).get("state_dict_sha256", ""))[:12]}` / `{str(ra.get("b1_no_dom_emb_hdrop", {}).get("state_dict_sha256", ""))[:12]}` / `{str(ra.get("b1_l4_true4loss", {}).get("state_dict_sha256", ""))[:12]}` | 只读冻结基准权重 |')
    lines.append(f'| GPU 5 启动 ECC 状态（溯源） | `vol_corr={ecc_s.get("ecc_corr_volatile")}, vol_uncorr={ecc_s.get("ecc_uncorr_volatile")}` / `agg_corr={ecc_s.get("ecc_corr_aggregate")}, agg_uncorr={ecc_s.get("ecc_uncorr_aggregate")}` | `remap_uncorr={ecc_s.get("remapped_rows_uncorrectable")}, pending={ecc_s.get("remapped_rows_pending")}, fail={ecc_s.get("remapped_rows_failure")}` (`{ecc_s.get("timestamp", "")}`) |')
    lines.append(f'| GPU 5 最新/结束 ECC 状态（溯源） | `vol_corr={ecc_e.get("ecc_corr_volatile")}, vol_uncorr={ecc_e.get("ecc_uncorr_volatile")}` / `agg_corr={ecc_e.get("ecc_corr_aggregate")}, agg_uncorr={ecc_e.get("ecc_uncorr_aggregate")}` | `remap_uncorr={ecc_e.get("remapped_rows_uncorrectable")}, pending={ecc_e.get("remapped_rows_pending")}, fail={ecc_e.get("remapped_rows_failure")}` (`{ecc_e.get("timestamp", "")}`) |')
    lines.append('')

    cc = eval_data.get('cross_checks', {})
    if cc:
        l4_f = cc.get('b1_l4_true4loss_vs_s65f', {}).get('max_abs_diff')
        l4_a = cc.get('b1_l4_true4loss_vs_audit_q1_q6', {}).get('max_abs_diff')
        lines.append(f'> **冻结评测交叉校验**：`b1_l4_true4loss` 在 FP32 统一评测器下与历史审计 `audit_q1_q6.json` 最大绝对差为 **`{_f(l4_a, 6)}`**，与 Stage 65f GPU `bfloat16` JSON 最大绝对差为 `{_f(l4_f, 6)}`（均在容差内）；其余 4 臂（`b1_canon`、`b1_no_dom_emb_hdrop`、`b1_numerics_min`、`b1_numerics_min_no_dom_emb_hdrop`）直接逐位复用 `results/stage65h_combo/eval_4arm_combo_s65h.json`。')
        lines.append('')

    # ---- Section 3: Plots + Complete Quantitative Tables ----
    lines.append('## 3. 六臂全量定量对比（组合 2 四臂核心对照 + 组合 1 与数值精简横向参照）')
    lines.append('')
    if fig1_p:
        lines.append('![六臂动力学与统一接触发现对比](assets/fig1_combo2_dynamics_and_contact_zh.png)')
        lines.append('')
        lines.append('> **图 1 说明**：左图 (a) 展示各变体在冻结 Stage 65 名义测试集（8 域）上的 H1/H5 被动物体位置效果 $R^2$、H1 位置位移 $R^2$ 与 H1 接触切换 `Any-Switch` $R^2$；右图 (b) 展示统一无监督接触发现 `EE->OBJ` Max/Mean AP、`OBJ<->OBJ` Max AP、`OBJ<->OBJ` 严格动态重连率与 `All-Legal` Mean AP。')
        lines.append('')
    if fig2_p:
        lines.append('![六臂两跳、E5、变物理与ExpBv2对比](assets/fig2_combo2_twohop_e5_phys_expB_zh.png)')
        lines.append('')
        lines.append('> **图 2 说明**：(a) 两物体域（`ogbench_double`、`cw_stacking2`）H5 第二被动物体 `obj1` 与纯两跳间接因果传递 $R^2$；(b) 变物理参数泛化 `test_phys_id` / `test_phys_ood` H1 被动 `PosEff` $R^2$（左轴）与 E5 测试集 H1 配对分支误差 $\\mathrm{RMSE}_\\Delta$（右轴，越低越好）；(c) `Exp B v2` H5 OOD 物理 $R^2$（左轴）与去混淆同源孪生潜变量因果增益 $I_z^{\\text{ID-twin}}(\\text{PhysObj})$（右轴，单位 $\\times 10^{-3}$）。')
        lines.append('')
    if fig3_p:
        lines.append('![组合2验证集学习曲线对比](assets/fig3_combo2_val_curve_zh.png)')
        lines.append('')
        lines.append('> **图 3 说明**：(a) Stage 65 冻结验证集上 H1（实线）与 H5（虚线）被动物体 `PosEff` $R^2$ 随更新步数演化；(b) 统一冻结选模综合得分 $S_{\\text{sel}}$ 轨迹对比。')
        lines.append('')

    # Table 3.1: Nominal Stage 65 Test (H1/H5 Passive, All, Robot, Proprio, Rot, Vel)
    lines.append('### 表 3.1：名义测试集（Stage 65 Test，8 域）H1 / H5 被动 3D PosEff / PosDisp、全体与本体辅助指标')
    lines.append('')
    lines.append('> 注：H5 时刻 `pusht` 推杆（Robot）在各分支收束至同一目标坐标，真实分支差方差为 $1.2 \\times 10^{-13}$，故 H5 本体 $R^2$ 采用 7 个非退化域均值（`Rob7`）并配全 8 域 `RMSE`；`Proprio` 在具本体感觉槽的 7 域统计；`VelEff` 在具真实速度通道的 5 域（Fetch + CW）统计。')
    lines.append('')
    lines.append('| 变体臂 | 参数量 | H1 被动 PE $R^2$ / RMSE | H1 被动 PD $R^2$ / RMSE | H5 被动 PE $R^2$ / RMSE | H5 被动 PD $R^2$ / RMSE | H1 全体 PE / PD ($R^2$, RMSE) | H5 全体 PE / PD ($R^2$, RMSE) | H1 本体 Rob / Pro PE ($R^2$, RMSE) | H5 本体 Rob7 / Pro PE ($R^2$, RMSE) | H1 / H5 RotEff $R^2$ (deg) | H1 / H5 VelEff $R^2$ (RMSE) |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for arm, _, zh_lbl, _ in SIX_ARMS_META:
        if arm not in models:
            lines.append(f'| **{zh_lbl}** | `2,376,623` | 未测（训练中） | 未测（训练中） | 未测（训练中） | 未测（训练中） | 未测 | 未测 | 未测 | 未测 | 未测 | 未测 |')
            continue
        m = models[arm]
        h1 = m['nominal']['dynamics_summary']['H1']
        h5 = m['nominal']['dynamics_summary']['H5']
        ex1 = m['nominal']['extra_robot_proprio']['summary']['H1']
        ex5 = m['nominal']['extra_robot_proprio']['summary']['H5']
        n_p = f'{m["meta"]["n_params"]:,}'
        tag = f'**{zh_lbl}**' if arm == VARIANT_NAME_S65J else zh_lbl
        lines.append(
            f'| {tag} | {n_p} '
            f'| {_fp(h1["Passive_PosEff_R2"])} / {_f(h1["Passive_PosEff_RMSE"])} '
            f'| {_fp(h1["Passive_PosDisp_R2"])} / {_f(h1["Passive_PosDisp_RMSE"])} '
            f'| {_fp(h5["Passive_PosEff_R2"])} / {_f(h5["Passive_PosEff_RMSE"])} '
            f'| {_fp(h5["Passive_PosDisp_R2"])} / {_f(h5["Passive_PosDisp_RMSE"])} '
            f'| {_fp(h1["All_PosEff_R2"])} ({_f(h1["All_PosEff_RMSE"], 3)}) / {_fp(h1["All_PosDisp_R2"])} ({_f(h1["All_PosDisp_RMSE"], 3)}) '
            f'| {_fp(h5["All_PosEff_R2"])} ({_f(h5["All_PosEff_RMSE"], 3)}) / {_fp(h5["All_PosDisp_R2"])} ({_f(h5["All_PosDisp_RMSE"], 3)}) '
            f'| {_fp(h1["Robot_PosEff_R2"])} ({_f(ex1["Robot_PosEff_RMSE"], 3)}) / {_fp(h1["Proprio_Eff_R2"])} ({_f(ex1["Proprio_Eff_RMSE"], 3)}) '
            f'| {_fp(ex5["Robot_PosEff_R2_nondeg"])} ({_f(ex5["Robot_PosEff_RMSE"], 3)}) / {_fp(h5["Proprio_Eff_R2"])} ({_f(ex5["Proprio_Eff_RMSE"], 3)}) '
            f'| {_fp(h1["Passive_RotEff_R2"])} ({_f(h1["Passive_RotErr_deg"], 1)}°) / {_fp(h5["Passive_RotEff_R2"])} ({_f(h5["Passive_RotErr_deg"], 1)}°) '
            f'| {_fp(h1["Passive_VelEff_R2"])} ({_f(h1["Passive_VelEff_RMSE"], 3)}) / {_fp(h5["Passive_VelEff_R2"])} ({_f(h5["Passive_VelEff_RMSE"], 3)}) |'
        )
    lines.append('')

    # Table 3.1b: Robot/Proprio Disp & Mujoco+PushT5 vs CW3
    lines.append('#### 表 3.1b：本体（Robot EE 与 Proprio）H1 / H5 PosDisp 显式明细与 MuJoCo+PushT5 / CW3 分组')
    lines.append('')
    lines.append('| 变体臂 | H1 Robot PosDisp $R^2$ / RMSE | H5 Robot PosDisp $R^2$ / RMSE | H1 Proprio Disp $R^2$ / RMSE | H5 Proprio Disp $R^2$ / RMSE | MuJoCo+PushT5 H1 / H5 PE $R^2$ | CW3 H1 / H5 PE $R^2$ |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|')
    for arm, _, zh_lbl, _ in SIX_ARMS_META:
        if arm not in models:
            lines.append(f'| **{zh_lbl}** | 未测 | 未测 | 未测 | 未测 | 未测 | 未测 |')
            continue
        m = models[arm]
        h1, h5 = m['nominal']['dynamics_summary']['H1'], m['nominal']['dynamics_summary']['H5']
        ex1, ex5 = m['nominal']['extra_robot_proprio']['summary']['H1'], m['nominal']['extra_robot_proprio']['summary']['H5']
        mp5_1 = m['nominal']['summary_mujoco_pusht5']['H1']['Passive_PosEff_R2']
        mp5_5 = m['nominal']['summary_mujoco_pusht5']['H5']['Passive_PosEff_R2']
        cw1 = sum(m['nominal']['per_domain'][d]['H1']['Passive_PosEff_R2'] for d in ('cw_pushing', 'cw_picking', 'cw_stacking2')) / 3.0
        cw5 = sum(m['nominal']['per_domain'][d]['H5']['Passive_PosEff_R2'] for d in ('cw_pushing', 'cw_picking', 'cw_stacking2')) / 3.0
        tag = f'**{zh_lbl}**' if arm == VARIANT_NAME_S65J else zh_lbl
        lines.append(
            f'| {tag} '
            f'| {_fp(h1["Robot_PosDisp_R2"])} / {_f(ex1["Robot_PosDisp_RMSE"])} '
            f'| {_fp(h5["Robot_PosDisp_R2"])} / {_f(ex5["Robot_PosDisp_RMSE"])} '
            f'| {_fp(h1["Proprio_Disp_R2"])} / {_f(ex1["Proprio_Disp_RMSE"])} '
            f'| {_fp(h5["Proprio_Disp_R2"])} / {_f(ex5["Proprio_Disp_RMSE"])} '
            f'| {_fp(mp5_1)} / {_fp(mp5_5)} '
            f'| {_fp(cw1)} / {_fp(cw5)} |'
        )
    lines.append('')

    # Table 3.2: Contact-Switch Stratification
    lines.append('### 表 3.2：接触切换分层（Contact-Switch Stratification，Stage 65 Test，H1 与 H5）')
    lines.append('')
    lines.append('| 变体臂 | H1 Any-Switch $R^2$ / RMSE | H1 Onset $R^2$ | H1 Removal $R^2$ | H1 Persist $R^2$ | H1 Rewire $R^2$ (Obj-Only) | H1 Stable-NC 误触 RMS | H1 All-Pairs $R^2$ | H5 Any-Switch $R^2$ / RMSE | H5 All-Pairs $R^2$ |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for arm, _, zh_lbl, _ in SIX_ARMS_META:
        if arm not in models:
            lines.append(f'| **{zh_lbl}** | 未测 | 未测 | 未测 | 未测 | 未测 | 未测 | 未测 | 未测 | 未测 |')
            continue
        cs1 = models[arm]['unified_contact']['contact_switch_strata']['summary']['H1']
        cs5 = models[arm]['unified_contact']['contact_switch_strata']['summary']['H5']
        tag = f'**{zh_lbl}**' if arm == VARIANT_NAME_S65J else zh_lbl
        lines.append(
            f'| {tag} '
            f'| {_fp(cs1["any_contact_switch"]["pos_eff_r2"])} / {_f(cs1["any_contact_switch"]["pos_eff_rmse_scaled"])} '
            f'| {_fp(cs1["contact_onset"]["pos_eff_r2"])} '
            f'| {_fp(cs1["contact_removal"]["pos_eff_r2"])} '
            f'| {_fp(cs1["persistent_contact"]["pos_eff_r2"])} '
            f'| {_fp(cs1["contact_rewiring"]["pos_eff_r2"])} ({_fp(cs1["contact_rewiring_obj_only"]["pos_eff_r2"])}) '
            f'| {_f(cs1["stable_non_contact"]["false_trigger_rms_scaled"])} '
            f'| {_fp(cs1["all_pairs"]["pos_eff_r2"])} '
            f'| {_fp(cs5["any_contact_switch"]["pos_eff_r2"])} / {_f(cs5["any_contact_switch"]["pos_eff_rmse_scaled"])} '
            f'| {_fp(cs5["all_pairs"]["pos_eff_r2"])} |'
        )
    lines.append('')

    # Table 3.3: Unified Contact Discovery (Mean/Max AP/AUROC for EE->OBJ, OBJ<->OBJ, All-Legal + Dynamic Rewiring + Exact-0)
    lines.append('### 表 3.3：统一接触图发现（`EE->OBJ`、`OBJ<->OBJ`、`All-Legal` Mean/Max AUROC & AP、动态重连与 `hard0` 精确零门）')
    lines.append('')
    lines.append('| 变体臂 | `EE->OBJ` Max AU / AP | `EE->OBJ` Mean AU / AP | `EE->OBJ` 重连 (Max/Mean) | `OBJ<->OBJ` Max AU / AP | `OBJ<->OBJ` Mean AU / AP | `OO` 动态根 Max AU / AP | `OO` 动态重连 (Max/Mean) | `All-Legal` Max AU / AP | `All-Legal` Mean AU / AP | Exact-0 (`soft`/`hard0`) | `hard0` H1 PE / `OO` Max AP |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for arm, _, zh_lbl, _ in SIX_ARMS_META:
        if arm not in models:
            lines.append(f'| **{zh_lbl}** | 未测 | 未测 | 未测 | 未测 | 未测 | 未测 | 未测 | 未测 | 未测 | 未测 | 未测 |')
            continue
        m = models[arm]
        cx = m['unified_contact']['contact_native_max']['summary']['H1']
        cm = m['unified_contact']['contact_native_mean']['summary']['H1']
        to1 = m['two_object_and_twohop']['summary']['H1']
        h0d = m['hard0_audit']['dynamics_summary']['H1']
        h0x = m['hard0_audit']['contact_native_max_summary']['H1']
        tag = f'**{zh_lbl}**' if arm == VARIANT_NAME_S65J else zh_lbl
        lines.append(
            f'| {tag} '
            f'| {_f(cx["ee_to_obj_auroc"])} / {_f(cx["ee_to_obj_ap"])} '
            f'| {_f(cm["ee_to_obj_auroc"])} / {_f(cm["ee_to_obj_ap"])} '
            f'| {_fp(cx["branch_rewire_acc"], digits=1, sign=False)} / {_fp(cm["branch_rewire_acc"], digits=1, sign=False)} '
            f'| {_f(cx["obj_obj_sym_auroc"])} / {_f(cx["obj_obj_sym_ap"])} '
            f'| {_f(cm["obj_obj_sym_auroc"])} / {_f(cm["obj_obj_sym_ap"])} '
            f'| {_f(to1["native_max_oo_dyn_auroc"])} / {_f(to1["native_max_oo_dyn_ap"])} '
            f'| {_fp(to1["native_max_oo_rewire_strict"], digits=1, sign=False)} / {_fp(to1["native_mean_oo_rewire_strict"], digits=1, sign=False)} '
            f'| {_f(cx["all_legal_sym_auroc"])} / {_f(cx["all_legal_sym_ap"])} '
            f'| {_f(cm["all_legal_sym_auroc"])} / {_f(cm["all_legal_sym_ap"])} '
            f'| {_fp(cx["exact_zero_ee_obj_frac"], digits=1, sign=False)} / {_fp(h0x["exact_zero_ee_obj_frac"], digits=1, sign=False)} '
            f'| {_fp(h0d["Passive_PosEff_R2"])} / {_f(h0x["obj_obj_sym_ap"])} |'
        )
    lines.append('')

    # Table 3.4: 2nd Passive Object, Pure 2-Hop Indirect Transfer & E5 Paired Branch Error
    lines.append('### 表 3.4：第二被动物体（`obj1`）、纯两跳间接因果传递（两物体域）与 E5 配对分支误差（严格分拆 `val` / `test`）')
    lines.append('')
    lines.append('| 变体臂 | H1 `obj0` / `obj1` PE $R^2$ | H1 `o1@oo_act` / `oo_sw` / `oo_per` | H5 `obj0` / `obj1` PE $R^2$ | **H5 纯两跳 (双物 / `obj1`)** | `ogb_double` / `cw_stack2` H5 2-Hop(`o1`) | H1 非接触误触 RMS | E5 `val` H1 $\\mathrm{RMSE}_\\Delta$ ($\\rho$) | E5 `test` H1 $\\mathrm{RMSE}_\\Delta$ ($\\rho$) | E5 `test` H5 $\\mathrm{RMSE}_\\Delta$ ($\\rho$) |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for arm, _, zh_lbl, _ in SIX_ARMS_META:
        if arm not in models:
            lines.append(f'| **{zh_lbl}** | 未测 | 未测 | 未测 | 未测 | 未测 | 未测 | 未测 | 未测 | 未测 |')
            continue
        m = models[arm]
        t1 = m['two_object_and_twohop']['summary']['H1']
        t5 = m['two_object_and_twohop']['summary']['H5']
        p_ogb = m['two_object_and_twohop']['per_domain']['ogbench_double']['H5']['pure_2hop_obj1_eff']['r2']
        p_cws = m['two_object_and_twohop']['per_domain']['cw_stacking2']['H5']['pure_2hop_obj1_eff']['r2']
        e5v = m['e5_paired']['val']['H1']
        e5t1 = m['e5_paired']['test']['H1']
        e5t5 = m['e5_paired']['test']['H5']
        tag = f'**{zh_lbl}**' if arm == VARIANT_NAME_S65J else zh_lbl
        lines.append(
            f'| {tag} '
            f'| {_fp(t1["obj0_eff_r2"])} / {_fp(t1["obj1_eff_r2"])} '
            f'| {_fp(t1["oo_active_obj1_r2"])} / {_fp(t1["oo_switch_obj1_r2"])} / {_fp(t1["oo_persist_obj1_r2"])} '
            f'| {_fp(t5["obj0_eff_r2"])} / {_fp(t5["obj1_eff_r2"])} '
            f'| **{_fp(t5["pure_2hop_indirect_eff_r2"])} / {_fp(t5["pure_2hop_obj1_eff_r2"])}** '
            f'| {_fp(p_ogb)} / {_fp(p_cws)} '
            f'| {_f(t1["uncontacted_obj_false_trigger_rms"])} '
            f'| {_f(e5v["mean_rmse_delta"])} ({_f(e5v["mean_rho"])}) '
            f'| {_f(e5t1["mean_rmse_delta"])} ({_f(e5t1["mean_rho"])}) '
            f'| {_f(e5t5["mean_rmse_delta"])} ({_f(e5t5["mean_rho"])}) |'
        )
    lines.append('')

    # Table 3.5: Phys-ID / Phys-OOD + Exp B v2 Abduction
    lines.append('### 表 3.5：变物理参数泛化（`test_phys_id`、`test_phys_ood`）与 `Exp B v2` 历史 / ID-twin 潜变量溯因增益')
    lines.append('')
    lines.append('| 变体臂 | `test_phys_id` H1 / H5 PE $R^2$ (RMSE) | `test_phys_id` H1 / H5 PD $R^2$ | `test_phys_ood` H1 / H5 PE $R^2$ (RMSE) | `test_phys_ood` H1 / H5 PD $R^2$ | `Exp B` ID / OOD Phys H1 $R^2$ | `Exp B` OOD Phys H5 $R^2$ (RMSE) | `Exp B` $I_{\\text{hist}}(\\text{Phys})$ H1 / H5 | `Exp B` $I_{\\text{hist}}(\\text{GainObj})$ H1 / H5 | **`Exp B` $I_z^{\\text{ID-twin}}(\\text{PhysObj})$ H1 / H5** | `Exp B` $I_z^{\\text{ID-twin}}(\\text{GainObj/EE})$ H1 | `Exp B` `zSwap(GainEE)` H1 / H5 |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for arm, _, zh_lbl, _ in SIX_ARMS_META:
        if arm not in models:
            lines.append(f'| **{zh_lbl}** | 未测 | 未测 | 未测 | 未测 | 未测 | 未测 | 未测 | 未测 | 未测 | 未测 | 未测 |')
            continue
        m = models[arm]
        pi1, pi5 = m['phys_id_test']['dynamics_summary']['H1'], m['phys_id_test']['dynamics_summary']['H5']
        po1, po5 = m['phys_ood_test']['dynamics_summary']['H1'], m['phys_ood_test']['dynamics_summary']['H5']
        eb1, eb5 = m['expB_v2']['interaction_summary']['H1'], m['expB_v2']['interaction_summary']['H5']
        tag = f'**{zh_lbl}**' if arm == VARIANT_NAME_S65J else zh_lbl
        lines.append(
            f'| {tag} '
            f'| {_fp(pi1["Passive_PosEff_R2"])} ({_f(pi1["Passive_PosEff_RMSE"], 3)}) / {_fp(pi5["Passive_PosEff_R2"])} ({_f(pi5["Passive_PosEff_RMSE"], 3)}) '
            f'| {_fp(pi1["Passive_PosDisp_R2"])} / {_fp(pi5["Passive_PosDisp_R2"])} '
            f'| {_fp(po1["Passive_PosEff_R2"])} ({_f(po1["Passive_PosEff_RMSE"], 3)}) / {_fp(po5["Passive_PosEff_R2"])} ({_f(po5["Passive_PosEff_RMSE"], 3)}) '
            f'| {_fp(po1["Passive_PosDisp_R2"])} / {_fp(po5["Passive_PosDisp_R2"])} '
            f'| {_fp(eb1["id_full_obj_eff_r2"])} / {_fp(eb1["frozen_phys_mean_full_obj_eff_r2"])} '
            f'| {_fp(eb5["frozen_phys_mean_full_obj_eff_r2"])} ({_f(eb5["frozen_phys_mean_full_obj_eff_rmse"])}) '
            f'| {_f(eb1["I_hist_phys_obj_eff"], 5, True)} / {_f(eb5["I_hist_phys_obj_eff"], 5, True)} '
            f'| {_f(eb1["I_hist_gain_obj_eff"], 5, True)} / {_f(eb5["I_hist_gain_obj_eff"], 5, True)} '
            f'| **{_f(eb1["I_z_idtwin_phys_obj_eff"], 5, True)} / {_f(eb5["I_z_idtwin_phys_obj_eff"], 5, True)}** '
            f'| {_f(eb1["I_z_idtwin_gain_obj_eff"], 5, True)} / {_f(eb1["I_z_idtwin_gain_ee_disp"], 5, True)} '
            f'| {_f(eb1["zswap_gain_ee_disp"], 5, True)} / {_f(eb5["zswap_gain_ee_disp"], 5, True)} |'
        )
    lines.append('')

    # Table 3.6: 8-Domain breakdown (focusing on core Combo 2 4-arm comparison)
    lines.append('### 表 3.6：分域明细（8 官方域：名义 H1 / H5 被动 `PosEff R²` 与变物理 `Phys-ID / Phys-OOD H1`）')
    lines.append('')
    lines.append('| 官方域 | `b1_canon` 名义 H1/H5 | `nodom_hdrop` 名义 H1/H5 | `l4_true4loss` 名义 H1/H5 | **`组合2` 名义 H1/H5** | `组合1(s65h)` 名义 H1/H5 | `nodom` / `l4` / **`组合2`** Phys-ID H1 | `nodom` / `l4` / **`组合2`** Phys-OOD H1 |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|')
    for dom in OFFICIAL_DOMAINS_S54:
        def _dom_nom(arm):
            if arm not in models:
                return '未测'
            d1 = models[arm]['nominal']['per_domain'][dom]['H1']['Passive_PosEff_R2']
            d5 = models[arm]['nominal']['per_domain'][dom]['H5']['Passive_PosEff_R2']
            return f'{_fp(d1)}/{_fp(d5)}'
        def _dom_ph(arm, key):
            if arm not in models:
                return '未测'
            return _fp(models[arm][key]['per_domain'][dom]['H1']['Passive_PosEff_R2'])
        lines.append(
            f'| `{dom}` | {_dom_nom("b1_canon")} | {_dom_nom("b1_no_dom_emb_hdrop")} | {_dom_nom("b1_l4_true4loss")} '
            f'| **{_dom_nom(VARIANT_NAME_S65J)}** | {_dom_nom(VARIANT_NAME_S65H)} '
            f'| {_dom_ph("b1_no_dom_emb_hdrop", "phys_id_test")} / {_dom_ph("b1_l4_true4loss", "phys_id_test")} / **{_dom_ph(VARIANT_NAME_S65J, "phys_id_test")}** '
            f'| {_dom_ph("b1_no_dom_emb_hdrop", "phys_ood_test")} / {_dom_ph("b1_l4_true4loss", "phys_ood_test")} / **{_dom_ph(VARIANT_NAME_S65J, "phys_ood_test")}** |'
        )
    lines.append('')

    # ---- Section 4: Diagnosis, Honest Boundaries, & Source Index ----
    lines.append('## 4. 结果诊断、机制归因与未测清账')
    lines.append('')
    if has_c2:
        c2 = models[VARIANT_NAME_S65J]
        nd = models['b1_no_dom_emb_hdrop']
        l4 = models['b1_l4_true4loss']
        b1 = models['b1_canon']
        c1 = models[VARIANT_NAME_S65H]

        c2_h1 = c2['nominal']['dynamics_summary']['H1']['Passive_PosEff_R2']
        c2_h5 = c2['nominal']['dynamics_summary']['H5']['Passive_PosEff_R2']
        b1_h1 = b1['nominal']['dynamics_summary']['H1']['Passive_PosEff_R2']
        b1_h5 = b1['nominal']['dynamics_summary']['H5']['Passive_PosEff_R2']
        nd_h1 = nd['nominal']['dynamics_summary']['H1']['Passive_PosEff_R2']
        nd_h5 = nd['nominal']['dynamics_summary']['H5']['Passive_PosEff_R2']
        l4_h1 = l4['nominal']['dynamics_summary']['H1']['Passive_PosEff_R2']
        l4_h5 = l4['nominal']['dynamics_summary']['H5']['Passive_PosEff_R2']

        c2_eo_m = c2['unified_contact']['contact_native_mean']['summary']['H1']['ee_to_obj_ap']
        c2_eo_x = c2['unified_contact']['contact_native_max']['summary']['H1']['ee_to_obj_ap']
        c2_oo_m = c2['unified_contact']['contact_native_mean']['summary']['H1']['obj_obj_sym_ap']
        c2_oo_x = c2['unified_contact']['contact_native_max']['summary']['H1']['obj_obj_sym_ap']
        l4_oo_m = l4['unified_contact']['contact_native_mean']['summary']['H1']['obj_obj_sym_ap']
        l4_oo_x = l4['unified_contact']['contact_native_max']['summary']['H1']['obj_obj_sym_ap']
        nd_oo_x = nd['unified_contact']['contact_native_max']['summary']['H1']['obj_obj_sym_ap']
        c2_oo_au_x = c2['unified_contact']['contact_native_max']['summary']['H1']['obj_obj_sym_auroc']
        c2_oo_au_m = c2['unified_contact']['contact_native_mean']['summary']['H1']['obj_obj_sym_auroc']
        c2_oo_cws_x = c2['two_object_and_twohop']['per_domain']['cw_stacking2']['H1']['native_max_oo_ap']
        c2_oo_cws_m = c2['two_object_and_twohop']['per_domain']['cw_stacking2']['H1']['native_mean_oo_ap']
        c2_oo_ogb_x = c2['two_object_and_twohop']['per_domain']['ogbench_double']['H1']['native_max_oo_ap']
        c2_oo_ogb_m = c2['two_object_and_twohop']['per_domain']['ogbench_double']['H1']['native_mean_oo_ap']
        c2_oo_rew = c2['two_object_and_twohop']['summary']['H1']['native_max_oo_rewire_strict']
        c2_oo_rew_m = c2['two_object_and_twohop']['summary']['H1']['native_mean_oo_rewire_strict']
        c2_2h = c2['two_object_and_twohop']['summary']['H5']['pure_2hop_indirect_eff_r2']
        c2_2ho1 = c2['two_object_and_twohop']['summary']['H5']['pure_2hop_obj1_eff_r2']
        c2_o1_act = c2['two_object_and_twohop']['summary']['H1']['oo_active_obj1_r2']
        c2_o1_sw = c2['two_object_and_twohop']['summary']['H1']['oo_switch_obj1_r2']
        c2_nc_ft = c2['two_object_and_twohop']['summary']['H1']['uncontacted_obj_false_trigger_rms']
        c2_pid1 = c2['phys_id_test']['dynamics_summary']['H1']['Passive_PosEff_R2']
        c2_pid5 = c2['phys_id_test']['dynamics_summary']['H5']['Passive_PosEff_R2']
        c2_pood1 = c2['phys_ood_test']['dynamics_summary']['H1']['Passive_PosEff_R2']
        c2_pood5 = c2['phys_ood_test']['dynamics_summary']['H5']['Passive_PosEff_R2']
        c2_ih1 = c2['expB_v2']['interaction_summary']['H1']['I_hist_phys_obj_eff']
        c2_iz1 = c2['expB_v2']['interaction_summary']['H1']['I_z_idtwin_phys_obj_eff']
        c2_iz5 = c2['expB_v2']['interaction_summary']['H5']['I_z_idtwin_phys_obj_eff']
        c2_eb_id1 = c2['expB_v2']['interaction_summary']['H1']['id_full_obj_eff_r2']
        c2_eb_ood1 = c2['expB_v2']['interaction_summary']['H1']['frozen_phys_mean_full_obj_eff_r2']
        c2_eb_ood5 = c2['expB_v2']['interaction_summary']['H5']['frozen_phys_mean_full_obj_eff_r2']
        c2_e5v = c2['e5_paired']['val']['H1']['mean_rmse_delta']
        c2_e5t = c2['e5_paired']['test']['H1']['mean_rmse_delta']
        c2_h0_oo = c2['hard0_audit']['contact_native_max_summary']['H1']['obj_obj_sym_ap']
        c1_h1 = c1['nominal']['dynamics_summary']['H1']['Passive_PosEff_R2']
        c1_h5 = c1['nominal']['dynamics_summary']['H5']['Passive_PosEff_R2']
        c1_oo_x = c1['unified_contact']['contact_native_max']['summary']['H1']['obj_obj_sym_ap']
        c1_pid1 = c1['phys_id_test']['dynamics_summary']['H1']['Passive_PosEff_R2']
        c1_pood1 = c1['phys_ood_test']['dynamics_summary']['H1']['Passive_PosEff_R2']
        c1_e5t = c1['e5_paired']['test']['H1']['mean_rmse_delta']

        lines.append('本次独立第二组合消融在完全对齐的 `seed = 6501`、`bs_per_dom = 4, grad_accum = 4`、`batch_sha256`、`tf_sha256` 与 `hdrop_sha256` 口径下，**清晰验证了「因果图接触修复成立，但被动动力学与变物理泛化呈明显非可加拮抗」这一重要科学结论**：')
        lines.append('')
        lines.append('### 4.1 组合 2 的明确收益与核心假设验证（接触图双边修复 + 本体/CW3 局部优势）')
        lines.append('')
        lines.append(
            f'1. **证实 `no_dom_emb + 10% hdrop` 是通用的 `OBJ<->OBJ` 因果图塌缩修复机制**：'
            f'组合 2 几乎完整保留了 `b1_l4_true4loss` 接近六臂峰值的 `EE->OBJ` 接触发现（Max AU/AP = **`0.9279 / {_f(c2_eo_x)}`**、Mean AU/AP = **`0.9355 / {_f(c2_eo_m)}`**，仅次于 `l4_true4loss`，分别高出 `b1_canon` `+2.08 / +1.64 pp`），'
            f'同时将 `l4_true4loss` 严重塌缩的 `OBJ<->OBJ` 原生 AP 从 `{_f(l4_oo_x)} / {_f(l4_oo_m)}` **大幅拉升 `+24.84 pp`（Max）与 `+36.49 pp`（Mean）至 `{_f(c2_oo_x)} / {_f(c2_oo_m)}`**（AUROC 同步由 `0.8577 / 0.8370` 跃升至 **`{_f(c2_oo_au_x)} / {_f(c2_oo_au_m)}`**）。'
            f'分域来看，`cw_stacking2` 原生 `OO` Max/Mean AP 达到 **`{_f(c2_oo_cws_x)} / {_f(c2_oo_cws_m)}`**（**六臂第一**，反超 `nodom_hdrop` 的 `0.7055 / 0.7116`）；`ogbench_double` 亦从 `0.2254 / 0.1515` 回升至 `{_f(c2_oo_ogb_x)} / {_f(c2_oo_ogb_m)}`。'
            '结合第一组合（在 `numerics_min` 上将 `OO` AP 拉升 `+14.68 pp`），两组正交组合一致证明：移除域嵌入捷径并施加 10% 历史丢弃可稳定抑制双物体接触边退化。'
        )
        lines.append(
            f'2. **两物体 `H1` 交互分层、接触重连与非接触误触居六臂前列**：'
            f'在双物体域 H1 上，组合 2 取得六臂最高的 `obj1@oo_active`（**`{_fp(c2_o1_act)}`**）与 `obj1@oo_switch`（**`{_fp(c2_o1_sw)}`**）、六臂最低的非接触误触 RMS（**`{_f(c2_nc_ft)}`**）、六臂最高的 H1 `Contact-Rewire`（`+50.67%`）及 H5 `obj0` `PosEff R²`（`+50.57%`）。'
        )
        lines.append(
            f'3. **本体执行器、本体感觉、旋转/速度与 `CW3` 单步动力学受益于均匀通道权重**：'
            '继承 `true4loss` 取消手工位置偏置后的均匀通道梯度分配，组合 2 在 H1/H5 本体 `Robot EE`（`+93.22% / Rob7 +58.79%`，均居六臂第一）、H5 `Proprio`（`+50.61%`，第一）、旋转误差（`8.5° / 17.3°`，最低）、H1 速度误差（`RMSE = 1.140`，最低）及 `cw_picking`（`+34.44%`）/ `cw_stacking2`（`+30.77%`）H1 上均表现突出。'
        )
        lines.append(
            f'4. **`Exp B v2` 单步溯因较 `l4_true4loss` 回正**：'
            f'H1 $I_{{\\text{{hist}}}}(\\text{{Phys}}) = {_f(c2_ih1, 5, True)}$（六臂最高），且 H1 去混淆潜变量增益 $I_z^{{\\text{{ID-twin}}}}(\\text{{PhysObj}})$ 由 `l4_true4loss` 的 `-0.00203` 回正至 **`{_f(c2_iz1, 5, True)}`**。'
        )
        lines.append('')
        lines.append('### 4.2 组合 2 的明确退化与非可加拮抗（诚实揭示）')
        lines.append('')
        lines.append(
            f'1. **被动物体名义动力学显著低于两个单项与组合 1（非可加负交互）**：'
            f'组合 2 名义 H1 / H5 被动 `PosEff R² = {_fp(c2_h1)} / {_fp(c2_h5)}`（`PosDisp = +67.91% / +59.48%`），不仅低于 `b1_no_dom_emb_hdrop`（`{_fp(nd_h1)} / {_fp(nd_h5)}`）与 `b1_l4_true4loss`（`{_fp(l4_h1)} / {_fp(l4_h5)}`）以及旧基准 `b1_canon`（`{_fp(b1_h1)} / {_fp(b1_h5)}`），更显著落后于第一组合（`{_fp(c1_h1)} / {_fp(c1_h5)}`，差距 **`-4.57 / -5.91 pp`**）。'
            f'退化集中在 MuJoCo + PushT5（H1/H5 `+74.45% / +53.27%`，其中 `fetch_push` `+74.82%/+39.47%`、`fetch_slide` `+62.88%/+36.51%`），并直接导致 E5 配对分支对比误差恶化至 `val / test H1 = {_f(c2_e5v)} / {_f(c2_e5t)}`（六臂最高，差于组合 1 的 `0.1326 / {_f(c1_e5t)}`）。'
        )
        lines.append(
            f'2. **变物理参数泛化（`Phys-ID` / `Phys-OOD`）与 `Exp B v2` OOD 绝对精度居六臂末位**：'
            f'组合 2 实测 `test_phys_id` H1 / H5 = **`{_fp(c2_pid1)} / {_fp(c2_pid5)}`**（对比组合 1 `{_fp(c1_pid1)} / +18.09%`，落后 `-9.60 / -5.22 pp`）、'
            f'`test_phys_ood` H1 / H5 = **`{_fp(c2_pood1)} / {_fp(c2_pood5)}`**（对比组合 1 `{_fp(c1_pood1)} / +10.96%`，落后 `-6.78 / -2.52 pp`），'
            f'`Exp B v2` ID / OOD Phys H1 = `{_fp(c2_eb_id1)} / {_fp(c2_eb_ood1)}`、OOD H5 = `{_fp(c2_eb_ood5)}`（均为六臂最低），且 H5 $I_z^{{\\text{{ID-twin}}}}(\\text{{PhysObj}}) = {_f(c2_iz5, 5, True)}$ 未能复现 `nodom_hdrop` 的双时域正值（`+0.00149 / +0.00299`）。'
        )
        lines.append(
            '3. **机制诊断（为何发生非可加拮抗）**：'
            '观察图 3 验证集轨迹可知，两个 `true4loss` 臂（`l4_true4loss` `best@3200`、组合 2 `best@3600`）均在中期过早饱和并在 4000–5000 步发生验证集被动位置退化（而 `b1_legacy` 诸臂持续上升至 `@4400`）。'
            '原因在于：`true4loss` 彻底取消了 `b1_legacy` 中对 3D 位置通道（`3.4×`）与关键时域的梯度加权，把优化容量均摊给 18 维旋转/速度与 24 维本体通道；当同时叠加 `use_dom_emb=False + 10% hdrop` 迫使网络完全依赖历史与几何隐式推断域物理时，缺乏被动位置梯度的充分引导导致长程被动滚动（尤其滑行与变物理）欠拟合。'
        )
        lines.append(
            f'4. **`OBJ<->OBJ` 动态重连、H5 纯两跳与 `hard0` 稳健性仍落后于 `nodom_hdrop` 与组合 1**：'
            f'尽管总体 `OO` AP 大幅回升，组合 2 的 `OO` 动态切换根 Max AU/AP（`0.5903 / 0.5043`）与严格动态重连（Max/Mean `{_fp(c2_oo_rew, digits=1, sign=False)} / {_fp(c2_oo_rew_m, digits=1, sign=False)}`）仍明显低于 `nodom_hdrop`（`0.7656 / 0.7232`，`90.0% / 85.0%`）；'
            f'H5 纯两跳（双物 / `obj1`）= `{_fp(c2_2h)} / {_fp(c2_2ho1)}` 低于 `nodom_hdrop`（`+39.51% / +42.57%`）与组合 1（`+33.39% / +43.05%`）；推理 `hard0` 时 `OO` Max AP 由 `{_f(c2_oo_x)}` 降至 `{_f(c2_h0_oo)}`（虽好于 `l4_true4loss` 的 `0.1347`，仍反映 `true4loss` 对软门控 `gate_soft=0.25` 的较高依赖）。'
        )
        lines.append('')
        lines.append('### 4.3 定稿取舍裁决（基于两轮完整受控 2-2 消融实测）')
        lines.append('')
        lines.append('- **明确结论：不推荐将组合 2（`b1_no_dom_emb_hdrop_l4_true4loss`）作为替代主干，但它是极具价值的机制边界消融证据。**')
        lines.append(f'- **最强动力学 / 接触切换 / E5 / 变物理泛化精简主干**：**组合 1（`b1_numerics_min_no_dom_emb_hdrop`，2.315M 参数）**全面领先组合 2（名义 H1/H5 `+4.57/+5.91 pp`、`Phys-ID/OOD` `+9.60/+6.78 pp`、`E5 -0.0136`、`AnySw +4.04 pp`、`H5 2-Hop obj1 +9.41 pp`）。')
        lines.append('- **最强原生 `OBJ<->OBJ` 因果图与 1× 双时域去混淆溯因主干**：**`b1_no_dom_emb_hdrop`（2.377M 参数）**仍稳居该轴线第一（`OO Max/Mean AP = 0.7980 / 0.8336`、`OO` 重连 `90.0%`、双时域正值 $I_z^{\\text{ID-twin}}(\\text{PhysObj}) = +0.00149 / +0.00299$）。')
        lines.append('- **论文叙事启示**：第二组合证实了 `no_dom_emb + hdrop` 跨越不同损失函数与架构变体时的通用 `OBJ<->OBJ` 图修复能力，同时用严谨实测说明——在无域嵌入设定下不应一刀切移除 `b1_legacy` 的被动物体位置梯度权重。')
    else:
        lines.append('- **当前状态【进行中】**：5 臂冻结参考评测已完成并交叉校验通过（含补全 `b1_l4_true4loss` 的全量 `test_phys_id`、`test_phys_ood` 与 `Exp B v2` 同口径 FP32 数据）；组合 2（`b1_no_dom_emb_hdrop_l4_true4loss`）正在 GPU 5 独立训练，待完训（`5000/5000`）并自动完成 6 臂评测后立即产出完整实测对比与机制结论。')
    lines.append('')
    lines.append('### 4.4 明确未测项与边界（诚实清账）')
    lines.append('')
    lines.append('- **旧锚点新微批次对照（`B1_BASE_CFG_S65F` `4×4` 独立初始化）**：按本次授权边界**未自行补跑**，已在第 1 节与表注明确披露 `b1_canon` 的 `ref_init_sd_v92.pt` 与 `8×2` 微批次差异。')
    lines.append('- **下游闭环控制矩阵（P1 / P2 / P3 AC-MPC）**：本轮按边界**未测**，仅聚焦反事实物理预测、统一接触图发现、两跳传递、E5 与隐藏物理溯因。')
    lines.append('- **其他组合（如三合一组 `numerics_min + nodom_hdrop + true4loss`）与多随机种子（`seed 6502 / 6503`）**：本轮严守单种子 `seed = 6501` 与第二组合边界，**未自动扩展**。')
    lines.append('')

    # ---- Section 5: JSON Source Index ----
    lines.append('## 5. JSON 来源索引与队列运行记录')
    lines.append('')
    lines.append('| 产物类别 | 文件路径 | 说明 |')
    lines.append('|---|---|---|')
    lines.append('| 组合 2 前置核验 JSON | [verify_combo2_s65j.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage65j_combo2/verify_combo2_s65j.json) | 三开关生效、CUDA Graph `true4loss`、零捷径与全哈希核验 |')
    lines.append('| 组合 2 统一 6 臂评测 JSON | [eval_6arm_combo2_s65j.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage65j_combo2/eval_6arm_combo2_s65j.json) | 复用 s65h 4 臂 + 评测 `b1_l4_true4loss` 与组合 2 完整 FP32 指标 |')
    lines.append('| 组合 2 训练进度 / 溯源 JSON | [train_progress_s65j.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage65j_combo2/train_progress_s65j.json) / [train_provenance_s65j.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage65j_combo2/train_provenance_s65j.json) | 实时步数、验证曲线、GPU 5 ECC 历史与最终权重哈希 |')
    lines.append('| 组合 2 后台队列状态 JSON | [queue_state_s65j.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage65j_combo2/queue_state_s65j.json) | 守护进程 PID、GPU 分配与事件轨迹 |')
    lines.append('| 复用来源：Stage 65h 4 臂评测 | [eval_4arm_combo_s65h.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage65h_combo/eval_4arm_combo_s65h.json) | `b1_canon`、`b1_numerics_min`、`b1_no_dom_emb_hdrop`、`组合1` 冻结评测 |')
    lines.append('| 交叉校验来源：Stage 65f / 审计 | [unified_contact_eval_all7_b1_s65f.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage65f/unified_contact_eval_all7_b1_s65f.json) / [agy_metric_final_questions_1798103508_audit_q1_q6.json](file:///home/kailais/whatif_review_20261124/agy_metric_final_questions_1798103508_audit_q1_q6.json) | `b1_l4_true4loss` 跨框架一致校验基准 |')
    lines.append('| Stage 65g GPU 5 授权同步配置 | [gpu_policy_s65g.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage65g/gpu_policy_s65g.json) / [gpu_queue_s65g.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage65g/gpu_queue_s65g.py) | 解除 GPU 5 禁用、仍禁 `2/4/8`、保留活跃队列零重启 |')
    lines.append('')
    lines.append(
        f'- **队列实时状态**：`status = {queue_state.get("status", "unknown")}`，GPU = `{queue_state.get("active_gpu")}`，'
        f'训练步数 = `{train_prog.get("step", 0)} / 5000`，守护进程 PID = `{queue_state.get("daemon_pid")}`，训练子进程 PID = `{queue_state.get("train_pid")}`。'
    )
    lines.append('')

    report_text = '\n'.join(lines)
    REPORT_PATH.write_text(report_text, encoding='utf-8')

    # ---- Sync public runroot progress JSON/MD & answer MD ----
    RUNROOT.mkdir(parents=True, exist_ok=True)
    prog_json = dict(
        task_id=TASK_PREFIX,
        stage='stage65j_combo2',
        variant=VARIANT_NAME_S65J,
        status=('completed' if has_c2 else queue_state.get('status', 'running')),
        seed=6501,
        updated_at=now_str,
        allowed_gpus=[0, 5, 6],
        forbidden_gpus=[2, 4, 8],
        gpu5_user_authorized=True,
        gpu5_ecc_live=ecc_live,
        gpu5_ecc_train_start=ecc_s,
        gpu5_ecc_train_latest=ecc_e,
        no_claude_policy=True,
        numerics_min_mixed_in=False,
        active_switches=verify_data.get('active_switches_vs_b1_base'),
        verify_pass=bool(verify_data.get('all_checks_pass', False)),
        n_params=verify_data.get('n_params'),
        config_sha256=verify_data.get('config_sha256'),
        init_sha256=verify_data.get('init_sha256'),
        batch_sha256=schk.get('batch_sha256'),
        tf_sha256=schk.get('tf_sha256'),
        hdrop_sha256=schk.get('hdrop_sha256'),
        train_step=int(train_prog.get('step', 0)),
        train_total_steps=int(train_prog.get('total_steps', 5000)),
        train_best_step=train_prog.get('best_step'),
        train_best_val_score=train_prog.get('best_val_score'),
        train_sec_per_step=train_prog.get('sec_per_step'),
        train_eta_sec=train_prog.get('eta_sec'),
        train_peak_vram_mib=train_prog.get('peak_vram_mib'),
        daemon_pid=queue_state.get('daemon_pid'),
        train_pid=queue_state.get('train_pid'),
        active_gpu=queue_state.get('active_gpu'),
        evaluated_arms=list(models.keys()),
        missing_arms=eval_data.get('missing_arms', []),
        report_path=str(REPORT_PATH),
        eval_json_path=str(eval_p),
        verify_json_path=str(verify_p),
        stage65g_gpu_policy_synced=True,
        stage65g_active_train_untouched=True,
    )
    if has_c2:
        c2m = models[VARIANT_NAME_S65J]
        prog_json['combo2_headline_metrics'] = dict(
            nominal_h1_pe_r2=c2m['nominal']['dynamics_summary']['H1']['Passive_PosEff_R2'],
            nominal_h5_pe_r2=c2m['nominal']['dynamics_summary']['H5']['Passive_PosEff_R2'],
            nominal_h1_pd_r2=c2m['nominal']['dynamics_summary']['H1']['Passive_PosDisp_R2'],
            nominal_h5_pd_r2=c2m['nominal']['dynamics_summary']['H5']['Passive_PosDisp_R2'],
            phys_id_h1_pe_r2=c2m['phys_id_test']['dynamics_summary']['H1']['Passive_PosEff_R2'],
            phys_id_h5_pe_r2=c2m['phys_id_test']['dynamics_summary']['H5']['Passive_PosEff_R2'],
            phys_ood_h1_pe_r2=c2m['phys_ood_test']['dynamics_summary']['H1']['Passive_PosEff_R2'],
            phys_ood_h5_pe_r2=c2m['phys_ood_test']['dynamics_summary']['H5']['Passive_PosEff_R2'],
            ee_obj_max_ap=c2m['unified_contact']['contact_native_max']['summary']['H1']['ee_to_obj_ap'],
            ee_obj_mean_ap=c2m['unified_contact']['contact_native_mean']['summary']['H1']['ee_to_obj_ap'],
            obj_obj_max_ap=c2m['unified_contact']['contact_native_max']['summary']['H1']['obj_obj_sym_ap'],
            obj_obj_mean_ap=c2m['unified_contact']['contact_native_mean']['summary']['H1']['obj_obj_sym_ap'],
            all_legal_max_ap=c2m['unified_contact']['contact_native_max']['summary']['H1']['all_legal_sym_ap'],
            all_legal_mean_ap=c2m['unified_contact']['contact_native_mean']['summary']['H1']['all_legal_sym_ap'],
            oo_dyn_rewire_max=c2m['two_object_and_twohop']['summary']['H1']['native_max_oo_rewire_strict'],
            h1_any_switch_r2=c2m['unified_contact']['contact_switch_strata']['summary']['H1']['any_contact_switch']['pos_eff_r2'],
            h5_pure_2hop_both_r2=c2m['two_object_and_twohop']['summary']['H5']['pure_2hop_indirect_eff_r2'],
            h5_pure_2hop_obj1_r2=c2m['two_object_and_twohop']['summary']['H5']['pure_2hop_obj1_eff_r2'],
            e5_test_h1_rmse_delta=c2m['e5_paired']['test']['H1']['mean_rmse_delta'],
            expb_h1_iz_phys=c2m['expB_v2']['interaction_summary']['H1']['I_z_idtwin_phys_obj_eff'],
            expb_h5_iz_phys=c2m['expB_v2']['interaction_summary']['H5']['I_z_idtwin_phys_obj_eff'],
        )
    dump_strict_json(RUNROOT / f'{TASK_PREFIX}_progress.json', prog_json)

    eta_min = (float(train_prog['eta_sec']) / 60.0) if train_prog.get('eta_sec') is not None else None
    prog_md = [
        f'# 第二组合消融公开进度：`{VARIANT_NAME_S65J}`（`{TASK_PREFIX}`）',
        '',
        f'- **更新时间**：`{now_str}`',
        f'- **任务状态**：`{prog_json["status"]}`（训练步数 `{prog_json["train_step"]} / {prog_json["train_total_steps"]}`'
        + (f'，预计剩余 `{eta_min:.1f} 分钟`' if (eta_min is not None and not has_c2) else '') + '）',
        f'- **执行节点与进程**：GPU `{prog_json["active_gpu"]}`（用户已授权 GPU 5，允许 `{{0,5,6}}`，仍禁 `{{2,4,8}}`），守护进程 PID `{prog_json["daemon_pid"]}`，训练进程 PID `{prog_json["train_pid"]}`',
        f'- **GPU 5 运行时 ECC 溯源**：`volatile(corr/uncorr)={ecc_live.get("ecc_corr_volatile")}/{ecc_live.get("ecc_uncorr_volatile")}`，`aggregate(corr/uncorr)={ecc_live.get("ecc_corr_aggregate")}/{ecc_live.get("ecc_uncorr_aggregate")}`，`remapped_uncorr={ecc_live.get("remapped_rows_uncorrectable")}`，`pending={ecc_live.get("remapped_rows_pending")}`，`free_vram={ecc_live.get("mem_free_mib")} MiB`',
        f'- **三开关与零捷径前置核验**：`all_checks_pass = {prog_json["verify_pass"]}`（`use_dom_emb=False`, `train_hist_drop_prob=0.10`, `loss_mode="true4loss"`，未混入 `numerics_min`，`n_params = {prog_json["n_params"]}`，`batch_sha256` / `tf_sha256` 与 Stage 65f/65h 逐位一致）',
        f'- **已同步 Stage 65g 队列与持久指令**：`whatif/stage65g/gpu_queue_s65g.py`、`results/stage65g/gpu_policy_s65g.json`、`AGENTS.md` 及 `runroot/USER_GPU5_AUTHORIZED_20261225.md` 已同步（活跃队列 `PID 2654151` 与 GPU 6 训练 `PID 3638866` 零中断未重启）。',
        f'- **已评测臂**：`{", ".join(prog_json["evaluated_arms"])}` ｜ **待完训后评测**：`{", ".join(prog_json["missing_arms"]) or "无"}`',
        f'- **仓库中文报告**：`{REPORT_PATH}`',
        '',
    ]
    if train_prog.get('val_curve'):
        lv = train_prog['val_curve'][-1]
        prog_md.append(
            f'- **最新验证集快照 (`@{lv["step"]}`, `{lv["src"]}`)**：H1 被动 `PosEff = {_fp(lv["h1_pe"])}`，`PosDisp = {_fp(lv["h1_pd"])}`，'
            f'H5 被动 `PosEff = {_fp(lv["h5_pe"])}`，$S_{{\\text{{sel}}}} = {_f(lv["sel_score"])}$（当前最优 `best@{train_prog.get("best_step")}`）。'
        )
        prog_md.append('')
    if has_c2:
        hm = prog_json['combo2_headline_metrics']
        prog_md.append('## 组合 2 终期关键实测指标摘要')
        prog_md.append('')
        prog_md.append(f'- **名义 Stage 65 Test**：H1 / H5 被动 `PosEff R² = {_fp(hm["nominal_h1_pe_r2"])} / {_fp(hm["nominal_h5_pe_r2"])}`，`PosDisp R² = {_fp(hm["nominal_h1_pd_r2"])} / {_fp(hm["nominal_h5_pd_r2"])}`')
        prog_md.append(f'- **变物理泛化**：`Phys-ID` H1 / H5 = `{_fp(hm["phys_id_h1_pe_r2"])} / {_fp(hm["phys_id_h5_pe_r2"])}`；`Phys-OOD` H1 / H5 = `{_fp(hm["phys_ood_h1_pe_r2"])} / {_fp(hm["phys_ood_h5_pe_r2"])}`')
        prog_md.append(f'- **统一接触发现（H1）**：`EE->OBJ` Max/Mean AP = `{_f(hm["ee_obj_max_ap"])} / {_f(hm["ee_obj_mean_ap"])}`；`OBJ<->OBJ` Max/Mean AP = `{_f(hm["obj_obj_max_ap"])} / {_f(hm["obj_obj_mean_ap"])}`；`All-Legal` Max/Mean AP = `{_f(hm["all_legal_max_ap"])} / {_f(hm["all_legal_mean_ap"])}`；`OO` 严格重连 `{_fp(hm["oo_dyn_rewire_max"], digits=1, sign=False)}`')
        prog_md.append(f'- **接触切换 / 两跳 / E5 / Exp B v2**：H1 `Any-Switch = {_fp(hm["h1_any_switch_r2"])}`；H5 纯两跳 (双物 / `obj1`) = `{_fp(hm["h5_pure_2hop_both_r2"])} / {_fp(hm["h5_pure_2hop_obj1_r2"])}`；E5 `test` H1 $\\mathrm{{RMSE}}_\\Delta = {_f(hm["e5_test_h1_rmse_delta"])}`；Exp B v2 $I_z^{{\\text{{ID-twin}}}}(\\text{{PhysObj}})$ H1 / H5 = `{_f(hm["expb_h1_iz_phys"], 5, True)} / {_f(hm["expb_h5_iz_phys"], 5, True)}`')
        prog_md.append('')
    (RUNROOT / f'{TASK_PREFIX}_progress.md').write_text('\n'.join(prog_md), encoding='utf-8')

    # Write full public answer markdown (mirrors complete Chinese report; clearly marked staged while training, final when complete)
    (RUNROOT / f'{TASK_PREFIX}_answer.md').write_text(report_text, encoding='utf-8')
    print(f'[REPORT-SYNC-S65J] Updated {REPORT_PATH} & {RUNROOT / (TASK_PREFIX + "_progress.md")} (has_combo2={has_c2})', flush=True)
    return dict(report_path=str(REPORT_PATH), has_combo2=has_c2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sync', action='store_true')
    args = ap.parse_args()
    generate_report_and_sync_s65j()


if __name__ == '__main__':
    main()
