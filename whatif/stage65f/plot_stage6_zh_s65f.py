"""生成 Stage 65f 阶段报告 #6 全中文综合总结图（reports/stages/assets/65f-fig9-final-summary-zh.png）。"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path('/NFS/T5/kailais/others/WM/whatif-pushing')
RES = ROOT / 'results/stage65f'
ASSETS = ROOT / 'reports/stages/assets'
ASSETS.mkdir(parents=True, exist_ok=True)

CJK_FONT_PATH = Path('/home/kailais/.local/share/fonts/NotoSansCJKsc-Regular.otf')
if CJK_FONT_PATH.exists():
    font_manager.fontManager.addfont(str(CJK_FONT_PATH))
    CJK_NAME = font_manager.FontProperties(fname=str(CJK_FONT_PATH)).get_name()
else:
    CJK_NAME = 'DejaVu Sans'

plt.rcParams.update({
    'font.family': CJK_NAME,
    'axes.unicode_minus': False,
    'font.size': 9.2,
    'axes.titlesize': 10.8,
    'axes.labelsize': 9.5,
    'legend.fontsize': 7.8,
    'figure.dpi': 170,
    'axes.spines.top': False,
    'axes.spines.right': False,
})


def fig9_final_summary_zh():
    fig, axes = plt.subplots(1, 2, figsize=(16.4, 6.1), gridspec_kw={'width_ratios': [1.24, 1.06]})

    # 左图：P1 / P2 / P3 三协议统一 AC-MPC 基准与直接因果接触干预总览
    p1_b1 = json.loads((RES / 'p1_acmpc_b1_canon_full_ep50_s6501.json').read_text())['summary']['strict_final_subgoal_success'] * 100
    p1_cf20 = json.loads((RES / 'p1_acmpc_cf_jepa_canon_20k_full_ep50_s6501.json').read_text())['summary']['strict_final_subgoal_success'] * 100
    p1_cf5 = json.loads((RES / 'p1_acmpc_cf_jepa_canon_full_ep50_s6501.json').read_text())['summary']['strict_final_subgoal_success'] * 100
    p1_lewm = json.loads((RES / 'p1_acmpc_lewm_canon_full_ep50_s6501.json').read_text())['summary']['strict_final_subgoal_success'] * 100
    p1_fork = json.loads((RES / 'p1_acmpc_fork_jepa_canon_full_ep50_s6501.json').read_text())['summary']['strict_final_subgoal_success'] * 100
    p1_z0 = json.loads((RES / 'p1_acmpc_b1_canon_full__z0con_ep50_s6501.json').read_text())['summary']['strict_final_subgoal_success'] * 100
    p1_hold = json.loads((RES / 'p1_acmpc_semantic_hold_a0_full_ep50_s6501.json').read_text())['summary']['strict_final_subgoal_success'] * 100

    p2_b1 = json.loads((RES / 'p2_acmpc_b1_canon_full_ev48_s6501.json').read_text())['summary']['oneshot_nontrivial_complete'] * 100
    p2_cf20 = json.loads((RES / 'p2_acmpc_cf_jepa_canon_20k_full_ev48_s6501.json').read_text())['summary']['oneshot_nontrivial_complete'] * 100
    p2_cf5 = json.loads((RES / 'p2_acmpc_cf_jepa_canon_full_ev48_s6501.json').read_text())['summary']['oneshot_nontrivial_complete'] * 100
    p2_lewm = json.loads((RES / 'p2_acmpc_lewm_canon_full_ev48_s6501.json').read_text())['summary']['oneshot_nontrivial_complete'] * 100
    p2_fork = json.loads((RES / 'p2_acmpc_fork_jepa_canon_full_ev48_s6501.json').read_text())['summary']['oneshot_nontrivial_complete'] * 100
    p2_z0 = json.loads((RES / 'p2_acmpc_b1_canon_full__z0con_ev48_s6501.json').read_text())['summary']['oneshot_nontrivial_complete'] * 100
    p2_hold = json.loads((RES / 'p2_acmpc_semantic_hold_a0_full_ev48_s6501.json').read_text())['summary']['oneshot_nontrivial_complete'] * 100

    p3_b1 = 49.71
    p3_cf20 = json.loads((RES / 'p3_acmpc_frozen_wm_swap_cf_jepa_canon_20k_full__phitb_0p15_n32_off6000_on0_s6501.json').read_text())['summary']['official_native_primary_score'] * 100
    p3_cf5 = json.loads((RES / 'p3_acmpc_frozen_wm_swap_cf_jepa_canon_full__phitb_0p15_n32_off6000_on0_s6501.json').read_text())['summary']['official_native_primary_score'] * 100
    p3_lewm = json.loads((RES / 'p3_acmpc_frozen_wm_swap_lewm_canon_full__phitb_0p15_n32_off6000_on0_s6501.json').read_text())['summary']['official_native_primary_score'] * 100
    p3_fork = json.loads((RES / 'p3_acmpc_frozen_wm_swap_fork_jepa_canon_full__phitb_0p15_n32_off6000_on0_s6501.json').read_text())['summary']['official_native_primary_score'] * 100
    p3_z0 = json.loads((RES / 'p3_acmpc_frozen_wm_swap_b1_canon_full__phitb_0p15__z0con_n32_off6000_on0_s6501.json').read_text())['summary']['official_native_primary_score'] * 100
    p3_hold = json.loads((RES / 'p3_acmpc_frozen_wm_swap_semantic_hold_a0_full_n32_off6000_on0_s6501.json').read_text())['summary']['official_native_primary_score'] * 100

    models_ctrl = [
        ('WhatIf-B1 (5k, 1倍预算)', [p1_b1, p2_b1, p3_b1], '#1f77b4'),
        ('CF-JEPA 20k (8倍预算)', [p1_cf20, p2_cf20, p3_cf20], '#ff7f0e'),
        ('CF-JEPA 5k (1倍预算)', [p1_cf5, p2_cf5, p3_cf5], '#ffb347'),
        ('LeWM Canon (5k)', [p1_lewm, p2_lewm, p3_lewm], '#2ca02c'),
        ('Fork-JEPA (Alg. S2)', [p1_fork, p2_fork, p3_fork], '#d62728'),
        ('WhatIf-B1 零接触 (e_con:=0)', [p1_z0, p2_z0, p3_z0], '#8c564b'),
        ('物理制动锚点 (Brake Hold A^0)', [p1_hold, p2_hold, p3_hold], '#7f7f7f'),
    ]
    x = np.arange(3)
    w = 0.115
    for i, (lbl, vals, col) in enumerate(models_ctrl):
        offset = (i - (len(models_ctrl) - 1) / 2.0) * w
        bars = axes[0].bar(x + offset, vals, width=w, color=col, edgecolor='black', linewidth=0.35, label=lbl)
        if i in (0, 1, 5):
            for b_bar, v in zip(bars, vals):
                color_txt = '#0b559f' if i == 0 else ('#b85000' if i == 1 else '#6b3e26')
                axes[0].text(
                    b_bar.get_x() + b_bar.get_width() / 2, v + 1.0, f'{v:.2f}%',
                    ha='center', va='bottom', fontsize=6.6,
                    fontweight=('bold' if i == 0 else 'normal'),
                    color=color_txt,
                )
    axes[0].set_title('统一 AC-MPC 三协议 8 域总览与直接因果接触干预（seed=6501）', pad=54)
    axes[0].set_ylabel('8 域平均主指标得分（%）')
    axes[0].set_ylim(0, 62)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([
        '协议 1（短时域子目标）\n严格终态成功率 Strict',
        '协议 2（反事实回放重试）\n非平凡单步成功率 NT-1S',
        '协议 3（官方长时域零在线）\n原生主指标 Native',
    ], fontsize=8.5)
    axes[0].grid(axis='y', alpha=0.25)
    axes[0].legend(loc='lower center', bbox_to_anchor=(0.5, 1.01), frameon=False, ncol=3, fontsize=7.2, columnspacing=0.9, handletextpad=0.4)

    # 右图：7 个 B1 独立变体与基准对比（H1/H5 R2 + EE->OBJ / OBJ<->OBJ AP）
    merged = json.loads((RES / 'unified_contact_eval_all7_b1_s65f.json').read_text())['models']
    b_rows = [
        ('b1_canon（冻结参考）', 'b1_canon'),
        ('b1_numerics_min（去6项技巧）', 'b1_numerics_min'),
        ('b1_single_gru（单流GRU）', 'b1_single_gru'),
        ('b1_l4_true4loss（真四项无权）', 'b1_l4_true4loss'),
        ('b1_simple_gate（简门无先验）', 'b1_simple_gate_noprior'),
        ('b1_no_dom_emb（去域嵌入）', 'b1_no_dom_emb'),
        ('no_dom+hdrop（+10%丢历史）', 'b1_no_dom_emb_hdrop'),
        ('no_dom+phys_abd（+增益残差）', 'b1_no_dom_emb_phys_abd'),
    ]
    y = np.arange(len(b_rows))
    h = 0.21
    h1_v = [merged[k]['dynamics_summary']['H1']['Passive_PosEff_R2'] * 100 for _, k in b_rows]
    h5_v = [merged[k]['dynamics_summary']['H5']['Passive_PosEff_R2'] * 100 for _, k in b_rows]
    eo_v = [merged[k]['contact_native_mean']['summary']['H1']['ee_to_obj_ap'] * 100 for _, k in b_rows]
    oo_v = [merged[k]['contact_native_max']['summary']['H1']['obj_obj_sym_ap'] * 100 for _, k in b_rows]

    axes[1].barh(y - 1.5 * h, h1_v, height=h, color='#1f77b4', edgecolor='black', linewidth=0.3, label='H1 被动物体位姿 R²（%）')
    axes[1].barh(y - 0.5 * h, h5_v, height=h, color='#ff7f0e', edgecolor='black', linewidth=0.3, label='H5 被动物体位姿 R²（%）')
    axes[1].barh(y + 0.5 * h, eo_v, height=h, color='#2ca02c', edgecolor='black', linewidth=0.3, label='EE->OBJ 均值 AP（×100）')
    axes[1].barh(y + 1.5 * h, oo_v, height=h, color='#9467bd', edgecolor='black', linewidth=0.3, label='OBJ<->OBJ 峰值 AP（×100）')
    axes[1].axvline(h1_v[0], color='#1f77b4', linestyle=':', linewidth=0.9, alpha=0.6)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([r[0] for r in b_rows], fontsize=8.0)
    axes[1].invert_yaxis()
    axes[1].set_xlabel('测试集指标得分（% 或 AP×100）')
    axes[1].set_xlim(0, 92)
    axes[1].set_title('Q1 消融与 Q5 去域嵌入全 7 变体测试集汇总（Stage 65 Test）', pad=54)
    axes[1].grid(axis='x', alpha=0.25)
    axes[1].legend(loc='lower center', bbox_to_anchor=(0.5, 1.04), frameon=False, ncol=2, fontsize=7.4, columnspacing=1.0, handletextpad=0.4)

    plt.tight_layout(rect=[0, 0, 1, 0.98])
    out_p = ASSETS / '65f-fig9-final-summary-zh.png'
    plt.savefig(out_p)
    plt.close(fig)
    print('SAVED', out_p, 'font=', CJK_NAME)


if __name__ == '__main__':
    fig9_final_summary_zh()
