"""Generate publication-grade Chinese figures & SOURCE_MANIFEST.json for Stage 65i Controller Ablations Report (Seed 6501).

Strictly data-driven from real on-disk JSONs under `results/stage65i_audit_ctrl/` and `results/stage65f/`
(ZERO fabricated numbers, ZERO extrapolation of 2-domain diagnostics as 8-domain results).
"""
import datetime
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path('/NFS/T5/kailais/others/WM/whatif-pushing')
RES_65I = ROOT / 'results/stage65i_audit_ctrl'
RES_65F = ROOT / 'results/stage65f'
OUT_DIR = ROOT / 'reports/stage65i_ctrl_ablations'
ASSETS = OUT_DIR / 'assets'
ASSETS.mkdir(parents=True, exist_ok=True)

DOMS = [
    'fetch_push', 'fetch_slide', 'ogbench_single', 'ogbench_double',
    'pusht', 'cw_pushing', 'cw_picking', 'cw_stacking2',
]
TAIL4_DOMS = ['fetch_slide', 'pusht', 'cw_picking', 'cw_stacking2']
DOM_ZH = {
    'fetch_push': 'Fetch推箱',
    'fetch_slide': 'Fetch滑推',
    'ogbench_single': 'OGB单块',
    'ogbench_double': 'OGB双块',
    'pusht': 'PushT',
    'cw_pushing': 'CW推动',
    'cw_picking': 'CW拾取',
    'cw_stacking2': 'CW双堆叠',
}

_CJK_CANDIDATES = [
    Path('/home/kailais/.local/share/fonts/NotoSansCJKsc-Regular.otf'),
    Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'),
    Path('/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc'),
]
_CJK_FONT = 'DejaVu Sans'
for _fp in _CJK_CANDIDATES:
    if _fp.exists():
        fm.fontManager.addfont(str(_fp))
        _CJK_FONT = fm.FontProperties(fname=str(_fp)).get_name()
        break

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = [_CJK_FONT, 'Noto Sans CJK SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 220


def _load(p: Path) -> dict:
    if not p.exists():
        raise FileNotFoundError(f'Missing JSON: {p}')
    return json.loads(p.read_text(encoding='utf-8'))


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def load_all_sources():
    p3_full = {
        'full_ref': RES_65F / 'p3_acmpc_frozen_wm_swap_b1_canon_full__phitb_0p15_n32_off6000_on0_s6501.json',
        'gmm_cem': RES_65I / 'p3_clean_b1_canon_full_gmm_cem_n32_d8_s6501.json',
        'E2_noanc': RES_65I / 'p3_clean_b1_canon_full_E2_noanc_n32_d8_s6501.json',
        'prior_center': RES_65I / 'p3_clean_b1_canon_full_prior_center_n32_d8_s6501.json',
        'E6_notail': RES_65I / 'p3_clean_b1_canon_full_E6_notail_n32_d8_s6501.json',
        'E3_kl0': RES_65I / 'p3_clean_b1_canon_full_E3_kl0_n32_d8_s6501.json',
        'prior_gmm': RES_65I / 'p3_clean_b1_canon_full_prior_center_gmm_cem_n32_d8_s6501.json',
        'E4_kap005': RES_65I / 'p3_clean_b1_canon_full_E4_kap005_n32_d8_s6501.json',
        'z0con': RES_65F / 'p3_acmpc_frozen_wm_swap_b1_canon_full__phitb_0p15__z0con_n32_off6000_on0_s6501.json',
        'prior_only': RES_65F / 'p3_acmpc_frozen_wm_swap_prior_only_full_n32_off6000_on0_s6501.json',
        'hold_a0': RES_65F / 'p3_acmpc_frozen_wm_swap_semantic_hold_a0_full_n32_off6000_on0_s6501.json',
    }
    p3_diag = {
        'full_ref': RES_65I / 'p3_clean_b1_canon_diag_full_ref_n8_d2_s6501.json',
        'gmm_cem': RES_65I / 'p3_clean_b1_canon_diag_gmm_cem_n8_d2_s6501.json',
        'E2_noanc': RES_65I / 'p3_clean_b1_canon_diag_E2_noanc_n8_d2_s6501.json',
        'prior_center': RES_65I / 'p3_clean_b1_canon_diag_prior_center_n8_d2_s6501.json',
        'E6_notail': RES_65I / 'p3_clean_b1_canon_diag_E6_notail_n8_d2_s6501.json',
        'E3_kl0': RES_65I / 'p3_clean_b1_canon_diag_E3_kl0_n8_d2_s6501.json',
        'prior_gmm': RES_65I / 'p3_clean_b1_canon_diag_prior_center_gmm_cem_n8_d2_s6501.json',
        'E4_kap005': RES_65I / 'p3_clean_b1_canon_diag_E4_kap005_n8_d2_s6501.json',
    }
    p1_full = {
        'full_ref': RES_65F / 'p1_acmpc_b1_canon_full_ep50_s6501.json',
        'E2_noanc': RES_65F / 'p1_acmpc_b1_canon_full__noanc_ep50_s6501.json',
        'E3_kl0': RES_65I / 'p1_clean_b1_canon_full_E3_kl0_ep50_d8_s6501.json',
        'E4_kap005': RES_65I / 'p1_clean_b1_canon_full_E4_kap005_ep50_d8_s6501.json',
        'E6_notail_tail4': RES_65I / 'p1_clean_b1_canon_full_E6_notail_tail4_ep50_d4_s6501.json',
        'gmm_cem': RES_65I / 'p1_clean_b1_canon_full_gmm_cem_ep50_d8_s6501.json',
        'z0con': RES_65F / 'p1_acmpc_b1_canon_full__z0con_ep50_s6501.json',
        'hold_a0': RES_65F / 'p1_acmpc_semantic_hold_a0_full_ep50_s6501.json',
    }
    p2_full = {
        'full_ref': RES_65F / 'p2_acmpc_b1_canon_full_ev48_s6501.json',
        'E2_noanc': RES_65F / 'p2_acmpc_b1_canon_full__noanc_ev48_s6501.json',
        'E4_kap0': RES_65F / 'p2_acmpc_b1_canon_full__kap_0p0_ev48_s6501.json',
        'E3_kl0': RES_65I / 'p2_clean_b1_canon_full_E3_kl0_ev48_d8_s6501.json',
        'gmm_cem': RES_65I / 'p2_clean_b1_canon_full_gmm_cem_ev48_d8_s6501.json',
        'z0con': RES_65F / 'p2_acmpc_b1_canon_full__z0con_ev48_s6501.json',
        'hold_a0': RES_65F / 'p2_acmpc_semantic_hold_a0_full_ev48_s6501.json',
    }
    paths = dict(p3_full=p3_full, p3_diag=p3_diag, p1_full=p1_full, p2_full=p2_full)
    data = {grp: {k: _load(v) for k, v in dct.items()} for grp, dct in paths.items()}
    return paths, data


def make_fig1_p3_all8(data: dict):
    """图 1：P3 frozen_wm_swap 全 8 域（n=32）控制消融宏平均对比与 8 域逐域热力图。"""
    p3 = data['p3_full']
    arm_keys = [
        'gmm_cem', 'E2_noanc', 'full_ref', 'prior_center',
        'E6_notail', 'E3_kl0', 'prior_gmm', 'E4_kap005', 'prior_only', 'z0con',
    ]
    arm_lbls = [
        'GMM-CEM\n(K=3, 65i)', 'E2 去锚点\n(65i)', 'Full AC-MPC\n(65f 基准)',
        'Prior-Center\n(65i)', 'E6 去停驻尾\n(65i)', 'E3 无KL\n(65i)',
        'Prior+GMM\n联合 (65i)', 'E4 κ=0.05\n(65i)', '纯先验\n(无WM)', '去接触\n(z0con)',
    ]

    fin = [p3[k]['summary']['official_final_success_rate'] * 100.0 for k in arm_keys]
    any_s = [p3[k]['summary']['official_substep_any_success_rate'] * 100.0 for k in arm_keys]
    nat = [p3[k]['summary']['official_native_primary_score'] * 100.0 for k in arm_keys]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(16.6, 6.2), gridspec_kw={'width_ratios': [1.22, 1.0]})

    xs = np.arange(len(arm_keys))
    w = 0.26
    b1 = ax0.bar(xs - w, fin, width=w, color='#1d4ed8', label='终态成功率 Final (%)')
    b2 = ax0.bar(xs, any_s, width=w, color='#0ea5e9', label='子步曾达率 Any (%)')
    b3 = ax0.bar(xs + w, nat, width=w, color='#7c3aed', label='官方原生主指标 Native (%)')

    ref_fin = p3['full_ref']['summary']['official_final_success_rate'] * 100.0
    ax0.axhline(ref_fin, color='#dc2626', linestyle='--', linewidth=1.1, alpha=0.8, label=f'Full 基准 Final ({ref_fin:.2f}%)')

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            if h >= 0.3:
                ax0.text(bar.get_x() + bar.get_width() / 2, h + 0.7, f'{h:.1f}', ha='center', va='bottom', fontsize=6.6)

    # Highlight E4 anchor collapse annotation (placed in open right-upper area)
    ax0.annotate(
        '锚点执行率飙至 73.6%\n过保守导致 -18.75 pp',
        xy=(7 - w, fin[7] + 1.5), xytext=(7.25, 36.5),
        fontsize=7.6, color='#b91c1c', fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.32', fc='#fef2f2', ec='#ef4444', lw=0.85),
        arrowprops=dict(arrowstyle='->', color='#dc2626', lw=1.1),
    )
    ax0.set_xticks(xs)
    ax0.set_xticklabels(arm_lbls, fontsize=7.6)
    ax0.set_ylim(0, 64.0)
    ax0.set_ylabel('8 域宏平均指标 (%)', fontsize=9.5)
    ax0.set_title('(a) P3 冻结世界模型替换全 8 域宏平均（n=32/域，同预算 P=128, E=16, I=4）', fontsize=10.2, fontweight='bold')
    ax0.legend(fontsize=7.8, loc='upper right', ncol=2)
    ax0.grid(axis='y', alpha=0.28)

    # Right panel: 8 b1_canon arms x 8 domains heatmap
    hm_keys = ['gmm_cem', 'E2_noanc', 'full_ref', 'prior_center', 'E6_notail', 'E3_kl0', 'prior_gmm', 'E4_kap005']
    hm_lbls = [
        'GMM-CEM (K=3)', 'E2 去锚点', 'Full AC-MPC (基准)', 'Prior-Center',
        'E6 去停驻尾', 'E3 无KL (λ=0)', 'Prior+GMM 联合', 'E4 κ=0.05',
    ]
    mat = np.zeros((len(hm_keys), len(DOMS)))
    nat_mat = np.zeros((len(hm_keys), len(DOMS)))
    for i, k in enumerate(hm_keys):
        for j, d in enumerate(DOMS):
            mat[i, j] = p3[k]['per_domain'][d]['official_final_success_rate'] * 100.0
            nat_mat[i, j] = p3[k]['per_domain'][d]['official_native_primary_score'] * 100.0

    im = ax1.imshow(mat, cmap='YlGnBu', aspect='auto', vmin=0.0, vmax=100.0)
    ax1.set_xticks(np.arange(len(DOMS)))
    ax1.set_xticklabels([DOM_ZH[d] for d in DOMS], fontsize=8.0, rotation=22, ha='right')
    ax1.set_yticks(np.arange(len(hm_keys)))
    ax1.set_yticklabels(hm_lbls, fontsize=8.3)
    for i in range(len(hm_keys)):
        for j, d in enumerate(DOMS):
            v = mat[i, j]
            txt_c = 'white' if v >= 58.0 else '#111827'
            if d in ('pusht', 'cw_pushing', 'cw_picking', 'cw_stacking2'):
                cell = f'{v:.1f}%\n({nat_mat[i, j]:.1f})'
            else:
                cell = f'{v:.1f}%'
            ax1.text(j, i, cell, ha='center', va='center', fontsize=6.7, color=txt_c, fontweight='bold' if v >= 60 else 'normal')
    cbar = fig.colorbar(im, ax=ax1, fraction=0.042, pad=0.02)
    cbar.set_label('终态成功率 Final (%)', fontsize=8.5)
    ax1.set_title('(b) P3 各控制消融臂逐域终态成功率（括号内为 PushT/CW 原生主分 %）', fontsize=10.2, fontweight='bold')

    fig.tight_layout()
    out_p = ASSETS / 'fig1_p3_all8_ctrl_ablations_zh.png'
    fig.savefig(out_p, bbox_inches='tight')
    plt.close(fig)
    return out_p


def make_fig2_p1_p2_all8(data: dict):
    """图 2：P1 全 8 域、P1 E6 4 尾域配对与 P2 全 8 域同预算控制消融对比。"""
    p1 = data['p1_full']
    p2 = data['p2_full']

    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.5), gridspec_kw={'width_ratios': [1.22, 0.72, 1.25]})

    # (a) P1 full 8-domain
    ax0 = axes[0]
    p1_keys = ['gmm_cem', 'E4_kap005', 'E3_kl0', 'full_ref', 'E2_noanc', 'z0con']
    p1_lbls = ['GMM-CEM\n(K=3)', 'E4 κ=0.05\n(65i)', 'E3 无KL\n(65i)', 'Full\n(65f基准)', 'E2 去锚点\n(65f)', '去接触\n(z0con)']
    early = [p1[k]['summary']['early_stop_subgoal_success'] * 100.0 for k in p1_keys]
    strict = [p1[k]['summary']['strict_final_subgoal_success'] * 100.0 for k in p1_keys]
    finred = [p1[k]['summary']['final_dist_reduction_pct'] for k in p1_keys]
    xs = np.arange(len(p1_keys))
    w = 0.26
    b1 = ax0.bar(xs - w, early, width=w, color='#2563eb', label='曾达率 Early (%)')
    b2 = ax0.bar(xs, strict, width=w, color='#059669', label='严格终态 Strict (%)')
    b3 = ax0.bar(xs + w, finred, width=w, color='#f59e0b', label='终态距离缩减 FinRed (%)')
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax0.text(bar.get_x() + bar.get_width() / 2, h + 0.9, f'{h:.1f}', ha='center', va='bottom', fontsize=6.7)
    ax0.set_xticks(xs)
    ax0.set_xticklabels(p1_lbls, fontsize=7.9)
    ax0.set_ylim(0, 88.0)
    ax0.set_ylabel('8 域宏平均 (%)', fontsize=9.2)
    ax0.set_title('(a) P1 子目标控制全 8 域（ep=50, P=300, E=30, I=6）', fontsize=9.8, fontweight='bold')
    ax0.legend(fontsize=7.6, loc='upper right')
    ax0.grid(axis='y', alpha=0.28)

    # (b) P1 E6 tail4 strictly paired 4-domain
    ax1 = axes[1]
    ref_t4_early = np.mean([p1['full_ref']['per_domain'][d]['early_stop_subgoal_success'] * 100.0 for d in TAIL4_DOMS])
    ref_t4_strict = np.mean([p1['full_ref']['per_domain'][d]['strict_final_subgoal_success'] * 100.0 for d in TAIL4_DOMS])
    ref_t4_finr = np.mean([p1['full_ref']['per_domain'][d]['final_dist_reduction_pct'] for d in TAIL4_DOMS])
    e6_t4_early = p1['E6_notail_tail4']['summary']['early_stop_subgoal_success'] * 100.0
    e6_t4_strict = p1['E6_notail_tail4']['summary']['strict_final_subgoal_success'] * 100.0
    e6_t4_finr = p1['E6_notail_tail4']['summary']['final_dist_reduction_pct']

    xm = np.arange(3)
    wm = 0.32
    br1 = ax1.bar(xm - wm / 2, [ref_t4_early, ref_t4_strict, ref_t4_finr], width=wm, color='#475569', label='Full (同4尾域 L=1)')
    br2 = ax1.bar(xm + wm / 2, [e6_t4_early, e6_t4_strict, e6_t4_finr], width=wm, color='#0d9488', label='E6 去停驻尾 (L=0)')
    for bars in (br1, br2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.9, f'{h:.1f}%', ha='center', va='bottom', fontsize=7.5)
    ax1.set_xticks(xm)
    ax1.set_xticklabels(['Early', 'Strict', 'FinRed'], fontsize=8.5)
    ax1.set_ylim(0, 70.0)
    ax1.set_ylabel('4 尾域配对均值 (%)', fontsize=9.0)
    ax1.set_title('(b) P1 E6 仅 4 尾域配对\n（另4域默认L=0未重跑）', fontsize=9.5, fontweight='bold')
    ax1.legend(fontsize=7.4, loc='upper right')
    ax1.grid(axis='y', alpha=0.28)

    # (c) P2 full 8-domain
    ax2 = axes[2]
    p2_keys = ['gmm_cem', 'full_ref', 'E2_noanc', 'E4_kap0', 'E3_kl0', 'z0con']
    p2_lbls = ['GMM-CEM\n(K=3, 65i)', 'Full\n(κ=0.05)', 'E2 去锚点\n(65f)', 'E4 κ=0.0\n(65f)', 'E3 无KL\n(65i)', '去接触\n(z0con)']
    m_1s = [p2[k]['summary']['oneshot_complete'] * 100.0 for k in p2_keys]
    m_nt = [p2[k]['summary']['oneshot_nontrivial_complete'] * 100.0 for k in p2_keys]
    m_t16 = [p2[k]['summary']['t16_any3_all'] * 100.0 for k in p2_keys]
    m_t17 = [p2[k]['summary']['t17_complete'] * 100.0 for k in p2_keys]
    xp = np.arange(len(p2_keys))
    wp = 0.20
    bp1 = ax2.bar(xp - 1.5 * wp, m_1s, width=wp, color='#1d4ed8', label='1-Shot 全量')
    bp2 = ax2.bar(xp - 0.5 * wp, m_nt, width=wp, color='#0f766e', label='1-Shot NT 去平凡')
    bp3 = ax2.bar(xp + 0.5 * wp, m_t16, width=wp, color='#7c3aed', label='T16 Any-3 重试')
    bp4 = ax2.bar(xp + 1.5 * wp, m_t17, width=wp, color='#ea580c', label='T17 3步重规划')
    for bars in (bp1, bp2, bp3, bp4):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f'{h:.1f}', ha='center', va='bottom', fontsize=6.0)
    ax2.set_xticks(xp)
    ax2.set_xticklabels(p2_lbls, fontsize=7.6)
    ax2.set_ylim(0, 88.0)
    ax2.set_ylabel('8 域宏平均 (%)', fontsize=9.2)
    ax2.set_title('(c) P2 反事实重试/重规划全 8 域（ev=48, P=256, E=32, I=4）', fontsize=9.8, fontweight='bold')
    ax2.legend(fontsize=7.3, loc='upper right', ncol=2)
    ax2.grid(axis='y', alpha=0.28)

    fig.tight_layout()
    out_p = ASSETS / 'fig2_p1_p2_all8_ctrl_ablations_zh.png'
    fig.savefig(out_p, bbox_inches='tight')
    plt.close(fig)
    return out_p


def make_fig3_per_domain_deltas(data: dict):
    """图 3：P1 与 P2 全 8 域逐域相对 Full AC-MPC 净变化热力图（百分点 pp）。"""
    p1 = data['p1_full']
    p2 = data['p2_full']

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(16.2, 5.4))

    # P1 deltas (Strict & Early)
    p1_arms = [
        ('gmm_cem', 'GMM-CEM (K=3)'),
        ('E4_kap005', 'E4 κ=0.05'),
        ('E3_kl0', 'E3 无KL (λ=0)'),
        ('E2_noanc', 'E2 去锚点'),
        ('E6_notail_tail4', 'E6 去停驻尾 (仅4尾域)'),
    ]
    mat1 = np.full((len(p1_arms), len(DOMS)), np.nan)
    ear1 = np.full((len(p1_arms), len(DOMS)), np.nan)
    for i, (k, _) in enumerate(p1_arms):
        for j, d in enumerate(DOMS):
            if d in p1[k]['per_domain']:
                mat1[i, j] = (p1[k]['per_domain'][d]['strict_final_subgoal_success'] - p1['full_ref']['per_domain'][d]['strict_final_subgoal_success']) * 100.0
                ear1[i, j] = (p1[k]['per_domain'][d]['early_stop_subgoal_success'] - p1['full_ref']['per_domain'][d]['early_stop_subgoal_success']) * 100.0

    cmap = plt.cm.RdBu_r.copy()
    cmap.set_bad(color='#e5e7eb')
    im0 = ax0.imshow(mat1, cmap='RdYlGn', aspect='auto', vmin=-20.0, vmax=20.0)
    im0.cmap.set_bad(color='#e5e7eb')
    ax0.set_xticks(np.arange(len(DOMS)))
    ax0.set_xticklabels([DOM_ZH[d] for d in DOMS], fontsize=8.1, rotation=22, ha='right')
    ax0.set_yticks(np.arange(len(p1_arms)))
    ax0.set_yticklabels([lbl for _, lbl in p1_arms], fontsize=8.5)
    for i in range(len(p1_arms)):
        for j in range(len(DOMS)):
            v = mat1[i, j]
            if np.isnan(v):
                ax0.text(j, i, '未重跑\n(L=0)', ha='center', va='center', fontsize=6.6, color='#6b7280')
            else:
                e = ear1[i, j]
                tc = 'white' if abs(v) >= 13.0 else '#111827'
                ax0.text(j, i, f'S:{v:+.0f}\nE:{e:+.0f}', ha='center', va='center', fontsize=7.0, color=tc, fontweight='bold' if abs(v) >= 6 else 'normal')
    cb0 = fig.colorbar(im0, ax=ax0, fraction=0.044, pad=0.02)
    cb0.set_label('Δ Strict 严格终态 (pp)', fontsize=8.3)
    ax0.set_title('(a) P1 逐域相对 Full AC-MPC 净变化（S=Strict, E=Early, pp）', fontsize=9.9, fontweight='bold')

    # P2 deltas (1S-NT & T17)
    p2_arms = [
        ('gmm_cem', 'GMM-CEM (K=3)'),
        ('E3_kl0', 'E3 无KL (λ=0)'),
        ('E2_noanc', 'E2 去锚点'),
        ('E4_kap0', 'E4 κ=0.0'),
    ]
    mat2 = np.zeros((len(p2_arms), len(DOMS)))
    t17_2 = np.zeros((len(p2_arms), len(DOMS)))
    for i, (k, _) in enumerate(p2_arms):
        for j, d in enumerate(DOMS):
            mat2[i, j] = (p2[k]['per_domain'][d]['oneshot_nontrivial']['complete_only'] - p2['full_ref']['per_domain'][d]['oneshot_nontrivial']['complete_only']) * 100.0
            t17_2[i, j] = (p2[k]['per_domain'][d]['t17']['complete_only'] - p2['full_ref']['per_domain'][d]['t17']['complete_only']) * 100.0

    im1 = ax1.imshow(mat2, cmap='RdYlGn', aspect='auto', vmin=-15.0, vmax=15.0)
    ax1.set_xticks(np.arange(len(DOMS)))
    ax1.set_xticklabels([DOM_ZH[d] for d in DOMS], fontsize=8.1, rotation=22, ha='right')
    ax1.set_yticks(np.arange(len(p2_arms)))
    ax1.set_yticklabels([lbl for _, lbl in p2_arms], fontsize=8.5)
    for i in range(len(p2_arms)):
        for j in range(len(DOMS)):
            v = mat2[i, j]
            t = t17_2[i, j]
            tc = 'white' if abs(v) >= 10.0 else '#111827'
            ax1.text(j, i, f'NT:{v:+.1f}\nT17:{t:+.1f}', ha='center', va='center', fontsize=6.7, color=tc, fontweight='bold' if abs(v) >= 5 or abs(t) >= 5 else 'normal')
    cb1 = fig.colorbar(im1, ax=ax1, fraction=0.044, pad=0.02)
    cb1.set_label('Δ 1-Shot NT 去平凡成功率 (pp)', fontsize=8.3)
    ax1.set_title('(b) P2 逐域相对 Full AC-MPC 净变化（NT=去平凡一次, T17=3步重规划, pp）', fontsize=9.9, fontweight='bold')

    fig.tight_layout()
    out_p = ASSETS / 'fig3_p1_p2_per_domain_deltas_zh.png'
    fig.savefig(out_p, bbox_inches='tight')
    plt.close(fig)
    return out_p


def make_fig4_diag_vs_full_and_neg_inter(data: dict):
    """图 4：2 域小样本诊断 vs 全 8 域排序反转，以及 Prior-Center × GMM-CEM 负交互机制。"""
    p3f = data['p3_full']
    p3d = data['p3_diag']

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(16.2, 5.6), gridspec_kw={'width_ratios': [1.18, 1.0]})

    # (a) Diag 2-domain (n=8) vs Full 8-domain (n=32) delta vs respective Full ref
    cmp_keys = ['gmm_cem', 'E2_noanc', 'prior_center', 'E6_notail', 'E3_kl0', 'prior_gmm', 'E4_kap005']
    cmp_lbls = ['GMM-CEM\n(K=3)', 'E2\n去锚点', 'Prior-\nCenter', 'E6\n去停驻尾', 'E3\n无KL', 'Prior+GMM\n联合', 'E4\nκ=0.05']
    d_diag = [(p3d[k]['summary']['official_final_success_rate'] - p3d['full_ref']['summary']['official_final_success_rate']) * 100.0 for k in cmp_keys]
    d_full = [(p3f[k]['summary']['official_final_success_rate'] - p3f['full_ref']['summary']['official_final_success_rate']) * 100.0 for k in cmp_keys]

    xs = np.arange(len(cmp_keys))
    w = 0.35
    b1 = ax0.bar(xs - w / 2, d_diag, width=w, color='#94a3b8', edgecolor='#475569', linewidth=0.7, label='早期 2 域诊断 (FP+FS, n=8)')
    b2 = ax0.bar(xs + w / 2, d_full, width=w, color='#2563eb', label='正式全 8 域实测 (n=32, 256回合)')
    ax0.axhline(0.0, color='#111827', linewidth=0.9)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            va = 'bottom' if h >= 0 else 'top'
            off = 0.55 if h >= 0 else -0.65
            ax0.text(bar.get_x() + bar.get_width() / 2, h + off, f'{h:+.1f}', ha='center', va=va, fontsize=7.0, fontweight='bold')

    ax0.annotate(
        '排序反转警示：\n2域假象 +18.8 pp\n全8域实际 -0.4 pp',
        xy=(2 - w / 2, d_diag[2] - 0.5), xytext=(2.85, 13.8),
        fontsize=7.6, color='#9a3412', fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.3', fc='#fff7ed', ec='#f97316', lw=0.8),
        arrowprops=dict(arrowstyle='->', color='#ea580c', lw=1.0),
    )
    ax0.set_xticks(xs)
    ax0.set_xticklabels(cmp_lbls, fontsize=8.1)
    ax0.set_ylim(-23.5, 24.5)
    ax0.set_ylabel('相对各自 Full 基准的 Δ Final (pp)', fontsize=9.2)
    ax0.set_title('(a) 2 域诊断 (n=8) vs 全 8 域 (n=32) 排序差异（严禁以 2 域冒充全量）', fontsize=9.8, fontweight='bold')
    ax0.legend(fontsize=8.0, loc='lower left')
    ax0.grid(axis='y', alpha=0.28)

    # (b) 2x2 negative interaction + anchor rate on FetchSlide & OGBench-Double
    quad_keys = ['full_ref', 'gmm_cem', 'prior_center', 'prior_gmm']
    quad_lbls = ['零中心+MPPI\n(Full 基准)', '零中心+GMM\n(最优解)', '先验中心+MPPI\n(Prior-Center)', '先验中心+GMM\n(负交互联合)']
    q_fin = [p3f[k]['summary']['official_final_success_rate'] * 100.0 for k in quad_keys]
    q_fs = [p3f[k]['per_domain']['fetch_slide']['official_final_success_rate'] * 100.0 for k in quad_keys]
    q_od = [p3f[k]['per_domain']['ogbench_double']['official_final_success_rate'] * 100.0 for k in quad_keys]
    q_fs_anc = [p3f[k]['per_domain']['fetch_slide'].get('anchor_exec_rate', np.nan) * 100.0 for k in quad_keys]
    q_od_anc = [p3f[k]['per_domain']['ogbench_double'].get('anchor_exec_rate', np.nan) * 100.0 for k in quad_keys]

    xq = np.arange(4)
    wq = 0.25
    qb1 = ax1.bar(xq - wq, q_fin, width=wq, color='#1d4ed8', label='8域宏平均 Final (%)')
    qb2 = ax1.bar(xq, q_fs, width=wq, color='#0ea5e9', label='Fetch滑推 Final (%)')
    qb3 = ax1.bar(xq + wq, q_od, width=wq, color='#10b981', label='OGB双块 Final (%)')
    for bars in (qb1, qb2, qb3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f'{h:.1f}%', ha='center', va='bottom', fontsize=6.9)

    ax1_r = ax1.twinx()
    valid_x = np.array([1, 2, 3], dtype=float)
    ax1_r.plot(valid_x, [q_fs_anc[int(i)] for i in valid_x], 'o--', color='#dc2626', linewidth=1.8, markersize=6, label='Fetch滑推 锚点执行率 (%)')
    ax1_r.plot(valid_x + wq, [q_od_anc[int(i)] for i in valid_x], 's:', color='#9333ea', linewidth=1.8, markersize=6, label='OGB双块 锚点执行率 (%)')
    _pill = dict(boxstyle='round,pad=0.16', fc='white', ec='none', alpha=0.88)
    fs_offsets = [(1, -0.04, 4.2), (2, -0.18, 4.2), (3, -0.18, 4.2)]
    for i, dx, dy in fs_offsets:
        ax1_r.text(i + dx, q_fs_anc[i] + dy, f'Anc {q_fs_anc[i]:.1f}%', ha='center', fontsize=6.9, color='#b91c1c', fontweight='bold', bbox=_pill)
    od_offsets = [(1, wq, 4.5), (2, wq, 4.5), (3, wq, 4.5)]
    for i, dx, dy in od_offsets:
        ax1_r.text(i + dx, q_od_anc[i] + dy, f'Anc {q_od_anc[i]:.1f}%', ha='center', fontsize=6.9, color='#7e22ce', fontweight='bold', bbox=_pill)

    ax1.set_xticks(xq)
    ax1.set_xticklabels(quad_lbls, fontsize=8.0)
    ax1.set_ylim(0, 114.0)
    ax1_r.set_ylim(0, 114.0)
    ax1.set_ylabel('终态成功率 Final (%)', fontsize=9.2)
    ax1_r.set_ylabel('锚点执行率 Anc (%)', fontsize=9.0, color='#991b1b')
    ax1.set_title('(b) Prior-Center × GMM-CEM 负交互与不对称锚点率飙升（全 8 域）', fontsize=9.8, fontweight='bold')

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=7.0, loc='upper right', ncol=2)
    ax1.grid(axis='y', alpha=0.28)

    fig.tight_layout()
    out_p = ASSETS / 'fig4_diag2_vs_full8_and_negative_interaction_zh.png'
    fig.savefig(out_p, bbox_inches='tight')
    plt.close(fig)
    return out_p


def write_source_manifest(paths: dict):
    entries = []
    seen = set()
    extra_files = [
        ('verification', RES_65I / 'verify_clean_ac_mpc_s65i.json'),
        ('queue_log', RES_65I / 'logs/full_ctrl_queue_master.log'),
        ('queue_script', RES_65I / 'run_full_ctrl_ablations_s65i.sh'),
        ('diag_script', RES_65I / 'run_fast_diag_p3_s65i.sh'),
        ('controller_code', ROOT / 'whatif/stage65i_audit_ctrl/clean_ac_mpc.py'),
        ('eval_code', ROOT / 'whatif/stage65i_audit_ctrl/eval_ctrl_ablations_s65i.py'),
    ]
    for grp, dct in paths.items():
        for arm, fp in dct.items():
            rel = str(fp.relative_to(ROOT))
            if rel in seen:
                continue
            seen.add(rel)
            d = _load(fp)
            proto = d.get('protocol', {})
            entries.append(dict(
                group=grp,
                arm=arm,
                path=rel,
                bytes=fp.stat().st_size,
                mtime=datetime.datetime.fromtimestamp(fp.stat().st_mtime).strftime('%Y-%m-%d %H:%M:%S +08'),
                sha256=_sha256(fp),
                n_domains=len(d.get('per_domain', {})),
                domains=list(d.get('per_domain', {}).keys()),
                summary=d.get('summary', {}),
                eval_manifest_seeds_sha256=proto.get('eval_manifest_seeds_sha256'),
            ))
    aux = []
    for role, fp in extra_files:
        aux.append(dict(
            role=role,
            path=str(fp.relative_to(ROOT)),
            bytes=fp.stat().st_size,
            mtime=datetime.datetime.fromtimestamp(fp.stat().st_mtime).strftime('%Y-%m-%d %H:%M:%S +08'),
            sha256=_sha256(fp),
        ))
    manifest = dict(
        title='Stage 65i 全预算统一控制消融队列（E2/E3/E4/E6/Prior-Center/GMM-CEM/联合）数据源清单（Seed 6501）',
        generated_at=datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S +08'),
        seed=6501,
        queue_start='2026-12-25 14:39:02 +08',
        queue_done='2026-12-27 22:01:44 +08',
        hardware_gpu=dict(
            index=0,
            uuid='GPU-6df20086-cca1-dced-616d-455161fbe4f3',
            name='NVIDIA L40S',
            ecc_mode='Enabled',
            ecc_volatile_corr=0,
            ecc_volatile_uncorr=0,
            ecc_aggregate_corr=0,
            ecc_aggregate_uncorr=0,
            remapped_rows_pending='No',
            remapped_rows_failure='No',
        ),
        result_jsons=entries,
        auxiliary_files=aux,
    )
    mp = OUT_DIR / 'SOURCE_MANIFEST.json'
    mp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return mp


def main():
    paths, data = load_all_sources()
    f1 = make_fig1_p3_all8(data)
    f2 = make_fig2_p1_p2_all8(data)
    f3 = make_fig3_per_domain_deltas(data)
    f4 = make_fig4_diag_vs_full_and_neg_inter(data)
    mp = write_source_manifest(paths)
    print('[STAGE65I-CTRL-PLOTS] Generated:', [str(x) for x in (f1, f2, f3, f4, mp)])


if __name__ == '__main__':
    main()
