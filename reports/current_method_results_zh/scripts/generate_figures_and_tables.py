#!/usr/bin/env python3
"""从项目真实冻结 JSON（及明确注记的 P3 b1_canon 预 ECC 日志）提取汇总指标，
生成 8 张全中文科学结果图（PNG 300 DPI + PDF 矢量双格式）及完整来源索引 JSON。

严格口径约束：
  - 全部数值直接由仓库结果文件读取，严禁凭空捏造或替换模型归属；
  - 已测均为单种子 seed=6501，严禁绘制虚假多种子置信区间/误差棒；
  - 负 R² 完整展示，绝不截断；
  - P3 严格区分二元官方终态成功率与各域异质连续原生主分，不将覆盖率/分数得分混称成功率。
"""

import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

ROOT = Path('/NFS/T5/kailais/others/WM/whatif-pushing')
OUT_DIR = ROOT / 'reports/current_method_results_zh'
FIG_DIR = OUT_DIR / 'figures'
FIG_DIR.mkdir(parents=True, exist_ok=True)

DOMAINS = [
    'fetch_push', 'fetch_slide', 'ogbench_single', 'ogbench_double',
    'pusht', 'cw_pushing', 'cw_picking', 'cw_stacking2',
]
DOM_ZH = {
    'fetch_push': 'FetchPush\n(推块)',
    'fetch_slide': 'FetchSlide\n(滑盘)',
    'ogbench_single': 'OGB-Single\n(单块)',
    'ogbench_double': 'OGB-Double\n(双块)',
    'pusht': 'PushT\n(T形块)',
    'cw_pushing': 'CW-Push\n(三指推)',
    'cw_picking': 'CW-Pick\n(三指抓)',
    'cw_stacking2': 'CW-Stack2\n(双块堆叠)',
}
DOM_SHORT_ZH = [
    'FetchPush', 'FetchSlide', 'OGB单块', 'OGB双块',
    'PushT', 'CW三指推', 'CW三指抓', 'CW双块堆',
]

# 配置中文字体与矢量 PDF 嵌入式字体（避免中文方块字与负号乱码）
ZH_FONT_PATH = Path('/home/kailais/.local/share/fonts/NotoSansCJKsc-Regular.otf')
if ZH_FONT_PATH.exists():
    font_manager.fontManager.addfont(str(ZH_FONT_PATH))
    ZH_FONT_NAME = font_manager.FontProperties(fname=str(ZH_FONT_PATH)).get_name()
else:
    ZH_FONT_NAME = 'Noto Sans CJK SC'

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': [ZH_FONT_NAME, 'DejaVu Sans'],
    'axes.unicode_minus': False,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'figure.dpi': 160,
    'savefig.dpi': 300,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': False,
    'font.size': 9.2,
    'axes.titlesize': 10.6,
    'axes.labelsize': 9.5,
    'legend.fontsize': 7.8,
})

# 统一配色方案（色盲友好、按方法家族区分）
COL = {
    'b1_canon': '#1b5e9e',
    'b1_hard0': '#4682b4',
    'b1_numerics_min': '#00897b',
    'b1_no_dom_emb_hdrop': '#7b1fa2',
    'b1_combo': '#c2185b',
    'b1_nodom_oldphys_5k': '#2e7d32',
    'b1_no_dom_emb': '#9c27b0',
    'b1_no_dom_emb_phys_abd': '#5e35b1',
    'b1_l4_true4loss': '#0288d1',
    'b1_single_gru': '#00acc1',
    'b1_simple_gate_noprior': '#26a69a',
    'ab_v92_no_inv': '#5c6bc0',
    'spartan': '#d97706',
    'cjepa': '#65a30d',
    'ncii': '#a16207',
    'cf5k': '#ea580c',
    'cf5k_eq6': '#f59e0b',
    'cf20k': '#f97316',
    'cf20k_eq6': '#fbbf24',
    'lewm': '#dc2626',
    'fork': '#881337',
    'z0con': '#64748b',
    'hold': '#94a3b8',
    'prior': '#78716c',
}

SOURCE_FILES_USED = set()


def sha256_short(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()[:16]


def load_json(rel_path: str) -> dict:
    p = ROOT / rel_path
    SOURCE_FILES_USED.add(rel_path)
    return json.loads(p.read_text(encoding='utf-8'))


def parse_p3_b1_pre_ecc_log(rel_path: str) -> dict:
    """解析 2026-12-24 GPU2 ECC 故障前已完成落盘的 5 个非 CW 域 P3 b1_canon 实测日志。"""
    p = ROOT / rel_path
    SOURCE_FILES_USED.add(rel_path)
    txt = p.read_text(encoding='utf-8')
    pat = re.compile(
        r'\[P3-ACMPC frozen b1_canon/full\]\s+(\S+)\s*:\s*'
        r'Fin=\s*([0-9.]+)%\s+Any=\s*([0-9.]+)%\s+Nat=\s*([0-9.]+)%\s+Ret=\s*([+-]?[0-9.]+)'
    )
    out = {}
    for m in pat.finditer(txt):
        dom = m.group(1)
        fin_log = float(m.group(2)) / 100.0
        any_log = float(m.group(3)) / 100.0
        nat_log = float(m.group(4)) / 100.0
        ret_log = float(m.group(5))
        # 二元成功次数在 n=32 下唯一对应 round(fin * 32) / 32
        fin_exact_n = int(round(fin_log * 32))
        any_exact_n = int(round(any_log * 32))
        out[dom] = dict(
            official_final_success_rate_exact=fin_exact_n / 32.0,
            official_final_success_rate_log1d=fin_log,
            official_final_count_n32=fin_exact_n,
            official_substep_any_success_rate_exact=any_exact_n / 32.0,
            official_substep_any_success_rate_log1d=any_log,
            official_native_primary_score_log1d=nat_log,
            official_return_mean_log2d=ret_log,
            provenance='pre_ecc_gpu2_log',
        )
    assert set(out.keys()) == {'fetch_push', 'fetch_slide', 'ogbench_single', 'ogbench_double', 'pusht'}
    return out


def save_fig(fig, stem: str):
    png_p = FIG_DIR / f'{stem}.png'
    pdf_p = FIG_DIR / f'{stem}.pdf'
    fig.savefig(png_p, dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(pdf_p, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'[SAVED] {png_p.relative_to(ROOT)} & {pdf_p.relative_to(ROOT)}')


def extract_all_data() -> dict:
    ub = load_json('results/stage65f/unified_contact_eval_baselines_s65f.json')
    ud = load_json('results/stage65f/unified_contact_eval_delta1_s65f.json')
    uc20 = load_json('results/stage65f/unified_contact_eval_cfjepa20k_s65f.json')
    u7 = load_json('results/stage65f/unified_contact_eval_all7_b1_s65f.json')
    e4 = load_json('results/stage65h_combo/eval_4arm_combo_s65h.json')
    p2s = load_json('results/stage65g/part2_scale_phys_eval_s6501.json')
    eb_f = load_json('results/stage65f/expB_v2_b1_variants_s65f.json')
    eb_e = load_json('results/stage65e/expB_unobserved_physics_v2_n128_s65e.json')
    b1v = load_json('results/stage65f/b1_ablations_verify_s65f.json')
    d5x = load_json('results/stage65g/dataset_5x_audit_s65g.json')
    q65g = load_json('results/stage65g/queue_state_s65g.json')
    ds65 = load_json('results/stage65/dataset_audit_s65.json')

    # 参数量字典
    param_counts = {
        'b1_canon': 2414127,
        'b1_canon_hard0': 2414127,
        'b1_numerics_min_no_dom_emb_hdrop': int(e4['models']['b1_numerics_min_no_dom_emb_hdrop']['meta']['n_params']),
        'b1_nodom_oldphys_5k': 2376623,
        'ab_v92_no_inv': int(ub['meta']['ab_v92_no_inv']['n_params']),
        'spartan_h5fix': int(ub['meta']['spartan_h5fix']['n_params']),
        'cjepa_h5fix': int(ub['meta']['cjepa_h5fix']['n_params']),
        'ncii_h5fix': int(ub['meta']['ncii_h5fix']['n_params']),
        'cf_jepa_canon_5k_prospective': int(ub['meta']['cf_jepa_canon_5k_prospective']['n_params']),
        'cf_jepa_canon_5k_eq6': int(ub['meta']['cf_jepa_canon_5k_eq6']['n_params']),
        'cf_jepa_canon_20k_prospective': int(uc20['meta']['cf_jepa_canon_20k_prospective']['n_params']),
        'cf_jepa_canon_20k_eq6': int(uc20['meta']['cf_jepa_canon_20k_eq6']['n_params']),
        'lewm_canon': int(ub['meta']['lewm_canon']['n_params']),
        'fork_jepa_canon': int(ud['meta']['fork_jepa_canon']['n_params']),
        'fork_jepa_s65d_5k_matched': int(ub['meta']['fork_jepa_s65d_5k_matched']['n_params']),
    }
    for k, d in b1v.get('variants', b1v).items():
        if isinstance(d, dict) and 'n_params' in d:
            param_counts[k] = int(d['n_params'])

    # E5 val calib JSONs (Stage 65f)
    e5_val_s65f = {}
    for k, fn in [
        ('b1_canon', 'results/stage65f/val_calib_b1_canon_s6501.json'),
        ('b1_canon_z0con', 'results/stage65f/val_calib_b1_canon_z0con_s6501.json'),
        ('cf_jepa_5k', 'results/stage65f/val_calib_cf_jepa_canon_s6501.json'),
        ('cf_jepa_20k', 'results/stage65f/val_calib_cf_jepa_canon_20k_s6501.json'),
        ('lewm_canon', 'results/stage65f/val_calib_lewm_canon_s6501.json'),
        ('fork_jepa_canon', 'results/stage65f/val_calib_fork_jepa_canon_s6501.json'),
    ]:
        e5_val_s65f[k] = load_json(fn)['summary']

    # P1 Stage 65f
    p1_s65f = {}
    for k, fn in [
        ('b1_canon_full', 'results/stage65f/p1_acmpc_b1_canon_full_ep50_s6501.json'),
        ('b1_canon_noanc', 'results/stage65f/p1_acmpc_b1_canon_full__noanc_ep50_s6501.json'),
        ('b1_canon_nohist', 'results/stage65f/p1_acmpc_b1_canon_full__nohist_ep50_s6501.json'),
        ('b1_canon_nosh', 'results/stage65f/p1_acmpc_b1_canon_full__nosh_ep50_s6501.json'),
        ('b1_canon_z0con', 'results/stage65f/p1_acmpc_b1_canon_full__z0con_ep50_s6501.json'),
        ('b1_canon_nocwcs', 'results/stage65f/p1_acmpc_b1_canon_full__nocwcs_ep50_s6501.json'),
        ('b1_canon_nocwcs_nodelta', 'results/stage65f/p1_acmpc_b1_canon_full__nocwcs__nodelta_ep50_s6501.json'),
        ('cf_jepa_20k', 'results/stage65f/p1_acmpc_cf_jepa_canon_20k_full_ep50_s6501.json'),
        ('cf_jepa_5k', 'results/stage65f/p1_acmpc_cf_jepa_canon_full_ep50_s6501.json'),
        ('lewm_canon', 'results/stage65f/p1_acmpc_lewm_canon_full_ep50_s6501.json'),
        ('fork_jepa_canon', 'results/stage65f/p1_acmpc_fork_jepa_canon_full_ep50_s6501.json'),
        ('hold_a0', 'results/stage65f/p1_acmpc_semantic_hold_a0_full_ep50_s6501.json'),
    ]:
        p1_s65f[k] = load_json(fn)

    # P1 Stage 65g Part 1 paired
    p1_s65g = {}
    for k, fn in [
        ('b1_phys_term', 'results/stage65g/p1_s65g_b1_canon_phys_term_paired_ep50_s6501.json'),
        ('b1_phys_s65f', 'results/stage65g/p1_s65g_b1_canon_phys_s65f_paired_ep50_s6501.json'),
        ('b1_metric_latent', 'results/stage65g/p1_s65g_b1_canon_metric_latent_term_paired_ep50_s6501.json'),
        ('b1_crl_latent', 'results/stage65g/p1_s65g_b1_canon_crl_latent_term_paired_ep50_s6501.json'),
        ('b1_crl_valw', 'results/stage65g/p1_s65g_b1_canon_crl_latent_valw_paired_ep50_s6501.json'),
        ('lewm_phys_term', 'results/stage65g/p1_s65g_lewm_canon_phys_term_paired_ep50_s6501.json'),
        ('lewm_native_latent', 'results/stage65g/p1_s65g_lewm_canon_native_latent_term_paired_ep50_s6501.json'),
        ('fork_phys_term', 'results/stage65g/p1_s65g_fork_jepa_canon_phys_term_paired_ep50_s6501.json'),
        ('fork_native_latent', 'results/stage65g/p1_s65g_fork_jepa_canon_native_latent_term_paired_ep50_s6501.json'),
    ]:
        p1_s65g[k] = load_json(fn)

    # P2 Stage 65f (all 15 arms)
    p2_s65f = {}
    for k, fn in [
        ('b1_canon_full', 'results/stage65f/p2_acmpc_b1_canon_full_ev48_s6501.json'),
        ('b1_canon_kap0', 'results/stage65f/p2_acmpc_b1_canon_full__kap_0p0_ev48_s6501.json'),
        ('b1_canon_noanc', 'results/stage65f/p2_acmpc_b1_canon_full__noanc_ev48_s6501.json'),
        ('b1_canon_neg_rms', 'results/stage65f/p2_acmpc_b1_canon_full__sc_neg_rms_ev48_s6501.json'),
        ('b1_canon_ret_factual', 'results/stage65f/p2_acmpc_b1_canon_full__ret_factual_ev48_s6501.json'),
        ('b1_canon_ret_shuffled', 'results/stage65f/p2_acmpc_b1_canon_full__ret_shuffled_feedback_ev48_s6501.json'),
        ('b1_canon_b1os', 'results/stage65f/p2_acmpc_b1_canon_full__b1os_ev48_s6501.json'),
        ('b1_canon_z0con', 'results/stage65f/p2_acmpc_b1_canon_full__z0con_ev48_s6501.json'),
        ('cf_jepa_20k_eq6', 'results/stage65f/p2_acmpc_cf_jepa_canon_20k_full_ev48_s6501.json'),
        ('cf_jepa_20k_prosp', 'results/stage65f/p2_acmpc_cf_jepa_canon_20k_full__cf_prospective_ev48_s6501.json'),
        ('cf_jepa_5k_eq6', 'results/stage65f/p2_acmpc_cf_jepa_canon_full_ev48_s6501.json'),
        ('cf_jepa_5k_prosp', 'results/stage65f/p2_acmpc_cf_jepa_canon_full__cf_prospective_ev48_s6501.json'),
        ('lewm_canon', 'results/stage65f/p2_acmpc_lewm_canon_full_ev48_s6501.json'),
        ('fork_jepa_canon', 'results/stage65f/p2_acmpc_fork_jepa_canon_full_ev48_s6501.json'),
        ('hold_a0', 'results/stage65f/p2_acmpc_semantic_hold_a0_full_ev48_s6501.json'),
    ]:
        p2_s65f[k] = load_json(fn)

    # P3 Stage 65f
    p3_s65f = {}
    for k, fn in [
        ('b1_canon_cw3', 'results/stage65f/p3_acmpc_frozen_wm_swap_b1_canon_cw3__phitb_0p15_n32_off6000_on0_s6501.json'),
        ('b1_canon_z0con', 'results/stage65f/p3_acmpc_frozen_wm_swap_b1_canon_full__phitb_0p15__z0con_n32_off6000_on0_s6501.json'),
        ('cf_jepa_20k', 'results/stage65f/p3_acmpc_frozen_wm_swap_cf_jepa_canon_20k_full__phitb_0p15_n32_off6000_on0_s6501.json'),
        ('lewm_canon', 'results/stage65f/p3_acmpc_frozen_wm_swap_lewm_canon_full__phitb_0p15_n32_off6000_on0_s6501.json'),
        ('cf_jepa_5k', 'results/stage65f/p3_acmpc_frozen_wm_swap_cf_jepa_canon_full__phitb_0p15_n32_off6000_on0_s6501.json'),
        ('cf_jepa_5k_no_tb', 'results/stage65f/p3_acmpc_frozen_wm_swap_cf_jepa_canon_full_n32_off6000_on0_s6501.json'),
        ('fork_jepa_canon', 'results/stage65f/p3_acmpc_frozen_wm_swap_fork_jepa_canon_full__phitb_0p15_n32_off6000_on0_s6501.json'),
        ('prior_only', 'results/stage65f/p3_acmpc_frozen_wm_swap_prior_only_full_n32_off6000_on0_s6501.json'),
        ('hold_a0', 'results/stage65f/p3_acmpc_frozen_wm_swap_semantic_hold_a0_full_n32_off6000_on0_s6501.json'),
    ]:
        p3_s65f[k] = load_json(fn)
    p3_b1_pre_ecc = parse_p3_b1_pre_ecc_log('results/stage65f/logs/p3_swap_phitb015_b1_canon_s6501.log')

    return dict(
        ub=ub, ud=ud, uc20=uc20, u7=u7, e4=e4, p2s=p2s,
        eb_f=eb_f, eb_e=eb_e, param_counts=param_counts,
        e5_val_s65f=e5_val_s65f, p1_s65f=p1_s65f, p1_s65g=p1_s65g,
        p2_s65f=p2_s65f, p3_s65f=p3_s65f, p3_b1_pre_ecc=p3_b1_pre_ecc,
        d5x=d5x, q65g=q65g, ds65=ds65,
    )


def get_uc_record(data: dict, key: str) -> dict:
    """统一读取某模型在 Stage 65f / 65h 统一接触与动力学口径下的字典。"""
    if key == 'b1_combo':
        m = data['e4']['models']['b1_numerics_min_no_dom_emb_hdrop']
        return dict(
            has_native_contact_gate=True,
            dynamics_summary=m['nominal']['dynamics_summary'],
            contact_native_max=m['unified_contact']['contact_native_max'],
            contact_native_mean=m['unified_contact']['contact_native_mean'],
            contact_pred_prox=m['unified_contact']['contact_pred_prox'],
            contact_switch_strata=m['unified_contact']['contact_switch_strata'],
            source='stage65h_fp32',
        )
    if key == 'b1_canon_hard0':
        return dict(data['ud']['models']['b1_canon_hard0'], source='stage65f_delta1')
    if key == 'fork_jepa_canon':
        return dict(data['ud']['models']['fork_jepa_canon'], source='stage65f_delta1')
    if key in data['uc20']['models']:
        return dict(data['uc20']['models'][key], source='stage65f_cf20k')
    if key in data['u7']['models'] and key not in ('b1_canon', 'b1_canon_hard0'):
        return dict(data['u7']['models'][key], source='stage65f_all7')
    return dict(data['ub']['models'][key], source='stage65f_baselines')


# =============================================================================
# 图 1：统一接触发现（EE->OBJ Max AP/AUROC 与 OBJ<->OBJ Max AP + 静态/真值距离参考）
# =============================================================================
def plot_fig1_unified_contact(data: dict):
    ref = data['ub']['proximity_reference']['summary']['H1']

    entries = [
        ('b1_canon', '原B1 (b1_canon, 软门)', COL['b1_canon'], 'native', None),
        ('b1_canon_hard0', '原B1 硬零门 (hard0)', COL['b1_hard0'], 'native', '零门38.2%'),
        ('b1_numerics_min', 'B1-数值精简', COL['b1_numerics_min'], 'native', None),
        ('b1_no_dom_emb_hdrop', 'B1-去域+历史丢弃', COL['b1_no_dom_emb_hdrop'], 'native', None),
        ('b1_combo', 'B1-组合版 (s65h)', COL['b1_combo'], 'native', None),
        ('b1_l4_true4loss', 'B1-真4项损失', COL['b1_l4_true4loss'], 'native', None),
        ('b1_simple_gate_noprior', 'B1-简门去先验', COL['b1_simple_gate_noprior'], 'native', '零门39.6%'),
        ('ab_v92_no_inv', 'WhatIf-v9.2 (锚点)', COL['ab_v92_no_inv'], 'native', None),
        ('spartan_h5fix', 'SPARTAN (H5-Fix)', COL['spartan'], 'graph_bl', None),
        ('cjepa_h5fix', 'C-JEPA (H5-Fix)', COL['cjepa'], 'graph_bl', None),
        ('ncii_h5fix', 'NCII (H5-Fix)', COL['ncii'], 'graph_bl', None),
        ('cf_jepa_canon_5k_prospective', 'CF-JEPA 5k (前瞻)*', COL['cf5k'], 'prox', None),
        ('cf_jepa_canon_5k_eq6', 'CF-JEPA 5k (Eq.6事后)*', COL['cf5k_eq6'], 'prox', None),
        ('cf_jepa_canon_20k_prospective', 'CF-JEPA 20k (8×前瞻)*', COL['cf20k'], 'prox', None),
        ('lewm_canon', 'LeWM 5k*', COL['lewm'], 'prox', None),
        ('fork_jepa_canon', 'Fork-JEPA 5k (Alg.S2)*', COL['fork'], 'prox', None),
    ]

    labels = [e[1] for e in entries]
    eo_ap, eo_au, oo_ap, colors, kinds, notes = [], [], [], [], [], []
    for key, _, col, kind, note in entries:
        r = get_uc_record(data, key)
        if r['has_native_contact_gate']:
            s = r['contact_native_max']['summary']['H1']
            eo_ap.append(s['ee_to_obj_ap'])
            eo_au.append(s['ee_to_obj_auroc'])
            oo_ap.append(s['obj_obj_sym_ap'])
        else:
            s = r['contact_pred_prox']['summary']['H1']
            eo_ap.append(s['ee_obj_ap'])
            eo_au.append(s['ee_obj_auroc'])
            oo_ap.append(s['obj_obj_ap'])
        colors.append(col)
        kinds.append(kind)
        notes.append(note)

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 6.4), sharey=True)
    y = np.arange(len(entries))

    panels = [
        (axes[0], eo_ap, 'A. 有向 EE→OBJ 最大门控 AP（8 域）', '平均精确率 AP',
         ref['root_pose_ee_obj_ap'], ref['gt_pose_ee_obj_ap'], (0.0, 0.93)),
        (axes[1], eo_au, 'B. 有向 EE→OBJ 最大门控 AUROC（8 域）', 'AUROC',
         ref['root_pose_ee_obj_auroc'], ref['gt_pose_ee_obj_auroc'], (0.45, 1.03)),
        (axes[2], oo_ap, 'C. 对称 OBJ↔OBJ 最大门控 AP（双物体 2 域）', '平均精确率 AP',
         ref['root_pose_obj_obj_ap'], ref['gt_pose_obj_obj_ap'], (0.0, 0.98)),
    ]

    for ax, vals, title, xlabel, root_ref, gt_ref, xlim in panels:
        for i, (v, col, kind) in enumerate(zip(vals, colors, kinds)):
            hatch = '' if kind == 'native' else ('///' if kind == 'graph_bl' else '...')
            alpha = 0.92 if kind == 'native' else (0.78 if kind == 'graph_bl' else 0.72)
            ax.barh(y[i], v, height=0.68, color=col, alpha=alpha, hatch=hatch,
                    edgecolor='#1e293b', linewidth=0.55)
            txt = f'{v:.3f}'
            if ax is axes[0] and notes[i]:
                txt += f' ({notes[i]})'
            ax.text(v + (xlim[1] - xlim[0]) * 0.012, y[i], txt,
                    va='center', ha='left', fontsize=7.5, color='#111827',
                    fontweight=('bold' if i in (0, 2, 3, 4, 5) else 'normal'))
        ax.axvline(root_ref, color='#475569', linestyle=':', linewidth=1.35, zorder=4)
        ax.axvline(gt_ref, color='#0f172a', linestyle='--', linewidth=1.35, zorder=4)
        ax.axhline(7.5, color='#94a3b8', linestyle='-', linewidth=0.7, alpha=0.6)
        ax.axhline(10.5, color='#94a3b8', linestyle='-', linewidth=0.7, alpha=0.6)
        ax.set_xlim(*xlim)
        ax.set_xlabel(xlabel)
        ax.set_title(title, fontweight='bold', pad=8)
        ax.grid(axis='x', alpha=0.22, linestyle='-')
        # 标注参考线数值（顶部，Panel C 两线较近时左右错开避免碰撞）
        if ax is axes[2]:
            ax.text(root_ref - 0.015, -0.78, f'根位姿\n{root_ref:.3f}', ha='right', va='bottom',
                    fontsize=7.0, color='#475569')
            ax.text(gt_ref + 0.015, -0.78, f'真值位姿\n{gt_ref:.3f}', ha='left', va='bottom',
                    fontsize=7.0, color='#0f172a', fontweight='bold')
        else:
            ax.text(root_ref, -0.78, f'根位姿\n{root_ref:.3f}', ha='center', va='bottom',
                    fontsize=7.0, color='#475569')
            ax.text(gt_ref, -0.78, f'真值位姿\n{gt_ref:.3f}', ha='center', va='bottom',
                    fontsize=7.0, color='#0f172a', fontweight='bold')

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=8.5)
    axes[0].invert_yaxis()
    axes[0].set_ylim(len(entries) - 0.3, -1.55)

    legend_handles = [
        Patch(facecolor='#1b5e9e', edgecolor='#1e293b', label='WhatIf 原生接触门控 (5子步最大值对齐 GT)'),
        Patch(facecolor='#d97706', edgecolor='#1e293b', hatch='///', alpha=0.78, label='图边基线原生门控/注意力 (H5-Fix)'),
        Patch(facecolor='#ea580c', edgecolor='#1e293b', hatch='...', alpha=0.72, label='*无原生接触门：零参数预测位姿邻近度 PredProx'),
        Line2D([0], [0], color='#475569', linestyle=':', linewidth=1.4, label='静态根位姿邻近度参考 (Root Pose Prox)'),
        Line2D([0], [0], color='#0f172a', linestyle='--', linewidth=1.4, label='真值未来位姿邻近度参考 (Oracle GT Pose Prox)'),
    ]
    fig.legend(handles=legend_handles, loc='lower center', ncol=3, frameon=True,
               facecolor='#f8fafc', edgecolor='#cbd5e1', bbox_to_anchor=(0.5, -0.055), fontsize=8.0)
    fig.suptitle('图 1：H1 统一边接触发现对比（Stage 65 冻结 8 域测试集，单种子 seed=6501，无向仿真接触真值 GT）',
                 fontsize=12.0, fontweight='bold', y=1.01)
    fig.tight_layout()
    save_fig(fig, 'fig1_unified_contact_ap_auroc')


# =============================================================================
# 图 2：反事实动作效果 R² 与直接位移 R²（H1 & H5，symlog 完整展示负 R² 绝不截断）
# =============================================================================
def plot_fig2_counterfactual_r2(data: dict):
    entries = [
        ('b1_numerics_min', 'B1-数值精简', COL['b1_numerics_min']),
        ('b1_combo', 'B1-组合版 (s65h)', COL['b1_combo']),
        ('b1_no_dom_emb_hdrop', 'B1-去域+历史丢弃', COL['b1_no_dom_emb_hdrop']),
        ('b1_canon', '原B1 (b1_canon)', COL['b1_canon']),
        ('ab_v92_no_inv', 'WhatIf-v9.2 (锚点)', COL['ab_v92_no_inv']),
        ('spartan_h5fix', 'SPARTAN (H5-Fix)', COL['spartan']),
        ('cjepa_h5fix', 'C-JEPA (H5-Fix)', COL['cjepa']),
        ('ncii_h5fix', 'NCII (H5-Fix)', COL['ncii']),
        ('cf_jepa_canon_5k_prospective', 'CF-JEPA 5k (前瞻)', COL['cf5k']),
        ('cf_jepa_canon_5k_eq6', 'CF-JEPA 5k (Eq.6事后)', COL['cf5k_eq6']),
        ('cf_jepa_canon_20k_prospective', 'CF-JEPA 20k [8×前瞻]', COL['cf20k']),
        ('lewm_canon', 'LeWM 5k', COL['lewm']),
        ('fork_jepa_canon', 'Fork-JEPA 5k (Alg.S2)', COL['fork']),
    ]

    h1_pe, h1_pd, h5_pe, h5_pd, labels, cols = [], [], [], [], [], []
    for k, lbl, col in entries:
        r = get_uc_record(data, k)
        d1, d5 = r['dynamics_summary']['H1'], r['dynamics_summary']['H5']
        h1_pe.append(d1['Passive_PosEff_R2'] * 100.0)
        h1_pd.append(d1['Passive_PosDisp_R2'] * 100.0)
        h5_pe.append(d5['Passive_PosEff_R2'] * 100.0)
        h5_pd.append(d5['Passive_PosDisp_R2'] * 100.0)
        labels.append(lbl)
        cols.append(col)

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.2), sharey=True)
    y = np.arange(len(entries))
    h = 0.37

    for ax, pe, pd, title, xlim, ticks in [
        (axes[0], h1_pe, h1_pd, 'A. H1（单块 / 5 原生步）被动物体反事实动作效果 R² vs 直接位移 R²',
         (-5200, 112), [-1600, -500, -150, -80, -40, 0, 25, 50, 75]),
        (axes[1], h5_pe, h5_pd, 'B. H5（5 块 / 25 原生步）被动物体反事实动作效果 R² vs 直接位移 R²',
         (-1050, 96), [-400, -160, -80, -40, 0, 20, 40, 60]),
    ]:
        ax.set_xscale('symlog', linthresh=80.0, linscale=2.2)
        ax.axvspan(-80, 80, color='#f1f5f9', alpha=0.65, zorder=0)
        ax.axvline(0.0, color='#0f172a', linewidth=1.1, zorder=2)
        ax.axvline(-80.0, color='#94a3b8', linestyle=':', linewidth=0.9, zorder=1)
        ax.axhline(4.5, color='#94a3b8', linestyle='--', linewidth=0.75, alpha=0.7)
        ax.axhline(7.5, color='#94a3b8', linestyle='--', linewidth=0.75, alpha=0.7)

        for i in range(len(entries)):
            ax.barh(y[i] - h / 2, pe[i], height=h, color=cols[i], edgecolor='#1e293b', linewidth=0.45, zorder=3)
            ax.barh(y[i] + h / 2, pd[i], height=h, color=cols[i], alpha=0.38, hatch='///',
                    edgecolor='#1e293b', linewidth=0.45, zorder=3)
            # 精确数值标注（正值标在右侧，负值标在左侧，确保完整可读且不碰左轴）
            for val, dy, bold in [(pe[i], -h / 2, True), (pd[i], h / 2, False)]:
                if val >= 0:
                    ax.text(val + 1.8, y[i] + dy, f'{val:+.1f}%', va='center', ha='left',
                            fontsize=6.9, fontweight=('bold' if bold else 'normal'), color='#0f172a')
                else:
                    off = val * 1.12 if val < -80 else (val - 2.2)
                    ax.text(off, y[i] + dy, f'{val:+.1f}%', va='center', ha='right',
                            fontsize=6.9, fontweight=('bold' if bold else 'normal'), color='#7f1d1d')

        ax.set_xlim(*xlim)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f'{t}%' for t in ticks], fontsize=7.8)
        ax.set_xlabel('决定系数 R²（%；灰底 [-80%, +80%] 为线性刻度，左侧 <-80% 为对数压缩刻度，负值全量无截断）')
        ax.set_title(title, fontweight='bold', pad=8)
        ax.grid(axis='x', alpha=0.22)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=8.5)
    axes[0].invert_yaxis()

    handles = [
        Patch(facecolor='#1b5e9e', edgecolor='#1e293b', label='实心柱：反事实动作效果 PosEff R²（剔除静止共模）'),
        Patch(facecolor='#1b5e9e', alpha=0.38, hatch='///', edgecolor='#1e293b', label='斜线柱：直接位移 PosDisp R²（含自然漂移/事后残差）'),
        Patch(facecolor='#f1f5f9', edgecolor='#94a3b8', linestyle=':', label='线性显示区间 [-80%, +80%]；<-80% 按 symlog 完整展示负值'),
    ]
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=True,
               facecolor='#f8fafc', edgecolor='#cbd5e1', bbox_to_anchor=(0.5, -0.045), fontsize=8.1)
    fig.suptitle('图 2：Stage 65 冻结 8 域测试集被动物体反事实动作效果 R² 与直接位移 R²（单种子 seed=6501，负 R² 全量展示）',
                 fontsize=11.8, fontweight='bold', y=1.01)
    fig.tight_layout()
    save_fig(fig, 'fig2_counterfactual_r2_and_displacement')


# =============================================================================
# 图 3：接触切换分层（H1/H5）与 E5 配对分支对比误差效应图
# =============================================================================
def plot_fig3_switch_and_e5(data: dict):
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 5.8), gridspec_kw={'width_ratios': [1.32, 1.0]})

    # Panel A: 接触切换分层完整数值热力图（含负值原值完整标注，绝不截断！）
    sw_models = [
        ('b1_combo', 'B1-组合版 (s65h)'),
        ('b1_numerics_min', 'B1-数值精简'),
        ('b1_no_dom_emb_hdrop', 'B1-去域+历史丢弃'),
        ('b1_canon', '原B1 (b1_canon)'),
        ('ab_v92_no_inv', 'WhatIf-v9.2'),
        ('spartan_h5fix', 'SPARTAN (H5-Fix)'),
        ('cjepa_h5fix', 'C-JEPA (H5-Fix)'),
        ('ncii_h5fix', 'NCII (H5-Fix)'),
        ('cf_jepa_canon_5k_prospective', 'CF-JEPA 5k (前瞻)'),
        ('cf_jepa_canon_20k_prospective', 'CF-JEPA 20k [8×]'),
        ('lewm_canon', 'LeWM 5k'),
        ('fork_jepa_canon', 'Fork-JEPA 5k'),
    ]
    col_keys = [
        ('H1', 'any_contact_switch', 'H1 任意切换\n(Any-Sw)'),
        ('H1', 'contact_onset', 'H1 接触建立\n(Onset)'),
        ('H1', 'contact_removal', 'H1 接触断开\n(Removal)'),
        ('H1', 'persistent_contact', 'H1 持续接触\n(Persist)'),
        ('H1', 'contact_rewiring', 'H1 接触重连\n(Rewire)'),
        ('H5', 'any_contact_switch', 'H5 任意切换\n(Any-Sw)'),
    ]
    mat = np.zeros((len(sw_models), len(col_keys)))
    stnc_ft = []
    for i, (k, _) in enumerate(sw_models):
        sw = get_uc_record(data, k)['contact_switch_strata']['summary']
        for j, (hz, sk, _) in enumerate(col_keys):
            mat[i, j] = sw[hz][sk]['pos_eff_r2'] * 100.0
        stnc_ft.append(sw['H1']['stable_non_contact']['false_trigger_rms_scaled'])

    # 色标采用分段 symlog 映射（仅为视觉区分高正/中正/轻负/深负，单元格内逐一印出真实精确数值）
    def _color_map_val(v):
        return np.sign(v) * np.log1p(np.abs(v) / 25.0)

    cmat = _color_map_val(mat)
    im = axes[0].imshow(cmat, cmap='RdYlBu', aspect='auto', vmin=-2.8, vmax=1.6)
    axes[0].set_xticks(np.arange(len(col_keys)))
    axes[0].set_xticklabels([c[2] for c in col_keys], fontsize=8.0)
    axes[0].set_yticks(np.arange(len(sw_models)))
    axes[0].set_yticklabels([f'{lbl}  (误触{ft:.3f})' for (_, lbl), ft in zip(sw_models, stnc_ft)], fontsize=8.0)
    axes[0].axhline(4.5, color='#0f172a', linewidth=1.2)
    axes[0].axhline(7.5, color='#0f172a', linewidth=1.0, linestyle='--')

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            txt_col = 'white' if (v < -65 or v > 52) else '#0f172a'
            axes[0].text(j, i, f'{v:+.1f}%', ha='center', va='center',
                         fontsize=7.6, fontweight=('bold' if i < 4 else 'normal'), color=txt_col)
    axes[0].set_title('A. 接触切换分层动作效果 R²（%；括号内为稳定非接触误触 RMS，负值完整标注）',
                      fontweight='bold', pad=8, fontsize=9.8)

    # Panel B: E5 配对分支对比效应图（验证集 RMSE_Delta vs 单分支 RMSE_Abs + 共模方差比 rho）
    e4_m = data['e4']['models']
    e5_v = data['e5_val_s65f']
    e5_entries = [
        ('B1-数值精简 (FP32)', e4_m['b1_numerics_min']['e5_paired']['val']['H1']['mean_rmse_delta'],
         e4_m['b1_numerics_min']['e5_paired']['val']['H1']['mean_rmse_abs'],
         e4_m['b1_numerics_min']['e5_paired']['val']['H1']['mean_rho'], COL['b1_numerics_min']),
        ('B1-组合版 (FP32)', e4_m['b1_numerics_min_no_dom_emb_hdrop']['e5_paired']['val']['H1']['mean_rmse_delta'],
         e4_m['b1_numerics_min_no_dom_emb_hdrop']['e5_paired']['val']['H1']['mean_rmse_abs'],
         e4_m['b1_numerics_min_no_dom_emb_hdrop']['e5_paired']['val']['H1']['mean_rho'], COL['b1_combo']),
        ('B1-去域+历史丢弃', e4_m['b1_no_dom_emb_hdrop']['e5_paired']['val']['H1']['mean_rmse_delta'],
         e4_m['b1_no_dom_emb_hdrop']['e5_paired']['val']['H1']['mean_rmse_abs'],
         e4_m['b1_no_dom_emb_hdrop']['e5_paired']['val']['H1']['mean_rho'], COL['b1_no_dom_emb_hdrop']),
        ('原B1 (b1_canon)', e5_v['b1_canon']['mean_rmse_contrast_scaled'],
         e5_v['b1_canon']['mean_rmse_abs_scaled'], e5_v['b1_canon']['mean_rho_contrast_var_ratio'], COL['b1_canon']),
        ('CF-JEPA 5k (前瞻)', e5_v['cf_jepa_5k']['mean_rmse_contrast_scaled'],
         e5_v['cf_jepa_5k']['mean_rmse_abs_scaled'], e5_v['cf_jepa_5k']['mean_rho_contrast_var_ratio'], COL['cf5k']),
        ('CF-JEPA 20k [8×]', e5_v['cf_jepa_20k']['mean_rmse_contrast_scaled'],
         e5_v['cf_jepa_20k']['mean_rmse_abs_scaled'], e5_v['cf_jepa_20k']['mean_rho_contrast_var_ratio'], COL['cf20k']),
        ('原B1 接触置零 (e_con:=0)', e5_v['b1_canon_z0con']['mean_rmse_contrast_scaled'],
         e5_v['b1_canon_z0con']['mean_rmse_abs_scaled'], e5_v['b1_canon_z0con']['mean_rho_contrast_var_ratio'], COL['z0con']),
        ('LeWM 5k', e5_v['lewm_canon']['mean_rmse_contrast_scaled'],
         e5_v['lewm_canon']['mean_rmse_abs_scaled'], e5_v['lewm_canon']['mean_rho_contrast_var_ratio'], COL['lewm']),
        ('Fork-JEPA 5k (Alg.S2)', e5_v['fork_jepa_canon']['mean_rmse_contrast_scaled'],
         e5_v['fork_jepa_canon']['mean_rmse_abs_scaled'], e5_v['fork_jepa_canon']['mean_rho_contrast_var_ratio'], COL['fork']),
    ]

    yb = np.arange(len(e5_entries))
    hb = 0.36
    for i, (lbl, rd, ra, rho, col) in enumerate(e5_entries):
        axes[1].barh(yb[i] - hb / 2, rd, height=hb, color=col, edgecolor='#1e293b', linewidth=0.45)
        axes[1].barh(yb[i] + hb / 2, ra, height=hb, color=col, alpha=0.35, hatch='///',
                     edgecolor='#1e293b', linewidth=0.45)
        ratio = rd / e5_v['b1_canon']['mean_rmse_contrast_scaled']
        axes[1].text(max(rd, ra) + 0.015, yb[i],
                     f'Δ={rd:.4f} ({ratio:.2f}×) | ρ={rho:.3f}',
                     va='center', ha='left', fontsize=7.4,
                     fontweight=('bold' if i in (0, 1, 3, 6) else 'normal'), color='#0f172a')

    axes[1].axvline(e5_v['b1_canon']['mean_rmse_contrast_scaled'], color='#1b5e9e',
                    linestyle='--', linewidth=1.0, alpha=0.7)
    axes[1].set_yticks(yb)
    axes[1].set_yticklabels([e[0] for e in e5_entries], fontsize=8.2)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, 1.18)
    axes[1].set_xlabel('H1 标准化位置误差 RMSE（越低越好；实心=配对对比误差 RMSE_Δ，斜线=单支误差 RMSE_abs）')
    axes[1].set_title('B. E5 共享溯因配对分支对比效应（Stage 65 val；接触置零致误差恶化 1.79×）',
                      fontweight='bold', pad=8, fontsize=9.8)
    axes[1].grid(axis='x', alpha=0.22)

    fig.suptitle('图 3：非平滑接触切换分层精度与 E5 同根配对分支对比误差效应（单种子 seed=6501）',
                 fontsize=11.8, fontweight='bold', y=1.02)
    fig.tight_layout()
    save_fig(fig, 'fig3_contact_switch_and_paired_e5')


# =============================================================================
# 图 4：物理 ID/OOD 泛化（含 1× 物理随机化）与 Exp B v2 潜变量物理溯因
# =============================================================================
def plot_fig4_physics_and_expB(data: dict):
    e4 = data['e4']['models']
    p2s = data['p2s']['models']

    arms = [
        ('原B1\n(1×固定)', e4['b1_canon']['nominal']['dynamics_summary'],
         e4['b1_canon']['phys_id_test']['dynamics_summary'],
         e4['b1_canon']['phys_ood_test']['dynamics_summary'], COL['b1_canon']),
        ('B1-数值精简\n(1×固定)', e4['b1_numerics_min']['nominal']['dynamics_summary'],
         e4['b1_numerics_min']['phys_id_test']['dynamics_summary'],
         e4['b1_numerics_min']['phys_ood_test']['dynamics_summary'], COL['b1_numerics_min']),
        ('B1-去域+历史丢弃\n(1×固定)', e4['b1_no_dom_emb_hdrop']['nominal']['dynamics_summary'],
         e4['b1_no_dom_emb_hdrop']['phys_id_test']['dynamics_summary'],
         e4['b1_no_dom_emb_hdrop']['phys_ood_test']['dynamics_summary'], COL['b1_no_dom_emb_hdrop']),
        ('B1-组合版\n(1×固定)', e4['b1_numerics_min_no_dom_emb_hdrop']['nominal']['dynamics_summary'],
         e4['b1_numerics_min_no_dom_emb_hdrop']['phys_id_test']['dynamics_summary'],
         e4['b1_numerics_min_no_dom_emb_hdrop']['phys_ood_test']['dynamics_summary'], COL['b1_combo']),
        ('B1-去域+物理随机\n(1×物理随机 5k)', p2s['b1_nodom_oldphys_5k']['nominal_test']['summary'],
         p2s['b1_nodom_oldphys_5k']['phys_id_test']['summary'],
         p2s['b1_nodom_oldphys_5k']['phys_ood_test']['summary'], COL['b1_nodom_oldphys_5k']),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(16.2, 5.5), gridspec_kw={'width_ratios': [1.22, 1.0]})

    # Panel A: 3套8域测试集（Nominal / Phys-ID / Phys-OOD）的 H1 & H5
    x = np.arange(len(arms))
    w = 0.25
    nom_h1 = [a[1]['H1']['Passive_PosEff_R2'] * 100 for a in arms]
    pid_h1 = [a[2]['H1']['Passive_PosEff_R2'] * 100 for a in arms]
    pod_h1 = [a[3]['H1']['Passive_PosEff_R2'] * 100 for a in arms]
    nom_h5 = [a[1]['H5']['Passive_PosEff_R2'] * 100 for a in arms]
    pid_h5 = [a[2]['H5']['Passive_PosEff_R2'] * 100 for a in arms]
    pod_h5 = [a[3]['H5']['Passive_PosEff_R2'] * 100 for a in arms]

    b1 = axes[0].bar(x - w, nom_h1, width=w, color='#3b82f6', edgecolor='#1e293b', linewidth=0.5, label='名义固定物理 Nominal (H1 实心 / H5 菱形)')
    b2 = axes[0].bar(x, pid_h1, width=w, color='#14b8a6', edgecolor='#1e293b', linewidth=0.5, label='物理内插 Phys-ID (H1 实心 / H5 菱形)')
    b3 = axes[0].bar(x + w, pod_h1, width=w, color='#f97316', edgecolor='#1e293b', linewidth=0.5, label='物理外推 Phys-OOD (H1 实心 / H5 菱形)')

    axes[0].scatter(x - w, nom_h5, color='#1d4ed8', marker='D', s=42, zorder=5, edgecolor='white', linewidth=0.7)
    axes[0].scatter(x, pid_h5, color='#0f766e', marker='D', s=42, zorder=5, edgecolor='white', linewidth=0.7)
    axes[0].scatter(x + w, pod_h5, color='#c2410c', marker='D', s=42, zorder=5, edgecolor='white', linewidth=0.7)

    for bars, h5s in [(b1, nom_h5), (b2, pid_h5), (b3, pod_h5)]:
        for bar, v5 in zip(bars, h5s):
            v1 = bar.get_height()
            cx = bar.get_x() + bar.get_width() / 2
            axes[0].text(cx, v1 + 1.0, f'{v1:.1f}', ha='center', va='bottom', fontsize=7.2, fontweight='bold', color='#0f172a')
            axes[0].text(cx, v5 - 2.7, f'{v5:.1f}', ha='center', va='top', fontsize=6.7, color='#1e293b')

    axes[0].annotate('5/8 名义域占优；\n均值下滑源于 OGBench\n离线示范 vs 在线随机域差',
                     xy=(4 - w, nom_h1[4]), xytext=(2.80, 69.5),
                     arrowprops=dict(arrowstyle='->', color='#475569', lw=0.9),
                     fontsize=7.1, color='#334155', bbox=dict(boxstyle='round,pad=0.25', fc='#f8fafc', ec='#cbd5e1'))
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([a[0] for a in arms], fontsize=8.0)
    axes[0].set_ylim(0, 82)
    axes[0].set_ylabel('被动物体反事实动作效果 PosEff R²（%）')
    axes[0].set_title('A. 八域固定物理与未见质量/摩擦泛化（5× 物理随机化训练进行中，未纳入）', fontweight='bold', pad=8, fontsize=9.8)
    axes[0].grid(axis='y', alpha=0.25)
    axes[0].legend(loc='upper left', frameon=True, facecolor='white', edgecolor='#e2e8f0', fontsize=7.5)

    # Panel B: Exp B v2 (N=128) 去混淆 ID-twin 潜变量因果增益 I_z(PhysObj) & H5 OOD Phys R²
    expb_arms = [
        ('原B1\n(b1_canon)', e4['b1_canon']['expB_v2']['interaction_summary'], COL['b1_canon']),
        ('B1-数值精简', e4['b1_numerics_min']['expB_v2']['interaction_summary'], COL['b1_numerics_min']),
        ('B1-去域+\n历史丢弃', e4['b1_no_dom_emb_hdrop']['expB_v2']['interaction_summary'], COL['b1_no_dom_emb_hdrop']),
        ('B1-组合版\n(s65h)', e4['b1_numerics_min_no_dom_emb_hdrop']['expB_v2']['interaction_summary'], COL['b1_combo']),
        ('B1-去域+\n物理溯因正则', data['eb_f']['models']['b1_no_dom_emb_phys_abd']['interaction_summary'], COL['b1_no_dom_emb_phys_abd']),
    ]
    xb = np.arange(len(expb_arms))
    wb = 0.28
    iz_h1 = [a[1]['H1']['I_z_idtwin_phys_obj_eff'] * 1000.0 for a in expb_arms]
    iz_h5 = [a[1]['H5']['I_z_idtwin_phys_obj_eff'] * 1000.0 for a in expb_arms]
    h5_r2 = [a[1]['H5']['frozen_phys_mean_full_obj_eff_r2'] * 100.0 for a in expb_arms]

    axb = axes[1]
    axb.axhline(0.0, color='#0f172a', linewidth=1.1, zorder=2)
    b_iz1 = axb.bar(xb - wb / 2, iz_h1, width=wb, color='#0ea5e9', edgecolor='#1e293b', linewidth=0.5,
                    label='H1 去混淆潜变量增益 $I_z^{\\mathrm{ID-twin}}(\\mathrm{PhysObj})$ ($\\times 10^{-3}$)')
    b_iz5 = axb.bar(xb + wb / 2, iz_h5, width=wb, color='#7c3aed', edgecolor='#1e293b', linewidth=0.5,
                    label='H5 去混淆潜变量增益 $I_z^{\\mathrm{ID-twin}}(\\mathrm{PhysObj})$ ($\\times 10^{-3}$)')
    for bars in (b_iz1, b_iz5):
        for bar in bars:
            v = bar.get_height()
            va = 'bottom' if v >= 0 else 'top'
            dy = 0.16 if v >= 0 else -0.16
            axb.text(bar.get_x() + bar.get_width() / 2, v + dy, f'{v:+.2f}',
                     ha='center', va=va, fontsize=7.1, fontweight=('bold' if v > 0 else 'normal'),
                     color=('#065f46' if v > 0 else '#7f1d1d'))

    axb.set_xticks(xb)
    axb.set_xticklabels([f'{a[0]}\n[H5:{r:.1f}%]' for a, r in zip(expb_arms, h5_r2)], fontsize=7.8)
    axb.set_ylim(-6.8, 4.8)
    axb.set_ylabel('去混淆潜变量物理增益 $I_z^{\\mathrm{ID-twin}}(\\mathrm{PhysObj})$（$\\times 10^{-3}$，正值有效）')
    axb.set_title('B. Exp B v2 隐藏物理潜变量因果增益（横轴括号内为 H5 OOD 冻结物理 R²）', fontweight='bold', pad=8, fontsize=9.8)
    axb.grid(axis='y', alpha=0.25)
    axb.legend(loc='lower left', frameon=True, facecolor='white', edgecolor='#e2e8f0', fontsize=7.4)
    axb.annotate('唯一在 H1/H5 双时域均\n保持 $I_z > 0$ 且 H5 最高',
                 xy=(2, iz_h5[2]), xytext=(2.45, 3.35),
                 arrowprops=dict(arrowstyle='->', color='#6d28d9', lw=1.0),
                 fontsize=7.3, fontweight='bold', color='#5b21b6',
                 bbox=dict(boxstyle='round,pad=0.25', fc='#f5f3ff', ec='#c4b5fd'))

    fig.suptitle('图 4：未见物理参数泛化（Phys-ID / Phys-OOD）与 Exp B v2 去混淆隐藏物理溯因（单种子 seed=6501）',
                 fontsize=11.8, fontweight='bold', y=1.02)
    fig.tight_layout()
    save_fig(fig, 'fig4_physics_id_ood_and_expB')


# =============================================================================
# 图 5：B1 候选帕累托前沿与双物体纯两跳间接因果传递
# =============================================================================
def plot_fig5_pareto_and_twohop(data: dict):
    e4 = data['e4']['models']
    fig, axes = plt.subplots(1, 2, figsize=(16.2, 5.4), gridspec_kw={'width_ratios': [1.08, 1.0]})

    # Panel A: 双物体 obj0/obj1 与 H5 纯两跳间接因果传递
    arm_keys = [
        ('b1_canon', '原B1\n(b1_canon)', COL['b1_canon']),
        ('b1_numerics_min', 'B1-数值精简', COL['b1_numerics_min']),
        ('b1_no_dom_emb_hdrop', 'B1-去域+\n历史丢弃', COL['b1_no_dom_emb_hdrop']),
        ('b1_numerics_min_no_dom_emb_hdrop', 'B1-组合版\n(s65h)', COL['b1_combo']),
    ]
    metrics_th = [
        ('H1 obj1\n(第二物体)', lambda d: d['two_object_and_twohop']['summary']['H1']['obj1_eff_r2'] * 100),
        ('H1 OO切换\nobj1', lambda d: d['two_object_and_twohop']['summary']['H1']['oo_switch_obj1_r2'] * 100),
        ('H5 纯两跳\n双物均值', lambda d: d['two_object_and_twohop']['summary']['H5']['pure_2hop_indirect_eff_r2'] * 100),
        ('H5 纯两跳\nobj1', lambda d: d['two_object_and_twohop']['summary']['H5']['pure_2hop_obj1_eff_r2'] * 100),
        ('OGB双块\nH5 2-Hop', lambda d: d['two_object_and_twohop']['per_domain']['ogbench_double']['H5']['pure_2hop_obj1_eff']['r2'] * 100),
        ('CW双块堆\nH5 2-Hop', lambda d: d['two_object_and_twohop']['per_domain']['cw_stacking2']['H5']['pure_2hop_obj1_eff']['r2'] * 100),
    ]
    x = np.arange(len(metrics_th))
    w = 0.19
    for idx, (ak, lbl, col) in enumerate(arm_keys):
        vals = [fn(e4[ak]) for _, fn in metrics_th]
        off = (idx - 1.5) * w
        bars = axes[0].bar(x + off, vals, width=w, color=col, edgecolor='#1e293b', linewidth=0.45, label=lbl.replace('\n', ''))
        for b, v in zip(bars, vals):
            axes[0].text(b.get_x() + b.get_width() / 2, v + 1.0, f'{v:.1f}',
                         ha='center', va='bottom', fontsize=6.6, rotation=0,
                         fontweight=('bold' if idx in (2, 3) else 'normal'), color='#0f172a')

    axes[0].annotate('数值精简在 CW 双块堆\n纯两跳塌缩至 +0.75%\n组合版恢复至 +47.28%',
                     xy=(5 - 0.5 * w, 4.5), xytext=(3.05, 68.0),
                     arrowprops=dict(arrowstyle='->', color='#b91c1c', lw=1.0),
                     fontsize=7.2, color='#7f1d1d',
                     bbox=dict(boxstyle='round,pad=0.25', fc='#fef2f2', ec='#fca5a5'))
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([m[0] for m in metrics_th], fontsize=7.9)
    axes[0].set_ylim(0, 96)
    axes[0].set_ylabel('反事实动作效果 PosEff R²（%）')
    axes[0].set_title('A. 双物体第二被动物体 (obj1) 与 H5 纯两跳间接因果传递（Stage 65h FP32 四臂）',
                      fontweight='bold', pad=8, fontsize=9.6)
    axes[0].grid(axis='y', alpha=0.25)
    axes[0].legend(loc='upper right', frameon=True, facecolor='white', edgecolor='#e2e8f0', fontsize=7.4)

    # Panel B: 9 个 B1 变体二维帕累托权衡散点图（H1 PosEff R² vs 原生 OBJ<->OBJ Max AP）
    b1_all = [
        ('b1_canon', '原B1 (2.41M)', COL['b1_canon'], (0.18, 0.010)),
        ('b1_numerics_min', '数值精简 (2.35M)', COL['b1_numerics_min'], (-2.2, 0.025)),
        ('b1_no_dom_emb_hdrop', '去域+历史丢弃 (2.38M)', COL['b1_no_dom_emb_hdrop'], (-2.35, 0.025)),
        ('b1_combo', '组合版 (2.31M, 最小)', COL['b1_combo'], (0.20, 0.022)),
        ('b1_single_gru', '单流GRU (2.26M)', COL['b1_single_gru'], (-1.85, -0.045)),
        ('b1_l4_true4loss', '真4项损失 (2.41M)', COL['b1_l4_true4loss'], (0.20, -0.018)),
        ('b1_simple_gate_noprior', '简门去先验 (2.34M)', COL['b1_simple_gate_noprior'], (0.20, -0.015)),
        ('b1_no_dom_emb', '纯去域嵌入 (2.38M)', COL['b1_no_dom_emb'], (-1.45, -0.052)),
        ('b1_no_dom_emb_phys_abd', '去域+物理溯因 (2.40M)', COL['b1_no_dom_emb_phys_abd'], (0.20, -0.018)),
    ]
    pts = []
    for key, lbl, col, (dx, dy) in b1_all:
        r = get_uc_record(data, key)
        xv = r['dynamics_summary']['H1']['Passive_PosEff_R2'] * 100.0
        yv = r['contact_native_max']['summary']['H1']['obj_obj_sym_ap']
        eo = r['contact_native_max']['summary']['H1']['ee_to_obj_ap']
        pts.append((xv, yv, eo, lbl, col, dx, dy, key))
        sz = 120 if key in ('b1_canon', 'b1_numerics_min', 'b1_no_dom_emb_hdrop', 'b1_combo') else 72
        mk = '*' if key in ('b1_numerics_min', 'b1_no_dom_emb_hdrop', 'b1_combo') else 'o'
        if mk == '*':
            sz = 200
        axes[1].scatter(xv, yv, s=sz, c=col, marker=mk, edgecolor='#0f172a', linewidth=0.7, zorder=4)
        axes[1].text(xv + dx, yv + dy, f'{lbl}\n(EO={eo:.3f})', fontsize=7.2,
                     fontweight=('bold' if key in ('b1_canon', 'b1_numerics_min', 'b1_no_dom_emb_hdrop', 'b1_combo') else 'normal'),
                     color='#0f172a')

    # 连接帕累托非支配前沿（nodom_hdrop -> combo -> numerics_min）
    p_front = sorted([(p[0], p[1]) for p in pts if p[7] in ('b1_no_dom_emb_hdrop', 'b1_combo', 'b1_numerics_min')])
    axes[1].plot([p[0] for p in p_front], [p[1] for p in p_front], linestyle='--', color='#475569',
                 linewidth=1.3, zorder=2, label='实测帕累托前沿（非单调全赢）')
    axes[1].set_xlim(53.6, 63.9)
    axes[1].set_ylim(0.30, 0.88)
    axes[1].set_xlabel('H1 被动物体反事实动作效果 PosEff R²（%）')
    axes[1].set_ylabel('双物体原生接触门控 OBJ↔OBJ Max AP')
    axes[1].set_title('B. B1 消融与组合变体的二维帕累托权衡（单种子 seed=6501）', fontweight='bold', pad=8, fontsize=9.6)
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc='lower left', frameon=True, facecolor='white', edgecolor='#e2e8f0', fontsize=7.6)

    fig.suptitle('图 5：B1 家族双物体两跳因果传递与消融/组合帕累托前沿（仅原 B1 已测下游控制，其余变体控制未测）',
                 fontsize=11.5, fontweight='bold', y=1.02)
    fig.tight_layout()
    save_fig(fig, 'fig5_b1_pareto_and_twohop')


# =============================================================================
# 图 6：Protocol 1 子目标控制（Early/Strict + 消融）与 Stage 65g 配对潜空间 vs 物理效应
# =============================================================================
def plot_fig6_p1_and_paired_latent(data: dict):
    p1 = data['p1_s65f']
    g1 = data['p1_s65g']

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 5.8), gridspec_kw={'width_ratios': [1.18, 1.0]})

    # Panel A: Stage 65f P1 全 8 域 + 机制消融（明确仅归属 b1_canon）
    abs4 = ['pusht', 'cw_pushing', 'cw_picking', 'cw_stacking2']
    cw3 = ['cw_pushing', 'cw_picking', 'cw_stacking2']
    full_d = p1['b1_canon_full']['per_domain']

    rows = [
        ('原B1 完整版 [b1_canon] (8域)', p1['b1_canon_full']['summary']['early_stop_subgoal_success'] * 100,
         p1['b1_canon_full']['summary']['strict_final_subgoal_success'] * 100, COL['b1_canon']),
        ('原B1 去池外锚点 (8域)', p1['b1_canon_noanc']['summary']['early_stop_subgoal_success'] * 100,
         p1['b1_canon_noanc']['summary']['strict_final_subgoal_success'] * 100, '#3b82f6'),
        ('原B1 去历史帧 (8域)', p1['b1_canon_nohist']['summary']['early_stop_subgoal_success'] * 100,
         p1['b1_canon_nohist']['summary']['strict_final_subgoal_success'] * 100, '#0ea5e9'),
        ('原B1 去收缩视野 (8域)', p1['b1_canon_nosh']['summary']['early_stop_subgoal_success'] * 100,
         p1['b1_canon_nosh']['summary']['strict_final_subgoal_success'] * 100, '#0284c7'),
        ('CF-JEPA 20k [8×预算] (8域)', p1['cf_jepa_20k']['summary']['early_stop_subgoal_success'] * 100,
         p1['cf_jepa_20k']['summary']['strict_final_subgoal_success'] * 100, COL['cf20k']),
        ('CF-JEPA 5k (8域)', p1['cf_jepa_5k']['summary']['early_stop_subgoal_success'] * 100,
         p1['cf_jepa_5k']['summary']['strict_final_subgoal_success'] * 100, COL['cf5k']),
        ('LeWM 5k (8域)', p1['lewm_canon']['summary']['early_stop_subgoal_success'] * 100,
         p1['lewm_canon']['summary']['strict_final_subgoal_success'] * 100, COL['lewm']),
        ('Fork-JEPA 5k [Alg.S2] (8域)', p1['fork_jepa_canon']['summary']['early_stop_subgoal_success'] * 100,
         p1['fork_jepa_canon']['summary']['strict_final_subgoal_success'] * 100, COL['fork']),
        ('原B1 接触置零 e_con:=0 (8域)', p1['b1_canon_z0con']['summary']['early_stop_subgoal_success'] * 100,
         p1['b1_canon_z0con']['summary']['strict_final_subgoal_success'] * 100, COL['z0con']),
        ('物理制动参考 $A^0$ (8域)', p1['hold_a0']['summary']['early_stop_subgoal_success'] * 100,
         p1['hold_a0']['summary']['strict_final_subgoal_success'] * 100, COL['hold']),
        ('原B1 匹配子集 (CW3)', np.mean([full_d[k]['early_stop_subgoal_success'] * 100 for k in cw3]),
         np.mean([full_d[k]['strict_final_subgoal_success'] * 100 for k in cw3]), COL['b1_canon']),
        ('原B1 去8D编解码 (CW3)', p1['b1_canon_nocwcs']['summary']['early_stop_subgoal_success'] * 100,
         p1['b1_canon_nocwcs']['summary']['strict_final_subgoal_success'] * 100, '#60a5fa'),
        ('原B1 匹配子集 (Abs4)', np.mean([full_d[k]['early_stop_subgoal_success'] * 100 for k in abs4]),
         np.mean([full_d[k]['strict_final_subgoal_success'] * 100 for k in abs4]), COL['b1_canon']),
        ('原B1 去CW编解码+δ (Abs4)', p1['b1_canon_nocwcs_nodelta']['summary']['early_stop_subgoal_success'] * 100,
         p1['b1_canon_nocwcs_nodelta']['summary']['strict_final_subgoal_success'] * 100, '#93c5fd'),
    ]

    ya = np.arange(len(rows))
    ha = 0.36
    for i, (lbl, ev, sv, col) in enumerate(rows):
        axes[0].barh(ya[i] - ha / 2, ev, height=ha, color=col, alpha=0.45, edgecolor='#1e293b', linewidth=0.4)
        axes[0].barh(ya[i] + ha / 2, sv, height=ha, color=col, alpha=0.95, edgecolor='#1e293b', linewidth=0.4)
        axes[0].text(max(ev, sv) + 1.0, ya[i], f'{ev:.1f}% / {sv:.1f}%', va='center', ha='left',
                     fontsize=7.3, fontweight=('bold' if i in (0, 8) else 'normal'), color='#0f172a')

    axes[0].axhline(9.5, color='#64748b', linestyle='--', linewidth=0.85)
    axes[0].set_yticks(ya)
    axes[0].set_yticklabels([r[0] for r in rows], fontsize=7.9)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 88)
    axes[0].set_xlabel('子目标到达率（%；浅柱=预算内曾到达 Early，深柱=严格终态 Strict）')
    axes[0].set_title('A. Protocol 1 统一 AC-MPC（每域 50 回合，仅归属原 B1；含全部 6 项机制消融）',
                      fontweight='bold', pad=8, fontsize=9.4)
    axes[0].grid(axis='x', alpha=0.22)

    # Panel B: Stage 65g 第一部分配对效应图（Latent - Phys StrictFinal Δ pp，含 8 域散点展示双分离）
    pairs_g1 = [
        ('LeWM 原生潜空间\n− 物理终态', 'lewm_native_latent', 'lewm_phys_term', COL['lewm']),
        ('Fork-JEPA 原生潜空间\n− 物理终态', 'fork_native_latent', 'fork_phys_term', COL['fork']),
        ('原B1 轨迹塑形(65f)\n− 纯物理终态', 'b1_phys_s65f', 'b1_phys_term', '#64748b'),
        ('原B1 保度量潜编码\n− 物理终态', 'b1_metric_latent', 'b1_phys_term', '#d97706'),
        ('原B1 CRL潜编码\n− 物理终态', 'b1_crl_latent', 'b1_phys_term', '#7b1fa2'),
        ('原B1 CRL+valW\n− 物理终态', 'b1_crl_valw', 'b1_phys_term', '#0ea5e9'),
    ]

    yb = np.arange(len(pairs_g1))
    axes[1].axvline(0.0, color='#0f172a', linewidth=1.1, zorder=2)
    axes[1].axhline(1.5, color='#94a3b8', linestyle='--', linewidth=0.9)
    axes[1].axvspan(0, 44, color='#ecfdf5', alpha=0.45, zorder=0)
    axes[1].axvspan(-62, 0, color='#fef2f2', alpha=0.45, zorder=0)

    for i, (lbl, k_a, k_b, col) in enumerate(pairs_g1):
        d_mean = (g1[k_a]['summary']['strict_final_subgoal_success'] - g1[k_b]['summary']['strict_final_subgoal_success']) * 100.0
        a_abs = g1[k_a]['summary']['strict_final_subgoal_success'] * 100.0
        b_abs = g1[k_b]['summary']['strict_final_subgoal_success'] * 100.0
        dom_deltas = [
            (g1[k_a]['per_domain'][d]['strict_final_subgoal_success'] - g1[k_b]['per_domain'][d]['strict_final_subgoal_success']) * 100.0
            for d in DOMAINS
        ]
        axes[1].barh(yb[i], d_mean, height=0.52, color=col, alpha=0.82, edgecolor='#1e293b', linewidth=0.5, zorder=3)
        # 叠加 8 个域的真实逐域配对差值散点（非虚假 CI！）
        jitter = np.linspace(-0.18, 0.18, len(DOMAINS))
        axes[1].scatter(dom_deltas, yb[i] + jitter, color='#0f172a', s=18, alpha=0.72, zorder=5,
                        edgecolor='white', linewidth=0.35)
        # 统一在右侧清晰标注精确均值与绝对可达率，彻底避免与左侧极值域散点/坐标轴重叠
        x_txt = max(max(dom_deltas), d_mean, 0.0) + 2.2
        if d_mean >= 0:
            axes[1].text(x_txt, yb[i],
                         f'{d_mean:+.2f} pp\n({a_abs:.1f}% vs {b_abs:.1f}%)',
                         va='center', ha='left', fontsize=7.2, fontweight='bold', color='#065f46')
        else:
            axes[1].text(max(x_txt, 11.5), yb[i],
                         f'{d_mean:+.2f} pp\n({a_abs:.1f}% vs {b_abs:.1f}%)',
                         va='center', ha='left', fontsize=7.2, fontweight='bold', color='#7f1d1d')

    axes[1].set_yticks(yb)
    axes[1].set_yticklabels([p[0] for p in pairs_g1], fontsize=8.0)
    axes[1].invert_yaxis()
    axes[1].set_xlim(-62, 44)
    axes[1].set_xlabel('严格终态配对差值 Δ Strict（pp，← 潜空间更差 | 潜空间更优 →；圆点=8 域逐域差）')
    axes[1].set_title('B. Stage 65g 配对效应双分离：潜空间 vs 物理终态（400 配对回合，无虚假 CI）',
                      fontweight='bold', pad=8, fontsize=9.4)
    axes[1].grid(axis='x', alpha=0.22)

    fig.suptitle('图 6：Protocol 1 子目标到达控制全家族对比、机制消融与潜空间-物理双分离配对效应（单种子 seed=6501）',
                 fontsize=11.6, fontweight='bold', y=1.02)
    fig.tight_layout()
    save_fig(fig, 'fig6_p1_subgoal_and_paired_latent')


# =============================================================================
# 图 7：Protocol 2 单步回溯、非平凡子集、T16 重试与 T17 三步重规划
# =============================================================================
def plot_fig7_p2(data: dict):
    p2 = data['p2_s65f']
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 5.6), gridspec_kw={'width_ratios': [1.08, 1.22]})

    # Panel A: 8 域均值四指标（前瞻 vs 事后严格分列）
    arms_a = [
        ('原B1 [b1_canon]\n(纯前瞻, 5k)', 'b1_canon_full', COL['b1_canon']),
        ('原B1 去门限\n(κ=0)', 'b1_canon_kap0', '#0284c7'),
        ('CF-JEPA 20k\n[8× Eq.6事后]', 'cf_jepa_20k_eq6', COL['cf20k_eq6']),
        ('CF-JEPA 20k\n[8× 纯前瞻]', 'cf_jepa_20k_prosp', COL['cf20k']),
        ('CF-JEPA 5k\n(Eq.6事后)', 'cf_jepa_5k_eq6', COL['cf5k_eq6']),
        ('CF-JEPA 5k\n(纯前瞻)', 'cf_jepa_5k_prosp', COL['cf5k']),
        ('LeWM 5k\n(纯前瞻)', 'lewm_canon', COL['lewm']),
        ('Fork-JEPA 5k\n(Alg.S2)', 'fork_jepa_canon', COL['fork']),
        ('原B1 接触置零\n(e_con:=0)', 'b1_canon_z0con', COL['z0con']),
        ('物理制动参考\n$A^0$ (Hold)', 'hold_a0', COL['hold']),
    ]

    x = np.arange(len(arms_a))
    w = 0.20
    m_1s = [p2[k]['summary']['oneshot_complete'] * 100 for _, k, _ in arms_a]
    m_nt = [p2[k]['summary']['oneshot_nontrivial_complete'] * 100 for _, k, _ in arms_a]
    m_t16 = [p2[k]['summary']['t16_any3_all'] * 100 for _, k, _ in arms_a]
    m_t17 = [p2[k]['summary']['t17_complete'] * 100 for _, k, _ in arms_a]

    axes[0].bar(x - 1.5 * w, m_1s, width=w, color='#2563eb', edgecolor='#1e293b', linewidth=0.35, label='1S 全集单次')
    axes[0].bar(x - 0.5 * w, m_nt, width=w, color='#0d9488', edgecolor='#1e293b', linewidth=0.35, label='1S 非平凡 (D_init≥0.2)')
    axes[0].bar(x + 0.5 * w, m_t16, width=w, color='#f59e0b', edgecolor='#1e293b', linewidth=0.35, label='T16 3次重试任一成功')
    axes[0].bar(x + 1.5 * w, m_t17, width=w, color='#dc2626', edgecolor='#1e293b', linewidth=0.35, label='T17 3步零样本重规划')

    hold_t17 = p2['hold_a0']['summary']['t17_complete'] * 100
    axes[0].axhline(hold_t17, color='#64748b', linestyle='--', linewidth=1.1, label=f'T17 物理制动基线 ({hold_t17:.2f}%)')

    for i in (0, 2, 5, 8):
        axes[0].text(x[i] - 0.5 * w, m_nt[i] + 1.4, f'{m_nt[i]:.1f}', ha='center', va='bottom',
                     fontsize=6.6, fontweight='bold', color='#0f766e',
                     bbox=dict(fc='white', ec='none', alpha=0.82, pad=0.5))
        axes[0].text(x[i] + 1.5 * w, m_t17[i] + 1.4, f'{m_t17[i]:.1f}', ha='center', va='bottom',
                     fontsize=6.6, fontweight='bold', color='#991b1b',
                     bbox=dict(fc='white', ec='none', alpha=0.82, pad=0.5))

    axes[0].set_xticks(x)
    axes[0].set_xticklabels([a[0] for a in arms_a], fontsize=7.0)
    axes[0].set_ylim(0, 84)
    axes[0].set_ylabel('成功率（%，8 域均值，每域 48 事件）')
    axes[0].set_title('A. Protocol 2 八域汇总（完整预算分母；所有外部基线 T17 均低于物理制动）',
                      fontweight='bold', pad=8, fontsize=9.5)
    axes[0].grid(axis='y', alpha=0.22)
    axes[0].legend(loc='upper right', ncol=2, frameon=True, facecolor='white', edgecolor='#e2e8f0', fontsize=7.1)

    # Panel B: 8 域逐域非平凡 1S 成功率（含初始已达标占比标注，凸显 PushT 瓶颈与 z0con==Hold）
    series_b = [
        ('原B1 [b1_canon] (纯前瞻)', 'b1_canon_full', COL['b1_canon']),
        ('CF-JEPA 20k [8× Eq.6]', 'cf_jepa_20k_eq6', COL['cf20k_eq6']),
        ('CF-JEPA 5k (纯前瞻)', 'cf_jepa_5k_prosp', COL['cf5k']),
        ('LeWM 5k', 'lewm_canon', COL['lewm']),
        ('Fork-JEPA 5k (Alg.S2)', 'fork_jepa_canon', COL['fork']),
        ('原B1 接触置零 / 制动 $A^0$ (重合)', 'b1_canon_z0con', COL['z0con']),
    ]
    xd = np.arange(len(DOMAINS))
    wd = 0.135
    for si, (lbl, k, col) in enumerate(series_b):
        vals = [p2[k]['per_domain'][d]['oneshot_nontrivial']['complete_only'] * 100 for d in DOMAINS]
        off = (si - (len(series_b) - 1) / 2.0) * wd
        bars = axes[1].bar(xd + off, vals, width=wd, color=col, edgecolor='#1e293b', linewidth=0.35, label=lbl)
        if si == 0:
            for b, v in zip(bars, vals):
                axes[1].text(b.get_x() + b.get_width() / 2, v + 1.3, f'{v:.1f}',
                             ha='center', va='bottom', fontsize=7.0, fontweight='bold', color='#0b559f')

    init_rates = [p2['b1_canon_full']['per_domain'][d]['init_lt02_rate'] * 100 for d in DOMAINS]
    axes[1].set_xticks(xd)
    axes[1].set_xticklabels([f'{DOM_SHORT_ZH[i]}\n(初达{init_rates[i]:.0f}%)' for i in range(len(DOMAINS))], fontsize=7.3)
    axes[1].set_ylim(0, 108)
    axes[1].set_ylabel('非平凡子集单次成功率（%，D_init ≥ 0.2）')
    axes[1].set_title('B. 八域非平凡子集 1S 对比（括号内为初始即达标比例；接触置零 8/8 域退化为 $A^0$）',
                      fontweight='bold', pad=8, fontsize=9.5)
    axes[1].grid(axis='y', alpha=0.22)
    axes[1].legend(loc='upper right', ncol=2, frameon=True, facecolor='white', edgecolor='#e2e8f0', fontsize=7.1)

    fig.suptitle('图 7：Protocol 2 反事实回溯、重试（T16）与三步重规划（T17）控制结果（仅归属原 B1，单种子 seed=6501）',
                 fontsize=11.6, fontweight='bold', y=1.02)
    fig.tight_layout()
    save_fig(fig, 'fig7_p2_rewind_retry_replan')


# =============================================================================
# 图 8：Protocol 3 冻结换模官方评测（左：严格二元官方终态成功率；右：4 域连续原生主分单列）
# =============================================================================
def plot_fig8_p3_official(data: dict):
    p3 = data['p3_s65f']
    pre_ecc = data['p3_b1_pre_ecc']
    cw3 = p3['b1_canon_cw3']['per_domain']

    # 拼装原 B1 的 8 域数据（显式标注 5 非 CW 来自 ECC 前日志，3 CW 来自 GPU0 JSON）
    b1_fin = [pre_ecc[d]['official_final_success_rate_exact'] * 100.0 for d in DOMAINS[:5]] + \
             [cw3[d]['official_final_success_rate'] * 100.0 for d in DOMAINS[5:]]
    b1_fin_macro = float(np.mean(b1_fin))  # exact 35.9375%
    b1_cont_nat = [pre_ecc['pusht']['official_native_primary_score_log1d'] * 100.0] + \
                  [cw3[d]['official_native_primary_score'] * 100.0 for d in DOMAINS[5:]]

    def _get_fin(key):
        d = p3[key]
        vals = [d['per_domain'][dom]['official_final_success_rate'] * 100.0 for dom in DOMAINS]
        return vals + [d['summary']['official_final_success_rate'] * 100.0]

    def _get_cont_nat(key):
        d = p3[key]['per_domain']
        return [d[dom]['official_native_primary_score'] * 100.0 for dom in ['pusht', 'cw_pushing', 'cw_picking', 'cw_stacking2']]

    models_p3 = [
        ('原B1 [b1_canon]* (5k, 1×)', b1_fin + [b1_fin_macro], b1_cont_nat, COL['b1_canon']),
        ('CF-JEPA 20k [8×预算]', _get_fin('cf_jepa_20k'), _get_cont_nat('cf_jepa_20k'), COL['cf20k']),
        ('LeWM 5k', _get_fin('lewm_canon'), _get_cont_nat('lewm_canon'), COL['lewm']),
        ('CF-JEPA 5k (1×)', _get_fin('cf_jepa_5k'), _get_cont_nat('cf_jepa_5k'), COL['cf5k']),
        ('Fork-JEPA 5k (Alg.S2)', _get_fin('fork_jepa_canon'), _get_cont_nat('fork_jepa_canon'), COL['fork']),
        ('离线先验 Prior Only (π_φ)', _get_fin('prior_only'), _get_cont_nat('prior_only'), COL['prior']),
        ('物理制动 Hold $A^0$', _get_fin('hold_a0'), _get_cont_nat('hold_a0'), COL['hold']),
        ('原B1 接触置零 (e_con:=0)', _get_fin('b1_canon_z0con'), _get_cont_nat('b1_canon_z0con'), COL['z0con']),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(16.8, 5.6), gridspec_kw={'width_ratios': [1.55, 1.0]})

    # Panel A: 严格二元官方终态成功率（全 8 域 + 8 域 Macro）
    x = np.arange(len(DOMAINS) + 1)
    w = 0.102
    for i, (lbl, fins, _, col) in enumerate(models_p3):
        off = (i - (len(models_p3) - 1) / 2.0) * w
        bars = axes[0].bar(x + off, fins, width=w, color=col, edgecolor='#1e293b', linewidth=0.3, label=lbl)
        if i == 0:
            for j, (b, v) in enumerate(zip(bars, fins)):
                axes[0].text(b.get_x() + b.get_width() / 2, v + 1.3, f'{v:.1f}',
                             ha='center', va='bottom', fontsize=6.9, fontweight='bold', color='#0b559f')

    axes[0].axvline(len(DOMAINS) - 0.5, color='#475569', linestyle='--', linewidth=0.9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(DOM_SHORT_ZH + ['8域\nMacro'], fontsize=7.8)
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel('严格二元官方终态成功率 Official Final Success (%)')
    axes[0].set_title('A. Protocol 3 冻结换模：严格二元官方终态成功率（同口径 8 域与 Macro，n=32，0 在线步）',
                      fontweight='bold', pad=8, fontsize=9.5)
    axes[0].grid(axis='y', alpha=0.22)
    axes[0].legend(loc='upper right', ncol=2, frameon=True, facecolor='white', edgecolor='#e2e8f0', fontsize=7.0)

    # Panel B: 4 个非二元连续原生主分域分列展示（明确不混称成功率，不跨异质指标取平均！）
    cont_doms = ['PushT\n(最大子步覆盖率)', 'CW三指推\n(连续分数得分)', 'CW三指抓\n(连续分数得分)', 'CW双块堆\n(连续分数得分)']
    xc = np.arange(len(cont_doms))
    wc = 0.102
    for i, (lbl, _, nats, col) in enumerate(models_p3):
        off = (i - (len(models_p3) - 1) / 2.0) * wc
        bars = axes[1].bar(xc + off, nats, width=wc, color=col, edgecolor='#1e293b', linewidth=0.3)
        if i == 0:
            for b, v in zip(bars, nats):
                axes[1].text(b.get_x() + b.get_width() / 2, v + 1.2, f'{v:.1f}',
                             ha='center', va='bottom', fontsize=7.0, fontweight='bold', color='#0b559f')

    axes[1].annotate('CW三指抓低分局限：\n原B1 1.9% < 制动 3.4%\n(0 在线步/窄抓取流形)',
                     xy=(2 - 3.5 * wc, b1_cont_nat[2] + 4.8), xytext=(1.45, 50.0),
                     arrowprops=dict(arrowstyle='->', color='#b91c1c', lw=0.95),
                     fontsize=7.1, color='#7f1d1d',
                     bbox=dict(boxstyle='round,pad=0.25', fc='#fef2f2', ec='#fca5a5'))
    axes[1].set_xticks(xc)
    axes[1].set_xticklabels(cont_doms, fontsize=8.0)
    axes[1].set_ylim(0, 74)
    axes[1].set_ylabel('官方连续原生任务主分（%，非二元成功率）')
    axes[1].set_title('B. 异质连续原生主分分域单列（覆盖率与分数得分分开解读，不混称成功率）',
                      fontweight='bold', pad=8, fontsize=9.5)
    axes[1].grid(axis='y', alpha=0.22)

    fig.text(0.5, -0.025,
             '*注：原 B1 (b1_canon) 5 个非 CW 域来自 GPU2 ECC 故障前已完成日志，CW3 来自 0-ECC GPU0 JSON，单 JSON 全 8 域洁净复现及 20k 在线闭环均进行中；所有 8 组共享完全相同的冻结 (W_ψ, π_φ) 与 phitb=0.15。',
             ha='center', fontsize=7.6, color='#334155')
    fig.suptitle('图 8：Protocol 3 冻结世界模型替换官方评测（仅归属原 B1 与规范外部基线，单种子 seed=6501）',
                 fontsize=11.6, fontweight='bold', y=1.02)
    fig.tight_layout()
    save_fig(fig, 'fig8_p3_frozen_wmswap_official')


def build_extracted_summary(data: dict) -> dict:
    """生成可供报告核验与审计追踪的结构化 JSON 摘要与来源文件索引。"""
    source_index = []
    for rel in sorted(SOURCE_FILES_USED):
        p = ROOT / rel
        source_index.append(dict(
            path=rel,
            bytes=p.stat().st_size,
            sha256_16=sha256_short(p),
        ))

    p3 = data['p3_s65f']
    pre = data['p3_b1_pre_ecc']
    cw3 = p3['b1_canon_cw3']['per_domain']
    b1_p3_fin_exact = float(np.mean(
        [pre[d]['official_final_success_rate_exact'] for d in DOMAINS[:5]] +
        [cw3[d]['official_final_success_rate'] for d in DOMAINS[5:]]
    ))
    b1_p3_fin_log1d = float(np.mean(
        [pre[d]['official_final_success_rate_log1d'] for d in DOMAINS[:5]] +
        [cw3[d]['official_final_success_rate'] for d in DOMAINS[5:]]
    ))
    b1_p3_nat_comp = float(np.mean(
        [pre[d]['official_native_primary_score_log1d'] for d in DOMAINS[:5]] +
        [cw3[d]['official_native_primary_score'] for d in DOMAINS[5:]]
    ))

    # 汇总核心模型指标，便于自动化一致性脚本核对
    uc_summary = {}
    for k in [
        'b1_canon', 'b1_canon_hard0', 'b1_numerics_min', 'b1_no_dom_emb_hdrop', 'b1_combo',
        'b1_l4_true4loss', 'b1_single_gru', 'b1_simple_gate_noprior', 'b1_no_dom_emb', 'b1_no_dom_emb_phys_abd',
        'ab_v92_no_inv', 'spartan_h5fix', 'cjepa_h5fix', 'ncii_h5fix',
        'cf_jepa_canon_5k_prospective', 'cf_jepa_canon_5k_eq6',
        'cf_jepa_canon_20k_prospective', 'cf_jepa_canon_20k_eq6',
        'lewm_canon', 'fork_jepa_canon', 'fork_jepa_s65d_5k_matched',
    ]:
        r = get_uc_record(data, k)
        d1, d5 = r['dynamics_summary']['H1'], r['dynamics_summary']['H5']
        sw = r['contact_switch_strata']['summary']
        if r['has_native_contact_gate']:
            cx = r['contact_native_max']['summary']['H1']
            cm = r['contact_native_mean']['summary']['H1']
            contact_info = dict(
                mode='native_gate',
                ee_to_obj_max_auroc=cx['ee_to_obj_auroc'],
                ee_to_obj_max_ap=cx['ee_to_obj_ap'],
                ee_to_obj_mean_auroc=cm['ee_to_obj_auroc'],
                ee_to_obj_mean_ap=cm['ee_to_obj_ap'],
                obj_to_ee_max_auroc=cx['obj_to_ee_auroc'],
                obj_to_ee_max_ap=cx['obj_to_ee_ap'],
                obj_obj_max_auroc=cx.get('obj_obj_sym_auroc'),
                obj_obj_max_ap=cx.get('obj_obj_sym_ap'),
                all_legal_max_ap=cx['all_legal_sym_ap'],
                branch_rewire_acc=cx.get('branch_rewire_acc'),
                exact_zero_ee_obj_frac=cx.get('exact_zero_ee_obj_frac'),
            )
        else:
            cp = r['contact_pred_prox']['summary']['H1']
            contact_info = dict(
                mode='pred_prox',
                ee_to_obj_max_auroc=cp['ee_obj_auroc'],
                ee_to_obj_max_ap=cp['ee_obj_ap'],
                obj_obj_max_auroc=cp['obj_obj_auroc'],
                obj_obj_max_ap=cp['obj_obj_ap'],
                all_legal_max_ap=cp['all_legal_ap'],
            )
        uc_summary[k] = dict(
            source=r['source'],
            H1_Passive_PosEff_R2=d1['Passive_PosEff_R2'],
            H1_Passive_PosDisp_R2=d1['Passive_PosDisp_R2'],
            H5_Passive_PosEff_R2=d5['Passive_PosEff_R2'],
            H5_Passive_PosDisp_R2=d5['Passive_PosDisp_R2'],
            H1_AnySwitch_R2=sw['H1']['any_contact_switch']['pos_eff_r2'],
            H5_AnySwitch_R2=sw['H5']['any_contact_switch']['pos_eff_r2'],
            contact=contact_info,
        )

    return dict(
        generated_at='2026-12-25',
        seed=6501,
        source_files_count=len(source_index),
        source_files=source_index,
        proximity_reference_H1=data['ub']['proximity_reference']['summary']['H1'],
        proximity_reference_H5=data['ub']['proximity_reference']['summary']['H5'],
        unified_contact_and_dynamics=uc_summary,
        e5_val_s65f=data['e5_val_s65f'],
        p1_s65f_summary={k: v['summary'] for k, v in data['p1_s65f'].items()},
        p1_s65g_summary={k: v['summary'] for k, v in data['p1_s65g'].items()},
        p2_s65f_summary={k: v['summary'] for k, v in data['p2_s65f'].items()},
        p3_s65f_summary={
            **{k: v['summary'] for k, v in data['p3_s65f'].items()},
            'b1_canon_combined_8dom': dict(
                official_final_success_rate_exact_n32=b1_p3_fin_exact,
                official_final_success_rate_log1d_mean=b1_p3_fin_log1d,
                heterogeneous_native_composite_mean=b1_p3_nat_comp,
                provenance='5 non-CW doms from pre-ECC GPU2 log + 3 CW doms from GPU0 JSON; single-JSON 8-dom rerun in progress',
            ),
        },
        stage65g_queue_status=dict(
            updated_at=data['q65g'].get('updated_at'),
            running=[j['id'] for j in data['q65g']['jobs'] if j.get('status') == 'running'],
            pending=[j['id'] for j in data['q65g']['jobs'] if j.get('status') == 'pending'],
            completed_count=sum(1 for j in data['q65g']['jobs'] if j.get('status') == 'completed'),
        ),
    )


def main():
    data = extract_all_data()
    plot_fig1_unified_contact(data)
    plot_fig2_counterfactual_r2(data)
    plot_fig3_switch_and_e5(data)
    plot_fig4_physics_and_expB(data)
    plot_fig5_pareto_and_twohop(data)
    plot_fig6_p1_and_paired_latent(data)
    plot_fig7_p2(data)
    plot_fig8_p3_official(data)

    summary = build_extracted_summary(data)
    out_json = OUT_DIR / 'data_summary_extracted.json'
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'[SAVED] {out_json.relative_to(ROOT)} (indexed {summary["source_files_count"]} source files)')


if __name__ == '__main__':
    main()
