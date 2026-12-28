"""Regenerate overlap-free Chinese figures + 3rd Unified Contact / Per-Domain Phys-OOD figure + SOURCE_MANIFEST.json for Stage 65g (Seed 6501).

Strictly driven by verified on-disk JSONs under `results/stage65g/` (ZERO fabricated values).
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
RES_65G = ROOT / 'results/stage65g'
REP_65G = ROOT / 'reports/stage65g'
REP_65G.mkdir(parents=True, exist_ok=True)

DOMS = [
    'fetch_push', 'fetch_slide', 'ogbench_single', 'ogbench_double',
    'pusht', 'cw_pushing', 'cw_picking', 'cw_stacking2',
]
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
CANON_ORDER = [
    'b1_canon', 'b1_no_dom_emb', 'b1_no_dom_emb_phys_abd',
    'b1_nodom_oldfixed_20k', 'b1_nodom_oldphys_5k', 'b1_nodom_5xphys_5k', 'b1_nodom_5xphys_20k',
    'b1_oldfixed_20k', 'b1_oldphys_5k', 'b1_5xphys_5k', 'b1_5xphys_20k',
]
LBL_MAP = {
    'b1_canon': 'b1_canon\n(1x固定, 5k)',
    'b1_no_dom_emb': 'b1_nodom\n(1x固定, 5k)',
    'b1_no_dom_emb_phys_abd': 'b1_nodom_abd\n(1x固定, 5k)',
    'b1_nodom_oldfixed_20k': 'b1_nodom\n1x固定, 20k',
    'b1_nodom_oldphys_5k': 'b1_nodom\n1x随机, 5k',
    'b1_nodom_5xphys_5k': 'b1_nodom\n5x随机, 5k',
    'b1_nodom_5xphys_20k': 'b1_nodom\n5x随机, 20k',
    'b1_oldfixed_20k': 'b1_canon\n1x固定, 20k',
    'b1_oldphys_5k': 'b1_canon\n1x随机, 5k',
    'b1_5xphys_5k': 'b1_canon\n5x随机, 5k',
    'b1_5xphys_20k': 'b1_canon\n5x随机, 20k',
}
SHORT_Y_MAP = {
    'b1_canon': 'b1_canon (1x固定, 5k)',
    'b1_no_dom_emb': 'b1_nodom (1x固定, 5k)',
    'b1_no_dom_emb_phys_abd': 'b1_nodom_phys_abd (1x固定, 5k)',
    'b1_nodom_oldfixed_20k': 'b1_nodom (1x固定, 20k 负对照)',
    'b1_nodom_oldphys_5k': 'b1_nodom (1x随机物理, 5k)',
    'b1_nodom_5xphys_5k': 'b1_nodom (5x随机物理, 5k)',
    'b1_nodom_5xphys_20k': 'b1_nodom (5x随机物理, 20k)',
    'b1_oldfixed_20k': 'b1_canon (1x固定, 20k 负对照)',
    'b1_oldphys_5k': 'b1_canon (1x随机物理, 5k)',
    'b1_5xphys_5k': 'b1_canon (5x随机物理, 5k)',
    'b1_5xphys_20k': 'b1_canon (5x随机物理, 20k)',
}

_CJK_FONT = 'DejaVu Sans'
for _fp in (
    Path('/home/kailais/.local/share/fonts/NotoSansCJKsc-Regular.otf'),
    Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'),
    Path('/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc'),
):
    if _fp.exists():
        fm.fontManager.addfont(str(_fp))
        _CJK_FONT = fm.FontProperties(fname=str(_fp)).get_name()
        break

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = [_CJK_FONT, 'Noto Sans CJK SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 200


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def make_fig1_part1(p1: dict):
    arm_order = [
        'b1_canon__phys_term',
        'b1_canon__phys_s65f',
        'b1_canon__metric_latent_term',
        'b1_canon__crl_latent_term',
        'b1_canon__crl_latent_valw',
        'lewm_canon__native_latent_term',
        'lewm_canon__phys_term',
        'fork_jepa_canon__native_latent_term',
        'fork_jepa_canon__phys_term',
    ]
    arm_lbls = [
        'b1_canon\n物理终态', 'b1_canon\n物理(65f)', 'b1_canon\nMetric潜距',
        'b1_canon\nCRL潜距', 'b1_canon\nCRL+ValW',
        'LeWM\n原生潜距', 'LeWM\n物理终态', 'ForkJEPA\n原生潜距', 'ForkJEPA\n物理终态',
    ]
    early = [p1['arm_summaries'][a]['early_stop_subgoal_success'] * 100.0 for a in arm_order]
    strict = [p1['arm_summaries'][a]['strict_final_subgoal_success'] * 100.0 for a in arm_order]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(16.2, 5.5), gridspec_kw={'width_ratios': [1.08, 1.0]})

    xs = np.arange(len(arm_order))
    w = 0.36
    b1 = ax0.bar(xs - w / 2, early, width=w, color='#2563eb', label='预算内曾到达 (10 块)')
    b2 = ax0.bar(xs + w / 2, strict, width=w, color='#059669', label='严格终态达标 (第 10 块)')
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax0.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f'{h:.1f}%', ha='center', va='bottom', fontsize=7.0)
    ax0.set_xticks(xs)
    ax0.set_xticklabels(arm_lbls, fontsize=7.6)
    ax0.set_ylim(0, 82.0)
    ax0.set_ylabel('8 域子目标到达率均值 (%)', fontsize=9.2)
    ax0.set_title('(a) P1 配对子目标可达性对比（50 回合 × 8 域，seed=6501）', fontsize=10.0, fontweight='bold')
    ax0.legend(fontsize=8.2, loc='upper right')
    ax0.grid(axis='y', alpha=0.28)

    pairs = p1['paired_comparisons']
    pair_specs = [
        ('b1_canon__metric_latent_term__vs__b1_canon__phys_term', 'b1: Metric潜距 − 物理', '#ea580c'),
        ('b1_canon__crl_latent_term__vs__b1_canon__phys_term', 'b1: CRL潜距 − 物理', '#7c3aed'),
        ('b1_canon__crl_latent_valw__vs__b1_canon__phys_term', 'b1: CRL+ValW − 物理', '#0891b2'),
        ('lewm_canon__native_latent_term__vs__lewm_canon__phys_term', 'LeWM: 原生潜距 − 物理', '#dc2626'),
        ('fork_jepa_canon__native_latent_term__vs__fork_jepa_canon__phys_term', 'ForkJEPA: 原生潜距 − 物理', '#16a34a'),
    ]
    xd = np.arange(len(DOMS))
    bw = 0.78 / len(pair_specs)
    for pi, (pk, lbl, col) in enumerate(pair_specs):
        deltas = [pairs[pk]['per_domain'][d]['strict_final']['delta_mean'] * 100.0 for d in DOMS]
        off = (pi - (len(pair_specs) - 1) / 2.0) * bw
        ax1.bar(xd + off, deltas, width=bw, label=lbl, color=col)
    ax1.axhline(0.0, color='#111827', linewidth=0.9)
    ax1.set_xticks(xd)
    ax1.set_xticklabels([DOM_ZH[d] for d in DOMS], fontsize=8.0, rotation=18, ha='right')
    ax1.set_ylim(-60.0, 35.0)
    ax1.set_ylabel('严格终态配对差值（潜空间 − 物理，pp）', fontsize=9.2)
    ax1.set_title('(b) 各域严格终态配对差值（百分点 pp）', fontsize=10.0, fontweight='bold')
    ax1.legend(fontsize=7.3, loc='upper center', ncol=2, frameon=True, framealpha=0.92)
    ax1.grid(axis='y', alpha=0.28)

    fig.tight_layout()
    out_p = REP_65G / 'fig_part1_latent_vs_phys_p1_s65g.png'
    fig.savefig(out_p, bbox_inches='tight')
    plt.close(fig)
    return out_p


def make_fig2_part2_scale(p2: dict):
    models = [m for m in CANON_ORDER if m in p2['models']]
    xs = np.arange(len(models))
    x_labels = [LBL_MAP[m] for m in models]

    fig, axes = plt.subplots(2, 2, figsize=(23.0, 9.8))
    w = 0.27

    for col_idx, H in enumerate(('H1', 'H5')):
        ax = axes[0, col_idx]
        nom_v = [p2['models'][m]['nominal_test']['summary'][H]['Passive_PosEff_R2'] * 100.0 for m in models]
        pid_v = [p2['models'][m]['phys_id_test']['summary'][H]['Passive_PosEff_R2'] * 100.0 for m in models]
        pood_v = [p2['models'][m]['phys_ood_test']['summary'][H]['Passive_PosEff_R2'] * 100.0 for m in models]
        for off, vals, lbl, col in (
            (-w, nom_v, '名义固定物理测试 (Nominal)', '#1d4ed8'),
            (0.0, pid_v, '物理内插测试 (Phys-ID)', '#0891b2'),
            (w, pood_v, '未见物理外推测试 (Phys-OOD)', '#d97706'),
        ):
            bars = ax.bar(xs + off, vals, width=w * 0.94, label=lbl, color=col)
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.7, f'{h:.1f}', ha='center', va='bottom', fontsize=6.6)
        ax.axvline(2.5, color='#94a3b8', linestyle=':', linewidth=1.0)
        ax.axvline(6.5, color='#94a3b8', linestyle=':', linewidth=1.0)
        ax.set_xticks(xs)
        ax.set_xticklabels(x_labels, fontsize=7.8)
        ymax = max(nom_v + pid_v + pood_v)
        ax.set_ylim(0, ymax * 1.24 + 3.0)
        ax.set_ylabel(f'{H} 被动物体位置效应 R² (%)', fontsize=9.2)
        ax.set_title(f'{H} 8域反事实位置效应 R²（名义 vs 物理内插 vs 未见物理外推）', fontsize=10.3, fontweight='bold')
        ax.legend(fontsize=8.0, loc='upper right')
        ax.grid(axis='y', alpha=0.28)

    w2 = 0.34
    for col_idx, H in enumerate(('H1', 'H5')):
        ax = axes[1, col_idx]
        id_r2 = [p2['models'][m]['expB_v2']['interaction_summary'][H]['id_full_obj_eff_r2'] * 100.0 for m in models]
        ood_r2 = [p2['models'][m]['expB_v2']['interaction_summary'][H]['frozen_phys_mean_full_obj_eff_r2'] * 100.0 for m in models]
        ip_vals = [p2['models'][m]['expB_v2']['interaction_summary'][H]['I_hist_phys_obj_eff'] for m in models]
        zs_vals = [p2['models'][m]['expB_v2']['interaction_summary'][H]['zswap_phys_obj_disp'] for m in models]
        b_id = ax.bar(xs - w2 / 2 - 0.02, id_r2, width=w2, color='#0f766e', label=f'实验B v2 分布内 ID {H} R² (%)')
        b_ood = ax.bar(xs + w2 / 2 + 0.02, ood_r2, width=w2, color='#7c3aed', label=f'实验B v2 未见物理 OOD {H} R² (%)')
        for bar in b_id:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.7, f'{h:.1f}%', ha='center', va='bottom', fontsize=6.9)
        for bar, ip, zs in zip(b_ood, ip_vals, zs_vals):
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2, h + 0.7,
                f'{h:.1f}%\nIp={ip:+.3f}\nz={zs:+.4f}',
                ha='center', va='bottom', fontsize=6.2,
            )
        ax.axvline(2.5, color='#94a3b8', linestyle=':', linewidth=1.0)
        ax.axvline(6.5, color='#94a3b8', linestyle=':', linewidth=1.0)
        ax.set_xticks(xs)
        ax.set_xticklabels(x_labels, fontsize=7.8)
        ymax = max(id_r2 + ood_r2)
        ax.set_ylim(0, ymax * 1.42 + 4.5)
        ax.set_ylabel(f'留出实验 B v2 {H} 物体效应 R² (%)', fontsize=9.2)
        ax.set_title(f'冻结留出实验 B v2（{H}：4域 ID vs 3域未见质量/摩擦 OOD）', fontsize=10.3, fontweight='bold')
        ax.legend(fontsize=8.0, loc='upper right')
        ax.grid(axis='y', alpha=0.28)

    fig.tight_layout()
    out_p = REP_65G / 'fig_part2_scale_phys_expB_s65g.png'
    fig.savefig(out_p, bbox_inches='tight')
    plt.close(fig)
    return out_p


def make_fig3_contact_and_per_domain(p2: dict):
    """图 3：全部 11 臂统一因果接触图发现指标 + 8 域 Phys-OOD H1 反事实位置效应 R² 热力图。"""
    models = [m for m in CANON_ORDER if m in p2['models']]
    xs = np.arange(len(models))
    x_labels = [LBL_MAP[m] for m in models]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(17.4, 6.4), gridspec_kw={'width_ratios': [1.18, 1.0]})

    # (a) Unified contact discovery across all 11 arms
    max_eo_ap = [p2['models'][m]['nominal_unified_contact']['H1_max_ee_to_obj_ap'] * 100.0 for m in models]
    mean_eo_ap = [p2['models'][m]['nominal_unified_contact']['H1_mean_ee_to_obj_ap'] * 100.0 for m in models]
    all_leg_ap = [p2['models'][m]['nominal_unified_contact']['H1_max_all_legal_ap'] * 100.0 for m in models]
    max_eo_au = [p2['models'][m]['nominal_unified_contact']['H1_max_ee_to_obj_auroc'] * 100.0 for m in models]

    w = 0.25
    b1 = ax0.bar(xs - w, mean_eo_ap, width=w, color='#1d4ed8', label='Mean EE→OBJ AP (%)')
    b2 = ax0.bar(xs, max_eo_ap, width=w, color='#0ea5e9', label='Max EE→OBJ AP (%)')
    b3 = ax0.bar(xs + w, all_leg_ap, width=w, color='#10b981', label='全合法边 All-Legal AP (%)')
    ax0.plot(xs, max_eo_au, 'o-', color='#dc2626', linewidth=1.7, markersize=5, label='Max EE→OBJ AUROC (%)')
    for i, v in enumerate(max_eo_au):
        ax0.text(i, v + 0.9, f'{v:.1f}', ha='center', va='bottom', fontsize=6.6, color='#b91c1c')
    for bar in b3:
        h = bar.get_height()
        ax0.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f'{h:.1f}', ha='center', va='bottom', fontsize=6.2, color='#065f46')
    ax0.axvline(2.5, color='#94a3b8', linestyle=':', linewidth=1.0)
    ax0.axvline(6.5, color='#94a3b8', linestyle=':', linewidth=1.0)
    ax0.set_xticks(xs)
    ax0.set_xticklabels(x_labels, fontsize=7.0, rotation=22, ha='right')
    ax0.set_ylim(55.0, 105.0)
    ax0.set_ylabel('无监督统一接触发现指标 (%)', fontsize=9.2)
    ax0.set_title('(a) 全部 11 臂 H1 统一因果接触图发现（无监督门控 AP & AUROC）', fontsize=10.0, fontweight='bold')
    ax0.legend(fontsize=7.3, loc='upper center', ncol=2, frameon=True, framealpha=0.92)
    ax0.grid(axis='y', alpha=0.28)

    # (b) Per-domain Phys-OOD H1 PosEff R2 heatmap
    mat = np.zeros((len(models), len(DOMS)))
    for i, m in enumerate(models):
        for j, d in enumerate(DOMS):
            mat[i, j] = p2['models'][m]['phys_ood_test']['per_domain'][d]['H1']['Passive_PosEff_R2'] * 100.0
    im = ax1.imshow(mat, cmap='RdYlGn', aspect='auto', vmin=-15.0, vmax=88.0)
    ax1.set_xticks(np.arange(len(DOMS)))
    ax1.set_xticklabels([DOM_ZH[d] for d in DOMS], fontsize=8.0, rotation=22, ha='right')
    ax1.set_yticks(np.arange(len(models)))
    ax1.set_yticklabels([SHORT_Y_MAP[m] for m in models], fontsize=7.8)
    for i in range(len(models)):
        for j in range(len(DOMS)):
            v = mat[i, j]
            tc = 'white' if (v >= 65.0 or v <= -8.0) else '#111827'
            ax1.text(j, i, f'{v:+.1f}%', ha='center', va='center', fontsize=6.8, color=tc, fontweight='bold' if v >= 50.0 else 'normal')
    ax1.axhline(2.5, color='#111827', linewidth=0.9)
    ax1.axhline(6.5, color='#111827', linewidth=0.9)
    cb = fig.colorbar(im, ax=ax1, fraction=0.042, pad=0.02)
    cb.set_label('Phys-OOD H1 位置效应 R² (%)', fontsize=8.5)
    ax1.set_title('(b) 全部 11 臂 8 物理域未见外推 Phys-OOD H1 PosEff R² 逐域热力图', fontsize=10.0, fontweight='bold')

    fig.tight_layout()
    out_p = REP_65G / 'fig_part2_contact_and_per_domain_s65g.png'
    fig.savefig(out_p, bbox_inches='tight')
    plt.close(fig)
    return out_p


def write_source_manifest():
    files = [
        ('part1_paired_summary', RES_65G / 'part1_paired_summary_s6501.json'),
        ('part1_functional_gate', RES_65G / 'part1_functional_gate.json'),
        ('part1_latent_verify', RES_65G / 'part1_latent_verify_s65g.json'),
        ('dataset_5x_audit', RES_65G / 'dataset_5x_audit_s65g.json'),
        ('part2_scale_phys_eval', RES_65G / 'part2_scale_phys_eval_s6501.json'),
        ('gpu5_ecc_trace', RES_65G / 'gpu5_ecc_trace_s65g.json'),
        ('queue_state', RES_65G / 'queue_state_s65g.json'),
    ]
    entries = []
    for role, fp in files:
        if not fp.exists():
            continue
        entries.append(dict(
            role=role,
            path=str(fp.relative_to(ROOT)),
            bytes=fp.stat().st_size,
            mtime=datetime.datetime.fromtimestamp(fp.stat().st_mtime).strftime('%Y-%m-%d %H:%M:%S +08'),
            sha256=_sha256(fp),
        ))
    manifest = dict(
        title='Stage 65g 终期完结报告（9/9 第一部分 + 11/11 第二部分 5k/20k 全部模型）数据源清单（Seed 6501）',
        generated_at=datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S +08'),
        seed=6501,
        all_19_jobs_completed=True,
        n_part1_arms=9,
        n_part2_models=11,
        source_files=entries,
    )
    mp = REP_65G / 'SOURCE_MANIFEST.json'
    mp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return mp


def main():
    p1 = json.loads((RES_65G / 'part1_paired_summary_s6501.json').read_text(encoding='utf-8'))
    p2 = json.loads((RES_65G / 'part2_scale_phys_eval_s6501.json').read_text(encoding='utf-8'))
    f1 = make_fig1_part1(p1)
    f2 = make_fig2_part2_scale(p2)
    f3 = make_fig3_contact_and_per_domain(p2)
    mp = write_source_manifest()
    print('[STAGE65G-FINAL-PLOTS] Generated:', [str(x) for x in (f1, f2, f3, mp)])


if __name__ == '__main__':
    main()
