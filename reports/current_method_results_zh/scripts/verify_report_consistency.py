#!/usr/bin/env python3
"""自动化校验中文研究总报告的链接、数学公式规范、JSON 数值一致性、模型归属隔离与图表文件完整性。"""

import json
import re
import sys
from pathlib import Path

ROOT = Path('/NFS/T5/kailais/others/WM/whatif-pushing')
REPORT_DIR = ROOT / 'reports/current_method_results_zh'
REPORT_MD = REPORT_DIR / 'current_method_and_results_report_zh.md'
SUMMARY_JSON = REPORT_DIR / 'data_summary_extracted.json'
FIG_DIR = REPORT_DIR / 'figures'

EXPECTED_FIGS = [
    'fig1_unified_contact_ap_auroc',
    'fig2_counterfactual_r2_and_displacement',
    'fig3_contact_switch_and_paired_e5',
    'fig4_physics_id_ood_and_expB',
    'fig5_b1_pareto_and_twohop',
    'fig6_p1_subgoal_and_paired_latent',
    'fig7_p2_rewind_retry_replan',
    'fig8_p3_frozen_wmswap_official',
]


def main():
    errors = []
    text = REPORT_MD.read_text(encoding='utf-8')
    lines = text.splitlines()
    data = json.loads(SUMMARY_JSON.read_text(encoding='utf-8'))

    # 1. 核验全部 8 组 PNG/PDF 图件文件完整性
    for stem in EXPECTED_FIGS:
        png = FIG_DIR / f'{stem}.png'
        pdf = FIG_DIR / f'{stem}.pdf'
        if not png.is_file() or png.stat().st_size < 10_000:
            errors.append(f'缺失或异常 PNG: {png}')
        elif png.read_bytes()[:8] != b'\x89PNG\r\n\x1a\n':
            errors.append(f'PNG 魔数校验失败: {png}')
        if not pdf.is_file() or pdf.stat().st_size < 5_000:
            errors.append(f'缺失或异常 PDF: {pdf}')
        elif not pdf.read_bytes().startswith(b'%PDF-'):
            errors.append(f'PDF 文件头校验失败: {pdf}')

    # 2. 核验 Markdown 全部相对链接与图片链接可达性
    link_pat = re.compile(r'!?\[[^\]]*\]\(([^)]+)\)')
    links = link_pat.findall(text)
    checked_links = 0
    for target in links:
        if target.startswith(('http://', 'https://', '#')):
            continue
        clean = target.split('#', 1)[0]
        resolved = (REPORT_DIR / clean).resolve()
        checked_links += 1
        if not resolved.exists():
            errors.append(f'失效相对链接: {target} -> {resolved}')
        if not str(resolved).startswith(str(ROOT.resolve())):
            errors.append(f'链接越出仓库目录: {target}')

    # 3. 核验数学公式渲染规范（零代码块包裹公式、$$ 前后空行、行内 $ 配对、零 \mathbb{1}）
    if '```' in text:
        errors.append('检测到三反引号代码块（请核实绝无数学公式位于代码块中）')
    if r'\mathbb{1}' in text:
        errors.append(r'检测到不兼容宏 \mathbb{1}，应改为 \mathbb{I}')

    in_display = False
    display_blocks = 0
    inline_math_count = 0
    for idx, line in enumerate(lines, 1):
        s = line.strip()
        if s.startswith('$$') and s.endswith('$$') and len(s) > 2:
            display_blocks += 1
            if idx > 1 and lines[idx - 2].strip() != '':
                errors.append(f'L{idx} 独立公式块前缺少空行')
            if idx < len(lines) and lines[idx].strip() != '':
                errors.append(f'L{idx} 独立公式块后缺少空行')
            continue
        if s == '$$':
            if not in_display:
                in_display = True
                display_blocks += 1
                if idx > 1 and lines[idx - 2].strip() != '':
                    errors.append(f'L{idx} 多行公式块前缺少空行')
            else:
                in_display = False
                if idx < len(lines) and lines[idx].strip() != '':
                    errors.append(f'L{idx} 多行公式块后缺少空行')
            continue
        if not in_display:
            # 去掉反引号内片段后检查行内 $ 数量是否为偶数
            no_code = re.sub(r'`[^`]*`', '', line)
            dollars = re.findall(r'(?<!\\)\$', no_code)
            if len(dollars) % 2 != 0:
                errors.append(f'L{idx} 行内 $ 数量不配对: {line[:80]}')
            inline_math_count += len(dollars) // 2
    if in_display:
        errors.append('存在未闭合的 $$ 独立公式块')

    # 4. 核验核心数值与 JSON 严格一致
    uc = data['unified_contact_and_dynamics']
    p1 = data['p1_s65f_summary']
    p2 = data['p2_s65f_summary']
    p3 = data['p3_s65f_summary']
    e5 = data['e5_val_s65f']

    expected_tokens = [
        # 接触参考线与核心 AP/AUROC
        f"{data['proximity_reference_H1']['gt_pose_ee_obj_auroc']:.3f} / {data['proximity_reference_H1']['gt_pose_ee_obj_ap']:.3f}",
        f"{data['proximity_reference_H1']['root_pose_ee_obj_auroc']:.3f} / {data['proximity_reference_H1']['root_pose_ee_obj_ap']:.3f}",
        f"{uc['b1_canon']['contact']['ee_to_obj_max_auroc']:.3f} / {uc['b1_canon']['contact']['ee_to_obj_max_ap']:.3f}",
        f"{uc['b1_no_dom_emb_hdrop']['contact']['obj_obj_max_auroc']:.3f} / {uc['b1_no_dom_emb_hdrop']['contact']['obj_obj_max_ap']:.3f}",
        f"{uc['b1_l4_true4loss']['contact']['ee_to_obj_max_auroc']:.3f} / {uc['b1_l4_true4loss']['contact']['ee_to_obj_max_ap']:.3f}",
        # 反事实 R²（含关键负 R² 全量核对）
        f"{uc['b1_canon']['H1_Passive_PosEff_R2']*100:+.2f}%",
        f"{uc['b1_canon']['H5_Passive_PosEff_R2']*100:+.2f}%",
        f"{uc['cf_jepa_canon_5k_prospective']['H1_Passive_PosEff_R2']*100:+.2f}%",
        f"{uc['cf_jepa_canon_20k_prospective']['H1_Passive_PosEff_R2']*100:+.2f}%",
        f"{uc['lewm_canon']['H1_Passive_PosEff_R2']*100:+.2f}%",
        f"{uc['fork_jepa_canon']['H1_Passive_PosEff_R2']*100:+.2f}%",
        f"{uc['fork_jepa_canon']['H1_Passive_PosDisp_R2']*100:+.2f}%",
        f"{uc['fork_jepa_canon']['H5_Passive_PosDisp_R2']*100:+.2f}%",
        # E5
        f"{e5['b1_canon']['mean_rmse_contrast_scaled']:.4f}",
        f"{e5['b1_canon_z0con']['mean_rmse_contrast_scaled']:.4f}",
        f"{e5['cf_jepa_5k']['mean_rmse_contrast_scaled']:.4f}",
        f"{e5['cf_jepa_20k']['mean_rmse_contrast_scaled']:.4f}",
        # P1
        f"{p1['b1_canon_full']['early_stop_subgoal_success']*100:.2f}% / {p1['b1_canon_full']['strict_final_subgoal_success']*100:.2f}%",
        f"{p1['b1_canon_nohist']['early_stop_subgoal_success']*100:.2f}% / {p1['b1_canon_nohist']['strict_final_subgoal_success']*100:.2f}%",
        f"{p1['b1_canon_z0con']['early_stop_subgoal_success']*100:.2f}% / {p1['b1_canon_z0con']['strict_final_subgoal_success']*100:.2f}%",
        f"{p1['cf_jepa_20k']['early_stop_subgoal_success']*100:.2f}% / {p1['cf_jepa_20k']['strict_final_subgoal_success']*100:.2f}%",
        # P2
        f"{p2['b1_canon_full']['oneshot_complete']*100:.2f}%",
        f"{p2['b1_canon_full']['oneshot_nontrivial_complete']*100:.2f}%",
        f"{p2['b1_canon_full']['t16_any3_all']*100:.2f}%",
        f"{p2['b1_canon_full']['t17_complete']*100:.2f}%",
        f"{p2['b1_canon_z0con']['oneshot_nontrivial_complete']*100:.2f}%",
        f"{p2['cf_jepa_20k_eq6']['oneshot_complete']*100:.2f}%",
        f"{p2['cf_jepa_5k_prosp']['oneshot_complete']*100:.2f}%",
        # P3
        f"{p3['b1_canon_combined_8dom']['official_final_success_rate_exact_n32']*100:.2f}%",
        f"{p3['b1_canon_z0con']['official_final_success_rate']*100:.2f}%",
        f"{p3['cf_jepa_20k']['official_final_success_rate']*100:.2f}%",
        f"{p3['lewm_canon']['official_final_success_rate']*100:.2f}%",
        f"{p3['cf_jepa_5k']['official_final_success_rate']*100:.2f}%",
        f"{p3['fork_jepa_canon']['official_final_success_rate']*100:.2f}%",
        f"{p3['prior_only']['official_final_success_rate']*100:.2f}%",
        f"{p3['hold_a0']['official_final_success_rate']*100:.2f}%",
    ]
    for tok in expected_tokens:
        if tok not in text:
            errors.append(f'报告中未匹配到 JSON 关键数值: {tok}')

    # 5. 核验科学表述与模型归属护栏
    for banned in ('全面碾压', '结构证明'):
        if banned in text:
            errors.append(f'检测到超证据禁用表述: {banned}')
    if text.count('未测') < 8:
        errors.append('未测项标注次数偏少，请检查控制表未测变体标注')
    if '进行中' not in text or 'b1_nodom_5xphys_5k' not in text:
        errors.append('缺少 5× 数据训练进行中状态披露')
    if '尚未公开' not in text:
        errors.append('缺少 Fork-JEPA 官方代码尚未公开披露')

    # 6. 核验全部 64 个来源文件存在
    for sf in data['source_files']:
        if not (ROOT / sf['path']).is_file():
            errors.append(f"来源索引文件缺失: {sf['path']}")

    print(f'[VERIFY] checked_links={checked_links}, display_math={display_blocks}, inline_math={inline_math_count}, '
          f'expected_tokens={len(expected_tokens)}, figs={len(EXPECTED_FIGS)*2}, source_files={len(data["source_files"])}')
    if errors:
        print(f'[VERIFY-FAIL] 共发现 {len(errors)} 项问题:')
        for e in errors:
            print('  -', e)
        sys.exit(1)
    print('[VERIFY-PASS] 全部链接、公式、数值、图表文件与归属护栏校验 100% 通过！')


if __name__ == '__main__':
    main()
