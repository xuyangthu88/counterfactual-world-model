"""Programmatically generate all Stage 65c (`WhatIf-v9.2` w/o L_inv + Block-CF-CAPPO) LaTeX tables and vector figures.

Main model strictly switched to Stage 65 `ab_v92_no_inv` (4-term objective without L_inv; 2,593,782 active params /
2,634,495 shared-init checkpoint). Zero impersonation of old `+L_inv` (`whatif_v92_main`) control or diagnostic numbers:
reads strictly from RFC-8259 JSON artifacts under `<repo>/results/stage65/`:
  - `loss_ablation_eval_s65.json` & `loss_ablation_verify_s65.json`
  - `physical_laws_diag_s65_no_inv.json` & `physical_laws_margins_s65_no_inv.npz`
  - `trained_weight_audit_s65_no_inv.json` & `verification_stage65.json`
  - `graph_edge_baselines_s65.json` (NCII ICLR 2025, SPARTAN NeurIPS 2025, Causal-JEPA ICML 2026)
  - `protocol1_fork25_ab_v92_no_inv.json`, `protocol1_fork25_ab_v92_no_inv_vanilla_cem.json`,
    `protocol2_cf_rewind_ab_v92_no_inv.json`, `protocol3_official_cappo_ab_v92_no_inv.json`
    (plus locked Stage 65 baseline control JSONs in `summary_stage65.json` / `protocol3_official_cappo_*.json`).
"""
import json
import math
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

PAPER_DIR = Path(os.environ.get('WHATIF_PAPER_DIR', str(Path(__file__).resolve().parents[1])))
REPO_ROOT = Path(__file__).resolve().parents[2]
RES_S65 = Path(os.environ.get('WHATIF_RES_S65', str(REPO_ROOT / 'results/stage65')))
TABLES_DIR = PAPER_DIR / 'tables'
FIGS_DIR = PAPER_DIR / 'figures'

MAIN_KEY = 'ab_v92_no_inv'

DOMAINS = [
    'fetch_push', 'fetch_slide', 'ogbench_single', 'ogbench_double',
    'pusht', 'cw_pushing', 'cw_picking', 'cw_stacking2',
]
DOM_LABEL = {
    'fetch_push': 'FetchPush',
    'fetch_slide': 'FetchSlide',
    'ogbench_single': 'OGB-Single',
    'ogbench_double': 'OGB-Double',
    'pusht': 'PushT',
    'cw_pushing': 'CW-Push',
    'cw_picking': 'CW-Pick',
    'cw_stacking2': 'CW-Stack2',
}
DOM_UNIT = {
    'fetch_push': 'cm', 'fetch_slide': 'cm',
    'ogbench_single': 'cm', 'ogbench_double': 'cm',
    'pusht': 'px',
    'cw_pushing': 'cm', 'cw_picking': 'cm', 'cw_stacking2': 'cm',
}


def load_strict(path: Path):
    def _bad(c):
        raise ValueError(f'Invalid JSON constant {c} in {path}')
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f, parse_constant=_bad)


def pct(v, dec=2, signed=True):
    if v is None or not math.isfinite(float(v)):
        return 'N/A'
    val = float(v) * 100.0
    if abs(val) >= 1e5:
        s = f'{val:+.2e}' if signed else f'{val:.2e}'
        mant, exp = s.split('e')
        return f'${mant}\\!\\times\\!10^{{{int(exp)}}}\\%$'
    s = f'{val:+.{dec}f}' if signed else f'{val:.{dec}f}'
    return f'${s}\\%$' if signed else f'{s}\\%'


def pct_bold(v, dec=2, signed=True):
    if v is None or not math.isfinite(float(v)):
        return 'N/A'
    val = float(v) * 100.0
    s = f'{val:+.{dec}f}' if signed else f'{val:.{dec}f}'
    return f'$\\mathbf{{{s}\\%}}$' if signed else f'\\textbf{{{s}\\%}}'


def sci_tex(v):
    s = f'{v:.2e}'
    mant, exp = s.split('e')
    return f'${mant}\\times 10^{{{int(exp)}}}$'


def _non_pusht_mean(ev, mk, htag, key):
    return float(np.mean([ev['test'][mk]['per_domain'][d][htag][key] for d in DOMAINS if d != 'pusht']))


def write_wm_main_table(ev, aud):
    """Table 1: Main 4-way world-model comparison with `ab_v92_no_inv` (4-term, 2.59M active) as main row."""
    active_m = aud['mainline_parity_audit']['n_params_active'] / 1e6
    rows_spec = [
        (MAIN_KEY, '\\textbf{\\methodname{} (v9.2, w/o $\\mathcal{L}_{\\mathrm{inv}}$)}', True, active_m),
        ('cf_jepa_s65_prospective', 'CF-JEPA (Prospective)', False, None),
        ('cf_jepa_s65_eq6_hindsight', 'CF-JEPA (Eq.\\,6 Hindsight$^*$)', False, None),
        ('fork_jepa_s65', 'Fork-JEPA (state-space)', False, None),
        ('lewm_s65', 'LeWM (state-space)', False, None),
    ]
    lines = [
        '\\begin{tabular}{@{}lrrrrrrrrr@{}}',
        '\\toprule',
        ' & & \\multicolumn{2}{c}{Overall (All Movable)} & \\multicolumn{2}{c}{Robot Subject (EE vs.\\ Proprio)} & \\multicolumn{2}{c}{Passive Objects ($\\mathcal{V}_{\\mathrm{obj}}$)} & Probes (Pass.) & Graph \\\\',
        '\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-9}\\cmidrule(lr){10-10}',
        'Model & Params & Disp / Eff $R^2$ & Eff RMSE & EE Disp / Eff $R^2$ & Pro Disp / Eff $R^2$ & Disp $R^2$ (RMSE) & Eff $R^2$ (RMSE) & M-ID / M-ID-$\\Delta$ & AUROC / AP \\\\',
        '\\midrule',
    ]
    for h_idx, (htag, htitle) in enumerate([
        ('H1', '\\multicolumn{10}{@{}l}{\\textit{Horizon H1 (1 action block = 5 native steps; standardized model-space RMSE, physical units in \\cref{tab:per_domain_wm_phys})}} \\\\'),
        ('H5', '\\multicolumn{10}{@{}l}{\\textit{Horizon H5 (5 action blocks = 25 native steps; $^\\dagger$EE Eff $R^2$ is 7-dom non-degenerate mean, exact raw 8-dom PushT-dominated values in caption \\& \\cref{tab:per_domain_wm_phys}; $^\\ddagger$M-ID includes CW-Stack2 $z$-axis)}} \\\\'),
    ]):
        if h_idx > 0:
            lines.append('\\midrule')
        lines.append(htitle)
        lines.append('\\addlinespace[2pt]')
        for mk, label, is_main, p_ovr in rows_spec:
            s = ev['test'][mk]['summary'][htag]
            p = ev['mid_probes_test'][mk]['summary'][htag]
            n_m = p_ovr if p_ovr is not None else (ev['meta'][mk]['n_params'] / 1e6)
            gp = s.get('graph_proxy', {})

            all_d, all_e = s['All_PosDisp_R2'], s['All_PosEff_R2']
            all_rmse = s['All_PosEff_RMSE']
            ee_d, ee_e = s['Robot_PosDisp_R2'], s['Robot_PosEff_R2']
            pro_d, pro_e = s['Proprio_Disp_R2'], s['Proprio_Eff_R2']
            pas_d, pas_d_rmse = s['Passive_PosDisp_R2'], s['Passive_PosDisp_RMSE']
            pas_e, pas_e_rmse = s['Passive_PosEff_R2'], s['Passive_PosEff_RMSE']
            mid_p, midd_p = p['M_ID_PassivePos3_R2'], p['M_ID_DELTA_PassivePos3_R2']

            if htag == 'H1':
                ee_cell = f"{pct_bold(ee_d,1) if is_main else pct(ee_d,1)} / {pct_bold(ee_e,1) if is_main else pct(ee_e,1)}"
            else:
                ee_e7 = _non_pusht_mean(ev, mk, 'H5', 'Robot_PosEff_R2')
                ee_cell = f"{pct_bold(ee_d,1) if is_main else pct(ee_d,1)} / {pct_bold(ee_e7,1) if is_main else pct(ee_e7,1)}$^\\dagger$"

            all_cell = f"{pct_bold(all_d,1) if is_main else pct(all_d,1)} / {pct_bold(all_e,1) if is_main else pct(all_e,1)}"
            pro_cell = f"{pct_bold(pro_d,1) if is_main else pct(pro_d,1)} / {pct_bold(pro_e,1) if is_main else pct(pro_e,1)}"
            pd_cell = f"{pct_bold(pas_d,2) if is_main else pct(pas_d,2)} ({pas_d_rmse:.3f})"
            pe_cell = f"{pct_bold(pas_e,2) if is_main else pct(pas_e,2)} ({pas_e_rmse:.3f})"

            if htag == 'H1':
                probe_cell = f"{pct_bold(mid_p,1) if is_main else pct(mid_p,1)} / {pct_bold(midd_p,2) if is_main else pct(midd_p,2)}"
            else:
                probe_cell = f"{pct(mid_p,0)}$^\\ddagger$ / {pct_bold(midd_p,2) if is_main else pct(midd_p,2)}"

            if gp and 'gt_sim_edge_auroc' in gp:
                g_str = f"{gp['gt_sim_edge_auroc']:.3f} / {gp['gt_sim_edge_ap']:.3f}"
                if is_main:
                    g_str = f"\\textbf{{{g_str}}}"
            else:
                g_str = '---'

            rmse_str = f"\\textbf{{{all_rmse:.3f}}}" if is_main else f"{all_rmse:.3f}"
            lines.append(
                f"{label} & {n_m:.2f}M & {all_cell} & {rmse_str} & {ee_cell} & {pro_cell} & {pd_cell} & {pe_cell} & {probe_cell} & {g_str} \\\\"
            )
    lines.extend(['\\bottomrule', '\\end{tabular}'])
    (TABLES_DIR / 'wm_main.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def write_phys_graph_table(phys):
    """Compact single-column Table 2: Zero-label causal graph & physical laws on Stage 65 `ab_v92_no_inv`."""
    assert phys['summary']['model_key'] == MAIN_KEY
    s = phys['summary']
    pd = phys['per_domain']
    ee = s['edge_existence']
    aa = s['actuation_asymmetry_H1_H5']
    ow = s['oneway_edge_cut']
    sw = s['switch_msg_signature']
    sc = s['sibling_correlation']

    ogb_vs = pd['ogbench_double']['multi_object']['vertical_stack']
    cw_oo = pd['cw_stacking2']['multi_object']['pair_interaction']
    ogb_oo = pd['ogbench_double']['multi_object']['pair_interaction']
    n_rew_h1 = int(ee['total_branch_rewire_pairs_h1'])
    n_rew_h5 = int(ee['total_branch_rewire_pairs_h5'])
    n_stack = int(ogb_vs['n_stacked_steps'])
    st_shifts = [pd[d]['oneway_edge_cut']['H1']['cut_static_to_obj_obj_rms_phys'] for d in DOMAINS if d != 'pusht']
    pt_st = pd['pusht']['oneway_edge_cut']['H1']['cut_static_to_obj_obj_rms_phys']
    vr_h1 = 1.0 / max(1.0 - sc['h1_gt_passive_corr'], 1e-6)
    vr_h5 = 1.0 / max(1.0 - sc['h5_gt_passive_corr'], 1e-6)

    lines = [
        '\\begin{tabular}{@{}lr@{}}',
        '\\toprule',
        'Zero-Label Graph / Physical Law (2,048 Roots) & \\methodname{} (w/o $\\mathcal{L}_{\\mathrm{inv}}$) \\\\',
        '\\midrule',
        f"Contact AUROC / AP (H1 ; H5) & \\textbf{{{ee['h1_contact_auroc']:.3f}/{ee['h1_contact_ap']:.3f}}} ; {ee['h5_contact_auroc']:.3f}/{ee['h5_contact_ap']:.3f} \\\\",
        f"New / Lost contact AUROC (AP) & {ee['new_contact_auroc']:.3f} ({ee['new_contact_ap']:.3f}) / {ee['lost_contact_auroc']:.3f} ({ee['lost_contact_ap']:.3f}) \\\\",
        f"Sibling rewiring macro (H1 / H5) & \\textbf{{{ee['branch_rewire_acc_h1']*100:.1f}\\%}} ($n{{=}}{n_rew_h1:,}$) / {ee['branch_rewire_acc_h5']*100:.1f}\\% ($n{{=}}{n_rew_h5:,}$) \\\\",
        '\\addlinespace[1.5pt]',
        f"Actuation orient.\\ (pooled / macro, $\\lambda_{{\\mathrm{{asym}}}}{{=}}0$) & \\textbf{{{aa['pooled_actor_orientation_acc']*100:.1f}\\%}} / {aa['actor_orientation_acc']*100:.1f}\\% ({aa['mean_ee_to_obj']/aa['mean_obj_to_ee']:.1f}$\\times$ macro) \\\\",
        f"One-way cut selectivity$^\\dagger$ (H1 / H5 med.) & \\textbf{{{ow['h1_median_selectivity_mov']:.1f}$\\times$}} / \\textbf{{{ow['h5_median_selectivity_mov']:.1f}$\\times$}} \\\\",
        f"Vertical support (\\texttt{{OGB-Dbl}}, {n_stack} steps) & \\textbf{{{ogb_vs['lower_to_upper_orientation_acc']*100:.1f}\\%}} lower$\\to$upper ({ogb_vs['mean_lower_to_upper']/ogb_vs['mean_upper_to_lower']:.2f}$\\times$) \\\\",
        f"Multi-obj asym.\\ (\\texttt{{CW-St2}} / \\texttt{{OGB-Dbl}}) & \\textbf{{{cw_oo['mean_asymmetry_idx']:.3f}}} ({aa['mean_asymmetry_idx']/cw_oo['mean_asymmetry_idx']:.2f}$\\times$ sym.) / {ogb_oo['mean_asymmetry_idx']:.3f} \\\\",
        f"Static cut shift (\\textsc{{st}}$\\to$\\textsc{{obj}}, H1) & {min(st_shifts):.2f}--{max(st_shifts):.2f}\\,cm ; {pt_st:.1f}\\,px (\\texttt{{PushT}}) \\\\",
        '\\addlinespace[1.5pt]',
        f"Block $|\\Delta\\bar{{e}}|$ (make/break vs.\\ st.-0 / st.-1) & \\textbf{{{sw['mean_abs_dep_switch']:.3f}}} vs.\\ {sw['mean_abs_dep_steady_0']:.3f} ({sw['mean_abs_dep_switch']/sw['mean_abs_dep_steady_0']:.1f}$\\times$) / {sw['mean_abs_dep_steady_1']:.3f} \\\\",
        f"Flat.\\ sib.\\ (0,1) disp.\\ $\\rho_{{\\mathrm{{gt}}}}$ (H1/H5) & {sc['h1_gt_passive_corr']:.3f} / {sc['h5_gt_passive_corr']:.3f} (eq.-var.\\ ${vr_h1:.2f}\\times/{vr_h5:.2f}\\times$) \\\\",
        '\\bottomrule',
        '\\end{tabular}',
    ]
    (TABLES_DIR / 'phys_graph.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def write_edge_baselines_table(eb):
    """Compact main Table: Zero-label contact edge prediction vs 2025-2026 top-conference paper-spec baselines."""
    specs = [
        ('whatif_v92_no_inv', '\\textbf{\\methodname{} (w/o $\\mathcal{L}_{\\mathrm{inv}}$)}', True),
        ('ncii_iclr25_paperspec_direct_null', 'NCII Direct-Null (ICLR\\,25, spec)~\\cite{chuck2025ncii}', False),
        ('ncii_iclr25_paperspec', 'NCII $h_\\phi$ (ICLR\\,25, spec)~\\cite{chuck2025ncii}', False),
        ('spartan_neurips25_paperspec', 'SPARTAN Soft-Path (NeurIPS\\,25, spec)~\\cite{lei2025spartan}', False),
        ('spartan_neurips25_paperspec_hard', 'SPARTAN Hard $\\bar{A}$ (NeurIPS\\,25, spec)~\\cite{lei2025spartan}', False),
        ('cjepa_icml26_mask_cf', 'Causal-JEPA Mask-CF (ICML\\,26)$^*$~\\cite{nam2026cjepa}', False),
        ('cjepa_icml26_attn', 'Causal-JEPA Attn (ICML\\,26)$^*$~\\cite{nam2026cjepa}', False),
    ]
    res = eb['results']
    mkeys = [k for k, _, _ in specs]
    b_h1_auc = max(res[k]['summary']['H1']['auroc'] for k in mkeys)
    b_h1_ap  = max(res[k]['summary']['H1']['ap'] for k in mkeys)
    b_h1_f1  = max(res[k]['summary']['H1']['f1_val_cal'] for k in mkeys)
    b_h1_rew = max(res[k]['summary']['H1']['branch_rewire_acc'] for k in mkeys)
    b_h5_auc = max(res[k]['summary']['H5']['auroc'] for k in mkeys)
    b_h5_ap  = max(res[k]['summary']['H5']['ap'] for k in mkeys)
    b_h5_f1  = max(res[k]['summary']['H5']['f1_val_cal'] for k in mkeys)

    def _f3(v, bv):
        return f"\\textbf{{{v:.3f}}}" if abs(v - bv) < 1e-9 else f"{v:.3f}"

    lines = [
        '\\begin{tabular}{@{}lrrrrrrrrr@{}}',
        '\\toprule',
        ' & & \\multicolumn{4}{c}{Horizon H1 (Undirected Contact GT)} & \\multicolumn{3}{c}{Horizon H5 (Undirected Contact GT)} & H1 Dyn. \\\\',
        '\\cmidrule(lr){3-6}\\cmidrule(lr){7-9}\\cmidrule(lr){10-10}',
        'Method (Zero Contact Labels, Seed 6501) & Params & AUROC & AP & F1$_{\\mathrm{val}}$ & Rewire & AUROC & AP & F1$_{\\mathrm{val}}$ & Disp / Eff \\\\',
        '\\midrule',
    ]
    for mk, lbl, is_m in specs:
        h1 = res[mk]['summary']['H1']
        h5 = res[mk]['summary']['H5']
        n_p = eb['meta'][mk].get('n_params_active', eb['meta'][mk]['n_params']) / 1e6
        rew_s = pct_bold(h1['branch_rewire_acc'], 1, False) if abs(h1['branch_rewire_acc'] - b_h1_rew) < 1e-9 else pct(h1['branch_rewire_acc'], 1, False)
        dyn_s = f"{pct(h1['passive_pos_disp_r2'],1)} / {pct(h1['passive_pos_eff_r2'],1)}"
        lines.append(
            f"{lbl} & {n_p:.2f}M & {_f3(h1['auroc'], b_h1_auc)} & {_f3(h1['ap'], b_h1_ap)} & {_f3(h1['f1_val_cal'], b_h1_f1)} & {rew_s} & "
            f"{_f3(h5['auroc'], b_h5_auc)} & {_f3(h5['ap'], b_h5_ap)} & {_f3(h5['f1_val_cal'], b_h5_f1)} & {dyn_s} \\\\"
        )
    lines.extend(['\\bottomrule', '\\end{tabular}'])
    (TABLES_DIR / 'edge_baselines.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def write_per_domain_edge_baselines_table(eb):
    """Appendix Table: Full 8-domain H1 & H5 AUROC / AP / val-F1 for WhatIf (w/o L_inv) vs 2025-2026 paper-spec baselines + preserved adapted v1 summary."""
    res = eb['results']
    cols = [
        ('whatif_v92_no_inv', '\\textbf{WhatIf (w/o $\\mathcal{L}_{\\mathrm{inv}}$)}'),
        ('ncii_iclr25_paperspec_direct_null', 'NCII Dir.\\ (spec)'),
        ('ncii_iclr25_paperspec', 'NCII $h_\\phi$ (spec)'),
        ('spartan_neurips25_paperspec', 'SPARTAN Soft'),
        ('spartan_neurips25_paperspec_hard', 'SPARTAN Hard'),
        ('cjepa_icml26_mask_cf', 'C-JEPA Mask'),
        ('cjepa_icml26_attn', 'C-JEPA Attn'),
    ]
    lines = [
        '\\begin{tabular}{@{}llrrrrrrr@{}}',
        '\\toprule',
        'Domain & Hor. & ' + ' & '.join(lbl for _, lbl in cols) + ' \\\\',
        '\\midrule',
    ]
    for di, dom in enumerate(DOMAINS):
        if di > 0:
            lines.append('\\addlinespace[2pt]')
        for htag in ('H1', 'H5'):
            best_ap = max(res[mk]['per_domain'][dom][htag]['ap'] for mk, _ in cols)
            cells = []
            for mk, _ in cols:
                r = res[mk]['per_domain'][dom][htag]
                s = f"{r['auroc']:.3f}/{r['ap']:.3f}/{r['f1_val_cal']:.3f}"
                if abs(r['ap'] - best_ap) < 1e-9:
                    s = f"\\textbf{{{s}}}"
                cells.append(s)
            dname = DOM_LABEL[dom] if htag == 'H1' else ''
            lines.append(f"{dname} & {htag} & " + ' & '.join(cells) + ' \\\\')
    lines.append('\\midrule')
    for htag in ('H1', 'H5'):
        best_ap = max(res[mk]['summary'][htag]['ap'] for mk, _ in cols)
        cells = []
        for mk, _ in cols:
            r = res[mk]['summary'][htag]
            s = f"{r['auroc']:.3f}/{r['ap']:.3f}/{r['f1_val_cal']:.3f}"
            if abs(r['ap'] - best_ap) < 1e-9:
                s = f"\\textbf{{{s}}}"
            cells.append(s)
        dname = '\\textbf{8-Dom Macro}' if htag == 'H1' else ''
        lines.append(f"{dname} & {htag} & " + ' & '.join(cells) + ' \\\\')

    # Preserved earlier adapted v1 macro variants (never overwritten)
    lines.append('\\midrule')
    lines.append('\\multicolumn{9}{@{}l}{\\textit{Preserved earlier adapted v1 baseline variants (8-domain macro AUROC / AP / val-F1; checkpoints untouched; see \\cref{app:protocol}):}} \\\\')
    v1_map = [
        ('ncii_iclr25_adapted_v1_direct_null', 'NCII Dir.\\ (v1, 1.74M)'),
        ('ncii_iclr25_adapted_v1', 'NCII $h_\\phi$ (v1, 1.74M)'),
        ('spartan_neurips25_adapted_v1', 'SPARTAN (v1, 2.76M, step 3000$^{\\dagger}$)'),
    ]
    for htag in ('H1', 'H5'):
        v1_cells = []
        for mk, lbl in v1_map:
            r = res[mk]['summary'][htag]
            v1_cells.append(f"{lbl}: {r['auroc']:.3f}/{r['ap']:.3f}/{r['f1_val_cal']:.3f}")
        dname = 'Adapted v1' if htag == 'H1' else ''
        lines.append(f"{dname} & {htag} & \\multicolumn{{7}}{{l}}{{" + '; \\quad '.join(v1_cells) + '} \\\\')

    lines.extend(['\\bottomrule', '\\end{tabular}'])
    (TABLES_DIR / 'per_domain_edge_baselines.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def write_ablations_table(ev, aud, loss_ver=None):
    """Table 4: Clean shared-initialization ablations with `ab_v92_no_inv` (4-term Main) as baseline row."""
    if loss_ver is not None:
        assert loss_ver['all_checks_passed']
        assert loss_ver['inv_act_head_max_abs_grad']['ab_v92_no_inv'] == 0.0
        assert loss_ver['inv_act_head_max_abs_grad']['ab_v92_no_inv_no_ms'] == 0.0
    active_m = aud['mainline_parity_audit']['n_params_active'] / 1e6
    specs = [
        (MAIN_KEY, '\\textbf{\\methodname{} (Main, 4-term w/o $\\mathcal{L}_{\\mathrm{inv}}$)}', active_m),
        ('whatif_v92_main', '$+\\,\\mathcal{L}_{\\mathrm{inv}}$ (5-term, $\\lambda_{\\mathrm{inv}}{=}0.05$)', None),
        ('ab_v92_no_inv_no_ms', 'w/o $\\mathcal{L}_{\\mathrm{ms}}$ (from Main, 3-term)', active_m),
        ('ab_v92_no_ms', '$+\\,\\mathcal{L}_{\\mathrm{inv}}$, w/o $\\mathcal{L}_{\\mathrm{ms}}$', None),
        ('ab_v92_no_switch', 'w/o switch msg ($|\\Delta e|\\,\\mathbf{m}_{\\mathrm{sw}}$, $+\\mathcal{L}_{\\mathrm{inv}}$)', None),
        ('ab_v92_no_graph', 'w/o graph ($\\mathcal{M}_{\\mathrm{kin}},\\mathcal{M}_{\\mathrm{con}}$ off)', None),
    ]
    lines = [
        '\\begin{tabular}{@{}lrrrrrrrrr@{}}',
        '\\toprule',
        ' & & \\multicolumn{2}{c}{H1 Passive ($\\mathcal{V}_{\\mathrm{obj}}$)} & \\multicolumn{2}{c}{H5 Passive ($\\mathcal{V}_{\\mathrm{obj}}$)} & H1 Subject/All & \\multicolumn{2}{c}{Probes (Pass.)} & H1 Contact \\\\',
        '\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-7}\\cmidrule(lr){8-9}\\cmidrule(lr){10-10}',
        'Variant (Seed 6501) & Params & Eff $R^2$ (RMSE) & Disp $R^2$ (RMSE) & Eff $R^2$ (RMSE) & Disp $R^2$ (RMSE) & All / EE / Pro Eff & H1 M-ID & H1/H5 M-ID-$\\Delta$ & AUROC / AP \\\\',
        '\\midrule',
    ]
    present = [mk for mk, _, _ in specs if mk in ev['test']]
    best_pe1 = max(ev['test'][m]['summary']['H1']['Passive_PosEff_R2'] for m in present)
    best_pd1 = max(ev['test'][m]['summary']['H1']['Passive_PosDisp_R2'] for m in present)
    best_pe5 = max(ev['test'][m]['summary']['H5']['Passive_PosEff_R2'] for m in present)
    best_pd5 = max(ev['test'][m]['summary']['H5']['Passive_PosDisp_R2'] for m in present)
    best_mid1 = max(ev['mid_probes_test'][m]['summary']['H1']['M_ID_PassivePos3_R2'] for m in present)
    best_m1 = max(ev['mid_probes_test'][m]['summary']['H1']['M_ID_DELTA_PassivePos3_R2'] for m in present)
    best_m5 = max(ev['mid_probes_test'][m]['summary']['H5']['M_ID_DELTA_PassivePos3_R2'] for m in present)
    best_ap = max(ev['test'][m]['summary']['H1'].get('graph_proxy', {}).get('gt_sim_edge_ap', -1.0) for m in present if m != 'ab_v92_no_graph')

    for idx, (mk, label, p_ovr) in enumerate(specs):
        if idx == 4:
            lines.append('\\midrule')
        h1 = ev['test'][mk]['summary']['H1']
        h5 = ev['test'][mk]['summary']['H5']
        p1 = ev['mid_probes_test'][mk]['summary']['H1']
        p5 = ev['mid_probes_test'][mk]['summary']['H5']
        n_m = p_ovr if p_ovr is not None else (ev['meta'][mk]['n_params'] / 1e6)
        gp = h1.get('graph_proxy', {})
        if gp and 'gt_sim_edge_auroc' in gp:
            c_str = f"{gp['gt_sim_edge_auroc']:.3f} / {gp['gt_sim_edge_ap']:.3f}"
            if mk != 'ab_v92_no_graph' and abs(gp['gt_sim_edge_ap'] - best_ap) < 1e-9:
                c_str = f"\\textbf{{{c_str}}}"
        else:
            c_str = '---'

        f_pe1 = f"{pct_bold(h1['Passive_PosEff_R2']) if abs(h1['Passive_PosEff_R2'] - best_pe1) < 1e-9 else pct(h1['Passive_PosEff_R2'])} ({h1['Passive_PosEff_RMSE']:.3f})"
        f_pd1 = f"{pct_bold(h1['Passive_PosDisp_R2']) if abs(h1['Passive_PosDisp_R2'] - best_pd1) < 1e-9 else pct(h1['Passive_PosDisp_R2'])} ({h1['Passive_PosDisp_RMSE']:.3f})"
        f_pe5 = f"{pct_bold(h5['Passive_PosEff_R2']) if abs(h5['Passive_PosEff_R2'] - best_pe5) < 1e-9 else pct(h5['Passive_PosEff_R2'])} ({h5['Passive_PosEff_RMSE']:.3f})"
        f_pd5 = f"{pct_bold(h5['Passive_PosDisp_R2']) if abs(h5['Passive_PosDisp_R2'] - best_pd5) < 1e-9 else pct(h5['Passive_PosDisp_R2'])} ({h5['Passive_PosDisp_RMSE']:.3f})"
        subj = f"{pct(h1['All_PosEff_R2'],1)} / {pct(h1['Robot_PosEff_R2'],1)} / {pct(h1['Proprio_Eff_R2'],1)}"
        m_id = pct_bold(p1['M_ID_PassivePos3_R2'], 1) if abs(p1['M_ID_PassivePos3_R2'] - best_mid1) < 1e-9 else pct(p1['M_ID_PassivePos3_R2'], 1)
        m1_s = pct_bold(p1['M_ID_DELTA_PassivePos3_R2'], 1) if abs(p1['M_ID_DELTA_PassivePos3_R2'] - best_m1) < 1e-9 else pct(p1['M_ID_DELTA_PassivePos3_R2'], 1)
        m5_s = pct_bold(p5['M_ID_DELTA_PassivePos3_R2'], 1) if abs(p5['M_ID_DELTA_PassivePos3_R2'] - best_m5) < 1e-9 else pct(p5['M_ID_DELTA_PassivePos3_R2'], 1)
        m_del = f"{m1_s} / {m5_s}"
        lines.append(
            f"{label} & {n_m:.2f}M & {f_pe1} & {f_pd1} & {f_pe5} & {f_pd5} & {subj} & {m_id} & {m_del} & {c_str} \\\\"
        )
    lines.extend(['\\bottomrule', '\\end{tabular}'])
    (TABLES_DIR / 'ablations.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def load_no_inv_control_jsons():
    """Load strictly `ab_v92_no_inv` control JSONs (ZERO fallback to old +L_inv `whatif_v92_main`)."""
    p1_p = RES_S65 / 'protocol1_fork25_ab_v92_no_inv.json'
    p1v_p = RES_S65 / 'protocol1_fork25_ab_v92_no_inv_vanilla_cem.json'
    p2_p = RES_S65 / 'protocol2_cf_rewind_ab_v92_no_inv.json'
    p3_p = RES_S65 / 'protocol3_official_cappo_ab_v92_no_inv.json'
    return dict(
        p1=load_strict(p1_p) if p1_p.exists() else None,
        p1_van=load_strict(p1v_p) if p1v_p.exists() else None,
        p2=load_strict(p2_p) if p2_p.exists() else None,
        p3=load_strict(p3_p) if p3_p.exists() else None,
    )


def write_protocols_p1_p2_table(summ, ctrl_noinv):
    p1 = dict(summ['protocol1_summary'])
    ca = dict(summ['cem_alignment_summary'])
    p2 = dict(summ['protocol2_summary'])
    if ctrl_noinv['p1'] is not None:
        p1[MAIN_KEY] = ctrl_noinv['p1']['summary']
    if ctrl_noinv['p1_van'] is not None:
        ca[MAIN_KEY] = ctrl_noinv['p1_van']['summary']
    if ctrl_noinv['p2'] is not None:
        p2[MAIN_KEY] = ctrl_noinv['p2']['summary']

    rows = [
        (MAIN_KEY, '\\textbf{\\methodname{} (v9.2, w/o $\\mathcal{L}_{\\mathrm{inv}}$)}', True),
        ('cf_jepa_s65_prospective', 'CF-JEPA (Prospective)', False),
        ('cf_jepa_s65_eq6_hindsight', 'CF-JEPA (Eq.\\,6 Hindsight$^*$)', False),
        ('lewm_s65', 'LeWM (native latent / dec.)', False),
        ('fork_jepa_s65', 'Fork-JEPA (native latent / dec.)', False),
    ]
    lines = [
        '\\begin{tabular}{@{}lrrrrrrr@{}}',
        '\\toprule',
        ' & \\multicolumn{3}{c}{Protocol 1: 25-Step Subgoal (50-Step Budget)} & \\multicolumn{4}{c}{Protocol 2: CF Rewind \\& Replan (384 Events, RMS $<0.2$)} \\\\',
        '\\cmidrule(lr){2-4}\\cmidrule(lr){5-8}',
        'Model & Adapted CEM & Dist.\\ Red. & Vanilla CEM & One-Shot & Retry 2 & Retry 3 & Replan-3 \\\\',
        '\\midrule',
    ]
    for mk, label, is_main in rows:
        if mk in p1:
            ad = pct_bold(p1[mk]['mean_early_stop_success_rate'], 2, False) if is_main else pct(p1[mk]['mean_early_stop_success_rate'], 2, False)
            dr_v = p1[mk]['mean_best_dist_reduction_pct']
            dr = f"$\\mathbf{{+{dr_v:.1f}\\%}}$" if is_main else f"$+{dr_v:.1f}\\%$"
        else:
            ad, dr = ('\\textit{running}', '\\textit{running}') if is_main else ('---', '---')
        if mk in ca:
            va = pct_bold(ca[mk]['mean_early_stop_success_rate'], 2, False) if is_main else pct(ca[mk]['mean_early_stop_success_rate'], 2, False)
        else:
            va = '\\textit{running}' if is_main else '---'
        r2 = p2[mk]
        os_s = pct_bold(r2['mean_oneshot_std02'], 2, False) if is_main else pct(r2['mean_oneshot_std02'], 2, False)
        rt2 = pct_bold(r2['mean_retry2_std02'], 2, False) if is_main else pct(r2['mean_retry2_std02'], 2, False)
        rt3 = pct_bold(r2['mean_retry3_std02'], 2, False) if is_main else pct(r2['mean_retry3_std02'], 2, False)
        rp3 = pct_bold(r2['mean_replan3_std02'], 2, False) if is_main else pct(r2['mean_replan3_std02'], 2, False)
        if mk == 'cf_jepa_s65_eq6_hindsight':
            rp3 = f"{rp3}$^\\ddagger$"
        lines.append(f"{label} & {ad} & {dr} & {va} & {os_s} & {rt2} & {rt3} & {rp3} \\\\")
    lines.extend(['\\bottomrule', '\\end{tabular}'])
    (TABLES_DIR / 'protocols_p1_p2.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def write_protocol3_cappo_table(summ, ctrl_noinv):
    p3s = dict(summ['protocol3_summary'])
    p3_files = {
        'cf_jepa_s65': load_strict(RES_S65 / 'protocol3_official_cappo_cf_jepa_s65.json'),
        'lewm_s65': load_strict(RES_S65 / 'protocol3_official_cappo_lewm_s65.json'),
        'fork_jepa_s65': load_strict(RES_S65 / 'protocol3_official_cappo_fork_jepa_s65.json'),
        'sac_her': load_strict(RES_S65 / 'protocol3_official_cappo_sac_her.json'),
    }
    if ctrl_noinv['p3'] is not None:
        p3s[MAIN_KEY] = ctrl_noinv['p3']['summary']
        p3_files[MAIN_KEY] = ctrl_noinv['p3']

    rows = [
        (MAIN_KEY, '\\textbf{Block-CF-CAPPO + \\methodname{} (w/o $\\mathcal{L}_{\\mathrm{inv}}$)}', True),
        ('cf_jepa_s65', 'Block-CF-CAPPO + CF-JEPA', False),
        ('lewm_s65', 'Block-CF-CAPPO + LeWM', False),
        ('fork_jepa_s65', 'Block-CF-CAPPO + Fork-JEPA', False),
        ('sac_her', 'SAC+HER (model-free)', False),
    ]
    lines = [
        '\\begin{tabular}{@{}lrrrrrrrrrr@{}}',
        '\\toprule',
        ' & \\multicolumn{3}{c}{Zero-Search Pure Policy} & \\multicolumn{3}{c}{+ $H{=}3$ CF-MPPI} & \\multicolumn{4}{c}{Selected Domains (MPPI$^\\dagger$ SubAny / Final)} \\\\',
        '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-11}',
        'Controller & SubAny & Final & ms/blk & SubAny & Final & ms/blk & FetchPush & FetchSlide & OGB-Sgl & OGB-Dbl \\\\',
        '\\midrule',
    ]
    for arm, label, is_main in rows:
        if arm not in p3s:
            lines.append(f"{label} & \\textit{{running}} & \\textit{{running}} & --- & \\textit{{running}} & \\textit{{running}} & --- & --- & --- & --- & --- \\\\")
            continue
        s = p3s[arm]
        pd = p3_files[arm]['per_domain']
        ps = pct_bold(s['pure_mean_substep_any_success'], 2, False) if is_main else pct(s['pure_mean_substep_any_success'], 2, False)
        pf = pct_bold(s['pure_mean_final_success'], 2, False) if is_main else pct(s['pure_mean_final_success'], 2, False)
        pms = f"{s['pure_mean_ms_per_block']:.1f}"
        if arm == 'sac_her':
            ms_s, mf_s, mms, key_mode = 'N/A', 'N/A', 'N/A', 'pure_policy'
        else:
            ms_s = pct_bold(s['mppi_mean_substep_any_success'], 2, False) if is_main else pct(s['mppi_mean_substep_any_success'], 2, False)
            mf_s = pct_bold(s['mppi_mean_final_success'], 2, False) if is_main else pct(s['mppi_mean_final_success'], 2, False)
            mms = f"{s['mppi_mean_ms_per_block']:.1f}"
            key_mode = 'cappo_mppi'

        def _dom_cell(dkey):
            sub_v = pd[dkey][key_mode]['official_substep_any_success_rate'] * 100
            fin_v = pd[dkey][key_mode]['official_final_success_rate'] * 100
            cell = f"{sub_v:.1f} / {fin_v:.1f}"
            return f"\\textbf{{{cell}}}" if is_main else cell

        lines.append(
            f"{label} & {ps} & {pf} & {pms} & {ms_s} & {mf_s} & {mms} & "
            f"{_dom_cell('fetch_push')} & {_dom_cell('fetch_slide')} & {_dom_cell('ogbench_single')} & {_dom_cell('ogbench_double')} \\\\"
        )
    lines.extend(['\\bottomrule', '\\end{tabular}'])
    (TABLES_DIR / 'protocol3_cappo.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def write_per_domain_wm_phys_table(ev):
    """Appendix Table: Per-domain H1 & H5 physical-unit (cm / px) decomposed metrics for `ab_v92_no_inv`."""
    subj_map = ev.get('subject_rmses_test', {}).get(MAIN_KEY, {}).get('per_domain', {})
    lines = [
        '\\begin{tabular}{@{}llrrrrrrrr@{}}',
        '\\toprule',
        'Domain (Unit) & Hor. & Pass.\\ Eff (GT/RMSE/$R^2$) & Pass.\\ Disp (GT/RMSE/$R^2$) & All Eff (RMSE/$R^2$) & All Disp (RMSE/$R^2$) & EE Eff (RMSE/$R^2$) & EE Disp (RMSE/$R^2$) & Pro Disp / Eff $R^2$ & Contact AUROC/AP \\\\',
        '\\midrule',
    ]
    for di, dom in enumerate(DOMAINS):
        if di > 0:
            lines.append('\\addlinespace[2pt]')
        for htag in ('H1', 'H5'):
            r = ev['test'][MAIN_KEY]['per_domain'][dom][htag]
            sr = subj_map.get(dom, {}).get(htag, {})
            u = DOM_UNIT[dom]
            dname = f"{DOM_LABEL[dom]} ({u})" if htag == 'H1' else ''
            pe_s = f"{r['Passive_PosEff_GT_RMS_phys']:.2f}/{r['Passive_PosEff_RMSE_phys']:.2f}/{pct(r['Passive_PosEff_R2'],1)}"
            pd_s = f"{r['Passive_PosDisp_GT_RMS_phys']:.2f}/{r['Passive_PosDisp_RMSE_phys']:.2f}/{pct(r['Passive_PosDisp_R2'],1)}"
            ae_s = f"{r['All_PosEff_RMSE_phys']:.2f}/{pct(r['All_PosEff_R2'],1)}"
            ad_s = f"{r['All_PosDisp_RMSE_phys']:.2f}/{pct(r['All_PosDisp_R2'],1)}"
            ee_e_rmse = f"{sr['Robot_PosEff_RMSE_phys']:.2f}/" if 'Robot_PosEff_RMSE_phys' in sr else ''
            ee_d_rmse = f"{sr['Robot_PosDisp_RMSE_phys']:.2f}/" if 'Robot_PosDisp_RMSE_phys' in sr else ''
            ee_e_s = f"{ee_e_rmse}{pct(r['Robot_PosEff_R2'],1)}"
            ee_d_s = f"{ee_d_rmse}{pct(r['Robot_PosDisp_R2'],1)}"
            if dom == 'pusht':
                pro_s = 'N/A (no pro.)'
            else:
                pro_s = f"{pct(r['Proprio_Disp_R2'],1)} / {pct(r['Proprio_Eff_R2'],1)}"
            gp = r['graph_proxy']
            c_s = f"{gp['gt_sim_edge_auroc']:.3f}/{gp['gt_sim_edge_ap']:.3f}"
            lines.append(f"{dname} & {htag} & {pe_s} & {pd_s} & {ae_s} & {ad_s} & {ee_e_s} & {ee_d_s} & {pro_s} & {c_s} \\\\")
    lines.extend(['\\bottomrule', '\\end{tabular}'])
    (TABLES_DIR / 'per_domain_wm_phys.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def write_per_domain_ablation_table(ev):
    """Appendix Table: Per-domain H1/H5 Passive PosEff / PosDisp R^2 with `Main (w/o L_inv)` first."""
    models = [
        MAIN_KEY, 'whatif_v92_main', 'ab_v92_no_inv_no_ms', 'ab_v92_no_ms',
        'ab_v92_no_switch', 'ab_v92_no_graph', 'cf_jepa_s65_prospective', 'fork_jepa_s65', 'lewm_s65',
    ]
    lines = [
        '\\begin{tabular}{@{}llrrrrrrrrr@{}}',
        '\\toprule',
        'Domain & Hor. & \\textbf{Main (w/o $\\mathcal{L}_{\\mathrm{inv}}$)} & $+\\mathcal{L}_{\\mathrm{inv}}$ & w/o $\\mathcal{L}_{\\mathrm{ms}}$ & $+\\mathcal{L}_{\\mathrm{inv}}$ no $\\mathcal{L}_{\\mathrm{ms}}$ & w/o Switch & w/o Graph & CF-JEPA & Fork-JEPA & LeWM \\\\',
        '\\midrule',
    ]
    for di, dom in enumerate(DOMAINS):
        if di > 0:
            lines.append('\\addlinespace[2pt]')
        for htag in ('H1', 'H5'):
            pe_vals = [ev['test'][mk]['per_domain'][dom][htag]['Passive_PosEff_R2'] for mk in models if mk in ev['test']]
            best_pe = max(pe_vals)
            cells = []
            for mk in models:
                r = ev['test'][mk]['per_domain'][dom][htag]
                pe_raw = r['Passive_PosEff_R2']
                pe = pe_raw * 100
                pd_v = r['Passive_PosDisp_R2'] * 100
                if abs(pe_raw - best_pe) < 1e-9:
                    cells.append(f"$\\mathbf{{{pe:+.1f}}}$ / ${pd_v:+.1f}$")
                else:
                    cells.append(f"${pe:+.1f}$ / ${pd_v:+.1f}$")
            dname = DOM_LABEL[dom] if htag == 'H1' else ''
            lines.append(f"{dname} & {htag} & " + ' & '.join(cells) + ' \\\\')
    lines.extend(['\\bottomrule', '\\end{tabular}'])
    (TABLES_DIR / 'per_domain_wm.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def write_probes_mid_table(ev):
    """Appendix Table: Full Fork-JEPA App. C.1 linear probes with `Main (w/o L_inv)` first."""
    rows_spec = [
        (MAIN_KEY, '\\textbf{\\methodname{} (Main, w/o $\\mathcal{L}_{\\mathrm{inv}}$)}'),
        ('whatif_v92_main', '$+\\,\\mathcal{L}_{\\mathrm{inv}}$ (5-term)'),
        ('ab_v92_no_inv_no_ms', 'w/o $\\mathcal{L}_{\\mathrm{ms}}$ (from Main)'),
        ('ab_v92_no_ms', '$+\\,\\mathcal{L}_{\\mathrm{inv}}$, w/o $\\mathcal{L}_{\\mathrm{ms}}$'),
        ('ab_v92_no_switch', 'w/o switch msg'),
        ('ab_v92_no_graph', 'w/o graph'),
        ('cf_jepa_s65_prospective', 'CF-JEPA (Prospective)'),
        ('cf_jepa_s65_eq6_hindsight', 'CF-JEPA (Eq.\\,6 Hindsight$^*$)'),
        ('fork_jepa_s65', 'Fork-JEPA (state-space)'),
        ('lewm_s65', 'LeWM (state-space)'),
    ]
    lines = [
        '\\begin{tabular}{@{}lrrrrrrrr@{}}',
        '\\toprule',
        'Model & H1 M-ID (Pass.) & H5 M-ID (Pass.)$^\\ddagger$ & H1 M-ID-$\\Delta$ (Pass.) & H5 M-ID-$\\Delta$ (Pass.) & H1 M-ID (Full) & H5 M-ID (Full)$^\\ddagger$ & H1 M-ID-$\\Delta$ (Full) & H5 M-ID-$\\Delta$ (Full)$^\\dagger$ \\\\',
        '\\midrule',
    ]
    pres_p = [mk for mk, _ in rows_spec if mk in ev['mid_probes_test']]
    b_d1 = max(ev['mid_probes_test'][m]['summary']['H1']['M_ID_DELTA_PassivePos3_R2'] for m in pres_p)
    b_d5 = max(ev['mid_probes_test'][m]['summary']['H5']['M_ID_DELTA_PassivePos3_R2'] for m in pres_p)
    for idx, (mk, label) in enumerate(rows_spec):
        if idx == 6:
            lines.append('\\midrule')
        p1 = ev['mid_probes_test'][mk]['summary']['H1']
        p5 = ev['mid_probes_test'][mk]['summary']['H5']
        vals = [
            pct(p1['M_ID_PassivePos3_R2']),
            pct(p5['M_ID_PassivePos3_R2'], 1),
            pct_bold(p1['M_ID_DELTA_PassivePos3_R2']) if abs(p1['M_ID_DELTA_PassivePos3_R2'] - b_d1) < 1e-9 else pct(p1['M_ID_DELTA_PassivePos3_R2']),
            pct_bold(p5['M_ID_DELTA_PassivePos3_R2']) if abs(p5['M_ID_DELTA_PassivePos3_R2'] - b_d5) < 1e-9 else pct(p5['M_ID_DELTA_PassivePos3_R2']),
            pct(p1['M_ID_FullObs_R2']),
            pct(p5['M_ID_FullObs_R2'], 1),
            pct(p1['M_ID_DELTA_FullObs_R2']),
            pct(p5['M_ID_DELTA_FullObs_R2'], 1),
        ]
        lines.append(f"{label} & " + ' & '.join(vals) + ' \\\\')
    lines.extend(['\\bottomrule', '\\end{tabular}'])
    (TABLES_DIR / 'probes_mid.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def write_per_domain_phys_laws_table(phys):
    """Appendix Table: Per-domain zero-label causal graph & physical law diagnostics on `ab_v92_no_inv`."""
    assert phys['summary']['model_key'] == MAIN_KEY
    pd = phys['per_domain']
    lines = [
        '\\begin{tabular}{@{}lrrrrrrrrr@{}}',
        '\\toprule',
        'Domain & H1 AUROC/AP & H5 AUROC/AP & New / Lost AP & Rewire H1/H5 & Act.\\ Orient. & \\textsc{ee}$\\to$\\textsc{o} / \\textsc{o}$\\to$\\textsc{ee} & Cut Sel.\\ H1/H5 & $|\\Delta\\bar{e}|$ Sw./St.0 & GT $\\rho_{H1}$ \\\\',
        '\\midrule',
    ]
    for dom in DOMAINS:
        v = pd[dom]
        ee = v['edge_existence']
        aa = v['actuation_asymmetry']['H1_H5']
        ow1 = v['oneway_edge_cut']['H1']
        ow5 = v['oneway_edge_cut']['H5']
        sw = v['switch_msg_signature']
        sc = v['sibling_correlation']['H1']
        rw1 = ee['branch_rewire']['H1']['branch_contact_order_acc']
        rw5 = ee['branch_rewire']['H5']['branch_contact_order_acc']
        rw_s = f"{rw1*100:.1f}\\% / {rw5*100:.1f}\\%" if (rw1 is not None and rw5 is not None) else 'N/A'
        lines.append(
            f"{DOM_LABEL[dom]} & {ee['h1_contact_auroc']:.3f}/{ee['h1_contact_ap']:.3f} & "
            f"{ee['h5_contact_auroc']:.3f}/{ee['h5_contact_ap']:.3f} & "
            f"{ee['new_contact_ap']:.3f} / {ee['lost_contact_ap']:.3f} & {rw_s} & "
            f"{aa['actor_orientation_acc']*100:.1f}\\% & {aa['mean_ee_to_obj']:.3f} / {aa['mean_obj_to_ee']:.3f} & "
            f"{ow1['selectivity_mov_fwd_over_rev']:.1f}$\\times$ / {ow5['selectivity_mov_fwd_over_rev']:.1f}$\\times$ & "
            f"{sw['mean_abs_dep_switch']:.3f} / {sw['mean_abs_dep_steady_0']:.3f} & {sc['gt_passive_disp_corr']:.3f} \\\\"
        )
    s = phys['summary']
    ee, aa, ow, sw, sc = s['edge_existence'], s['actuation_asymmetry_H1_H5'], s['oneway_edge_cut'], s['switch_msg_signature'], s['sibling_correlation']
    lines.append('\\midrule')
    lines.append(
        f"\\textbf{{8-Dom Macro}} & \\textbf{{{ee['h1_contact_auroc']:.3f}/{ee['h1_contact_ap']:.3f}}} & "
        f"\\textbf{{{ee['h5_contact_auroc']:.3f}/{ee['h5_contact_ap']:.3f}}} & "
        f"\\textbf{{{ee['new_contact_ap']:.3f} / {ee['lost_contact_ap']:.3f}}} & "
        f"\\textbf{{{ee['branch_rewire_acc_h1']*100:.1f}\\% / {ee['branch_rewire_acc_h5']*100:.1f}\\%}} & "
        f"\\textbf{{{aa['actor_orientation_acc']*100:.1f}\\%}} & "
        f"\\textbf{{{aa['mean_ee_to_obj']:.3f} / {aa['mean_obj_to_ee']:.3f}}} & "
        f"\\textbf{{{ow['h1_median_selectivity_mov']:.1f}$\\times$ / {ow['h5_median_selectivity_mov']:.1f}$\\times$}}$^*$ & "
        f"\\textbf{{{sw['mean_abs_dep_switch']:.3f} / {sw['mean_abs_dep_steady_0']:.3f}}} & "
        f"\\textbf{{{sc['h1_gt_passive_corr']:.3f}}} \\\\"
    )
    lines.extend(['\\bottomrule', '\\end{tabular}'])
    (TABLES_DIR / 'per_domain_phys_laws.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def write_p3_per_domain_table(ctrl_noinv):
    arms_bl = ['sac_her', 'cf_jepa_s65', 'lewm_s65', 'fork_jepa_s65']
    data = {a: load_strict(RES_S65 / f'protocol3_official_cappo_{a}.json')['per_domain'] for a in arms_bl}
    if ctrl_noinv['p3'] is not None:
        data[MAIN_KEY] = ctrl_noinv['p3']['per_domain']

    lines = [
        '\\begin{tabular}{@{}lrrrrrr@{}}',
        '\\toprule',
        'Domain & \\textbf{\\methodname{} Pure} & \\textbf{\\methodname{} MPPI} & SAC+HER Pure & CF-JEPA (P ; M) & LeWM (P ; M) & Fork-JEPA (P ; M) \\\\',
        '\\midrule',
    ]
    def fmt_one(d):
        return f"{d['official_substep_any_success_rate']*100:.1f}/{d['official_final_success_rate']*100:.1f}\\% (${d['official_return_mean']:+.2f}$)"
    def fmt_pair(d):
        p, m = d['pure_policy'], d['cappo_mppi']
        return (
            f"{p['official_substep_any_success_rate']*100:.1f}/{p['official_final_success_rate']*100:.1f} (${p['official_return_mean']:+.2f}$)"
            f" ; {m['official_substep_any_success_rate']*100:.1f}/{m['official_final_success_rate']*100:.1f} (${m['official_return_mean']:+.2f}$)"
        )
    for dom in DOMAINS:
        s = data['sac_her'][dom]['pure_policy']
        if MAIN_KEY in data:
            w = data[MAIN_KEY][dom]
            wp, wm = fmt_one(w['pure_policy']), fmt_one(w['cappo_mppi'])
        else:
            wp, wm = '\\textit{running}', '\\textit{running}'
        lines.append(
            f"{DOM_LABEL[dom]} & {wp} & {wm} & {fmt_one(s)} & "
            f"{fmt_pair(data['cf_jepa_s65'][dom])} & {fmt_pair(data['lewm_s65'][dom])} & {fmt_pair(data['fork_jepa_s65'][dom])} \\\\"
        )
    lines.extend(['\\bottomrule', '\\end{tabular}'])
    (TABLES_DIR / 'p3_per_domain.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def write_audits_table(aud, ver, parity=None, loss_ver=None):
    assert aud['mainline_parity_audit']['model_key'] == MAIN_KEY
    g1 = ver['gate1_disjoint_masks']
    mp = aud['mainline_parity_audit']
    zh = aud['directed_causal_zeroing_hook']
    se2 = aud['trained_se2_contact_diagnostic']
    pro = aud['directed_proprio_slot6_ablation']
    ep_pro_obj = max(v['ep_pro_to_obj_max'] for v in pro.values())
    ee_rms_min = min(v['ee_pos_delta_rms_h1'] for v in pro.values())
    ee_rms_max = max(v['ee_pos_delta_rms_h1'] for v in pro.values())
    obj_rms_min = min(v['obj_pos_delta_rms_h1'] for v in pro.values())
    obj_rms_max = max(v['obj_pos_delta_rms_h1'] for v in pro.values())
    pro_ee_vals = [aud['undirected_contact_proxy_summary']['per_domain_H1'][d]['ep_pro_to_ee'] for d in DOMAINS if d != 'pusht']
    sw_al = mp['shared_init_alignment']['ab_v92_no_switch']
    gr_al = mp['shared_init_alignment']['ab_v92_no_graph']
    assert mp['zero_shared_init_mismatches'] and mp['all6_batch_sha256_exact_match'] and mp['all6_tf_sha256_exact_match']
    loss_arms = ('whatif_v92_main', 'ab_v92_no_inv', 'ab_v92_no_ms', 'ab_v92_no_inv_no_ms')
    assert parity and all(parity[k]['completed'] for k in loss_arms)
    n_sh = {parity[k]['n_shared_init_tensors'] for k in loss_arms}
    n_mis = sum(parity[k]['n_mismatched_init_tensors'] for k in loss_arms)
    all_b = all(parity[k]['batch_sha256_matches_main'] for k in loss_arms)
    all_t = all(parity[k]['tf_sha256_matches_main'] for k in loss_arms)
    assert len(n_sh) == 1 and n_mis == 0 and all_b and all_t
    sh_cnt = next(iter(n_sh))
    assert loss_ver and loss_ver['all_checks_passed']
    inv_g_no_inv = loss_ver['inv_act_head_max_abs_grad']['ab_v92_no_inv']
    inv_g_both = loss_ver['inv_act_head_max_abs_grad']['ab_v92_no_inv_no_ms']
    assert inv_g_no_inv == 0.0 and inv_g_both == 0.0 and loss_ver['max_init_diff_vs_main'] == 0.0
    loss_par_str = (
        f"All 4 arms: ${sh_cnt}/{sh_cnt}$ shared tensors (${n_mis}$ mismatch, ${loss_ver['max_init_diff_vs_main']:.1f}$ diff), identical \\texttt{{batch/tf}} SHA-256; \\texttt{{inv\\_act\\_head}} grad ${max(inv_g_no_inv, inv_g_both):.1f}$ on $\\mathcal{{L}}_{{\\mathrm{{inv}}}}$-off arms"
    )
    zh_h1_n = zh['normal_H1_Passive_PosEff_R2'] * 100.0
    zh_h5_n = zh['normal_H5_Passive_PosEff_R2'] * 100.0
    zh_h1_z = zh['zeroed_H1_Passive_PosEff_R2'] * 100.0
    zh_h5_z = zh['zeroed_H5_Passive_PosEff_R2'] * 100.0
    n_pro_dom = len(pro)
    n_pro_roots = n_pro_dom * 256
    zh_cov = zh['coverage'].split(' (')[0]
    lines = [
        '\\begin{tabular}{@{}lll@{}}',
        '\\toprule',
        'Audit / Structural Invariant & Scope & Measured Value (Trained \\methodname{} w/o $\\mathcal{L}_{\\mathrm{inv}}$) \\\\',
        '\\midrule',
        f"Disjoint masks ($\\mathcal{{M}}_{{\\mathrm{{kin}}}} \\odot \\mathcal{{M}}_{{\\mathrm{{con}}}}$, \\textsc{{pro}}$\\leftrightarrow$\\textsc{{obj}}) & All {len(DOMAINS)} domains & Exact ${g1['overlap']:.1f}$ overlap; ${g1['pro_obj']:.1f}$ \\textsc{{pro}}$\\leftrightarrow$\\textsc{{obj}} \\\\",
        f"Structural ablation parity & w/o Switch ({sw_al['n_shared_tensors']}) \\& w/o Graph ({gr_al['n_shared_tensors']}) & ${sw_al['n_mismatched'] + gr_al['n_mismatched']}$ mismatched shared tensors; identical \\texttt{{batch/tf}} hashes \\\\",
        f"Clean loss-ablation parity & Main (w/o $\\mathcal{{L}}_{{\\mathrm{{inv}}}}$), $+\\mathcal{{L}}_{{\\mathrm{{inv}}}}$, w/o $\\mathcal{{L}}_{{\\mathrm{{ms}}}}$, w/o Both & {loss_par_str} \\\\",
        f"Post-hoc contact-gate zeroing hook & {zh_cov}, all 18D, $H{{=}}5$ & H1/H5 $R^2$: ${zh_h1_n:+.2f}\\%/{zh_h5_n:+.2f}\\% \\to {zh_h1_z:+.2f}\\%/{zh_h5_z:+.2f}\\%$; $\\max|\\Delta| = {zh['max_passive_cf_diff_18d_when_graph_zeroed']:.1f}$ \\\\",
        f"Proprioception (Slot 6) perturbation & {n_pro_dom} proprio domains ({n_pro_roots:,} test roots) & $e_{{\\textsc{{pro}}\\to\\textsc{{obj}}}}= {ep_pro_obj:.1f}$; $e_{{\\textsc{{pro}}\\to\\textsc{{ee}}}} \\in [{min(pro_ee_vals):.3f}, {max(pro_ee_vals):.3f}]$; EE/OBJ $\\Delta$RMS $\\in [{ee_rms_min:.3f},{ee_rms_max:.3f}]/[{obj_rms_min:.3f},{obj_rms_max:.3f}]$ \\\\",
        f"Passive-object permutation equivariance & OGB-Double swap (pre-train gate) & Max discrepancy {sci_tex(ver['gate5_obj_permutation_equivariance']['ogb_double_swap_err'])} \\\\",
        f"Conditional $\\mathrm{{SE}}(2)$ diagnostic & 16 roots/dom, zero act., $\\mathcal{{M}}_{{\\mathrm{{kin}}}}$ heads off, 25 substeps & Max OBJ pos {sci_tex(se2['max_obj_pos_err_all8'])}, gate {sci_tex(se2['max_e_prob_err_all8'])}, rot6 {sci_tex(se2['max_obj_rot6_err_all8'])} \\\\",
        '\\bottomrule',
        '\\end{tabular}',
    ]
    (TABLES_DIR / 'audits.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def make_physical_laws_figure(phys):
    """Appendix vector figure: Per-domain actuation asymmetry & contact discovery/rewiring on `ab_v92_no_inv`."""
    assert phys['summary']['model_key'] == MAIN_KEY
    plt.rcParams.update({
        'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': 8.5,
        'axes.titlesize': 9.1, 'axes.labelsize': 8.3, 'xtick.labelsize': 7.4, 'ytick.labelsize': 7.6,
        'legend.fontsize': 7.2, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42,
    })
    pd = phys['per_domain']
    x = np.arange(len(DOMAINS))
    w = 0.34

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.25), gridspec_kw={'width_ratios': [1.08, 1.0]})

    ax = axes[0]
    fwd = [pd[d]['actuation_asymmetry']['H1_H5']['mean_ee_to_obj'] for d in DOMAINS]
    rev = [pd[d]['actuation_asymmetry']['H1_H5']['mean_obj_to_ee'] for d in DOMAINS]
    ori = [pd[d]['actuation_asymmetry']['H1_H5']['actor_orientation_acc'] * 100.0 for d in DOMAINS]
    ax.bar(x - w / 2, fwd, w, color='#257DE0', label=r'Forward gate $e_{\mathrm{EE}\to\mathrm{OBJ}}$')
    ax.bar(x + w / 2, rev, w, color='#E86320', label=r'Reverse gate $e_{\mathrm{OBJ}\to\mathrm{EE}}$')
    for i in range(len(DOMAINS)):
        ax.text(x[i] - w / 2, fwd[i] + 0.015, f'{ori[i]:.0f}%', ha='center', va='bottom', fontsize=6.4, color='#1F2430', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([DOM_LABEL[d] for d in DOMAINS], rotation=24, ha='right')
    ax.set_ylim(0, 0.64)
    ax.set_ylabel('Mean Learned Contact Gate')
    ax.set_title(r'(a) Zero-Label Actuation Asymmetry (w/o $\mathcal{L}_{\mathrm{inv}}$; % = Orient.)', fontweight='bold')
    ax.grid(axis='y', ls=':', alpha=0.45)
    ax.legend(frameon=False, loc='upper right')

    ax2 = axes[1]
    w3 = 0.25
    auroc = [pd[d]['edge_existence']['h1_contact_auroc'] * 100.0 for d in DOMAINS]
    ap = [pd[d]['edge_existence']['h1_contact_ap'] * 100.0 for d in DOMAINS]
    rew = [pd[d]['edge_existence']['branch_rewire']['H1']['branch_contact_order_acc'] * 100.0 for d in DOMAINS]
    ax2.bar(x - w3, auroc, w3, color='#257DE0', label='H1 Contact AUROC')
    ax2.bar(x, ap, w3, color='#009B7D', label='H1 Contact AP')
    ax2.bar(x + w3, rew, w3, color='#E86320', label='Sibling Branch Rewire Acc.')
    ax2.axhline(50.0, color='#8A8F98', lw=0.7, ls='--', alpha=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([DOM_LABEL[d] for d in DOMAINS], rotation=24, ha='right')
    ax2.set_ylim(0, 124)
    ax2.set_ylabel('Score (%)')
    ax2.set_title(r'(b) Contact Discovery & Branch Rewiring (H1, w/o $\mathcal{L}_{\mathrm{inv}}$)', fontweight='bold')
    ax2.grid(axis='y', ls=':', alpha=0.45)
    ax2.legend(frameon=False, loc='upper right', ncol=2)

    fig.tight_layout(pad=0.9)
    fig.savefig(FIGS_DIR / 'physical_laws.pdf', bbox_inches='tight')
    plt.close(fig)


def make_results_overview_figure(ev, summ, eb, ctrl_noinv):
    """3-panel vector summary figure (100% Stage 65 `ab_v92_no_inv`):
       (a) Zero-Label Contact Edge Prediction vs 2025-2026 Top-Venue Baselines (H1 AUROC/AP/F1),
       (b) Per-Domain H1 Passive PosEff R^2 vs Ablation & World-Model Baselines,
       (c) Downstream 3-Protocol Control (fresh `ab_v92_no_inv` results)."""
    plt.rcParams.update({
        'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': 7.8,
        'axes.titlesize': 8.3, 'axes.labelsize': 7.8, 'xtick.labelsize': 6.7, 'ytick.labelsize': 7.0,
        'legend.fontsize': 6.1, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42,
    })

    c_main, c_noms, c_cf, c_fork, c_lewm, c_sac = '#257DE0', '#9DC3F0', '#E86320', '#009B7D', '#7B68EE', '#8A8F98'
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 2.28), gridspec_kw={'width_ratios': [1.02, 1.12, 1.04]})
    x = np.arange(len(DOMAINS))

    # Panel (a): Zero-Label Contact Prediction vs 2025-2026 Paper-Spec Baselines (H1 Macro AUROC / AP / Val-F1)
    ax0 = axes[0]
    bl_rows = [
        ('whatif_v92_no_inv', 'WhatIf\n(Main)'),
        ('ncii_iclr25_paperspec_direct_null', 'NCII-Dir\n(spec)'),
        ('spartan_neurips25_paperspec', 'SPARTAN\n(spec)'),
        ('cjepa_icml26_mask_cf', 'C-JEPA\n(Mask)'),
        ('spartan_neurips25_paperspec_hard', 'SPARTAN\n(Hard)'),
        ('ncii_iclr25_paperspec', 'NCII-$h_\\phi$\n(spec)'),
    ]
    xb = np.arange(len(bl_rows))
    w0 = 0.25
    aucs = [eb['results'][m]['summary']['H1']['auroc'] * 100.0 for m, _ in bl_rows]
    aps  = [eb['results'][m]['summary']['H1']['ap'] * 100.0 for m, _ in bl_rows]
    f1s  = [eb['results'][m]['summary']['H1']['f1_val_cal'] * 100.0 for m, _ in bl_rows]
    ax0.bar(xb - w0, aucs, w0, color=c_main, label='AUROC')
    ax0.bar(xb, aps, w0, color=c_fork, label='AP')
    ax0.bar(xb + w0, f1s, w0, color=c_cf, label=r'F1$_{\mathrm{val}}$')
    for i in range(len(bl_rows)):
        ax0.text(xb[i] - w0, aucs[i] + 1.5, f'{aucs[i]:.0f}', ha='center', va='bottom', fontsize=5.1, color='#1F2430', fontweight='bold')
    ax0.axhline(50.0, color='#8A8F98', lw=0.65, ls='--', alpha=0.8)
    ax0.set_xticks(xb)
    ax0.set_xticklabels([lbl for _, lbl in bl_rows], fontsize=5.7)
    ax0.set_ylim(0, 114)
    ax0.set_ylabel('H1 Contact Score (%)')
    ax0.set_title('(a) Contact Prediction vs. 2025–26 Baselines', fontweight='bold')
    ax0.grid(axis='y', ls=':', alpha=0.45)
    ax0.legend(frameon=False, loc='upper right', ncol=3)

    # Panel (b): Per-domain H1 Passive PosEff R^2 (Main w/o L_inv, w/o L_ms [from Main], CF-JEPA, Fork-JEPA)
    ax = axes[1]
    w = 0.21
    v_main = [ev['test'][MAIN_KEY]['per_domain'][d]['H1']['Passive_PosEff_R2'] * 100 for d in DOMAINS]
    v_noms = [ev['test']['ab_v92_no_inv_no_ms']['per_domain'][d]['H1']['Passive_PosEff_R2'] * 100 for d in DOMAINS]
    v_cf = [ev['test']['cf_jepa_s65_prospective']['per_domain'][d]['H1']['Passive_PosEff_R2'] * 100 for d in DOMAINS]
    v_fork = [ev['test']['fork_jepa_s65']['per_domain'][d]['H1']['Passive_PosEff_R2'] * 100 for d in DOMAINS]

    floor = -30.0
    ax.bar(x - 1.5 * w, v_main, w, color=c_main, label=r'WhatIf (w/o $\mathcal{L}_{\mathrm{inv}}$)')
    ax.bar(x - 0.5 * w, v_noms, w, color=c_noms, label=r'w/o $\mathcal{L}_{\mathrm{ms}}$')
    ax.bar(x + 0.5 * w, np.maximum(v_cf, floor), w, color=c_cf, label='CF-JEPA')
    ax.bar(x + 1.5 * w, np.maximum(v_fork, floor), w, color=c_fork, label='Fork-JEPA')

    ax.axhline(0.0, color='#1F2430', lw=0.7)
    ax.axhline(50.0, color='#8A8F98', lw=0.65, ls='--', alpha=0.8)
    for i in range(len(DOMAINS)):
        ax.text(x[i] - 1.5 * w, v_main[i] + 1.8, f'{v_main[i]:.0f}', ha='center', va='bottom', fontsize=5.3, color='#1F2430', fontweight='bold')
        if v_cf[i] < floor:
            ax.text(x[i] + 0.5 * w, floor + 1.5, f'{v_cf[i]:.0f}', ha='center', va='bottom', fontsize=5.0, color='white', rotation=90)
        if v_fork[i] < floor:
            ax.text(x[i] + 1.5 * w, floor + 1.5, f'{v_fork[i]:.0f}', ha='center', va='bottom', fontsize=5.0, color='white', rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels([DOM_LABEL[d] for d in DOMAINS], rotation=28, ha='right')
    ax.set_ylim(floor - 4, 110)
    ax.set_ylabel('H1 Passive PosEff $R^2$ (%)')
    ax.set_title('(b) Per-Domain Effect $R^2$ (H1; $<-30\\%$ clipped)', fontweight='bold')
    ax.grid(axis='y', ls=':', alpha=0.45)
    ax.legend(frameon=False, ncol=2, loc='upper right')

    # Panel (c): 3-Protocol Downstream Control Comparison (100% fresh `ab_v92_no_inv` when available)
    ax2 = axes[2]
    groups = ['P1\nAdap.', 'P1\nVan.', 'P2\n1-Sh.', 'P2\nRtr-3', 'P2\nRpl-3', 'P3\nPure', 'P3\n+MPPI']
    xg = np.arange(len(groups))
    bw = 0.175
    p1, ca, p2, p3 = summ['protocol1_summary'], summ['cem_alignment_summary'], summ['protocol2_summary'], summ['protocol3_summary']

    s_main = [
        (ctrl_noinv['p1']['summary']['mean_early_stop_success_rate'] * 100) if ctrl_noinv['p1'] else 0.0,
        (ctrl_noinv['p1_van']['summary']['mean_early_stop_success_rate'] * 100) if ctrl_noinv['p1_van'] else 0.0,
        (ctrl_noinv['p2']['summary']['mean_oneshot_std02'] * 100) if ctrl_noinv['p2'] else 0.0,
        (ctrl_noinv['p2']['summary']['mean_retry3_std02'] * 100) if ctrl_noinv['p2'] else 0.0,
        (ctrl_noinv['p2']['summary']['mean_replan3_std02'] * 100) if ctrl_noinv['p2'] else 0.0,
        (ctrl_noinv['p3']['summary']['pure_mean_substep_any_success'] * 100) if ctrl_noinv['p3'] else 0.0,
        (ctrl_noinv['p3']['summary']['mppi_mean_substep_any_success'] * 100) if ctrl_noinv['p3'] else 0.0,
    ]
    s_cf = [
        p1['cf_jepa_s65_prospective']['mean_early_stop_success_rate'] * 100,
        ca['cf_jepa_s65_prospective']['mean_early_stop_success_rate'] * 100,
        p2['cf_jepa_s65_eq6_hindsight']['mean_oneshot_std02'] * 100,
        p2['cf_jepa_s65_eq6_hindsight']['mean_retry3_std02'] * 100,
        p2['cf_jepa_s65_eq6_hindsight']['mean_replan3_std02'] * 100,
        p3['cf_jepa_s65']['pure_mean_substep_any_success'] * 100,
        p3['cf_jepa_s65']['mppi_mean_substep_any_success'] * 100,
    ]
    s_lewm = [
        p1['lewm_s65']['mean_early_stop_success_rate'] * 100,
        ca['lewm_s65']['mean_early_stop_success_rate'] * 100,
        p2['lewm_s65']['mean_oneshot_std02'] * 100,
        p2['lewm_s65']['mean_retry3_std02'] * 100,
        p2['lewm_s65']['mean_replan3_std02'] * 100,
        p3['lewm_s65']['pure_mean_substep_any_success'] * 100,
        p3['lewm_s65']['mppi_mean_substep_any_success'] * 100,
    ]
    s_fork = [
        p1['fork_jepa_s65']['mean_early_stop_success_rate'] * 100,
        ca['fork_jepa_s65']['mean_early_stop_success_rate'] * 100,
        p2['fork_jepa_s65']['mean_oneshot_std02'] * 100,
        p2['fork_jepa_s65']['mean_retry3_std02'] * 100,
        p2['fork_jepa_s65']['mean_replan3_std02'] * 100,
        p3['fork_jepa_s65']['pure_mean_substep_any_success'] * 100,
        p3['fork_jepa_s65']['mppi_mean_substep_any_success'] * 100,
    ]

    ax2.bar(xg - 1.5 * bw, s_main, bw, color=c_main, label=r'WhatIf (w/o $\mathcal{L}_{\mathrm{inv}}$)')
    ax2.bar(xg - 0.5 * bw, s_cf, bw, color=c_cf, label='CF-JEPA (P2: Eq.6*; Rpl-3 prosp.)')
    ax2.bar(xg + 0.5 * bw, s_lewm, bw, color=c_lewm, label='LeWM')
    ax2.bar(xg + 1.5 * bw, s_fork, bw, color=c_fork, label='Fork-JEPA')
    sac_pure = p3['sac_her']['pure_mean_substep_any_success'] * 100
    ax2.scatter([xg[5]], [sac_pure], marker='D', s=20, color=c_sac, zorder=5, label='SAC+HER')
    for i, val in enumerate(s_main):
        if val > 0:
            ax2.text(xg[i] - 1.5 * bw, val + 1.4, f'{val:.1f}', ha='center', va='bottom', fontsize=5.2, color='#1F2430', fontweight='bold')

    ax2.set_xticks(xg)
    ax2.set_xticklabels(groups)
    ax2.set_ylim(0, 102)
    ax2.set_ylabel('8-Domain Success (%)')
    ax2.set_title('(c) Downstream Control (Protocols 1–3)', fontweight='bold')
    ax2.grid(axis='y', ls=':', alpha=0.45)
    ax2.legend(frameon=False, ncol=2, loc='upper right', fontsize=5.7)

    fig.tight_layout(pad=0.7)
    fig.savefig(FIGS_DIR / 'results_overview.pdf', bbox_inches='tight')
    plt.close(fig)


def main():
    ev = load_strict(RES_S65 / 'loss_ablation_eval_s65.json')
    phys = load_strict(RES_S65 / 'physical_laws_diag_s65_no_inv.json')
    summ = load_strict(RES_S65 / 'summary_stage65.json')
    aud = load_strict(RES_S65 / 'trained_weight_audit_s65_no_inv.json')
    ver = load_strict(RES_S65 / 'verification_stage65.json')
    eb = load_strict(RES_S65 / 'graph_edge_baselines_s65.json')
    loss_ver = load_strict(RES_S65 / 'loss_ablation_verify_s65.json')
    ctrl_noinv = load_no_inv_control_jsons()

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGS_DIR.mkdir(parents=True, exist_ok=True)

    write_wm_main_table(ev, aud)
    write_phys_graph_table(phys)
    write_edge_baselines_table(eb)
    write_ablations_table(ev, aud, loss_ver=loss_ver)
    write_protocols_p1_p2_table(summ, ctrl_noinv)
    write_protocol3_cappo_table(summ, ctrl_noinv)
    write_per_domain_wm_phys_table(ev)
    write_per_domain_ablation_table(ev)
    write_probes_mid_table(ev)
    write_per_domain_phys_laws_table(phys)
    write_per_domain_edge_baselines_table(eb)
    write_p3_per_domain_table(ctrl_noinv)
    write_audits_table(aud, ver, parity=ev.get('parity_audit'), loss_ver=loss_ver)
    make_physical_laws_figure(phys)
    make_results_overview_figure(ev, summ, eb, ctrl_noinv)

    # Also regenerate restored & refined mechanisms.pdf from fig_mechanisms_v3_noinv
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import fig_mechanisms_v3_noinv
    fig_mechanisms_v3_noinv.main()

    ctrl_state = {k: (v is not None) for k, v in ctrl_noinv.items()}
    print(f'Generated all Stage 65c (`ab_v92_no_inv`) tables and figures. no_inv control ready: {ctrl_state}')


if __name__ == '__main__':
    main()
