"""Restored and refined Figure 3: Emergent zero-label physical laws in directed causal graphs.

Preserves the 2x3 scientific layout of the original Claude manuscript's `mechanisms.pdf` while:
  1. Explicitly distinguishing data provenance with dedicated top section headers and a divider:
       - Left (a,d) & (b,e): Earlier 9-task unsupervised physics suite (pre-v9.2 OOD splits:
         `BallsCF/CollisionCF` for elastic collision reciprocity and `CoPhy` for 5-block
         gravitational support towers, outside Stage 65), paired with Stage 65 `w/o L_inv`
         multi-object & 2-cube vertical-stack corroboration pills.
       - Right (c,f): Freshly measured on current Stage 65 `WhatIf-v9.2 (w/o L_inv)`
         (`wm_s65_ab_v92_no_inv.pt`) across all 8 official benchmarks (2,048 test roots,
         n = 8,217 contacting EE-OBJ pairs, zero graph labels, lambda_asym = 0).
  2. Upgrading visual clarity, typography (STIXGeneral matching ICML newtx), subtle bordered cards,
     haloed numeric labels, high-contrast colorblind-safe palette matching `palette.tex`,
     unclipped margin ranges, median markers, and zero text/bar overlap.
"""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(os.environ.get('WHATIF_PAPER_DIR', str(Path(__file__).resolve().parents[1])))
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get('WHATIF_PAPER_DATA_DIR', str(Path(__file__).resolve().parents[1] / 'data')))
RES_S65 = Path(os.environ.get('WHATIF_RES_S65', str(REPO_ROOT / 'results/stage65')))

plt.rcParams.update({
    'font.family': 'STIXGeneral',
    'mathtext.fontset': 'stix',
    'font.size': 8.0,
    'axes.linewidth': 0.65,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'axes.titlesize': 8.5,
    'xtick.labelsize': 7.1,
    'ytick.labelsize': 7.1,
    'xtick.major.width': 0.6,
    'ytick.major.width': 0.6,
    'xtick.major.size': 2.5,
    'ytick.major.size': 2.5,
})

# Palette harmonized with figures/src/palette.tex
INK = '#1F2430'
INK2 = '#5B6270'
OBJ = '#D9DDE3'
ACT_FILL = '#FBE3D5'
HUE = {'collision': '#257DE0', 'support': '#E86320', 'push': '#009B7D'}
BG = {'collision': '#EDF4FD', 'support': '#FEF3EB', 'push': '#E6F7F3'}
EDGE = {'collision': '#B9D6F7', 'support': '#F7C9AD', 'push': '#8FD7C6'}

OOD = {
    'ballscf': 'transfer',
    'collisioncf': 'transfer',
    'cophy': 'cumulativetransfer',
}


def load_pre_v92(dom):
    z = np.load(DATA / f'mech_{dom}_{OOD[dom]}.npz')
    return {k: z[k] for k in z.files}


def pair_mask_pre_v92(z, mode):
    p = z['p'].astype(np.float32)
    N = p.shape[-1]
    valid = z['valid'] > 0.5
    vm = valid[:, None, None, :, None] & valid[:, None, None, None, :] & ~np.eye(N, dtype=bool)
    e = z['edge'].astype(bool) & vm
    if mode == 'collision':
        a = z['acted']
        return e & a[:, :, None, :, None] & ~a[:, :, None, None, :]
    h = z['x'][..., 2]
    mov = z['role'][..., 0] > 0.5
    low = h[:, None, None, :, None] < h[:, None, None, None, :] - 0.3
    return e & low & mov[:, None, None, :, None] & mov[:, None, None, None, :]


def fwd_rev_pre_v92(doms, mode):
    F_l, R_l = [], []
    for dom in doms:
        z = load_pre_v92(dom)
        p = z['p'].astype(np.float32)
        m = pair_mask_pre_v92(z, mode)
        F_l.append(p[m])
        R_l.append(np.swapaxes(p, -1, -2)[m])
    return np.concatenate(F_l), np.concatenate(R_l)


def peak_means_pre_v92(doms, mode):
    F_l, R_l = [], []
    for dom in doms:
        z = load_pre_v92(dom)
        p = z['p'].astype(np.float32)
        m = pair_mask_pre_v92(z, mode).any(axis=2)
        pf, pr = p.max(axis=2), np.swapaxes(p, -1, -2).max(axis=2)
        F_l.append(pf[m])
        R_l.append(pr[m])
    F_a, R_a = np.concatenate(F_l), np.concatenate(R_l)
    return float(F_a.mean()), float(R_a.mean()), int(len(F_a))


def tower_gap_means_pre_v92():
    z = load_pre_v92('cophy')
    p = z['p'].astype(np.float32).max(axis=2)
    h, x = z['x'][..., 2], z['x'][..., 0]
    ok = (z['valid'] > 0.5) & (z['role'][..., 0] > 0.5)
    dh = h[:, None, :] - h[:, :, None]
    dx = np.abs(x[:, None, :] - x[:, :, None])
    out = {}
    for gap in (1, 2):
        m = (np.abs(dh - gap) < 0.3) & (dx < 0.6) & ok[:, :, None] & ok[:, None, :]
        M = np.broadcast_to(m[:, None], p.shape)
        out[gap] = (float(p[M].mean()), float(np.swapaxes(p, -1, -2)[M].mean()), int(M.sum()))
    return out


def halo_text(ax, x, y, text, **kw):
    t = ax.text(x, y, text, **kw)
    t.set_path_effects([pe.withStroke(linewidth=2.3, foreground='white', alpha=0.92)])
    return t


def draw_arrow(ax, a, b, val, vmax, color, rad=0.0, label=None, loff=(0, 0), lsize=7.3):
    w = float(np.clip(val / max(vmax, 1e-6), 0.05, 1.0))
    ax.add_patch(FancyArrowPatch(
        a, b, connectionstyle=f'arc3,rad={rad}', arrowstyle='-|>',
        mutation_scale=5.0 + 7.2 * w, lw=0.70 + 2.9 * w, color=color,
        shrinkA=0, shrinkB=0, zorder=5, capstyle='round', joinstyle='round',
    ))
    if label is not None:
        mid = ((a[0] + b[0]) / 2.0 + loff[0], (a[1] + b[1]) / 2.0 + loff[1])
        halo_text(ax, *mid, label, fontsize=lsize, color=INK, fontweight='bold',
                  ha='center', va='center', zorder=7)


CW = 1.50


def draw_card(ax, key, title, law):
    xlo, xhi = -(CW - 1.0) / 2.0, 1.0 + (CW - 1.0) / 2.0
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(0.0, 1.06)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.add_patch(FancyBboxPatch(
        (xlo + 0.015, 0.015), CW - 0.03, 1.03,
        boxstyle='round,pad=0,rounding_size=0.055',
        fc=BG[key], ec=EDGE[key], lw=0.85, zorder=0,
    ))
    ax.text(xlo + 0.06, 0.99, title, fontsize=8.6, fontweight='bold', color=INK, va='top', ha='left')
    ax.text(xlo + 0.06, 0.86, law, fontsize=7.9, color=HUE[key], fontweight='bold', va='top', ha='left')


def panel_collision(ax, f, r):
    draw_card(ax, 'collision', '(a) Elastic collision', r'reciprocal: $i \leftrightarrow j$')
    pmax = max(f, r)
    ci, cj, R = (0.31, 0.45), (0.69, 0.45), 0.12
    ax.add_patch(Circle(ci, R, fc=ACT_FILL, ec=INK, lw=0.9, zorder=3))
    ax.add_patch(Circle(cj, R, fc=OBJ, ec=INK, lw=0.9, zorder=3))
    ax.text(*ci, '$i$', ha='center', va='center', fontsize=9.2, fontweight='bold', color=INK, zorder=4)
    ax.text(*cj, '$j$', ha='center', va='center', fontsize=9.2, fontweight='bold', color=INK, zorder=4)
    draw_arrow(ax, (ci[0] + 0.055, ci[1] + 0.12), (cj[0] - 0.055, cj[1] + 0.12), f, pmax, HUE['collision'],
               rad=-0.40, label=f'{f:.2f}', loff=(0, 0.115))
    draw_arrow(ax, (cj[0] - 0.055, cj[1] - 0.12), (ci[0] + 0.055, ci[1] - 0.12), r, pmax, HUE['collision'],
               rad=-0.40, label=f'{r:.2f}', loff=(0, -0.115))
    ax.text(0.50, 0.055, 'BallsCF / CollisionCF (OOD peak prob.)', fontsize=6.3, color=INK2, ha='center', va='bottom')


def panel_support(ax, gaps):
    draw_card(ax, 'support', '(b) Gravitational support', r'lower $\rightarrow$ upper')
    up1, dn1, _ = gaps[1]
    up2, dn2, _ = gaps[2]
    pmax = max(up1, up2)
    s, x0, y0 = 0.16, 0.22, 0.16
    ax.plot([0.02, 0.58], [y0, y0], color=INK, lw=1.1, zorder=2)
    cents = []
    for k in range(3):
        ax.add_patch(Rectangle((x0, y0 + k * s), s, s, fc='white' if k else ACT_FILL, ec=INK, lw=0.9, zorder=3))
        cents.append((x0 + s / 2.0, y0 + k * s + s / 2.0))
    for k, lab in enumerate(['1', '2', '3']):
        ax.text(*cents[k], lab, ha='center', va='center', fontsize=8.2, fontweight='bold', color=INK, zorder=4)
    xr, xl = x0 + s + 0.03, x0 - 0.03
    draw_arrow(ax, (xr, cents[0][1]), (xr, cents[1][1]), up1, pmax, HUE['support'], rad=0.52)
    draw_arrow(ax, (xr, cents[1][1]), (xr, cents[2][1]), up1, pmax, HUE['support'], rad=0.52)
    draw_arrow(ax, (xr + 0.015, cents[0][1] - 0.018), (xr + 0.015, cents[2][1] + 0.018), up2, pmax, HUE['support'], rad=0.76)
    draw_arrow(ax, (xl, cents[1][1]), (xl, cents[0][1]), dn1, pmax, HUE['support'], rad=0.52)
    draw_arrow(ax, (xl, cents[2][1]), (xl, cents[1][1]), dn1, pmax, HUE['support'], rad=0.52)

    tx = 0.67
    for k, (lab, val) in enumerate([('adjacent', up1), ('skip (1→3)', up2), ('downward', dn1)]):
        y = 0.58 - 0.13 * k
        ax.text(tx, y, lab, fontsize=6.7, color=INK2, ha='left', va='center')
        ax.text(1.19, y, f'{val:.2f}', fontsize=6.9, color=INK, fontweight='bold', ha='right', va='center')
    ax.text(0.50, 0.055, 'CoPhy 5-block towers (OOD peak prob.)', fontsize=6.3, color=INK2, ha='center', va='bottom')


def panel_actuation_stage65(ax, fwd_mean, rev_mean, macro_fwd, macro_rev, cut_h1_med, cut_h5_med):
    draw_card(ax, 'push', '(c) Actuation', r'effector $\rightarrow$ object ($\lambda_{\mathrm{asym}}{=}0$)')
    pmax = max(fwd_mean, rev_mean)
    ca = (0.13, 0.45)
    ax.add_patch(Circle(ca, 0.068, fc=INK, ec=INK, lw=0.9, zorder=4))
    ax.add_patch(Rectangle((0.36, 0.34), 0.22, 0.22, fc=OBJ, ec=INK, lw=0.9, zorder=3))
    ax.text(ca[0] - 0.095, ca[1], 'EE', ha='right', va='center', fontsize=7.6, fontweight='bold', color=INK)
    ax.text(0.47, 0.45, 'OBJ', ha='center', va='center', fontsize=7.4, fontweight='bold', color=INK, zorder=4)

    draw_arrow(ax, (ca[0] + 0.05, ca[1] + 0.08), (0.39, 0.585), fwd_mean, pmax, HUE['push'],
               rad=-0.30, label=f'{fwd_mean:.3f}', loff=(0.0, 0.105))
    draw_arrow(ax, (0.39, 0.315), (ca[0] + 0.05, ca[1] - 0.08), rev_mean, pmax, HUE['push'],
               rad=-0.30, label=f'{rev_mean:.3f}', loff=(0.01, -0.10))

    ratio_p = fwd_mean / max(rev_mean, 1e-6)
    tx = 0.67
    ax.text(tx, 0.61, f'{ratio_p:.1f}× pooled', fontsize=6.9, color=HUE['push'], fontweight='bold', ha='left', va='center')
    ax.text(tx, 0.47, f'macro {macro_fwd:.3f}/{macro_rev:.3f}', fontsize=6.2, color=INK2, ha='left', va='center')
    ax.text(tx, 0.33, f'cut {cut_h1_med:.1f}× / {cut_h5_med:.1f}×', fontsize=6.4, color=INK, fontweight='bold', ha='left', va='center')
    ax.text(0.50, 0.055, '8 official benchmarks (2,048 test roots)', fontsize=6.3, color=INK2, ha='center', va='bottom')


def plot_margin_hist(ax, diff, key, xlabel, xlim, xticks, panel_lab, headline, subline, stage65_pill=None, text_side='left'):
    assert float(np.min(diff)) >= xlim[0] and float(np.max(diff)) <= xlim[1], (
        f'{panel_lab} margin range [{np.min(diff):.6f}, {np.max(diff):.6f}] exceeds xlim {xlim}'
    )
    bins = np.linspace(xlim[0], xlim[1], 36)
    ax.axvspan(0.0, xlim[1], color=BG[key], alpha=0.45, zorder=0)
    counts, _ = np.histogram(diff, bins=bins)
    pcts = counts * (100.0 / len(diff))
    ax.hist(
        diff, bins=bins, color=HUE[key], alpha=0.88, edgecolor='white', linewidth=0.35,
        weights=np.full(len(diff), 100.0 / len(diff)), zorder=3,
    )
    ax.axvline(0.0, color=INK, lw=0.8, ls=(0, (2.2, 2.0)), zorder=4)
    med = float(np.median(diff))
    ax.plot([med], [0.0], marker='^', markersize=4.6, color=INK, clip_on=False, zorder=6)
    ax.set_xlim(*xlim)
    ax.set_xticks(xticks)
    ax.set_ylim(0.0, float(pcts.max()) * 1.36)
    ax.set_xlabel(xlabel, color=INK, labelpad=2.5)
    ax.grid(axis='y', ls=':', lw=0.45, color='#BFC5CE', alpha=0.75, zorder=1)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)

    ax.text(0.02, 0.97, panel_lab, transform=ax.transAxes, ha='left', va='top',
            fontsize=8.5, fontweight='bold', color=INK, zorder=7)
    if text_side == 'left':
        ax.text(0.02, 0.81, f'{headline}\n{subline}', transform=ax.transAxes, ha='left', va='top',
                fontsize=6.9, color=INK, linespacing=1.22, zorder=7)
    elif text_side == 'right_under_pill':
        ax.text(0.98, 0.64, f'{headline}\n{subline}', transform=ax.transAxes, ha='right', va='top',
                fontsize=6.9, color=INK, linespacing=1.22, zorder=7)
    else:
        ax.text(0.98, 0.96, f'{headline}\n{subline}', transform=ax.transAxes, ha='right', va='top',
                fontsize=6.9, color=INK, linespacing=1.22, zorder=7)

    if stage65_pill:
        ax.text(
            0.98, 0.96, stage65_pill, transform=ax.transAxes, ha='right', va='top',
            fontsize=5.8, color='#006E58', fontweight='bold', linespacing=1.18,
            bbox=dict(boxstyle='round,pad=0.26,rounding_size=0.18', fc='#E6F7F3', ec='#009B7D', lw=0.55),
            zorder=8,
        )


def main():
    fc, rc = fwd_rev_pre_v92(['ballscf', 'collisioncf'], 'collision')
    fs, rs = fwd_rev_pre_v92(['cophy'], 'support')
    pc = peak_means_pre_v92(['ballscf', 'collisioncf'], 'collision')
    gaps = tower_gap_means_pre_v92()

    with open(RES_S65 / 'physical_laws_diag_s65_no_inv.json', 'r', encoding='utf-8') as f:
        phys_noinv = json.load(f)
    m_noinv = np.load(RES_S65 / 'physical_laws_margins_s65_no_inv.npz')
    act_f = m_noinv['act_fwd'].astype(np.float64)
    act_r = m_noinv['act_rev'].astype(np.float64)
    d_act = act_f - act_r

    aa = phys_noinv['summary']['actuation_asymmetry_H1_H5']
    ow = phys_noinv['summary']['oneway_edge_cut']
    cw_oo = phys_noinv['per_domain']['cw_stacking2']['multi_object']['pair_interaction']
    ogb_vs = phys_noinv['per_domain']['ogbench_double']['multi_object']['vertical_stack']

    fig = plt.figure(figsize=(7.25, 3.50))
    gs = fig.add_gridspec(
        2, 3, height_ratios=[1.05, 0.90], hspace=0.14, wspace=0.18,
        left=0.062, right=0.992, top=0.905, bottom=0.125,
    )
    top = [fig.add_subplot(gs[0, k]) for k in range(3)]
    bot = [fig.add_subplot(gs[1, k]) for k in range(3)]

    # Dedicated provenance headers ABOVE the two groups (crystal clear distinction!)
    fig.text(
        0.365, 0.955,
        'Earlier 9-Task Unsupervised Physics Suite (Pre-v9.2 OOD)  +  Stage 65 Corroboration',
        ha='center', va='center', fontsize=7.2, fontweight='bold', color='#3B4A62',
        bbox=dict(boxstyle='round,pad=0.25,rounding_size=0.18', fc='#F3F5F8', ec='#BCC5D3', lw=0.65),
    )
    fig.text(
        0.840, 0.955,
        r'Current Stage 65 WhatIf-v9.2 (w/o $\mathcal{L}_{\mathrm{inv}}$)',
        ha='center', va='center', fontsize=7.2, fontweight='bold', color='#FFFFFF',
        bbox=dict(boxstyle='round,pad=0.25,rounding_size=0.18', fc='#009B7D', ec='#007A62', lw=0.65),
    )

    panel_collision(top[0], pc[0], pc[1])
    panel_support(top[1], gaps)
    panel_actuation_stage65(
        top[2],
        fwd_mean=float(act_f.mean()),
        rev_mean=float(act_r.mean()),
        macro_fwd=float(aa['mean_ee_to_obj']),
        macro_rev=float(aa['mean_obj_to_ee']),
        cut_h1_med=float(ow['h1_median_selectivity_mov']),
        cut_h5_med=float(ow['h5_median_selectivity_mov']),
    )

    # Vertical provenance divider
    div_x = 0.673
    fig.add_artist(plt.Line2D(
        [div_x, div_x], [0.05, 0.985], transform=fig.transFigure,
        color='#AAB4C2', lw=0.9, ls='--', zorder=1,
    ))

    dc = fc - rc
    med_c = f'{np.median(dc):+.2f}'.replace('-', '\u2212')
    sym_ratio = float(aa['mean_asymmetry_idx']) / float(cw_oo['mean_asymmetry_idx'])
    plot_margin_hist(
        bot[0], dc, 'collision',
        xlabel=r'$P_{ij}-P_{ji}$ ($i$ intervened)',
        xlim=(-0.35, 0.35), xticks=[-0.3, -0.15, 0.0, 0.15, 0.3],
        panel_lab='(d)',
        headline=f'median {med_c}',
        subline=f'$n$ = {len(dc):,} pairs',
        stage65_pill=(
            f"Stage 65 w/o $\\mathcal{{L}}_{{\\mathrm{{inv}}}}$:\n"
            f"CW-St2 asym {cw_oo['mean_asymmetry_idx']:.2f} ({sym_ratio:.2f}× sym.)"
        ),
        text_side='left',
    )

    ds = fs - rs
    plot_margin_hist(
        bot[1], ds, 'support',
        xlabel=r'$P_{ij}-P_{ji}$ ($i$ lower block)',
        xlim=(-0.15, 0.60), xticks=[-0.1, 0.0, 0.15, 0.3, 0.45, 0.6],
        panel_lab='(e)',
        headline=f'{100.0 * (ds > 0).mean():.1f}% forward',
        subline=f'$n$ = {len(ds):,} pairs',
        stage65_pill=(
            f"Stage 65 w/o $\\mathcal{{L}}_{{\\mathrm{{inv}}}}$:\n"
            f"OGB-Dbl {ogb_vs['lower_to_upper_orientation_acc']*100:.1f}% fwd ($n$={int(ogb_vs['n_stacked_steps'])})"
        ),
        text_side='right_under_pill',
    )

    med_a = f'{np.median(d_act):+.2f}'.replace('-', '\u2212')
    plot_margin_hist(
        bot[2], d_act, 'push',
        xlabel=r'$e_{\mathrm{EE}\to\mathrm{OBJ}} - e_{\mathrm{OBJ}\to\mathrm{EE}}$',
        xlim=(-0.20, 0.80), xticks=[-0.2, 0.0, 0.2, 0.4, 0.6, 0.8],
        panel_lab='(f)',
        headline=f'{100.0 * (d_act > 0).mean():.1f}% fwd (macro {aa["actor_orientation_acc"]*100:.1f}%)',
        subline=f'median {med_a}; $n$ = {len(d_act):,} pairs',
        stage65_pill=None,
        text_side='right',
    )

    bot[0].set_ylabel('contacting pairs (%)', color=INK)

    (ROOT / 'figures').mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT / 'figures/mechanisms.pdf')
    fig.savefig(ROOT / 'figures/mechanisms.png', dpi=260)
    plt.close(fig)

    out_stats = dict(
        provenance=dict(
            panels_a_d='Pre-v9.2 unsupervised 9-task suite (BallsCF/CollisionCF OOD) + Stage 65 CW-Stack2 OBJ<->OBJ callout',
            panels_b_e='Pre-v9.2 unsupervised 9-task suite (CoPhy 5-block towers OOD) + Stage 65 OGB-Double vertical stack callout',
            panels_c_f='Freshly evaluated Stage 65 WhatIf-v9.2 (w/o L_inv, wm_s65_ab_v92_no_inv.pt) across all 8 official benchmarks',
        ),
        pre_v92_collision=dict(peak_fwd=pc[0], peak_rev=pc[1], n_pairs=int(len(dc)), median=float(np.median(dc))),
        pre_v92_support=dict(gaps=gaps, n_pairs=int(len(ds)), frac_fwd=float((ds > 0).mean())),
        stage65_no_inv_actuation=dict(
            n_pairs=int(len(d_act)),
            pooled_frac_fwd=float((d_act > 0).mean()),
            pooled_mean_fwd=float(act_f.mean()),
            pooled_mean_rev=float(act_r.mean()),
            pooled_median_margin=float(np.median(d_act)),
            macro_frac_fwd=float(aa['actor_orientation_acc']),
            macro_mean_fwd=float(aa['mean_ee_to_obj']),
            macro_mean_rev=float(aa['mean_obj_to_ee']),
            cut_h1_median=float(ow['h1_median_selectivity_mov']),
            cut_h5_median=float(ow['h5_median_selectivity_mov']),
        ),
        stage65_no_inv_multi_obj=dict(
            cw_stack2_asym=float(cw_oo['mean_asymmetry_idx']),
            cw_stack2_sym_ratio_vs_act=float(sym_ratio),
            cw_stack2_n=int(cw_oo['n_gt_sim_pairs']),
            ogb_double_stack_fwd=float(ogb_vs['lower_to_upper_orientation_acc']),
            ogb_double_stack_n=int(ogb_vs['n_stacked_steps']),
        ),
    )
    (ROOT / 'data').mkdir(parents=True, exist_ok=True)
    (ROOT / 'data/mechanism_figure_v3_noinv_stats.json').write_text(json.dumps(out_stats, indent=2) + '\n', encoding='utf-8')
    print('[SAVED] polished figures/mechanisms.pdf & mechanisms.png')


if __name__ == '__main__':
    main()
